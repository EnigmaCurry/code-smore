//! Anti-aliased streaming resampler + channel downmix.
//!
//! Arbitrary-rate audio is resampled to the canonical 3200 Hz `f32` mono
//! representation the CRNN model expects.  A Kaiser-windowed-sinc low-pass
//! kernel (cutoff ~1400 Hz) removes everything above the 3200 Hz Nyquist
//! limit *before* decimation so high-frequency hiss/tones (FM hiss, 44.1/48 kHz
//! content above the CW band) cannot fold back into the 300–1200 Hz CW band.
//!
//! The kernel is evaluated at the exact fractional position of every output
//! sample (a band-limited / "polyphase" interpolation), so it works for any
//! rational or irrational input→output ratio without a phase-quantization
//! error.  Input samples before the start and after the end are treated as
//! zero, which gives a well-defined warm-up and a clean `flush`.

use std::f64::consts::PI;

/// Canonical model sample rate.
pub const TARGET_RATE: f32 = 3200.0;

/// Anti-aliasing low-pass cutoff in Hz (just below the 1600 Hz Nyquist of the
/// 3200 Hz output rate; the model's top spectrogram bin is 1187.5 Hz).
pub const CUTOFF_HZ: f64 = 1400.0;

/// Stop-band attenuation used for the Kaiser window design, in dB.
const STOP_ATTEN_DB: f64 = 80.0;

/// Minimum half-width of the sinc kernel in taps.
const MIN_HALF_TAPS: usize = 16;
/// Maximum half-width of the sinc kernel in taps.
const MAX_HALF_TAPS: usize = 512;

/// Zeroth-order modified Bessel function of the first kind, I0(x).
///
/// Computed via its Taylor series; converges rapidly for the small arguments
/// (β ≈ 8) used here.
fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    let x2 = x * x * 0.25;
    for k in 1..=64 {
        term *= x2 / (k as f64 * k as f64);
        sum += term;
        if term < 1e-16 * sum {
            break;
        }
    }
    sum
}

/// A streaming band-limited resampler from an arbitrary input rate to a fixed
/// output rate, producing mono `f32`.
pub struct Resampler {
    /// Input samples consumed per output sample.
    ratio: f64,
    /// Normalized low-pass cutoff in cycles per *input* sample.
    fc: f64,
    /// Support radius of the windowed-sinc kernel in input samples.
    half: usize,
    /// Kaiser β parameter.
    beta: f64,
    /// 1 / I0(β), the normalisation denominator of the window.
    inv_i0_beta: f64,
    /// True when input rate == output rate (no filtering, straight copy).
    pass_through: bool,

    /// The kernel at every lag, when the ratio is a whole number: then every
    /// output sample falls on an input sample and the weights never change.
    weights: Vec<f64>,

    /// Buffered input samples not yet dropped.
    buf: Vec<f32>,
    /// Absolute input-sample index of `buf[0]`.
    base: i64,
    /// Total number of input samples ever pushed.
    total_in: i64,
    /// Input-domain time (in input samples) of the next output sample.
    pos: f64,
    /// Scratch buffer reused for each returned output chunk.
    out: Vec<f32>,
}

impl Resampler {
    /// Create a resampler from `input_rate` Hz to `output_rate` Hz.
    ///
    /// A `1:1` ratio (input rate == output rate) becomes a pass-through and is
    /// not filtered.  Otherwise a Kaiser-windowed-sinc low-pass kernel with a
    /// ~1400 Hz cutoff is designed.
    pub fn new(input_rate: f32, output_rate: f32) -> Self {
        let input_rate = input_rate.max(1.0) as f64;
        let output_rate = output_rate.max(1.0) as f64;
        let ratio = input_rate / output_rate;

        let pass_through = (input_rate - output_rate).abs() < 1e-6;

        // Cutoff must stay below both Nyquist limits; also enforce the ~1400 Hz
        // anti-alias ceiling.
        let in_nyq = input_rate * 0.5;
        let out_nyq = output_rate * 0.5;
        let cutoff = CUTOFF_HZ.min(in_nyq * 0.98).min(out_nyq * 0.98);
        let fc = cutoff / input_rate; // cycles per input sample

        // Kaiser window design: transition band from the cutoff to the output
        // Nyquist (the first aliasing boundary), clamped to a sane floor.
        let transition_hz = (out_nyq - cutoff).max(output_rate * 0.05);
        let delta_w = 2.0 * PI * transition_hz / input_rate;
        let taps = ((STOP_ATTEN_DB - 7.95) / (2.285 * delta_w)).ceil() as usize;
        let half = (taps / 2).clamp(MIN_HALF_TAPS, MAX_HALF_TAPS);

        let beta = if STOP_ATTEN_DB > 50.0 {
            0.1102 * (STOP_ATTEN_DB - 8.7)
        } else if STOP_ATTEN_DB >= 21.0 {
            0.5842 * (STOP_ATTEN_DB - 21.0).powf(0.4)
                + 0.07886 * (STOP_ATTEN_DB - 21.0)
        } else {
            0.0
        };
        let inv_i0_beta = 1.0 / bessel_i0(beta);

        let mut resampler = Self {
            ratio,
            fc: if pass_through { 0.0 } else { fc },
            half: if pass_through { 0 } else { half },
            beta,
            inv_i0_beta,
            pass_through,
            weights: Vec::new(),
            buf: Vec::new(),
            base: 0,
            total_in: 0,
            pos: 0.0,
            out: Vec::new(),
        };
        if !pass_through && ratio.fract() == 0.0 {
            let half = half as i64;
            resampler.weights = (1 - half..=half).map(|i| resampler.kernel(-i as f64)).collect();
        }
        resampler
    }

    /// The output sample at input time `t`.
    fn output_at(&self, t: f64) -> f32 {
        let n0 = t.floor() as i64;
        let lo = n0 - self.half as i64 + 1;
        let hi = n0 + self.half as i64;
        let mut acc = 0.0f64;
        if self.weights.is_empty() {
            for i in lo..=hi {
                acc += self.sample_at(i) * self.kernel(t - i as f64);
            }
        } else if lo >= self.base && hi < self.total_in {
            let from = (lo - self.base) as usize;
            for (x, w) in self.buf[from..from + self.weights.len()].iter().zip(&self.weights) {
                acc += *x as f64 * w;
            }
        } else {
            for (i, w) in (lo..=hi).zip(&self.weights) {
                acc += self.sample_at(i) * w;
            }
        }
        acc as f32
    }

    /// Value of the windowed-sinc kernel at lag `d` (in input samples).
    #[inline]
    fn kernel(&self, d: f64) -> f64 {
        let ad = d.abs();
        if ad > self.half as f64 {
            return 0.0;
        }
        // h(d) = sin(2π·fc·d) / (π·d);  h(0) = 2·fc.
        let h = if d == 0.0 {
            2.0 * self.fc
        } else {
            (2.0 * PI * self.fc * d).sin() / (PI * d)
        };
        // Kaiser window w(d) = I0(β·sqrt(1-(d/M)²)) / I0(β).
        let u = 1.0 - (d / self.half as f64) * (d / self.half as f64);
        let w = if u <= 0.0 {
            0.0
        } else {
            bessel_i0(self.beta * u.sqrt()) * self.inv_i0_beta
        };
        h * w
    }

    /// Fetch input sample `i` (absolute index), zero-padding outside the
    /// available range.
    #[inline]
    fn sample_at(&self, i: i64) -> f64 {
        if i < self.base || i >= self.total_in {
            0.0
        } else {
            self.buf[(i - self.base) as usize] as f64
        }
    }

    /// Produce as many output samples as possible from buffered input.
    fn produce(&mut self) {
        if self.pass_through {
            // Straight copy: every buffered sample is an output sample.
            self.out.extend_from_slice(&self.buf);
            self.buf.clear();
            self.base = self.total_in;
            return;
        }
        loop {
            let t = self.pos;
            let hi = t.floor() as i64 + self.half as i64;
            // Wait for enough real input at the tail (zero-padding is only used
            // for the warm-up on the left and during `flush` on the right).
            if hi >= self.total_in {
                break;
            }
            let y = self.output_at(t);
            self.out.push(y);
            self.pos += self.ratio;
        }
        // Drop input samples no longer reachable by any future output sample.
        let drop_until = (self.pos.floor() as i64) - self.half as i64;
        if drop_until > self.base {
            let n = ((drop_until - self.base) as usize).min(self.buf.len());
            self.buf.drain(..n);
            self.base = drop_until;
        }
    }

    /// Feed a chunk of mono `f32` samples at the input rate and return the
    /// resampled output samples produced so far (may be empty until enough
    /// input has accumulated).
    pub fn push(&mut self, samples: &[f32]) -> Vec<f32> {
        self.total_in += samples.len() as i64;
        self.buf.extend_from_slice(samples);
        self.out.clear();
        self.produce();
        std::mem::take(&mut self.out)
    }

    /// Flush any remaining input and return the final resampled samples.
    pub fn flush(&mut self) -> Vec<f32> {
        self.out.clear();
        if self.pass_through {
            self.out.extend_from_slice(&self.buf);
            self.buf.clear();
            return std::mem::take(&mut self.out);
        }
        while self.pos < self.total_in as f64 {
            let t = self.pos;
            let y = self.output_at(t);
            self.out.push(y);
            self.pos += self.ratio;
        }
        std::mem::take(&mut self.out)
    }

    /// Reset to a freshly-constructed state (keeps the kernel design).
    pub fn reset(&mut self) {
        self.buf.clear();
        self.base = 0;
        self.total_in = 0;
        self.pos = 0.0;
        self.out.clear();
    }
}

/// One-shot convenience helper: resample a whole mono `f32` slice.
pub fn resample_slice(input_rate: f32, samples: &[f32]) -> Vec<f32> {
    let mut r = Resampler::new(input_rate, TARGET_RATE);
    let mut out = r.push(samples);
    out.extend(r.flush());
    out
}

/// Downmix interleaved multi-channel `f32` samples to mono (average).
///
/// `samples` length must be a multiple of `channels`; channel 0..n are averaged
/// per frame.  `channels == 1` copies unchanged.
pub fn downmix_to_mono(samples: &[f32], channels: usize) -> Vec<f32> {
    if channels <= 1 {
        return samples.to_vec();
    }
    let frames = samples.len() / channels;
    let mut mono = Vec::with_capacity(frames);
    for f in 0..frames {
        let mut acc = 0.0f64;
        for c in 0..channels {
            acc += samples[f * channels + c] as f64;
        }
        mono.push((acc / channels as f64) as f32);
    }
    mono
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rms(s: &[f32]) -> f32 {
        let n = s.len().max(1);
        (s.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>() / n as f64).sqrt() as f32
    }

    /// A 660 Hz tone must survive, a 10 kHz tone must be crushed, when
    /// resampling 48 kHz → 3200 Hz.
    #[test]
    fn anti_alias_48k_to_3200() {
        let pi = std::f32::consts::PI;
        let sr = 48000.0f32;
        let secs = 2.0f32;
        let n = (sr * secs) as usize;
        let mut sig = vec![0.0f32; n];
        for (i, s) in sig.iter_mut().enumerate() {
            let t = i as f32 / sr;
            *s = 0.5 * (2.0 * pi * 660.0 * t).sin() + 0.5 * (2.0 * pi * 10000.0 * t).sin();
        }
        let out = resample_slice(sr, &sig);
        assert!(!out.is_empty());

        // Measure energy near 660 Hz and near the aliased image of 10 kHz.
        let out_sr = 3200.0f32;
        // Goertzel over the whole output for 660 Hz.
        let goertzel = |freq: f32| -> f32 {
            let w = 2.0 * pi * freq / out_sr;
            let coeff = 2.0 * w.cos();
            let (mut s1, mut s2) = (0.0f32, 0.0f32);
            for &x in &out {
                let s0 = x + coeff * s1 - s2;
                s2 = s1;
                s1 = s0;
            }
            let power = s1 * s1 + s2 * s2 - coeff * s1 * s2;
            (power / (out.len() as f32).powi(2)).sqrt() * 2.0
        };

        let amp660 = goertzel(660.0);
        // The 10 kHz tone folds to |10000 - 3*3200| = 400 Hz at the output.
        let amp_aliased_10k = goertzel(400.0);

        let db_660 = 20.0 * amp660.max(1e-9).log10();
        let db_10k = 20.0 * amp_aliased_10k.max(1e-9).log10();
        let rejection = db_660 - db_10k;
        eprintln!(
            "resampler: 660Hz {:.2} dBFS, aliased 10kHz {:.2} dBFS, rejection {:.2} dB",
            db_660, db_10k, rejection
        );
        assert!(amp660 > 0.3, "660 Hz tone was lost: amp={amp660}");
        assert!(
            rejection > 40.0,
            "10 kHz tone not attenuated enough: rejection={rejection} dB"
        );
    }

    #[test]
    fn pass_through_same_rate() {
        let sig: Vec<f32> = (0..1000).map(|i| ((i as f32) * 0.01).sin()).collect();
        let out = resample_slice(3200.0, &sig);
        // Length should match (within kernel warm-up tolerance).
        assert!((out.len() as i64 - sig.len() as i64).abs() <= 4);
        let _ = rms(&out);
    }

    #[test]
    fn downsample_8k_to_3200() {
        let pi = std::f32::consts::PI;
        let sr = 8000.0f32;
        let n = 8000; // 1 second at 8 kHz
        let sig: Vec<f32> = (0..n).map(|i| (2.0 * pi * 700.0 * i as f32 / sr).sin()).collect();
        let out = resample_slice(sr, &sig);
        assert!(!out.is_empty());
        // 8 kHz -> 3.2 kHz is decimation by 2.5x: ~3200 output samples.
        assert!(out.len() < n);
        assert!((out.len() as i64 - 3200).abs() <= 4);
    }
}
