//! code-smore's streaming decoder as its apps need it, on Android and on the web:
//! live copy with the time of each character, a waterfall, a lock on one pitch,
//! and no letters made out of static.

mod keying;
mod lock;
pub mod spectrum;

pub use code_smore::sim;

use std::sync::{Arc, OnceLock};

use code_smore::ml_decoder::{CwModel, SR, StreamUpdate, StreamingCwDecoder};
use code_smore::receive::ReceiveOptions;
use code_smore::resampler::Resampler;
use keying::{Keying, Mark};
use lock::Lock;
use serde_json::json;
use spectrum::Spectrum;

/// A character, when it was keyed, in seconds of audio, and at what pitch.
pub type Token = (String, f64, Option<f32>);

/// What changed with one piece of audio.
#[derive(Debug, Default)]
pub struct Copy {
    /// New characters, which stay as they are.
    pub tokens: Vec<Token>,
    /// The decoder's guess at what comes next, which may still change.
    pub guess: String,
    /// The same, with its times and pitches.
    pub guesses: Vec<Token>,
    /// New dits and dahs, as they were measured.
    pub marks: Vec<Mark>,
    /// The one that has not ended yet.
    pub down: Option<Mark>,
    /// The pitch of the last second, which is the guess's.
    pub pitch: Option<f32>,
    /// The transmission is over.
    pub end: bool,
    pub signal: bool,
    /// Of the sound, in dBFS.
    pub level: f32,
    pub wpm: Option<u32>,
    pub snr: Option<f32>,
    pub hz: Option<f32>,
    pub rst: Option<String>,
    /// 0 to 1, of this transmission.
    pub confidence: Option<f32>,
}

pub struct Receiver {
    resampler: Resampler,
    spectrum: Spectrum,
    lock: Lock,
    keying: Keying,
    decoder: StreamingCwDecoder,
    /// When the lock was last changed, in seconds.
    locked_at: f64,
}

/// What the lock's filter holds back, in seconds.
const LATE: f64 = lock::DELAY as f64 / SR as f64;

impl Receiver {
    pub fn new(rate: u32) -> Result<Self, String> {
        static MODEL: OnceLock<Result<Arc<CwModel>, String>> = OnceLock::new();
        let model = MODEL.get_or_init(|| CwModel::embedded().map(Arc::new).map_err(|e| e.to_string())).clone()?;
        let config = ReceiveOptions::default().decoder_config();
        let decoder = StreamingCwDecoder::with_config(model, SR as f32, 6.0, 1.2, 0.4, config).map_err(|e| e.to_string())?;
        let resampler = Resampler::new(rate as f32, SR as f32);
        Ok(Self { resampler, spectrum: Spectrum::new(), lock: Lock::new(), keying: Keying::new(), decoder, locked_at: 0.0 })
    }

    /// Copy only the signal at this pitch; None: whatever there is.
    pub fn lock(&mut self, hz: Option<f32>, width: f32) {
        self.lock.set(hz, width);
        self.locked_at = self.decoder.stream_time_s() as f64;
    }

    pub fn push(&mut self, samples: &[f32]) -> Copy {
        let samples = self.resampler.push(samples);
        self.spectrum.push(&samples, self.lock.hz);
        let samples = self.lock.push(&samples);
        let (marks, down) = self.keying.push(&samples, LATE, self.lock.hz, &self.spectrum);
        let update = self.decoder.push_audio(&samples);
        Copy { marks, down, ..self.copy(update) }
    }

    /// No more audio: what the decoder still has.
    pub fn finish(&mut self) -> Copy {
        // this may already release some, and the flush begins anew
        let samples = self.lock.push(&[0.0; lock::DELAY]);
        let update = self.decoder.push_audio(&samples);
        let marks = self.keying.finish(&samples, LATE, self.lock.hz, &self.spectrum);
        let mut tokens = self.copy(update).tokens;
        let (committed, confidence, _) = self.decoder.flush();
        let mut copy = self.copy(StreamUpdate { committed, confidence, message_end: true, ..Default::default() });
        tokens.append(&mut copy.tokens);
        Copy { tokens, marks, ..copy }
    }

    /// The new rows of the waterfall, `spectrum::COLUMNS` bytes each, oldest first.
    pub fn waterfall(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.spectrum.waterfall)
    }

    /// Those of the decoder's characters that are not made out of static.
    fn heard(&self, tokens: &[(String, f64)]) -> Vec<Token> {
        let mut heard = Vec::new();
        for (text, at) in tokens {
            let at = at - LATE;
            let keyed = text == " " || self.lock.hz.is_none() || at < self.locked_at || self.spectrum.keyed(at);
            if keyed && self.spectrum.near(at) {
                let hz = if text == " " { None } else { self.spectrum.pitch(at - 0.05, at + 0.3) };
                heard.push((text.clone(), at, hz));
            }
        }
        heard
    }

    fn copy(&mut self, update: StreamUpdate) -> Copy {
        let tokens = if update.committed.is_empty() { Vec::new() } else { self.heard(self.decoder.released()) };
        // the preview is everything so far, and the guess at its end
        let guess = match update.preview.strip_prefix(self.decoder.committed_text()) {
            Some(guess) if self.spectrum.near(self.decoder.stream_time_s() as f64 - 0.7) => guess.to_string(),
            _ => String::new(),
        };
        let guesses = if guess.is_empty() { Vec::new() } else { self.heard(self.decoder.preview_tokens()) };
        let signal = self.spectrum.signal();
        let metrics = update.metrics.filter(|_| signal);
        Copy {
            tokens,
            guess,
            guesses,
            marks: Vec::new(),
            down: None,
            pitch: self.spectrum.pitch(self.spectrum.now() - 1.0, self.spectrum.now()),
            end: update.message_end,
            signal,
            level: self.spectrum.level,
            wpm: metrics.as_ref().and_then(|m| m.wpm),
            snr: metrics.as_ref().and_then(|m| m.snr_db),
            hz: metrics.as_ref().and_then(|m| m.tone_hz),
            rst: metrics.and_then(|m| m.rst),
            confidence: self.decoder.mean_confidence().filter(|_| signal).map(|c| c.min(1.0)),
        }
    }
}

impl Copy {
    pub fn text(&self) -> String {
        self.tokens.iter().map(|t| t.0.as_str()).collect()
    }

    /// For an app: `Copy` in Decoder.kt, and in decoder.js.
    pub fn json(&self) -> String {
        json!({"tokens": self.tokens, "guess": self.guess, "guesses": self.guesses, "marks": self.marks, "down": self.down, "pitch": self.pitch, "end": self.end, "signal": self.signal, "level": self.level,
               "wpm": self.wpm, "snr": self.snr, "hz": self.hz, "rst": self.rst, "confidence": self.confidence})
        .to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: f32 = 16000.0;
    const CQ: &str = "-.-. --.-  -.. .  .- .. --... -..- .--.";
    const TEST: &str = "- . ... -  - . ... -  - . ... -";

    /// Added to `pcm`: keyed at 20 WPM (and `clicks`: with hard edges), from `at` seconds. One space is between characters, two between words.
    fn key(pcm: &mut [f32], code: &str, at: f32, hz: f32, loud: f32, clicks: bool) {
        let ramp = if clicks { 0.002 } else { 0.005 };
        let mut t = (at * RATE) as usize;
        for c in code.chars() {
            let units = match c { '-' => 3.0, '.' => 1.0, _ => 2.0 };
            let n = (units * 0.06 * RATE) as usize;
            if c != ' ' {
                for i in t..t + n {
                    let edge = ((i - t).min(t + n - i) as f32 / RATE / ramp).min(1.0);
                    pcm[i] += loud * edge * (std::f32::consts::TAU * hz * i as f32 / RATE).sin();
                }
                t += (0.06 * RATE) as usize;
            }
            t += n;
        }
    }

    fn static_noise(seconds: f32, loud: f32) -> Vec<f32> {
        let mut seed = 1u32;
        (0..(seconds * RATE) as usize)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                loud * (seed as f32 / u32::MAX as f32 - 0.5)
            })
            .collect()
    }

    fn receive(pcm: &[f32], lock: Option<f32>) -> (Vec<Token>, usize) {
        let mut r = Receiver::new(RATE as u32).unwrap();
        r.lock(lock, 120.0);
        let (mut tokens, mut rows) = (Vec::new(), 0);
        for piece in pcm.chunks(1600) {
            tokens.extend(r.push(piece).tokens);
            let w = r.waterfall();
            assert_eq!(w.len() % spectrum::COLUMNS, 0);
            rows += w.len() / spectrum::COLUMNS;
        }
        tokens.extend(r.finish().tokens);
        (tokens, rows)
    }

    fn text(tokens: &[Token]) -> String {
        tokens.iter().map(|t| t.0.as_str()).collect::<String>().trim().to_string()
    }

    #[test]
    fn copies_a_message_in_static_and_says_when() {
        let mut pcm = static_noise(22.0, 0.2);
        key(&mut pcm, CQ, 6.0, 700.0, 0.2, false);
        for lock in [None, Some(700.0)] {
            let (tokens, rows) = receive(&pcm, lock);
            assert_eq!(text(&tokens), "CQ DE AI7XP", "lock {lock:?}");
            assert!((tokens[0].1 - 6.0).abs() < 0.25, "{tokens:?}");
            assert!((435..=440).contains(&rows), "{rows} rows");
        }
    }

    /// When `key` would have the key down.
    fn keyed(code: &str, at: f64, unit: f64) -> Vec<(f64, f64)> {
        let (mut t, mut marks) = (at, Vec::new());
        for c in code.chars() {
            let n = unit * match c { '-' => 3.0, '.' => 1.0, _ => 2.0 };
            if c != ' ' {
                marks.push((t, t + n));
                t += unit;
            }
            t += n;
        }
        marks
    }

    #[test]
    fn marks_are_as_long_as_they_were_keyed() {
        let mut bad = Vec::new();
        for wpm in [10.0, 20.0, 30.0, 40.0] {
            // the tone is 0.1: noise of 0.1 is 20 dB below it in 500 Hz, and that of 0.3 is 10 dB
            for (noise, fade, lock) in [(0.002, false, None), (0.02, true, None), (0.1, false, None), (0.1, false, Some(700.0)), (0.3, false, None), (0.3, false, Some(700.0)), (0.0, false, None)] {
                let unit = 1.2 / wpm;
                let truth = keyed(CQ, 2.0, unit);
                let end = truth.last().unwrap().1;
                let mut pcm = static_noise(end as f32 + 3.0, noise);
                for &(from, to) in &truth {
                    for i in (from * RATE as f64) as usize..(to * RATE as f64) as usize {
                        let t = i as f64 / RATE as f64;
                        let edge = ((t - from).min(to - t) / 0.005).min(1.0) as f32;
                        // down to a third and back in four seconds
                        let loud = if fade { 0.067 + 0.033 * (t * 1.57).cos() as f32 } else { 0.1 };
                        pcm[i] += loud * edge * (std::f64::consts::TAU * 700.0 * t).sin() as f32;
                    }
                }
                let mut r = Receiver::new(RATE as u32).unwrap();
                r.lock(lock, 120.0);
                let mut marks = Vec::new();
                for piece in pcm.chunks(1600) {
                    marks.extend(r.push(piece).marks);
                }
                marks.extend(r.finish().marks);
                let hit = |a: &(f64, f64), b: &Mark| (a.0 - b.0).abs() < 0.015 && (a.1 - b.1).abs() < 0.015;
                let missed = truth.iter().filter(|t| !marks.iter().any(|m| hit(t, m))).count();
                let extra = marks.iter().filter(|m| !truth.iter().any(|t| hit(t, m))).count();
                for m in marks.iter().filter(|m| !truth.iter().any(|t| hit(t, m))) { println!("   extra {m:?} of {:.2}..{end:.2}", 2.0); }
                let bias: f64 = marks.iter().map(|m| m.1 - m.0).sum::<f64>() - truth.iter().map(|t| t.1 - t.0).sum::<f64>();
                println!("{wpm} WPM noise {noise} fade {fade} lock {lock:?}: {missed} missed, {extra} extra of {}; {:.1} ms each", truth.len(), bias * 1000.0 / truth.len() as f64);
                if missed + extra > 0 {
                    bad.push((wpm, noise, fade, lock, missed, extra));
                }
            }
        }
        assert!(bad.is_empty(), "{bad:?}");
    }

    #[test]
    fn guesses_come_early_and_say_when() {
        let mut pcm = static_noise(16.0, 0.02);
        key(&mut pcm, CQ, 2.0, 700.0, 0.2, false);
        let mut r = Receiver::new(RATE as u32).unwrap();
        let (mut sure, mut guessed) = (Vec::<Token>::new(), Vec::<(Token, f64)>::new());
        for (i, piece) in pcm.chunks(1600).enumerate() {
            let copy = r.push(piece);
            sure.extend(copy.tokens);
            let after = sure.last().map_or(0.0, |t| t.1);
            assert!(copy.guesses.iter().all(|g| g.1 > after), "{:?} after {after}", copy.guesses);
            for g in copy.guesses {
                if g.0 != " " && !guessed.iter().any(|(t, _)| t.0 == g.0 && (t.1 - g.1).abs() < 0.1) {
                    guessed.push((g, (i + 1) as f64 / 10.0));
                }
            }
        }
        assert_eq!(text(&sure), "CQ DE AI7XP");
        for t in sure.iter().filter(|t| t.0 != " ") {
            let (_, seen) = guessed.iter().find(|(g, _)| g.0 == t.0 && (g.1 - t.1).abs() < 0.1).unwrap_or_else(|| panic!("{t:?} was not guessed"));
            assert!(seen - t.1 < 1.5, "{t:?} guessed only at {seen}");
        }
    }

    #[test]
    fn the_end_is_copied_wherever_it_falls() {
        // one of these is where the decoder commits a window with the last push
        for tenths in 118..=122 {
            let mut pcm = static_noise(tenths as f32 / 10.0, 0.02);
            key(&mut pcm, "-.-. --.-  -.. .  -.-", 3.0, 600.0, 0.2, false);
            assert_eq!(text(&receive(&pcm, None).0).replace(' ', ""), "CQDEK", "{tenths}");
        }
    }

    #[test]
    fn static_and_silence_are_not_text() {
        for noise in [0.0, 0.01, 0.9] {
            for lock in [None, Some(500.0), Some(900.0)] {
                assert_eq!(text(&receive(&static_noise(20.0, noise), lock).0), "", "noise {noise}, lock {lock:?}");
            }
        }
    }

    #[test]
    fn static_has_no_marks() {
        let mut r = Receiver::new(RATE as u32).unwrap();
        for piece in static_noise(20.0, 0.3).chunks(1600) {
            let copy = r.push(piece);
            assert!(copy.marks.is_empty() && copy.down.is_none(), "{copy:?}");
        }
        assert!(r.finish().marks.is_empty());
    }

    #[test]
    fn a_lock_picks_one_of_two_stations() {
        let mut pcm = static_noise(22.0, 0.02);
        key(&mut pcm, CQ, 6.0, 550.0, 0.1, false);
        key(&mut pcm, TEST, 6.3, 850.0, 0.2, false);
        assert_eq!(text(&receive(&pcm, Some(550.0)).0), "CQ DE AI7XP");
        assert_eq!(text(&receive(&pcm, Some(850.0)).0), "TEST TEST TEST");
    }

    #[test]
    fn two_stations_in_turn_are_told_apart() {
        // one of them 12 dB louder, as one's own sidetone may be
        for (a, b) in [(0.2, 0.2), (0.4, 0.1), (0.1, 0.4)] {
            let mut pcm = static_noise(50.0, 0.02);
            key(&mut pcm, CQ, 3.0, 500.0, a, false);
            key(&mut pcm, TEST, 13.5, 720.0, b, false);
            key(&mut pcm, CQ, 24.0, 500.0, a, false);
            key(&mut pcm, TEST, 34.5, 720.0, b, false);
            let (tokens, _) = receive(&pcm, None);
            let of = |hz: f32| {
                let its = tokens.iter().filter(|t| t.2.is_some_and(|p| (p - hz).abs() < 20.0));
                its.map(|t| t.0.as_str()).collect::<String>()
            };
            println!("{a} {b}: {}", text(&tokens));
            assert_eq!((of(500.0).as_str(), of(720.0).as_str()), ("CQDEAI7XPCQDEAI7XP", "TESTTESTTESTTESTTESTTEST"), "{a} {b}");
        }
    }

    #[test]
    fn key_clicks_of_a_neighbour_are_not_the_locked_station() {
        let mut pcm = static_noise(6.0, 0.004);
        key(&mut pcm, "..... ..... .....", 0.5, 460.0, 0.2, true);
        key(&mut pcm, "-.-", 1.0, 950.0, 0.05, false);
        let mut r = Receiver::new(RATE as u32).unwrap();
        r.lock(Some(950.0), 120.0);
        r.push(&pcm);
        assert!(r.spectrum.keyed(1.0) && r.spectrum.keyed(1.4));
        for at in [0.4, 2.0, 2.3, 3.0] {
            assert!(!r.spectrum.keyed(at), "at {at}");
        }
    }

    #[test]
    fn simulated_normal_band_populates_multi_region_waterfall_and_copies_locked() {
        let mut sim = sim::BandSim::new(RATE as u32, sim::SimPreset::Normal, 2025);
        let total_samples = RATE as usize * 22;
        let mut pcm = vec![0.0f32; total_samples];
        sim.fill_f32(&mut pcm);

        // Pass 1 (unlocked): verify the waterfall shows strong signal activity
        // in both separated sub-band regions (low 430–570 Hz and high
        // 830–970 Hz) while the middle gap (640–760 Hz) stays quiet.
        let mut r = Receiver::new(RATE as u32).unwrap();
        let mut wf = Vec::new();
        for piece in pcm.chunks(1600) {
            let _ = r.push(piece);
            wf.extend(r.waterfall());
        }
        let rows = wf.len() / spectrum::COLUMNS;
        assert!(rows > 400, "expected >400 waterfall rows, got {rows}");

        let col_of = |hz: f32| -> usize {
            ((hz - 300.0) / spectrum::STEP)
                .round()
                .clamp(0.0, (spectrum::COLUMNS - 1) as f32) as usize
        };
        let mut col_sum = vec![0u64; spectrum::COLUMNS];
        for row in wf.chunks_exact(spectrum::COLUMNS) {
            for (c, &v) in row.iter().enumerate() {
                col_sum[c] += v as u64;
            }
        }

        let region_peak = |lo_hz: f32, hi_hz: f32| -> (f32, u64) {
            let (c0, c1) = (col_of(lo_hz), col_of(hi_hz));
            let (best_c, best_v) = (c0..=c1)
                .map(|c| (c, col_sum[c]))
                .max_by_key(|&(_, v)| v)
                .unwrap();
            (300.0 + best_c as f32 * spectrum::STEP, best_v)
        };

        let (low_hz, low_energy) = region_peak(430.0, 570.0);
        let (mid_hz, mid_energy) = region_peak(640.0, 760.0);
        let (high_hz, high_energy) = region_peak(830.0, 970.0);
        assert!(
            low_energy > 5_000 && high_energy > 5_000,
            "expected active waterfall peaks in low and high subbands: low=({low_hz} Hz, {low_energy}), high=({high_hz} Hz, {high_energy})"
        );
        assert!(
            mid_energy * 3 < low_energy.min(high_energy),
            "expected middle gap (640–760 Hz) to stay quiet vs active subbands: low=({low_hz} Hz, {low_energy}), mid=({mid_hz} Hz, {mid_energy}), high=({high_hz} Hz, {high_energy})"
        );

        // Pass 2 (pitch-locked on the low sub-band station): copies clean CW tokens.
        let (tokens, _) = receive(&pcm, Some(low_hz));
        let decoded = text(&tokens);
        assert!(
            decoded.contains("CQ") || decoded.contains("DE"),
            "expected recognizable CW copy when locked on {low_hz} Hz, got: {decoded:?}"
        );
    }
}
