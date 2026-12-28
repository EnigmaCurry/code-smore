//! code-smore's streaming decoder as the Android app needs it: live copy with
//! the time of each character, a waterfall, a lock on one pitch, and no letters
//! made out of static. And its JNI face.

mod lock;
mod spectrum;

use std::sync::{Arc, OnceLock};

use code_smore::ml_decoder::{CwModel, SR, StreamUpdate, StreamingCwDecoder};
use code_smore::receive::ReceiveOptions;
use code_smore::resampler::Resampler;
use jni::JNIEnv;
use jni::objects::{JClass, JShortArray};
use jni::sys::{jbyteArray, jfloat, jint, jlong, jstring};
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
        Ok(Self { resampler, spectrum: Spectrum::new(), lock: Lock::new(), decoder, locked_at: 0.0 })
    }

    /// Copy only the signal at this pitch; None: whatever there is.
    pub fn lock(&mut self, hz: Option<f32>, width: f32) {
        self.lock.set(hz, width);
        self.locked_at = self.decoder.stream_time_s() as f64;
    }

    pub fn push(&mut self, samples: &[f32]) -> Copy {
        let samples = self.resampler.push(samples);
        self.spectrum.push(&samples, self.lock.hz);
        let update = self.decoder.push_audio(&self.lock.push(&samples));
        self.copy(update)
    }

    /// No more audio: what the decoder still has.
    pub fn finish(&mut self) -> Copy {
        self.decoder.push_audio(&self.lock.push(&[0.0; lock::DELAY]));
        let (committed, confidence, _) = self.decoder.flush();
        self.copy(StreamUpdate { committed, confidence, message_end: true, ..Default::default() })
    }

    /// The new rows of the waterfall, `spectrum::COLUMNS` bytes each, oldest first.
    pub fn waterfall(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.spectrum.waterfall)
    }

    fn copy(&mut self, update: StreamUpdate) -> Copy {
        let mut tokens = Vec::new();
        if !update.committed.is_empty() {
            for (text, at) in self.decoder.released() {
                let at = at - LATE;
                let keyed = text == " " || self.lock.hz.is_none() || at < self.locked_at || self.spectrum.keyed(at);
                if keyed && self.spectrum.near(at) {
                    let hz = if text == " " { None } else { self.spectrum.pitch(at - 0.05, at + 0.3) };
                    tokens.push((text.clone(), at, hz));
                }
            }
        }
        // the preview is everything so far, and the guess at its end
        let guess = match update.preview.strip_prefix(self.decoder.committed_text()) {
            Some(guess) if self.spectrum.near(self.decoder.stream_time_s() as f64 - 0.7) => guess.to_string(),
            _ => String::new(),
        };
        let signal = self.spectrum.signal();
        let metrics = update.metrics.filter(|_| signal);
        Copy {
            tokens,
            guess,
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

    fn json(&self) -> String {
        json!({"tokens": self.tokens, "guess": self.guess, "pitch": self.pitch, "end": self.end, "signal": self.signal, "level": self.level,
               "wpm": self.wpm, "snr": self.snr, "hz": self.hz, "rst": self.rst, "confidence": self.confidence})
        .to_string()
    }
}

// -- JNI: class Decoder. A handle is a Box<Receiver>; the app uses it from one thread at a time. --

/// Neither an error nor a panic must cross into Java, except as an exception.
fn guarded<T>(env: &mut JNIEnv, failed: T, f: impl FnOnce(&mut JNIEnv) -> Result<T, String>) -> T {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(env)));
    match result.unwrap_or_else(|_| Err("the decoder failed".into())) {
        Ok(value) => value,
        Err(why) => {
            let _ = env.throw_new("java/lang/IllegalStateException", why);
            failed
        }
    }
}

/// # Safety
/// `handle` is from `open`, and not yet closed.
unsafe fn receiver<'a>(handle: jlong) -> Result<&'a mut Receiver, String> {
    unsafe { (handle as *mut Receiver).as_mut() }.ok_or_else(|| "closed".into())
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_enigmacurry_code_1smore_Decoder_open(mut env: JNIEnv, _: JClass, rate: jint) -> jlong {
    guarded(&mut env, 0, |_| Ok(Box::into_raw(Box::new(Receiver::new(rate as u32)?)) as jlong))
}

/// # Safety
/// `handle` is from `open`, and not yet closed.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_com_enigmacurry_code_1smore_Decoder_push(
    mut env: JNIEnv, _: JClass, handle: jlong, pcm: JShortArray, count: jint,
) -> jstring {
    guarded(&mut env, std::ptr::null_mut(), |env| {
        let receiver = unsafe { receiver(handle) }?;
        let mut samples = vec![0i16; count.max(0) as usize];
        env.get_short_array_region(&pcm, 0, &mut samples).map_err(|e| e.to_string())?;
        let samples: Vec<f32> = samples.iter().map(|&s| s as f32 / 32768.0).collect();
        let copy = receiver.push(&samples).json();
        Ok(env.new_string(copy).map_err(|e| e.to_string())?.into_raw())
    })
}

/// # Safety
/// `handle` is from `open`, and not yet closed.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_com_enigmacurry_code_1smore_Decoder_waterfall(mut env: JNIEnv, _: JClass, handle: jlong) -> jbyteArray {
    guarded(&mut env, std::ptr::null_mut(), |env| {
        let rows = unsafe { receiver(handle) }?.waterfall();
        Ok(env.byte_array_from_slice(&rows).map_err(|e| e.to_string())?.into_raw())
    })
}

/// # Safety
/// `handle` is from `open`, and not yet closed. `hz` 0: no lock.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_com_enigmacurry_code_1smore_Decoder_lock(
    mut env: JNIEnv, _: JClass, handle: jlong, hz: jfloat, width: jfloat,
) {
    guarded(&mut env, (), |_| {
        unsafe { receiver(handle) }?.lock((hz > 0.0).then_some(hz), width);
        Ok(())
    })
}

/// # Safety
/// `handle` is from `open`, and not used again.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_com_enigmacurry_code_1smore_Decoder_close(mut env: JNIEnv, _: JClass, handle: jlong) -> jstring {
    guarded(&mut env, std::ptr::null_mut(), |env| {
        if handle == 0 {
            return Err("closed".into());
        }
        let copy = unsafe { Box::from_raw(handle as *mut Receiver) }.finish().json();
        Ok(env.new_string(copy).map_err(|e| e.to_string())?.into_raw())
    })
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

    #[test]
    fn static_and_silence_are_not_text() {
        for noise in [0.0, 0.01, 0.9] {
            for lock in [None, Some(500.0), Some(900.0)] {
                assert_eq!(text(&receive(&static_noise(20.0, noise), lock).0), "", "noise {noise}, lock {lock:?}");
            }
        }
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
}
