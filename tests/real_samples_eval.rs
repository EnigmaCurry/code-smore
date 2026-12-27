//! End-to-end evaluation of the embedded (compiled-in) ML CW decoder.
//!
//! * The embedded Blackwell Run-3 `smore_cw_v1.bin` model (f16, 45-class vocab,
//!   3200 Hz) loads without any external file.
//! * Pure silence / low-amplitude / white noise must decode to *nothing* (zero
//!   hallucinated characters).
//! * Real IC-7300 recordings are decoded and scored with character error rate
//!   (CER) against their ground-truth transcripts.
//!
//! Full-file accuracy assertions run in `--release` only; debug `cargo test`
//! exercises a fast 12-second slice per recording so the suite stays snappy.

use std::path::Path;
use std::sync::Arc;

use code_smore::file::read_audio_file;
use code_smore::ml_decoder::{
    CwModel, DecoderConfig, StreamingCwDecoder, EMBEDDED_MODEL_BYTES, N_CLASSES, SR,
};

fn sample_path(rel: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(rel)
        .to_str()
        .unwrap()
        .to_string()
}

fn embedded_model() -> Arc<CwModel> {
    Arc::new(CwModel::embedded().expect("embedded model loads"))
}

// --------------------------------------------------------------------------- //
// Text metrics (mirrors ml/metrics.py)
// --------------------------------------------------------------------------- //

/// Characters the decoder can emit (the `ml/spec.py` vocabulary, minus the CTC
/// `<blank>`; space is handled by the whitespace branch below).
const KEEP: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,?/-=+";

/// Uppercase, collapse whitespace runs, strip, and drop characters outside the
/// decoder vocabulary (mirrors `ml/metrics.py::normalize_text`).
fn normalize_text(s: &str) -> String {
    let mut out = String::new();
    let mut in_space = false;
    for ch in s.to_uppercase().chars() {
        if ch.is_whitespace() {
            if !in_space && !out.is_empty() {
                out.push(' ');
            }
            in_space = true;
            continue;
        }
        if KEEP.contains(ch) {
            out.push(ch);
            in_space = false;
        }
    }
    out.trim().to_string()
}

/// Character-level Levenshtein distance.
fn levenshtein(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let n = a.len();
    let m = b.len();
    if n == 0 {
        return m;
    }
    if m == 0 {
        return n;
    }
    let mut prev: Vec<usize> = (0..=m).collect();
    let mut cur = vec![0usize; m + 1];
    for i in 1..=n {
        cur[0] = i;
        for j in 1..=m {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            cur[j] = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[m]
}

/// Character error rate over the normalised strings (0..1; an empty reference
/// reports the count of hallucinated characters, mirroring `ml/metrics.py`).
fn cer(reference: &str, hypothesis: &str) -> f64 {
    let r = normalize_text(reference);
    let h = normalize_text(hypothesis);
    if r.is_empty() {
        return if h.is_empty() { 0.0 } else { h.chars().count() as f64 };
    }
    levenshtein(&r, &h) as f64 / r.chars().count() as f64
}

// --------------------------------------------------------------------------- //
// Decode helpers
// --------------------------------------------------------------------------- //

/// Run the streaming decoder over `samples` at their native sample rate, with
/// the *default* receive gates (confidence 0.35, quiet-window skip 4 dB) so this
/// test verifies those thresholds do not degrade real-sample accuracy.
fn decode_pcm(model: &Arc<CwModel>, samples: &[f32], sample_rate: u32) -> String {
    let mut decoder = StreamingCwDecoder::with_config(
        Arc::clone(model),
        sample_rate as f32,
        6.0,
        1.2,
        0.4,
        DecoderConfig::default(),
    )
    .expect("streaming decoder");
    let chunk = ((sample_rate as f32) * 0.5) as usize;
    for c in samples.chunks(chunk.max(1)) {
        let _update = decoder.push_audio(c);
    }
    decoder.flush();
    decoder.committed_text().trim().to_string()
}

fn decode_file(model: &Arc<CwModel>, path: &str) -> String {
    let audio = read_audio_file(path).expect("read audio file");
    decode_pcm(model, &audio.samples, audio.sample_rate)
}

// --------------------------------------------------------------------------- //
// Embedded model load
// --------------------------------------------------------------------------- //

#[test]
fn embedded_model_loads() {
    assert_eq!(SR, 3200);
    assert_eq!(N_CLASSES, 45);
    // The trained weights are the f16 export (dtype field == 1 in the SMCW
    // header, at byte offset 8: magic(4) + version(4)).
    assert_eq!(EMBEDDED_MODEL_BYTES.len(), 838_439);
    let dtype = u32::from_le_bytes(EMBEDDED_MODEL_BYTES[8..12].try_into().unwrap());
    assert_eq!(dtype, 1, "embedded model must be the f16 export");

    let model = embedded_model();
    // A short forward pass must run end-to-end without panicking.
    let pcm = vec![0.0f32; SR as usize / 2];
    let (_t, log_probs) = model.forward_pcm(&pcm).expect("forward pass");
    assert_eq!(log_probs.len() % N_CLASSES, 0);
    assert!(!log_probs.is_empty());
}

// --------------------------------------------------------------------------- //
// Silence / noise resilience (zero hallucinated characters)
// --------------------------------------------------------------------------- //

#[test]
fn silence_and_noise_decode_empty() {
    let model = embedded_model();
    let secs = 6.0f32;
    let n = (secs * SR as f32) as usize;

    // Deterministic xorshift32 white noise (small amplitude).
    let mut state: u32 = 0x1234_5678;
    let mut next_noise = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        (state as f32 / u32::MAX as f32) * 2.0 - 1.0
    };
    let white: Vec<f32> = (0..n).map(|_| next_noise() * 0.01).collect();

    // A very low-amplitude noise floor (near-silence, not a real CW tone).
    let low: Vec<f32> = (0..n).map(|_| next_noise() * 1e-4).collect();

    // Exact digital silence.
    let zeros = vec![0.0f32; n];

    for (name, pcm) in [("zeros", zeros), ("low-noise", low), ("white-noise", white)] {
        let text = decode_pcm(&model, &pcm, SR);
        assert_eq!(text, "", "{name} hallucinated {text:?}");
    }
}

// --------------------------------------------------------------------------- //
// Metrics sanity checks
// --------------------------------------------------------------------------- //

#[test]
fn cer_metrics() {
    assert_eq!(levenshtein("kitten", "sitting"), 3);
    assert_eq!(levenshtein("", "abc"), 3);
    assert_eq!(levenshtein("abc", ""), 3);
    assert_eq!(levenshtein("abc", "abc"), 0);
    // "A BEE" (5 chars) vs "ABEE" (4 chars): delete one space.
    assert!((cer("A BEE", "ABEE") - 0.2).abs() < 1e-9);
    assert_eq!(cer("", ""), 0.0);
    // Empty reference reports the count of hallucinated characters.
    assert_eq!(cer("", "XYZ"), 3.0);
}

// --------------------------------------------------------------------------- //
// Real IC-7300 recordings
// --------------------------------------------------------------------------- //

const STRAIGHT_KEY_REF: &str = "THEN HE THOUGHT ANOTHER LONG TIME, AND SAID AND THE ONLY REASON FOR BEING A BEE THAT I KNOW OF IS MAKING HONEY.";
const PADDLE_REF: &str = "ONE DAY WHEN HE WAS OUT WALKING, HE CAME TO AN OPEN PLACE IN THE MIDDLE OF THE FOREST, AND IN THE MIDDLE OF THIS PLACE WAS A LARGE OAK TREE.";
const PADDLE_20WPM_REF: &str = "HE [.---.] EEEEE HE WAS GETTING RATHER TIRED BY THIS TIME, SO THAT IS WHY HE SANG A COMPLAINING SONG.";
const INDIRECT_REF: &str = "HERE IS EDWARD BEAR, COMING DOWNSTAIRS NOW, BUMP, BUMP, BUMP, ON THE BAQ K OW EEEEEEE BACK OF HIS HEAD, BEHIND CHRISTOPHER ROBIN.";

/// Full-file accuracy is asserted only in `--release`; debug `cargo test`
/// exercises a fast 12-second slice per recording so the suite stays snappy.
#[test]
fn real_samples_eval() {
    let model = embedded_model();
    let cases: &[(&str, &str, f64)] = &[
        ("sample/straight-key-sample.flac", STRAIGHT_KEY_REF, 0.10),
        ("sample/paddle-sample.flac", PADDLE_REF, 0.10),
        ("sample/paddle-sample-20wpm.flac", PADDLE_20WPM_REF, 0.15),
        ("sample/indirect-sample.flac", INDIRECT_REF, 0.18),
    ];

    for (rel, reference, max_cer) in cases {
        if cfg!(debug_assertions) {
            // Fast 12-second slice decode (no accuracy assertion) in debug.
            let audio = read_audio_file(&sample_path(rel)).expect("read audio file");
            let slice_len = (audio.sample_rate as usize * 12).min(audio.samples.len());
            let text = decode_pcm(&model, &audio.samples[..slice_len], audio.sample_rate);
            eprintln!("{rel} (12s slice): {text:?}");
        } else {
            // Full-file decode + CER accuracy assertion in release.
            let hyp = decode_file(&model, &sample_path(rel));
            let c = cer(reference, &hyp);
            eprintln!("{rel}: CER={c:.4} (max {max_cer})");
            eprintln!("  ref: {reference}");
            eprintln!("  hyp: {hyp}");
            assert!(
                c <= *max_cer,
                "{rel}: CER {c:.4} exceeds allowed {max_cer}"
            );
        }
    }
}
