//! End-to-end evaluation of the embedded (compiled-in) ML CW decoder.
//!
//! * The embedded Blackwell Run-5c (`v5c_best`) `smore_cw_v1.bin` model (f16, 46-class vocab
//!   including the Brass Knuckle Gang proper Roger `"R~"` token, 3200 Hz) loads
//!   without any external file.
//! * Pure silence / low-amplitude / white noise / narrowband CW-filter noise
//!   must decode to *nothing* (zero hallucinated characters).
//! * Real IC-7300 recordings are decoded and scored with character error rate
//!   (CER) against their ground-truth transcripts.
//! * A synthesised proper-Roger (long-dah `"R~"`) message is distinguished from
//!   an ordinary `"R"`.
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
fn decode_pcm_cfg(
    model: &Arc<CwModel>,
    samples: &[f32],
    sample_rate: u32,
    cfg: DecoderConfig,
) -> String {
    let mut decoder = StreamingCwDecoder::with_config(
        Arc::clone(model),
        sample_rate as f32,
        6.0,
        1.2,
        0.4,
        cfg,
    )
    .expect("streaming decoder");
    let chunk = ((sample_rate as f32) * 0.5) as usize;
    for c in samples.chunks(chunk.max(1)) {
        let _update = decoder.push_audio(c);
    }
    decoder.flush();
    decoder.committed_text().trim().to_string()
}

fn decode_pcm(model: &Arc<CwModel>, samples: &[f32], sample_rate: u32) -> String {
    decode_pcm_cfg(model, samples, sample_rate, DecoderConfig::default())
}

fn decode_file(model: &Arc<CwModel>, path: &str) -> String {
    let audio = read_audio_file(path).expect("read audio file");
    decode_pcm(model, &audio.samples, audio.sample_rate)
}

/// Rescale `x` to a fixed RMS amplitude.
fn scale_rms(x: &[f32], target: f32) -> Vec<f32> {
    let rms = (x.iter().map(|v| v * v).sum::<f32>() / x.len().max(1) as f32)
        .sqrt()
        .max(1e-9);
    let k = target / rms;
    x.iter().map(|v| v * k).collect()
}

// --------------------------------------------------------------------------- //
// Embedded model load
// --------------------------------------------------------------------------- //

#[test]
fn embedded_model_loads() {
    assert_eq!(SR, 3200);
    assert_eq!(N_CLASSES, 46);
    // The trained weights are the f16 export (dtype field == 1 in the SMCW
    // header, at byte offset 8: magic(4) + version(4)).
    assert_eq!(EMBEDDED_MODEL_BYTES.len(), 838_831);
    let dtype = u32::from_le_bytes(EMBEDDED_MODEL_BYTES[8..12].try_into().unwrap());
    assert_eq!(dtype, 1, "embedded model must be the f16 export");

    let model = embedded_model();
    // The 46-class vocabulary ends with the Brass Knuckle Gang proper Roger.
    assert_eq!(model.n_classes(), 46, "embedded vocab_len");
    assert_eq!(model.vocab().len(), 46);
    assert_eq!(model.vocab()[45], "R~");
    assert_eq!(model.token_text(45), "R~");
    // A short forward pass must run end-to-end without panicking.
    let pcm = vec![0.0f32; SR as usize / 2];
    let (_t, log_probs) = model.forward_pcm(&pcm).expect("forward pass");
    assert_eq!(log_probs.len() % N_CLASSES, 0);
    assert!(!log_probs.is_empty());
}

// --------------------------------------------------------------------------- //
// Silence / noise resilience (zero hallucinated characters)
// --------------------------------------------------------------------------- //

/// The four silence/noise clips used by both the default and click-filter
/// zero-hallucination tests (deterministic xorshift32 noise).
fn silence_and_noise_cases() -> Vec<(&'static str, Vec<f32>)> {
    let secs = 6.0f32;
    let n = (secs * SR as f32) as usize;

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

    // 250 Hz narrowband CW-filter noise: a Butterworth bandpass (centred at
    // 700 Hz, 250 Hz wide) of white noise, normalised to a fixed RMS.  This is
    // the IC-705 "250 Hz" DSP CW-filter hump the Run-5c (`v5c_best`) model is trained to reject.
    let mut bp = code_smore::filter::BandpassFilter::new(2, 700.0, 250.0, SR as f64).unwrap();
    let white_f64: Vec<f64> = (0..n).map(|_| next_noise() as f64).collect();
    let narrow: Vec<f32> = bp
        .apply(&white_f64)
        .into_iter()
        .map(|x| x as f32)
        .collect();
    let narrow = scale_rms(&narrow, 0.05);

    vec![
        ("zeros", zeros),
        ("low-noise", low),
        ("white-noise", white),
        ("narrowband-250hz", narrow),
    ]
}

#[test]
fn silence_and_noise_decode_empty() {
    let model = embedded_model();
    for (name, pcm) in silence_and_noise_cases() {
        let text = decode_pcm(&model, &pcm, SR);
        assert_eq!(text, "", "{name} hallucinated {text:?}");
    }
}

#[test]
fn click_filter_silence_and_noise_decode_empty() {
    let model = embedded_model();
    let cfg = DecoderConfig {
        click_filter: true,
        ..DecoderConfig::default()
    };
    for (name, pcm) in silence_and_noise_cases() {
        let text = decode_pcm_cfg(&model, &pcm, SR, cfg.clone());
        assert_eq!(text, "", "{name} hallucinated {text:?} with click_filter");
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

// --------------------------------------------------------------------------- //
// Brass Knuckle Gang proper Roger (long-dah R) vs ordinary R
// --------------------------------------------------------------------------- //

/// One Morse code element: a dit (1 unit), a dah (3 units), or the Brass
/// Knuckle Gang proper-Roger long dah (a fixed 2.0 s key-down).
#[derive(Clone, Copy)]
enum El {
    Dit,
    Dah,
    LongDah,
}

impl El {
    fn seconds(self, unit: f32) -> f32 {
        match self {
            El::Dit => unit,
            El::Dah => 3.0 * unit,
            El::LongDah => 2.0,
        }
    }
}

/// Morse element sequence for a message token (letters, digits, or `"R~"`).
fn morse_elements(token: &str) -> &'static [El] {
    use El::{Dah, Dit, LongDah};
    match token {
        "R" => &[Dit, Dah, Dit][..],
        "R~" => &[Dit, LongDah, Dit][..],
        "D" => &[Dah, Dit, Dit][..],
        "E" => &[Dit][..],
        "W" => &[Dit, Dah, Dah][..],
        "Q" => &[Dah, Dah, Dit, Dah][..],
        "S" => &[Dit, Dit, Dit][..],
        "H" => &[Dit, Dit, Dit, Dit][..],
        "7" => &[Dah, Dah, Dit, Dit, Dit][..],
        "1" => &[Dit, Dah, Dah, Dah, Dah][..],
        "2" => &[Dit, Dit, Dah, Dah, Dah][..],
        "A" => &[Dit, Dah][..],
        "B" => &[Dah, Dit, Dit, Dit][..],
        "C" => &[Dah, Dit, Dah, Dit][..],
        "K" => &[Dah, Dit, Dah][..],
        _ => &[][..],
    }
}

/// Build the keying timeline for `words` at `wpm`: a list of
/// (duration-seconds, key-down?) pairs.
fn cw_timeline(words: &[&[&str]], wpm: f32) -> Vec<(f32, bool)> {
    let unit = 1.2 / wpm; // dit duration in seconds
    let mut timeline: Vec<(f32, bool)> = Vec::new();
    for (wi, word) in words.iter().enumerate() {
        for (ci, &token) in word.iter().enumerate() {
            for (ei, &el) in morse_elements(token).iter().enumerate() {
                if ei > 0 {
                    timeline.push((unit, false)); // intra-character gap
                }
                timeline.push((el.seconds(unit), true));
            }
            if ci + 1 < word.len() {
                timeline.push((3.0 * unit, false)); // inter-character gap
            }
        }
        if wi + 1 < words.len() {
            timeline.push((7.0 * unit, false)); // inter-word gap
        }
    }
    timeline
}

/// Render a keying timeline as a clean tone with raised-cosine keying ramps
/// (no noise, no padding).
fn render_cw(timeline: &[(f32, bool)], tone_hz: f32, sr: u32, ramp_s: f32) -> Vec<f32> {
    let samples = |s: f32| (s * sr as f32).round() as usize;
    let ramp = samples(ramp_s);
    let mut pcm: Vec<f32> = Vec::with_capacity(timeline.iter().map(|&(d, _)| samples(d)).sum());
    let two_pi = 2.0 * std::f32::consts::PI;
    for &(dur, keyed) in timeline {
        let n = samples(dur);
        if !keyed {
            pcm.resize(pcm.len() + n, 0.0);
            continue;
        }
        for i in 0..n {
            let env = if ramp > 0 && i < ramp {
                0.5 * (1.0 - (i as f32 / ramp as f32 * std::f32::consts::PI).cos())
            } else if ramp > 0 && i >= n.saturating_sub(ramp) {
                let j = n - 1 - i;
                0.5 * (1.0 - (j as f32 / ramp as f32 * std::f32::consts::PI).cos())
            } else {
                1.0
            };
            pcm.push(env * (two_pi * tone_hz * i as f32 / sr as f32).sin());
        }
    }
    pcm
}

/// Add deterministic white noise at `snr_db` below the unit tone.
fn add_noise(pcm: &mut [f32], snr_db: f32) {
    let noise_rms = 0.5f32.sqrt() / 10f32.powf(snr_db / 20.0);
    let k = noise_rms * 3.0f32.sqrt(); // uniform [-1,1] → target RMS
    let mut state: u32 = 0xDEAD_BEEF;
    for s in pcm {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        let u = state as f32 / u32::MAX as f32 * 2.0 - 1.0;
        *s += u * k;
    }
}

/// Synthesise a CW message (space-separated words, each a sequence of tokens)
/// at 3200 Hz: a `tone_hz` carrier at `wpm`, with `ramp_s` raised-cosine keying
/// ramps, and white noise added at `snr_db` below the unit-amplitude tone.
fn synth_cw(
    words: &[&[&str]],
    wpm: f32,
    tone_hz: f32,
    sr: u32,
    ramp_s: f32,
    snr_db: f32,
) -> Vec<f32> {
    let mut timeline = cw_timeline(words, wpm);
    timeline.push((0.5, false)); // trailing silence
    let mut pcm = render_cw(&timeline, tone_hz, sr, ramp_s);
    add_noise(&mut pcm, snr_db);
    pcm
}

/// A clean keyed-tone segment (no noise, no trailing silence), used to splice
/// multi-tone clips.
fn synth_cw_segment(
    words: &[&[&str]],
    wpm: f32,
    tone_hz: f32,
    sr: u32,
    ramp_s: f32,
) -> Vec<f32> {
    render_cw(&cw_timeline(words, wpm), tone_hz, sr, ramp_s)
}

/// Two stations in one clip: `DE K7SHR K` @ 576 Hz, a 0.6 s gap, then
/// `K7SHR DE AC2K` @ 726 Hz — a +150 Hz pitch jump inside the clip — with the
/// floor noise added over the whole thing.
fn synth_cw_pitch_jump(wpm: f32, sr: u32, ramp_s: f32, snr_db: f32) -> Vec<f32> {
    let first = synth_cw_segment(
        &[&["D", "E"][..], &["K", "7", "S", "H", "R"][..], &["K"][..]],
        wpm,
        576.0,
        sr,
        ramp_s,
    );
    let second = synth_cw_segment(
        &[&["K", "7", "S", "H", "R"][..], &["D", "E"][..], &["A", "C", "2", "K"][..]],
        wpm,
        726.0,
        sr,
        ramp_s,
    );
    let gap = (0.6 * sr as f32).round() as usize;
    let mut pcm = first;
    pcm.resize(pcm.len() + gap, 0.0);
    pcm.extend_from_slice(&second);
    pcm.resize(pcm.len() + (0.5 * sr as f32).round() as usize, 0.0);
    add_noise(&mut pcm, snr_db);
    pcm
}

/// Synthesise a CW message with a short broadband noise burst (a "key click")
/// at each key-down leading/trailing edge, then the floor noise.
fn synth_cw_with_clicks(
    words: &[&[&str]],
    wpm: f32,
    tone_hz: f32,
    ramp_s: f32,
    snr_db: f32,
    click_s: f32,
    click_amp: f32,
) -> Vec<f32> {
    let timeline = cw_timeline(words, wpm);
    let mut pcm = render_cw(&timeline, tone_hz, SR, ramp_s);
    let click_n = (click_s * SR as f32).round() as usize;
    let mut state: u32 = 0xC0FFEE;
    let mut idx = 0usize;
    for &(dur, keyed) in &timeline {
        let n = (dur * SR as f32).round() as usize;
        if keyed && click_n > 0 {
            let end = idx + n;
            for sample in &mut pcm[idx..(idx + click_n).min(end)] {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                let u = state as f32 / u32::MAX as f32 * 2.0 - 1.0;
                *sample += u * click_amp;
            }
            let lo = end.saturating_sub(click_n);
            for sample in &mut pcm[lo..end] {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                let u = state as f32 / u32::MAX as f32 * 2.0 - 1.0;
                *sample += u * click_amp;
            }
        }
        idx += n;
    }
    pcm.resize(pcm.len() + (0.5 * SR as f32).round() as usize, 0.0);
    add_noise(&mut pcm, snr_db);
    pcm
}

/// `"R R~ DE W7ABC K"` (proper Roger on the second R) must decode to both an
/// ordinary `R` and the `R~` token; `"R R DE W7ABC K"` (ordinary dahs) must
/// decode to two ordinary `R`s and never the `R~` token.
#[test]
fn proper_roger_r_tilde_vs_plain_r() {
    let model = embedded_model();

    // (a) Proper Roger: 2.0 s dah on the second R.
    let words_r_tilde: &[&[&str]] = &[
        &["R"][..],
        &["R~"][..],
        &["D", "E"][..],
        &["W", "7", "A", "B", "C"][..],
        &["K"][..],
    ];
    let pcm = synth_cw(words_r_tilde, 18.0, 660.0, SR, 0.005, 20.0);
    let text = decode_pcm(&model, &pcm, SR);
    eprintln!("proper Roger decode: {text:?}");
    let tokens: Vec<&str> = text.split_whitespace().collect();
    assert!(tokens.contains(&"R~"), "expected 'R~' token in {text:?}");
    assert!(tokens.contains(&"R"), "expected ordinary 'R' token in {text:?}");

    // (b) Ordinary 3-dot dahs on both R's.
    let words_plain: &[&[&str]] = &[
        &["R"][..],
        &["R"][..],
        &["D", "E"][..],
        &["W", "7", "A", "B", "C"][..],
        &["K"][..],
    ];
    let pcm = synth_cw(words_plain, 18.0, 660.0, SR, 0.005, 20.0);
    let text = decode_pcm(&model, &pcm, SR);
    eprintln!("plain R decode: {text:?}");
    assert!(text.contains("R R"), "expected 'R R' in {text:?}");
    assert!(!text.contains("R~"), "unexpected 'R~' in {text:?}");
}

// --------------------------------------------------------------------------- //
// Opt-in --click-filter edge cases and accuracy
// --------------------------------------------------------------------------- //

/// The opt-in click-filter config: the default receive gates plus the ±150 Hz
/// tonal-gated bandpass (with `no_preview: true` because `decode_pcm_cfg` only
/// reads committed text, avoiding redundant 0.4 s preview forward passes).
fn click_filter_cfg() -> DecoderConfig {
    DecoderConfig {
        click_filter: true,
        no_preview: true,
        ..DecoderConfig::default()
    }
}

#[test]
fn click_filter_real_samples_and_edge_cases() {
    let model = embedded_model();
    let cfg = click_filter_cfg();
    let default_cfg = DecoderConfig {
        no_preview: true,
        ..DecoderConfig::default()
    };

    // (a) Off-center tones (500 / 700 / 900 Hz): the tonal gate must track the
    // carrier, not assume a fixed centre frequency.  Debug exercises one
    // off-center tone; release exercises the full 3-tone sweep.
    let tones: &[f32] = if cfg!(debug_assertions) {
        &[500.0]
    } else {
        &[500.0, 700.0, 900.0]
    };
    for &tone_hz in tones {
        let words: &[&[&str]] = &[
            &["C", "Q"][..],
            &["D", "E"][..],
            &["W", "1", "A", "W"][..],
            &["K"][..],
        ];
        let pcm = synth_cw(words, 20.0, tone_hz, SR, 0.005, 20.0);
        let text = decode_pcm_cfg(&model, &pcm, SR, cfg.clone());
        eprintln!("click_filter off-center {tone_hz} Hz: {text:?}");
        assert_eq!(
            normalize_text(&text),
            "CQ DE W1AW K",
            "off-center {tone_hz} Hz"
        );
    }

    // (b) +150 Hz two-station pitch jump inside one clip: both callsigns must
    // survive the per-window bandpass (it re-centres on the new carrier).
    let pcm = synth_cw_pitch_jump(20.0, SR, 0.005, 20.0);
    let text = decode_pcm_cfg(&model, &pcm, SR, cfg.clone());
    let norm = normalize_text(&text);
    eprintln!("click_filter pitch jump: {text:?}");
    assert!(norm.contains("K7SHR"), "pitch jump lost K7SHR: {norm:?}");
    assert!(norm.contains("AC2K"), "pitch jump lost AC2K: {norm:?}");
    assert!(norm.contains("DE"), "pitch jump lost DE: {norm:?}");

    // (c) Proper Roger `R R~ DE W7ABC K` still distinguishes `R~` from `R`
    // (release only to keep debug runtime snappy).
    if !cfg!(debug_assertions) {
        let words_r_tilde: &[&[&str]] = &[
            &["R"][..],
            &["R~"][..],
            &["D", "E"][..],
            &["W", "7", "A", "B", "C"][..],
            &["K"][..],
        ];
        let pcm = synth_cw(words_r_tilde, 18.0, 660.0, SR, 0.005, 20.0);
        let text = decode_pcm_cfg(&model, &pcm, SR, cfg.clone());
        eprintln!("click_filter proper Roger: {text:?}");
        let tokens: Vec<&str> = text.split_whitespace().collect();
        assert!(tokens.contains(&"R~"), "expected 'R~' token in {text:?}");
        assert!(tokens.contains(&"R"), "expected ordinary 'R' token in {text:?}");
    }

    // (d) Synthetic broadband-key-click corruption: the bandpass must suppress
    // the click energy without degrading clean CW.
    let words: &[&[&str]] = &[&["K", "7", "S", "H", "R"][..], &["D", "E"][..], &["A", "C", "2", "K"][..]];
    let reference = "K7SHR DE AC2K";
    let clean = synth_cw(words, 20.0, 700.0, SR, 0.005, 20.0);
    let clicky = synth_cw_with_clicks(words, 20.0, 700.0, 0.005, 20.0, 0.015, 6.0);
    let clean_filter = decode_pcm_cfg(&model, &clean, SR, cfg.clone());
    let clicky_default = decode_pcm_cfg(&model, &clicky, SR, default_cfg);
    let clicky_filter = decode_pcm_cfg(&model, &clicky, SR, cfg.clone());
    eprintln!(
        "clicky synthetic: clean filter={clean_filter:?} (CER {:.4})",
        cer(reference, &clean_filter),
    );
    eprintln!(
        "clicky synthetic: clicky default={clicky_default:?} (CER {:.4}), clicky filter={clicky_filter:?} (CER {:.4})",
        cer(reference, &clicky_default),
        cer(reference, &clicky_filter),
    );
    assert!(
        cer(reference, &clean_filter) <= 0.10,
        "click_filter degraded clean CW: {clean_filter:?}"
    );
    assert!(
        cer(reference, &clicky_filter) < cer(reference, &clicky_default),
        "click_filter did not suppress broadband key clicks"
    );

    // (e) Full-file real-sample accuracy (release only; `real_samples_eval`
    // already verifies the default decoder on all four FLACs).
    if !cfg!(debug_assertions) {
        for (rel, reference, max_cer) in [
            ("sample/straight-key-sample.flac", STRAIGHT_KEY_REF, 0.08),
            ("sample/paddle-sample.flac", PADDLE_REF, 0.08),
            ("sample/paddle-sample-20wpm.flac", PADDLE_20WPM_REF, 0.15),
        ] {
            let audio = read_audio_file(&sample_path(rel)).expect("read audio file");
            let filtered_text =
                decode_pcm_cfg(&model, &audio.samples, audio.sample_rate, cfg.clone());
            let c_filtered = cer(reference, &filtered_text);
            eprintln!("{rel}: click_filter CER={c_filtered:.4} (max {max_cer})");
            assert!(
                c_filtered <= max_cer,
                "{rel}: click_filter CER {c_filtered:.4} exceeds allowed {max_cer}"
            );
        }
    }
}
