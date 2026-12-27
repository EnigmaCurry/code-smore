//! Extreme non-English Morse evaluation of the embedded ML CW decoder.
//!
//! The real-sample suite (`real_samples_eval.rs`) scores English prose.  This
//! suite keys text that has no language to lean on: runs of one repeated
//! character (`EEEE TTTT IIII MMMM`), minimal pairs that differ only in a gap
//! (`ET` vs `A`), dit/dah ladders, random five-character code groups, and the
//! same text swept over speed, Farnsworth spacing, tone, noise and leading
//! silence.  Every case is decoded twice: `offline` (one whole-buffer forward
//! pass, the model alone) and `streaming` (`StreamingCwDecoder` with the
//! default receive gates, as `code-smore receive` runs it).
//!
//! Two tiers:
//!
//! * **Tier 1** (default `cargo test`) stays green.  A case the decoder reads
//!   perfectly is asserted exactly; a case it misreads today is held to its
//!   measured character error rate (see [`BASELINES`]), so a regression fails
//!   while known weaknesses do not.  Debug builds run a small subset; the whole
//!   matrix runs in `--release`.
//! * **Tier 2** (`#[ignore]`) demands an exact decode of everything, and prints
//!   the full intended-vs-decoded table before it asserts:
//!   `cargo test --release --test extreme_morse_eval -- --ignored --nocapture`

use std::sync::{Arc, OnceLock};

use code_smore::filter::BandpassFilter;
use code_smore::ml_decoder::{
    CwModel, DecoderConfig, SR, StreamingCwDecoder, ctc_greedy_decode_text,
};
use code_smore::resampler::resample_slice;

fn embedded_model() -> Arc<CwModel> {
    static MODEL: OnceLock<Arc<CwModel>> = OnceLock::new();
    Arc::clone(MODEL.get_or_init(|| Arc::new(CwModel::embedded().expect("embedded model loads"))))
}

// --------------------------------------------------------------------------- //
// Text metrics (mirrors ml/metrics.py, as in real_samples_eval.rs)
// --------------------------------------------------------------------------- //

/// Characters the decoder can emit (the `ml/spec.py` vocabulary, minus the CTC
/// `<blank>`, the space and the `R~` proper Roger).
const KEEP: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,?/-=+";

/// Uppercase, collapse whitespace runs, strip, and drop characters outside the
/// decoder vocabulary.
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
    if a.is_empty() {
        return b.len();
    }
    if b.is_empty() {
        return a.len();
    }
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0usize; b.len() + 1];
    for i in 1..=a.len() {
        cur[0] = i;
        for j in 1..=b.len() {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            cur[j] = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

/// Character error rate over the normalised strings (0..1 and beyond; an empty
/// reference reports the count of hallucinated characters).
fn cer(reference: &str, hypothesis: &str) -> f64 {
    let r = normalize_text(reference);
    let h = normalize_text(hypothesis);
    if r.is_empty() {
        return h.chars().count() as f64;
    }
    levenshtein(&r, &h) as f64 / r.chars().count() as f64
}

// --------------------------------------------------------------------------- //
// CW synthesizer
// --------------------------------------------------------------------------- //

/// ITU Morse for the whole decoder vocabulary (the `ml/spec.py` table; the
/// letters, digits and `.,?/-` agree with `src/morse.rs`, which has no `=`
/// (`<BT>`) or `+` (`<AR>`)).
const MORSE: &[(char, &str)] = &[
    ('A', ".-"),
    ('B', "-..."),
    ('C', "-.-."),
    ('D', "-.."),
    ('E', "."),
    ('F', "..-."),
    ('G', "--."),
    ('H', "...."),
    ('I', ".."),
    ('J', ".---"),
    ('K', "-.-"),
    ('L', ".-.."),
    ('M', "--"),
    ('N', "-."),
    ('O', "---"),
    ('P', ".--."),
    ('Q', "--.-"),
    ('R', ".-."),
    ('S', "..."),
    ('T', "-"),
    ('U', "..-"),
    ('V', "...-"),
    ('W', ".--"),
    ('X', "-..-"),
    ('Y', "-.--"),
    ('Z', "--.."),
    ('0', "-----"),
    ('1', ".----"),
    ('2', "..---"),
    ('3', "...--"),
    ('4', "....-"),
    ('5', "....."),
    ('6', "-...."),
    ('7', "--..."),
    ('8', "---.."),
    ('9', "----."),
    ('.', ".-.-.-"),
    (',', "--..--"),
    ('?', "..--.."),
    ('/', "-..-."),
    ('-', "-....-"),
    ('=', "-...-"),
    ('+', ".-.-."),
];

fn morse_code(ch: char) -> &'static str {
    MORSE
        .iter()
        .find(|&&(c, _)| c == ch)
        .map(|&(_, code)| code)
        .unwrap_or_else(|| panic!("{ch:?} is not in the decoder vocabulary"))
}

/// Deterministic xorshift32 generator: uniform samples in `[-1, 1]`.
struct XorShift32(u32);

impl XorShift32 {
    fn next_u32(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }

    fn uniform(&mut self) -> f32 {
        self.next_u32() as f32 / u32::MAX as f32 * 2.0 - 1.0
    }
}

/// Noise added under the unit-amplitude tone.  The level is the ratio of the
/// key-down tone power (0.5) to the noise power, in dB.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Noise {
    /// None: the gaps are digital silence.
    Clean,
    /// White noise across the whole band of the synthesis sample rate.
    White(f32),
    /// White noise through a 250 Hz Butterworth bandpass centred on the tone
    /// (a receiver's narrow CW filter), at the same total power.
    Narrowband(f32),
}

impl Noise {
    fn label(self) -> String {
        match self {
            Noise::Clean => "clean".to_string(),
            Noise::White(db) => format!("{db:.0}dB"),
            Noise::Narrowband(db) => format!("nb{db:.0}dB"),
        }
    }
}

/// How a message is keyed and what it is keyed into.  The default is the
/// suite's base condition: 20 WPM, a 700 Hz tone at 3200 Hz, 5 ms ramps, 20 dB
/// white noise, half a second of lead-in.
#[derive(Clone, Copy, Debug)]
struct Synth {
    /// Character speed: one dit lasts `1.2 / wpm` seconds.
    wpm: f32,
    /// Farnsworth effective speed: when lower than `wpm`, the gaps between
    /// characters and words are stretched so the text as a whole runs at this
    /// speed, while the characters keep theirs.
    eff_wpm: Option<f32>,
    tone_hz: f32,
    sample_rate: u32,
    /// Raised-cosine rise and fall time of each element, in seconds.
    ramp_s: f32,
    noise: Noise,
    /// Silence before the first element and after the last, in seconds.
    lead_s: f32,
    trail_s: f32,
    /// Noise seed.
    seed: u32,
}

impl Default for Synth {
    fn default() -> Self {
        Self {
            wpm: 20.0,
            eff_wpm: None,
            tone_hz: 700.0,
            sample_rate: SR,
            ramp_s: 0.005,
            noise: Noise::White(20.0),
            lead_s: 0.5,
            trail_s: 1.0,
            seed: 0x00C0_FFEE,
        }
    }
}

impl Synth {
    /// Dit length in seconds.
    fn unit(&self) -> f32 {
        1.2 / self.wpm
    }

    /// The gaps between characters and between words, in seconds: 3 and 7
    /// units, or the Farnsworth stretch of both (the ARRL timing: "PARIS " is
    /// 31 units of characters at `wpm` plus 19 units of gaps, and the gaps
    /// take whatever is left of a word's time at the effective speed).
    fn gaps(&self) -> (f32, f32) {
        let unit = self.unit();
        match self.eff_wpm {
            Some(eff) if eff < self.wpm => {
                let stretched = (60.0 / eff - 31.0 * unit) / 19.0;
                (3.0 * stretched, 7.0 * stretched)
            }
            _ => (3.0 * unit, 7.0 * unit),
        }
    }

    /// The keying of `text` as (seconds, key down?) segments: 1-unit dits,
    /// 3-unit dahs, 1 unit between the elements of a character, and the
    /// character and word gaps of [`Synth::gaps`].  No leading or trailing gap.
    fn keying(&self, text: &str) -> Vec<(f32, bool)> {
        let unit = self.unit();
        let (char_gap, word_gap) = self.gaps();
        let mut out = Vec::new();
        for (wi, word) in text.split_whitespace().enumerate() {
            if wi > 0 {
                out.push((word_gap, false));
            }
            for (ci, ch) in word.chars().enumerate() {
                if ci > 0 {
                    out.push((char_gap, false));
                }
                for (ei, el) in morse_code(ch).chars().enumerate() {
                    if ei > 0 {
                        out.push((unit, false));
                    }
                    out.push((if el == '-' { 3.0 * unit } else { unit }, true));
                }
            }
        }
        out
    }

    /// Key each of `bursts` as its own transmission, `gap_s` seconds of quiet
    /// apart, with the leading and trailing silence around the lot, and add the
    /// noise over all of it.
    fn render_bursts(&self, bursts: &[&str], gap_s: f32) -> Vec<f32> {
        let rate = self.sample_rate as f32;
        let samples = |s: f32| (s * rate).round() as usize;
        let ramp = samples(self.ramp_s);

        // The keying envelope.
        let mut env: Vec<f32> = vec![0.0; samples(self.lead_s)];
        for (bi, text) in bursts.iter().enumerate() {
            if bi > 0 {
                env.resize(env.len() + samples(gap_s), 0.0);
            }
            for (seconds, key_down) in self.keying(text) {
                let n = samples(seconds);
                if !key_down {
                    env.resize(env.len() + n, 0.0);
                    continue;
                }
                let ramp = ramp.min(n / 2);
                let edge = |k: usize| {
                    0.5 * (1.0 - ((k as f32 + 0.5) / ramp as f32 * std::f32::consts::PI).cos())
                };
                for i in 0..n {
                    env.push(if i < ramp {
                        edge(i)
                    } else if i >= n - ramp {
                        edge(n - 1 - i)
                    } else {
                        1.0
                    });
                }
            }
        }
        env.resize(env.len() + samples(self.trail_s), 0.0);

        // The tone, phase-continuous from one element to the next.
        let w = 2.0 * std::f64::consts::PI * self.tone_hz as f64 / self.sample_rate as f64;
        let mut pcm: Vec<f32> = env
            .iter()
            .enumerate()
            .map(|(i, &e)| e * (w * i as f64).sin() as f32)
            .collect();

        // The noise.
        let mut rng = XorShift32(self.seed);
        let noise_rms = |db: f32| 0.5f32.sqrt() / 10f32.powf(db / 20.0);
        match self.noise {
            Noise::Clean => {}
            Noise::White(db) => {
                // Uniform on [-1, 1] has an RMS of 1/sqrt(3).
                let k = noise_rms(db) * 3.0f32.sqrt();
                for s in &mut pcm {
                    *s += rng.uniform() * k;
                }
            }
            Noise::Narrowband(db) => {
                let mut bandpass =
                    BandpassFilter::new(2, self.tone_hz as f64, 250.0, self.sample_rate as f64)
                        .expect("bandpass filter");
                let white: Vec<f64> = (0..pcm.len()).map(|_| rng.uniform() as f64).collect();
                let shaped = bandpass.apply(&white);
                let rms = (shaped.iter().map(|v| v * v).sum::<f64>() / shaped.len().max(1) as f64)
                    .sqrt()
                    .max(1e-12);
                let k = noise_rms(db) as f64 / rms;
                for (s, v) in pcm.iter_mut().zip(shaped) {
                    *s += (v * k) as f32;
                }
            }
        }
        pcm
    }

    /// Key one transmission of `text`.
    fn render(&self, text: &str) -> Vec<f32> {
        self.render_bursts(&[text], 0.0)
    }
}

// --------------------------------------------------------------------------- //
// Decode helpers
// --------------------------------------------------------------------------- //

/// The model alone: one forward pass over the whole buffer (resampled to
/// 3200 Hz first if need be) and a greedy CTC decode.  No windows, no gates.
fn decode_offline(model: &CwModel, samples: &[f32], sample_rate: u32) -> String {
    let resampled;
    let pcm = if sample_rate == SR {
        samples
    } else {
        resampled = resample_slice(sample_rate as f32, samples);
        &resampled
    };
    let (_frames, log_probs) = model.forward_pcm(pcm).expect("forward pass");
    ctc_greedy_decode_text(&log_probs).trim().to_string()
}

/// The streaming decoder as `receive` runs it and as
/// `real_samples_eval.rs::decode_pcm` tests it: 6.0 s windows, 1.2 s guards,
/// the default confidence and quiet-window gates, audio pushed half a second
/// at a time at its own sample rate.  The preview passes are skipped: they
/// take most of the time and do not touch the committed text (see
/// `preview_passes_do_not_change_the_committed_text`).
fn decode_streaming(model: &Arc<CwModel>, samples: &[f32], sample_rate: u32) -> String {
    let mut decoder = StreamingCwDecoder::with_config(
        Arc::clone(model),
        sample_rate as f32,
        6.0,
        1.2,
        0.4,
        DecoderConfig {
            no_preview: true,
            ..DecoderConfig::default()
        },
    )
    .expect("streaming decoder");
    let chunk = (sample_rate as usize / 2).max(1);
    for c in samples.chunks(chunk) {
        let _update = decoder.push_audio(c);
    }
    decoder.flush();
    decoder.committed_text().trim().to_string()
}

// --------------------------------------------------------------------------- //
// Cases
// --------------------------------------------------------------------------- //

const ETIM: &str = "EEEE TTTT IIII MMMM";

/// Which decode of a case a result or a baseline belongs to.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Mode {
    Offline,
    Streaming,
}

impl Mode {
    const BOTH: [Mode; 2] = [Mode::Offline, Mode::Streaming];

    fn label(self) -> &'static str {
        match self {
            Mode::Offline => "offline",
            Mode::Streaming => "stream",
        }
    }
}

/// One keyed message (or several transmissions of it) and how it is keyed.
struct Case {
    /// Unique name; the key of [`BASELINES`].
    name: String,
    /// The transmissions, `gap_s` seconds of quiet apart.
    bursts: Vec<String>,
    gap_s: f32,
    synth: Synth,
    /// Also run by Tier 1 in debug builds.
    fast: bool,
}

impl Case {
    fn new(name: impl Into<String>, text: &str, synth: Synth) -> Self {
        Self {
            name: name.into(),
            bursts: vec![text.to_string()],
            gap_s: 0.0,
            synth,
            fast: false,
        }
    }

    /// `count` transmissions of the text, `gap_s` seconds of quiet apart.
    fn repeated(mut self, count: usize, gap_s: f32) -> Self {
        self.bursts = vec![self.bursts[0].clone(); count];
        self.gap_s = gap_s;
        self
    }

    fn fast(mut self) -> Self {
        self.fast = true;
        self
    }

    /// What a perfect decoder prints: the transmissions, a space apart.
    fn intended(&self) -> String {
        self.bursts.join(" ")
    }

    fn pcm(&self) -> Vec<f32> {
        let bursts: Vec<&str> = self.bursts.iter().map(String::as_str).collect();
        self.synth.render_bursts(&bursts, self.gap_s)
    }

    fn wpm_label(&self) -> String {
        match self.synth.eff_wpm {
            Some(eff) => format!("{}/{}", self.synth.wpm, eff),
            None => format!("{}", self.synth.wpm),
        }
    }
}

/// `groups` five-character code groups drawn from `alphabet`.
fn code_groups(alphabet: &str, groups: usize, seed: u32) -> String {
    let chars: Vec<char> = alphabet.chars().collect();
    let mut rng = XorShift32(seed);
    (0..groups)
        .map(|_| {
            (0..5)
                .map(|_| chars[rng.next_u32() as usize % chars.len()])
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Category 1: runs of one repeated character.
fn repeated_run_cases() -> Vec<Case> {
    vec![
        Case::new("runs/EEEE-TTTT-IIII-MMMM", ETIM, Synth::default()).fast(),
        Case::new("runs/SSSS-HHHH-5555", "SSSS HHHH 5555", Synth::default()),
        Case::new("runs/OOOO-0000", "OOOO 0000", Synth::default()),
        Case::new("runs/AAAA-NNNN", "AAAA NNNN", Synth::default()),
    ]
}

/// Category 2: minimal pairs that differ only in a gap.  Each is keyed both
/// ways round in one message, so the text itself fixes the speed.
fn merge_trap_cases() -> Vec<Case> {
    const PAIRS: &[(&str, &str)] = &[
        ("ET", "A"),
        ("TE", "N"),
        ("EE", "I"),
        ("TT", "M"),
        ("EEE", "S"),
        ("TTT", "O"),
        ("EEEE", "H"),
        ("EI", "S"),
        ("IE", "S"),
        ("TM", "O"),
        ("MT", "O"),
    ];
    PAIRS
        .iter()
        .map(|&(split, merged)| {
            let case = Case::new(
                format!("trap/{split}-vs-{merged}"),
                &format!("{split} {merged} {merged} {split}"),
                Synth::default(),
            );
            if split == "ET" { case.fast() } else { case }
        })
        .collect()
}

/// Category 3: dit and dah ladders, and alternations.
fn ladder_cases() -> Vec<Case> {
    vec![
        Case::new("ladder/E-I-S-H-5", "E I S H 5", Synth::default()).fast(),
        Case::new("ladder/5-H-S-I-E", "5 H S I E", Synth::default()),
        Case::new("ladder/T-M-O-0", "T M O 0", Synth::default()),
        Case::new("ladder/0-O-M-T", "0 O M T", Synth::default()),
        Case::new("ladder/ETETET", "ETETET", Synth::default()),
        Case::new("ladder/ANANAN", "ANANAN", Synth::default()),
    ]
}

/// Category 4: random five-character code groups.
fn code_group_cases() -> Vec<Case> {
    const LETTERS: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
    const DIGITS: &str = "0123456789";
    const MIXED: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,?/-=+";
    let mut cases = Vec::new();
    for (kind, alphabet) in [("letters", LETTERS), ("digits", DIGITS), ("mixed", MIXED)] {
        for (n, seed) in [0x0BAD_5EED_u32, 0x1357_9BDF].into_iter().enumerate() {
            let seed = seed ^ alphabet.len() as u32;
            cases.push(Case::new(
                format!("groups/{kind}-{}", n + 1),
                &code_groups(alphabet, 4, seed),
                Synth::default(),
            ));
        }
    }
    // A short one for debug builds.
    cases.push(
        Case::new(
            "groups/mixed-short",
            &code_groups(MIXED, 1, 0x2468_ACE0),
            Synth::default(),
        )
        .fast(),
    );
    cases
}

/// Category 5: the same text over transmissions, speed, spacing, tone, noise,
/// leading silence and sample rate.
fn streaming_and_envelope_cases() -> Vec<Case> {
    let base = Synth::default();
    let mut cases = Vec::new();
    for gap in [2.0, 4.0, 6.0] {
        cases.push(Case::new(format!("bursts/2x-gap{gap}s"), ETIM, base).repeated(2, gap));
    }
    for wpm in [10.0, 15.0, 20.0, 28.0, 35.0] {
        let case = Case::new(format!("wpm/{wpm}"), ETIM, Synth { wpm, ..base });
        cases.push(if wpm == 28.0 { case.fast() } else { case });
    }
    for (wpm, eff) in [(20.0, 12.0), (25.0, 15.0)] {
        cases.push(Case::new(
            format!("farnsworth/{wpm}-at-{eff}"),
            ETIM,
            Synth {
                wpm,
                eff_wpm: Some(eff),
                ..base
            },
        ));
    }
    for tone_hz in [500.0, 700.0, 900.0] {
        cases.push(Case::new(
            format!("tone/{tone_hz}Hz"),
            ETIM,
            Synth { tone_hz, ..base },
        ));
    }
    for noise in [
        Noise::Clean,
        Noise::White(20.0),
        Noise::White(10.0),
        Noise::Narrowband(20.0),
    ] {
        cases.push(Case::new(
            format!("noise/{}", noise.label()),
            ETIM,
            Synth { noise, ..base },
        ));
    }
    // 1.5 s and 6.0 s put the message where the streaming decoder reads it as
    // `EEEEOT IIII MMMM` and `HOTTT IIII MMMM`.
    for lead_s in [0.0, 1.0, 1.5, 3.0, 5.0, 6.0] {
        cases.push(Case::new(
            format!("lead/{lead_s}s"),
            ETIM,
            Synth { lead_s, ..base },
        ));
    }
    cases.push(Case::new(
        "rate/48000Hz",
        ETIM,
        Synth {
            sample_rate: 48_000,
            noise: Noise::Clean,
            ..base
        },
    ));
    cases
}

/// Tier 2 only: `EEEE TTTT IIII MMMM` over the speed x tone x noise grid.
fn etim_grid_cases() -> Vec<Case> {
    let mut cases = Vec::new();
    for wpm in [12.0, 15.0, 18.0, 20.0, 25.0, 30.0, 35.0] {
        for tone_hz in [550.0, 660.0, 700.0, 800.0] {
            for noise in [Noise::Clean, Noise::White(20.0), Noise::White(10.0)] {
                cases.push(Case::new(
                    format!("grid/{wpm}wpm-{tone_hz}Hz-{}", noise.label()),
                    ETIM,
                    Synth {
                        wpm,
                        tone_hz,
                        noise,
                        ..Synth::default()
                    },
                ));
            }
        }
    }
    cases
}

/// Tier 2 only: where `EEEE TTTT IIII MMMM` falls against the streaming
/// decoder's 3.6 s commit grid: leading silence in half-second steps, and two
/// or three transmissions with quiet gaps between them.
fn etim_window_phase_cases() -> Vec<Case> {
    let mut cases = Vec::new();
    for half_seconds in 0..=15 {
        let lead_s = half_seconds as f32 * 0.5;
        cases.push(Case::new(
            format!("phase/lead{lead_s}s"),
            ETIM,
            Synth {
                lead_s,
                ..Synth::default()
            },
        ));
    }
    for count in [2, 3] {
        for gap in [2.0, 3.0, 4.0, 5.0, 6.0, 8.0] {
            cases.push(
                Case::new(format!("phase/{count}x-gap{gap}s"), ETIM, Synth::default())
                    .repeated(count, gap),
            );
        }
    }
    cases
}

// --------------------------------------------------------------------------- //
// Running cases and reporting
// --------------------------------------------------------------------------- //

/// One decode of one case.
struct Outcome {
    case: String,
    mode: Mode,
    wpm: String,
    snr: String,
    intended: String,
    decoded: String,
    cer: f64,
}

impl Outcome {
    fn exact(&self) -> bool {
        self.decoded == self.intended
    }
}

/// Decode every case both ways.
fn run_cases(cases: &[Case]) -> Vec<Outcome> {
    let model = embedded_model();
    let mut outcomes = Vec::new();
    for case in cases {
        let pcm = case.pcm();
        let intended = case.intended();
        for mode in Mode::BOTH {
            let decoded = match mode {
                Mode::Offline => decode_offline(&model, &pcm, case.synth.sample_rate),
                Mode::Streaming => decode_streaming(&model, &pcm, case.synth.sample_rate),
            };
            outcomes.push(Outcome {
                case: case.name.clone(),
                mode,
                wpm: case.wpm_label(),
                snr: case.synth.noise.label(),
                cer: cer(&intended, &decoded),
                intended: intended.clone(),
                decoded,
            });
        }
    }
    outcomes
}

/// Print `case | wpm | snr | intended | decoded | CER | status`, aligned.
fn print_table(title: &str, outcomes: &[Outcome], status: impl Fn(&Outcome) -> String) {
    let header = ["case", "wpm", "snr", "intended", "decoded", "CER", "status"];
    let rows: Vec<[String; 7]> = outcomes
        .iter()
        .map(|o| {
            [
                format!("{} [{}]", o.case, o.mode.label()),
                o.wpm.clone(),
                o.snr.clone(),
                o.intended.clone(),
                o.decoded.clone(),
                format!("{:.3}", o.cer),
                status(o),
            ]
        })
        .collect();
    let mut widths = header.map(str::len);
    for row in &rows {
        for (w, cell) in widths.iter_mut().zip(row) {
            *w = (*w).max(cell.chars().count());
        }
    }
    let line = |cells: &[String; 7]| {
        cells
            .iter()
            .zip(widths)
            .map(|(cell, w)| format!("{cell:<w$}"))
            .collect::<Vec<_>>()
            .join(" | ")
    };
    let mut table = format!("\n== {title} ==\n{}\n", line(&header.map(String::from)));
    table.push_str(&widths.map(|w| "-".repeat(w)).join("-+-"));
    table.push('\n');
    for row in &rows {
        table.push_str(line(row).trim_end());
        table.push('\n');
    }
    // One write, so tables of tests running in parallel do not interleave.
    eprint!("{table}");
}

// --------------------------------------------------------------------------- //
// Tier 1 baselines
// --------------------------------------------------------------------------- //

/// A decode the v4 model gets wrong today: the case, the decode, and the
/// highest character error rate Tier 1 accepts for it.
struct Baseline {
    case: &'static str,
    mode: Mode,
    max_cer: f64,
}

/// Margin over a measured CER, for the last-bit float differences between
/// CPUs that can flip a near-tied frame.
const MARGIN: f64 = 0.05;

const fn baseline(case: &'static str, mode: Mode, measured_cer: f64) -> Baseline {
    Baseline {
        case,
        mode,
        max_cer: measured_cer + MARGIN,
    }
}

/// Every Tier 1 decode that is not exact at this commit, with the CER measured
/// in `--release` and what was decoded.  A case and mode not listed here must
/// decode exactly.
const BASELINES: &[Baseline] = &[
    // Minimal pairs.  The space around a one-character word is dropped, and a
    // message of dahs alone is read at a third of its speed (`TT` as `I`).
    // "ET A A ET" decoded as "ETAAET"
    baseline("trap/ET-vs-A", Mode::Offline, 0.3333),
    // "ET A A ET" decoded as "ETAAET"
    baseline("trap/ET-vs-A", Mode::Streaming, 0.3333),
    // "TE N N TE" decoded as "TENNTE"
    baseline("trap/TE-vs-N", Mode::Offline, 0.3333),
    // "TE N N TE" decoded as "TENNTE"
    baseline("trap/TE-vs-N", Mode::Streaming, 0.3333),
    // "EE I I EE" decoded as "EE IIEE"
    baseline("trap/EE-vs-I", Mode::Offline, 0.2222),
    // "EE I I EE" decoded as "EE IIEE"
    baseline("trap/EE-vs-I", Mode::Streaming, 0.2222),
    // "TT M M TT" decoded as "IIII"
    baseline("trap/TT-vs-M", Mode::Offline, 1.0000),
    // "TT M M TT" decoded as "IIII"
    baseline("trap/TT-vs-M", Mode::Streaming, 1.0000),
    // "TTT O O TTT" decoded as "MOOS"
    baseline("trap/TTT-vs-O", Mode::Offline, 0.8182),
    // "TTT O O TTT" decoded as "OOTT"
    baseline("trap/TTT-vs-O", Mode::Streaming, 0.6364),
    // "EI S S EI" decoded as "EI SS EI"
    baseline("trap/EI-vs-S", Mode::Offline, 0.1111),
    // "EI S S EI" decoded as "EI SS EI"
    baseline("trap/EI-vs-S", Mode::Streaming, 0.1111),
    // "TM O O TM" decoded as "TMOOO"
    baseline("trap/TM-vs-O", Mode::Offline, 0.5556),
    // "TM O O TM" decoded as "TMOOTM"
    baseline("trap/TM-vs-O", Mode::Streaming, 0.3333),
    // "MT O O MT" decoded as "MTOOMT"
    baseline("trap/MT-vs-O", Mode::Offline, 0.3333),
    // "MT O O MT" decoded as "MTOOMT"
    baseline("trap/MT-vs-O", Mode::Streaming, 0.3333),
    // Ladders: the spaces around one-character words again, and `ETETET`.
    // "E I S H 5" decoded as "EISH5"
    baseline("ladder/E-I-S-H-5", Mode::Offline, 0.4444),
    // "E I S H 5" decoded as "EISH5"
    baseline("ladder/E-I-S-H-5", Mode::Streaming, 0.4444),
    // "5 H S I E" decoded as "5HSIE"
    baseline("ladder/5-H-S-I-E", Mode::Offline, 0.4444),
    // "5 H S I E" decoded as "5HSIE"
    baseline("ladder/5-H-S-I-E", Mode::Streaming, 0.4444),
    // "T M O 0" decoded as "TMO0"
    baseline("ladder/T-M-O-0", Mode::Offline, 0.4286),
    // "T M O 0" decoded as "TMO0"
    baseline("ladder/T-M-O-0", Mode::Streaming, 0.4286),
    // "0 O M T" decoded as "0OMT"
    baseline("ladder/0-O-M-T", Mode::Offline, 0.4286),
    // "0 O M T" decoded as "0OMT"
    baseline("ladder/0-O-M-T", Mode::Streaming, 0.4286),
    // "ETETET" decoded as "EET"
    baseline("ladder/ETETET", Mode::Offline, 0.5000),
    // "ETETET" decoded as "EET"
    baseline("ladder/ETETET", Mode::Streaming, 0.5000),
    // Sweeps.  The streaming misses depend on where the message falls against
    // the 3.6 s commit grid: the two windows that meet inside a run read it
    // differently, and the splice takes part of each.
    // "EEEE TTTT IIII MMMM EEEE TTTT IIII MMMM" decoded as "EEEE TTTT IIII MMMM EEEETTT IIII MMMM"
    baseline("bursts/2x-gap2s", Mode::Streaming, 0.0513),
    // "EEEE TTTT IIII MMMM EEEE TTTT IIII MMMM" decoded as "EEEE TTTT IIII MMMMEEEE TTTT IIII MMMM"
    baseline("bursts/2x-gap4s", Mode::Streaming, 0.0256),
    // "EEEE TTTT IIII MMMM EEEE TTTT IIII MMMM" decoded as "EEEE TTTT IIII MMMMEEEE TTTT IIII MMMM"
    baseline("bursts/2x-gap6s", Mode::Streaming, 0.0256),
    // "EEEE TTTT IIII MMMM" decoded as "EEEE TT IIII MMMM"
    baseline("wpm/35", Mode::Offline, 0.1053),
    // "EEEE TTTT IIII MMMM" decoded as "EEEE TTT IIII MMMM"
    baseline("wpm/35", Mode::Streaming, 0.0526),
    // "EEEE TTTT IIII MMMM" decoded as "EEEE EETT IIII MMMM"
    baseline("farnsworth/25-at-15", Mode::Streaming, 0.1053),
    // "EEEE TTTT IIII MMMM" decoded as "EEE TTTT IIII MMMM"
    baseline("lead/0s", Mode::Offline, 0.0526),
    // "EEEE TTTT IIII MMMM" decoded as "EEE TTTT IIII MMMM"
    baseline("lead/0s", Mode::Streaming, 0.0526),
    // "EEEE TTTT IIII MMMM" decoded as "EEEE TT IIII MMMM"
    baseline("lead/1s", Mode::Streaming, 0.1053),
    // "EEEE TTTT IIII MMMM" decoded as "EEEEOT IIII MMMM"
    baseline("lead/1.5s", Mode::Streaming, 0.2105),
    // "EEEE TTTT IIII MMMM" decoded as "HOTTT IIII MMMM"
    baseline("lead/6s", Mode::Streaming, 0.3158),
];

fn baseline_for(outcome: &Outcome) -> Option<&'static Baseline> {
    BASELINES
        .iter()
        .find(|b| b.case == outcome.case && b.mode == outcome.mode)
}

/// Tier 1: exact where the decoder is exact today, no worse than the measured
/// baseline where it is not.  Debug builds run the `fast` cases only.
fn check_against_baselines(title: &str, cases: Vec<Case>) {
    let cases: Vec<Case> = cases
        .into_iter()
        .filter(|c| c.fast || !cfg!(debug_assertions))
        .collect();
    assert!(!cases.is_empty(), "{title}: no cases to run");
    let outcomes = run_cases(&cases);
    print_table(title, &outcomes, |o| match baseline_for(o) {
        None if o.exact() => "exact".to_string(),
        None => "MISMATCH".to_string(),
        Some(_) if o.exact() => "exact (baseline is stale)".to_string(),
        Some(b) if o.cer <= b.max_cer => format!("baseline <= {:.3}", b.max_cer),
        Some(b) => format!("REGRESSED > {:.3}", b.max_cer),
    });
    for o in &outcomes {
        match baseline_for(o) {
            None => assert_eq!(
                o.decoded,
                o.intended,
                "{} [{}] no longer decodes exactly",
                o.case,
                o.mode.label()
            ),
            Some(b) => assert!(
                o.cer <= b.max_cer,
                "{} [{}]: CER {:.4} exceeds the baseline {:.4}: intended {:?}, decoded {:?}",
                o.case,
                o.mode.label(),
                o.cer,
                b.max_cer,
                o.intended,
                o.decoded
            ),
        }
    }
}

/// Tier 2: everything must decode exactly.  The table is printed first, so a
/// failing run still shows every intended and decoded text.
fn check_strict(title: &str, cases: Vec<Case>) {
    let outcomes = run_cases(&cases);
    print_table(title, &outcomes, |o| {
        if o.exact() { "ok" } else { "FAIL" }.to_string()
    });
    let failed: Vec<String> = outcomes
        .iter()
        .filter(|o| !o.exact())
        .map(|o| format!("{} [{}]", o.case, o.mode.label()))
        .collect();
    for mode in Mode::BOTH {
        let of_mode: Vec<&Outcome> = outcomes.iter().filter(|o| o.mode == mode).collect();
        eprintln!(
            "{title}: {} exact {}/{}, mean CER {:.3}",
            mode.label(),
            of_mode.iter().filter(|o| o.exact()).count(),
            of_mode.len(),
            of_mode.iter().map(|o| o.cer).sum::<f64>() / of_mode.len().max(1) as f64
        );
    }
    assert!(
        failed.is_empty(),
        "{title}: {} of {} decodes are not exact: {}",
        failed.len(),
        outcomes.len(),
        failed.join(", ")
    );
}

// --------------------------------------------------------------------------- //
// Synthesizer and metrics sanity checks
// --------------------------------------------------------------------------- //

fn keying_seconds(keying: &[(f32, bool)]) -> f32 {
    keying.iter().map(|&(seconds, _)| seconds).sum()
}

#[test]
fn metrics() {
    assert_eq!(normalize_text("  ee  e\tt~ "), "EE E T");
    assert_eq!(levenshtein("kitten", "sitting"), 3);
    assert_eq!(levenshtein("", "abc"), 3);
    assert_eq!(levenshtein("abc", ""), 3);
    assert_eq!(cer(ETIM, ETIM), 0.0);
    // "EEEE" read as "H": three deletions and a substitution in 19 characters.
    assert!((cer(ETIM, "H TTTT IIII MMMM") - 4.0 / 19.0).abs() < 1e-9);
    assert_eq!(cer("", ""), 0.0);
    assert_eq!(cer("", "XYZ"), 3.0);
}

/// The table covers the vocabulary once each, and agrees with `src/morse.rs`
/// on every character that has (`=` and `+` are not in it).
#[test]
fn morse_table_matches_vocabulary_and_morse_rs() {
    let table: String = MORSE.iter().map(|&(ch, _)| ch).collect();
    let mut sorted: Vec<char> = table.chars().collect();
    let mut keep: Vec<char> = KEEP.chars().collect();
    sorted.sort_unstable();
    keep.sort_unstable();
    assert_eq!(sorted, keep);
    for &(ch, code) in MORSE {
        assert!(!code.is_empty() && code.chars().all(|el| el == '.' || el == '-'));
        if ch != '=' && ch != '+' {
            assert_eq!(
                code_smore::morse::text_to_morse(&ch.to_string()),
                code,
                "{ch:?}"
            );
        }
    }
    assert_eq!(morse_code('='), "-...-");
    assert_eq!(morse_code('+'), ".-.-.");
}

#[test]
fn synth_timing() {
    // "PARIS" is 43 units and the word gap 7: 50 units, 3 s at 20 WPM.
    let synth = Synth::default();
    let unit = synth.unit();
    assert!((unit - 0.06).abs() < 1e-6);
    assert!((keying_seconds(&synth.keying("PARIS")) - 43.0 * unit).abs() < 1e-4);
    assert!((keying_seconds(&synth.keying("PARIS PARIS")) - 93.0 * unit).abs() < 1e-4);
    // Dits, dahs and the three gaps of "EA T".
    let keying = synth.keying("EA T");
    let units: Vec<(i32, bool)> = keying
        .iter()
        .map(|&(seconds, down)| ((seconds / unit).round() as i32, down))
        .collect();
    assert_eq!(
        units,
        [
            (1, true),
            (3, false),
            (1, true),
            (1, false),
            (3, true),
            (7, false),
            (3, true)
        ]
    );

    // Farnsworth 20/12: the elements keep 20 WPM, and a word and its gap take
    // 60/12 = 5 s.
    let farnsworth = Synth {
        eff_wpm: Some(12.0),
        ..synth
    };
    let (char_gap, word_gap) = farnsworth.gaps();
    assert!(char_gap > 3.0 * unit && (word_gap / char_gap - 7.0 / 3.0).abs() < 1e-4);
    assert_eq!(farnsworth.keying("E")[0], (unit, true));
    let word = keying_seconds(&farnsworth.keying("PARIS PARIS"))
        - keying_seconds(&farnsworth.keying("PARIS"));
    assert!((word - 5.0).abs() < 1e-3, "PARIS takes {word} s");
    // An effective speed that is not slower changes nothing.
    assert_eq!(
        Synth {
            eff_wpm: Some(20.0),
            ..synth
        }
        .gaps(),
        synth.gaps()
    );
}

#[test]
fn synth_render() {
    let clean = Synth {
        noise: Noise::Clean,
        ..Synth::default()
    };
    let rms = |x: &[f32]| (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt();

    // Length: lead + keying + trail, at either sample rate.
    let seconds = clean.lead_s + keying_seconds(&clean.keying(ETIM)) + clean.trail_s;
    let pcm = clean.render(ETIM);
    assert!((pcm.len() as f32 / SR as f32 - seconds).abs() < 0.01);
    let pcm_48k = Synth {
        sample_rate: 48_000,
        ..clean
    }
    .render(ETIM);
    assert!((pcm_48k.len() as f32 / 48_000.0 - seconds).abs() < 0.01);

    // Silence around the keying, a full-scale tone inside it, soft edges.
    let lead = (clean.lead_s * SR as f32) as usize;
    assert!(pcm[..lead].iter().all(|&v| v == 0.0));
    assert!(pcm[pcm.len() - SR as usize..].iter().all(|&v| v == 0.0));
    let peak = pcm.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!((0.95..=1.0).contains(&peak), "peak {peak}");
    assert!(pcm[lead].abs() < 0.05, "the first keyed sample is ramped");

    // Bursts: two transmissions and the gap between them.
    let twice = clean.render_bursts(&[ETIM, ETIM], 4.0);
    let twice_seconds = seconds + 4.0 + keying_seconds(&clean.keying(ETIM));
    assert!((twice.len() as f32 / SR as f32 - twice_seconds).abs() < 0.01);

    // Noise: deterministic, and at the level asked for.
    for noise in [
        Noise::White(20.0),
        Noise::White(10.0),
        Noise::Narrowband(20.0),
    ] {
        let synth = Synth { noise, ..clean };
        let noisy = synth.render(ETIM);
        assert_eq!(noisy, synth.render(ETIM), "{noise:?} is not deterministic");
        let added: Vec<f32> = noisy.iter().zip(&pcm).map(|(a, b)| a - b).collect();
        let db = match noise {
            Noise::White(db) | Noise::Narrowband(db) => db,
            Noise::Clean => unreachable!(),
        };
        let snr = 20.0 * (0.5f32.sqrt() / rms(&added)).log10();
        assert!((snr - db).abs() < 0.5, "{noise:?}: measured {snr:.2} dB");
    }
    assert_ne!(
        Synth {
            seed: 1,
            ..Synth::default()
        }
        .render(ETIM),
        Synth {
            seed: 2,
            ..Synth::default()
        }
        .render(ETIM)
    );
}

#[test]
fn code_groups_are_deterministic() {
    let groups = code_groups("0123456789", 4, 7);
    assert_eq!(groups, code_groups("0123456789", 4, 7));
    assert_ne!(groups, code_groups("0123456789", 4, 8));
    let words: Vec<&str> = groups.split(' ').collect();
    assert_eq!(words.len(), 4);
    assert!(
        words
            .iter()
            .all(|w| w.len() == 5 && w.chars().all(|c| c.is_ascii_digit()))
    );
}

/// Every case has its own name, and every baseline names a Tier 1 case.
#[test]
fn case_names_and_baselines_are_consistent() {
    let tier1: Vec<Case> = [
        repeated_run_cases(),
        merge_trap_cases(),
        ladder_cases(),
        code_group_cases(),
        streaming_and_envelope_cases(),
    ]
    .into_iter()
    .flatten()
    .collect();
    let mut names: Vec<&str> = tier1.iter().map(|c| c.name.as_str()).collect();
    let count = names.len();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), count, "duplicate case names");
    for (i, b) in BASELINES.iter().enumerate() {
        assert!(
            names.contains(&b.case),
            "baseline for unknown case {:?}",
            b.case
        );
        assert!(
            !BASELINES[..i]
                .iter()
                .any(|o| o.case == b.case && o.mode == b.mode),
            "duplicate baseline for {:?} [{}]",
            b.case,
            b.mode.label()
        );
    }
}

/// The streaming helper skips the preview passes for speed; they must not
/// change what is committed.
#[test]
fn preview_passes_do_not_change_the_committed_text() {
    let model = embedded_model();
    // The previews are slow unoptimized: debug builds check a short message.
    let text = if cfg!(debug_assertions) {
        "EEEE TTTT"
    } else {
        ETIM
    };
    let pcm = Synth {
        lead_s: 1.5,
        ..Synth::default()
    }
    .render(text);
    let mut decoder = StreamingCwDecoder::with_config(
        Arc::clone(&model),
        SR as f32,
        6.0,
        1.2,
        0.4,
        DecoderConfig::default(),
    )
    .expect("streaming decoder");
    for chunk in pcm.chunks(SR as usize / 2) {
        let _update = decoder.push_audio(chunk);
    }
    decoder.flush();
    assert_eq!(
        decoder.committed_text().trim(),
        decode_streaming(&model, &pcm, SR)
    );
}

// --------------------------------------------------------------------------- //
// Tier 1: default `cargo test`
// --------------------------------------------------------------------------- //

#[test]
fn repeated_runs() {
    check_against_baselines("repeated runs", repeated_run_cases());
}

#[test]
fn merge_traps() {
    check_against_baselines("merge-trap minimal pairs", merge_trap_cases());
}

#[test]
fn ladders_and_alternations() {
    check_against_baselines("ladders and alternations", ladder_cases());
}

#[test]
fn random_code_groups() {
    check_against_baselines("random code groups", code_group_cases());
}

#[test]
fn streaming_and_envelope_sweeps() {
    check_against_baselines(
        "streaming and envelope sweeps",
        streaming_and_envelope_cases(),
    );
}

// --------------------------------------------------------------------------- //
// Tier 2: strict exact match (`-- --ignored --nocapture`)
// --------------------------------------------------------------------------- //

#[test]
#[ignore = "strict: fails on the known misdecodes of the v4 model"]
fn strict_repeated_runs() {
    check_strict("strict: repeated runs", repeated_run_cases());
}

#[test]
#[ignore = "strict: fails on the known misdecodes of the v4 model"]
fn strict_merge_traps() {
    check_strict("strict: merge-trap minimal pairs", merge_trap_cases());
}

#[test]
#[ignore = "strict: fails on the known misdecodes of the v4 model"]
fn strict_ladders_and_alternations() {
    check_strict("strict: ladders and alternations", ladder_cases());
}

#[test]
#[ignore = "strict: fails on the known misdecodes of the v4 model"]
fn strict_random_code_groups() {
    check_strict("strict: random code groups", code_group_cases());
}

#[test]
#[ignore = "strict: fails on the known misdecodes of the v4 model"]
fn strict_streaming_and_envelope_sweeps() {
    check_strict(
        "strict: streaming and envelope sweeps",
        streaming_and_envelope_cases(),
    );
}

#[test]
#[ignore = "strict: fails on the known misdecodes of the v4 model"]
fn strict_etim_speed_tone_noise_grid() {
    check_strict(
        "strict: EEEE TTTT IIII MMMM over speed x tone x noise",
        etim_grid_cases(),
    );
}

#[test]
#[ignore = "strict: fails on the known misdecodes of the v4 model"]
fn strict_etim_window_phase() {
    check_strict(
        "strict: EEEE TTTT IIII MMMM against the commit grid",
        etim_window_phase_cases(),
    );
}
