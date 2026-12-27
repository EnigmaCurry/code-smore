//! Prosigns the neural model has no class for, recognised by their timing.
//!
//! `<SK>`, `<KN>`, `<BK>` and `<AS>` are letters keyed as one
//! character.  What tells `<BK>` from the letters `BK` is only the gap in the
//! middle: one unit instead of three.  The model was trained on the letters,
//! and writes something else for the prosign (`.` for `<SK>`).  So the keying
//! itself is measured here: where the marks and gaps are exactly those of a
//! prosign, with a character gap before and after, it is one.  In noise too
//! strong to measure nothing is found, and the model's text stands.
//! (`<AR>` and `<BT>` are the model's own `+` and `=`.  `<HH>`, eight dits, is
//! left out: without a dah to compare with, too much looks like it.)

use crate::ml_decoder::SR;

/// The prosigns found by timing, as they are written, and their elements.
pub const PROSIGNS: [(&str, &str); 4] = [
    ("<BK>", "-...-.-"),
    ("<KN>", "-.--."),
    ("<SK>", "...-.-"),
    ("<AS>", ".-..."),
];

/// Longest prosign that is waited for (`<BK>` at 8 WPM), in seconds.
pub const MAX_S: f64 = 3.0;

const HOP: usize = 16; // 5 ms
const AVERAGE: usize = 64; // 20 ms: narrow enough for a clean envelope, short enough for 40 WPM

/// A prosign in the audio, in samples from its start.
#[derive(Clone, Debug, PartialEq)]
pub struct Found {
    pub text: &'static str,
    pub start: usize,
    pub end: usize,
    /// One dit, in samples.
    pub unit: usize,
}

/// What `find` made of a stretch of audio.
#[derive(Clone, Debug, Default)]
pub struct Search {
    pub found: Vec<Found>,
    /// Where the character starts that is still being keyed when the audio ends.
    pub unfinished: Option<usize>,
}

/// Morse of one word of decoded text, prosigns included.
pub fn word_to_morse(word: &str, letters: impl Fn(&str) -> String) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut rest = word;
    while !rest.is_empty() {
        let at = PROSIGNS
            .iter()
            .filter_map(|(name, code)| rest.find(name).map(|i| (i, *name, *code)))
            .min_by_key(|(i, _, _)| *i);
        let Some((i, name, code)) = at else {
            out.push(letters(rest));
            break;
        };
        if i > 0 {
            out.push(letters(&rest[..i]));
        }
        out.push(code.to_string());
        rest = &rest[i + name.len()..];
    }
    out.join(" ")
}

/// Find the prosigns in mono audio at 3200 Hz.  More than one tone may be in it
/// (one station answering another).
pub fn find(pcm: &[f32]) -> Search {
    let mut all = Search::default();
    for tone in tones(pcm) {
        let env = envelope(pcm, tone);
        let one = search(&marks(&env), &env, pcm.len());
        for f in one.found {
            if !all.found.iter().any(|g| f.start < g.end && g.start < f.end) {
                all.found.push(f);
            }
        }
        all.unfinished = match (all.unfinished, one.unfinished) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
    }
    all.found.sort_by_key(|f| f.start);
    all
}

/// The strongest tone (Hz) of each 0.6 s of the audio, without repeats.
fn tones(pcm: &[f32]) -> Vec<f32> {
    let block = SR as usize * 6 / 10;
    let mut peaks: Vec<(f32, f32)> = Vec::new(); // tone, power
    for chunk in pcm.chunks(block) {
        if chunk.len() < block / 2 {
            continue;
        }
        let best = (24..95)
            .map(|k| {
                let hz = k as f32 * 12.5;
                (hz, goertzel(chunk, hz))
            })
            .fold((0.0, 0.0), |a, b| if b.1 > a.1 { b } else { a });
        match peaks.iter_mut().find(|(hz, _)| (*hz - best.0).abs() < 40.0) {
            Some(p) if best.1 > p.1 => *p = best,
            Some(_) => {}
            None => peaks.push(best),
        }
    }
    peaks.sort_by(|a, b| b.1.total_cmp(&a.1));
    let floor = peaks.first().map_or(0.0, |p| p.1 * 1e-3);
    peaks
        .into_iter()
        .filter(|p| p.1 > floor)
        .take(3)
        .map(|p| p.0)
        .collect()
}

fn goertzel(pcm: &[f32], hz: f32) -> f32 {
    let c = 2.0 * (std::f32::consts::TAU * hz / SR as f32).cos();
    let (mut a, mut b) = (0.0f32, 0.0f32);
    for &x in pcm {
        (a, b) = (x + c * a - b, a);
    }
    (a * a + b * b - c * a * b) / (pcm.len() * pcm.len()) as f32
}

/// Amplitude at one tone, every 5 ms.
fn envelope(pcm: &[f32], hz: f32) -> Vec<f32> {
    let w = std::f64::consts::TAU * hz as f64 / SR as f64;
    let mut sums = Vec::with_capacity(pcm.len() + 1);
    let (mut re, mut im) = (0.0f64, 0.0f64);
    sums.push((re, im));
    for (i, &x) in pcm.iter().enumerate() {
        let (s, c) = (w * i as f64).sin_cos();
        re += x as f64 * c;
        im += x as f64 * s;
        sums.push((re, im));
    }
    (0..pcm.len() / HOP)
        .map(|k| {
            let mid = k * HOP + HOP / 2;
            let a = sums[mid.saturating_sub(AVERAGE / 2)];
            let b = sums[(mid + AVERAGE / 2).min(pcm.len())];
            ((b.0 - a.0).hypot(b.1 - a.1) / AVERAGE as f64) as f32
        })
        .collect()
}

/// Key-down stretches `(start, end)`, in envelope steps: over half of the
/// loudest within 0.8 s, where that stands well out of the quiet.
fn marks(env: &[f32]) -> Vec<(usize, usize)> {
    const NEAR: usize = 160;
    if env.is_empty() {
        return Vec::new();
    }
    let mut sorted = env.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let quiet = sorted[sorted.len() / 8];
    let least = (quiet * 4.0).max(sorted[sorted.len() * 98 / 100] * 0.1);
    // Loudest of each 0.2 s, to look around quickly.
    let coarse: Vec<f32> = env
        .chunks(40)
        .map(|c| c.iter().copied().fold(0.0, f32::max))
        .collect();
    let mut out: Vec<(usize, usize)> = Vec::new();
    let mut from = None;
    for i in 0..=env.len() {
        let on = i < env.len() && {
            let (a, b) = (i.saturating_sub(NEAR) / 40, ((i + NEAR) / 40 + 1).min(coarse.len()));
            let loud = coarse[a..b].iter().copied().fold(0.0, f32::max);
            loud >= least && env[i] > loud * 0.5
        };
        match (on, from) {
            (true, None) => from = Some(i),
            (false, Some(s)) => {
                match out.last_mut() {
                    // A dropout of 10 ms is not a gap.
                    Some(last) if s - last.1 <= 2 => last.1 = i,
                    _ => out.push((s, i)),
                }
                from = None;
            }
            _ => {}
        }
    }
    out.retain(|m| m.1 - m.0 >= 3); // nor is a click a dit
    out
}

fn units(code: &str) -> usize {
    code.len() - 1 + code.chars().map(|c| if c == '-' { 3 } else { 1 }).sum::<usize>()
}

/// Is the key down clearly louder than up in this character?  Noise alone makes
/// marks too, and in the end some in the pattern of a prosign.
fn clear(group: &[(usize, usize)], env: &[f32]) -> bool {
    let median = |mut v: Vec<f32>| {
        v.sort_by(|a, b| a.total_cmp(b));
        v[v.len() / 2]
    };
    let down = median(group.iter().map(|m| env[(m.0 + m.1) / 2]).collect());
    let up = median(group.windows(2).map(|p| env[(p[0].1 + p[1].0) / 2]).collect());
    down > up * 3.0
}

fn search(marks: &[(usize, usize)], env: &[f32], samples: usize) -> Search {
    let steps = samples / HOP;
    let mut out = Search::default();
    let mut i = 0;
    while i < marks.len() {
        let hit = PROSIGNS.iter().find_map(|(text, code)| {
            let group = marks.get(i..i + code.len())?;
            let (start, end) = (group[0].0, group[code.len() - 1].1);
            let unit = (end - start) as f32 / units(code) as f32;
            let before = if i == 0 { start } else { start - marks[i - 1].1 };
            let after = marks.get(i + code.len()).map_or(steps, |m| m.0) - end;
            let good = group.iter().zip(code.chars()).all(|(m, c)| {
                let long = (m.1 - m.0) as f32 / unit;
                if c == '-' { (2.0..4.5).contains(&long) } else { (0.4..1.9).contains(&long) }
            }) && group.windows(2).all(|p| {
                (0.3..1.9).contains(&((p[1].0 - p[0].1) as f32 / unit))
            });
            let apart = before as f32 >= 2.0 * unit && after as f32 >= 2.0 * unit;
            // Dits alike, dahs alike, and the two well apart.
            let of = |kind| {
                let lengths = group.iter().zip(code.chars()).filter(move |(_, c)| *c == kind).map(|(m, _)| (m.1 - m.0) as f32);
                (lengths.clone().fold(f32::MAX, f32::min), lengths.fold(0.0, f32::max))
            };
            let (dit, dah) = (of('.'), of('-'));
            let even = dit.1 < dit.0 * 2.0 && dah.1 < dah.0 * 1.6 && dah.0 > dit.1 * 1.6;
            (good && apart && even && clear(group, env)).then(|| Found {
                text,
                start: start * HOP,
                end: end * HOP,
                unit: (unit * HOP as f32) as usize,
            })
        });
        i += hit.as_ref().map_or(1, |f| {
            PROSIGNS.iter().find(|p| p.0 == f.text).map_or(1, |p| p.1.len())
        });
        out.found.extend(hit);
    }
    // The last character, if the audio ends before the gap that would end it.
    if let Some(last) = marks.last() {
        let mut lengths: Vec<usize> = marks.iter().map(|m| m.1 - m.0).collect();
        lengths.sort_unstable();
        let gap = lengths[lengths.len() / 4] * 2;
        if steps - last.1 < gap {
            let mut first = marks.len() - 1;
            while first > 0 && marks[first].0 - marks[first - 1].1 < gap {
                first -= 1;
            }
            out.unfinished = Some(marks[first].0 * HOP);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Characters keyed at `wpm`, on `hz`, in noise of this level; the gaps
    /// inside and between characters are stretched as an operator might.
    fn keyed(text: &[&str], wpm: f32, hz: f32, noise: f32, inside: f32, between: f32) -> Vec<f32> {
        let dit = 1.2 / wpm;
        let mut seed = 1u32;
        let mut pcm: Vec<f32> = Vec::new();
        let mut put = |on: bool, seconds: f32| {
            for _ in 0..(seconds * SR as f32) as usize {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let hiss = noise * (seed as f32 / u32::MAX as f32 - 0.5);
                let tone = 0.1 * (std::f32::consts::TAU * hz * pcm.len() as f32 / SR as f32).sin();
                pcm.push(hiss + if on { tone } else { 0.0 });
            }
        };
        put(false, 0.7);
        for character in text {
            for (i, element) in character.chars().enumerate() {
                if i > 0 {
                    put(false, dit * inside);
                }
                put(true, if element == '-' { 3.0 * dit } else { dit });
            }
            put(false, dit * between);
        }
        put(false, 1.0);
        pcm
    }

    fn names(pcm: &[f32]) -> Vec<&'static str> {
        find(pcm).found.iter().map(|f| f.text).collect()
    }

    #[test]
    fn prosigns_are_found_at_any_speed_and_tone() {
        for wpm in [10.0, 13.0, 20.0, 28.0, 35.0] {
            for hz in [410.0, 606.0, 850.0] {
                for (name, code) in PROSIGNS {
                    let pcm = keyed(&[".", "-", code, "-.-", "."], wpm, hz, 0.02, 1.0, 3.0);
                    assert_eq!(names(&pcm), [name], "{wpm} WPM, {hz} Hz");
                }
            }
        }
    }

    #[test]
    fn letters_are_not_prosigns() {
        let letters = [
            ["-...", "-.-"], ["-.-", "-."], ["...", "-.-"], [".-", "..."], ["....", "...."], ["...-", ".-"],
        ];
        for wpm in [10.0, 20.0, 30.0] {
            for pair in letters {
                assert!(names(&keyed(&pair, wpm, 600.0, 0.02, 1.0, 3.0)).is_empty(), "{pair:?}");
                // Keyed by hand, a little tight.
                assert!(names(&keyed(&pair, wpm, 600.0, 0.02, 1.0, 2.6)).is_empty(), "{pair:?}");
            }
        }
        // Every character the model knows, one after the other.
        let all = [
            ".-", "-...", "-.-.", "-..", ".", "..-.", "--.", "....", "..", ".---", "-.-", ".-..", "--", "-.",
            "---", ".--.", "--.-", ".-.", "...", "-", "..-", "...-", ".--", "-..-", "-.--", "--..", "-----",
            ".----", "..---", "...--", "....-", ".....", "-....", "--...", "---..", "----.", ".-.-.-",
            "--..--", "..--..", "-..-.", "-....-", "-...-", ".-.-.",
        ];
        assert!(names(&keyed(&all, 20.0, 600.0, 0.02, 1.0, 3.0)).is_empty());
    }

    #[test]
    fn noise_is_not_a_prosign() {
        assert!(names(&keyed(&[], 20.0, 600.0, 0.3, 1.0, 3.0)).is_empty());
        let mut seed = 7u32;
        let pcm: Vec<f32> = (0..SR as usize * 300)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                seed as f32 / u32::MAX as f32 - 0.5
            })
            .collect();
        for part in pcm.chunks(SR as usize * 8) {
            assert!(names(part).is_empty());
        }
    }

    #[test]
    fn a_character_still_being_keyed_is_reported() {
        let pcm = keyed(&["-.-", "...-.-"], 20.0, 600.0, 0.02, 1.0, 3.0);
        let whole = find(&pcm);
        assert!(whole.unfinished.is_none());
        let start = whole.found[0].start;
        let cut = find(&pcm[..start + SR as usize * 4 / 10]);
        assert!(cut.found.is_empty());
        assert!(cut.unfinished.unwrap().abs_diff(start) < 40);
    }

    #[test]
    fn morse_of_a_word_with_a_prosign() {
        let letters = |w: &str| w.to_lowercase();
        assert_eq!(word_to_morse("TU<SK>", letters), "tu ...-.-");
        assert_eq!(word_to_morse("TU", letters), "tu");
    }
}
