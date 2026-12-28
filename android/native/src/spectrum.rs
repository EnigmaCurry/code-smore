//! What the band looks like, for the waterfall, and whether there is a tone in
//! it: the decoder makes letters out of static, and those are not to be shown.
//! All of it is at the decoder's rate.

use std::collections::VecDeque;
use std::sync::Arc;

use code_smore::ml_decoder::SR;
use rustfft::{Fft, FftPlanner, num_complex::Complex};

/// A row of the waterfall is this many samples after the last: 20 a second.
const HOP: usize = 160;
const SIZE: usize = 512;
/// Hz from one column to the next.
pub const STEP: f32 = SR as f32 / SIZE as f32;
/// The first and the last column: 300 to 1200 Hz, which is what the decoder looks at.
const FIRST: usize = 48;
const LAST: usize = 192;
pub const COLUMNS: usize = LAST - FIRST + 1;
/// From the noise to the brightest color, in dB.
const RANGE: f32 = 35.0;

/// A row has a tone in it when this much of the band's sound is at one pitch.
const SHARE: f32 = 0.45;
/// Or, when locked, when there is this much more there than beside it.
const OVER: f32 = 8.0;
/// For a single character this much will do: only that there was something.
const SOME: f32 = 3.0;
/// Quieter than this (dBFS) is nothing, whatever its pitch.
const SILENCE: f32 = -75.0;
/// There is a signal when this many rows of the last second had a tone at much the same pitch.
const ROWS: usize = 6;
/// How far (seconds) from a signal copy still counts.
const NEAR: f64 = 1.5;

pub struct Spectrum {
    fft: Arc<dyn Fft<f32>>,
    window: Vec<f32>,
    buf: Vec<f32>,
    rows: u64,
    floor: Option<f32>,
    /// The pitch in each row of the last second, or None.
    recent: VecDeque<Option<f32>>,
    /// When there was a signal, in seconds: from, to.
    spans: VecDeque<(f64, f64)>,
    /// The pitch of each row of the last minute that had one, and when, in seconds.
    pitches: VecDeque<(f64, f32)>,
    /// When there was something at the locked pitch, in seconds.
    heard: VecDeque<f64>,
    /// Waterfall rows not yet taken, `COLUMNS` bytes each, oldest first.
    pub waterfall: Vec<u8>,
    /// Of the sound, in dBFS.
    pub level: f32,
}

impl Spectrum {
    pub fn new() -> Self {
        Self {
            fft: FftPlanner::new().plan_fft_forward(SIZE),
            window: (0..SIZE).map(|i| 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / SIZE as f32).cos()).collect(),
            buf: vec![0.0; SIZE - HOP],
            rows: 0,
            floor: None,
            recent: VecDeque::new(),
            spans: VecDeque::new(),
            heard: VecDeque::new(),
            pitches: VecDeque::new(),
            waterfall: Vec::new(),
            level: -100.0,
        }
    }

    /// `lock`: the pitch that the user chose, if any.
    pub fn push(&mut self, samples: &[f32], lock: Option<f32>) {
        self.buf.extend_from_slice(samples);
        let mut at = 0;
        while at + SIZE <= self.buf.len() {
            let mut x: Vec<Complex<f32>> =
                self.buf[at..at + SIZE].iter().zip(&self.window).map(|(s, w)| Complex::new(s * w, 0.0)).collect();
            let new = &self.buf[at + SIZE - HOP..at + SIZE];
            let power = new.iter().map(|s| s * s).sum::<f32>() / HOP as f32;
            self.level = 10.0 * power.max(1e-10).log10();
            self.fft.process(&mut x);
            let power: Vec<f32> = x[FIRST..=LAST].iter().map(|c| c.norm_sqr()).collect();
            self.row(&power, lock);
            at += HOP;
        }
        self.buf.drain(..at);
    }

    fn row(&mut self, power: &[f32], lock: Option<f32>) {
        self.rows += 1;
        let db = |p: f32| 10.0 * p.max(1e-9).log10();
        // the floor of the picture follows the noise, slowly; not into the dead silence of a muted receiver
        let quiet = db(median(power)).max(-50.0);
        let floor = self.floor.get_or_insert(quiet);
        *floor += (quiet - *floor) * if quiet > *floor { 0.05 } else { 0.01 };
        let floor = *floor;
        self.waterfall.extend(power.iter().map(|&p| ((db(p) - floor) / RANGE * 255.0).clamp(0.0, 255.0) as u8));

        let now = self.now();
        if lock.is_some_and(|hz| over(power, hz) > SOME) {
            self.heard.push_back(now - SIZE as f64 / 2.0 / SR as f64);
            while self.heard.front().is_some_and(|t| now - t > 60.0) {
                self.heard.pop_front();
            }
        }
        let pitch = if self.level > SILENCE { pitch(power, lock) } else { None };
        if let Some(hz) = pitch {
            self.pitches.push_back((now - SIZE as f64 / 2.0 / SR as f64, hz));
            while self.pitches.front().is_some_and(|p| now - p.0 > 60.0) {
                self.pitches.pop_front();
            }
        }
        self.recent.push_back(pitch);
        if self.recent.len() > 20 {
            self.recent.pop_front();
        }
        // the peaks of noise jump about; a station stays where it is
        let steady = pitch.is_some_and(|p| self.recent.iter().flatten().filter(|q| (*q - p).abs() <= 40.0).count() >= ROWS);
        if steady {
            match self.spans.back_mut() {
                Some(last) if now - last.1 <= NEAR => last.1 = now,
                _ => self.spans.push_back((now - 0.7, now)),
            }
            while self.spans.front().is_some_and(|s| now - s.1 > 60.0) {
                self.spans.pop_front();
            }
        }
    }

    /// Was there a signal about when this was heard?
    pub fn near(&self, at: f64) -> bool {
        self.spans.iter().any(|s| at >= s.0 - NEAR && at <= s.1 + NEAR)
    }

    /// Was a character that began here keyed at the locked pitch? The key clicks of a loud station
    /// beside it get through the filter, and look like dits.
    pub fn keyed(&self, at: f64) -> bool {
        self.heard.iter().any(|t| (at - 0.2..at + 0.4).contains(t))
    }

    /// The pitch of the sound between these times, if there was a tone.
    pub fn pitch(&self, from: f64, to: f64) -> Option<f32> {
        let mut heard: Vec<f32> = self.pitches.iter().filter(|p| (from..to).contains(&p.0)).map(|p| p.1).collect();
        heard.sort_by(f32::total_cmp);
        heard.get(heard.len() / 2).copied()
    }

    pub fn now(&self) -> f64 {
        self.rows as f64 * HOP as f64 / SR as f64
    }

    pub fn signal(&self) -> bool {
        self.spans.back().is_some_and(|s| self.now() - s.1 <= 0.5)
    }
}

fn median(power: &[f32]) -> f32 {
    let mut sorted = power.to_vec();
    sorted.sort_by(f32::total_cmp);
    sorted[sorted.len() / 2]
}

// keying spreads a tone over a few columns
fn around(power: &[f32], c: usize) -> f32 {
    power[c.saturating_sub(3)..(c + 4).min(power.len())].iter().sum()
}

/// How much more there is at this pitch than right beside it: other stations may be louder.
fn over(power: &[f32], hz: f32) -> f32 {
    let c = ((hz / STEP).round() as usize).saturating_sub(FIRST).min(COLUMNS - 1);
    let beside = median(&power[c.saturating_sub(24)..(c + 25).min(COLUMNS)]);
    around(power, c) / (7.0 * beside).max(1e-12)
}

/// The pitch of the tone in this row, if there is one.
fn pitch(power: &[f32], lock: Option<f32>) -> Option<f32> {
    if let Some(hz) = lock {
        return (over(power, hz) > OVER).then_some(hz);
    }
    let peak = (0..power.len()).max_by(|&a, &b| power[a].total_cmp(&power[b]))?;
    let total: f32 = power.iter().sum();
    (total > 0.0 && around(power, peak) >= SHARE * total).then(|| (FIRST + peak) as f32 * STEP)
}
