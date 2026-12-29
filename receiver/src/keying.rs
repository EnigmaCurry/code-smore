//! When the key was down: the dits and dahs of the one signal that is copied, as
//! long as they were in the sound, and not as long as they should be. The rows of
//! the waterfall are too coarse for that.

use std::collections::VecDeque;
use std::f32::consts::TAU;

use code_smore::ml_decoder::SR;

use crate::spectrum::Spectrum;

const HOP: usize = 32; // 10 ms
const SIZE: usize = 128; // 40 ms, and with this window about half of that: short enough for 40 WPM
/// The pitch at a time is that of the sound this much (seconds) before and after it.
const ABOUT: f64 = 0.2;
/// How far the waterfall is behind, with some to spare.
const BEHIND: f64 = 0.1;
/// The loudness is that of the next few hops too, so that a mark's beginning is measured by all of it.
const AHEAD: usize = 8;
/// Without a mark the loudness is forgotten in about this many hops: signals fade.
const MEMORY: f32 = 100.0;
/// The noise is what the quietest of these last hops have.
const PAST: usize = 200;
/// And there are to be this many, before anything is a mark.
const ENOUGH: usize = 50;
/// At first the lock's filter has not filled yet, for this long (seconds).
const FILLING: f64 = 0.07;
/// A mark is this much more than the quietest, in amplitude: noise seldom is.
const OVER: f32 = 6.0;
/// Fainter than this is nothing.
const SILENCE: f32 = 2e-4;
/// Anything shorter (seconds) is a crackle.
const SHORT: f64 = 0.015;
/// A mark waits this long (seconds) for the waterfall to say that there is a signal, and the sound for its pitch.
const WAIT: f64 = 2.5;

/// From, to, in seconds; the pitch; and how far it stands out of the noise, 0 to 1.
pub type Mark = (f64, f64, f32, f32);

pub struct Keying {
    window: Vec<f32>,
    buf: Vec<f32>,
    /// Hops measured, and hops decided.
    measured: usize,
    decided: usize,
    /// Of the hops from `decided` on: amplitude and pitch.
    next: VecDeque<(f32, f32)>,
    past: VecDeque<f32>,
    hz: Option<f32>,
    peak: f32,
    noise: f32,
    last: (f32, f32),
    /// The mark that has not ended: from, and the most of it.
    down: Option<(f64, f32)>,
    waiting: VecDeque<Mark>,
    over: bool,
}

/// The middle of this hop, in seconds.
fn time(hop: usize) -> f64 {
    (hop * HOP + SIZE / 2) as f64 / SR as f64
}

impl Keying {
    pub fn new() -> Self {
        Self {
            window: (0..SIZE).map(|i| (0.5 - 0.5 * (TAU * i as f32 / SIZE as f32).cos()) * 4.0 / SIZE as f32).collect(),
            buf: Vec::new(),
            measured: 0,
            decided: 0,
            next: VecDeque::new(),
            past: VecDeque::new(),
            hz: None,
            peak: 0.0,
            noise: 0.0,
            last: (0.0, 0.0),
            down: None,
            waiting: VecDeque::new(),
            over: false,
        }
    }

    /// What the decoder hears, which is `late` seconds behind what `spectrum` has had, and the pitch that is locked.
    /// To the marks that ended, and the one that has not.
    pub fn push(&mut self, samples: &[f32], late: f64, lock: Option<f32>, spectrum: &Spectrum) -> (Vec<Mark>, Option<Mark>) {
        self.buf.extend_from_slice(samples);
        let mut used = 0;
        while used + SIZE + ((ABOUT + BEHIND - late).max(0.0) * SR as f64) as usize <= self.buf.len() {
            let at = time(self.measured) - late;
            self.hz = lock.or_else(|| spectrum.pitch(at - ABOUT, at + ABOUT)).or(self.hz);
            match self.hz {
                Some(hz) if at >= FILLING => self.next.push_back((self.amplitude(&self.buf[used..used + SIZE], hz), hz)),
                // what came before the first pitch is the noise that it is measured against
                None if self.buf.len() - used < (WAIT * SR as f64) as usize => break,
                _ => self.decided = self.measured + 1,
            }
            self.measured += 1;
            used += HOP;
        }
        self.buf.drain(..used);
        while self.next.len() > AHEAD && self.past.len() + self.next.len() >= ENOUGH {
            self.decide(late);
        }
        while self.waiting.front().is_some_and(|m| time(self.decided) - late - m.1 > WAIT && !spectrum.near(m.0)) {
            self.waiting.pop_front();
        }
        let (marks, waiting) = self.waiting.drain(..).partition(|m| spectrum.near(m.0));
        self.waiting = waiting;
        let down = self.down.filter(|d| spectrum.near(d.0)).map(|(from, most)| (from, time(self.decided) - late, self.last.1, self.strength(most)));
        (marks.into(), down.filter(|d| d.1 - d.0 >= SHORT))
    }

    /// No more sound: the marks that it still has. The silence that brings them out is not taken for the noise.
    pub fn finish(&mut self, samples: &[f32], late: f64, lock: Option<f32>, spectrum: &Spectrum) -> Vec<Mark> {
        self.over = true;
        let mut samples = samples.to_vec();
        samples.resize(samples.len() + SR as usize, 0.0);
        self.push(&samples, late, lock, spectrum).0
    }

    fn amplitude(&self, samples: &[f32], hz: f32) -> f32 {
        let (mut re, mut im) = (0.0, 0.0);
        for (i, (s, w)) in samples.iter().zip(&self.window).enumerate() {
            let (sin, cos) = (TAU * hz / SR as f32 * i as f32).sin_cos();
            re += s * w * cos;
            im += s * w * sin;
        }
        re.hypot(im)
    }

    fn strength(&self, most: f32) -> f32 {
        ((20.0 * (most / self.noise.max(1e-6)).log10() - 14.0) / 20.0).clamp(0.0, 1.0)
    }

    fn decide(&mut self, late: f64) {
        let Some((a, hz)) = self.next.pop_front() else { return };
        self.past.push_back(a);
        if self.past.len() > PAST {
            self.past.pop_front();
        }
        if !self.over && (self.noise == 0.0 || self.decided.is_multiple_of(10)) {
            let ahead = self.next.iter().map(|n| n.0).take(PAST);
            let mut sorted: Vec<f32> = self.past.iter().copied().chain(ahead).collect();
            sorted.sort_by(f32::total_cmp);
            self.noise = sorted.get(sorted.len() * 15 / 100).copied().unwrap_or(0.0);
        }
        if (hz - self.last.1).abs() > 30.0 {
            self.peak = 0.0; // another station
        }
        self.peak = (self.peak * (1.0 - 1.0 / MEMORY)).max(a);
        let loud = self.next.iter().take(AHEAD).filter(|n| (n.1 - hz).abs() <= 30.0).fold(self.peak, |most, n| most.max(n.0));
        let half = (loud / 2.0).max(self.noise * OVER).max(SILENCE);
        // when it went through this, between the last hop and this one
        let through = |level: f32| {
            let part = ((level - self.last.0) / (a - self.last.0)).clamp(0.0, 1.0);
            time(self.decided) - late - (1.0 - part) as f64 * HOP as f64 / SR as f64
        };
        match self.down {
            None if a > half * 1.1 => self.down = Some((through(half), a)),
            Some((from, most)) if a < half * 0.9 => {
                let to = through(half);
                if to - from >= SHORT {
                    self.waiting.push_back((from, to, self.last.1, self.strength(most)));
                }
                self.down = None;
            }
            Some((from, most)) => self.down = Some((from, most.max(a))),
            None => {}
        }
        self.last = (a, hz);
        self.decided += 1;
    }
}
