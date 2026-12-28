//! Listens to one pitch: a filter that lets only the chosen signal through to
//! the decoder, which otherwise copies whatever is loudest.

use std::f32::consts::{PI, TAU};

use code_smore::ml_decoder::SR;

const HALF: usize = 160;
/// Samples that what comes out is behind what went in, locked or not.
pub const DELAY: usize = HALF;

pub struct Lock {
    /// None lets everything through, equally late.
    weights: Option<Vec<f32>>,
    buf: Vec<f32>,
    pub hz: Option<f32>,
}

impl Lock {
    pub fn new() -> Self {
        Self { weights: None, buf: vec![0.0; 2 * HALF], hz: None }
    }

    /// `width` in Hz, from edge to edge.
    pub fn set(&mut self, hz: Option<f32>, width: f32) {
        self.hz = hz;
        self.weights = hz.map(|hz| {
            let fc = width / 2.0 / SR as f32;
            let low: Vec<f32> = (0..=2 * HALF)
                .map(|i| {
                    let d = i as f32 - HALF as f32;
                    let sinc = if d == 0.0 { 2.0 * fc } else { (TAU * fc * d).sin() / (PI * d) };
                    sinc * (0.54 + 0.46 * (PI * d / HALF as f32).cos())
                })
                .collect();
            let gain: f32 = low.iter().sum();
            (low.iter().enumerate())
                .map(|(i, w)| 2.0 * w / gain * (TAU * hz / SR as f32 * (i as f32 - HALF as f32)).cos())
                .collect()
        });
    }

    pub fn push(&mut self, samples: &[f32]) -> Vec<f32> {
        self.buf.extend_from_slice(samples);
        let n = self.buf.len() - 2 * HALF;
        let out = match &self.weights {
            None => self.buf[HALF..HALF + n].to_vec(),
            Some(w) => (0..n).map(|i| self.buf[i..].iter().zip(w).map(|(s, w)| s * w).sum()).collect(),
        };
        self.buf.drain(..n);
        out
    }
}
