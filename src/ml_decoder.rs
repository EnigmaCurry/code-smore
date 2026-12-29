//! Pure-Rust CRNN-CTC inference engine for the `smore_cw_v1.bin` model.
//!
//! This module reproduces the exact numerical contract in `ml/FORMAT.md` and
//! `ml/spec.py` with **zero** C++/ONNX-Runtime dependencies:
//!
//! * `CwModel::from_bytes` / `CwModel::from_file` parse the little-endian
//!   `SMCW` binary (both `f32` and `f16` weight dtypes, the latter via a
//!   pure-Rust IEEE-754 half→float conversion) and validate every header field,
//!   tensor name/shape and byte bound, returning `anyhow::Result` and never
//!   panicking on corrupt input.
//! * `compute_spectrogram` implements the canonical 3200 Hz uncentered Hann
//!   window / `|rfft|` / 24..96 bin slice / `noise_q85_log1p` front-end.
//! * `forward_spectrogram` runs the folded conv → SiLU → fc → LayerNorm → SiLU
//!   → 2-layer BiGRU (PyTorch `r,z,n` gate order) → head → LogSoftmax stack.
//! * `ctc_greedy_decode` collapses repeats and drops the CTC blank.
//! * `StreamingCwDecoder` stitches sliding-window posteriors exactly like
//!   `spec.streaming_decode` and exposes a push/flush/reset interface for live
//!   `receive`.

use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};

use crate::resampler::{Resampler, TARGET_RATE};

// --------------------------------------------------------------------------- //
// Canonical front-end constants (see ml/spec.py)
// --------------------------------------------------------------------------- //
pub const SR: u32 = 3200;
pub const N_FFT: usize = 256;
pub const HOP: usize = 48;
pub const F_BIN_START: usize = 24;
pub const F_BIN_END: usize = 96;
pub const N_FBIN: usize = F_BIN_END - F_BIN_START; // 72
pub const N_CLASSES: usize = 46;
pub const HIDDEN: usize = 96;
pub const GRU_LAYERS: usize = 2;
/// 3 * HIDDEN (the PyTorch GRU `r,z,n` gate block width).
pub const GATE_DIM: usize = 3 * HIDDEN;
/// Conv front-end frequency width after conv3.
pub const F_OUT: usize = 9;
/// Conv front-end channel count after conv3.
pub const C_OUT: usize = 64;
/// Flattened per-step feature width.
pub const FC_IN: usize = C_OUT * F_OUT; // 576
/// One model output time step == 2 * HOP == 96 input samples (30 ms).
pub const OUT_HOP: usize = HOP * 2;
/// Duration of one model output time step, in seconds (30 ms).
pub const OUT_FRAME_S: f32 = OUT_HOP as f32 / SR as f32;
/// Duration of one spectrogram frame (15 ms).
pub const FRAME_S: f32 = HOP as f32 / SR as f32;
/// Linear frequency resolution of the spectrogram bins (12.5 Hz/bin).
pub const BIN_HZ: f32 = SR as f32 / N_FFT as f32;

/// The 46-entry vocabulary, index 0 == `<blank>` (CTC blank), ending with the
/// Brass Knuckle Gang proper Roger `"R~"` (long-dah R) token.
pub const VOCAB: [&str; N_CLASSES] = [
    "<blank>", " ", "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O",
    "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z", "0", "1", "2", "3", "4", "5", "6",
    "7", "8", "9", ".", ",", "?", "/", "-", "=", "+", "R~",
];

/// The trained `smore_cw_v1.bin` model (f16 weights) compiled into the binary,
/// so `receive` works out of the box with no external files.
pub const EMBEDDED_MODEL_BYTES: &[u8] = include_bytes!("../models/smore_cw_v1.bin");

/// Default model search paths (after `--model` and the `CODE_SMORE_MODEL`
/// environment variable).
pub fn default_model_paths() -> Vec<std::path::PathBuf> {
    let mut v = Vec::new();
    v.push(std::path::PathBuf::from("models/smore_cw_v1.bin"));
    if let Some(data_dir) = dirs::data_dir() {
        v.push(data_dir.join("code-smore").join("smore_cw_v1.bin"));
    }
    v
}

// --------------------------------------------------------------------------- //
// IEEE-754 half (binary16) → f32
// --------------------------------------------------------------------------- //

/// Convert an IEEE-754 `binary16` (stored little-endian as `u16`) to `f32`,
/// handling normals, subnormals, zero and inf/NaN.
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x03ff) as u32;

    let bits = if exp == 0 {
        if frac == 0 {
            // ±0
            sign << 31
        } else {
            // Subnormal: value = frac * 2^-24.  Normalise to a hidden-one f32.
            let mut m = frac;
            let mut e = 127 - 14; // represents 2^-14
            while m & 0x0400 == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            (sign << 31) | (e << 23) | (m << 13)
        }
    } else if exp == 0x1f {
        // ±Inf / NaN
        (sign << 31) | (0xff << 23) | (frac << 13)
    } else {
        let e = exp + (127 - 15);
        (sign << 31) | (e << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// Periodic Hann window `w[n] = 0.5 * (1 - cos(2*pi*n / N_FFT))`.
fn hann_window() -> Vec<f32> {
    (0..N_FFT)
        .map(|n| 0.5 * (1.0 - (2.0 * std::f32::consts::PI * n as f32 / N_FFT as f32).cos()))
        .collect()
}

// --------------------------------------------------------------------------- //
// Binary parsing
// --------------------------------------------------------------------------- //

const MAGIC: &[u8] = b"SMCW";
const VERSION: u32 = 1;
const DTYPE_F32: u32 = 0;
const DTYPE_F16: u32 = 1;
const EXPECTED_TENSOR_COUNT: usize = 28;

/// A parsed model tensor (always stored as `f32` after conversion).
struct Tensor {
    name: String,
    data: Vec<f32>,
}

/// Cursor over a `&[u8]` with checked little-endian reads.
struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| anyhow!("byte offset overflow"))?;
        if end > self.data.len() {
            bail!(
                "unexpected end of file: need {n} bytes at offset {} (file is {} bytes)",
                self.pos,
                self.data.len()
            );
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self) -> Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
}

/// Fixed tensor shapes (everything except the classifier head), in the canonical
/// export order (see `FORMAT.md` §2).  `head.weight` / `head.bias` are resolved
/// dynamically from the header `vocab_len` (45 or 46 classes).
const EXPECTED_TENSORS: [(&str, &[usize]); EXPECTED_TENSOR_COUNT - 2] = [
    ("conv1.weight", &[24, 1, 3, 3]),
    ("conv1.bias", &[24]),
    ("conv2.weight", &[48, 24, 3, 3]),
    ("conv2.bias", &[48]),
    ("conv3.weight", &[64, 48, 3, 3]),
    ("conv3.bias", &[64]),
    ("fc.weight", &[128, FC_IN]),
    ("fc.bias", &[128]),
    ("ln.weight", &[128]),
    ("ln.bias", &[128]),
    ("gru.weight_ih_l0", &[GATE_DIM, 128]),
    ("gru.weight_hh_l0", &[GATE_DIM, HIDDEN]),
    ("gru.bias_ih_l0", &[GATE_DIM]),
    ("gru.bias_hh_l0", &[GATE_DIM]),
    ("gru.weight_ih_l0_reverse", &[GATE_DIM, 128]),
    ("gru.weight_hh_l0_reverse", &[GATE_DIM, HIDDEN]),
    ("gru.bias_ih_l0_reverse", &[GATE_DIM]),
    ("gru.bias_hh_l0_reverse", &[GATE_DIM]),
    ("gru.weight_ih_l1", &[GATE_DIM, 192]),
    ("gru.weight_hh_l1", &[GATE_DIM, HIDDEN]),
    ("gru.bias_ih_l1", &[GATE_DIM]),
    ("gru.bias_hh_l1", &[GATE_DIM]),
    ("gru.weight_ih_l1_reverse", &[GATE_DIM, 192]),
    ("gru.weight_hh_l1_reverse", &[GATE_DIM, HIDDEN]),
    ("gru.bias_ih_l1_reverse", &[GATE_DIM]),
    ("gru.bias_hh_l1_reverse", &[GATE_DIM]),
];

/// Build the full expected tensor table for a given classifier width
/// (`vocab_len`), interleaving the two head tensors at their canonical positions
/// (indices 26 and 27).
fn expected_tensor_shapes(vocab_len: usize) -> Vec<(&'static str, Vec<usize>)> {
    let mut out: Vec<(&'static str, Vec<usize>)> =
        EXPECTED_TENSORS.iter().map(|(n, s)| (*n, s.to_vec())).collect();
    out.push(("head.weight", vec![vocab_len, 2 * HIDDEN]));
    out.push(("head.bias", vec![vocab_len]));
    out
}

/// The parsed + validated model.
pub struct CwModel {
    tensors: Vec<Tensor>,
    fft: Arc<dyn Fft<f32>>,
    hann: Vec<f32>,
    /// Classifier width == number of vocabulary entries (46 for the embedded
    /// `"R~"` model, 45 for the pre-v4 vocabulary).
    n_classes: usize,
    /// Vocabulary entries in index order; index 0 is the CTC `<blank>`.
    vocab: Vec<String>,
}

impl CwModel {
    /// Parse a model from raw bytes (never panics on corrupt input).
    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        let mut r = Reader::new(data);

        if r.take(4)? != MAGIC {
            bail!("bad magic: expected 'SMCW'");
        }
        let version = r.u32()?;
        if version != VERSION {
            bail!("unsupported version {version} (expected {VERSION})");
        }
        let dtype = r.u32()?;
        let elem_size: usize = match dtype {
            DTYPE_F32 => 4,
            DTYPE_F16 => 2,
            other => bail!("unsupported dtype {other} (expected 0=f32 or 1=f16)"),
        };
        let sr = r.u32()?;
        let n_fft = r.u32()?;
        let hop = r.u32()?;
        let f_bin_start = r.u32()?;
        let f_bin_end = r.u32()?;
        let vocab_len = r.u32()?;
        let hidden = r.u32()?;
        let gru_layers = r.u32()?;

        let expect = |got: u32, want: u32, name: &str| -> Result<()> {
            if got != want {
                bail!("header mismatch: {name}={got}, expected {want}");
            }
            Ok(())
        };
        expect(sr, SR, "sr")?;
        expect(n_fft, N_FFT as u32, "n_fft")?;
        expect(hop, HOP as u32, "hop")?;
        expect(f_bin_start, F_BIN_START as u32, "f_bin_start")?;
        expect(f_bin_end, F_BIN_END as u32, "f_bin_end")?;
        if vocab_len < 2 {
            bail!("header mismatch: vocab_len={vocab_len}, expected >= 2");
        }
        expect(hidden, HIDDEN as u32, "hidden")?;
        expect(gru_layers, GRU_LAYERS as u32, "gru_layers")?;
        let vocab_len = vocab_len as usize;

        let vocab_count = r.u32()?;
        if vocab_count as usize != vocab_len {
            bail!("vocab_count={vocab_count}, expected {vocab_len}");
        }
        let mut vocab = Vec::with_capacity(vocab_len);
        for i in 0..vocab_len {
            let len = r.u32()? as usize;
            let text = r.take(len)?;
            let text = std::str::from_utf8(text)
                .with_context(|| format!("vocab[{i}] is not valid UTF-8"))?
                .to_string();
            vocab.push(text);
        }

        let tensor_count = r.u32()? as usize;
        if tensor_count != EXPECTED_TENSOR_COUNT {
            bail!("tensor_count={tensor_count}, expected {EXPECTED_TENSOR_COUNT}");
        }

        let expected_tensors = expected_tensor_shapes(vocab_len);
        let mut tensors = Vec::with_capacity(tensor_count);
        for (i, (exp_name, exp_shape)) in expected_tensors.iter().enumerate() {
            let name_len = r.u32()? as usize;
            let name = std::str::from_utf8(r.take(name_len)?)
                .with_context(|| format!("tensor[{i}] name is not valid UTF-8"))?
                .to_string();
            let tdtype = r.u32()?;
            if tdtype != dtype {
                bail!("tensor[{i}] {name:?}: dtype {tdtype} != header dtype {dtype}");
            }
            let ndim = r.u32()? as usize;
            if ndim > 8 {
                bail!("tensor[{i}] {name:?}: ndim {ndim} is implausible");
            }
            let mut shape = Vec::with_capacity(ndim);
            let mut nelem: usize = 1;
            for _ in 0..ndim {
                let d = r.u32()? as usize;
                nelem = nelem
                    .checked_mul(d)
                    .ok_or_else(|| anyhow!("tensor[{i}] {name:?}: shape overflow"))?;
                shape.push(d);
            }
            let data_offset = r.u64()?;
            let data_nbytes = r.u64()?;

            // Validate against the canonical table.
            if name != *exp_name {
                bail!("tensor[{i}] name {name:?}, expected {exp_name:?}");
            }
            if shape.as_slice() != exp_shape.as_slice() {
                bail!("tensor[{i}] {name:?}: shape {shape:?}, expected {exp_shape:?}");
            }
            let expect_nbytes = nelem
                .checked_mul(elem_size)
                .ok_or_else(|| anyhow!("tensor[{i}] {name:?}: byte size overflow"))?;
            if data_nbytes as usize != expect_nbytes {
                bail!(
                    "tensor[{i}] {name:?}: data_nbytes={data_nbytes}, expected {expect_nbytes}"
                );
            }
            let end = data_offset
                .checked_add(data_nbytes)
                .ok_or_else(|| anyhow!("tensor[{i}] {name:?}: offset overflow"))?;
            if end > data.len() as u64 {
                bail!(
                    "tensor[{i}] {name:?}: data range {data_offset}..{end} exceeds file size {}",
                    data.len()
                );
            }

            let start = data_offset as usize;
            let raw = &data[start..end as usize];
            let mut fdata = Vec::with_capacity(nelem);
            match dtype {
                DTYPE_F32 => {
                    for c in raw.as_chunks::<4>().0 {
                        fdata.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                    }
                }
                DTYPE_F16 => {
                    for c in raw.as_chunks::<2>().0 {
                        fdata.push(f16_to_f32(u16::from_le_bytes([c[0], c[1]])));
                    }
                }
                _ => unreachable!("dtype already validated"),
            }
            tensors.push(Tensor {
                name,
                data: fdata,
            });
        }

        Ok(Self {
            tensors,
            fft: FftPlanner::new().plan_fft_forward(N_FFT),
            hann: hann_window(),
            n_classes: vocab_len,
            vocab,
        })
    }

    /// Load a model from a file path.
    pub fn from_file(path: &str) -> Result<Self> {
        let data = std::fs::read(path)
            .with_context(|| format!("failed to read model file {path:?}"))?;
        Self::from_bytes(&data)
    }

    /// Load the compiled-in embedded model.
    pub fn embedded() -> Result<Self> {
        Self::from_bytes(EMBEDDED_MODEL_BYTES)
    }

    /// Classifier width (== vocabulary length).
    pub fn n_classes(&self) -> usize {
        self.n_classes
    }

    /// Vocabulary entries in index order (index 0 == CTC blank).
    pub fn vocab(&self) -> &[String] {
        &self.vocab
    }

    /// Map a token index to its vocabulary text (empty for out-of-range).
    #[inline]
    pub fn token_text(&self, idx: usize) -> &str {
        self.vocab.get(idx).map(String::as_str).unwrap_or("")
    }

    // ----------------------------------------------------------------------- //
    // Front-end
    // ----------------------------------------------------------------------- //

    /// Compute the canonical spectrogram `feat` of shape `(T, 72)`, returned
    /// row-major flattened.  Returns `(T, feat)`.
    pub fn compute_spectrogram(&self, pcm: &[f32]) -> (usize, Vec<f32>) {
        let (t, mag) = raw_magnitudes(pcm, self.fft.as_ref(), &self.hann);
        (t, normalize_mag(&mag))
    }

    /// Compute the *raw* (unnormalised) magnitude spectrogram `(T, 72)`.
    /// Used by the narrowband SNR gate and the signal-metrics estimator.
    pub fn compute_spectrogram_magnitudes(&self, pcm: &[f32]) -> (usize, Vec<f32>) {
        raw_magnitudes(pcm, self.fft.as_ref(), &self.hann)
    }

    // ----------------------------------------------------------------------- //
    // Forward pass
    // ----------------------------------------------------------------------- //

    /// Run the model on a precomputed spectrogram `feat` of shape `(T, 72)`.
    /// Returns `(T', log_probs)` where `log_probs` is `(T', n_classes)` flattened.
    pub fn forward_spectrogram(&self, feat: &[f32]) -> Result<(usize, Vec<f32>)> {
        if feat.is_empty() || !feat.len().is_multiple_of(N_FBIN) {
            bail!("invalid spectrogram length {} (not a multiple of {N_FBIN})", feat.len());
        }
        let t = feat.len() / N_FBIN;
        let out = forward_impl(feat, t, &self.tensors, self.n_classes)?;
        Ok((out.len() / self.n_classes, out))
    }

    /// Convenience: spectrogram + forward pass.  Returns `(T', log_probs)`.
    pub fn forward_pcm(&self, pcm: &[f32]) -> Result<(usize, Vec<f32>)> {
        let (_t, feat) = self.compute_spectrogram(pcm);
        self.forward_spectrogram(&feat)
    }

    /// Run the full streaming-window decode over a whole (3200 Hz) clip,
    /// mirroring `spec.streaming_decode` (v2) exactly.  Returns the stitched
    /// log-probabilities flattened as `(N_out, n_classes)`.
    pub fn streaming_log_probs(
        &self,
        pcm: &[f32],
        window_s: f32,
        guard_s: f32,
    ) -> Result<(usize, Vec<f32>)> {
        let ws = (window_s * SR as f32).round() as usize;
        let gs = (guard_s * SR as f32).round() as usize;
        let step = ws
            .checked_sub(2 * gs)
            .filter(|&s| s > 0)
            .ok_or_else(|| anyhow!("window_s ({window_s}s) must exceed 2 * guard_s ({guard_s}s)"))?;

        let n = pcm.len();
        let mut pieces: Vec<f32> = Vec::new();
        let mut pos = 0usize;
        while pos < n {
            let s = pos.saturating_sub(gs);
            let (commit_end, e) = if pos + step + gs >= n {
                (n, n)
            } else {
                (pos + step, pos + step + gs)
            };
            let (_t, feat) = self.compute_spectrogram(&pcm[s..e]);
            let (tp, logp) = self.forward_spectrogram(&feat)?;
            let t0 = pcm_to_out_idx(pos.saturating_sub(s)).min(tp);
            let t1 = if commit_end >= n {
                tp
            } else {
                pcm_to_out_idx(commit_end - s)
            }
            .min(tp);
            if t1 > t0 {
                pieces.extend_from_slice(&logp[t0 * self.n_classes..t1 * self.n_classes]);
            }
            pos = commit_end;
        }

        if pieces.is_empty() {
            let (_t, feat) = self.compute_spectrogram(pcm);
            let (_tp, logp) = self.forward_spectrogram(&feat)?;
            Ok((logp.len() / self.n_classes, logp))
        } else {
            Ok((pieces.len() / self.n_classes, pieces))
        }
    }

    /// Streaming decode of a whole clip to text.
    pub fn streaming_decode_text(&self, pcm: &[f32], window_s: f32, guard_s: f32) -> Result<String> {
        let (_n, logp) = self.streaming_log_probs(pcm, window_s, guard_s)?;
        Ok(self.decode_log_probs_text(&logp))
    }

    /// Greedy CTC decode of flattened `(T, n_classes)` log-probabilities to text
    /// using this model's dynamic vocabulary.
    pub fn decode_log_probs_text(&self, log_probs: &[f32]) -> String {
        ctc_greedy_advance_n(
            &mut 0usize,
            log_probs,
            self.n_classes,
        )
        .into_iter()
        .map(|i| self.token_text(i))
        .collect()
    }
}

// --------------------------------------------------------------------------- //
// Spectrogram front-end implementation
// --------------------------------------------------------------------------- //

fn raw_magnitudes(pcm: &[f32], fft: &dyn Fft<f32>, hann: &[f32]) -> (usize, Vec<f32>) {
    let n = pcm.len();
    // Uncentered framing; short clips are zero-padded to one frame.
    let n_frames = if n < N_FFT { 1 } else { (n - N_FFT) / HOP + 1 };

    let mut mag = vec![0.0f32; n_frames * N_FBIN];
    let mut buf = vec![Complex::new(0.0f32, 0.0f32); N_FFT];

    for k in 0..n_frames {
        let start = k * HOP;
        for i in 0..N_FFT {
            let s = if start + i < n { pcm[start + i] } else { 0.0 };
            buf[i] = Complex::new(s * hann[i], 0.0);
        }
        fft.process(&mut buf);
        for b in F_BIN_START..F_BIN_END {
            let c = buf[b];
            mag[k * N_FBIN + (b - F_BIN_START)] = (c.re * c.re + c.im * c.im).sqrt();
        }
    }

    (n_frames, mag)
}

/// `noise_q85_log1p` normalisation over the whole `(T, 72)` window.
fn normalize_mag(mag: &[f32]) -> Vec<f32> {
    let mut sorted = mag.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let nn = sorted.len();
    let pos = 0.85 * (nn as f64 - 1.0);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = (pos - lo as f64) as f32;
    let q85 = sorted[lo] + frac * (sorted[hi] - sorted[lo]);
    // v2 spec: peak-relative floor bounds ultra-clean clips.
    let peak = mag.iter().cloned().fold(0.0f32, f32::max);
    let floor = q85.max(peak * 1e-3).max(1e-5);

    mag.iter().map(|m| (*m / floor).ln_1p()).collect()
}

// --------------------------------------------------------------------------- //
// Forward pass implementation
// --------------------------------------------------------------------------- //

/// Conv2d (single batch, zero padding, no dilation, groups=1).
/// `input` is `(C_in, H_in, W_in)` row-major; returns `(C_out, H_out, W_out)`
/// row-major.
#[allow(clippy::too_many_arguments)]
fn conv2d(
    input: &[f32],
    weight: &[f32],
    bias: &[f32],
    c_in: usize,
    h_in: usize,
    w_in: usize,
    c_out: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    ph: usize,
    pw: usize,
) -> Vec<f32> {
    let h_out = (h_in + 2 * ph - kh) / sh + 1;
    let w_out = (w_in + 2 * pw - kw) / sw + 1;
    let mut out = vec![0.0f32; c_out * h_out * w_out];

    // One weight at a time over a whole row, which the compiler can vectorise.
    // The terms of each output are added in the order of the plain loops
    // (input channel, kernel row, kernel column), so the result is the same.
    for oc in 0..c_out {
        let plane = &mut out[oc * h_out * w_out..(oc + 1) * h_out * w_out];
        plane.fill(bias[oc]);
        for (oh, row) in plane.chunks_exact_mut(w_out).enumerate() {
            for ic in 0..c_in {
                for i in 0..kh {
                    let Some(ih) = (oh * sh + i).checked_sub(ph).filter(|&ih| ih < h_in) else {
                        continue;
                    };
                    let start = (ic * h_in + ih) * w_in;
                    let source = &input[start..start + w_in];
                    for j in 0..kw {
                        let w = weight[((oc * c_in + ic) * kh + i) * kw + j];
                        // the outputs whose input column, ow * sw + j - pw, exists
                        let first = pw.saturating_sub(j).div_ceil(sw);
                        let from = first * sw + j - pw;
                        if first >= w_out || from >= w_in {
                            continue;
                        }
                        if sw == 1 {
                            for (o, x) in row[first..].iter_mut().zip(&source[from..]) {
                                *o += w * x;
                            }
                        } else {
                            for (o, x) in row[first..].iter_mut().zip(source[from..].iter().step_by(sw)) {
                                *o += w * x;
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

fn layer_norm(x: &mut [f32], weight: &[f32], bias: &[f32], eps: f32) {
    let n = x.len();
    let mean = x.iter().sum::<f32>() / n as f32;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n as f32;
    let inv = 1.0 / (var + eps).sqrt();
    for (i, v) in x.iter_mut().enumerate() {
        *v = (*v - mean) * inv * weight[i] + bias[i];
    }
}

/// A `[rows, cols]` matrix by columns, as `add_product` wants it.
fn transposed(weight: &[f32], cols: usize) -> Vec<f32> {
    let rows = weight.len() / cols;
    let mut out = Vec::with_capacity(weight.len());
    for c in 0..cols {
        out.extend((0..rows).map(|r| weight[r * cols + c]));
    }
    out
}

/// `acc += W x`, with the columns of `W` one after the other. One column at a
/// time over all outputs, which the compiler can vectorise; the terms of each
/// output are added in the order of a plain dot product, so the result is the same.
fn add_product(acc: &mut [f32], columns: &[f32], x: &[f32]) {
    for (column, x) in columns.chunks_exact(acc.len()).zip(x) {
        for (a, w) in acc.iter_mut().zip(column) {
            *a += w * x;
        }
    }
}

/// One direction of one GRU layer (PyTorch `r,z,n` gate order).
#[allow(clippy::too_many_arguments)]
fn gru_direction(
    xs: &[f32], // [T, h_in] row-major
    h_in: usize,
    hidden: usize,
    w_ih: &[f32], // [3H, h_in]
    w_hh: &[f32], // [3H, H]
    b_ih: &[f32], // [3H]
    b_hh: &[f32], // [3H]
    reverse: bool,
    out: &mut [f32], // [T, H]
) {
    let t_steps = xs.len() / h_in;
    let mut h = vec![0.0f32; hidden];
    let mut new_h = vec![0.0f32; hidden];
    let mut acc = vec![0.0f32; 3 * hidden];
    let mut ih_n = vec![0.0f32; hidden];
    let w_ih = transposed(w_ih, h_in);
    let w_hh = transposed(w_hh, hidden);

    let range: Box<dyn Iterator<Item = usize>> = if reverse {
        Box::new((0..t_steps).rev())
    } else {
        Box::new(0..t_steps)
    };

    for t in range {
        let x = &xs[t * h_in..(t + 1) * h_in];
        // r and z: both products in one sum; n: apart, as r scales the second
        for (j, a) in acc.iter_mut().enumerate() {
            *a = if j < 2 * hidden { b_ih[j] + b_hh[j] } else { b_ih[j] };
        }
        add_product(&mut acc, &w_ih, x);
        ih_n.copy_from_slice(&acc[2 * hidden..]);
        acc[2 * hidden..].copy_from_slice(&b_hh[2 * hidden..]);
        add_product(&mut acc, &w_hh, &h);
        for j in 0..hidden {
            let r = sigmoid(acc[j]);
            let z = sigmoid(acc[hidden + j]);
            let n = (ih_n[j] + r * acc[2 * hidden + j]).tanh();
            new_h[j] = (1.0 - z) * n + z * h[j];
        }
        h.copy_from_slice(&new_h);
        out[t * hidden..(t + 1) * hidden].copy_from_slice(&h);
    }
}

fn forward_impl(feat: &[f32], t: usize, tensors: &[Tensor], n_classes: usize) -> Result<Vec<f32>> {
    let get = |name: &str| -> Result<&[f32]> {
        tensors
            .iter()
            .find(|tt| tt.name == name)
            .map(|tt| tt.data.as_slice())
            .ok_or_else(|| anyhow!("missing tensor {name:?}"))
    };

    // ---- conv1 (1->24, k=3, s=(2,2), p=1) + SiLU ----
    let w1 = get("conv1.weight")?;
    let b1 = get("conv1.bias")?;
    let mut h1 = conv2d(feat, w1, b1, 1, t, N_FBIN, 24, 3, 3, 2, 2, 1, 1);
    for v in h1.iter_mut() {
        *v = silu(*v);
    }
    let h1_t = t.div_ceil(2);
    let h1_f = 36;

    // ---- conv2 (24->48, k=3, s=(1,2), p=1) + SiLU ----
    let w2 = get("conv2.weight")?;
    let b2 = get("conv2.bias")?;
    let mut h2 = conv2d(&h1, w2, b2, 24, h1_t, h1_f, 48, 3, 3, 1, 2, 1, 1);
    for v in h2.iter_mut() {
        *v = silu(*v);
    }
    let h2_f = 18;

    // ---- conv3 (48->64, k=3, s=(1,2), p=1) + SiLU ----
    let w3 = get("conv3.weight")?;
    let b3 = get("conv3.bias")?;
    let mut h3 = conv2d(&h2, w3, b3, 48, h1_t, h2_f, C_OUT, 3, 3, 1, 2, 1, 1);
    for v in h3.iter_mut() {
        *v = silu(*v);
    }

    // ---- flatten [C=64, T', F=9] -> [T', 576], index = c*F + f ----
    let t_out = h1_t;
    let mut flat = vec![0.0f32; t_out * FC_IN];
    for tt in 0..t_out {
        for c in 0..C_OUT {
            for f in 0..F_OUT {
                flat[tt * FC_IN + c * F_OUT + f] = h3[(c * t_out + tt) * F_OUT + f];
            }
        }
    }

    // ---- fc (576->128) ----
    let w_fc = transposed(get("fc.weight")?, FC_IN);
    let b_fc = get("fc.bias")?;
    let mut fc_out = vec![0.0f32; t_out * 128];
    for tt in 0..t_out {
        let row = &flat[tt * FC_IN..(tt + 1) * FC_IN];
        let out_row = &mut fc_out[tt * 128..(tt + 1) * 128];
        out_row.copy_from_slice(&b_fc[..128]);
        add_product(out_row, &w_fc, row);
    }

    // ---- LayerNorm(128, eps=1e-5) + SiLU ----
    let w_ln = get("ln.weight")?;
    let b_ln = get("ln.bias")?;
    for tt in 0..t_out {
        let row = &mut fc_out[tt * 128..(tt + 1) * 128];
        layer_norm(row, w_ln, b_ln, 1e-5);
        for v in row.iter_mut() {
            *v = silu(*v);
        }
    }

    // ---- 2-layer BiGRU ----
    let gru_out = bigru(fc_out.as_slice(), t_out, tensors)?;

    // ---- head (192->n_classes) + LogSoftmax ----
    let w_head = transposed(get("head.weight")?, 192);
    let b_head = get("head.bias")?;
    let mut logits = vec![0.0f32; t_out * n_classes];
    for tt in 0..t_out {
        let row = &gru_out[tt * 192..(tt + 1) * 192];
        let out_row = &mut logits[tt * n_classes..(tt + 1) * n_classes];
        out_row.copy_from_slice(&b_head[..n_classes]);
        add_product(out_row, &w_head, row);
        log_softmax_inplace(out_row);
    }

    Ok(logits)
}

/// Two-layer bidirectional GRU.  Input `xs` is `[T, 128]`; output `[T, 192]`.
fn bigru(xs: &[f32], t_steps: usize, tensors: &[Tensor]) -> Result<Vec<f32>> {
    let get = |name: &str| -> Result<&[f32]> {
        tensors
            .iter()
            .find(|tt| tt.name == name)
            .map(|tt| tt.data.as_slice())
            .ok_or_else(|| anyhow!("missing tensor {name:?}"))
    };

    // Layer 0 forward / backward (input 128 -> hidden 96).
    let mut hf0 = vec![0.0f32; t_steps * HIDDEN];
    let mut hb0 = vec![0.0f32; t_steps * HIDDEN];
    gru_direction(
        xs,
        128,
        HIDDEN,
        get("gru.weight_ih_l0")?,
        get("gru.weight_hh_l0")?,
        get("gru.bias_ih_l0")?,
        get("gru.bias_hh_l0")?,
        false,
        &mut hf0,
    );
    gru_direction(
        xs,
        128,
        HIDDEN,
        get("gru.weight_ih_l0_reverse")?,
        get("gru.weight_hh_l0_reverse")?,
        get("gru.bias_ih_l0_reverse")?,
        get("gru.bias_hh_l0_reverse")?,
        true,
        &mut hb0,
    );

    // y0 = concat(hf0, hb0) [192].
    let mut y0 = vec![0.0f32; t_steps * 192];
    for tt in 0..t_steps {
        y0[tt * 192..tt * 192 + HIDDEN].copy_from_slice(&hf0[tt * HIDDEN..(tt + 1) * HIDDEN]);
        y0[tt * 192 + HIDDEN..(tt + 1) * 192]
            .copy_from_slice(&hb0[tt * HIDDEN..(tt + 1) * HIDDEN]);
    }

    // Layer 1 forward / backward (input 192 -> hidden 96).
    let mut hf1 = vec![0.0f32; t_steps * HIDDEN];
    let mut hb1 = vec![0.0f32; t_steps * HIDDEN];
    gru_direction(
        &y0,
        192,
        HIDDEN,
        get("gru.weight_ih_l1")?,
        get("gru.weight_hh_l1")?,
        get("gru.bias_ih_l1")?,
        get("gru.bias_hh_l1")?,
        false,
        &mut hf1,
    );
    gru_direction(
        &y0,
        192,
        HIDDEN,
        get("gru.weight_ih_l1_reverse")?,
        get("gru.weight_hh_l1_reverse")?,
        get("gru.bias_ih_l1_reverse")?,
        get("gru.bias_hh_l1_reverse")?,
        true,
        &mut hb1,
    );

    // y1 = concat(hf1, hb1) [192].
    let mut y1 = vec![0.0f32; t_steps * 192];
    for tt in 0..t_steps {
        y1[tt * 192..tt * 192 + HIDDEN].copy_from_slice(&hf1[tt * HIDDEN..(tt + 1) * HIDDEN]);
        y1[tt * 192 + HIDDEN..(tt + 1) * 192]
            .copy_from_slice(&hb1[tt * HIDDEN..(tt + 1) * HIDDEN]);
    }
    Ok(y1)
}

fn log_softmax_inplace(row: &mut [f32]) {
    let mut max = f32::NEG_INFINITY;
    for &v in row.iter() {
        if v > max {
            max = v;
        }
    }
    let mut sum = 0.0f32;
    for &v in row.iter() {
        sum += (v - max).exp();
    }
    let lsum = sum.ln();
    for v in row.iter_mut() {
        *v = (*v - max) - lsum;
    }
}

// --------------------------------------------------------------------------- //
// CTC greedy decoding
// --------------------------------------------------------------------------- //

/// Greedy best-path CTC decode: collapse repeats, drop blanks.
/// `log_probs` is `(T, C)` flattened; returns token indices.
///
/// Uses the embedded class width (kept for the Python↔Rust parity tests).
pub fn ctc_greedy_decode(log_probs: &[f32]) -> Vec<usize> {
    ctc_greedy_advance_n(&mut 0usize, log_probs, N_CLASSES)
}

/// Greedy decode to text (embedded vocabulary).
pub fn ctc_greedy_decode_text(log_probs: &[f32]) -> String {
    ctc_greedy_decode(log_probs)
        .into_iter()
        .map(|i| VOCAB.get(i).copied().unwrap_or(""))
        .collect()
}

/// Map a sample count (from a window's start) to a model output index,
/// mirroring `spec.pcm_to_out_idx`.  Returns 0 for a count of zero.
#[inline]
fn pcm_to_out_idx(n_samples: usize) -> usize {
    if n_samples == 0 {
        0
    } else {
        (n_samples as f32 / OUT_HOP as f32).round() as usize
    }
}

/// Greedy CTC decode of `log_probs` starting from `prev` (the last token index
/// already seen) with an explicit class width.  Returns the newly emitted token
/// indices and advances `prev`.
///
/// This is the O(1)-memory incremental collapse used by `StreamingCwDecoder`:
/// greedy CTC is a left-to-right state machine whose only state is `prev`, so
/// decoding a region starting from the carried `prev` is bit-identical to
/// decoding the concatenated sequence.
#[inline]
pub fn ctc_greedy_advance_n(prev: &mut usize, log_probs: &[f32], n_classes: usize) -> Vec<usize> {
    let t = log_probs.len() / n_classes;
    let mut out = Vec::new();
    for i in 0..t {
        let row = &log_probs[i * n_classes..(i + 1) * n_classes];
        let mut best = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (j, &v) in row.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best = j;
            }
        }
        if best != *prev && best != 0 {
            out.push(best);
        }
        *prev = best;
    }
    out
}

/// One argmax step: the best token index and its log-probability for a single
/// output frame.
#[inline]
fn argmax_step(row: &[f32]) -> (usize, f32) {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (j, &v) in row.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best = j;
        }
    }
    (best, best_v)
}

// --------------------------------------------------------------------------- //
// Streaming decoder
// --------------------------------------------------------------------------- //

/// Signal metrics estimated from the active (key-down) audio of a transmission.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SignalMetrics {
    /// Peak active carrier frequency (Hz), refined with 3-point parabolic
    /// interpolation across the 12.5 Hz bins.
    pub tone_hz: Option<f32>,
    /// Narrowband carrier SNR in dB on active frames.
    pub snr_db: Option<f32>,
    /// Estimated keying speed (words per minute).
    pub wpm: Option<u32>,
    /// Three-character RST report (`R` = readability, `S` = strength,
    /// `T` = tone).
    pub rst: Option<String>,
}

/// One push of audio into the streaming decoder.
#[derive(Clone, Debug, Default)]
pub struct StreamUpdate {
    /// Newly-finalised text since the previous push (non-overlapping committed
    /// sliding-window regions, exactly as `spec.streaming_decode`).
    pub committed: String,
    /// Greedy decode of everything committed so far plus the in-progress tail.
    pub preview: String,
    /// True when the audio-clock idle timeout fired this push (a transmission
    /// ended).
    pub message_end: bool,
    /// Mean token confidence of the tokens emitted in this push's committed
    /// delta (`None` when the delta is empty or all blank).
    pub confidence: Option<f32>,
    /// Current signal metrics (`None` when no active signal has been seen).
    pub metrics: Option<SignalMetrics>,
}

/// Streaming-decoder tunables.
#[derive(Clone, Debug)]
pub struct DecoderConfig {
    /// Audio-clock idle timeout in seconds: emit `message_end` when the band has
    /// been blank for this long after a message (independent of `--dot`).
    pub idle_timeout_s: f32,
    /// CTC confidence gate threshold; `0.0` disables the gate (and the
    /// isolated-character suppression).
    pub min_confidence: f32,
    /// Quiet-window spectral-peakedness threshold (dB); `<= 0.0` disables the
    /// forward-pass skip.
    pub min_snr_db: f32,
    /// Skip the intermediate 0.4 s preview forward passes.
    pub no_preview: bool,
    /// Recognise the prosigns the model has no class for (`<SK>`, `<BK>`, ...)
    /// by their timing (see `prosign`).
    pub prosigns: bool,
    /// Apply a per-window tonal-gated ±150 Hz carrier bandpass before the
    /// spectrogram/forward pass, to suppress broadband key clicks.  Off by
    /// default (the bandpass can strip reverb tails on indirect samples).
    pub click_filter: bool,
}

/// A piece of decoded text and when its keying started, in seconds of audio.
pub type TimedToken = (String, f64);

impl Default for DecoderConfig {
    fn default() -> Self {
        Self {
            idle_timeout_s: 3.0,
            min_confidence: 0.35,
            min_snr_db: 4.0,
            no_preview: false,
            prosigns: true,
            click_filter: false,
        }
    }
}

impl DecoderConfig {
    /// Disable the CTC confidence gate and the quiet-window skip, so the
    /// incremental collapse is bit-identical to the legacy batch decode.  Used
    /// by the streaming-parity tests.
    pub fn parity() -> Self {
        Self {
            idle_timeout_s: 3.0,
            min_confidence: 0.0,
            min_snr_db: 0.0,
            no_preview: false,
            prosigns: false,
            click_filter: false,
        }
    }
}

/// An open (in-progress) CTC non-blank run during collapse.
struct OpenRun {
    /// When it started (seconds of audio).
    at: f64,
    index: usize,
    max_logp: f32,
    blank_before_s: f32,
}

/// A candidate token awaiting an isolation decision (its trailing blank gap is
/// still accumulating).
struct Pending {
    at: f64,
    index: usize,
    confidence: f32,
    blank_before_s: f32,
}

/// Incremental signal-metrics estimator over committed raw spectrogram frames.
struct SignalEstimator {
    /// Raw magnitudes of committed frames, flattened `(n_frames, N_FBIN)`.
    frames: Vec<f32>,
}

impl SignalEstimator {
    fn new() -> Self {
        Self { frames: Vec::new() }
    }

    fn push(&mut self, mag: &[f32]) {
        self.frames.extend_from_slice(mag);
        // Bound memory: keep the most recent ~10 minutes of frames.
        const MAX_FRAMES: usize = 20_000;
        let n_frames = self.frames.len() / N_FBIN;
        if n_frames > MAX_FRAMES {
            let drop = (n_frames - MAX_FRAMES) * N_FBIN;
            self.frames.drain(..drop);
        }
    }

    fn clear(&mut self) {
        self.frames.clear();
    }

    fn has_signal(&self) -> bool {
        !self.frames.is_empty()
    }

    #[allow(clippy::needless_range_loop)]
    fn estimate(&self, mean_confidence: Option<f32>) -> SignalMetrics {
        let n_frames = self.frames.len() / N_FBIN;
        if n_frames == 0 {
            return SignalMetrics::default();
        }

        // Per-bin mean magnitude over all committed frames.
        let mut bin_mean = [0.0f64; N_FBIN];
        for f in 0..n_frames {
            let row = &self.frames[f * N_FBIN..(f + 1) * N_FBIN];
            for (b, &m) in row.iter().enumerate() {
                bin_mean[b] += m as f64;
            }
        }
        for b in bin_mean.iter_mut() {
            *b /= n_frames as f64;
        }

        // Peak carrier bin + parabolic refinement.
        let tone_bin = argmax_f64(&bin_mean);
        let tone_hz = refine_tone_hz(tone_bin, &bin_mean);

        // Envelope = summed magnitude over `tone_bin ± 1` bin, so a carrier that
        // straddles two bins (drift or a fractional bin position) still yields a
        // strong key-down envelope.  The threshold sits midway between the noise
        // floor and the peak.
        let env: Vec<f64> = (0..n_frames)
            .map(|f| {
                let row = &self.frames[f * N_FBIN..(f + 1) * N_FBIN];
                let lo = tone_bin.saturating_sub(1);
                let hi = (tone_bin + 2).min(N_FBIN);
                (lo..hi).map(|b| row[b] as f64).sum()
            })
            .collect();
        let noise_floor = median_f64(&env);
        let peak_env = env.iter().cloned().fold(0.0f64, f64::max);
        let thresh = noise_floor + 0.5 * (peak_env - noise_floor);
        let key_down: Vec<bool> = env.iter().map(|&e| e > thresh).collect();

        // Per-bin mean *power* over key-down frames only (so the carrier and the
        // local noise share the same AGC / passband, and key-up silence is
        // excluded from both).
        let mut key_p = [0.0f64; N_FBIN];
        let mut key_n = 0usize;
        for (f, &k) in key_down.iter().enumerate() {
            if !k {
                continue;
            }
            let row = &self.frames[f * N_FBIN..(f + 1) * N_FBIN];
            for (b, &m) in row.iter().enumerate() {
                let p = (m as f64) * (m as f64);
                key_p[b] += p;
            }
            key_n += 1;
        }

        let (snr_db, concentration) = if key_n > 0 {
            for b in key_p.iter_mut() {
                *b /= key_n as f64;
            }

            // Standard 100 Hz narrowband CW SNR (key-down frames only).
            let lo = tone_bin.saturating_sub(1);
            let hi = (tone_bin + 2).min(N_FBIN);
            let p_sig: f64 = (lo..hi).map(|b| key_p[b]).sum();

            // Local passband noise per bin: neighbor bins c-6..=c-3 and
            // c+3..=c+6 (inside the CW filter passband, not the stopband).
            let mut nb: Vec<f64> = Vec::with_capacity(8);
            for b in tone_bin.saturating_sub(6)..tone_bin.saturating_sub(2) {
                nb.push(key_p[b]);
            }
            for b in (tone_bin + 3)..(tone_bin + 7) {
                if b < N_FBIN {
                    nb.push(key_p[b]);
                }
            }
            let p_noise_bin = if nb.is_empty() { 0.0 } else { median_f64(&nb) };
            let p_noise_100hz = p_noise_bin * 8.0;
            let p_signal_net = (p_sig - 3.0 * p_noise_bin).max(1e-12);
            let snr = (10.0 * (p_signal_net / p_noise_100hz.max(1e-12)).log10()).clamp(-10.0, 50.0);

            // Spectral concentration: 3-bin power / local 13-bin power.
            let sum_in: f64 = (tone_bin.saturating_sub(1)..(tone_bin + 2).min(N_FBIN))
                .map(|b| key_p[b])
                .sum();
            let sum_win: f64 = (tone_bin.saturating_sub(6)..(tone_bin + 7).min(N_FBIN))
                .map(|b| key_p[b])
                .sum();
            let conc = if sum_win > 0.0 {
                (sum_in / sum_win).clamp(0.0, 1.0) as f32
            } else {
                0.0
            };
            (Some(snr as f32), Some(conc))
        } else {
            (None, None)
        };

        // WPM from key-down mark lengths (15 ms envelope).
        let wpm = if key_down.iter().any(|&k| k) {
            let mut marks: Vec<f32> = Vec::new();
            let mut run = 0usize;
            for &k in &key_down {
                if k {
                    run += 1;
                } else if run > 0 {
                    marks.push(run as f32 * FRAME_S);
                    run = 0;
                }
            }
            if run > 0 {
                marks.push(run as f32 * FRAME_S);
            }
            if marks.len() >= 4 {
                let dit = percentile_f32(&mut marks, 0.25);
                let w = (1.2 / dit.max(1e-3)).round().clamp(5.0, 50.0);
                Some(w as u32)
            } else {
                None
            }
        } else {
            None
        };

        SignalMetrics {
            tone_hz,
            snr_db,
            wpm,
            rst: make_rst(mean_confidence, snr_db, concentration),
        }
    }
}

/// Index of the maximum element of a `f64` slice (first on ties).
fn argmax_f64(v: &[f64]) -> usize {
    v.iter()
        .enumerate()
        .fold(0usize, |best, (i, &x)| if x > v[best] { i } else { best })
}

fn median_f64(v: &[f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let mut s: Vec<f64> = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    }
}

fn percentile_f32(v: &mut [f32], p: f32) -> f32 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    if v.is_empty() {
        return 0.0;
    }
    let pos = p * (v.len() - 1) as f32;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f32;
    v[lo] + frac * (v[hi] - v[lo])
}

/// Refine a peak bin's frequency with 3-point parabolic interpolation.
fn refine_tone_hz(bin: usize, mean: &[f64]) -> Option<f32> {
    if bin == 0 || bin + 1 >= mean.len() {
        return Some((F_BIN_START + bin) as f32 * BIN_HZ);
    }
    let y0 = mean[bin - 1];
    let y1 = mean[bin];
    let y2 = mean[bin + 1];
    let denom = 2.0 * y1 - y0 - y2;
    let delta = if denom.abs() > 1e-12 {
        (0.5 * (y2 - y0) / denom).clamp(-1.0, 1.0)
    } else {
        0.0
    };
    Some((F_BIN_START as f32 + bin as f32 + delta as f32) * BIN_HZ)
}

/// `R` (readability) from mean CTC confidence.
fn rst_readability(conf: f32) -> char {
    if conf >= 0.92 {
        '5'
    } else if conf >= 0.80 {
        '4'
    } else if conf >= 0.65 {
        '3'
    } else if conf >= 0.45 {
        '2'
    } else {
        '1'
    }
}

/// `S` (strength) from 100 Hz narrowband CW SNR (dB).
fn rst_strength(snr_db: f32) -> char {
    if snr_db >= 19.0 {
        '9'
    } else if snr_db >= 15.0 {
        '8'
    } else if snr_db >= 12.0 {
        '7'
    } else if snr_db >= 9.0 {
        '6'
    } else if snr_db >= 6.0 {
        '5'
    } else if snr_db >= 3.0 {
        '4'
    } else if snr_db >= 0.0 {
        '3'
    } else if snr_db >= -3.0 {
        '2'
    } else {
        '1'
    }
}

/// `T` (tone) from spectral concentration in the carrier bin ±1 vs ±6 bins.
fn rst_tone(concentration: f32) -> char {
    if concentration >= 0.85 {
        '9'
    } else if concentration >= 0.70 {
        '8'
    } else if concentration >= 0.55 {
        '7'
    } else if concentration >= 0.40 {
        '6'
    } else {
        '5'
    }
}

fn make_rst(conf: Option<f32>, snr: Option<f32>, concentration: Option<f32>) -> Option<String> {
    let r = conf.map(rst_readability)?;
    let s = snr.map(rst_strength)?;
    let t = concentration.map(rst_tone)?;
    Some(format!("{r}{s}{t}"))
}

/// Peak narrowband local contrast (dB) of a raw magnitude spectrogram.
///
/// A short ~0.6 s sliding sub-window (40 frames, 10-frame hop) is averaged in
/// power, and its strongest bin's power is compared to the median power of its
/// *local* neighbours (bins within ±6, excluding ±2) taken from the *full
/// window* time-average — a stable noise floor.  The maximum across sub-windows
/// is returned, so a brief 0.4 s reply inside a longer window still stands out,
/// while flat broadband or narrowband-filter noise stays below the gate.
#[allow(clippy::needless_range_loop)]
fn peak_narrowband_snr_db(mag: &[f32]) -> f32 {
    let n_frames = mag.len() / N_FBIN;
    if n_frames == 0 {
        return f32::NEG_INFINITY;
    }

    // Stable full-window time-averaged power spectrum (noise floor reference).
    let mut full_p = [0.0f64; N_FBIN];
    for f in 0..n_frames {
        let row = &mag[f * N_FBIN..(f + 1) * N_FBIN];
        for (b, &m) in row.iter().enumerate() {
            let p = (m as f64) * (m as f64);
            full_p[b] += p;
        }
    }
    for b in full_p.iter_mut() {
        *b /= n_frames as f64;
    }

    const SUBWIN: usize = 40; // ~0.6 s (still short enough for a 0.4 s reply)
    const HOP_WIN: usize = 10;

    let mut best_db = f32::NEG_INFINITY;
    let mut start = 0usize;
    while start < n_frames {
        let end = (start + SUBWIN).min(n_frames);
        let count = end - start;

        let mut sub_p = [0.0f64; N_FBIN];
        for f in start..end {
            let row = &mag[f * N_FBIN..(f + 1) * N_FBIN];
            for (b, &m) in row.iter().enumerate() {
                let p = (m as f64) * (m as f64);
                sub_p[b] += p;
            }
        }
        for b in sub_p.iter_mut() {
            *b /= count as f64;
        }

        let peak_bin = argmax_f64(&sub_p);
        let mut neighbors = Vec::with_capacity(8);
        for b in peak_bin.saturating_sub(6)..(peak_bin + 7).min(N_FBIN) {
            if b + 2 < peak_bin || b > peak_bin + 2 {
                neighbors.push(full_p[b]);
            }
        }
        if !neighbors.is_empty() {
            let med = median_f64(&neighbors).max(1e-12);
            let db = 10.0 * (sub_p[peak_bin] / med).log10();
            if db as f32 > best_db {
                best_db = db as f32;
            }
        }

        if end >= n_frames {
            break;
        }
        start += HOP_WIN;
    }
    best_db
}

/// Put the first character of a window where its signal starts.
///
/// The model marks every character close to where its keying begins, except the
/// first of a window: that one it marks at the window's very first frame,
/// however much silence or noise comes before the signal.  In a sliding window
/// that frame lies in the left guard, whose tokens are discarded as already
/// committed, so the first character of a transmission that followed a few
/// seconds of quiet was lost ("QRL?" came out as "RL?").  This moves the token
/// to the first key-down in the window.  Where the window opens in the middle
/// of a transmission that is the window's start, and nothing moves.
fn place_first_token(logp: &mut [f32], raw_mag: &[f32], n_classes: usize) {
    let rows = logp.len() / n_classes;
    let tok_at = |logp: &[f32], i: usize| argmax_step(&logp[i * n_classes..(i + 1) * n_classes]).0;
    if rows == 0 {
        return;
    }
    let tok = tok_at(logp, 0);
    if tok == 0 || tok == 1 {
        return;
    }
    let run = (1..rows)
        .find(|&i| tok_at(logp, i) != tok)
        .unwrap_or(rows);
    // It stays before the next character, with a blank between them.
    let next = (run..rows).find(|&i| tok_at(logp, i) != 0).unwrap_or(rows);
    let Some(onset) = first_key_down(raw_mag) else {
        return;
    };
    // One output frame is two spectrogram frames.
    let target = (onset / 2).min(next.saturating_sub(2));
    if target < run {
        return;
    }
    let row = logp[..n_classes].to_vec();
    for i in 0..run {
        let r = &mut logp[i * n_classes..(i + 1) * n_classes];
        r.fill(f32::NEG_INFINITY);
        r[0] = 0.0;
    }
    logp[target * n_classes..(target + 1) * n_classes].copy_from_slice(&row);
}

/// First spectrogram frame with the key down: where the strongest tone first
/// rises, for three frames (45 ms) on average, over the level halfway (in dB)
/// between its quiet and its loud frames.  None if it has no such contrast.
fn first_key_down(mag: &[f32]) -> Option<usize> {
    let n_frames = mag.len() / N_FBIN;
    if n_frames < 3 {
        return None;
    }
    let mut power = [0.0f64; N_FBIN];
    for row in mag.chunks_exact(N_FBIN) {
        for (p, &m) in power.iter_mut().zip(row) {
            *p += (m as f64) * (m as f64);
        }
    }
    let bin = argmax_f64(&power);
    let (lo, hi) = (bin.saturating_sub(1), (bin + 2).min(N_FBIN));
    let env: Vec<f64> = mag
        .chunks_exact(N_FBIN)
        .map(|row| row[lo..hi].iter().map(|&m| (m as f64) * (m as f64)).sum())
        .collect();
    let smooth: Vec<f64> = env.windows(3).map(|w| w.iter().sum::<f64>() / 3.0).collect();
    let mut sorted = smooth.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let loud = sorted[(sorted.len() - 1) * 98 / 100];
    // Keying gaps can be digitally silent, and a transceiver that mutes its
    // receiver while it sends was hearing band noise until then: noise that is
    // louder than those gaps must not count as keying.  So the threshold is
    // never more than 10 dB under the loud frames.
    let quiet = sorted[(sorted.len() - 1) / 10].max(loud * 1e-2);
    if loud < quiet * 4.0 {
        return None;
    }
    let threshold = (quiet * loud).sqrt();
    smooth.iter().position(|&p| p >= threshold)
}

/// Time-averaged raw-STFT power spectrum of an in-band magnitude spectrogram:
/// returns `(peak_bin_index, peak_power, median_power)` over the 72 in-band bins
/// (300–1187.5 Hz), or `None` for an empty spectrogram.  The bin index is
/// relative to `F_BIN_START`.
fn carrier_stats(raw_mag: &[f32]) -> Option<(usize, f64, f64)> {
    let n_frames = raw_mag.len() / N_FBIN;
    if n_frames == 0 {
        return None;
    }
    let mut power = [0.0f64; N_FBIN];
    for f in 0..n_frames {
        let row = &raw_mag[f * N_FBIN..(f + 1) * N_FBIN];
        for (b, &m) in row.iter().enumerate() {
            let p = (m as f64) * (m as f64);
            power[b] += p;
        }
    }
    for b in power.iter_mut() {
        *b /= n_frames as f64;
    }
    let peak_idx = argmax_f64(&power);
    let peak_power = power[peak_idx];
    let median_power = median_f64(&power);
    Some((peak_idx, peak_power, median_power))
}

/// Tonal-gated ±150 Hz Butterworth bandpass for broadband key-click suppression.
///
/// Returns `Some(filtered_pcm)` only when the raw window has a genuine tonal
/// carrier — peak bin power > 3× the median bin power across the 72 in-band
/// bins, with the carrier comfortably inside the Nyquist-safe band.  Otherwise
/// returns `None` to bypass cleanly: filtering white noise or silence would
/// create a narrowband hump the model could hallucinate on.
fn click_filter_pcm(win: &[f32], raw_mag: &[f32]) -> Option<Vec<f32>> {
    let (peak_idx, peak_power, median_power) = carrier_stats(raw_mag)?;
    if !(median_power > 0.0 && peak_power / median_power > 3.0) {
        return None;
    }
    let f0 = (F_BIN_START + peak_idx) as f64 * (SR as f64 / N_FFT as f64);
    if !(f0 > 160.0 && f0 < (SR as f64 / 2.0) - 160.0) {
        return None;
    }
    let mut bp = crate::filter::BandpassFilter::new(2, f0, 300.0, SR as f64).ok()?;
    let win_f64: Vec<f64> = win.iter().map(|&x| x as f64).collect();
    let filtered = bp.apply(&win_f64);
    Some(filtered.into_iter().map(|x| x as f32).collect())
}

/// Incremental sliding-window decoder for live audio.
///
/// Audio is pushed at its native sample rate (any rate; multi-channel input is
/// downmixed by the caller).  Internally it is anti-alias resampled to 3200 Hz,
/// buffered, and decoded in exact non-overlapping committed intervals
/// `[pos, commit_end)` using a `guard_s` left + right context window, matching
/// `spec.streaming_decode` (v2).
///
/// On top of the CTC collapse this decoder tracks an audio-clock blank timer
/// (for `message_end`), a per-token confidence gate with isolated-character
/// suppression, a spectral-peakedness quiet-window skip, and signal metrics
/// (tone/SNR/WPM/RST).
pub struct StreamingCwDecoder {
    model: Arc<CwModel>,
    resampler: Resampler,
    /// Resampled mono 3200 Hz samples (trimmed from the front as they commit).
    buf: Vec<f32>,
    /// Absolute 3200 Hz sample index of `buf[0]`.
    base: usize,
    /// Total 3200 Hz samples pushed so far.
    stream_len: usize,
    /// Minimum seconds of new audio between preview refreshes (CPU throttle).
    step_s: f32,
    /// Right/left guard in samples (3200 Hz).
    gs: usize,
    /// Committed samples per interior window.
    step: usize,
    /// Absolute 3200 Hz sample index committed so far.
    committed_sample: usize,
    /// Tunables.
    cfg: DecoderConfig,
    /// Last CTC argmax token index (carried across committed regions).
    last_token: usize,
    /// Open non-blank run in progress (with running peak log-prob).
    open: Option<OpenRun>,
    /// Trailing CTC-blank (token 0) silence in seconds since the last non-blank
    /// frame; doubles as the "blank before" the next token and the "blank after"
    /// the pending token.
    blank_run_s: f32,
    /// Candidate token awaiting an isolation decision.
    pending: Option<Pending>,
    /// Audio-clock blank accumulator (blank *or* space frames) for message_end.
    blank_audio_s: f32,
    /// Whether a non-blank/non-space frame has been committed (message active).
    in_message: bool,
    /// Full committed text (gated).
    committed_text: String,
    /// Start time of the frame being collapsed (seconds of audio).
    frame_at: f64,
    /// Committed tokens not released yet: a prosign may still replace them.
    held: Vec<TimedToken>,
    /// Start times (seconds) of non-space tokens dropped by `min_confidence`
    /// in the commit path, kept until released past `upto`.  Out-of-vocabulary
    /// prosigns (`<KN>`, `<BK>`, `<SK>`, `<AS>`) legitimately draw low-confidence
    /// guesses from a well-calibrated model; recording their times lets
    /// `release()` confirm the model heard something inside a prosign's span.
    dropped_times: Vec<f64>,
    /// Released by the last push (or flush).
    released: Vec<TimedToken>,
    /// Sample where the last prosign ended: it is not found again.
    prosign_end: usize,
    /// Last preview string (kept for cheap no-op returns).
    preview_text: String,
    /// What of it is not released yet.
    preview_tokens: Vec<TimedToken>,
    /// Absolute sample position of the last preview refresh.
    last_preview_sample: usize,
    /// Running token-confidence sum/count (transmission mean).
    conf_sum: f64,
    conf_count: usize,
    /// Signal-metrics estimator over committed frames.
    estimator: SignalEstimator,
    /// Number of forward passes skipped by the quiet-window gate.
    skipped_forward: usize,
}

/// Audio kept from before the left guard, in samples: the longest prosign, and
/// the second before the first held token.
const PROSIGN_BACK: usize = 5 * SR as usize;

/// When output frame `i` of a window that starts at sample `s` is, in seconds.
fn frame_time(s: usize, i: usize) -> f64 {
    (s + i * OUT_HOP + N_FFT / 2) as f64 / SR as f64
}

/// The result of one committed window's forward pass.
struct WindowOut {
    tp: usize,
    logp: Vec<f32>,
    /// Raw magnitudes of the *whole* window `(T, N_FBIN)`.
    raw_mag: Vec<f32>,
    /// True when the neural forward pass was skipped (quiet window).
    skipped: bool,
}

impl StreamingCwDecoder {
    /// Create a streaming decoder with default windowing (6.0 s window,
    /// 1.2 s guard, 0.4 s preview step) and parity (ungated) config.
    pub fn new(model: Arc<CwModel>, input_rate: f32) -> Result<Self> {
        Self::with_config(model, input_rate, 6.0, 1.2, 0.4, DecoderConfig::parity())
    }

    /// Create a streaming decoder with explicit window/guard/step (seconds) and
    /// parity (ungated) config.
    pub fn with_params(
        model: Arc<CwModel>,
        input_rate: f32,
        window_s: f32,
        guard_s: f32,
        step_s: f32,
    ) -> Result<Self> {
        Self::with_config(
            model,
            input_rate,
            window_s,
            guard_s,
            step_s,
            DecoderConfig::parity(),
        )
    }

    /// Create a streaming decoder with an explicit configuration.
    pub fn with_config(
        model: Arc<CwModel>,
        input_rate: f32,
        window_s: f32,
        guard_s: f32,
        step_s: f32,
        cfg: DecoderConfig,
    ) -> Result<Self> {
        let ws = (window_s * SR as f32).round() as usize;
        let gs = (guard_s * SR as f32).round() as usize;
        let step = ws
            .checked_sub(2 * gs)
            .filter(|&c| c > 0)
            .ok_or_else(|| anyhow!("window_s ({window_s}s) must exceed 2 * guard_s ({guard_s}s)"))?;
        Ok(Self {
            model,
            resampler: Resampler::new(input_rate, TARGET_RATE),
            buf: Vec::new(),
            base: 0,
            stream_len: 0,
            step_s: step_s.max(0.0),
            gs,
            step,
            committed_sample: 0,
            cfg,
            last_token: 0, // blank
            open: None,
            blank_run_s: 0.0,
            pending: None,
            blank_audio_s: 0.0,
            in_message: false,
            committed_text: String::new(),
            frame_at: 0.0,
            held: Vec::new(),
            dropped_times: Vec::new(),
            released: Vec::new(),
            prosign_end: 0,
            preview_text: String::new(),
            preview_tokens: Vec::new(),
            last_preview_sample: 0,
            conf_sum: 0.0,
            conf_count: 0,
            estimator: SignalEstimator::new(),
            skipped_forward: 0,
        })
    }

    fn append_resampled(&mut self, samples: Vec<f32>) {
        self.stream_len += samples.len();
        self.buf.extend_from_slice(&samples);
    }

    /// Decode the window `[s, e)` (absolute 3200 Hz sample indices), applying
    /// the quiet-window skip.  Returns the output frames plus the raw magnitude
    /// spectrogram for metric estimation.
    fn run_window(&self, s: usize, e: usize) -> WindowOut {
        let mut win = Vec::with_capacity(e - s);
        for i in s..e {
            if i >= self.base && i < self.base + self.buf.len() {
                win.push(self.buf[i - self.base]);
            } else {
                win.push(0.0);
            }
        }

        let (t, raw_mag) = self.model.compute_spectrogram_magnitudes(&win);
        let tp = t.div_ceil(2);

        // Spectral-peakedness quiet-window skip: if the band's peak narrowband
        // SNR is below the gate, emit all-blank frames and skip the neural net.
        if self.cfg.min_snr_db > 0.0 && peak_narrowband_snr_db(&raw_mag) < self.cfg.min_snr_db {
            return WindowOut {
                tp,
                logp: vec![0.0f32; tp * self.model.n_classes()],
                raw_mag,
                skipped: true,
            };
        }

        let feat = if self.cfg.click_filter {
            match click_filter_pcm(&win, &raw_mag) {
                Some(filtered) => self.model.compute_spectrogram(&filtered).1,
                None => normalize_mag(&raw_mag),
            }
        } else {
            normalize_mag(&raw_mag)
        };
        match self.model.forward_spectrogram(&feat) {
            Ok((tp2, mut logp)) => {
                place_first_token(&mut logp, &raw_mag, self.model.n_classes());
                WindowOut {
                    tp: tp2,
                    logp,
                    raw_mag,
                    skipped: false,
                }
            }
            Err(e) => {
                log::warn!("forward pass failed: {e:#}");
                WindowOut {
                    tp,
                    logp: vec![0.0f32; tp * self.model.n_classes()],
                    raw_mag,
                    skipped: false,
                }
            }
        }
    }

    /// Emit a finalized token (after confidence gating).  Returns its text.
    fn emit_token(&mut self, index: usize, confidence: f32, at: f64) -> String {
        self.conf_sum += confidence as f64;
        self.conf_count += 1;
        let ch = self.model.token_text(index).to_string();
        self.held.push((ch.clone(), at));
        ch
    }

    /// Resolve the pending token once its trailing blank gap is known.  Returns
    /// text emitted by that resolution (possibly empty if suppressed).
    fn resolve_pending(&mut self) -> String {
        let Some(p) = self.pending.take() else {
            return String::new();
        };
        let isolated = self.cfg.min_confidence > 0.0
            && p.blank_before_s >= 2.5
            && self.blank_run_s >= 2.5;
        let floor = self.cfg.min_confidence.max(0.55);
        if isolated && p.confidence < floor {
            // Suppress the isolated weak/uncertain character only.
            String::new()
        } else {
            self.emit_token(p.index, p.confidence, p.at)
        }
    }

    /// Process one committed output frame's argmax during collapse.
    #[inline]
    fn on_frame(&mut self, tok: usize, lp: f32, out: &mut String) {
        // Audio-clock blank tracking (blank or space == quiet frame).
        if tok == 0 || tok == 1 {
            self.blank_audio_s += OUT_FRAME_S;
        } else {
            if !self.in_message {
                // First character of a new transmission: reset the previous
                // transmission's confidence & signal metrics.
                self.conf_sum = 0.0;
                self.conf_count = 0;
                self.estimator.clear();
            }
            self.in_message = true;
            self.blank_audio_s = 0.0;
        }

        if tok == self.last_token {
            // Continuation of the current run.
            if tok == 0 {
                // Blank continuation: grow the isolation blank gap, resolving
                // the pending token once it is surrounded by enough silence.
                self.blank_run_s += OUT_FRAME_S;
                if self.pending.is_some() && self.blank_run_s >= 2.5 {
                    out.push_str(&self.resolve_pending());
                }
            } else if let Some(o) = self.open.as_mut()
                && lp > o.max_logp
            {
                o.max_logp = lp;
            }
            return;
        }

        // The token changed.  Resolve any pending token first: its trailing
        // context is now known (a new run — blank or non-blank — has begun), and
        // it was followed by the non-blank run that just ended, so it is not
        // isolated.  Flushing it before parking the just-ended run keeps the
        // single `pending` slot from being overwritten, which previously dropped
        // a character that directly preceded a space token.
        out.push_str(&self.resolve_pending());

        // The previous run (if any) just ended.
        if let Some(o) = self.open.take() {
            let conf = o.max_logp.exp();
            if !(self.cfg.min_confidence > 0.0 && conf < self.cfg.min_confidence) {
                self.pending = Some(Pending {
                    at: o.at,
                    index: o.index,
                    confidence: conf,
                    blank_before_s: o.blank_before_s,
                });
            } else if o.index != 1 {
                // Record non-space tokens dropped by `min_confidence` so
                // `release()` still recognizes that the model heard an
                // out-of-vocabulary prosign here.
                self.dropped_times.push(o.at);
            }
        }

        // Start the new run (space, token 1, is a non-blank run too).
        self.last_token = tok;
        if tok == 0 {
            self.open = None;
            self.blank_run_s = OUT_FRAME_S;
        } else {
            self.open = Some(OpenRun {
                at: self.frame_at,
                index: tok,
                max_logp: lp,
                blank_before_s: self.blank_run_s,
            });
            self.blank_run_s = 0.0;
        }
    }

    /// Commit one region's log-probabilities (committed frames only) via the
    /// confidence-gated incremental collapse.  Returns newly-finalised text and
    /// the region's mean token confidence.
    fn commit_region(&mut self, region: &[f32]) -> (String, Option<f32>) {
        let n = self.model.n_classes();
        let frames = region.len() / n;
        let mut text = String::new();
        let (start_sum, start_count) = (self.conf_sum, self.conf_count);

        for i in 0..frames {
            let row = &region[i * n..(i + 1) * n];
            let (tok, lp) = argmax_step(row);
            self.on_frame(tok, lp, &mut text);
            self.frame_at += OUT_FRAME_S as f64;
        }

        let mean = if self.conf_count > start_count {
            Some(((self.conf_sum - start_sum) / (self.conf_count - start_count) as f64) as f32)
        } else {
            None
        };

        (text, mean)
    }

    /// Emit a `message_end` if the audio-clock idle timeout has elapsed since
    /// the last non-blank/non-space committed frame.  Per-transmission
    /// confidence/signal metrics are reset when the *next* transmission's first
    /// character arrives (see `on_frame`), so the end event still carries this
    /// transmission's final values.
    fn maybe_message_end(&mut self) -> bool {
        if self.in_message && self.blank_audio_s >= self.cfg.idle_timeout_s {
            self.in_message = false;
            self.blank_audio_s = 0.0;
            true
        } else {
            false
        }
    }

    /// Commit every full interior window that is now available, appending new
    /// text to `committed_text`.  Returns the newly committed text, its mean
    /// confidence, and whether `message_end` fired.
    fn commit_available(&mut self) -> (String, Option<f32>, bool) {
        let mut new_text = String::new();
        let mut conf_acc = (0.0f64, 0usize);
        let mut message_end = false;
        loop {
            let pos = self.committed_sample;
            // Interior windows need a full right guard; use `>` so an exact
            // `stream_len == pos + step + gs` boundary defers to `flush`.
            if self.stream_len <= pos + self.step + self.gs {
                break;
            }
            let s = pos.saturating_sub(self.gs);
            let e = pos + self.step + self.gs;
            let win = self.run_window(s, e);
            if win.skipped {
                self.skipped_forward += 1;
            }
            let t0 = pcm_to_out_idx(pos.saturating_sub(s)).min(win.tp);
            let t1 = pcm_to_out_idx(pos + self.step - s).min(win.tp);
            if t1 > t0 {
                let n = self.model.n_classes();
                self.frame_at = frame_time(s, t0);
                let (text, conf) = self.commit_region(&win.logp[t0 * n..t1 * n]);
                if !text.is_empty() {
                    new_text.push_str(&text);
                }
                if let Some(c) = conf {
                    conf_acc.0 += c as f64;
                    conf_acc.1 += 1;
                }
                // Feed the committed raw frames to the metrics estimator.
                let k0 = (pos.saturating_sub(s)) / HOP;
                let k1 = (pos + self.step - s) / HOP;
                let k1 = k1.min(win.raw_mag.len() / N_FBIN);
                if k1 > k0 {
                    self.estimator.push(&win.raw_mag[k0 * N_FBIN..k1 * N_FBIN]);
                }
            }
            self.committed_sample = pos + self.step;

            // Audio-clock message_end.
            if self.maybe_message_end() {
                message_end = true;
            }

            // Trim the front: keep the left guard needed for future windows, and
            // what a prosign that ends in them can reach back to.
            let drop_until = self.committed_sample.saturating_sub(self.gs + PROSIGN_BACK);
            if drop_until > self.base {
                let n = (drop_until - self.base).min(self.buf.len());
                self.buf.drain(..n);
                self.base = drop_until;
            }
        }
        let mean = if conf_acc.1 > 0 {
            Some((conf_acc.0 / conf_acc.1 as f64) as f32)
        } else {
            None
        };
        (new_text, mean, message_end)
    }

    /// Refresh the preview (committed text + greedy decode of the uncommitted
    /// tail, continuing from `last_token` without mutating it).
    fn refresh_preview(&mut self) {
        self.preview_tokens.clone_from(&self.held);
        // Committed, but not emitted until what follows them is known.
        let pending = self.pending.as_ref().map(|p| (p.index, p.at));
        let sure = |o: &&OpenRun| o.max_logp.exp() >= self.cfg.min_confidence;
        let open = self.open.as_ref().filter(sure).map(|o| (o.index, o.at));
        for (index, at) in pending.into_iter().chain(open) {
            self.preview_tokens.push((self.model.token_text(index).to_string(), at));
        }
        if self.stream_len > self.committed_sample {
            let s = self.committed_sample.saturating_sub(self.gs);
            let win = self.run_window(s, self.stream_len);
            let t0 = pcm_to_out_idx(self.committed_sample.saturating_sub(s)).min(win.tp);
            let n = self.model.n_classes();
            let mut prev = self.last_token;
            for i in t0..win.tp {
                let (tok, _) = argmax_step(&win.logp[i * n..(i + 1) * n]);
                if tok != prev && tok != 0 {
                    self.preview_tokens.push((self.model.token_text(tok).to_string(), frame_time(s, i)));
                }
                prev = tok;
            }
        }
        self.preview_text = self.committed_text.clone();
        self.preview_text.extend(self.preview_tokens.iter().map(|t| t.0.as_str()));
        self.last_preview_sample = self.stream_len;
    }

    /// Feed `samples` at the configured input rate (mono).  Returns newly
    /// committed text, the current preview, and any `message_end` event.
    pub fn push_audio(&mut self, samples: &[f32]) -> StreamUpdate {
        let resampled = self.resampler.push(samples);
        self.append_resampled(resampled);

        let before = self.committed_sample;
        let (_, confidence, message_end) = self.commit_available();
        self.released.clear();
        let committed = if self.committed_sample > before {
            self.release(message_end)
        } else {
            String::new()
        };

        let mut preview = String::new();
        if !self.cfg.no_preview {
            let step_samples = (self.step_s * SR as f32) as usize;
            if self.stream_len.saturating_sub(self.last_preview_sample) >= step_samples
                || !committed.is_empty()
            {
                self.refresh_preview();
            }
            preview = self.preview_text.clone();
        }

        let metrics = if self.estimator.has_signal() {
            Some(self.estimator.estimate(self.mean_confidence()))
        } else {
            None
        };

        StreamUpdate {
            committed,
            preview,
            message_end,
            confidence,
            metrics,
        }
    }

    /// Finalise any remaining tail (EOF / idle silence), returning the remaining
    /// text, its mean confidence, and whether a final `message_end` should be
    /// emitted.
    pub fn flush(&mut self) -> (String, Option<f32>, bool) {
        let tail = self.resampler.flush();
        self.append_resampled(tail);

        let (mut new_text, mut conf, mut message_end) = self.commit_available();

        // Single "last window" (v2 spec): commit through the end with no right
        // guard, t0 = pcm_to_out_idx(pos - s), t1 = full output.
        if self.committed_sample < self.stream_len {
            let pos = self.committed_sample;
            let s = pos.saturating_sub(self.gs);
            let e = self.stream_len;
            let win = self.run_window(s, e);
            let t0 = pcm_to_out_idx(pos.saturating_sub(s)).min(win.tp);
            let n = self.model.n_classes();
            if win.tp > t0 {
                self.frame_at = frame_time(s, t0);
                let (text, c) = self.commit_region(&win.logp[t0 * n..win.tp * n]);
                if !text.is_empty() {
                    new_text.push_str(&text);
                }
                if let Some(c) = c {
                    conf = conf.or(Some(c));
                }
                let k0 = (pos.saturating_sub(s)) / HOP;
                let k1 = win.raw_mag.len() / N_FBIN;
                if k1 > k0 {
                    self.estimator.push(&win.raw_mag[k0 * N_FBIN..k1 * N_FBIN]);
                }
            }
            self.committed_sample = e;
        }

        // Close any trailing open run, then resolve it (and any earlier pending
        // token) at EOF.
        if let Some(o) = self.open.take() {
            let conf = o.max_logp.exp();
            if !(self.cfg.min_confidence > 0.0 && conf < self.cfg.min_confidence) {
                new_text.push_str(&self.resolve_pending());
                self.pending = Some(Pending {
                    at: o.at,
                    index: o.index,
                    confidence: conf,
                    blank_before_s: o.blank_before_s,
                });
            } else if o.index != 1 {
                self.dropped_times.push(o.at);
            }
        }
        new_text.push_str(&self.resolve_pending());
        log::trace!("last tokens: {new_text}");
        self.released.clear();
        let new_text = self.release(true);

        // Final message_end on EOF if a message was still open.
        if self.in_message {
            message_end = true;
            self.in_message = false;
            self.blank_audio_s = 0.0;
        }

        self.preview_text = self.committed_text.clone();
        self.preview_tokens.clear();
        self.last_preview_sample = self.stream_len;
        (new_text, conf, message_end)
    }

    /// Release the committed tokens that are certain, with the prosigns among
    /// them put in place of what the model made of them.  A token stays held
    /// while its character may be (part of) a prosign that is not all decoded
    /// yet; with `all`, nothing does.
    fn release(&mut self, all: bool) -> String {
        let sr = SR as f64;
        let mut upto = f64::INFINITY; // tokens before this are certain
        if self.cfg.prosigns && (!self.held.is_empty() || !self.dropped_times.is_empty()) {
            // Decoded up to here: a token still open belongs to an earlier time.
            let mut decoded = self.committed_sample as f64 / sr;
            for at in [self.pending.as_ref().map(|p| p.at), self.open.as_ref().map(|o| o.at)] {
                decoded = decoded.min(at.unwrap_or(f64::INFINITY));
            }
            if all {
                decoded = f64::INFINITY;
            }
            let first_s = self
                .held
                .first()
                .map(|t| t.1)
                .into_iter()
                .chain(self.dropped_times.first().copied())
                .fold(f64::INFINITY, f64::min);
            let first = (first_s * sr) as usize;
            let from = first.saturating_sub(SR as usize).max(self.base);
            let search = crate::prosign::find(&self.buf[(from - self.base).min(self.buf.len())..]);
            if let Some(start) = search.unfinished {
                let start = (from + start) as f64 / sr;
                if self.stream_len as f64 / sr - start < crate::prosign::MAX_S {
                    upto = start - 0.06;
                }
            }
            for f in search.found {
                let (start, end) = (from + f.start, from + f.end);
                if start < self.prosign_end {
                    continue;
                }
                let unit = f.unit as f64 / sr;
                let (a, b) = (start as f64 / sr - 1.5 * unit, end as f64 / sr + unit);
                if b > decoded {
                    upto = upto.min(a);
                    break;
                }
                // What the model wrote goes, but for a space before or after it.
                // A non-space token dropped by `min_confidence` inside `[a, b]`
                // also counts as heard: out-of-vocabulary prosigns (`<KN>`,
                // `<BK>`, `<SK>`, `<AS>`) legitimately draw low-confidence
                // guesses from a well-calibrated model.
                let middle = (a + b) / 2.0;
                let i = self.held.iter().position(|t| t.1 >= a).unwrap_or(self.held.len());
                let j = i + self.held[i..].iter().take_while(|t| t.1 <= b).count();
                let heard = !self.held[i..j].iter().all(|t| t.0 == " ")
                    || self.dropped_times.iter().any(|&t| t >= a && t <= b);
                if !heard {
                    continue; // the model heard nothing there
                }
                let inside: Vec<TimedToken> = self.held.drain(i..j).collect();
                let edge = |t: &&TimedToken| t.0 == " " && (t.1 < a + 2.0 * unit || t.1 > b - unit);
                let mut put: Vec<TimedToken> =
                    inside.iter().filter(edge).filter(|t| t.1 < middle).cloned().collect();
                put.push((f.text.to_string(), start as f64 / sr));
                put.extend(inside.iter().filter(edge).filter(|t| t.1 >= middle).cloned());
                self.held.splice(i..i, put);
                self.prosign_end = end;
            }
            if all {
                upto = f64::INFINITY;
            }
        }
        let n = self.held.iter().position(|t| t.1 >= upto).unwrap_or(self.held.len());
        self.released.extend(self.held.drain(..n));
        self.dropped_times.retain(|&t| t >= upto);
        let text: String = self.released.iter().map(|t| t.0.as_str()).collect();
        self.committed_text.push_str(&text);
        text
    }

    /// What the last push (or flush) committed, piece by piece, with its times.
    pub fn released(&self) -> &[TimedToken] {
        &self.released
    }

    /// What the last preview has after the released text, piece by piece, with its times.  May still change.
    pub fn preview_tokens(&self) -> &[TimedToken] {
        &self.preview_tokens
    }

    /// Full committed text decoded so far.
    pub fn committed_text(&self) -> &str {
        &self.committed_text
    }

    /// Mean token confidence across the whole transmission.
    pub fn mean_confidence(&self) -> Option<f32> {
        if self.conf_count == 0 {
            None
        } else {
            Some((self.conf_sum / self.conf_count as f64) as f32)
        }
    }

    /// Current signal metrics (tone/SNR/WPM/RST).
    pub fn metrics(&self) -> Option<SignalMetrics> {
        if self.estimator.has_signal() {
            Some(self.estimator.estimate(self.mean_confidence()))
        } else {
            None
        }
    }

    /// Audio-clock time (seconds) of the last committed sample.
    pub fn audio_time_s(&self) -> f32 {
        self.committed_sample as f32 / SR as f32
    }

    /// Audio-clock time (seconds) of the last pushed sample (preview clock).
    pub fn stream_time_s(&self) -> f32 {
        self.stream_len as f32 / SR as f32
    }

    /// Number of neural forward passes skipped by the quiet-window gate.
    pub fn skipped_forward_passes(&self) -> usize {
        self.skipped_forward
    }

    /// Reset the decoder: drops buffered audio and re-arms the windowing from a
    /// clean slate.
    pub fn reset(&mut self) {
        self.resampler.reset();
        self.buf.clear();
        self.base = 0;
        self.stream_len = 0;
        self.committed_sample = 0;
        self.last_token = 0;
        self.open = None;
        self.blank_run_s = 0.0;
        self.pending = None;
        self.blank_audio_s = 0.0;
        self.in_message = false;
        self.committed_text.clear();
        self.frame_at = 0.0;
        self.held.clear();
        self.dropped_times.clear();
        self.released.clear();
        self.prosign_end = 0;
        self.preview_text.clear();
        self.preview_tokens.clear();
        self.last_preview_sample = 0;
        self.conf_sum = 0.0;
        self.conf_count = 0;
        self.estimator.clear();
        self.skipped_forward = 0;
    }
}

// --------------------------------------------------------------------------- //
// Tests
// --------------------------------------------------------------------------- //
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_conversion_normals() {
        assert_eq!(f16_to_f32(0x0000), 0.0f32);
        assert_eq!(f16_to_f32(0x8000), -0.0f32);
        assert_eq!(f16_to_f32(0x3C00), 1.0f32);
        assert_eq!(f16_to_f32(0xBC00), -1.0f32);
        assert_eq!(f16_to_f32(0x3E00), 1.5f32);
        assert_eq!(f16_to_f32(0xBE00), -1.5f32);
        assert_eq!(f16_to_f32(0x4200), 3.0f32);
        assert_eq!(f16_to_f32(0x7C00), f32::INFINITY);
        assert_eq!(f16_to_f32(0xFC00), f32::NEG_INFINITY);
    }

    #[test]
    fn f16_conversion_subnormals() {
        // Smallest positive subnormal: 2^-24.
        assert_eq!(f16_to_f32(0x0001), f32::from_bits(0x33800000));
        // 2^-15 subnormal (frac = 0x200).
        assert_eq!(f16_to_f32(0x0200), f32::from_bits(0x38000000));
        // A few more known values.
        assert!(f16_to_f32(0x0001) > 0.0 && f16_to_f32(0x0001) < 1e-6);
        assert_eq!(f16_to_f32(0x8001), -f16_to_f32(0x0001));
    }

    #[test]
    fn f16_nan() {
        assert!(f16_to_f32(0x7E00).is_nan());
    }

    fn parity_model() -> Arc<CwModel> {
        Arc::new(
            CwModel::from_file(
                std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("ml/fixtures/parity_v1.bin")
                    .to_str()
                    .unwrap(),
            )
            .unwrap(),
        )
    }

    fn tone_pcm(secs: f32) -> Vec<f32> {
        let n = (secs * SR as f32) as usize;
        (0..n)
            .map(|i| {
                0.2 * (2.0 * std::f32::consts::PI * 600.0 * i as f32 / SR as f32).sin()
                    + 0.1 * (2.0 * std::f32::consts::PI * 900.0 * i as f32 / SR as f32).sin()
            })
            .collect()
    }

    /// (a) The first audio must NOT be dropped: for a clip shorter than a full
    /// window, streaming decode is a single window with `t0 = 0`, so it is
    /// bit-identical to a straight forward pass over the whole clip.
    /// `text` keyed at 20 WPM on 600 Hz, after `lead_s` of quiet noise.
    fn keyed(text: &[&str], lead_s: f32) -> Vec<f32> {
        let mut noise = 1u32;
        let mut pcm = Vec::new();
        let mut put = |on: bool, seconds: f32| {
            for _ in 0..(seconds * SR as f32) as usize {
                noise = noise.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let hiss = 0.01 * (noise as f32 / u32::MAX as f32 - 0.5);
                let t = pcm.len() as f32 / SR as f32;
                let tone = 0.1 * (2.0 * std::f32::consts::PI * 600.0 * t).sin();
                pcm.push(hiss + if on { tone } else { 0.0 });
            }
        };
        put(false, lead_s);
        for character in text {
            for element in character.chars() {
                put(true, if element == '-' { 0.18 } else { 0.06 });
                put(false, 0.06);
            }
            put(false, 0.12);
        }
        put(false, 5.0);
        pcm
    }

    #[test]
    fn first_character_after_quiet_is_kept() {
        // Q R L ?, starting at different places in the sliding window
        let model = Arc::new(CwModel::embedded().unwrap());
        let qrl = ["--.-", ".-.", ".-..", "..--.."];
        for lead_s in [0.3, 3.0, 4.5, 6.0, 7.0, 8.0, 9.5, 11.0] {
            let mut dec = StreamingCwDecoder::with_config(
                Arc::clone(&model),
                SR as f32,
                6.0,
                1.2,
                0.4,
                DecoderConfig { no_preview: true, ..Default::default() },
            )
            .unwrap();
            let mut text = String::new();
            for chunk in keyed(&qrl, lead_s).chunks(320) {
                text.push_str(&dec.push_audio(chunk).committed);
            }
            text.push_str(&dec.flush().0);
            assert_eq!(text.trim(), "QRL?", "after {lead_s} s of quiet");
        }
    }

    /// Decode in small pieces, as live audio comes: the text and its times.
    fn decode_live(model: &Arc<CwModel>, pcm: &[f32]) -> (String, Vec<TimedToken>) {
        let cfg = DecoderConfig { no_preview: true, ..Default::default() };
        let mut dec =
            StreamingCwDecoder::with_config(Arc::clone(model), SR as f32, 6.0, 1.2, 0.4, cfg).unwrap();
        let (mut text, mut tokens) = (String::new(), Vec::new());
        for chunk in pcm.chunks(320) {
            text.push_str(&dec.push_audio(chunk).committed);
            tokens.extend_from_slice(dec.released());
        }
        text.push_str(&dec.flush().0);
        tokens.extend_from_slice(dec.released());
        assert_eq!(text, dec.committed_text());
        assert_eq!(text, tokens.iter().map(|t| t.0.as_str()).collect::<String>());
        (text, tokens)
    }

    #[test]
    fn prosigns_and_the_same_letters_are_told_apart() {
        let model = Arc::new(CwModel::embedded().unwrap());
        let (t, u) = ("-", "..-");
        for lead_s in [0.5, 1.4, 2.3, 3.2, 4.1, 5.0] {
            for (keys, name) in [
                (vec!["-...-.-"], "<BK>"), (vec!["-...", "-.-"], "BK"),
                (vec!["-.--."], "<KN>"), (vec!["-.-", "-."], "KN"),
                (vec!["...-.-"], "<SK>"), (vec!["...", "-.-"], "SK"),
                (vec![".-..."], "<AS>"), (vec![".-", "..."], "AS"),
                (vec![".-.-."], "+"), (vec![".-", ".-."], "AR"),
                (vec!["-...-"], "="), (vec!["-...", "-"], "BT"),
            ] {
                let mut all = vec![t, u];
                all.extend(&keys);
                all.extend([t, u]);
                let (text, _) = decode_live(&model, &keyed(&all, lead_s));
                assert_eq!(text.replace(' ', ""), format!("TU{name}TU"), "after {lead_s} s");
                // and at the end of a transmission
                all.truncate(2 + keys.len());
                let (text, _) = decode_live(&model, &keyed(&all, lead_s));
                assert_eq!(text.replace(' ', ""), format!("TU{name}"), "after {lead_s} s, at the end");
            }
        }
    }

    #[test]
    fn times_are_those_of_the_keying() {
        let model = Arc::new(CwModel::embedded().unwrap());
        // C Q SK: C is 11 units long and Q 13, with 3 between characters
        for lead_s in [0.5, 2.0, 3.5, 5.0, 8.0] {
            let (_, tokens) = decode_live(&model, &keyed(&["-.-.", "--.-", "...-.-", "-.-."], lead_s));
            let tokens: Vec<_> = tokens.iter().filter(|t| t.0 != " ").collect();
            let starts = [0.0, 14.0, 30.0, 48.0].map(|units| lead_s as f64 + units * 0.06);
            assert_eq!(tokens.len(), 4, "{tokens:?}");
            for (t, start) in tokens.iter().zip(starts) {
                assert!((t.1 - start).abs() < 0.25, "{tokens:?}, keyed at {starts:?}");
            }
        }
    }

    /// A transceiver hears band noise until it transmits, and is then muted: the
    /// gaps in its own keying are far quieter than what came before it.
    #[test]
    fn first_character_after_noise_louder_than_the_gaps() {
        let model = Arc::new(CwModel::embedded().unwrap());
        let qst = ["--.-", "...", "-"];
        for lead_s in [4.0, 4.6, 5.2, 5.8, 6.4, 7.0, 7.6, 8.2] {
            let mut pcm = keyed(&qst, lead_s);
            let mut noise = 7u32;
            for (i, sample) in pcm.iter_mut().enumerate() {
                if (i as f32) < lead_s * SR as f32 {
                    noise = noise.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    *sample = 0.12 * (noise as f32 / u32::MAX as f32 - 0.5);
                } else if sample.abs() <= 0.005 {
                    *sample = 0.0;
                }
            }
            let (text, tokens) = decode_live(&model, &pcm);
            assert_eq!(text.trim(), "QST", "after {lead_s} s of noise");
            let at = tokens.iter().find(|t| t.0 == "Q").unwrap().1;
            assert!((at - lead_s as f64).abs() < 0.3, "Q at {at}, keyed at {lead_s}");
        }
    }

    #[test]
    fn streaming_no_head_drop() {
        let model = parity_model();
        let pcm = tone_pcm(1.5); // 4800 samples < step + guard (15360)
        let (_tp_full, full) = model.forward_pcm(&pcm).unwrap();
        let (n_out, stream) = model.streaming_log_probs(&pcm, 6.0, 1.2).unwrap();
        assert!(n_out > 0);
        assert_eq!(stream, full, "first window dropped the head of the clip");
    }

    /// (b)/(c) Incremental output must match batch `streaming_decode` exactly,
    /// across clip lengths that straddle the 3.6 s / 4.8 s / 7.2 s boundaries,
    /// and must be invariant to the chunk size fed to `push_audio`.
    #[test]
    fn streaming_decoder_matches_batch() {
        let model = parity_model();

        for secs in [4.0f32, 5.0, 7.2, 7.5, 8.0, 12.0] {
            let pcm = tone_pcm(secs);
            let batch_text = model.streaming_decode_text(&pcm, 6.0, 1.2).unwrap();

            for chunk_s in [0.3f32, 0.4, 0.7] {
                let mut dec = StreamingCwDecoder::new(Arc::clone(&model), SR as f32).unwrap();
                let chunk = (chunk_s * SR as f32) as usize;
                for c in pcm.chunks(chunk) {
                    dec.push_audio(c);
                }
                dec.flush();
                assert_eq!(
                    dec.committed_text(),
                    batch_text,
                    "incremental != batch at {secs}s clip, {chunk_s}s chunks"
                );
            }
        }
    }

    // --------------------------------------------------------------------- //
    // New-feature unit tests (dynamic vocab, confidence gate, quiet skip, …)
    // --------------------------------------------------------------------- //

    /// Build a minimal, valid `SMCW` binary with zeroed weights for the given
    /// vocabulary (used to exercise dynamic `vocab_len` header support).
    fn build_smcw(vocab: &[&str]) -> Vec<u8> {
        let vocab_len = vocab.len();
        let mut out = Vec::new();
        out.extend_from_slice(b"SMCW");
        out.extend_from_slice(&1u32.to_le_bytes()); // version
        out.extend_from_slice(&0u32.to_le_bytes()); // dtype = f32
        out.extend_from_slice(&SR.to_le_bytes());
        out.extend_from_slice(&(N_FFT as u32).to_le_bytes());
        out.extend_from_slice(&(HOP as u32).to_le_bytes());
        out.extend_from_slice(&(F_BIN_START as u32).to_le_bytes());
        out.extend_from_slice(&(F_BIN_END as u32).to_le_bytes());
        out.extend_from_slice(&(vocab_len as u32).to_le_bytes());
        out.extend_from_slice(&(HIDDEN as u32).to_le_bytes());
        out.extend_from_slice(&(GRU_LAYERS as u32).to_le_bytes());
        out.extend_from_slice(&(vocab_len as u32).to_le_bytes()); // vocab_count
        for v in vocab {
            out.extend_from_slice(&(v.len() as u32).to_le_bytes());
            out.extend_from_slice(v.as_bytes());
        }

        let shapes = expected_tensor_shapes(vocab_len);
        out.extend_from_slice(&(shapes.len() as u32).to_le_bytes());

        let mut table_size = 0usize;
        for (name, shape) in &shapes {
            table_size += 4 + name.len() + 4 + 4 + 4 * shape.len() + 8 + 8;
        }
        let data_start = out.len() + table_size;

        let mut data = Vec::new();
        let mut offset = data_start as u64;
        for (name, shape) in &shapes {
            out.extend_from_slice(&(name.len() as u32).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&0u32.to_le_bytes()); // dtype f32
            out.extend_from_slice(&(shape.len() as u32).to_le_bytes());
            let mut nelem = 1usize;
            for &d in shape {
                out.extend_from_slice(&(d as u32).to_le_bytes());
                nelem *= d;
            }
            let nbytes = nelem * 4;
            out.extend_from_slice(&offset.to_le_bytes());
            out.extend_from_slice(&(nbytes as u64).to_le_bytes());
            offset += nbytes as u64;
            data.extend_from_slice(&vec![0u8; nbytes]);
        }
        out.extend_from_slice(&data);
        out
    }

    #[test]
    fn dynamic_vocab_45_and_46() {
        // The embedded 46-class vocabulary ends with the proper-Roger token.
        assert_eq!(VOCAB.len(), 46);
        assert_eq!(VOCAB[45], "R~");
        let model46 = CwModel::from_bytes(&build_smcw(&VOCAB)).unwrap();
        assert_eq!(model46.n_classes(), 46);
        assert_eq!(model46.token_text(45), "R~");

        // The pre-v4 45-class vocabulary (no proper-Roger token) still parses
        // and runs with its dynamic width.
        let vocab45: Vec<&str> = VOCAB[..45].to_vec();
        let model45 = CwModel::from_bytes(&build_smcw(&vocab45)).unwrap();
        assert_eq!(model45.n_classes(), 45);

        // Both run a forward pass; output width matches the dynamic vocab.
        let (_t, lp45) = model45.forward_pcm(&[0.0f32; 3200]).unwrap();
        assert_eq!(lp45.len() % 45, 0);
        let (_t, lp46) = model46.forward_pcm(&[0.0f32; 3200]).unwrap();
        assert_eq!(lp46.len() % 46, 0);

        // vocab_len == 2 is accepted (min valid).
        assert!(CwModel::from_bytes(&build_smcw(&["<blank>", " "])).is_ok());
    }

    /// Flattened log-probabilities for a sequence of argmax tokens.
    fn log_probs_from_tokens(tokens: &[usize], n_classes: usize) -> Vec<f32> {
        let mut v = vec![-100.0f32; tokens.len() * n_classes];
        for (i, &t) in tokens.iter().enumerate() {
            v[i * n_classes + t] = 0.0;
        }
        v
    }

    fn test_decoder(cfg: DecoderConfig) -> StreamingCwDecoder {
        StreamingCwDecoder::with_config(parity_model(), SR as f32, 6.0, 1.2, 0.4, cfg).unwrap()
    }

    #[test]
    fn audio_clock_message_end() {
        let mut dec = test_decoder(DecoderConfig {
            idle_timeout_s: 3.0,
            ..DecoderConfig::parity()
        });
        let n = dec.model.n_classes();

        // 10 frames of "A" then 120 blank frames (120 * 0.03 == 3.6 s, past the
        // 3.0 s idle timeout).
        let mut tokens = vec![2usize; 10];
        tokens.extend(vec![0usize; 120]);
        let (text, _conf) = dec.commit_region(&log_probs_from_tokens(&tokens, n));
        assert_eq!(text, "A");
        assert!(dec.in_message);
        assert!(dec.maybe_message_end());
        assert!(!dec.in_message);
    }

    #[test]
    fn space_preservation_across_regions() {
        let mut dec = test_decoder(DecoderConfig::parity());
        let n = dec.model.n_classes();

        // "AB CD": committed across two regions; interior spaces must survive.
        dec.commit_region(&log_probs_from_tokens(&[2, 2, 1, 1, 3, 3], n));
        dec.commit_region(&log_probs_from_tokens(&[1, 1, 4, 4, 5, 5], n));
        let (tail, _, _) = dec.flush();
        let _ = tail;
        assert_eq!(dec.committed_text(), "A B CD");
    }

    #[test]
    fn confidence_gate_drops_low_conf() {
        let cfg = DecoderConfig {
            min_confidence: 0.5,
            ..DecoderConfig::parity()
        };
        let mut dec = test_decoder(cfg.clone());
        let n = dec.model.n_classes();

        // "A" with peak log-prob -1.0 (confidence exp(-1) ≈ 0.37 < 0.5): drop.
        let mut region = vec![-100.0f32; 10 * n];
        for i in 0..3 {
            region[i * n + 2] = -1.0;
        }
        for i in 3..10 {
            region[i * n] = 0.0;
        }
        let (text, _) = dec.commit_region(&region);
        assert!(text.is_empty(), "low-confidence token should be dropped");
        dec.flush();
        assert_eq!(dec.committed_text(), "");

        // A confident "A" (peak log-prob -0.1, confidence ≈ 0.90) passes.
        let mut dec2 = test_decoder(cfg.clone());
        let mut region2 = vec![-100.0f32; 10 * n];
        for i in 0..3 {
            region2[i * n + 2] = -0.1;
        }
        for i in 3..10 {
            region2[i * n] = 0.0;
        }
        let (text2, _) = dec2.commit_region(&region2);
        dec2.flush();
        assert_eq!(dec2.committed_text(), "A");
        assert!(text2.is_empty(), "the confident token is emitted at flush, not mid-region");
    }

    #[test]
    fn isolated_char_suppression() {
        let cfg = DecoderConfig {
            min_confidence: 0.35,
            ..DecoderConfig::parity()
        };
        let n = parity_model().n_classes();

        // Low-confidence "A" (0.5) surrounded by 2.52 s of blank on both sides.
        let mut dec = test_decoder(cfg.clone());
        let mut tokens = vec![0usize; 84];
        tokens.push(2);
        tokens.extend(vec![0usize; 84]);
        let mut region = vec![-100.0f32; tokens.len() * n];
        for (i, &t) in tokens.iter().enumerate() {
            region[i * n + t] = if t == 2 { -0.69 } else { 0.0 };
        }
        dec.commit_region(&region);
        dec.flush();
        assert_eq!(dec.committed_text(), "", "isolated low-confidence char must be suppressed");

        // High-confidence "K" (0.85) in the same position passes.
        let mut dec2 = test_decoder(cfg);
        let mut tokens2 = vec![0usize; 84];
        tokens2.push(2);
        tokens2.extend(vec![0usize; 84]);
        let mut region2 = vec![-100.0f32; tokens2.len() * n];
        for (i, &t) in tokens2.iter().enumerate() {
            region2[i * n + t] = if t == 2 { -0.16 } else { 0.0 };
        }
        dec2.commit_region(&region2);
        dec2.flush();
        assert_eq!(dec2.committed_text(), "A", "high-confidence char must pass");

        // A normal-confidence standalone "K" (0.65, above the 0.55 floor) passes.
        let mut dec3 = test_decoder(DecoderConfig::default());
        let mut tokens3 = vec![0usize; 84];
        tokens3.push(2);
        tokens3.extend(vec![0usize; 84]);
        let mut region3 = vec![-100.0f32; tokens3.len() * n];
        for (i, &t) in tokens3.iter().enumerate() {
            region3[i * n + t] = if t == 2 { -0.4308 } else { 0.0 };
        }
        dec3.commit_region(&region3);
        dec3.flush();
        assert_eq!(
            dec3.committed_text(),
            "A",
            "standalone char at 0.65 confidence must pass"
        );
    }

    #[test]
    fn quiet_window_skip_noise() {
        let model = Arc::new(CwModel::embedded().unwrap());
        let cfg = DecoderConfig::default();
        let n = (8.0 * SR as f32) as usize;

        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};
        let mut rng = StdRng::seed_from_u64(0x1234_5678);
        let white: Vec<f32> = (0..n).map(|_| rng.gen_range(-1.0f32..1.0f32)).collect();

        // Narrowband 250–500 Hz noise hump.
        let mut bp = crate::filter::BandpassFilter::new(2, 375.0, 250.0, SR as f64).unwrap();
        let white_f64: Vec<f64> = white.iter().map(|&x| x as f64).collect();
        let narrow: Vec<f32> = bp
            .apply(&white_f64)
            .into_iter()
            .map(|x| (x * 8.0) as f32)
            .collect();

        for (name, pcm) in [("white", white), ("narrowband", narrow)] {
            let mut dec = StreamingCwDecoder::with_config(
                Arc::clone(&model),
                SR as f32,
                6.0,
                1.2,
                0.4,
                cfg.clone(),
            )
            .unwrap();
            let chunk = (0.5 * SR as f32) as usize;
            for c in pcm.chunks(chunk.max(1)) {
                dec.push_audio(c);
            }
            dec.flush();
            assert_eq!(dec.committed_text(), "", "{name} produced characters");
            assert!(
                dec.skipped_forward_passes() > 0,
                "{name} did not skip forward passes"
            );
        }
    }

    #[test]
    fn snr_db_calibration_across_levels() {
        // Synthetic raw magnitude frames: a single carrier bin (40) at
        // `carrier_mag` over a unit noise floor, 50% key-down duty.  With one
        // carrier bin, snr_db == 10*log10((M_c^2 - 1) / 8).
        fn synth_frames(carrier_mag: f32, n_key_down: usize, n_key_up: usize) -> Vec<f32> {
            let total = n_key_down + n_key_up;
            let mut mag = vec![1.0f32; total * N_FBIN];
            for f in 0..n_key_down {
                mag[f * N_FBIN + 40] = carrier_mag;
            }
            mag
        }

        for (target_db, expected_s) in [(0.0f64, '3'), (10.0f64, '6'), (30.0f64, '9')] {
            let mc_sq = 1.0 + 8.0 * 10f64.powf(target_db / 10.0);
            let carrier_mag = mc_sq.sqrt() as f32;
            let mut est = SignalEstimator::new();
            est.push(&synth_frames(carrier_mag, 60, 60));
            let m = est.estimate(Some(0.9));
            let snr = m.snr_db.expect("snr_db") as f64;
            assert!(
                (snr - target_db).abs() < 1.0,
                "snr {snr} not near {target_db} dB"
            );
            let s = m.rst.as_deref().unwrap().chars().nth(1).unwrap();
            assert_eq!(s, expected_s, "S={s} for ~{target_db} dB");
        }
    }

    #[test]
    fn rst_strength_mapping() {
        for (db, s) in [
            (19.0, '9'),
            (15.0, '8'),
            (12.0, '7'),
            (9.0, '6'),
            (6.0, '5'),
            (3.0, '4'),
            (0.0, '3'),
            (-3.0, '2'),
            (-4.0, '1'),
        ] {
            assert_eq!(rst_strength(db), s, "rst_strength({db})");
        }
    }

    #[test]
    fn quiet_gate_short_burst_passes() {
        // 6 s (396 frames) of unit noise, with a 0.4 s (~27 frame) carrier burst
        // at bin 40.  The short sliding sub-window must see the burst.
        let n_frames = 396;
        let mut mag = vec![1.0f32; n_frames * N_FBIN];
        let burst_start = 200usize;
        let burst_len = 27usize;
        for f in burst_start..(burst_start + burst_len).min(n_frames) {
            mag[f * N_FBIN + 40] = 9.0;
        }
        assert!(
            peak_narrowband_snr_db(&mag) >= 4.0,
            "short burst must pass the gate"
        );

        let noise = vec![1.0f32; n_frames * N_FBIN];
        assert!(
            peak_narrowband_snr_db(&noise) < 4.0,
            "flat noise must fail the gate"
        );
    }

    /// A single-carrier tone at `hz` plus a little white noise (a click-filter
    /// gate exercise clip).
    fn click_tone_pcm(hz: f32, secs: f32) -> Vec<f32> {
        let n = (secs * SR as f32) as usize;
        let mut state: u32 = 0x9E37_79B9;
        (0..n)
            .map(|i| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                let noise = 0.01 * (state as f32 / u32::MAX as f32 - 0.5);
                0.3 * (2.0 * std::f32::consts::PI * hz * i as f32 / SR as f32).sin() + noise
            })
            .collect()
    }

    #[test]
    fn click_filter_detects_carrier_and_bypasses_noise() {
        let model = Arc::new(CwModel::embedded().unwrap());

        // A tonal carrier (576 or 700 Hz) engages the gate and yields finite PCM.
        for hz in [576.0f32, 700.0f32] {
            let pcm = click_tone_pcm(hz, 6.0);
            let (_t, mag) = model.compute_spectrogram_magnitudes(&pcm);
            let (peak_idx, peak_power, median_power) = carrier_stats(&mag).expect("carrier stats");
            let f0 = (F_BIN_START + peak_idx) as f64 * (SR as f64 / N_FFT as f64);
            assert!(
                (f0 - hz as f64).abs() < BIN_HZ as f64 + 1.0,
                "carrier f0 {f0} for a {hz} Hz tone"
            );
            assert!(median_power > 0.0, "{hz} Hz tone: median power is zero");
            assert!(
                peak_power / median_power > 3.0,
                "{hz} Hz tone: peak/median ratio too low"
            );
            let filtered = click_filter_pcm(&pcm, &mag).expect("carrier must engage the filter");
            assert_eq!(filtered.len(), pcm.len());
            assert!(
                filtered.iter().all(|x| x.is_finite()),
                "{hz} Hz tone: filtered PCM must be finite"
            );
        }

        // White noise and digital silence must bypass the filter (return None).
        let n = (6.0 * SR as f32) as usize;
        let mut state: u32 = 0x1234_5678;
        let white: Vec<f32> = (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                (state as f32 / u32::MAX as f32 - 0.5) * 0.01
            })
            .collect();
        for (name, pcm) in [("white-noise", white), ("zeros", vec![0.0f32; n])] {
            let (_t, mag) = model.compute_spectrogram_magnitudes(&pcm);
            assert!(
                click_filter_pcm(&pcm, &mag).is_none(),
                "{name} must bypass the click filter"
            );
        }
    }
}
