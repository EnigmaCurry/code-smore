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
//!   `receive` / `transceive`.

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
pub const N_CLASSES: usize = 45;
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

/// The 45-entry vocabulary, index 0 == `<blank>` (CTC blank).
pub const VOCAB: [&str; N_CLASSES] = [
    "<blank>", " ", "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O",
    "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z", "0", "1", "2", "3", "4", "5", "6",
    "7", "8", "9", ".", ",", "?", "/", "-", "=", "+",
];

/// The trained `smore_cw_v1.bin` model (f16 weights) compiled into the binary,
/// so `receive` / `transceive` work out of the box with no external files.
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

/// Expected tensor shapes, in the canonical export order (see `FORMAT.md` §2).
const EXPECTED_TENSORS: [(&str, &[usize]); EXPECTED_TENSOR_COUNT] = [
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
    ("head.weight", &[N_CLASSES, 192]),
    ("head.bias", &[N_CLASSES]),
];

/// The parsed + validated model.
pub struct CwModel {
    tensors: Vec<Tensor>,
    fft: Arc<dyn Fft<f32>>,
    hann: Vec<f32>,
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
        expect(vocab_len, N_CLASSES as u32, "vocab_len")?;
        expect(hidden, HIDDEN as u32, "hidden")?;
        expect(gru_layers, GRU_LAYERS as u32, "gru_layers")?;

        let vocab_count = r.u32()?;
        if vocab_count as usize != N_CLASSES {
            bail!("vocab_count={vocab_count}, expected {N_CLASSES}");
        }
        for (i, &expected) in VOCAB.iter().enumerate() {
            let len = r.u32()? as usize;
            let text = r.take(len)?;
            let text = std::str::from_utf8(text)
                .with_context(|| format!("vocab[{i}] is not valid UTF-8"))?;
            if text != expected {
                bail!("vocab[{i}] = {text:?}, expected {expected:?}");
            }
        }

        let tensor_count = r.u32()? as usize;
        if tensor_count != EXPECTED_TENSOR_COUNT {
            bail!("tensor_count={tensor_count}, expected {EXPECTED_TENSOR_COUNT}");
        }

        let mut tensors = Vec::with_capacity(tensor_count);
        for (i, (exp_name, exp_shape)) in EXPECTED_TENSORS.iter().enumerate() {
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
            if shape != *exp_shape {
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

    // ----------------------------------------------------------------------- //
    // Front-end
    // ----------------------------------------------------------------------- //

    /// Compute the canonical spectrogram `feat` of shape `(T, 72)`, returned
    /// row-major flattened.  Returns `(T, feat)`.
    pub fn compute_spectrogram(&self, pcm: &[f32]) -> (usize, Vec<f32>) {
        compute_spectrogram_impl(pcm, self.fft.as_ref(), &self.hann)
    }

    // ----------------------------------------------------------------------- //
    // Forward pass
    // ----------------------------------------------------------------------- //

    /// Run the model on a precomputed spectrogram `feat` of shape `(T, 72)`.
    /// Returns `(T', log_probs)` where `log_probs` is `(T', 45)` flattened.
    pub fn forward_spectrogram(&self, feat: &[f32]) -> Result<(usize, Vec<f32>)> {
        if feat.is_empty() || !feat.len().is_multiple_of(N_FBIN) {
            bail!("invalid spectrogram length {} (not a multiple of {N_FBIN})", feat.len());
        }
        let t = feat.len() / N_FBIN;
        let out = forward_impl(feat, t, &self.tensors)?;
        Ok((out.len() / N_CLASSES, out))
    }

    /// Convenience: spectrogram + forward pass.  Returns `(T', log_probs)`.
    pub fn forward_pcm(&self, pcm: &[f32]) -> Result<(usize, Vec<f32>)> {
        let (_t, feat) = self.compute_spectrogram(pcm);
        self.forward_spectrogram(&feat)
    }

    /// Run the full streaming-window decode over a whole (3200 Hz) clip,
    /// mirroring `spec.streaming_decode` (v2) exactly.  Returns the stitched
    /// log-probabilities flattened as `(N_out, 45)`.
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
                pieces.extend_from_slice(&logp[t0 * N_CLASSES..t1 * N_CLASSES]);
            }
            pos = commit_end;
        }

        if pieces.is_empty() {
            let (_t, feat) = self.compute_spectrogram(pcm);
            let (_tp, logp) = self.forward_spectrogram(&feat)?;
            Ok((logp.len() / N_CLASSES, logp))
        } else {
            Ok((pieces.len() / N_CLASSES, pieces))
        }
    }

    /// Streaming decode of a whole clip to text.
    pub fn streaming_decode_text(&self, pcm: &[f32], window_s: f32, guard_s: f32) -> Result<String> {
        let (_n, logp) = self.streaming_log_probs(pcm, window_s, guard_s)?;
        Ok(ctc_greedy_decode_text(&logp))
    }
}

// --------------------------------------------------------------------------- //
// Spectrogram front-end implementation
// --------------------------------------------------------------------------- //

fn compute_spectrogram_impl(pcm: &[f32], fft: &dyn Fft<f32>, hann: &[f32]) -> (usize, Vec<f32>) {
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

    // noise_q85_log1p over the whole (T, 72) window.
    let mut sorted = mag.clone();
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

    for m in &mut mag {
        *m = (*m / floor).ln_1p();
    }

    (n_frames, mag)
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

    for oc in 0..c_out {
        let b = bias[oc];
        for oh in 0..h_out {
            for ow in 0..w_out {
                let mut acc = b;
                for ic in 0..c_in {
                    let w_base = ((oc * c_in + ic) * kh) * kw;
                    let in_base = ic * h_in * w_in;
                    for i in 0..kh {
                        let ih = oh * sh + i;
                        if ih < ph || ih - ph >= h_in {
                            continue;
                        }
                        let ih = ih - ph;
                        for j in 0..kw {
                            let iw = ow * sw + j;
                            if iw < pw || iw - pw >= w_in {
                                continue;
                            }
                            let iw = iw - pw;
                            acc += weight[w_base + i * kw + j]
                                * input[in_base + ih * w_in + iw];
                        }
                    }
                }
                out[(oc * h_out + oh) * w_out + ow] = acc;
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

    let range: Box<dyn Iterator<Item = usize>> = if reverse {
        Box::new((0..t_steps).rev())
    } else {
        Box::new(0..t_steps)
    };

    for t in range {
        let x = &xs[t * h_in..(t + 1) * h_in];
        for j in 0..hidden {
            let mut r = b_ih[j] + b_hh[j];
            let mut z = b_ih[hidden + j] + b_hh[hidden + j];
            let mut ih_n = b_ih[2 * hidden + j];
            let mut hh_n = b_hh[2 * hidden + j];

            let r_ih = j * h_in;
            let z_ih = (hidden + j) * h_in;
            let n_ih = (2 * hidden + j) * h_in;
            for k in 0..h_in {
                let xk = x[k];
                r += w_ih[r_ih + k] * xk;
                z += w_ih[z_ih + k] * xk;
                ih_n += w_ih[n_ih + k] * xk;
            }

            let r_hh = j * hidden;
            let z_hh = (hidden + j) * hidden;
            let n_hh = (2 * hidden + j) * hidden;
            for k in 0..hidden {
                let hk = h[k];
                r += w_hh[r_hh + k] * hk;
                z += w_hh[z_hh + k] * hk;
                hh_n += w_hh[n_hh + k] * hk;
            }

            let r = sigmoid(r);
            let z = sigmoid(z);
            let n = (ih_n + r * hh_n).tanh();
            new_h[j] = (1.0 - z) * n + z * h[j];
        }
        h.copy_from_slice(&new_h);
        out[t * hidden..(t + 1) * hidden].copy_from_slice(&h);
    }
}

fn forward_impl(feat: &[f32], t: usize, tensors: &[Tensor]) -> Result<Vec<f32>> {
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
    let w_fc = get("fc.weight")?;
    let b_fc = get("fc.bias")?;
    let mut fc_out = vec![0.0f32; t_out * 128];
    for tt in 0..t_out {
        let row = &flat[tt * FC_IN..(tt + 1) * FC_IN];
        let out_row = &mut fc_out[tt * 128..(tt + 1) * 128];
        for o in 0..128 {
            let mut acc = b_fc[o];
            let w_row = &w_fc[o * FC_IN..(o + 1) * FC_IN];
            for (i, &x) in row.iter().enumerate() {
                acc += w_row[i] * x;
            }
            out_row[o] = acc;
        }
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

    // ---- head (192->45) + LogSoftmax ----
    let w_head = get("head.weight")?;
    let b_head = get("head.bias")?;
    let mut logits = vec![0.0f32; t_out * N_CLASSES];
    for tt in 0..t_out {
        let row = &gru_out[tt * 192..(tt + 1) * 192];
        let out_row = &mut logits[tt * N_CLASSES..(tt + 1) * N_CLASSES];
        for o in 0..N_CLASSES {
            let mut acc = b_head[o];
            let w_row = &w_head[o * 192..(o + 1) * 192];
            for (i, &x) in row.iter().enumerate() {
                acc += w_row[i] * x;
            }
            out_row[o] = acc;
        }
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
pub fn ctc_greedy_decode(log_probs: &[f32]) -> Vec<usize> {
    let t = log_probs.len() / N_CLASSES;
    let mut out = Vec::new();
    let mut prev = 0usize; // blank
    for i in 0..t {
        let row = &log_probs[i * N_CLASSES..(i + 1) * N_CLASSES];
        let mut best = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (j, &v) in row.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best = j;
            }
        }
        if best != prev && best != 0 {
            out.push(best);
        }
        prev = best;
    }
    out
}

/// Greedy decode to text.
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
/// already seen).  Returns the newly emitted token indices and advances `prev`.
///
/// This is the O(1)-memory incremental collapse used by `StreamingCwDecoder`:
/// greedy CTC is a left-to-right state machine whose only state is `prev`, so
/// decoding a region starting from the carried `prev` is bit-identical to
/// decoding the concatenated sequence.
#[inline]
fn ctc_greedy_advance(prev: &mut usize, log_probs: &[f32]) -> Vec<usize> {
    let t = log_probs.len() / N_CLASSES;
    let mut out = Vec::new();
    for i in 0..t {
        let row = &log_probs[i * N_CLASSES..(i + 1) * N_CLASSES];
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

// --------------------------------------------------------------------------- //
// Streaming decoder
// --------------------------------------------------------------------------- //

/// One push of audio into the streaming decoder.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StreamUpdate {
    /// Newly-finalised text since the previous push (non-overlapping committed
    /// sliding-window regions, exactly as `spec.streaming_decode`).
    pub committed: String,
    /// Greedy decode of everything committed so far plus the in-progress tail.
    pub preview: String,
}

/// Incremental sliding-window decoder for live audio.
///
/// Audio is pushed at its native sample rate (any rate; multi-channel input is
/// downmixed by the caller).  Internally it is anti-alias resampled to 3200 Hz,
/// buffered, and decoded in exact non-overlapping committed intervals
/// `[pos, commit_end)` using a `guard_s` left + right context window, matching
/// `spec.streaming_decode` (v2).
///
/// Greedy CTC collapse is incremental and O(1)-memory: only the previous token
/// (`last_token`) is carried across committed regions, and old log-probabilities
/// are dropped after committing, so long-running sessions use constant memory
/// and CPU per audio chunk.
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
    /// Last CTC argmax token index (O(1) collapse state across regions).
    last_token: usize,
    /// Full committed text.
    committed_text: String,
    /// Last preview string (kept for cheap no-op returns).
    preview_text: String,
    /// Absolute sample position of the last preview refresh.
    last_preview_sample: usize,
}

impl StreamingCwDecoder {
    /// Create a streaming decoder with default windowing (6.0 s window,
    /// 1.2 s guard, 0.4 s preview step).
    pub fn new(model: Arc<CwModel>, input_rate: f32) -> Result<Self> {
        Self::with_params(model, input_rate, 6.0, 1.2, 0.4)
    }

    /// Create a streaming decoder with explicit window/guard/step (seconds).
    pub fn with_params(
        model: Arc<CwModel>,
        input_rate: f32,
        window_s: f32,
        guard_s: f32,
        step_s: f32,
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
            last_token: 0, // blank
            committed_text: String::new(),
            preview_text: String::new(),
            last_preview_sample: 0,
        })
    }

    fn append_resampled(&mut self, samples: Vec<f32>) {
        self.stream_len += samples.len();
        self.buf.extend_from_slice(&samples);
    }

    /// Decode the log-probabilities for the window `[s, e)` (absolute 3200 Hz
    /// sample indices, zero-padded on the left if `s < base`).
    fn run_window(&self, s: usize, e: usize) -> Result<(usize, Vec<f32>)> {
        let mut win = Vec::with_capacity(e - s);
        for i in s..e {
            if i >= self.base && i < self.base + self.buf.len() {
                win.push(self.buf[i - self.base]);
            } else {
                win.push(0.0);
            }
        }
        self.model.forward_pcm(&win)
    }

    /// Commit one region's log-probabilities via incremental CTC collapse.
    /// Returns the newly-finalised text.
    fn commit_region(&mut self, region: &[f32]) -> String {
        let toks = ctc_greedy_advance(&mut self.last_token, region);
        let mut s = String::new();
        for t in toks {
            let ch = VOCAB.get(t).copied().unwrap_or("");
            s.push_str(ch);
            self.committed_text.push_str(ch);
        }
        s
    }

    /// Commit every full interior window that is now available, appending new
    /// text to `committed_text`.  Returns the newly committed text.
    fn commit_available(&mut self) -> String {
        let mut new_text = String::new();
        loop {
            let pos = self.committed_sample;
            // Interior windows need a full right guard; use `>` so an exact
            // `stream_len == pos + step + gs` boundary defers to `flush` (the
            // v2 "last window" case).
            if self.stream_len <= pos + self.step + self.gs {
                break;
            }
            let s = pos.saturating_sub(self.gs);
            let e = pos + self.step + self.gs;
            if let Ok((tp, logp)) = self.run_window(s, e) {
                let t0 = pcm_to_out_idx(pos.saturating_sub(s)).min(tp);
                let t1 = pcm_to_out_idx(pos + self.step - s).min(tp);
                if t1 > t0 {
                    new_text.push_str(&self.commit_region(&logp[t0 * N_CLASSES..t1 * N_CLASSES]));
                }
            }
            self.committed_sample = pos + self.step;

            // Trim the front: keep only the left guard needed for future windows.
            let drop_until = self.committed_sample.saturating_sub(self.gs);
            if drop_until > self.base {
                let n = (drop_until - self.base).min(self.buf.len());
                self.buf.drain(..n);
                self.base = drop_until;
            }
        }
        new_text
    }

    /// Refresh the preview (committed text + greedy decode of the uncommitted
    /// tail, continuing from `last_token` without mutating it).
    fn refresh_preview(&mut self) {
        if self.stream_len <= self.committed_sample {
            self.preview_text = self.committed_text.clone();
            self.last_preview_sample = self.stream_len;
            return;
        }
        let s = self.committed_sample.saturating_sub(self.gs);
        let e = self.stream_len;
        if let Ok((tp, logp)) = self.run_window(s, e) {
            let t0 = pcm_to_out_idx(self.committed_sample.saturating_sub(s)).min(tp);
            let mut prev = self.last_token;
            let mut text = self.committed_text.clone();
            if tp > t0 {
                let toks = ctc_greedy_advance(&mut prev, &logp[t0 * N_CLASSES..tp * N_CLASSES]);
                for t in toks {
                    text.push_str(VOCAB.get(t).copied().unwrap_or(""));
                }
            }
            self.preview_text = text;
        }
        self.last_preview_sample = self.stream_len;
    }

    /// Feed `samples` at the configured input rate (mono).  Returns newly
    /// committed text and the current preview.
    pub fn push_audio(&mut self, samples: &[f32]) -> StreamUpdate {
        let resampled = self.resampler.push(samples);
        self.append_resampled(resampled);

        let committed = self.commit_available();

        let step_samples = (self.step_s * SR as f32) as usize;
        if self.stream_len.saturating_sub(self.last_preview_sample) >= step_samples
            || !committed.is_empty()
        {
            self.refresh_preview();
        }

        StreamUpdate {
            committed,
            preview: self.preview_text.clone(),
        }
    }

    /// Finalise any remaining tail (EOF / idle silence) and return the full
    /// remaining decoded text appended since the last committed region.
    pub fn flush(&mut self) -> String {
        let tail = self.resampler.flush();
        self.append_resampled(tail);

        let mut new_text = self.commit_available();

        // Single "last window" (v2 spec): commit through the end with no right
        // guard, t0 = pcm_to_out_idx(pos - s), t1 = full output.
        if self.committed_sample < self.stream_len {
            let pos = self.committed_sample;
            let s = pos.saturating_sub(self.gs);
            let e = self.stream_len;
            if let Ok((tp, logp)) = self.run_window(s, e) {
                let t0 = pcm_to_out_idx(pos.saturating_sub(s)).min(tp);
                if tp > t0 {
                    new_text.push_str(&self.commit_region(&logp[t0 * N_CLASSES..tp * N_CLASSES]));
                }
            }
            self.committed_sample = e;
        }

        self.preview_text = self.committed_text.clone();
        self.last_preview_sample = self.stream_len;
        new_text
    }

    /// Full committed text decoded so far.
    pub fn committed_text(&self) -> &str {
        &self.committed_text
    }

    /// Reset the decoder (TX→RX transition in `transceive`): drops buffered
    /// audio and re-arms the windowing from a clean slate.
    pub fn reset(&mut self) {
        self.resampler.reset();
        self.buf.clear();
        self.base = 0;
        self.stream_len = 0;
        self.committed_sample = 0;
        self.last_token = 0;
        self.committed_text.clear();
        self.preview_text.clear();
        self.last_preview_sample = 0;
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
}
