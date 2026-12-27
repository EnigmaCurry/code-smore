# `smore_cw_v1.bin` — CW CRNN export format

This file is the single contract between the Python training pipeline and the
pure-Rust inference engine.  Everything is **little-endian**.  Integers are
unsigned (u32 / u64), floats are IEEE-754 (`f32` / `f16`), tensors are stored
row-major (C order, no padding between elements, no per-tensor alignment).

## 1. File layout

```
offset  size      field
------  --------  -----------------------------------------------------------
0       4         magic              b"SMCW"
4       4         version            u32  = 1
8       4         dtype              u32  = 0 (f32) or 1 (f16)
12      4         sr                 u32  = 3200
16      4         n_fft              u32  = 256
20      4         hop                u32  = 48
24      4         f_bin_start        u32  = 24
28      4         f_bin_end          u32  = 96   (exclusive)
32      4         vocab_len          u32  = 46
36      4         hidden             u32  = 96
40      4         gru_layers         u32  = 2
44      4         vocab_count        u32  = 46
48      *         vocabulary         vocab_count entries (see below)
*       4         tensor_count       u32  = 28
*       *         tensor table       tensor_count entries (see below)
*       *         tensor data        concatenated, in table order
```

### Vocabulary entries (repeated `vocab_count` times)

```
offset  size  field
------  ----  -------------------------------------
0       4     byte_len   u32
4       n     text       UTF-8 bytes (the vocabulary entry)
```

The 46 entries, in index order, are:

```
0 "<blank>"   1 " "   2..27 "A".."Z"   28..37 "0".."9"
38 "."  39 ","  40 "?"  41 "/"  42 "-"  43 "=" (<BT>)  44 "+" (<AR>)
45 "R~"  (proper Roger: dit + long dah + dit)
```

### Tensor table entry (repeated `tensor_count` times)

```
offset  size      field
------  --------  -------------------------------------------
0       4         name_len     u32
4       n         name         UTF-8 bytes
4+n     4         dtype        u32  = 0 (f32) or 1 (f16)
8+n     4         ndim         u32
12+n    4*ndim    shape        ndim x u32
...     8         data_offset  u64  (byte offset from file start)
...     8         data_nbytes  u64  (bytes of raw data)
```

`data_offset` points at the raw tensor bytes; tensors are written one after
another with no padding, so a loader can simply `seek(data_offset)` and read
`data_nbytes`.

## 2. Tensor order (28 tensors)

BatchNorm has already been **folded into the convs**, so no BN tensors appear.

| # | name | shape | notes |
|---|------|-------|-------|
| 0  | `conv1.weight` | `[24, 1, 3, 3]` | folded |
| 1  | `conv1.bias`   | `[24]`        | folded |
| 2  | `conv2.weight` | `[48, 24, 3, 3]` | folded |
| 3  | `conv2.bias`   | `[48]`        | folded |
| 4  | `conv3.weight` | `[64, 48, 3, 3]` | folded |
| 5  | `conv3.bias`   | `[64]`        | folded |
| 6  | `fc.weight`    | `[128, 576]`  | |
| 7  | `fc.bias`      | `[128]`       | |
| 8  | `ln.weight`    | `[128]`       | LayerNorm |
| 9  | `ln.bias`      | `[128]`       | LayerNorm |
| 10 | `gru.weight_ih_l0` | `[288, 128]` | layer 0, forward |
| 11 | `gru.weight_hh_l0` | `[288, 96]`  | layer 0, forward |
| 12 | `gru.bias_ih_l0`   | `[288]`      | layer 0, forward |
| 13 | `gru.bias_hh_l0`   | `[288]`      | layer 0, forward |
| 14 | `gru.weight_ih_l0_reverse` | `[288, 128]` | layer 0, backward |
| 15 | `gru.weight_hh_l0_reverse` | `[288, 96]`  | layer 0, backward |
| 16 | `gru.bias_ih_l0_reverse`   | `[288]`      | layer 0, backward |
| 17 | `gru.bias_hh_l0_reverse`   | `[288]`      | layer 0, backward |
| 18 | `gru.weight_ih_l1` | `[288, 192]` | layer 1, forward |
| 19 | `gru.weight_hh_l1` | `[288, 96]`  | layer 1, forward |
| 20 | `gru.bias_ih_l1`   | `[288]`      | layer 1, forward |
| 21 | `gru.bias_hh_l1`   | `[288]`      | layer 1, forward |
| 22 | `gru.weight_ih_l1_reverse` | `[288, 192]` | layer 1, backward |
| 23 | `gru.weight_hh_l1_reverse` | `[288, 96]`  | layer 1, backward |
| 24 | `gru.bias_ih_l1_reverse`   | `[288]`      | layer 1, backward |
| 25 | `gru.bias_hh_l1_reverse`   | `[288]`      | layer 1, backward |
| 26 | `head.weight`  | `[46, 192]`   | classifier |
| 27 | `head.bias`    | `[46]`        | classifier |

`288 == 3 * hidden == 3 * 96`.

## 2b. Audio front-end (spectrogram) — must match `spec.py`

Given mono `float32` PCM at `sr = 3200`:

* **Framing (uncentered)**: frame `k = pcm[k*HOP : k*HOP + N_FFT]` for
  `k = 0 .. (len(pcm) - N_FFT) // HOP`; if `len(pcm) < N_FFT`, zero-pad to
  `N_FFT`.  `HOP = 48` (15 ms), `N_FFT = 256`.
* **Periodic Hann window**: `w[n] = 0.5 * (1 - cos(2*pi*n / N_FFT))` for
  `n = 0..N_FFT-1` (note: divide by `N_FFT`, NOT `N_FFT-1`).
* **Magnitude**: `mag = |rfft(frame * w)|` (unnormalised), kept bins
  `[F_BIN_START, F_BIN_END) = [24, 96)` → 72 bins, 300.0..1187.5 Hz at
  12.5 Hz/bin.
* **`noise_q85_log1p` normalisation** over the *whole* `(T, 72)` window:

  1. Flatten `mag` to `N = T * 72` values, sort ascending → `s[0..N-1]`.
  2. `pos = 0.85 * (N - 1)`, `lo = floor(pos)`, `hi = ceil(pos)`.
  3. `q85 = s[lo] + (pos - lo) * (s[hi] - s[lo])`  — i.e. NumPy's
     `np.quantile(mag, 0.85)` default `method="linear"`.  The interpolation is
     performed in the input dtype (`f32`); a `f64` interpolation of the same
     values differs by at most ~1 ULP (~6e-8 relative), far below the
     `< 1e-4` parity budget, so the Rust engine may compute `q85` in either
     `f32` or `f64`.
  4. `peak = max(mag)` — the maximum magnitude over the whole window.
  5. `floor = max(q85, peak * 1e-3, 1e-5)` — the peak-relative term caps the
     feature peak at `<= log1p(1e3) ~= 6.91`.  On an ultra-clean clip
     (40..60 dB SNR) `q85` can sink to ~1e-5 of the carrier peak, so a plain
     `max(q85, 1e-5)` floor would blow the feature up to `log1p(1e5) ~= 11.5`
     and enlarge the Hann sidelobes; the `peak * 1e-3` term keeps the dynamic
     range bounded and the sidelobes suppressed.
  6. `feat = log1p(mag / floor)`, cast to `f32`.

`feat` is the model input `[1, 1, T, 72]`.

## 3. Model forward pass (what the Rust engine must reproduce)

Input features: `x [B=1, 1, T, 72]` (72 = `f_bin_end - f_bin_start`).  Activations:

* `SiLU(a) = a * sigmoid(a) = a / (1 + exp(-a))`.
* `LayerNorm(eps=1e-5)`: mean/variance over the **last dim** (128), then
  `(x - mean)/sqrt(var + eps) * ln.weight + ln.bias`.
* `LogSoftmax` over the last dim (46 classes).

```
h = conv1(x)                    # k=3, s=(2,2), p=1   -> [1, 24, (T+1)//2, 36]
h = SiLU(h)
h = conv2(h)                    # k=3, s=(1,2), p=1   -> [1, 48, (T+1)//2, 18]
h = SiLU(h)
h = conv3(h)                    # k=3, s=(1,2), p=1   -> [1, 64, (T+1)//2, 9]
h = SiLU(h)
# flatten: [1, C=64, T', F=9] -> permute(0,2,1,3) -> reshape(1, T', 576)
# feature index = c * F + f  (channels-major per frequency bin)
h = fc(h)                       # [1, T', 128]
h = SiLU(LayerNorm(h))          # [1, T', 128]
h = BiGRU(h)                    # [1, T', 192]  (see below)
logits = head(h)                # [1, T', 46]
out = LogSoftmax(logits, dim=-1)
```

`T' = (T + 1) // 2` exactly (PyTorch `Conv2d(k=3, s=2, p=1)` time length:
`floor((T + 2*1 - 3)/2) + 1`).

### Conv2d semantics (PyTorch)

`out[n, oc, oh, ow] = bias[oc] + sum_{ic,kh,kw} weight[oc, ic, kh, kw] *
input[n, ic, oh*stride_h + kh - padding_h, ow*stride_w + kw - padding_w]`,
where `oh`/`ow` iterate over the output positions only (zero padding, no
dilation, groups=1).  Output spatial size for an axis of length `L` with
`k=3, s, p=1` is `floor((L + 2*1 - 3)/s) + 1`.

### 2-layer bidirectional GRU (PyTorch order)

For **one direction, one layer**, with input `x_t [H_in]`, hidden `h_{t-1} [H]`:

```
r_t = sigmoid(W_ir x_t + b_ir + W_hr h_{t-1} + b_hr)      # reset
z_t = sigmoid(W_iz x_t + b_iz + W_hz h_{t-1} + b_hz)      # update
n_t = tanh  (W_in x_t + b_in + r_t * (W_hn h_{t-1} + b_hn))  # new
h_t = (1 - z_t) * n_t + z_t * h_{t-1}
```

`weight_ih` has shape `[3H, H_in]` and stacks, in order, **reset (`r`), update
(`z`), new (`n`)** — rows `[0..H)`, `[H..2H)`, `[2H..3H)`.  `weight_hh` is the
same order against `H`.  `bias_ih` / `bias_hh` are the concatenated bias vectors
in the same `r, z, n` order.  Initial hidden state is **all zeros**.

The 2-layer bidirectional stack:

* layer 0 forward  (`weight_ih_l0`, …):  `hf0_t` over `t = 0 .. T'-1`.
* layer 0 backward (`*_l0_reverse`):        `hb0_t` over `t = T'-1 .. 0`.
* `y0_t = concat(hf0_t, hb0_t)`             `[192]`.
* layer 1 forward  (`weight_ih_l1`, input 192): `hf1_t` over `t = 0 .. T'-1`.
* layer 1 backward (`*_l1_reverse`):        `hb1_t` over `t = T'-1 .. 0`.
* output `y1_t = concat(hf1_t, hb1_t)`      `[192]`.

The bidirectional GRU's reversed direction **reads the sequence back-to-front**
with the same cell equations; `weight_ih_l0_reverse` etc. are separate
parameters.

## 4. BatchNorm folding (already applied)

Training uses `Conv2d -> BatchNorm2d -> SiLU`.  In eval mode BatchNorm uses its
running statistics, so it folds into the conv:

```
scale_c     = gamma_c / sqrt(running_var_c + eps)          (eps = 1e-5)
weight'_c   = weight_c * scale_c
bias'_c     = (bias_c - running_mean_c) * scale_c + beta_c
```

The exported tensors are the folded `weight'` / `bias'`; the export contains no
BatchNorm.

## 5. Parity fixture

`ml/fixtures/parity_v1.{bin,npz,json}` (seeded, deterministic):

* `parity_v1.bin`  — exported model (f32).
* `parity_v1.npz`  — `pcm` `[6400]`, `spectrogram` `[129, 72]`,
  `log_probs` `[65, 46]`, `argmax_indices` `[65]`.
* `parity_v1.json` — metadata, vocab, `reference_text`, `greedy_text`,
  shapes and checksums (`pcm_sum`, `spectrogram_sum`, `log_probs_sum`,
  `bin_sha256`, `npz_sha256`).

A Rust test should load `parity_v1.bin`, compute the spectrogram from `pcm`
using the front-end in `spec.py`, run the forward pass, and assert
`max|log_probs_rust - log_probs_npz| < 1e-4` and that greedy decoding yields
`greedy_text`.
