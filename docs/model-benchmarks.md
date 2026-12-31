# `smore_cw_v1` model benchmarks

Measured accuracy, loss and speed of the shipped CRNN-CTC Morse decoder
(`models/smore_cw_v1.bin`, training run `v5c_best`), on synthetic audio and on
real IC-7300 recordings. Every number on this page comes from one command,
[`ml/benchmark.py`](../ml/benchmark.py), run on 2026-12-30 with seed
`20261230`. The accuracy and loss figures are deterministic: two runs give
identical results. Timings depend on the machine (here an AMD Ryzen 9 9950X,
PyTorch 2.16 CPU on one thread, Rust release build).

<img width="1800" height="3530" alt="image" src="https://github.com/user-attachments/assets/afe430ab-b71d-416f-a210-574d6576731e" />


## Headline numbers

| | |
|---|---|
| Parameters | **418,574** (folded inference graph; 418,846 with `BatchNorm2d`) |
| Model file | **838,831 bytes (819.2 KiB)**, f16 weights |
| Validation buckets (`train.py` selection criterion, 72 CW clips) | **0.80%** mean whole-clip CER (2.75% streaming) |
| Pure-noise clips (12 validation + 160 holdout, 894 s) | **0** hallucinated characters |
| 1,000-clip training-distribution holdout (840 CW clips, 9,856 characters) | **7.49%** whole-clip corpus CER (8.10% streaming), 16.04% WER, 78.9% of clips exact |
| Same holdout without the "challenging" tier (-5..+8 dB) | 0.26% – 1.09% CER per tier |
| CTC loss on the holdout, eval vs. train-style augmentation | **0.2108** vs. **0.2162** |
| Clean-channel SNR sweep, 0 dB and above | **<= 0.8%** streaming corpus CER (**<= 0.3%** whole-clip; classical threshold decoder tuned to exact pitch & speed with default `-t 0.3`: 33% – 99%) |
| Real IC-7300 recordings, pure-Rust CLI | **6.43% – 15.50%** CER (mean 9.56%) |
| Pure-Rust CLI speed on those recordings | **15.6x real time** by default, 45.8x with `--no-preview` |

CER is the character error rate (Levenshtein distance over reference length,
after `ml/metrics.py` normalisation), WER the same over words. "Corpus" rates
divide total edits by total reference length. "Mean" rates average the
per-clip rates, which is what `train.py` prints.

## Why there is no "training set" to score

The model was trained on audio that never existed before the batch that used
it. `ml/train.py` builds `SynthDataset(seed=None)`, so every `__getitem__`
call seeds a new `np.random.default_rng()` from the operating system and
synthesises a new clip: new text, speed, pitch, fist, SNR and impairments. No
clip is stored and none is repeated across steps or epochs, so the usual
"train accuracy vs. validation accuracy" gap, which measures memorisation of a
fixed training set, has nothing to measure here.

Two things differ between the training pass and an evaluation pass, and the
benchmark measures both on the same 1,000 unseen clips, in `train.py`-style
batches of 16 with `train.ctc_loss_safe`:

- `SpecAugment` is applied only in training (`train.spec_augment`: one time
  mask of up to 6 frames with probability 0.4, one frequency mask of up to 2
  bins with probability 0.2).
- The GRU's inter-layer dropout (0.1) is active only in training.

| pass over the same clips | total | cw | blank |
|---|---|---|---|
| eval (SpecAugment OFF) | 0.2108 | 0.2510 | 0.0001 |
| train-style (SpecAugment ON) | 0.2162 | 0.2574 | 0.0001 |
| train-style (SpecAugment ON + GRU dropout 0.1) | 0.2224 | 0.2647 | 0.0001 |

`total` is the mean per-clip loss, `cw` the mean over the 840 clips with text
(per-clip CTC loss divided by target length), and `blank` the mean over the
160 pure-noise clips (mean negative log-probability of the blank per frame).
The augmentation costs 0.005 – 0.012 of loss; the model is not fitted to the
augmentation, and there is no stored training set for it to be fitted to.

One limit of this measurement: the shipped file has BatchNorm folded into the
convolutions, so the train-style rows use the frozen running statistics, not
per-batch statistics as a real training step does.

Checkpoint selection used a separate fixed set, the validation buckets below.

## Model architecture and footprint

| layer | unfolded (training, BatchNorm) | folded (inference) |
|---|---|---|
| conv1 | 288 | 240 |
| conv2 | 10,512 | 10,416 |
| conv3 | 27,840 | 27,712 |
| proj | 74,112 | 74,112 |
| gru | 297,216 | 297,216 |
| head | 8,878 | 8,878 |
| total | 418,846 | 418,574 |

`models/smore_cw_v1.bin`: 838,831 bytes (819.2 KiB, f16), SHA-256 `987e16a7613eca4d64dd2bf47124697100273ac1537fb6b52f00989a02aaded6`

- Vocabulary: 46 CTC classes (`<blank>`, space, `A`–`Z`, `0`–`9`,
  `. , ? / - = +`, and the proper Roger `R~`). Four more prosigns (`<BK>`,
  `<KN>`, `<SK>`, `<AS>`) are out of vocabulary and are recognised afterwards
  by the Rust decoder from the audio envelope.
- Front end: 3200 Hz mono, 256-sample Hann STFT (80 ms) with a 48-sample hop
  (15 ms), 72 linear bins of 12.5 Hz covering 300 – 1187.5 Hz.
- CTC frame: 96 samples = 30 ms (33.3 output steps per second).
- Streaming: 6.0 s window with 1.2 s guards on each side, so 3.6 s is
  committed per window.
- Speed: one 6 s window is one forward pass of **30.4 ms** in pure Rust
  (`tests/parity.rs`, `release_inference_latency_6s_window`), about 197x real
  time for the network alone. Whole-CLI throughput is in the
  [real recordings](#sim-to-real-transfer-real-ic-7300-recordings) section.

## The 10 `train.py` validation buckets

`make_val_buckets(seed=0)` builds 84 fixed clips: 9 CW buckets of 8 clips and
12 pure-noise clips. `train.py` keeps the checkpoint with the lowest `mean`
whole-clip CER over the 9 CW buckets. Buckets 0–7 pass an explicit `snr_db`,
which switches off the `v5c` augmentations (AC2K clicks, carrier bleed, onset
chirp, Farnsworth, two-station handoff), so these buckets are cleaner than the
training distribution; the holdout in the next section covers the rest.

"Whole" decodes each clip in one forward pass, as `train.py` does. "Stream"
uses the 6.0 s sliding window of live inference. The CTC loss is unmasked
(no `SpecAugment`).

| bucket | clips | CER mean (whole) | CER corpus (whole) | WER mean (whole) | CTC loss (whole) | CER mean (stream) | CER corpus (stream) | WER mean (stream) | CTC loss (stream) |
|---|---|---|---|---|---|---|---|---|---|
| `ultra-clean` | 8 | 0.00% | 0.00% | 0.00% | 0.0010 | 0.00% | 0.00% | 0.00% | 0.0011 |
| `clean` | 8 | 0.00% | 0.00% | 0.00% | 0.0069 | 0.89% | 0.74% | 8.33% | 0.0787 |
| `indirect` | 8 | 1.19% | 1.63% | 4.17% | 0.0747 | 2.98% | 4.07% | 8.33% | 0.1334 |
| `straight-key` | 8 | 0.00% | 0.00% | 0.00% | 0.0128 | 3.57% | 3.51% | 6.25% | 0.1124 |
| `qsb` | 8 | 4.86% | 8.65% | 19.17% | 0.2053 | 7.61% | 10.58% | 25.42% | 0.2310 |
| `fm-hiss` | 8 | 1.11% | 1.74% | 4.29% | 0.0257 | 5.21% | 2.61% | 27.50% | 0.2016 |
| `qrm` | 8 | 0.00% | 0.00% | 0.00% | 0.0036 | 0.00% | 0.00% | 0.00% | 0.0091 |
| `noisy` | 8 | 0.00% | 0.00% | 0.00% | 0.0178 | 1.39% | 1.43% | 8.33% | 0.0775 |
| `proper-roger` | 8 | 0.00% | 0.00% | 0.00% | 0.0021 | 3.12% | 4.17% | 6.25% | 0.0432 |
| **mean** |  | 0.80% | 1.34% | 3.07% | 0.0389 | 2.75% | 3.01% | 10.05% | 0.0987 |

`pure-noise-fp`: 12 clips, 73.2 s — whole-clip 0 hallucinated chars in 0 clips; streaming 0 chars in 0 clips.
The pure-noise bucket includes the four narrow 250 Hz / 500 Hz IC-705
CW-filter noise humps.

The benchmark asserts that its whole-clip numbers equal
`train.evaluate_buckets` exactly (`mean` = 0.00796).

Streaming is worse than whole-clip on these 2 – 10 s clips. A clip longer than
about 4.8 s is split into two windows, and characters at the seam lose context.

## The 1,000-clip `v5c` training-distribution holdout

1,000 clips from `SynthDataset(seed=20261230)`, the same generator and the same
mix the model was trained on: 160 pure-noise clips (`generate_noise_only`) and
840 CW clips (`_sample_condition` + `generate_sample`), 7,581 s of audio in
total. The model never saw these clips. The benchmark spot-checks the first
16 clips for bit-identity against `SynthDataset` (and all 1,000 clips have
been verified bit-identical offline).

Sampled ranges: SNR -5.0 to +59.7 dB (median +14.6), speed 6.0 to 44.9 WPM
(median 16.5).

| decode | CW clips | chars | CER corpus | CER mean | WER corpus | WER mean | exact clips |
|---|---|---|---|---|---|---|---|
| whole | 840 | 9,856 | 7.49% | 7.03% | 16.04% | 15.63% | 78.9% |
| streaming | 840 | 9,856 | 8.10% | 8.07% | 17.98% | 18.38% | 75.4% |

Pure noise: 160 clips, 821 s — whole-clip 0 FP clips (0.00%), 0 FP chars; streaming 0 FP clips (0.00%), 0 FP chars.
By noise type: 63 narrow CW-filter, 30 CW-band, 24 white, 28 FM hiss and 15
near-silence clips, none with any output.

Nearly all the error is in one tier. The "challenging" tier (-5 to +8 dB with
fading, interference, static and reverb, 32% of CW clips) has 21% CER; the
other three tiers are between 0.26% and 1.09%.

In the tables below, "CER corpus", "CER mean", "WER corpus" and "exact clips"
are whole-clip decodes; the last two columns are the streaming decode.

### By SNR tier

| SNR tier | clips | mean SNR dB | mean WPM | CER corpus | CER mean | WER corpus | exact clips | CER corpus (stream) | WER corpus (stream) |
|---|---|---|---|---|---|---|---|---|---|
| `ultra-clean` | 136 | +44.3 | 18.5 | 0.26% | 0.43% | 1.09% | 97.1% | 0.66% | 2.72% |
| `crisp-vhf` | 94 | +14.6 | 19.0 | 0.62% | 0.71% | 2.17% | 94.7% | 1.06% | 4.35% |
| `good-moderate` | 341 | +18.9 | 18.2 | 1.09% | 1.09% | 4.59% | 91.8% | 1.35% | 6.55% |
| `challenging` | 269 | +1.2 | 19.5 | 20.98% | 20.12% | 42.11% | 48.0% | 22.17% | 44.08% |

### By keying fist

| Keying fist | clips | mean SNR dB | mean WPM | CER corpus | CER mean | WER corpus | exact clips | CER corpus (stream) | WER corpus (stream) |
|---|---|---|---|---|---|---|---|---|---|
| `paddle` | 333 | +17.4 | 20.1 | 5.75% | 5.51% | 11.54% | 85.3% | 6.12% | 12.49% |
| `bug` | 172 | +15.3 | 19.8 | 7.94% | 7.15% | 16.03% | 79.7% | 8.52% | 17.95% |
| `straight` | 166 | +16.6 | 14.7 | 12.28% | 11.67% | 27.30% | 65.1% | 13.66% | 30.18% |
| `sideswiper` | 169 | +17.8 | 19.0 | 6.97% | 5.36% | 16.05% | 79.3% | 7.51% | 19.15% |

### By WPM band

| WPM band | clips | mean SNR dB | mean WPM | CER corpus | CER mean | WER corpus | exact clips | CER corpus (stream) | WER corpus (stream) |
|---|---|---|---|---|---|---|---|---|---|
| `6-12` | 294 | +16.9 | 8.6 | 6.94% | 6.83% | 14.40% | 83.0% | 9.01% | 19.34% |
| `12-22` | 257 | +17.7 | 16.7 | 4.78% | 5.17% | 12.44% | 82.9% | 5.03% | 13.64% |
| `22-32` | 176 | +16.1 | 26.0 | 6.44% | 6.44% | 15.40% | 76.7% | 6.73% | 16.23% |
| `32-45` | 113 | +16.1 | 38.5 | 11.81% | 12.70% | 22.42% | 62.8% | 12.20% | 23.84% |

### By dominant text corpus

| Dominant text corpus | clips | mean SNR dB | mean WPM | CER corpus | CER mean | WER corpus | exact clips | CER corpus (stream) | WER corpus (stream) |
|---|---|---|---|---|---|---|---|---|---|
| `prose` | 434 | +15.8 | 19.7 | 7.93% | 6.94% | 17.43% | 77.9% | 8.65% | 19.50% |
| `qso` | 208 | +18.4 | 18.8 | 5.51% | 6.12% | 11.70% | 83.2% | 6.00% | 13.84% |
| `callsign-group` | 92 | +17.9 | 17.4 | 10.44% | 10.82% | 20.00% | 73.9% | 11.02% | 23.08% |
| `random-seq` | 85 | +15.9 | 16.5 | 6.61% | 5.22% | 16.82% | 78.8% | 6.85% | 16.82% |
| `extreme` | 21 | +23.3 | 15.4 | 7.98% | 8.87% | 15.22% | 81.0% | 8.45% | 15.22% |

### By impairment

| Impairment | clips | mean SNR dB | mean WPM | CER corpus | CER mean | WER corpus | exact clips | CER corpus (stream) | WER corpus (stream) |
|---|---|---|---|---|---|---|---|---|---|
| `none` | 127 | +42.4 | 18.7 | 0.32% | 0.49% | 1.38% | 96.1% | 0.71% | 3.03% |
| `ac2k-clicks` | 83 | +12.1 | 18.8 | 4.18% | 4.22% | 10.68% | 85.5% | 4.80% | 15.38% |
| `carrier-bleed` | 93 | +12.6 | 19.1 | 6.55% | 6.86% | 14.18% | 77.4% | 6.91% | 16.79% |
| `onset-chirp` | 79 | +10.8 | 19.3 | 5.17% | 5.42% | 14.03% | 77.2% | 5.58% | 15.84% |
| `qsb` | 406 | +7.1 | 19.2 | 14.37% | 13.81% | 29.95% | 62.6% | 15.27% | 31.96% |
| `qrm` | 157 | +7.6 | 19.4 | 18.43% | 17.42% | 39.81% | 49.7% | 19.32% | 40.05% |
| `qrn` | 111 | +5.6 | 17.8 | 19.72% | 18.17% | 37.28% | 55.9% | 21.13% | 39.43% |
| `hum` | 113 | +9.2 | 18.1 | 12.83% | 13.92% | 26.76% | 61.9% | 12.75% | 27.42% |
| `reverb-hangover` | 282 | +8.8 | 18.7 | 15.49% | 14.22% | 31.46% | 61.0% | 16.57% | 32.35% |
| `narrow-cw-filter` | 121 | +9.9 | 18.2 | 8.53% | 7.86% | 18.08% | 76.0% | 9.87% | 20.70% |
| `colored-noise` | 429 | +9.3 | 18.9 | 10.96% | 10.28% | 21.74% | 71.8% | 11.72% | 23.82% |
| `drift` | 407 | +12.3 | 18.7 | 6.97% | 6.32% | 14.75% | 80.6% | 7.73% | 17.54% |
| `farnsworth` | 90 | +13.0 | 14.8 | 5.17% | 5.48% | 13.54% | 83.3% | 6.36% | 18.23% |
| `two-station` | 52 | +10.0 | 19.2 | 11.55% | 10.36% | 20.78% | 63.5% | 10.99% | 21.43% |
| `noise-pad` | 115 | +17.8 | 19.5 | 11.55% | 9.18% | 21.26% | 78.3% | 11.35% | 21.26% |

Notes on the strata:

- The SNR tier is the branch `_sample_condition` took. `crisp-vhf` is +8 to
  +22 dB in narrow CW-filter noise; `good-moderate` is +8 to +30 dB.
- A clip's corpus is the one most of its tokens were drawn from (prose, QSO
  elements, callsigns and groups, random sequences, extreme runs); clips mix
  corpora token by token.
- Impairment tags overlap: a clip counts in every row whose impairment it has,
  and the harsh ones (`qrm`, `qrn`, `qsb`, `reverb-hangover`) occur mostly in
  the challenging tier, which is why their mean SNR is low. The rows describe
  clips that have the impairment; they do not isolate its effect.
- `qsb` means fade depth of at least 0.3; `reverb-hangover` means room reverb
  or a key-up hangover of at least 10 ms; `none` means no tag at all.
- For a two-station clip, `qrm`, `qrn`, `hum`, and `reverb-hangover` reflect
  either station, while the fist, speed, SNR, and station-specific tags reflect
  the first station.

## SNR sweep: blind CRNN-CTC vs. the classical threshold decoder

At each of 10 SNR levels the same 24 messages are keyed: 6 each on a paddle,
bug, straight key and sideswiper, at 10 – 32 WPM and 360 – 1080 Hz, about 15 s
each (371 s per level). The channel is otherwise clean: steady carrier, white
noise, receiver bandpass, no fading or interference. Each level uses the same
keying and the same noise realisation, scaled. SNR is signal power while keyed
over noise power in the full 0 – 1600 Hz band; in a 500 Hz CW filter the same
signal would read about 5 dB higher.

Five decoders:

- **CRNN-CTC whole / stream (PyTorch)**: the model, with no knowledge of pitch
  or speed.
- **CRNN-CTC (Rust CLI)**: `code-smore receive --file`, the full streaming
  pipeline with its default gates, also blind.
- **legacy, oracle-tuned**: `code-smore receive --legacy-decoder --tone <Hz>
  --wpm <WPM>`, the classical FFT threshold decoder told the exact pitch and
  speed of each clip, with `--threshold` left at its default `-t 0.3` on
  peak-normalized 48 kHz 16-bit WAVs.
- **legacy, default**: `--legacy-decoder` left at 440 Hz and 20 WPM.

The Rust CLI read 48 kHz 16-bit WAV files, the format the legacy decoder is
built for.

Corpus CER:

| SNR dB | CRNN-CTC whole (PyTorch) | CRNN-CTC stream (PyTorch) | CRNN-CTC (Rust CLI) | legacy, oracle-tuned | legacy, default |
|---|---|---|---|---|---|
| -6 | 18.0% | 20.0% | 23.0% | 100.8% | 98.8% |
| -3 | 2.3% | 2.7% | 3.5% | 111.7% | 98.6% |
| +0 | 0.3% | 0.8% | 0.8% | 98.9% | 99.2% |
| +3 | 0.0% | 0.2% | 0.2% | 81.9% | 98.9% |
| +6 | 0.0% | 0.2% | 0.2% | 61.0% | 97.6% |
| +10 | 0.0% | 0.2% | 0.2% | 41.8% | 97.1% |
| +15 | 0.2% | 0.2% | 0.2% | 34.8% | 97.0% |
| +20 | 0.2% | 0.2% | 0.2% | 33.1% | 94.7% |
| +30 | 0.2% | 0.2% | 0.2% | 33.2% | 95.0% |
| +40 | 0.0% | 0.2% | 0.2% | 33.5% | 95.0% |

Corpus CER ignoring word spaces:

| SNR dB | CRNN-CTC whole (PyTorch) | CRNN-CTC stream (PyTorch) | CRNN-CTC (Rust CLI) | legacy, oracle-tuned | legacy, default |
|---|---|---|---|---|---|
| -6 | 18.6% | 20.8% | 24.4% | 99.8% | 100.0% |
| -3 | 2.4% | 2.9% | 3.4% | 117.5% | 100.4% |
| +0 | 0.4% | 0.7% | 0.7% | 109.6% | 99.3% |
| +3 | 0.0% | 0.0% | 0.0% | 87.3% | 99.5% |
| +6 | 0.0% | 0.0% | 0.0% | 56.1% | 98.0% |
| +10 | 0.0% | 0.0% | 0.0% | 34.5% | 97.1% |
| +15 | 0.0% | 0.0% | 0.0% | 25.0% | 96.6% |
| +20 | 0.0% | 0.0% | 0.0% | 22.8% | 93.7% |
| +30 | 0.0% | 0.0% | 0.0% | 23.0% | 94.0% |
| +40 | 0.0% | 0.0% | 0.0% | 23.3% | 94.0% |

Corpus WER:

| SNR dB | CRNN-CTC whole (PyTorch) | CRNN-CTC stream (PyTorch) | CRNN-CTC (Rust CLI) | legacy, oracle-tuned | legacy, default |
|---|---|---|---|---|---|
| -6 | 59.1% | 66.1% | 68.5% | 198.4% | 102.4% |
| -3 | 13.4% | 15.0% | 18.1% | 148.8% | 103.1% |
| +0 | 1.6% | 4.7% | 4.7% | 107.9% | 104.7% |
| +3 | 0.0% | 1.6% | 1.6% | 108.7% | 100.0% |
| +6 | 0.0% | 1.6% | 1.6% | 109.4% | 100.0% |
| +10 | 0.0% | 1.6% | 1.6% | 102.4% | 102.4% |
| +15 | 1.6% | 1.6% | 1.6% | 96.9% | 100.0% |
| +20 | 1.6% | 1.6% | 1.6% | 96.9% | 100.0% |
| +30 | 1.6% | 1.6% | 1.6% | 96.9% | 100.0% |
| +40 | 0.0% | 1.6% | 1.6% | 96.9% | 100.0% |

Corpus CER by fist at +20 dB:

| fist | clips | CRNN-CTC whole (PyTorch) | CRNN-CTC stream (PyTorch) | CRNN-CTC (Rust CLI) | legacy, oracle-tuned | legacy, default |
|---|---|---|---|---|---|---|
| `paddle` | 6 | 0.0% | 0.0% | 0.0% | 21.3% | 85.6% |
| `bug` | 6 | 0.0% | 0.0% | 0.0% | 30.1% | 100.0% |
| `straight` | 6 | 0.9% | 0.9% | 0.9% | 29.8% | 100.0% |
| `sideswiper` | 6 | 0.0% | 0.0% | 0.0% | 51.5% | 95.3% |

Corpus CER ignoring word spaces by fist at +20 dB:

| fist | clips | CRNN-CTC whole (PyTorch) | CRNN-CTC stream (PyTorch) | CRNN-CTC (Rust CLI) | legacy, oracle-tuned | legacy, default |
|---|---|---|---|---|---|---|
| `paddle` | 6 | 0.0% | 0.0% | 0.0% | 9.6% | 82.8% |
| `bug` | 6 | 0.0% | 0.0% | 0.0% | 21.7% | 100.0% |
| `straight` | 6 | 0.0% | 0.0% | 0.0% | 20.2% | 100.0% |
| `sideswiper` | 6 | 0.0% | 0.0% | 0.0% | 40.7% | 94.3% |

Corpus CER by fist at +6 dB:

| fist | clips | CRNN-CTC whole (PyTorch) | CRNN-CTC stream (PyTorch) | CRNN-CTC (Rust CLI) | legacy, oracle-tuned | legacy, default |
|---|---|---|---|---|---|---|
| `paddle` | 6 | 0.0% | 0.0% | 0.0% | 56.9% | 96.8% |
| `bug` | 6 | 0.0% | 0.0% | 0.0% | 44.3% | 100.0% |
| `straight` | 6 | 0.0% | 0.9% | 0.9% | 81.6% | 100.0% |
| `sideswiper` | 6 | 0.0% | 0.0% | 0.0% | 69.6% | 94.2% |

Corpus CER ignoring word spaces by fist at +6 dB:

| fist | clips | CRNN-CTC whole (PyTorch) | CRNN-CTC stream (PyTorch) | CRNN-CTC (Rust CLI) | legacy, oracle-tuned | legacy, default |
|---|---|---|---|---|---|---|
| `paddle` | 6 | 0.0% | 0.0% | 0.0% | 54.8% | 99.4% |
| `bug` | 6 | 0.0% | 0.0% | 0.0% | 39.5% | 100.0% |
| `straight` | 6 | 0.0% | 0.0% | 0.0% | 72.7% | 100.0% |
| `sideswiper` | 6 | 0.0% | 0.0% | 0.0% | 64.3% | 92.9% |

The legacy decoder's file mode prints almost no word spaces, so the second
table scores letters only. Rates above 100% mean the decoder printed more
wrong characters than the message has. With its default 440 Hz setting the
legacy decoder hears only the few clips whose pitch is near 440 Hz.

With exact tuning, at +20 dB and ignoring spaces, the legacy decoder is at
9.6% CER on paddle keying and 20% – 41% on hand keying; the neural decoder is
at 0% on all four.

## Sim-to-real transfer: real IC-7300 recordings

The four recordings in [`sample/`](../sample/) (390 s) scored against the
reference transcripts in `tests/real_samples_eval.rs`. None of this audio was
used in training.

| file | system | audio s | CER | WER | CI ceiling | decode ms | RTF | speed |
|---|---|---|---|---|---|---|---|---|
| `straight-key-sample.flac` | py_streaming | 101.7 | 7.21% | 65.22% |  | 214 | 0.0021 | 475.3x |
| `straight-key-sample.flac` | py_whole | 101.7 | 3.60% | 30.43% |  | 135 | 0.0013 | 755.3x |
| `straight-key-sample.flac` | rust_default | 101.7 | 7.21% | 65.22% | <= 0.10 | 6934 | 0.0682 | 14.7x |
| `straight-key-sample.flac` | rust_click_filter | 101.7 | 6.31% | 56.52% | <= 0.08 | 6974 | 0.0686 | 14.6x |
| `straight-key-sample.flac` | rust_no_preview | 101.7 | 7.21% | 65.22% |  | 2656 | 0.0261 | 38.3x |
| `paddle-sample.flac` | py_streaming | 121.2 | 6.43% | 48.39% |  | 260 | 0.0021 | 465.7x |
| `paddle-sample.flac` | py_whole | 121.2 | 5.00% | 32.26% |  | 178 | 0.0015 | 679.5x |
| `paddle-sample.flac` | rust_default | 121.2 | 6.43% | 48.39% | <= 0.10 | 8305 | 0.0685 | 14.6x |
| `paddle-sample.flac` | rust_click_filter | 121.2 | 6.43% | 41.94% | <= 0.08 | 8346 | 0.0688 | 14.5x |
| `paddle-sample.flac` | rust_no_preview | 121.2 | 6.43% | 48.39% |  | 3204 | 0.0264 | 37.8x |
| `paddle-sample-20wpm.flac` | py_streaming | 54.6 | 8.08% | 25.00% |  | 115 | 0.0021 | 473.8x |
| `paddle-sample-20wpm.flac` | py_whole | 54.6 | 8.08% | 25.00% |  | 71 | 0.0013 | 766.6x |
| `paddle-sample-20wpm.flac` | rust_default | 54.6 | 9.09% | 25.00% | <= 0.15 | 3659 | 0.0671 | 14.9x |
| `paddle-sample-20wpm.flac` | rust_click_filter | 54.6 | 8.08% | 25.00% | <= 0.15 | 3669 | 0.0673 | 14.9x |
| `paddle-sample-20wpm.flac` | rust_no_preview | 54.6 | 9.09% | 25.00% |  | 1412 | 0.0259 | 38.6x |
| `indirect-sample.flac` | py_streaming | 112.1 | 15.50% | 117.39% |  | 246 | 0.0022 | 454.9x |
| `indirect-sample.flac` | py_whole | 112.1 | 6.98% | 73.91% |  | 158 | 0.0014 | 708.8x |
| `indirect-sample.flac` | rust_default | 112.1 | 15.50% | 117.39% | <= 0.18 | 6093 | 0.0543 | 18.4x |
| `indirect-sample.flac` | rust_click_filter | 112.1 | 15.50% | 113.04% |  | 6140 | 0.0548 | 18.3x |
| `indirect-sample.flac` | rust_no_preview | 112.1 | 15.50% | 117.39% |  | 1241 | 0.0111 | 90.4x |

| system | CER mean | CER corpus | WER mean | total decode ms | RTF | speed |
|---|---|---|---|---|---|---|
| py_streaming | 9.31% | 9.39% | 64.00% | 836 | 0.0021 | 466.1x |
| py_whole | 5.92% | 5.85% | 40.40% | 542 | 0.0014 | 718.3x |
| rust_default | 9.56% | 9.60% | 64.00% | 24991 | 0.0641 | 15.6x |
| rust_click_filter | 9.08% | 9.19% | 59.13% | 25130 | 0.0645 | 15.5x |
| rust_no_preview | 9.56% | 9.60% | 64.00% | 8513 | 0.0218 | 45.8x |

- `rust_default` is `code-smore receive --file`; `rust_click_filter` adds
  `--click-filter`; `rust_no_preview` adds `--no-preview`, which skips the
  intermediate forward passes that only serve the live display.
- The Rust CERs equal the ones `cargo test --release --test real_samples_eval`
  prints (0.0721, 0.0643, 0.0909, 0.1550; with the click filter 0.0631,
  0.0643, 0.0808), all under their CI ceilings.
- WER is much higher than CER on these recordings because most errors are word
  spaces: the decoder splits or joins words (`OP EN P LACE`), and one wrong
  space makes two wrong words.
- Decoding a whole file in one forward pass (`py_whole`) is more accurate than
  the 6 s streaming window on three of the four recordings (5.92% vs. 9.31%
  mean CER). It is not available live.
- Rust decode time is the whole process: start-up, FLAC decode, resampling to
  3200 Hz, inference and printing, best of 3 runs. The PyTorch rows time
  inference only, on one thread, and are not comparable with the Rust rows.

### Other pure-Rust suites

Run with `cargo test --release --test parity --test real_samples_eval --test
extreme_morse_eval` (all pass: 2 + 7 + 12 tests, 35 s including the build of
the test binaries).

- **`tests/parity.rs`**: the Rust spectrogram and log-probabilities agree with
  the seeded PyTorch fixture to `< 1e-4`, and the greedy decode matches
  exactly.
- **`tests/extreme_morse_eval.rs`**: 52 cases of text with no language to lean
  on (repeated runs, merge-trap minimal pairs, ladders, random code groups,
  speed / tone / noise / lead-in sweeps), each decoded offline and streaming,
  104 decodes in all. 73 are exact (38 offline, 35 streaming). The other 31
  are known misdecodes held to their measured CER as non-regression baselines:
  mostly dropped spaces between single-character words (`E I S H 5`), all-dah
  speed ambiguity (`TT M M TT`), `ETETET` merges and Farnsworth spacing on
  uniform runs. Mean CER over all 104 decodes is 10.8%.
- **`tests/real_samples_eval.rs`**: besides the CER ceilings above, silence,
  low-level noise, white noise and narrowband CW-filter noise must decode to
  nothing.

## Reproducing

```sh
# Python environment (CPU is enough)
uv venv ml/.venv --python 3.12
uv pip install --python ml/.venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python ml/.venv/bin/python numpy scipy soundfile

# Pure-Rust CLI, needed for the Rust and legacy-decoder columns
cargo build --release

# The whole benchmark (about 5.5 minutes on 8 cores), from the repository root
ml/.venv/bin/python -m ml.benchmark models/smore_cw_v1.bin \
    --seed 20261230 --n-synth 1000 --n-snr-per-point 24 \
    --rust-bin target/release/code-smore \
    --json benchmark_v5c.json --markdown benchmark_v5c.md

# Smoke test of every section in under 10 seconds
ml/.venv/bin/python -m ml.benchmark --fast
```

`--json` holds everything on this page plus per-clip records (reference,
hypothesis, SNR, speed, fist, impairments); `--markdown` writes the tables.
Without `--rust-bin` the Rust and legacy-decoder columns are left out. Timing
fields (`timing`, `decode_ms_*`, `rtf`, `x_realtime`) vary from run to run;
everything else repeats exactly for the same seed, model and library versions.
