# code-smore

[![Crates.io](https://img.shields.io/crates/v/code-smore?color=blue)](https://crates.io/crates/code-smore)
[![Coverage](https://img.shields.io/badge/Coverage-Report-purple)](https://EnigmaCurry.github.io/code-smore/coverage/master/)
[![Web App](https://img.shields.io/badge/Web%20App-Live%20CW%20Receiver-green)](https://EnigmaCurry.github.io/code-smore/app/)

An offline Morse code (CW) decoder, sender, and character-recognition trainer.

![Code-Smore offline WebAssembly CW receiver decoding a two-station QSO](docs/screenshots/web-dark-wide.png)
*Offline WebAssembly CW receiver decoding a two-station QSO (`W1AW` and `K6XYZ`) with the 300–1200 Hz spectrum waterfall, two-lane copy, and decoded dit/dah replay.*

## Why copying real CW is hard

Textbook Morse code has exact 1:3:7 timing (dit, dah, word space) on a steady
carrier in clean audio. Real amateur radio CW almost never looks like that.
Operators send on straight keys, semi-automatic bugs, sideswipers, and paddles,
with individual rhythm, stretched dahs, compressed gaps, and speed drift. Over
the air, the carrier fades (QSB), chirps on key-down, carries broadband key
clicks, overlaps with adjacent stations (QRM), sits inside a narrow DSP filter
passband hump, or arrives acoustically across a room into a phone microphone.
Classical envelope-threshold and FFT-peak decoders break the moment SNR drops
or timing wanders.

`code-smore` replaces threshold heuristics with a **418,574-parameter CRNN-CTC
neural CW decoder** (`819 KiB` of `f16` weights compiled directly into the
binary via `include_bytes!`). Inference is implemented in pure Rust with zero
external ML runtime dependencies. Wrapped in a shared `receiver/` crate, the
exact same offline, on-device engine runs in a **browser (WebAssembly)**, on
**Android**, and in the **terminal (CLI)**—alongside CW sending (`send`) and
instant character recognition practice (`fecr-quiz`).

## Quick Start

- **Browser (no install)**: open
  [EnigmaCurry.github.io/code-smore/app/](https://EnigmaCurry.github.io/code-smore/app/).
  It is a static WebAssembly site with a strict Content Security Policy
  (`default-src 'none'`), decodes 100% on your device, and works offline once
  loaded. To run it locally offline, either run `code-smore serve` from the CLI
  binary (no external runtime required) or download
  `code-smore-v<version>-web.zip` from
  [GitHub Releases](https://github.com/EnigmaCurry/code-smore/releases/latest)
  and run `start.sh` or `start.bat` in it. See [web/README.md](web/README.md).
- **Android**: offline ARM64 receiver (Android 8.0+) with zero network
  permissions, foreground background copy, and Picture-in-Picture. Install it
  with [Obtainium](https://github.com/ImranR98/Obtainium) or from the APK on
  [GitHub Releases](https://github.com/EnigmaCurry/code-smore/releases/latest):
  see [android/README.md#install](android/README.md#install).
- **CLI**: install from [crates.io](https://crates.io/crates/code-smore) or
  [GitHub Releases](https://github.com/EnigmaCurry/code-smore/releases/latest):

```sh
cargo install code-smore

# Launch the built-in offline WebAssembly web app in your browser:
code-smore serve

# Decode a WAV/FLAC recording (in a repo clone, try sample/straight-key-sample.flac):
code-smore receive --file sample/straight-key-sample.flac

# Try the decoder live without a radio using the built-in CW band simulator:
code-smore receive --sim --sound

# Send text as Morse audio:
echo "CQ DE K1ABC" | code-smore send

# Calibrate keyboard latency for the FECR instant character recognition quiz:
code-smore fecr-quiz -B
```

## Architecture

Every surface runs the same Kaiser-sinc resampler and pure-Rust CRNN-CTC model.
The GUI apps layer a shared `receiver/` crate on top for waterfall rendering,
pitch locking before decode, and anti-static display gating (the CLI also
includes standalone `send` and `fecr-quiz` subcommands outside the receive
pipeline):

```text
  Audio Inputs (WAV/FLAC, stdin, ALSA, PipeWire, Mic / USB / System / Tab / Simulated band)
                                      │
                                      ▼
            Anti-aliased Kaiser-sinc Resampler (3200 Hz mono)
                1400 Hz low-pass cutoff, 80 dB stopband
                 ┌────────────────────┴────────────────────┐
                 ▼                                         ▼
           CLI (receive)                         Shared receiver/ Crate
                 │                             ┌───────────┴───────────┐
                 ▼                             ▼                       ▼
        Pure-Rust CRNN-CTC                321-tap FIR             300-1200 Hz
         (418,574 params)                 pitch lock              waterfall &
         + OOV Prosigns                        │                 tonal detector
                 │                             ▼                       │
                 │                    Pure-Rust CRNN-CTC               │
                 │                     + OOV Prosigns                  │
                 ▼                             └───────────┬───────────┘
         Terminal text,                                    ▼
         --morse, --json                        Anti-static copy gating
                                                & per-token time / pitch
                                                   ┌───────┴───────┐
                                                   ▼               ▼
                                              Web (WASM)     Android (JNI)
```

## The Model (`smore_cw_v1`)

### Audio front-end

1. **Anti-aliased resampling**: arbitrary-rate audio is downmixed to mono and
   resampled to **3200 Hz** through a Kaiser-windowed-sinc low-pass filter
   (`1400 Hz` cutoff, `80 dB` stopband attenuation). Filtering before decimation
   prevents high-frequency FM hiss and audio above 1600 Hz from aliasing back
   into the CW passband.
2. **STFT**: uncentered 256-point periodic Hann window (`80 ms` window,
   `48`-sample / `15 ms` hop), taking linear FFT magnitudes across 72 frequency
   bins (`[24, 96)` → **300.0–1187.5 Hz** at **12.5 Hz/bin**).
3. **`noise_q85_log1p` normalization**: across the whole `(T, 72)` window,

   ```text
   floor = max(quantile(mag, 0.85), max(mag) * 1e-3, 1e-5)
   feat  = ln(1 + mag / floor)
   ```

   The `max(mag) * 1e-3` floor cap bounds the peak feature value to
   `ln(1001) ≈ 6.91`. Without it, ultra-clean 40–60 dB clips drive `q85` near
   zero, inflating Hann window sidelobes far outside the training distribution.

### Network architecture

BatchNorm is folded into the convolution weights before export, leaving a flat
feed-forward + recurrent stack with no pooling layers:

| Layer | Operation | Output shape | Folded params |
| --- | --- | --- | ---: |
| `Conv1` | `Conv2d(1 → 24, 3×3, stride=(2,2), pad=1)` + `SiLU` | `[24, T', 36]` (`30 ms`/step) | 240 |
| `Conv2` | `Conv2d(24 → 48, 3×3, stride=(1,2), pad=1)` + `SiLU` | `[48, T', 18]` | 10,416 |
| `Conv3` | `Conv2d(48 → 64, 3×3, stride=(1,2), pad=1)` + `SiLU` | `[64, T', 9]` (8× freq) | 27,712 |
| `Projection` | `Flatten(576) → Linear(128) + LayerNorm + SiLU` | `[T', 128]` | 74,112 |
| `BiGRU` | 2-layer bidirectional GRU (`hidden=96`/dir → `192`) | `[T', 192]` | 297,216 |
| `Head` | `Linear(192 → 46) + LogSoftmax` | `[T', 46]` | 8,878 |
| **Total** | **Folded inference** (418,846 unfolded w/ `BatchNorm2d`) | | **418,574** |

### Vocabulary and prosigns

The CTC head outputs **46 classes**: `<blank>`, space, `A`–`Z`, `0`–`9`,
punctuation (`.` `,` `?` `/` `-`), the prosigns `<BT>` (`=`) and `<AR>` (`+`),
and the proper Roger (`R~`, a dit + long dah `>= 1.0 s` and `>= 8` units + dit).

Four additional out-of-vocabulary prosigns—`<BK>`, `<KN>`, `<SK>`, and
`<AS>`—are recognized post-hoc from the 3200 Hz audio envelope only when keyed
as a single joined character (separately keyed letters remain `BK`, `KN`, `SK`,
`AS`). Confidence-dropped token timestamps are preserved so well-calibrated
low-confidence guesses still resolve cleanly.

### Streaming and gating

- **Sliding-window stitching**: `6.0 s` analysis window with `1.2 s` left and
  right BiGRU guard context, committing exact non-overlapping `3.6 s`
  intervals. Live previews run every `0.4 s` (`--no-preview` disables them).
- **First-character onset fix**: accounts for CTC placing window-initial tokens
  inside the left guard immediately after silence so leading characters are not
  clipped.
- **Quiet-window skip**: skips the neural forward pass when narrowband spectral
  peakedness is below `--min-snr-db` (default `4.0` dB), keeping CPU use near
  zero on an empty band.
- **Confidence gate**: drops CTC tokens whose peak-frame probability falls below
  `--min-confidence` (default `0.35`, tightened to `0.55` for tokens isolated by
  `>= 2.5 s` of silence).
- **Audio-clock idle timeout**: ends a transmission after `--idle-timeout`
  seconds of audio-clock silence (default `3.0` s), independent of `--dot` or
  wall-clock speed.
- **Opt-in `--click-filter`**: applies a per-window tonal-gated `±150 Hz`
  2nd-order Butterworth bandpass before the STFT to suppress broadband key
  clicks. Off by default because it can attenuate room-reverb tails on indirect
  acoustic recordings.

### Binary format and pure-Rust runtime

During export, `BatchNorm2d` running statistics are folded into `Conv2d`
weights and biases (verified `< 1e-5` against PyTorch) and serialized as
IEEE-754 `f16` in a custom little-endian `SMCW` binary (`models/smore_cw_v1.bin`,
**838,831 bytes** / ~819 KiB). The binary is embedded via `include_bytes!` and
unpacked to `f32` in pure Rust at load time.

Inference uses no PyTorch, ONNX Runtime, libtorch, or BLAS: dense and GRU
layers use column-transposed weights for cache-friendly inner loops, while
auto-vectorized `conv2d` row accumulation paired with cached integer-ratio
Kaiser-sinc resampling kernels delivers a 3× speedup with bit-for-bit identical
output. See [ml/FORMAT.md](ml/FORMAT.md) for the exact byte layout and numerical
contract.

## How the Model Was Trained

### Synthetic-first training data

Labeled real-world CW recordings with accurate per-character transcripts across
all speeds, fists, and noise floors are scarce and often encumbered by
copyright or privacy concerns. Instead, `code-smore` trains on an on-the-fly
radio/keying physics simulator (`ml/synth.py`, optionally mixed with real
receiver noise via `--noise-dir`). Every clip has exact character alignment and
controlled exposure to rare keying habits and channel impairments:

- **Speed, pitch, and spacing**: log-uniform **6–45 WPM** (straight keys
  6–28 WPM), **360–1080 Hz** tone, ±6% slow WPM drift within a clip, Farnsworth
  spacing on 14% of non-clean clips `<= 30 WPM`, and clips are never truncated
  mid-character.
- **Four keying fists**: paddle (40%), bug (20%), straight key / SKCC (20%,
  dah/dit ratios up to 4.2 plus absolute dit jitter), and sideswiper / cootie
  (20%, compressed intra-character gaps and soft 6–12 ms edges).
- **Four-tier SNR mix**: 18% ultra-clean (+30 to +60 dB), 12% crisp VHF (+8 to
  +22 dB), 43% good-to-moderate (+8 to +30 dB), and 27% challenging (−5 to
  +8 dB).
- **Radio and acoustic impairments**: AC2K-calibrated off-carrier and broadband
  key-click trains (kept mutually exclusive with reverb/hangover and excluded
  from lead-in silence), QSB fading, QRM interfering carriers, QRN static
  bursts, 50/60 Hz mains hum, carrier drift and keying-onset FM chirp, residual
  key-up BFO bleed, room reverb + causal hangover + microphone low-pass, soft
  clipping, narrow 250–800 Hz CW filter shaping, and two-station mid-clip
  handoffs on 7% of non-clean clips.
- **Anti-hallucination negatives**: 15% of training clips are pure noise or
  silence with empty target `""` (at least 40% shaped as steep 6th-order
  narrowband CW-filter humps modeled after IC-705 250/500 Hz DSP filters).
  Empty targets use a CUDA-safe closed-form `-log P(blank)` CTC loss so narrow
  filter humps do not elicit phantom characters.
- **Text corpus**: 44% natural English prose (~530 common words), 28% amateur
  QSO elements (callsigns, `/P`/`/QRP`, RST, grid squares, prosigns, `R~`), 13%
  callsigns and code groups, 10% random characters/punctuation/`EEEEE`, and 5%
  extreme non-English runs and merge traps.

### Training loop and hardware

Training uses `CTCLoss`, `AdamW` with linear warmup, cosine decay, and gradient
clipping, plus CW-safe `SpecAugment` (1–6 frame time masks and tiny 1–2 bin
frequency masks so narrow CW carriers are not erased). Models were trained in
`bf16` mixed precision on an **NVIDIA RTX PRO 6000 Blackwell (`sm_120`)** inside
a CUDA 12.8+ container (`ml/Dockerfile`), validated on 10 deterministic
synthetic buckets (including `proper-roger` and `pure-noise-fp`) alongside real
FLAC manifests. See [ml/README.md](ml/README.md) to train and export a custom
`smore_cw_v1.bin`.

### Model evolution (`v1` → `v5c`)

- **v1**: initial CRNN-CTC architecture and synthetic pipeline.
- **v2**: `peak * 1e-3` normalization floor cap for high-SNR clips and exact
  non-overlapping streaming commit intervals.
- **v3**: pure-noise negative training, sideswiper/cootie fist modeling, and
  first embedded `f16` binary.
- **v4**: 46th vocabulary class (`R~` proper Roger) and steep narrowband IC-705
  DSP filter-hump negatives.
- **v5 / v5b / v5c (`v5c_best`, shipped)**: AC2K-calibrated click trains,
  lead-in onset and spacing fixes, and separation of reverb/hangover from click
  synthesis.

### Verification and known limits

- **Python ↔ Rust parity**: `tests/parity.rs` verifies spectrogram and
  log-probability agreement to `< 1e-4` and exact greedy-decode match against
  the seeded PyTorch fixture (`ml/fixtures/parity_v1.*`).
- **Zero-hallucination gates**: `tests/real_samples_eval.rs` and `receiver/`
  assert empty output on digital silence, low-amplitude noise, white noise, and
  250 Hz narrowband CW-filter humps (both default and with `--click-filter`).
- **Real IC-7300 recordings (CI-enforced CER ceilings in `--release`)**:
  - `sample/straight-key-sample.flac`: `<= 0.10` (`<= 0.08` with `--click-filter`)
  - `sample/paddle-sample.flac`: `<= 0.10` (`<= 0.08` with `--click-filter`)
  - `sample/paddle-sample-20wpm.flac`: `<= 0.15`
  - `sample/indirect-sample.flac` (speaker-to-mic with room reverb): `<= 0.18`
- **Extreme non-English Morse (`tests/extreme_morse_eval.rs`)**: Tier-1 tests
  require exact `0.000` CER on uniform repeated runs (`EEEE TTTT IIII MMMM`,
  `SSSS HHHH 5555`, `OOOO 0000`, `AAAA NNNN`) and random 5-character code
  groups. Known weaknesses are explicitly tracked as non-regression baselines:
  dropped spaces between single-character words (e.g. `E I S H 5`), all-dah
  speed ambiguity (`TT M M TT`), alternating `ETETET` merges, and Farnsworth
  spacing on uniform single-element runs.

**Measured results** (`python -m ml.benchmark`, seed `20261230`; full tables and
method in [docs/model-benchmarks.md](docs/model-benchmarks.md)):

- **Synthetic holdout**: 1,000 unseen clips from the training distribution
  (840 CW, 160 pure noise). 7.49% whole-clip corpus CER (8.10% streaming),
  16.04% WER, 78.9% of clips exact. The three tiers at +8 dB and above are at
  0.26%–1.09% CER; the "challenging" tier (-5..+8 dB with QSB, QRM, QRN and
  reverb) is at 21%.
- **Train vs. eval loss**: training clips are synthesised on the fly and never
  reused, so there is no stored training set to memorise. On those 1,000
  clips the CTC loss is 0.2108 in eval mode and 0.2162 with the training-time
  `SpecAugment` on.
- **Validation buckets** (`make_val_buckets(seed=0)`, the checkpoint
  criterion): 0.80% mean whole-clip CER (2.75% streaming) over the 9 CW
  buckets, and 0 hallucinated characters on the 12 pure-noise clips (also 0 on
  the holdout's 160).
- **Real IC-7300 recordings** (pure-Rust CLI, default / `--click-filter`):
  straight key 7.21% / 6.31%, paddle 6.43% / 6.43%, paddle 20 WPM
  9.09% / 8.08%, indirect 15.50% / 15.50% CER.
- **SNR sweep**: at 0 dB and above on a clean channel the blind neural decoder
  is at or below 0.8% streaming corpus CER (<= 0.3% whole-clip);
  `--legacy-decoder`, given each clip's exact pitch and speed with default
  `-t 0.3`, is between 33% and 99%.
- **CPU speed**: `receive --file` decodes those recordings at 15.6x real time
  on one core (45.8x with `--no-preview`); one 6 s window is a 30 ms forward
  pass.

## Using `code-smore` Across Surfaces

### Web App

Available at [EnigmaCurry.github.io/code-smore/app/](https://EnigmaCurry.github.io/code-smore/app/)
(details and local build instructions in [web/README.md](web/README.md)):

- **Waterfall**: `300–1200 Hz` at 20 rows/s. Click or tap a trace (or the
  frequency scale) to toggle a 321-tap linear-phase FIR bandpass lock with
  selectable `80`, `120`, or `200 Hz` width, drag the waterfall or frequency
  marker to tune the locked pitch continuously, or use the arrow keys and Escape.
- **Two-lane QSO separation**: stations separated by `> 30 Hz` are placed on
  opposite lanes with pitch tags; callsigns are highlighted in cyan.
- **Touch-to-replay and history**: keeps the last hour of audio in memory while
  open for tap-to-replay, stores the last 500 transmissions in browser storage,
  and lets you bookmark transmissions or save the whole transcript with its
  sound, and export them as WAV files.
- **Audio sources**: microphone or sound adapter (browser AGC/NS/AEC disabled),
  another browser tab or system audio (Chromium desktop), dropped audio files
  (decoded faster than real time), or **Simulated band** (built-in offline CW
  band simulator with live-switchable activity presets — **Quiet QSO** by
  default for clean single-QSO copy, plus multi-signal **Active band**, **Busy /
  QRM**, and **Weak DX** presets for practicing waterfall pitch-lock — a live
  noise-floor toggle, and a radio-safe live audio monitor).
- **Send CW** ([direct link](https://EnigmaCurry.github.io/code-smore/app/#send)
  via `#send`): built-in offline CW sender supporting plain text with joined
  prosigns (`<AR>`, `<BT>`, `<BK>`, `<KN>`, `<SK>`, `<AS>`, `<SOS>`) or raw
  Morse (`.- / ...`), configurable WPM, ARRL/PARIS Farnsworth spacing, and tone
  frequency with click-free 5 ms raised-cosine key shaping, real-time
  send-as-you-type live keyer with type-ahead buffering, opt-in Morse/decoded
  text output, 16 kHz WAV download, and one-click **Open in Receiver** loopback
  into the neural decoder.
- **FECR Quiz** ([direct link](https://EnigmaCurry.github.io/code-smore/app/#quiz)
  via `#quiz`): built-in offline Fast Enough Character Recognition (WA7PGE)
  trainer with personal baseline reaction-latency calibration, character set
  presets, physical keyboard and on-screen touch keypad input, speed/accuracy
  grading with reaction-time standard deviation, per-character performance
  breakdown with clickable character audio replay, and focused practice for
  missed characters.
- **Offline and radio-safe**: strict CSP plus offline service worker. Before
  replaying audio, unmuting the simulated band, sending CW, or starting the
  FECR quiz when a radio sound adapter (such as a Digirig) may be connected,
  the app prompts so playback does not accidentally key a transmitter.

| Light "Ink-on-Paper" theme, tall keying waterfall & selection replay | Custom four-color palette & built-in color picker |
| :---: | :---: |
| ![Light Ink-on-Paper theme with tall keying waterfall and Copy/Play selection popover](docs/screenshots/web-light-tall.png) | ![Settings panel with custom four-color palette and built-in color picker](docs/screenshots/web-themes.png) |

<p align="center">
  <img src="docs/screenshots/web-mobile.png" alt="Mobile portrait view of Code-Smore web app" width="260"><br>
  <em>Mobile portrait layout with spectrum waterfall, two-lane QSO copy, and waveform replay.</em>
</p>

### Android App

Install it with [Obtainium](https://github.com/ImranR98/Obtainium), which also
keeps it up to date, or download the APK from
[GitHub Releases](https://github.com/EnigmaCurry/code-smore/releases/latest):
see [android/README.md#install](android/README.md#install). Full details and
build instructions are in [android/README.md](android/README.md):

- **Offline ARM64 (Android 8.0+)**: zero network permissions; all decoding runs
  locally on the phone via JNI over the shared `receiver/` crate.
- **Background and PiP**: continues receiving as a foreground service with the
  screen off or locked, and switches to a floating Picture-in-Picture window
  over other apps.
- **Audio sources**: phone microphone, USB audio adapter, **System audio** from
  other apps (Android 10+), or **Simulated band** (built-in offline CW band
  simulator with activity presets, a live noise-floor toggle, and safe live audio
  monitoring, requiring no microphone permission).
- **Safe replay routing**: replay audio is routed to headphones or the phone
  speaker and never to a USB audio device, preventing accidental VOX/Digirig
  keying.

### CLI Reference

#### `receive` — decode CW from files, devices, PipeWire, stdin, or simulated band

```sh
# Decode a WAV or FLAC recording (see sample/ for included IC-7300 recordings):
code-smore receive --file sample/straight-key-sample.flac

# Simulate a live amateur CW band offline (defaults to Quiet QSO; omit --sound to decode silently):
code-smore receive --sim --sound

# Run a deterministic 30-second simulated band capture faster than real time:
code-smore receive --sim --sim-preset quiet --sim-seed 42 --sim-duration 30 --json

# Decode live audio from an ALSA device (Linux):
code-smore receive --device hw:0,0

# Decode desktop audio via PipeWire (Linux, requires --features pipewire):
code-smore receive --listen

# Output decoded text as Morse symbols instead of plain text:
code-smore receive --file sample/paddle-sample.flac --morse
```

**Simulated band (`--sim`)**: synthesizes realistic multi-station amateur CW
QSOs (callsigns, RST/POTA/contest exchanges, paddle/bug/straight/sideswiper
fists, QSB fading, VFO drift, and band-shaped noise) with zero external audio
hardware:

- `--sim-preset <quiet|normal|busy|dx>` (default `quiet`): single clean QSO
  with two-lane pitch offset (`quiet` / **Quiet QSO**, default — copies cleanly
  without pitch-lock), or multi-signal presets that place simultaneous QSOs
  across the passband for practicing waterfall pitch-lock: two persistent long
  ragchew QSOs with four stations across lower and upper subbands (`normal` /
  **Active band**), four crowded QSOs (`busy` / **Busy / QRM**), or weaker
  drifting DX (`dx` / **Weak DX**).
- `--sim-seed <U64>`: deterministic PRNG seed for reproducible output (omit for
  a time-derived seed).
- `--sim-duration <SEC>`: finite duration in seconds; runs faster than real
  time unless `--sound` is set (omit for a continuous real-time stream).
- `--sim-no-noise`: disable the simulated receiver noise floor and QRN static
  while keeping CW stations at normal amplitude.
- `--sound`: play the live simulated band through your default speaker or
  headphones while decoding (requires the `audio` feature, enabled by default).

**Reading from stdin**: `--file -` reads an auto-detected RIFF/WAV stream (or
48 kHz mono `s16le` raw PCM) from stdin and ignores `--stdin-*`. Use `--stdin`
when you need explicit raw-PCM options via `--stdin-format
auto|wav|s16le|f32le`, `--stdin-rate <HZ>` (default `48000`), and
`--stdin-channels <N>` (default `1`). Both accept streaming WAV with
unknown-length headers and `LIST`/`JUNK` chunks:

```sh
ffmpeg -v error -i sample/paddle-sample-20wpm.flac -f wav - | \
  code-smore receive --file - --json

cat recording.s16le | code-smore receive --stdin --stdin-format s16le --stdin-rate 48000
```

**Machine-readable NDJSON (`--json`)**: emits one flushed JSON object per line
to stdout (diagnostic audio headers go to stderr), omitting unknown fields:

```json
{"t":3.2,"preview":"HE ","confidence":0.98,"tone_hz":660.5,"snr_db":20.4,"wpm":20,"rst":"599"}
{"t":3.6,"committed":"HE ","now":4.85,"tokens":[["H",0.62],["E",1.34],[" ",1.61]],"confidence":0.98,"tone_hz":660.5,"snr_db":20.4,"wpm":20,"rst":"599"}
{"t":54.5,"end":true,"confidence":0.98,"tone_hz":660.5,"snr_db":20.4,"wpm":20,"rst":"599"}
```

- `tokens` / `now`: each committed token paired with its audio-clock start time
  and the newest audio timestamp (`now - token_time` = age in seconds).
- `tone_hz`: peak carrier frequency (3-point parabolic refinement).
- `snr_db`: 100 Hz narrowband key-down carrier SNR, clamped to `[-10.0, 50.0]` dB.
- `wpm`: keying speed estimated from key-down pulse lengths.
- `rst`: Readability (mean CTC confidence), Strength (`snr_db`), Tone (spectral
  concentration).

**ML decoder tuning flags**:
- `--min-confidence <0.0..1.0>` (default `0.35`; `0.0` disables)
- `--min-snr-db <DB>` (default `4.0`; `<= 0.0` disables quiet-window skip)
- `--idle-timeout <SEC>` (default `3.0`)
- `--no-preview` (disables `0.4 s` preview passes)
- `--click-filter` (opt-in tonal-gated `±150 Hz` bandpass)

**Model override precedence**: `--model <PATH>` → `CODE_SMORE_MODEL` env var →
`./models/smore_cw_v1.bin` → `<user-data-dir>/code-smore/smore_cw_v1.bin`
(`~/.local/share/code-smore/smore_cw_v1.bin` on Linux via `dirs::data_dir()`,
or the platform user data directory on macOS/Windows) → built-in embedded model.

**Legacy decoder**: pass `--legacy-decoder` to use the older FFT threshold
decoder with `-t`/`--threshold <0.0..1.0>` (default `0.3`),
`-W`/`--bandwidth <HZ>` (default `200.0`), `--tone <HZ>` (default `440.0`),
and `--wpm` (default `20`) or `--dot` (default `60` ms, mutually exclusive with
`--wpm`).

#### `send` — encode text to CW audio and/or Morse symbols

```sh
echo "Hello World" | code-smore send                        # sound only
echo "Hello World" | code-smore send --text                 # Morse text only
echo "Hello World" | code-smore send --text --sound         # both (or omit pipe for interactive mode)
echo ".... .."     | code-smore send --morse --wpm 15 --tone 600
```

`--wpm` and `--dot` are mutually exclusive.

#### `fecr-quiz` — Fast Enough Character Recognition quiz

Implements the [WA7PGE instant character recognition](https://wa7pge.com/home/operating_modes/cw/instant_character_recognition)
drill:

```sh
code-smore fecr-quiz -B                         # calibrate visual keyboard baseline (ms)
code-smore fecr-quiz -b 610 -c aeiou            # quiz selected characters against baseline
code-smore fecr-quiz -b 0 -c ET --trials 8 --random
```

Options: `-B`/`--baseline-calibration`, `-b`/`--baseline <MS>` (default `500`),
`-c`/`--characters <SET>` (default `ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890`),
`--trials <N>` (default `26`), `--random` (with replacement instead of shuffle),
and `--text` (display character cheat).

#### `serve` — launch the built-in offline web app

Serves the embedded WebAssembly web app over a self-contained localhost HTTP
server (no external files, Node.js, or Python required) and opens it in your
default browser:

```sh
code-smore serve                         # listen on localhost:8080 (or a free port) and open browser
code-smore serve --port 9000             # listen on an exact port (0 picks any free port)
code-smore serve --no-open               # print the URL on stdout without opening a browser
code-smore serve --bind 0.0.0.0 --no-open
```

Options:
- `-p`, `--port <PORT>`: TCP port to listen on. When omitted, tries `8080` and
  automatically falls back to any free port if `8080` is in use. Passing an
  explicit non-zero port fails if it is already occupied; `--port 0` always
  picks a free OS-assigned port.
- `--bind <ADDR>` (default `127.0.0.1`): IP address to bind to. The default
  loopback address prints `http://localhost:<port>/`, which browsers treat as a
  secure context for microphone capture, AudioWorklet, and Service Workers.
- `--no-open`: suppress automatically opening the URL in the default browser.

#### Utilities and shell completions

- `code-smore test-sound`: plays a 20 WPM test transmission to verify audio output.
- `code-smore list-devices`: lists available system sound devices.
- `code-smore credits`: prints dependency license notices.
- `code-smore completions <bash|zsh|fish>`: generates shell tab completions:

```sh
# Bash (~/.bashrc):
source <(code-smore completions bash)
alias h=code-smore
complete -F _code-smore -o bashdefault -o default h

# Zsh (~/.zshrc):
autoload -U compinit; compinit; source <(code-smore completions zsh)

# Fish (~/.config/fish/config.fish):
code-smore completions fish | source
```

## Install, Build, and Development

- **Prebuilt binaries**: download `Linux-x86_64` or `Windows-x86_64` archives
  from [GitHub Releases](https://github.com/EnigmaCurry/code-smore/releases/latest).
- **Web app, offline**: download `code-smore-v<version>-web.zip` from
  [GitHub Releases](https://github.com/EnigmaCurry/code-smore/releases/latest),
  unpack it, and run `./start.sh` (Linux, macOS) or `start.bat` (Windows): it
  serves the app on localhost with Python 3 or Node.js. See
  [web/README.md](web/README.md#build).
- **Android**: add `https://github.com/EnigmaCurry/code-smore` to
  [Obtainium](https://github.com/ImranR98/Obtainium), or download
  `code-smore-v<version>-android-arm64.apk` from
  [GitHub Releases](https://github.com/EnigmaCurry/code-smore/releases/latest).
  See [android/README.md#install](android/README.md#install).
- **From crates.io / Cargo**: `default = ["audio", "serve"]` enables sound
  playback, `list-devices`, and the embedded web app server (`serve`), while
  file/stdin and Linux ALSA receive are always built in. PipeWire support is
  **opt-in** on Linux and is only required for `receive --listen`:

```sh
# Linux build dependencies (Debian/Ubuntu):
sudo apt install build-essential pkg-config libasound2-dev
cargo install code-smore

# Optional Linux PipeWire support (needed only for `receive --listen`):
sudo apt install libpipewire-0.3-dev libclang-dev
cargo install code-smore --features pipewire
```

- **Nix flake**: `flake.nix` provides package and dev-shell targets for
  `x86_64-linux`, `aarch64-linux`, `x86_64-darwin`, and `aarch64-darwin`
  (`nix run` / `nix develop`).

### Further documentation

- [web/README.md](web/README.md) — WebAssembly browser receiver
- [android/README.md](android/README.md) — Android receiver app
- [ml/README.md](ml/README.md) — Python training, evaluation, and Docker Blackwell setup
- [docs/model-benchmarks.md](docs/model-benchmarks.md) — Measured accuracy, loss, and speed of `smore_cw_v1` on synthetic and real audio
- [ml/FORMAT.md](ml/FORMAT.md) — `smore_cw_v1.bin` binary layout and numerical contract
- [sample/](sample/) — Real IC-7300 CW recordings used in evaluation
- [DEVELOPMENT.md](DEVELOPMENT.md) — Local development workflow, `just` recipes, and releases
- [LICENSE.txt](LICENSE.txt) — MIT License
