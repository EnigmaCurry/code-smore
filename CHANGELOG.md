# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.0] - 2026-12-29

### Added

- Web app: the CW receiver in a browser, as a static site that works offline
  ([EnigmaCurry.github.io/code-smore/app/](https://EnigmaCurry.github.io/code-smore/app/)),
  built to WASM from the `receiver/` crate that the Android app shares.
  - Waterfall, wide or tall, zoomable and minimizable, with the copied letters
    and the dits and dahs of their keying beside the trace.
  - Pitch lock with a selectable bandwidth.
  - Open an audio file, play it, pause it and scrub through it, with its dits
    and dahs lit as they are heard.
  - Two-color theme with its own color picker.
  - History and bookmarks, with a bulk clear.
  - A setting to show or hide unfinalized copy.
  - Automatic detection of a new version through the service worker, loaded
    with the next reload.
- Android app (`android/`): an offline ARM64 CW receiver for Android 8.0+ with
  no network permission.
  - Waterfall, pitch lock, touch-to-replay, bookmarks and history.
  - The two stations of a QSO in two lanes, separated by pitch.
  - System audio as a source, to copy what other apps play (Android 10+).
  - Foreground service that goes on copying in the background, with the screen
    off or the phone locked.
  - Picture-in-Picture: the live copy in a small window over other apps.
  - Signed release APKs on GitHub Releases, installable and updatable with
    Obtainium (see [android/README.md](android/README.md#install)).
- `receive` recognises the out-of-vocabulary prosigns `<SK>`, `<KN>`, `<BK>`
  and `<AS>` by their keying timing, apart from the same letters keyed
  separately, and keeps them even on confidence-dropped tokens.
- `receive --json`: the time of each character (`tokens`, `now`).
- `receive --click-filter`: an opt-in tonal-gated ±150 Hz carrier bandpass
  that suppresses broadband key clicks.
- Extreme non-English Morse evaluation suite (repeated characters, minimal
  pairs, dit/dah ladders, random code groups).
- Native Windows `x86_64-pc-windows-msvc` release builds and CI checks.

### Changed

- Embedded `v5c_best` ML model, re-trained with AC2K-calibrated broadband key
  clicks, lead-in onset and spacing improvements, reverb/hangover separation,
  and SKCC/sideswiper, Farnsworth and two-station coverage.
- 3× faster pure-Rust inference with bit-for-bit identical output.
- `README.md` rewritten from first principles, with the ML model architecture
  and a training guide.
- Dependency cleanup and security bumps: `bytes` 1.12.2, `rand` 0.8.8,
  `tabled` 0.22; dropped the unused `term_size` and build-dependencies.

### Fixed

- `receive` keeps the first character of a transmission that follows several
  seconds of silence.
- `receive` keeps the first character when the band noise is louder than the
  gaps in the keying.
- The receiver no longer loses the trailing characters when it stops just as a
  window is committed.
- `build_license`: a failure no longer empties `licenses.txt`.

### Full Changelog

https://github.com/EnigmaCurry/code-smore/compare/v0.2.0...v0.3.0

## [0.2.0] - 2026-12-26

### Added

- Built-in pure-Rust CRNN-CTC ML CW decoder: an embedded 838 KB FP16 46-class
  model with zero ML runtime dependencies, auto-WPM (6–45), auto-tone
  (300–1187.5 Hz), and auto-SNR.
- Brass Knuckle Gang proper Roger (`R~`) recognition.
- Native FLAC + multi-format WAV decoding, plus streaming `0xFFFFFFFF` WAV and
  raw `s16le`/`f32le` stdin (`--file -` / `--stdin`).
- Live-streaming `receive -f` stdout.
- NDJSON `receive --json` events with RST signal reports (`rst`, `snr_db`,
  `tone_hz`, `wpm`, `confidence`).
- CTC `--min-confidence` + narrowband `--min-snr-db` quiet-window skip +
  `--no-preview` + audio-clock `--idle-timeout`.
- Open PyTorch synthetic training pipeline (`ml/`).
- Nix flake (`flake.nix`).

### Fixed

- Exact 1:3:7 ITU TX Morse timing (including `/` and 3+ space word separators)
  and 5 ms raised-cosine key shaping.
- Negotiated ALSA sample rate.
- PipeWire RT-callback safety.
- Whitespace regexes.
- Streaming CTC character-before-space bug.

### Breaking Changes

- Removed radio keying (`--cw-rts`, `--ptt-rts`, `--rigctl`, `--rigctl-model`,
  `--gpio`, the `transceive` subcommand, `serialport`, `rppal`, and the `gpio`
  feature); local `send` (audio/text) and `fecr-quiz` remain intact.

### Full Changelog

https://github.com/EnigmaCurry/code-smore/compare/v0.1.34...v0.2.0
