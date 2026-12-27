# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `receive` recognises the prosigns `<SK>`, `<KN>`, `<BK>` and `<AS>` by their
  timing, apart from the same letters keyed separately.
- `receive --json`: the time of each character (`tokens`, `now`).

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
