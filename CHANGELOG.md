# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.4.0] - 2026-12-29

### Added

- Simulated band mode across Web, Android, and CLI, powered by a shared
  pure-Rust streaming CW band simulator (`code_smore::sim` / `BandSim`):
  - Stateful multi-turn QSO operators (`CQ`, replies, `RST`/name/`QTH`/rig/`73`
    exchanges, joined prosigns `<BK>`, `<KN>`, `<SK>`, four fist styles,
    two-lane caller pitch offsets, disjoint multi-slot frequency windows, QSB
    fading, shaped CW receiver noise floor, QRN static, and click-free 20 ms
    raised-cosine preset crossfades).
  - Four live presets: `Quiet QSO` (`quiet`, default single-QSO mode that
    copies cleanly without pitch-lock), `Active band` (`normal`),
    `Busy / QRM` (`busy`), and `Weak DX` (`dx`).
  - Web app (`Simulated band` source): runs offline without
    `navigator.mediaDevices` or microphone permission, shares the single
    WebAssembly instance, and includes inline preset selection and a
    replay-ducked live audio monitor gated by Digirig / radio-adapter safety
    checks.
  - Android app (`Simulated band` source): runs offline with zero runtime
    permissions (`mediaPlayback` foreground service type for `targetSdk = 36`,
    no network permission), inline preset pills and mute button, and
    `SafeAudioTrack` non-USB speaker/headphone live monitoring.
  - CLI (`code-smore receive --sim`): `--sim-preset <quiet|normal|busy|dx>`,
    `--sim-seed`, `--sim-duration`, and `--sound` (`rodio` live audio monitor
    paced by sink backpressure, plus clean silent exit on broken pipes).
- `code-smore serve`: self-contained localhost static HTTP server hosting the
  embedded WebAssembly web app (stamped with the binary's release version in
  `index.html` and `sw.js`), binding `127.0.0.1:8080` by default with automatic
  free-port fallback and auto-opening the default browser (`--port`, `--bind`,
  `--no-open`). Embedded into GitHub Release binaries,
  `cargo install code-smore` crates.io packages, and local / `nix develop` WASM
  builds (falling back cleanly when `wasm32-unknown-unknown` or `lld` is
  unavailable).
- Headless README screenshots (`just screenshots`): zero-npm-dependency Firefox
  WebDriver BiDi screenshot generator (`web/screenshots.mjs`) producing
  deterministic 2× PNGs in `docs/screenshots/`, embedded in `README.md` and
  `web/README.md`.

### Changed

- Web app: History sidebar tabs are now ordered `Bookmarks`, `Transcripts`,
  `All` with `Bookmarks` selected by default.
- `Cargo.toml` switched to an explicit `include` list so crates.io packages
  bundle `web/site/` and `code_smore.wasm` for `code-smore serve` while
  excluding `docs/`, `tests/`, `android/`, `ml/`, `receiver/`, and `sample/`;
  `flake.nix` `devShell` adds `lld` and `nodejs`.

### Fixed

- Fixed Nix `stdenv.isLinux` / `stdenv.isDarwin` deprecation warnings in
  `flake.nix` and Cargo's `redundant_homepage` manifest warning in `Cargo.toml`.

### Full Changelog

https://github.com/EnigmaCurry/code-smore/compare/v0.3.1...v0.4.0

## [0.3.1] - 2026-12-29

### Added

- Web app: selectable log words across live copy, History, opened recordings
  and saved transcripts (by drag, multi-click / Shift+click or keyboard), with
  a floating Copy / Play popover to copy the selected text or play just that
  audio slice.
- Web app: offline release zip (`code-smore-v<version>-web.zip`, built with
  `just web-zip`), bundling the static site with `serve.mjs` and `serve.py`
  localhost servers and `start.sh` / `start.bat` launchers that open the
  browser; opening the page over `file://` explains how to start it.
- Web app: four-color dark and light themes (`Surface`, `Copy`, `Callsigns`,
  `2nd station`) with a Dark/Light toggle, ink-on-paper waterfall rendering on
  a light page, mode-aware random color harmony, and migration of prior
  two-color selections.
- Web app: save the whole live transcript with its audio to History to read,
  play in full or word by word, copy, and export as a WAV file; each
  transmission now has its own bookmark button in place.
- Web app: peak-normalized amplitude waveform view in the bottom player clip
  (now the default), with a `Show decoded player clips (dits and dahs)`
  setting to show dits and dahs instead.
- Web app: cancel opening and decoding a recording while in progress,
  restoring the previous state while keeping any bookmarks made so far.

### Changed

- Web app: clicking a word in an opened recording or saved transcript slices a
  standalone single-word clip while keeping the replay waterfall aligned to
  where that word sits in the recording.
- Web app: the waterfall always shows unfinalized letters; the unfinalized
  letters setting now applies only to live copy and defaults to off.
- Web app: a minimized waterfall comes back via a compact view-icon button
  beside the sound source (icon-only on narrow screens, with focus preserved)
  rather than a separate bar below it.
- Updated `Cargo.toml` and `flake.nix` metadata for crates.io (`description`,
  `keywords`, `categories`, and `exclude` adding `android/` and `receiver/`).

### Fixed

- Web app: the replay waterfall now tracks what is currently playing anywhere
  in an opened recording instead of staying at the end of the recording.
- Web app: `serve.mjs` now stays within its served directory and chooses a
  free port when 8080 is taken.

### Full Changelog

https://github.com/EnigmaCurry/code-smore/compare/v0.3.0...v0.3.1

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
