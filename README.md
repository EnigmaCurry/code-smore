# code-smore

[![Crates.io](https://img.shields.io/crates/v/code-smore?color=blue
)](https://crates.io/crates/code-smore)
[![Coverage](https://img.shields.io/badge/Coverage-Report-purple)](https://EnigmaCurry.github.io/code-smore/coverage/master/)

This is a morse code utility and practice tool.

## Install

[Download the latest release for your platform.](https://github.com/EnigmaCurry/code-smore/releases/latest)

## Build

If you do not wish to install the precompiled version (or none is available for your platform), you may build it yourself via cargo ([crates.io/crates/code-smore](https://crates.io/crates/code-smore)):

```
## Make sure to install rust and cargo dependencies:
## See https://rustup.rs/

## (Linux only:) Install the build dependencies:
# sudo apt install build-essential libasound2-dev libudev-dev

## Download and Build code-smore source code, with the default features (ALSA only):
cargo install code-smore

## Or build it with optional features enabled, e.g., pipewire support added:
# sudo apt install pkg-config libpipewire-0.3-dev libclang-dev
cargo install code-smore --features pipewire
```

Note: pipewire libraries are only required for the `receive --listen`
option, otherwise ALSA is used for everything else.

## Android app

There is a receiver for Android phones, with a waterfall and live copy, in
[android/](android/README.md).

## Web app

[The same receiver runs in a browser](https://EnigmaCurry.github.io/code-smore/app/),
all of it on your own device: see [web/](web/README.md).

## Usage

`code-smore` is a CLI program to run in your terminal (command window):

```
$ code-smore
Usage: code-smore [OPTIONS] [COMMAND]

Commands:
  fecr-quiz     Start the Fast Enough Character Recognition quiz
  test-sound    Test that sound is working
  list-devices  List all system sound devices
  send          Send text from stdin as morse code
  receive       Receive morse code from desktop audio monitor, a specific audio device, or an audio file.
  credits       Prints license information for all dependencies
  help          Print this message or the help of the given subcommand(s)

Options:
      --dot <DOT_DURATION>  Sets the dot duration in milliseconds [default: 60]
      --wpm <WPM>           Sets the speed in words per minute [default: 20]
      --tone <TONE_FREQ>    Sets the tone frequency in Hz [default: 440.0]
      --text                Output text rather than sound
      --sound               Output sound in addition to the --text option
      --device <DEVICE>     Choose an explicit sound device instead of the system default
      --model <PATH>        Override the built-in ML CW decoder with an explicit smore_cw_v1.bin CRNN-CTC model. Also respects the CODE_SMORE_MODEL env var, then ./models/smore_cw_v1.bin and ~/.local/share/code-smore/smore_cw_v1.bin; the built-in decoder is used when none is given
      --legacy-decoder      Use the legacy FFT threshold decoder instead of the built-in ML CW decoder
  -h, --help                Print help
  -V, --version             Print version

```

Note that `--dot` and `--wpm` are mutually exclusive, you may only set
one or the other.

## Test sound

To test that your sound device is working, run this command:

```
$ code-smore test-sound
```

You should hear an example 42s transmission at 20 WPM.

## Fast Enough Character Recognition quiz

Read the blog article introduction by [WA7PGE](https://wa7pge.com/home/operating_modes/cw/instant_character_recognition).

The FECR quiz will examine your skills at recognizing single
characters from the given character set (the alphanumeric set is used
by default if not provided).

Before you begin the quiz you may want to evaluate your baseline keyboard
skills.  The fecr-quiz provides an option to measure your keyboard reaction 
time from visual stimuli:

```
$ code-smore fecr-quiz -B
Your calibrated baseline score is: 610
Provide this score as your baseline to the FECR quiz
```

Run the FECR quiz by providing the set of characters you want to quiz
(e.g., `aeiou`.) and your personal baseline calibration value (e.g.,
`610`):
```
$ code-smore fecr-quiz -b 610 -c aeiou
```
If you choose not to provide a personal baseline value, the default of 500 milliseconds will be used.

Another technique for evaluating your baseline reaction time is to use
a simplified fecr-quiz which finds your reaction time to the simplest Morse code 
letters, E and T.

```
$ code-smore fecr-quiz -b 0 -c ET --trials 8 --random
```

The quiz supports these optional named arguments:

```
  -c, --characters <characters>  Character set to shuffle/randomize for the quiz [default: ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890]
  -b, --baseline <baseline>      The baseline keyboard input latency in milliseconds [default: 500]
      --random    True randomization of characters (not just shuffled)
      --trials <trials>          [default: 26]
      --text                     Output text (cheat)
```

## Send morse code from text stdin

You can send text to have it encoded into morse code:

To encode plain text and play back morse code as sound:

```
$ echo "Hello World" | code-smore send
```

To encode plain text to morse code text (no sound):

```
$ echo "Hello World" | code-smore send --text
.... . .-.. .-.. --- / .-- --- .-. .-.. -..
```

To encode plain text and output morse code text and sound:

```
$ echo "Hello World" | code-smore send --text --sound
```

To send plain text interactively and output morse code and sound:

```
$ code-smore send --text --sound
## Type some text and it will be output as morse code.
## You may also pipe text to this same command.
## Press Enter after each line.
## When done, press Ctrl-D to exit.
Hello World
```

Encode text and playback as separate steps in a pipeline, playback at 10WPM:

```
## --morse expects text to already be morse encoded:
$ echo "Hello World" | code-smore send --text | code-smore send --morse --wpm 10
```

## Receive morse code from sound

code-smore ships with a built-in pure-Rust ML CW decoder (a CRNN-CTC
model trained on Blackwell GPUs and embedded directly in the binary).
It decodes CW **out of the box with no external model files or flags**:
auto-WPM, auto tone detection across 300–1187.5 Hz, and auto
signal-to-noise handling, from a FLAC/WAV file or live audio:

```
## Decode a FLAC or WAV recording (no flags needed):
code-smore receive --file sample/straight-key-sample.flac

## Decode live audio from a specific device (ALSA):
code-smore receive --device hw:0,0

## Decode live audio from your pipewire monitor:
code-smore receive --listen
```

The built-in decoder's 46-class vocabulary recognises `A`–`Z`, `0`–`9`,
punctuation (`.` `,` `?` `/` `-`), the prosigns `<BT>` (`=`) and `<AR>`
(`+`), and the Brass Knuckle Gang proper Roger (`R~`, the long-dah `R`).

The prosigns `<SK>`, `<KN>`, `<BK>` and `<AS>` are recognised by their timing:
keyed as one character they are written `<BK>`, keyed as two letters `BK`.

`--model PATH` or the `CODE_SMORE_MODEL` env var overrides the built-in
model with a custom `smore_cw_v1.bin` (see [ml/README.md](ml/README.md)
for training your own), and `--legacy-decoder` opts into the old FFT
threshold decoder.

> **Note:** `receive --listen` is supported on Linux pipewire-enabled
> systems only (an optional compile-time feature enabled by default for
> Linux builds). `receive --device` uses ALSA on Linux, and
> `receive --file` works on every platform.

You can test the decoder by running `code-smore send` in another
terminal and watch it copy you, or by decoding one of the included
[sample recordings](sample/).

### Machine-readable JSON output (`receive --json`)

A `committed` event has in `tokens` each character (or prosign) with the time
its keying started, and in `now` the time of the newest audio: a character was
heard `now` minus its time ago.

`receive --json` emits one compact JSON object per line (NDJSON) to
stdout, flushed immediately.  Each event carries the audio-clock time
`t` (seconds), the decoded text (`preview` or `committed`), and — when
available — the RST signal report plus its estimators:

```
$ code-smore receive --file sample/paddle-sample-20wpm.flac --json
{"t":6.0,"preview":"HE ","confidence":0.98,"tone_hz":660.5,"snr_db":81.9,"wpm":20,"rst":"599"}
{"t":7.2,"committed":"HE ","now":8.45,"tokens":[["H",0.62],["E",1.34],[" ",1.61]],"confidence":0.98,"tone_hz":660.5,"snr_db":81.9,"wpm":20,"rst":"599"}
...
{"t":54.5,"end":true,"confidence":0.98,"tone_hz":660.5,"snr_db":81.9,"wpm":20,"rst":"599"}
```

* `tone_hz` — peak carrier frequency in Hz (refined with 3-point
  parabolic interpolation).
* `snr_db` — narrowband carrier SNR in dB.
* `wpm` — keying speed estimated from key-down pulse durations.
* `rst` — three-character RST report: `R` (readability) from mean CTC
  confidence, `S` (strength) from `snr_db`, `T` (tone) from spectral
  concentration.

Fields are omitted cleanly when not yet known (no `null` clutter), and
`Sample rate:`/`Channels:`/`Duration:` are logged to stderr (not stdout)
so the NDJSON stream stays 100% clean.

### Reading audio from standard input

Both `receive --stdin` and `receive --file -` stream audio from stdin
(a RIFF/WAV stream, or raw PCM):

```
## Pipe a WAV stream (unknown-length RIFF header) into the decoder:
ffmpeg -v error -i sample/paddle-sample-20wpm.flac -f wav - | \
  code-smore receive --file - --json

## Raw 16-bit little-endian PCM at 48 kHz, mono:
cat recording.s16le | code-smore receive --stdin --stdin-format s16le --stdin-rate 48000

## Raw 32-bit float PCM:
cat recording.f32le | code-smore receive --stdin --stdin-format f32le
```

`--stdin-format` accepts `auto` (default), `wav`, `s16le`, or `f32le`;
`--stdin-rate` (default `48000`) and `--stdin-channels` (default `1`)
describe raw PCM.  The streaming WAV reader handles unknown-length
(`0xFFFFFFFF` / `0`) RIFF/data chunks, skips `LIST`/`JUNK` chunks, and
downmixes 8/16/24/32-bit integer or 32-bit float audio to mono.

### Tuning the ML decoder

* `--min-confidence <0.0..1.0>` (default `0.35`) drops CTC tokens below
  that peak-frame probability; `0.0` disables the gate.
* `--min-snr-db <DB>` (default `4.0`) skips the neural forward pass when
  the band's spectral peakedness is below that threshold — near-zero CPU
  on an empty band; `<= 0.0` disables the skip.
* `--idle-timeout <SEC>` (default `3.0`) is the audio-clock silence after
  which a transmission is considered ended (independent of `--dot`).
* `--no-preview` skips the intermediate 0.4 s preview forward passes,
  reducing CPU when live previews are not needed.
* `--click-filter` applies a per-window tonal-gated ±150 Hz carrier
  bandpass before the spectrogram, suppressing broadband key clicks on
  direct/clicky signals (off by default).

## Enable optional features

This crate offers the following optional Cargo feature flags:

 * `audio` (enabled by default on all platforms) this allows playing
   morse code audio to your sound device.
 * `pipewire` (enabled by default on Linux only) this allows receiving
   morse code audio from pipewire (can listen to any device or
   program).

If you are compiling code-smore yourself, you can add only the feature
flags you want:

```
just build --no-default-features --features audio,pipewire
```

## Tab completion

code-smore has optional tab completion support. Put this in your
`~/.bashrc` (assuming you use Bash):

```
### Bash completion for code-smore (Put this in ~/.bashrc)
source <(code-smore completions bash)
```

If you don't like to type out the full name `code-smore`, you can make
a shorter alias (`h`), as well as enable tab completion for the alias
(`h`):

```
### Alias code-smore as h (Put this in ~/.bashrc):
alias h=code-smore
complete -F _code-smore -o bashdefault -o default h
```

Completion for Zsh and/or Fish has also been implemented, but the
author has not tested this:

```
### Zsh completion for code-smore (Put this in ~/.zshrc):
autoload -U compinit; compinit; source <(code-smore completions zsh)

### Fish completion for code-smore (Put this in ~/.config/fish/config.fish):
code-smore completions fish | source
```


## Development

See [DEVELOPMENT.md](DEVELOPMENT.md)
