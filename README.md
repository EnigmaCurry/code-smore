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

## Install optional rigctl dependencies:
# sudo apt install libhamlib-utils
```

Note: pipewire libraries are only required for the `receive --listen`
option, otherwise ALSA is used for everything else.

## Usage

`code-smore` is a CLI program to run in your terminal (command window):

```
$ code-smore
Usage: code-smore [OPTIONS] [COMMAND]

Commands:
  fecr-quiz           Start the Fast Enough Character Recognition quiz
  test-sound          Test that sound is working
  list-sound-devices  List all system sound devices
  send                Send text from stdin as morse code
  receive             Receive morse code from desktop audio monitor, a specific audio device, an audio file, or GPIO.
  credits             Prints license information for all dependencies
  help                Print this message or the help of the given subcommand(s)

Options:
      --dot <DOT_DURATION>     Sets the dot duration in milliseconds [default: 60]
      --wpm <WPM>              Sets the speed in words per minute [default: 20]
      --tone <TONE_FREQ>       Sets the tone frequency in Hz [default: 440.0]
      --text                   Output text rather than sound
      --sound                  Output sound in addition to the --text option
      --sound-device <DEVICE>  Choose an explicit sound device instead of the system default
      --rts <PORT>             Assert RTS on this serial port while playing sound (e.g. /dev/ttyUSB0)
      --rigctl <DEVICE>        Control radio PTT via Hamlib rigctl device (e.g. /dev/ttyACM0)
      --rigctl-model <ID>      Hamlib rig model ID (e.g. 3085 for IC-705, see `rigctl -l`)
      --gpio <pin-number>      Use GPIO instead of the sound device (select GPIO pin number)
  -h, --help                   Print help
  -V, --version                Print version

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

You may want to control your ham rig via [digirig
mobile](https://digirig.net/) at the same time morse code is playing.
That's what `--rts` is for:

```
code-smore send --rts /dev/ttyUSB0
```

To encode plain text and send it as morse code to GPIO pin 4 (no sound):

```
code-smore send --gpio 4 --wpm 15
```

> **Note:** This will set the the pin high when activated, and low
> when idle. If your radio's key input is a simple switch you cannot
> use this pin directly, you will need to use a transistor to complete
> the circuit and control it with the pin.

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

## Send and receive morse code via radio

If you have a radio with a USB port that provides sound and rig
control (PTT), or if you have an external sound card like the
[digirig](https://digirig.net/product/digirig-mobile/) to interface
with any other radio, you can use code-smore as a morse code
transceiver to send and receive CW communication over the airwaves.

For example:

```
code-smore transceive \
  --device hw:0,0 \
  --tone 500 \
  --ptt-rts /dev/ttyACM0 \
  --cw-rts /dev/ttyACM1
```

`transceive` decodes received audio with the same built-in ML CW decoder
used by `receive` (no flags required); `--model` / `CODE_SMORE_MODEL`
override it and `--legacy-decoder` opts into the FFT threshold decoder.

The `transceive` command requires the following information:

 * The sound card to use. Find your device by running `arecord -l`.
   The format you need to specify is the prefix `hw:` + CARD + `,` +
   DEVICE. (e.g., `--device hw:0,0`).
 * One of the options for controlling the radio transmitter:
   `--ptt-rts` or `--rigctl PORT --rigctl-model MODEL`.
 * For transmitting mourse code AUDIO over FM, no other option is
   required. To transmit CW, you need to provide a mechanism that keys
   your radio: `--cw-rts PORT`.

In the previous example, the exact arguments used to connect to an
IC-705 are shown. In the radio settings, you can set the following
options to setup the two serial devices `/dev/ttyACM0` and
`/dev/ttyACM1` that are exposed by the USB connection:

 * On the IC-705,
 * Press the `Menu` button.
 * Press `Set`.
 * Press `Connectors`.
 * Press `USB SEND/Keyring`.
 * Press `USB Send`, choose `USB (A) RTS` to setup the RTS line of
   `/dev/ttyACM0` to be the PTT function that triggers the radio
   transmitter.
 * Press `USB Keying (CW)`, choose `USB (B) RTS` to setup the RTS line
   of `/dev/ttyACM1` to be the CW key toggle of the radio.
 * Plug in the USB, tune your radio, check your antenna, and make sure
   you are in `CW` mode.

## Receive morse code from GPIO

> **Note:** The 'gpio' crate feature is enabled by default, but it
> requires special hardware normally only found in embedded systems
> (e.g., Raspberry Pi).

code-smore can also receive morse code directly from GPIO. This is
more reliable than decoding from audio because the signal is digital.

```
# This example receives morse signal on GPIO pin #17
code-smore receive --gpio 17
```

> **Note:** The receiving pin is normally high for idle, and low for
> activation. This is the opposite voltage logic of the output pin. To
> read the key input, you will need to use a pull-up resistor on the
> GPIO pin (this could also be done in software if the device has a
> pull-up resistor builtin, but this is not implemented yet.)

## Enable optional features

This crate offers the following optional Cargo feature flags:

 * `audio` (enabled by default on all platforms) this allows playing
   morse code audio to your sound device.
 * `pipewire` (enabled by default on Linux only) this allows receiving
   morse code audio from pipewire (can listen to any device or
   program).
 * `gpio` (enabled by default on Linux only) this allows receiving
   morse code signal from a GPIO logic pin (e.g., on Raspberry Pi)

If you are compiling code-smore yourself, you can add only the feature
flags you want:

```
just build --no-default-features --features audio,gpio,pipewire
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
