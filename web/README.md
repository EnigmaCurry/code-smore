# Code-Smore for the web

Live CW copy in a browser, with code-smore's own decoder as WebAssembly. It is a
static site: everything is decoded on your own device, and the page is not even
allowed to send anything anywhere. Once opened, it also works without a network.

![Code-Smore offline WebAssembly CW receiver decoding a two-station QSO](../docs/screenshots/web-dark-wide.png)

| Light "Ink-on-Paper" theme, tall keying waterfall & selection replay | Custom four-color palette & built-in color picker |
| :---: | :---: |
| ![Light Ink-on-Paper theme with tall keying waterfall and Copy/Play selection popover](../docs/screenshots/web-light-tall.png) | ![Settings panel with custom four-color palette and built-in color picker](../docs/screenshots/web-themes.png) |

<p align="center">
  <img src="../docs/screenshots/web-mobile.png" alt="Mobile portrait view of Code-Smore web app" width="260"><br>
  <em>Mobile portrait layout with spectrum waterfall, two-lane QSO copy, and waveform replay.</em>
</p>

It does what the [Android app](../android/README.md) does:

- **Waterfall**: 300 to 1200 Hz. In the wide one, tap or click a signal (or the
  frequency scale) to lock the decoder on to it, drag the waterfall or frequency
  marker to tune the locked pitch, and tap or click again to let go; or use the
  arrow keys and Escape.
- **Letters on the waterfall**: each character is written beside its signal, with a line
  along its keying. The waterfall is darker behind them. A setting hides them, and it is as bright as it can be.
- **Tall, wide, or off**: at first the waterfall is a tall one beside the copy, with only the signal that is copied and more of
  its past. One button on the left of the source bar cycles it between tall, wide, and off without moving. The tall one has each
  dit and dah as long as it was keyed: gray when just heard, and in color when it is of a letter. Those that stay gray
  were not copied. Tap a letter to hear its word. Drag its side to zoom in, up to twice as wide and as fast;
  double-click there for the usual size.
- **Of a recording too**: it goes fast while a recording is read, and then shows what is played, wherever that is. The same for a saved transcript.
- **Either way up**: the newest is at the bottom, so that words read downwards; a setting puts it on top.
- **Live telemetry**: speed, SNR, estimated RST and the decoder's confidence.
- **Live copy**: callsigns in a color of their own.
- **Unfinalized letters**: on the waterfall, a character is dim about a second after it was heard, because it
  may still change, and bright a few seconds later, when it is final. A setting shows those that are dim in the live copy too.
- **Two lanes**: two stations that take turns at different pitches, told apart.
- **Colors**: Dark and Light modes in the settings (in Light, the waterfall is ink on paper: louder is darker). Random
  makes a harmonious palette for the mode. "Choose colors" opens the page's own picker (`picker.js`), the same in every
  browser, for four colors — surface, copy, callsigns and 2nd station — and the rest of the page and the waterfall are
  made to go with them (`theme.js`), kept readable. Reset brings back the usual ones.
- **Touch to replay**: tap a word to hear it as it was received. The last hour of
  sound is there while the page is open. The player shows the waveform of it; a setting shows the decoded dits and dahs
  instead, as long as they were keyed and with their letters, each lit as it is heard. The gray ones are of no letter
  that was copied.
- **Bookmarks**: each transmission has a button that keeps it with its sound, and it can be saved as a WAV file.
  Under History, with the text of the last 500 others. All of it is in the browser's own
  storage, and is gone when that is cleared. The bin above the history deletes it all at once, and the
  bookmarks and transcripts only if you say so.
- **Transcripts**: the button above the live copy saves all that is there, with the sound from its beginning to its end,
  pauses too, as far as the last hour goes back. Under History it can be read, played from any word, copied and saved
  as a WAV file. Saved again when more has come in, it takes the place of the first one, until the copy is cleared.
  An hour of sound takes 115 MB.
- **Send CW** ([direct link](https://EnigmaCurry.github.io/code-smore/app/#send), or `#send` on any local server):
  built-in offline Morse code sender supporting plain text with joined prosigns (`<AR>`, `<BT>`, `<BK>`, `<KN>`, `<SK>`,
  `<AS>`, `<SOS>`) or raw Morse (`.- / ...`), configurable WPM, ARRL/PARIS Farnsworth spacing, and tone pitch with
  click-free 5 ms raised-cosine key shaping, real-time send-as-you-type live keyer with type-ahead buffering, opt-in
  Morse/decoded text view, 16 kHz WAV export, one-click **Open in Receiver** loopback, and the same radio-adapter output
  safety check as replay.
- **FECR Quiz** ([direct link](https://EnigmaCurry.github.io/code-smore/app/#quiz), or `#quiz` on any local server):
  built-in offline Fast Enough Character Recognition (WA7PGE) instant character recognition trainer and
  baseline reaction latency calibration, with presets or custom character sets, configurable WPM/tone/trials, an
  on-screen keypad for touch devices alongside physical keyboard input, speed/accuracy grading with reaction-time
  standard deviation, per-character timing breakdown with clickable character audio replay, focused
  practice for missed characters, and the same radio-adapter output safety check as replay.

The sound comes from:

- a **microphone or sound adapter**. The browser's noise reduction, echo cancellation and gain control are turned off.
- **a tab or the system**, such as a web receiver in another tab: in Chrome, Edge and other
  Chromium browsers on a computer. Turn on "Also share audio" when it asks.
- **a recording**: choose or drop a file. It is decoded faster than real time, and can be played at once: drag the bar below
  it, or its waveform, to go anywhere in it. Until it is all read, the button at the top cancels it, and nothing of it stays but bookmarks. The word that is heard is marked in the copy, and a tap on a word plays it there.
- **Simulated band**: a built-in, offline CW band simulator running right in WebAssembly — no radio, microphone, or HTTPS
  required. Choose an activity preset beside the source selector — **Quiet QSO** (default, a single clean QSO with two-lane
  pitch offset that copies cleanly without pitch-lock), or multi-signal **Active band**, **Busy / QRM**, and **Weak DX**
  presets that add concurrent QSOs across the passband to lock onto on the waterfall — to switch band conditions live with
  a smooth crossfade, toggle the speaker button to hear or mute the live audio, and toggle the noise-floor button beside it
  to disable or re-enable receiver static live. Waterfall pitch locking, two-lane copy,
  tap-to-replay, bookmarks, and saved transcripts all work identically to live radio capture.

## Before you replay with a radio connected

An adapter such as a Digirig keys the radio when sound is played to it. The Android
app never plays to one, but a web page cannot promise that. It asks first — for both
replays and **Simulated band** live audio — when the output looks like an adapter, by its
name or because it is also the source, and when an adapter is plugged in and the browser
does not tell where the sound goes. While muted by that safety check, Simulated band still
decodes silently. In Chromium browsers the output can be chosen in the settings. Other pages
and programs are not its to stop: do not leave the adapter as the computer's usual output.

With a microphone as the source, the decoder is deaf while a replay plays, so as not to
copy it again. Turn this off in the settings if you listen with headphones.

A phone's browser stops the page when the screen is off or another app is in front. The
screen stays on by itself while receiving; to go on in the background, use the Android app.

## Run locally & build

If you already have the `code-smore` CLI installed, run:

```
code-smore serve
```

It serves the embedded WebAssembly web app directly from the single binary on
`http://localhost:8080/` (falling back to a free port if busy) and opens your
browser—with no Node.js, Python, or separate files needed (`--port`, `--bind`,
and `--no-open` are supported).

To build or develop from source, you need Rust with `rustup`; Node.js is only
for the tests and `web-serve`:

```
just web-build      # makes web/site/code_smore.wasm
just web-test
just web-serve      # http://localhost:8080
just web-zip        # makes dist/code-smore-v<version>-web.zip
just screenshots    # captures headless screenshots into docs/screenshots/ (needs firefox)
```

`site/` is then the whole site, for any web server, in any directory of it. Browsers
give the microphone only to pages with https, or from localhost.

The zip is that site with the version in it, to run offline: each release has one. Beside the site it has
`start.sh` and `start.bat`, which serve it on localhost with Node.js or Python 3 (`serve.mjs`, `offline/serve.py`) and
open the browser, because a browser does not load WebAssembly, or give the microphone, from `file://`.

Each push to master publishes it at <https://EnigmaCurry.github.io/code-smore/app/>
(`.github/workflows/web.yml`). Browsers get the new version with the next load. A page that is open looks for one every
half hour and when it is shown again, and loads it by itself if nothing would be lost, or else offers to. `root/` is the front page of that site, which leads there.

`native/` is the WebAssembly face of the receiver, which is in [../receiver](../receiver)
and is the Android app's too. There is no framework and no bundler: `worker.js` decodes and keeps the
recording, `capture.js` hands it the sound, `session.js` has the state and `app.js`
draws it.
