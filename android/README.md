# Code-Smore for Android

Live CW copy on a phone, with code-smore's own decoder: from the phone's
microphone held near a radio, from a USB sound adapter, from what another
app plays, or from the built-in **Simulated band**. Everything is
decoded on the phone; the app has no network permission.

- **Waterfall**: 300 to 1200 Hz, the newest on top. Tap a signal to lock the
  decoder on to it, tap it again to let go. Without a lock the decoder copies
  whatever is loudest.
- **Live telemetry**: speed, SNR, estimated RST and the decoder's confidence.
- **Live copy**: callsigns in cyan. The dim text at the end may still change;
  it settles after three to five seconds.
- **Two lanes**: when two stations take turns at different pitches (30 Hz apart or
  more), each has its own side and color, with its pitch, as in a chat. With a lock
  only the one is copied.
- **Touch to replay**: tap a word to hear it as it was received, while
  decoding goes on. The last hour of sound is there.
- **Bookmarks**: keep a transmission with its sound, for later. Under History,
  with the text of the last 500 others.

Choose **Simulated band** as the source to practice or test with a built-in
CW band — realistic amateur QSOs, operator fists, QSB fading, and receiver
noise — with four live presets: **Quiet QSO** (default, a single clean QSO with
two-lane pitch offset that copies cleanly without pitch-lock), plus multi-signal
**Active band**, **Busy / QRM**, and **Weak DX** presets that add concurrent
signals across the passband to lock onto on the waterfall, along with a live
audio monitor toggle and a noise-floor toggle. It needs no microphone or network permission, feeds the
same waterfall, pitch lock, two-lane copy, 1-hour touch-to-replay, and bookmark
pipeline as live radio audio, and keeps working in the background or
Picture-in-Picture.

Choose **System audio** as the source to copy what other apps play, such as a web
receiver in the browser (Android 10 or later). Android asks for consent each time, in words about
recording the screen: only the sound is taken. Some apps do not let theirs be
captured, and calls never are.

Both touch-to-replay and the simulated band's live audio monitor go to
headphones or the phone's speaker, and never to a USB device: an
adapter such as a Digirig keys the radio when sound is played to it. While a
replay plays, the simulated band's live audio monitor silences itself so the two
do not talk over each other. The phone's
other sounds are not the app's to stop: turn on Do Not Disturb (the app says so when
an adapter is plugged in). With the phone's microphone as the source, the
decoder is deaf while a replay plays, so as not to copy it again.

Leave the app while it receives, and the copy goes on in a small window over the other
apps (a setting turns this off). Closing that window does not stop it.

It goes on receiving with the screen off, the phone locked, or another app in front,
until you press LIVE or Stop in its notification, or swipe it away from the recent apps. The
screen stays on by itself while receiving, unless you turn that off in the settings.

## Install

For 64 bit ARM phones with Android 8 or later.

### With Obtainium (recommended)

[Obtainium](https://github.com/ImranR98/Obtainium) installs apps straight from
their GitHub releases and updates them when a new one is published.

1. Install Obtainium.
2. On the phone, open
   [Add Code-Smore to Obtainium](https://apps.obtainium.imranr.dev/redirect?r=obtainium://add/https://github.com/EnigmaCurry/code-smore),
   or tap **Add App** in Obtainium and enter
   `https://github.com/EnigmaCurry/code-smore`.
3. Tap **Add**, then **Install**. Android asks you to allow installs from
   Obtainium the first time.

A release has one `.apk`, `code-smore-v<version>-android-arm64.apk`, beside the
desktop archives, which Obtainium does not look at. So there is nothing to
choose and no filter to set. Should you want one anyway, **Filter links by
regex** takes `code-smore-.*-android-arm64\.apk$`.

### By hand

Download `code-smore-v<version>-android-arm64.apk` from the
[releases page](https://github.com/EnigmaCurry/code-smore/releases/latest) on
the phone and open it. Android asks you to allow installs from your browser or
file manager the first time. Repeat for each new version.

If a new version won't install over the old one, the two were signed with
different keys: uninstall Code-Smore first. This deletes its bookmarks and
history.

## Build

Needs the Android SDK (platform 37) and NDK (`ANDROID_NDK_HOME`), JDK 17 or
later, `cargo-ndk` and `rustup target add aarch64-linux-android`.

```
./gradlew assembleDebug       # app/build/outputs/apk/debug/app-debug.apk
./gradlew testDebugUnitTest lintDebug
cd ../receiver && cargo test --release
```

### Release APK

From the top of the repository (needs [just](https://github.com/casey/just)):

```
just android-apk              # dist/code-smore-v<version>-android-arm64.apk and its .sha256
just android-apk 1.2.3        # the same, under another version name
```

The version name is the one in `Cargo.toml` unless you give another. If
`ANDROID_HOME` is set and there is no `android/local.properties`, the recipe
writes one that points to that SDK.

The APK is signed with the debug key, unless these are in the environment
(debug builds are then signed with the same key):

| Variable | |
|---|---|
| `ANDROID_KEYSTORE` | path of the keystore file |
| `ANDROID_KEYSTORE_PASSWORD` | its password |
| `ANDROID_KEY_ALIAS` | the key in it (`code-smore` if unset) |
| `ANDROID_KEY_PASSWORD` | the key's password (the keystore's if unset) |

Android installs an update only over a copy signed with the same key, so
releases need one key that lasts:

```
just android-keystore         # ~/code-smore.jks, or give another path
```

This makes the keystore (or checks the password of the one that is there), and
then offers to store it as the GitHub Actions secrets of the repository, with
`gh`: `ANDROID_KEYSTORE_BASE64`, `ANDROID_KEYSTORE_PASSWORD`,
`ANDROID_KEY_PASSWORD` and `ANDROID_KEY_ALIAS`. The
[release workflow](../.github/workflows/release.yml) signs the APK of each
tagged release with them, and attaches it to the release. Without them it
fails for a tagged release of this repository, and signs with the debug key
anywhere else (a fork, or a run started by hand). Back the keystore up:
with another key, everybody has to uninstall before they can update.

`native/` is the JNI face of the receiver, which is in [../receiver](../receiver) and
is the web app's too. `cargo run --release --example decode [--lock HZ] FILE.wav` there
prints what the apps would copy from a recording.
