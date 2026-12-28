# Code-Smore for Android

Live CW copy on a phone, with code-smore's own decoder: from the phone's
microphone held near a radio, from a USB sound adapter, or from what another
app plays. Everything is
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

Choose **System audio** as the source to copy what other apps play, such as a web
receiver in the browser (Android 10 or later). Android asks for consent each time, in words about
recording the screen: only the sound is taken. Some apps do not let theirs be
captured, and calls never are.

Replay goes to headphones or the phone's speaker, and never to a USB device: an
adapter such as a Digirig keys the radio when sound is played to it. The phone's
other sounds are not the app's to stop: turn on Do Not Disturb (the app says so when
an adapter is plugged in). With the phone's microphone as the source, the
decoder is deaf while a replay plays, so as not to copy it again.

Leave the app while it receives, and the copy goes on in a small window over the other
apps (a setting turns this off). Closing that window does not stop it.

It goes on receiving with the screen off, the phone locked, or another app in front,
until you press LIVE or Stop in its notification, or swipe it away from the recent apps. The
screen stays on by itself while receiving, unless you turn that off in the settings.

## Build

Needs the Android SDK (platform 37) and NDK (`ANDROID_NDK_HOME`), JDK 17 or
later, `cargo-ndk` and `rustup target add aarch64-linux-android`. For 64 bit ARM
phones with Android 8 or later.

```
./gradlew assembleDebug       # app/build/outputs/apk/debug/app-debug.apk
./gradlew testDebugUnitTest lintDebug
cd ../receiver && cargo test --release
```

`native/` is the JNI face of the receiver, which is in [../receiver](../receiver) and
is the web app's too. `cargo run --release --example decode [--lock HZ] FILE.wav` there
prints what the apps would copy from a recording.
