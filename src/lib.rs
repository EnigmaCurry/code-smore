//! `code-smore` library: offline neural Morse code (CW) decoder, sender, and character-recognition trainer.
//!
//! Split from the `main.rs` binary so the pure-Rust ML CW decoder
//! (`ml_decoder`), anti-aliased resampler (`resampler`) and audio-file readers
//! (`file`) are usable from integration tests. On WebAssembly there is only the
//! decoder and what it needs.

#[cfg(target_os = "linux")]
pub mod alsa;
#[cfg(not(target_family = "wasm"))]
pub mod cli;
#[cfg(not(target_family = "wasm"))]
pub mod credits;
#[cfg(not(target_family = "wasm"))]
pub mod fecr_quiz;
pub mod fft;
#[cfg(not(target_family = "wasm"))]
pub mod file;
pub mod filter;
pub mod jsonfmt;
pub mod message;
pub mod ml_decoder;
pub mod morse;
#[cfg(not(target_family = "wasm"))]
pub mod pipewire;
pub mod prelude;
pub mod prosign;
pub mod receive;
pub mod resampler;
#[cfg(all(
    not(target_family = "wasm"),
    not(target_os = "android"),
    feature = "serve"
))]
pub mod serve;
pub mod sim;
