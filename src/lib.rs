//! `code-smore` library: a morse code practice tool.
//!
//! Split from the `main.rs` binary so the pure-Rust ML CW decoder
//! (`ml_decoder`), anti-aliased resampler (`resampler`) and audio-file readers
//! (`file`) are usable from integration tests.

#[cfg(target_os = "linux")]
pub mod alsa;
pub mod cli;
pub mod credits;
pub mod fecr_quiz;
pub mod fft;
pub mod file;
pub mod filter;
pub mod jsonfmt;
pub mod message;
pub mod ml_decoder;
pub mod morse;
pub mod pipewire;
pub mod prelude;
pub mod prosign;
pub mod receive;
pub mod resampler;
