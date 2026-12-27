use crate::{
    fft::compute_fft_magnitude, fft::hann_window, message::Message, ml_decoder::CwModel,
    ml_decoder::StreamingCwDecoder, morse::text_to_morse,
};
use alsa::pcm::{Access, Format, HwParams, State};
use alsa::{Direction, PCM};
use morse_codec::decoder::Decoder;
use regex::Regex;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

const DEBOUNCE_MS: u32 = 15;

/// Capture listener. The many scalar parameters are kept flat for now because
/// they are all configuration of one ALSA capture session; splitting them into
/// a config struct is a larger refactor left for a follow-up.
#[allow(clippy::too_many_arguments)]
pub fn listen_with_alsa(
    device_name: &str,
    tone_freq: f32,
    _bandwidth: f32,
    threshold: f32,
    dot_duration: u32,
    output_morse: bool,
    model: Option<Arc<CwModel>>,
) -> Result<(), Box<dyn std::error::Error>> {
    let pcm = PCM::new(device_name, Direction::Capture, false)?;

    let negotiated_rate = {
        let hwp = HwParams::any(&pcm)?;
        hwp.set_channels(1)?;
        hwp.set_rate(44100, alsa::ValueOr::Nearest)?;
        hwp.set_format(Format::s16())?;
        hwp.set_access(Access::RWInterleaved)?;
        pcm.hw_params(&hwp)?;
        // Use the *actual* negotiated ALSA sample rate, not a hardcoded 44100.
        hwp.get_rate()?
    };

    if let Some(model) = &model {
        return listen_ml(&pcm, model, negotiated_rate, dot_duration, output_morse);
    }

    listen_legacy(
        &pcm,
        negotiated_rate,
        tone_freq,
        threshold,
        dot_duration,
        output_morse,
    )
}

/// Emit a finalised message to stdout.
fn emit_final(pending: &mut String, output_morse: bool) {
    let msg = pending.trim().to_string();
    if msg.is_empty() {
        return;
    }
    let content = if output_morse {
        text_to_morse(&msg)
    } else {
        msg
    };
    println!("{}", content);
    pending.clear();
}

/// ML decoder capture loop: resample (internally) to 3200 Hz and stream through
/// `StreamingCwDecoder`, printing finalised messages to stdout.
fn listen_ml(
    pcm: &PCM,
    model: &Arc<CwModel>,
    sample_rate: u32,
    dot_duration: u32,
    output_morse: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let io = pcm.io_i16()?;
    let window_size = 1024;
    let mut read_buffer = vec![0i16; window_size];

    let mut decoder = StreamingCwDecoder::new(Arc::clone(model), sample_rate as f32)?;
    let mut pending = String::new();
    let mut last_new_text = Option::<Instant>::None;

    loop {
        match io.readi(&mut read_buffer) {
            Ok(read) => {
                let f32_samples: Vec<f32> = read_buffer[..read]
                    .iter()
                    .map(|&s| s as f32 / 32768.0)
                    .collect();
                let update = decoder.push_audio(&f32_samples);

                if !update.committed.is_empty() {
                    pending.push_str(&update.committed);
                    last_new_text = Some(Instant::now());
                }

                // Finalise the pending message after an idle gap (like the
                // legacy 20*dot_duration message-end timeout).
                if let Some(t0) = last_new_text
                    && !pending.trim().is_empty()
                    && t0.elapsed() >= Duration::from_millis(20 * dot_duration as u64)
                {
                    emit_final(&mut pending, output_morse);
                    last_new_text = None;
                }
            }
            Err(_err) if pcm.state() == State::XRun => {
                log::warn!("Overrun detected");
                pcm.prepare()?;
            }
            Err(err) => return Err(Box::new(err)),
        }

        thread::sleep(std::time::Duration::from_millis(10));
    }
}

/// Legacy FFT threshold decoder (kept for `--legacy-decoder` and no-model
/// fallback).
#[allow(clippy::too_many_arguments)]
fn listen_legacy(
    pcm: &PCM,
    sample_rate: u32,
    tone_freq: f32,
    threshold: f32,
    dot_duration: u32,
    output_morse: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let io = pcm.io_i16()?;
    let sample_rate = sample_rate as f32;
    let window_size = 1024;
    let mut buffer = Vec::with_capacity(window_size);
    let fft_window = hann_window(window_size);
    let target_bin = ((tone_freq / sample_rate) * window_size as f32).round() as usize;

    let mut decoder = Decoder::<9999>::new()
        .with_reference_short_ms(dot_duration as u16)
        .build();

    let whitespace_regex = Regex::new(r"\s+").unwrap();
    let mut last_signal_state = false;
    let mut message_log = Vec::new();
    let mut sample_clock: usize = 0;
    let mut last_signal_change_sample: usize = 0;
    let mut read_buffer = vec![0i16; window_size];

    loop {
        match io.readi(&mut read_buffer) {
            Ok(read) => {
                for &sample in &read_buffer[..read] {
                    let s = sample as f32 / i16::MAX as f32;
                    buffer.push(s);
                    sample_clock += 1;

                    if buffer.len() >= window_size {
                        let magnitude =
                            compute_fft_magnitude(&buffer[..window_size], &fft_window, target_bin);
                        let tone_detected = magnitude > threshold;

                        let duration_samples = sample_clock - last_signal_change_sample;
                        let duration =
                            (duration_samples as f32 / sample_rate * 1000.0).round() as u32;

                        if tone_detected && !last_signal_state && duration < DEBOUNCE_MS {
                            buffer.drain(..window_size / 2);
                            continue;
                        }

                        if tone_detected != last_signal_state {
                            decoder.signal_event(duration as u16, last_signal_state);

                            last_signal_state = tone_detected;
                            last_signal_change_sample = sample_clock;
                        }

                        if duration > 20 * dot_duration {
                            last_signal_change_sample = sample_clock;
                            last_signal_state = false;
                            decoder.signal_event_end(false);
                            decoder.signal_event_end(true);
                            let mut msg = decoder.message.as_str().to_string();
                            msg = whitespace_regex.replace_all(&msg, " ").trim().to_string();

                            if !msg.is_empty() {
                                let m = Message {
                                    timestamp: format!(
                                        "{:.3} sec",
                                        sample_clock as f32 / sample_rate
                                    ),
                                    content: if output_morse {
                                        text_to_morse(&msg)
                                    } else {
                                        msg.clone()
                                    },
                                };

                                println!("[{}] > {}", m.timestamp, m.content);
                                message_log.push(m.clone());
                                decoder.message.clear();
                            }
                        }

                        buffer.drain(..window_size / 2);
                    }
                }
            }
            Err(_err) if pcm.state() == State::XRun => {
                log::warn!("Overrun detected");
                pcm.prepare()?;
            }
            Err(err) => return Err(Box::new(err)),
        }

        thread::sleep(std::time::Duration::from_millis(10));
    }
}
