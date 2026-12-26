use crate::{
    fft::compute_fft_magnitude, fft::hann_window, message::Message, ml_decoder::CwModel,
    ml_decoder::StreamingCwDecoder, morse::text_to_morse,
};
use alsa::pcm::{Access, Format, HwParams, State};
use alsa::{Direction, PCM};
use morse_codec::decoder::Decoder;
use regex::Regex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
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
    tx: Option<Sender<String>>,
    in_transmit: Option<Arc<AtomicBool>>,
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
        return listen_ml(
            &pcm,
            model,
            negotiated_rate,
            dot_duration,
            output_morse,
            &tx,
            &in_transmit,
        );
    }

    listen_legacy(
        &pcm,
        negotiated_rate,
        tone_freq,
        threshold,
        dot_duration,
        output_morse,
        &tx,
        &in_transmit,
    )
}

/// Emit a finalised message (either to the TUI channel or stdout for CLI mode).
fn emit_final(
    pending: &mut String,
    last_preview: &mut String,
    output_morse: bool,
    tx: &Option<Sender<String>>,
) {
    let msg = pending.trim().to_string();
    if msg.is_empty() {
        return;
    }
    let content = if output_morse {
        text_to_morse(&msg)
    } else {
        msg
    };
    if let Some(tx) = tx {
        let _ = tx.send(content);
    } else {
        println!("{}", content);
    }
    pending.clear();
    last_preview.clear();
}

/// ML decoder capture loop: resample (internally) to 3200 Hz and stream through
/// `StreamingCwDecoder`, forwarding `:typing:` previews and finalised messages.
fn listen_ml(
    pcm: &PCM,
    model: &Arc<CwModel>,
    sample_rate: u32,
    dot_duration: u32,
    output_morse: bool,
    tx: &Option<Sender<String>>,
    in_transmit: &Option<Arc<AtomicBool>>,
) -> Result<(), Box<dyn std::error::Error>> {
    let io = pcm.io_i16()?;
    let window_size = 1024;
    let mut read_buffer = vec![0i16; window_size];

    let mut decoder = StreamingCwDecoder::new(Arc::clone(model), sample_rate as f32)?;
    let mut pending = String::new();
    let mut last_preview = String::new();
    let mut last_new_text = Option::<Instant>::None;
    let mut was_transmitting = false;

    loop {
        // Half-duplex: while keying (TX), drain ALSA frames but skip decoding.
        let transmitting = in_transmit
            .as_ref()
            .map(|flag| flag.load(Ordering::SeqCst))
            .unwrap_or(false);

        if !transmitting && was_transmitting {
            // TX → RX return: reset the decoder so we start from a clean slate.
            decoder.reset();
            pending.clear();
            last_preview.clear();
            last_new_text = None;
        }
        was_transmitting = transmitting;

        match io.readi(&mut read_buffer) {
            Ok(read) => {
                if transmitting {
                    // Drain only: discard the captured frames, but keep a short
                    // sleep so we don't busy-spin the ALSA read loop.
                    thread::sleep(std::time::Duration::from_millis(10));
                    continue;
                }

                let f32_samples: Vec<f32> = read_buffer[..read]
                    .iter()
                    .map(|&s| s as f32 / 32768.0)
                    .collect();
                let update = decoder.push_audio(&f32_samples);

                if !update.committed.is_empty() {
                    pending.push_str(&update.committed);
                    last_new_text = Some(Instant::now());
                }

                if !update.preview.is_empty() && update.preview != last_preview {
                    last_preview = update.preview.clone();
                    if let Some(tx) = tx {
                        let _ = tx.send(format!(":typing:{}", update.preview));
                    }
                }

                // Finalise the pending message after an idle gap (like the
                // legacy 20*dot_duration message-end timeout).
                if let Some(t0) = last_new_text
                    && !pending.trim().is_empty()
                    && t0.elapsed() >= Duration::from_millis(20 * dot_duration as u64)
                {
                    emit_final(&mut pending, &mut last_preview, output_morse, tx);
                    last_new_text = None;
                }
            }
            Err(_err) if pcm.state() == State::XRun => {
                if tx.is_none() {
                    log::warn!("Overrun detected");
                }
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
    tx: &Option<Sender<String>>,
    in_transmit: &Option<Arc<AtomicBool>>,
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
    let mut was_transmitting = false;

    loop {
        let transmitting = in_transmit
            .as_ref()
            .map(|flag| flag.load(Ordering::SeqCst))
            .unwrap_or(false);

        if !transmitting && was_transmitting {
            decoder = Decoder::<9999>::new()
                .with_reference_short_ms(dot_duration as u16)
                .build();
            buffer.clear();
            last_signal_state = false;
            last_signal_change_sample = sample_clock;
        }
        was_transmitting = transmitting;

        match io.readi(&mut read_buffer) {
            Ok(read) => {
                if transmitting {
                    continue;
                }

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
                            let mut msg = decoder.message.as_str().to_string();
                            msg = whitespace_regex.replace_all(&msg, " ").to_string();

                            if let Some(tx) = tx
                                && !msg.trim().is_empty()
                            {
                                let _ = tx.send(format!(":typing:{}", msg));
                            }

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

                                match tx {
                                    Some(tx) => {
                                        if !m.content.trim().is_empty() {
                                            let _ = tx.send(m.content.clone());
                                        }
                                    }
                                    None => {
                                        println!("[{}] > {}", m.timestamp, m.content);
                                    }
                                }

                                message_log.push(m.clone());
                                decoder.message.clear();
                            }
                        }

                        buffer.drain(..window_size / 2);
                    }
                }
            }
            Err(_err) if pcm.state() == State::XRun => {
                if tx.is_none() {
                    log::warn!("Overrun detected");
                }
                pcm.prepare()?;
            }
            Err(err) => return Err(Box::new(err)),
        }

        thread::sleep(std::time::Duration::from_millis(10));
    }
}
