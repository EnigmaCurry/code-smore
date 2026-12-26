use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::sync::mpsc::Sender;
use std::sync::Arc;

use crate::{
    fft::compute_fft_magnitude,
    fft::hann_window,
    message::Message,
    ml_decoder::CwModel,
    morse::text_to_morse,
    resampler::downmix_to_mono,
};
use anyhow::{anyhow, Result};
use hound;
use morse_codec::decoder::Decoder;
use regex::Regex;

const DEBOUNCE_MS: u32 = 30;

/// Decoded mono `f32` audio plus its metadata.
pub struct AudioData {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub channels: u16,
}

/// Read any supported audio file (`.wav` via `hound`, `.flac` via `symphonia`)
/// and downmix to mono `f32`.  Supports 8/16/24/32-bit integer and 32-bit
/// float WAV, and mono/multi-channel FLAC.
pub fn read_audio_file(path: &str) -> Result<AudioData> {
    let ext = Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "wav" {
        read_wav(path)
    } else {
        read_with_symphonia(path)
    }
}

fn read_wav(path: &str) -> Result<AudioData> {
    let reader = hound::WavReader::open(path)
        .map_err(|e| anyhow!("failed to open WAV file {path:?}: {e}"))?;
    let spec = reader.spec();
    let channels = spec.channels;
    let sample_rate = spec.sample_rate;
    let bits = spec.bits_per_sample;

    let mono: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => {
            let samples: Vec<f32> = reader
                .into_samples::<f32>()
                .collect::<std::result::Result<_, _>>()
                .map_err(|e| anyhow!("failed to read float WAV {path:?}: {e}"))?;
            samples
        }
        hound::SampleFormat::Int => {
            let samples: Vec<i32> = reader
                .into_samples::<i32>()
                .collect::<std::result::Result<_, _>>()
                .map_err(|e| anyhow!("failed to read integer WAV {path:?}: {e}"))?;
            let scale = (2.0f32).powi(bits as i32 - 1);
            samples.into_iter().map(|x| x as f32 / scale).collect()
        }
    };

    let mono = downmix_to_mono(&mono, channels as usize);
    Ok(AudioData {
        samples: mono,
        sample_rate,
        channels,
    })
}

fn read_with_symphonia(path: &str) -> Result<AudioData> {
    use symphonia::core::audio::SampleBuffer;
    use symphonia::core::codecs::DecoderOptions;
    use symphonia::core::formats::FormatOptions;
    use symphonia::core::io::MediaSourceStream;
    use symphonia::core::meta::MetadataOptions;
    use symphonia::core::probe::Hint;

    let file = Box::new(
        File::open(path).map_err(|e| anyhow!("failed to open audio file {path:?}: {e}"))?,
    );
    let mss = MediaSourceStream::new(file, Default::default());
    let hint = Hint::new();
    let probed = symphonia::default::get_probe()
        .format(&hint, mss, &FormatOptions::default(), &MetadataOptions::default())
        .map_err(|e| anyhow!("failed to probe audio file {path:?}: {e}"))?;
    let mut format = probed.format;
    let track = format
        .default_track()
        .ok_or_else(|| anyhow!("audio file {path:?} has no default track"))?;
    let sample_rate = track
        .codec_params
        .sample_rate
        .ok_or_else(|| anyhow!("audio file {path:?} has no sample rate"))?;
    let channels = track
        .codec_params
        .channels
        .map(|c| c.count() as u16)
        .unwrap_or(1);
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| anyhow!("failed to create decoder for {path:?}: {e}"))?;
    let track_id = track.id;

    let mut mono: Vec<f32> = Vec::new();
    let mut sample_buf: Option<SampleBuffer<f32>> = None;
    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(_) => break,
        };
        if packet.track_id() != track_id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(audio) => {
                if sample_buf.is_none() {
                    let spec = *audio.spec();
                    sample_buf = Some(SampleBuffer::<f32>::new(audio.capacity() as u64, spec));
                }
                if let Some(buf) = &mut sample_buf {
                    buf.copy_interleaved_ref(audio);
                    mono.extend_from_slice(buf.samples());
                }
            }
            Err(symphonia::core::errors::Error::DecodeError(_)) => continue,
            Err(_) => break,
        }
    }

    let mono = downmix_to_mono(&mono, channels as usize);
    Ok(AudioData {
        samples: mono,
        sample_rate,
        channels,
    })
}

/// Decode a whole file with the ML model, printing the resulting text.
fn decode_file_with_model(
    file_name: &str,
    model: &Arc<CwModel>,
    output_morse: bool,
    tx: &Option<Sender<String>>,
) -> Result<()> {
    let audio = read_audio_file(file_name)?;
    println!("Sample rate: {} Hz", audio.sample_rate);
    println!("Channels: {}", audio.channels);

    // Resample to the canonical 3200 Hz (anti-aliased) if needed, then run the
    // sliding-window streaming decode over the whole clip.
    let mono_3200 = if (audio.sample_rate as f32 - 3200.0).abs() < 1.0 {
        audio.samples
    } else {
        crate::resampler::resample_slice(audio.sample_rate as f32, &audio.samples)
    };
    let text = model.streaming_decode_text(&mono_3200, 6.0, 1.2)?;

    let content = if output_morse {
        text_to_morse(&text)
    } else {
        text
    };

    if let Some(tx) = tx {
        if !content.trim().is_empty() {
            let _ = tx.send(content);
        }
    } else {
        println!("{}", content.trim());
    }
    Ok(())
}

pub fn listen_to_file(
    file_name: &str,
    tone_freq: f32,
    _bandwidth: f32,
    threshold: f32,
    dot_duration: u32,
    output_morse: bool,
    tx: Option<Sender<String>>,
    model: Option<Arc<CwModel>>,
) -> Result<(), Box<dyn std::error::Error>> {
    // ML path (when a model is available and no --legacy-decoder was given).
    if let Some(model) = &model {
        return decode_file_with_model(file_name, model, output_morse, &tx)
            .map_err(|e| -> Box<dyn std::error::Error> { e.into() });
    }

    // Legacy FFT threshold decoder.
    println!("Opening file: {}", file_name);
    let mut reader = hound::WavReader::new(BufReader::new(File::open(file_name)?))?;
    let spec = reader.spec();
    let sample_rate = spec.sample_rate as f32;
    println!("Sample rate: {}", sample_rate);

    let mut decoder = Decoder::<9999>::new()
        .with_reference_short_ms(dot_duration as u16)
        .build();

    let whitespace_regex = Regex::new(r"\s+").unwrap();
    let mut last_signal_state = false;
    let mut message_log = Vec::new();

    let window_size = 1024;
    let target_bin = ((tone_freq / sample_rate) * window_size as f32).round() as usize;
    println!(
        "Target bin: {}/{} for tone {} Hz",
        target_bin, window_size, tone_freq
    );
    let fft_window = hann_window(window_size);
    let mut buffer = Vec::new();
    let mut sample_clock: usize = 0;
    let mut last_signal_change_sample: usize = 0;

    for sample in reader.samples::<i16>() {
        let s = sample? as f32 / i16::MAX as f32;
        buffer.push(s);
        sample_clock += 1;

        if buffer.len() >= window_size {
            let magnitude = compute_fft_magnitude(&buffer[..window_size], &fft_window, target_bin);
            let tone_detected = magnitude > threshold;

            let duration_samples = sample_clock - last_signal_change_sample;
            let duration = (duration_samples as f32 / sample_rate * 1000.0).round() as u32;

            if tone_detected && !last_signal_state && duration < DEBOUNCE_MS {
                buffer.drain(..window_size / 2);
                continue;
            }

            if tone_detected != last_signal_state {
                decoder.signal_event(duration as u16, last_signal_state);
                let mut msg = decoder.message.as_str().to_string();
                msg = whitespace_regex.replace_all(&msg, " ").to_string();

                if let Some(tx) = &tx {
                    if !msg.trim().is_empty() {
                        let _ = tx.send(format!(":typing:{}", msg));
                    }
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
                        timestamp: format!("{:.3} sec", sample_clock as f32 / sample_rate),
                        content: if output_morse {
                            text_to_morse(&msg)
                        } else {
                            msg.clone()
                        },
                    };

                    if let Some(ref tx) = tx {
                        if !m.content.trim().is_empty() {
                            let _ = tx.send(m.content.clone());
                        }
                    }

                    println!("[{}] > {}", m.timestamp, m.content);
                    message_log.push(m.clone());
                    decoder.message.clear();
                }
            }

            buffer.drain(..window_size / 2);
        }
    }

    decoder.signal_event_end(last_signal_state);
    decoder.signal_event_end(!last_signal_state);
    let final_msg = decoder.message.as_str().to_string();
    if !final_msg.trim().is_empty() {
        println!("Final message: {}", final_msg);
    }

    Ok(())
}
