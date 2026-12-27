use std::fs::File;
use std::io::{self, BufReader, Write};
use std::path::Path;
use std::sync::mpsc::Sender;
use std::sync::Arc;

use crate::{
    fft::compute_fft_magnitude,
    fft::hann_window,
    message::Message,
    ml_decoder::{CwModel, StreamingCwDecoder},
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
    while let Ok(packet) = format.next_packet() {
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

/// Drive `StreamingCwDecoder` over `samples` (mono, `sample_rate` Hz) in
/// input-rate chunks (~1.2 s, floored at 1024 samples).  `on_commit` is invoked
/// for every delta committed by `push_audio` (i.e. before EOF), and `on_preview`
/// whenever the live preview changes to a non-empty value.  Returns the full
/// committed text plus the text committed by the final `flush()`.
fn stream_decode_audio<F, G>(
    model: &Arc<CwModel>,
    samples: &[f32],
    sample_rate: u32,
    mut on_commit: F,
    mut on_preview: G,
) -> Result<(String, String)>
where
    F: FnMut(&str) -> Result<()>,
    G: FnMut(&str) -> Result<()>,
{
    let mut decoder = StreamingCwDecoder::new(Arc::clone(model), sample_rate as f32)?;
    let chunk = ((sample_rate as f32) * 1.2) as usize;
    let chunk = chunk.max(1024);
    let mut last_preview = String::new();
    for c in samples.chunks(chunk) {
        let update = decoder.push_audio(c);
        if !update.committed.is_empty() {
            on_commit(&update.committed)?;
        }
        if update.preview != last_preview {
            last_preview = update.preview.clone();
            if !last_preview.is_empty() {
                on_preview(&last_preview)?;
            }
        }
    }
    let tail = decoder.flush();
    Ok((decoder.committed_text().to_string(), tail))
}

/// Streams the plain-text decode to `out`, trimming leading whitespace before
/// the first non-space character and flushing after every committed delta so
/// text appears live.
struct TextStreamWriter<'a, W: Write> {
    out: &'a mut W,
    started: bool,
    /// Trailing whitespace held back so it can be dropped at EOF (or flushed
    /// once a later non-whitespace delta proves it is interior).
    pending_ws: String,
}

impl<'a, W: Write> TextStreamWriter<'a, W> {
    fn new(out: &'a mut W) -> Self {
        Self {
            out,
            started: false,
            pending_ws: String::new(),
        }
    }

    fn push(&mut self, delta: &str) -> Result<()> {
        if self.started {
            let body = delta.trim_end();
            let ws = &delta[body.len()..];
            if !body.is_empty() {
                self.out.write_all(self.pending_ws.as_bytes())?;
                self.pending_ws.clear();
                self.out.write_all(body.as_bytes())?;
            }
            self.pending_ws.push_str(ws);
        } else {
            let body = delta.trim_start();
            if body.is_empty() {
                return Ok(());
            }
            self.started = true;
            let trimmed = body.trim_end();
            let ws = &body[trimmed.len()..];
            self.out.write_all(trimmed.as_bytes())?;
            self.pending_ws.push_str(ws);
        }
        self.out.flush()?;
        Ok(())
    }

    fn finish_tail(&mut self, tail: &str) -> Result<()> {
        self.push(tail)?;
        self.pending_ws.clear();
        self.out.flush()?;
        Ok(())
    }
}

/// Incrementally converts committed text to `--morse`, tokenising on whitespace
/// exactly like `text_to_morse` so the concatenated stream is identical to
/// `text_to_morse(&full_text)`.
struct MorseStreamer<'a, W: Write> {
    out: &'a mut W,
    current_word: String,
    wrote_word: bool,
}

impl<'a, W: Write> MorseStreamer<'a, W> {
    fn new(out: &'a mut W) -> Self {
        Self {
            out,
            current_word: String::new(),
            wrote_word: false,
        }
    }

    fn push(&mut self, delta: &str) -> Result<()> {
        for ch in delta.chars() {
            if ch.is_whitespace() {
                self.flush_word()?;
            } else {
                self.current_word.push(ch);
            }
        }
        Ok(())
    }

    fn flush_word(&mut self) -> Result<()> {
        if self.current_word.is_empty() {
            return Ok(());
        }
        let morse = text_to_morse(&self.current_word);
        if self.wrote_word {
            self.out.write_all(b" / ")?;
        }
        self.out.write_all(morse.as_bytes())?;
        self.out.flush()?;
        self.wrote_word = true;
        self.current_word.clear();
        Ok(())
    }

    fn finish(&mut self) -> Result<()> {
        self.flush_word()?;
        self.out.flush()?;
        Ok(())
    }
}

/// Stream the ML decode of `samples` to `out` as text or `--morse`, matching the
/// batch `streaming_decode_text` output (trimmed) exactly and flushing after
/// every committed chunk so output appears live.  No trailing newline is
/// written.
fn stream_decode_to_writer<W: Write>(
    model: &Arc<CwModel>,
    samples: &[f32],
    sample_rate: u32,
    output_morse: bool,
    out: &mut W,
) -> Result<()> {
    if output_morse {
        let mut morse = MorseStreamer::new(out);
        let (_full, tail) = stream_decode_audio(
            model,
            samples,
            sample_rate,
            |delta| morse.push(delta),
            |_| Ok(()),
        )?;
        morse.push(&tail)?;
        morse.finish()?;
    } else {
        let mut writer = TextStreamWriter::new(out);
        let (_full, tail) = stream_decode_audio(
            model,
            samples,
            sample_rate,
            |delta| writer.push(delta),
            |_| Ok(()),
        )?;
        writer.finish_tail(&tail)?;
    }
    Ok(())
}

/// Decode a whole file with the ML model, streaming decoded text to stdout (or
/// the TUI channel) as each sliding window commits.
fn decode_file_with_model(
    file_name: &str,
    model: &Arc<CwModel>,
    output_morse: bool,
    tx: &Option<Sender<String>>,
) -> Result<()> {
    let audio = read_audio_file(file_name)?;
    println!("Sample rate: {} Hz", audio.sample_rate);
    println!("Channels: {}", audio.channels);
    println!(
        "Duration: {:.1} s",
        audio.samples.len() as f64 / audio.sample_rate as f64
    );

    if let Some(tx) = tx {
        // Channel protocol: `:typing:` previews on updates, final message on EOF.
        let (full, _tail) = stream_decode_audio(
            model,
            &audio.samples,
            audio.sample_rate,
            |_delta| Ok(()),
            |preview| {
                let _ = tx.send(format!(":typing:{preview}"));
                Ok(())
            },
        )?;

        let content = if output_morse {
            text_to_morse(full.trim())
        } else {
            full.trim().to_string()
        };
        if !content.trim().is_empty() {
            let _ = tx.send(content);
        }
    } else {
        let stdout = io::stdout();
        let mut out = stdout.lock();
        stream_decode_to_writer(
            model,
            &audio.samples,
            audio.sample_rate,
            output_morse,
            &mut out,
        )?;
        writeln!(out)?;
        out.flush()?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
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

                if let Some(tx) = &tx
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
                        timestamp: format!("{:.3} sec", sample_clock as f32 / sample_rate),
                        content: if output_morse {
                            text_to_morse(&msg)
                        } else {
                            msg.clone()
                        },
                    };

                    if let Some(tx) = tx.as_ref()
                        && !m.content.trim().is_empty()
                    {
                        let _ = tx.send(m.content.clone());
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resampler::resample_slice;
    use std::sync::OnceLock;

    fn embedded_model() -> Arc<CwModel> {
        Arc::new(CwModel::embedded().unwrap())
    }

    fn paddle_sample_path() -> String {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("sample/paddle-sample-20wpm.flac")
            .to_str()
            .unwrap()
            .to_string()
    }

    /// Batch reference: resample to 3200 Hz (like the pre-streaming code path)
    /// and run the whole-clip `streaming_decode_text`.
    fn batch_reference(model: &CwModel, samples: &[f32], rate: u32) -> String {
        let mono_3200 = if (rate as f32 - 3200.0).abs() < 1.0 {
            samples.to_vec()
        } else {
            resample_slice(rate as f32, samples)
        };
        model.streaming_decode_text(&mono_3200, 6.0, 1.2).unwrap()
    }

    fn paddle_batch_text() -> &'static str {
        static BATCH: OnceLock<String> = OnceLock::new();
        BATCH.get_or_init(|| {
            let audio = read_audio_file(&paddle_sample_path()).unwrap();
            batch_reference(&embedded_model(), &audio.samples, audio.sample_rate)
        })
    }

    #[test]
    fn streaming_file_decode_matches_batch() {
        let model = embedded_model();
        let audio = read_audio_file(&paddle_sample_path()).unwrap();
        let batch = paddle_batch_text();
        assert!(!batch.trim().is_empty(), "sample should decode to non-empty text");

        let mut buf = Vec::new();
        stream_decode_to_writer(&model, &audio.samples, audio.sample_rate, false, &mut buf).unwrap();
        let streamed = String::from_utf8(buf).unwrap();

        assert_eq!(streamed, batch.trim());
    }

    #[test]
    fn streaming_commits_multiple_windows_before_eof() {
        let model = embedded_model();
        let audio = read_audio_file(&paddle_sample_path()).unwrap();

        let mut commits = 0usize;
        let mut acc = String::new();
        let (full, tail) = stream_decode_audio(
            &model,
            &audio.samples,
            audio.sample_rate,
            |delta| {
                commits += 1;
                acc.push_str(delta);
                Ok(())
            },
            |_| Ok(()),
        )
        .unwrap();
        acc.push_str(&tail);

        assert!(
            commits >= 2,
            "expected multiple incremental commits before EOF, got {commits}"
        );
        assert_eq!(acc, full, "concatenated deltas + tail must equal the full committed text");
    }

    #[test]
    fn streaming_morse_matches_full_text_morse() {
        let model = embedded_model();
        let audio = read_audio_file(&paddle_sample_path()).unwrap();
        let expected = text_to_morse(paddle_batch_text().trim());
        assert!(!expected.is_empty(), "sample morse should be non-empty");

        let mut buf = Vec::new();
        stream_decode_to_writer(&model, &audio.samples, audio.sample_rate, true, &mut buf).unwrap();
        let streamed = String::from_utf8(buf).unwrap();

        assert_eq!(streamed, expected);
    }

    /// Drive `TextStreamWriter` with a sequence of committed deltas plus the EOF
    /// tail, then append the caller's trailing newline.
    fn writer_output(pushes: &[&str], tail: &str) -> String {
        let mut buf = Vec::new();
        {
            let mut writer = TextStreamWriter::new(&mut buf);
            for delta in pushes {
                writer.push(delta).unwrap();
            }
            writer.finish_tail(tail).unwrap();
        }
        buf.push(b'\n');
        String::from_utf8(buf).unwrap()
    }

    #[test]
    fn text_stream_writer_trims_trailing_ws_at_eof() {
        assert_eq!(writer_output(&["  HELLO "], ""), "HELLO\n");
    }

    #[test]
    fn text_stream_writer_preserves_interior_ws() {
        assert_eq!(
            writer_output(&["HELLO ", "  WORLD "], "  "),
            "HELLO   WORLD\n"
        );
    }

    #[test]
    fn text_stream_writer_all_whitespace_is_empty() {
        assert_eq!(writer_output(&["   "], "  "), "\n");
    }
}
