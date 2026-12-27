use std::fs::File;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::Path;
use std::sync::Arc;

use crate::{
    fft::compute_fft_magnitude,
    fft::hann_window,
    message::Message,
    ml_decoder::CwModel,
    morse::text_to_morse,
    receive::{self, ReceiveOptions, ReceiveSink},
    resampler::downmix_to_mono,
};
use anyhow::{anyhow, bail, Result};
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

// --------------------------------------------------------------------------- //
// Streaming RIFF/WAV reader (stdin / `--file -`)
// --------------------------------------------------------------------------- //

/// Streaming input format for stdin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StdinFormat {
    Auto,
    Wav,
    S16le,
    F32le,
}

impl StdinFormat {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "auto" => Some(Self::Auto),
            "wav" => Some(Self::Wav),
            "s16le" => Some(Self::S16le),
            "f32le" => Some(Self::F32le),
            _ => None,
        }
    }
}

fn skip_bytes<R: Read>(r: &mut R, mut n: u64) -> Result<()> {
    let mut buf = [0u8; 4096];
    while n > 0 {
        let take = n.min(buf.len() as u64) as usize;
        let read = r.read(&mut buf[..take])?;
        if read == 0 {
            bail!("unexpected EOF while skipping WAV chunk");
        }
        n -= read as u64;
    }
    Ok(())
}

/// Decode one interleaved PCM sample (little-endian) to `f32`.
fn decode_sample(b: &[u8], bits: u16, is_float: bool) -> f32 {
    if is_float {
        f32::from_le_bytes([b[0], b[1], b[2], b[3]])
    } else {
        match bits {
            8 => (b[0] as i16 - 128) as f32 / 128.0,
            16 => i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0,
            24 => {
                let v = (b[0] as i32) | ((b[1] as i32) << 8) | ((b[2] as i32) << 16);
                let v = (v << 8) >> 8; // sign-extend 24-bit
                v as f32 / 8388608.0
            }
            32 => i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32 / 2147483648.0,
            _ => 0.0,
        }
    }
}

/// Decode complete interleaved frames and downmix to mono.
fn decode_frames(bytes: &[u8], channels: usize, bits: u16, is_float: bool) -> Vec<f32> {
    let bps = (bits / 8) as usize;
    let frame_bytes = bps * channels;
    if frame_bytes == 0 || bytes.len() < frame_bytes {
        return Vec::new();
    }
    let n_frames = bytes.len() / frame_bytes;
    let mut mono = Vec::with_capacity(n_frames);
    for f in 0..n_frames {
        let frame = &bytes[f * frame_bytes..(f + 1) * frame_bytes];
        let mut acc = 0.0f32;
        for c in 0..channels {
            acc += decode_sample(&frame[c * bps..(c + 1) * bps], bits, is_float);
        }
        mono.push(acc / channels as f32);
    }
    mono
}

/// A streaming RIFF/WAV reader that parses the header incrementally and yields
/// downmixed mono `f32` chunks.  Handles unknown-length (`0xFFFFFFFF` and `0`)
/// RIFF/data chunks, skips non-`fmt `/non-`data` chunks (`LIST`, `JUNK`, …) and
/// supports PCM 8/16/24/32-bit integer and 32-bit float.
struct RiffWavStream<R: Read> {
    reader: BufReader<R>,
    sample_rate: u32,
    channels: u16,
    bits: u16,
    is_float: bool,
    data_remaining: u64,
    carry: Vec<u8>,
}

impl<R: Read> RiffWavStream<R> {
    fn open(reader: R) -> Result<Self> {
        let mut reader = BufReader::new(reader);

        let mut hdr = [0u8; 12];
        reader
            .read_exact(&mut hdr)
            .map_err(|e| anyhow!("failed to read RIFF header from stream: {e}"))?;
        if &hdr[0..4] != b"RIFF" {
            bail!("stdin is not a RIFF/WAV stream");
        }
        if &hdr[8..12] != b"WAVE" {
            bail!("RIFF stream is not WAVE audio");
        }

        let mut sample_rate = 0u32;
        let mut channels = 0u16;
        let mut bits = 0u16;
        let mut is_float = false;
        let mut fmt_found = false;

        loop {
            let mut ch = [0u8; 8];
            if reader.read_exact(&mut ch).is_err() {
                bail!("unexpected EOF in WAV chunk headers");
            }
            let id = [ch[0], ch[1], ch[2], ch[3]];
            let size = u32::from_le_bytes([ch[4], ch[5], ch[6], ch[7]]);
            match &id {
                b"fmt " => {
                    let size = size as usize;
                    if size < 16 {
                        bail!("WAV fmt chunk too short ({size} bytes)");
                    }
                    let mut f = vec![0u8; size];
                    reader.read_exact(&mut f)?;
                    let audio_format = u16::from_le_bytes([f[0], f[1]]);
                    channels = u16::from_le_bytes([f[2], f[3]]);
                    sample_rate = u32::from_le_bytes([f[4], f[5], f[6], f[7]]);
                    bits = u16::from_le_bytes([f[14], f[15]]);
                    if audio_format == 1 {
                        is_float = false;
                    } else if audio_format == 3 {
                        is_float = true;
                    } else {
                        bail!("unsupported WAV audio format {audio_format} (expected 1=PCM or 3=float)");
                    }
                    fmt_found = true;
                }
                b"data" => {
                    if !fmt_found {
                        bail!("WAV data chunk appeared before fmt chunk");
                    }
                    if channels == 0 || bits == 0 {
                        bail!("WAV fmt chunk missing channel/bit-depth info");
                    }
                    let data_remaining = if size == 0 || size == 0xFFFF_FFFF {
                        u64::MAX
                    } else {
                        size as u64
                    };
                    return Ok(Self {
                        reader,
                        sample_rate,
                        channels,
                        bits,
                        is_float,
                        data_remaining,
                        carry: Vec::new(),
                    });
                }
                _ => {
                    // Skip unknown chunks (word-aligned).
                    let skip = size as u64 + (size as u64 & 1);
                    skip_bytes(&mut reader, skip)?;
                }
            }
        }
    }

    fn read_chunk(&mut self, out: &mut Vec<f32>) -> Result<usize> {
        const CHUNK: usize = 16_384;
        let bps = (self.bits / 8) as usize;
        let frame_bytes = bps * self.channels as usize;

        loop {
            // Decode as soon as at least one complete frame is buffered.
            let used = (self.carry.len() / frame_bytes) * frame_bytes;
            if used > 0 {
                let mono = decode_frames(
                    &self.carry[..used],
                    self.channels as usize,
                    self.bits,
                    self.is_float,
                );
                self.carry.drain(..used);
                out.extend_from_slice(&mono);
                return Ok(mono.len());
            }

            // Refill (respecting the declared data chunk length).
            let mut want = CHUNK;
            if self.data_remaining != u64::MAX {
                if self.data_remaining == 0 {
                    return Ok(0); // data chunk fully consumed
                }
                want = want.min(self.data_remaining as usize);
            }
            let mut buf = vec![0u8; want];
            let n = self.reader.read(&mut buf)?;
            if n == 0 {
                return Ok(0); // true EOF
            }
            if self.data_remaining != u64::MAX {
                self.data_remaining -= n as u64;
            }
            self.carry.extend_from_slice(&buf[..n]);
        }
    }
}

/// Streaming raw (headerless) PCM reader, `s16le` or `f32le`, downmixed to mono.
struct RawPcmStream<R: Read> {
    reader: BufReader<R>,
    is_float: bool,
    channels: usize,
    carry: Vec<u8>,
}

impl<R: Read> RawPcmStream<R> {
    fn new(reader: R, is_float: bool, channels: usize) -> Self {
        Self {
            reader: BufReader::new(reader),
            is_float,
            channels: channels.max(1),
            carry: Vec::new(),
        }
    }

    fn read_chunk(&mut self, out: &mut Vec<f32>) -> Result<usize> {
        const CHUNK: usize = 16_384;
        let bps = if self.is_float { 4 } else { 2 };
        let frame_bytes = bps * self.channels;

        let mut buf = [0u8; CHUNK];
        loop {
            // Decode as soon as at least one complete frame is buffered.
            let used = (self.carry.len() / frame_bytes) * frame_bytes;
            if used > 0 {
                let mono = decode_frames(
                    &self.carry[..used],
                    self.channels,
                    if self.is_float { 32 } else { 16 },
                    self.is_float,
                );
                self.carry.drain(..used);
                out.extend_from_slice(&mono);
                return Ok(mono.len());
            }

            let n = self.reader.read(&mut buf)?;
            if n == 0 {
                return Ok(0); // true EOF
            }
            self.carry.extend_from_slice(&buf[..n]);
        }
    }
}

// --------------------------------------------------------------------------- //
// Plain streaming decoders (parity path, used by tests)
// --------------------------------------------------------------------------- //

/// Drive `StreamingCwDecoder` over `samples` (mono, `sample_rate` Hz) in
/// input-rate chunks.  `on_commit` is invoked for every delta committed by
/// `push_audio`, and `on_preview` whenever the live preview changes.  Returns
/// the full committed text plus the text committed by the final `flush()`.
#[cfg(test)]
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
    let mut decoder =
        crate::ml_decoder::StreamingCwDecoder::new(Arc::clone(model), sample_rate as f32)?;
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
    let (tail, _tail_conf, _tail_end) = decoder.flush();
    Ok((decoder.committed_text().to_string(), tail))
}

/// Streams the plain-text decode to `out`, trimming leading whitespace before
/// the first non-space character and flushing after every committed delta so
/// text appears live.
#[cfg(test)]
struct TextStreamWriter<'a, W: Write> {
    out: &'a mut W,
    started: bool,
    pending_ws: String,
}

#[cfg(test)]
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

/// Incrementally converts committed text to `--morse`.
#[cfg(test)]
struct MorseStreamer<'a, W: Write> {
    out: &'a mut W,
    current_word: String,
    wrote_word: bool,
}

#[cfg(test)]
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

/// Stream the ML decode of `samples` to `out` as text or `--morse` (parity
/// path).  No trailing newline is written.
#[cfg(test)]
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

// --------------------------------------------------------------------------- //
// `receive` entry points (ML + legacy)
// --------------------------------------------------------------------------- //

fn print_file_info(audio: &AudioData, json: bool) {
    if json {
        log::info!("Sample rate: {} Hz", audio.sample_rate);
        log::info!("Channels: {}", audio.channels);
        log::info!(
            "Duration: {:.1} s",
            audio.samples.len() as f64 / audio.sample_rate as f64
        );
    } else {
        println!("Sample rate: {} Hz", audio.sample_rate);
        println!("Channels: {}", audio.channels);
        println!(
            "Duration: {:.1} s",
            audio.samples.len() as f64 / audio.sample_rate as f64
        );
    }
}

/// Stream an in-memory mono clip through the ML decoder, emitting text/morse/
/// JSON via `sink`.
fn stream_samples(
    model: &Arc<CwModel>,
    samples: &[f32],
    sample_rate: u32,
    opts: &ReceiveOptions,
    sink: &mut ReceiveSink<impl Write>,
) -> Result<()> {
    let mut dec = receive::build_decoder(model, sample_rate as f32, opts)?;
    let chunk = ((sample_rate as f32) * 0.5) as usize;
    let chunk = chunk.max(1024);
    let mut pos = 0usize;
    receive::drive_decoder(&mut dec, sink, |buf| {
        if pos >= samples.len() {
            return Ok(0);
        }
        let end = (pos + chunk).min(samples.len());
        buf.extend_from_slice(&samples[pos..end]);
        let n = end - pos;
        pos = end;
        Ok(n)
    })
}

/// `receive --file PATH` (ML path).  `PATH == "-"` reads a streaming WAV from
/// stdin.
fn receive_file_ml(file_name: &str, model: &Arc<CwModel>, opts: &ReceiveOptions) -> Result<()> {
    let stdout = io::stdout();
    let mut out = stdout.lock();

    if file_name == "-" {
        let mut sink = ReceiveSink::new(&mut out, opts);
        receive_stdin_ml_impl(StdinFormat::Auto, 48000, 1, model, opts, &mut sink)?;
        out.flush()?;
        return Ok(());
    }

    let mut sink = ReceiveSink::new(&mut out, opts);
    let audio = read_audio_file(file_name)?;
    print_file_info(&audio, opts.json);
    stream_samples(model, &audio.samples, audio.sample_rate, opts, &mut sink)?;
    out.flush()?;
    Ok(())
}

/// `receive --file -` / `receive --stdin` (ML path).
pub fn receive_stdin(
    format: StdinFormat,
    rate: u32,
    channels: u16,
    model: &Arc<CwModel>,
    opts: &ReceiveOptions,
) -> Result<()> {
    let stdout = io::stdout();
    let mut out = stdout.lock();
    let mut sink = ReceiveSink::new(&mut out, opts);
    receive_stdin_ml_impl(format, rate, channels, model, opts, &mut sink)?;
    out.flush()?;
    Ok(())
}

/// Core streaming-stdin driver (used by both `receive --file -` and `receive
/// --stdin`).
fn receive_stdin_ml_impl<W: Write>(
    format: StdinFormat,
    rate: u32,
    channels: u16,
    model: &Arc<CwModel>,
    opts: &ReceiveOptions,
    sink: &mut ReceiveSink<W>,
) -> Result<()> {
    let stdin = io::stdin();
    let mut reader = BufReader::new(stdin.lock());

    let is_wav = match format {
        StdinFormat::Wav => true,
        StdinFormat::S16le | StdinFormat::F32le => false,
        StdinFormat::Auto => {
            let buf = reader.fill_buf()?;
            buf.len() >= 4 && &buf[0..4] == b"RIFF"
        }
    };

    if is_wav {
        let wav = RiffWavStream::open(reader)?;
        log::info!("Sample rate: {} Hz", wav.sample_rate);
        log::info!("Channels: {}", wav.channels);
        let mut dec = receive::build_decoder(model, wav.sample_rate as f32, opts)?;
        let mut wav = wav;
        receive::drive_decoder(&mut dec, sink, |buf| wav.read_chunk(buf))?;
    } else {
        let (is_float, sample_rate, channels) = match format {
            StdinFormat::F32le => (true, rate, channels),
            StdinFormat::S16le => (false, rate, channels),
            StdinFormat::Auto => (false, rate, channels),
            StdinFormat::Wav => unreachable!(),
        };
        log::info!("Sample rate: {} Hz", sample_rate);
        log::info!("Channels: {}", channels);
        let mut raw = RawPcmStream::new(reader, is_float, channels as usize);
        let mut dec = receive::build_decoder(model, sample_rate as f32, opts)?;
        receive::drive_decoder(&mut dec, sink, |buf| raw.read_chunk(buf))?;
    }
    Ok(())
}

/// `receive --file PATH`.
///
/// Uses the ML decoder when `model` is `Some`, otherwise the legacy FFT
/// decoder.  `opts` carries the ML-specific flags (`--json`, `--morse`,
/// `--no-preview`, `--min-confidence`, `--min-snr-db`, `--idle-timeout`).
#[allow(clippy::too_many_arguments)]
pub fn listen_to_file(
    file_name: &str,
    tone_freq: f32,
    _bandwidth: f32,
    threshold: f32,
    dot_duration: u32,
    model: Option<Arc<CwModel>>,
    opts: &ReceiveOptions,
) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(model) = &model {
        return receive_file_ml(file_name, model, opts)
            .map_err(|e| -> Box<dyn std::error::Error> { e.into() });
    }

    // Legacy FFT threshold decoder.
    if file_name == "-" {
        return Err(anyhow!("--file - (stdin) requires the ML decoder").into());
    }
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
                        content: if opts.morse {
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

    // --------------------------------------------------------------------- //
    // Streaming RIFF/WAV + raw PCM reader tests
    // --------------------------------------------------------------------- //

    fn wav_header_bytes(
        sample_rate: u32,
        channels: u16,
        bits: u16,
        is_float: bool,
        data_len: u32,
        unknown_data_len: bool,
    ) -> Vec<u8> {
        let audio_format: u16 = if is_float { 3 } else { 1 };
        let block_align = channels * (bits / 8);
        let byte_rate = sample_rate * block_align as u32;

        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        let riff_size = if unknown_data_len {
            0xFFFF_FFFFu32
        } else {
            36 + data_len
        };
        out.extend_from_slice(&riff_size.to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&audio_format.to_le_bytes());
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&sample_rate.to_le_bytes());
        out.extend_from_slice(&byte_rate.to_le_bytes());
        out.extend_from_slice(&block_align.to_le_bytes());
        out.extend_from_slice(&bits.to_le_bytes());
        out.extend_from_slice(b"data");
        let data_field = if unknown_data_len { 0xFFFF_FFFFu32 } else { data_len };
        out.extend_from_slice(&data_field.to_le_bytes());
        out
    }

    fn s16le_bytes(samples: &[i16]) -> Vec<u8> {
        samples
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect()
    }

    #[test]
    fn riff_wav_reader_16bit_mono_unknown_length() {
        let data: Vec<i16> = (0..1000).map(|i| (i as f32).sin() as i16).collect();
        let mut bytes = wav_header_bytes(16000, 1, 16, false, data.len() as u32 * 2, true);
        bytes.extend_from_slice(&s16le_bytes(&data));

        let mut reader = RiffWavStream::open(&bytes[..]).unwrap();
        assert_eq!(reader.sample_rate, 16000);
        assert_eq!(reader.channels, 1);
        let mut out = Vec::new();
        let mut total = 0usize;
        loop {
            let n = reader.read_chunk(&mut out).unwrap();
            total += n;
            if n == 0 {
                break;
            }
        }
        assert_eq!(total, 1000);
        assert_eq!(out.len(), 1000);
        // Spot-check a decoded sample.
        assert!((out[0] - (data[0] as f32 / 32768.0)).abs() < 1e-6);
    }

    #[test]
    fn riff_wav_reader_16bit_stereo_downmix() {
        // Left = 1000, right = 0 in each frame -> mono should be 500.
        let data: Vec<i16> = (0..64).flat_map(|_| [1000i16, 0i16]).collect();
        let mut bytes = wav_header_bytes(8000, 2, 16, false, data.len() as u32 * 2, true);
        bytes.extend_from_slice(&s16le_bytes(&data));

        let mut reader = RiffWavStream::open(&bytes[..]).unwrap();
        assert_eq!(reader.channels, 2);
        let mut out = Vec::new();
        let mut n = 0usize;
        loop {
            let r = reader.read_chunk(&mut out).unwrap();
            n += r;
            if r == 0 {
                break;
            }
        }
        assert_eq!(n, 64);
        assert_eq!(out.len(), 64);
        assert!((out[0] - (500.0 / 32768.0)).abs() < 1e-6);
    }

    #[test]
    fn riff_wav_reader_f32() {
        let data: Vec<f32> = (0..256).map(|i| (i as f32) * 0.001).collect();
        let mut bytes = wav_header_bytes(48000, 1, 32, true, data.len() as u32 * 4, false);
        for s in &data {
            bytes.extend_from_slice(&s.to_le_bytes());
        }

        let mut reader = RiffWavStream::open(&bytes[..]).unwrap();
        assert!(reader.is_float);
        let mut out = Vec::new();
        loop {
            let r = reader.read_chunk(&mut out).unwrap();
            if r == 0 {
                break;
            }
        }
        assert_eq!(out.len(), 256);
        assert!((out[255] - data[255]).abs() < 1e-7);
    }

    #[test]
    fn riff_wav_skips_junk_and_list_chunks() {
        let data: Vec<i16> = (0..32).map(|_| 500i16).collect();
        let bytes = wav_header_bytes(8000, 1, 16, false, data.len() as u32 * 2, false);
        // Insert a JUNK chunk before the data chunk by re-building the header.
        let mut full = Vec::new();
        full.extend_from_slice(&bytes[..36]); // RIFF + fmt (through fmt chunk)
        full.extend_from_slice(b"JUNK");
        full.extend_from_slice(&4u32.to_le_bytes());
        full.extend_from_slice(&[0u8; 4]);
        full.extend_from_slice(b"data");
        full.extend_from_slice(&(data.len() as u32 * 2).to_le_bytes());
        full.extend_from_slice(&s16le_bytes(&data));

        let mut reader = RiffWavStream::open(&full[..]).unwrap();
        let mut out = Vec::new();
        loop {
            let r = reader.read_chunk(&mut out).unwrap();
            if r == 0 {
                break;
            }
        }
        assert_eq!(out.len(), 32);
    }

    #[test]
    fn raw_pcm_s16le_and_f32le() {
        // s16le
        let data: Vec<i16> = (0..64).map(|i| (i as f32).sin() as i16).collect();
        let bytes = s16le_bytes(&data);
        let mut raw = RawPcmStream::new(&bytes[..], false, 1);
        let mut out = Vec::new();
        loop {
            let r = raw.read_chunk(&mut out).unwrap();
            if r == 0 {
                break;
            }
        }
        assert_eq!(out.len(), 64);

        // f32le
        let fdata: Vec<f32> = (0..64).map(|i| i as f32 * 0.01).collect();
        let mut fbytes = Vec::new();
        for s in &fdata {
            fbytes.extend_from_slice(&s.to_le_bytes());
        }
        let mut fraw = RawPcmStream::new(&fbytes[..], true, 1);
        let mut fout = Vec::new();
        loop {
            let r = fraw.read_chunk(&mut fout).unwrap();
            if r == 0 {
                break;
            }
        }
        assert_eq!(fout.len(), 64);
        assert!((fout[5] - fdata[5]).abs() < 1e-7);
    }

    /// RST / `tone_hz` / `wpm` / `snr_db` estimation on the 20 WPM paddle
    /// sample: tone near 660 Hz, WPM near 18–21, `rst` starts with `5` and ends
    /// with `9`.
    #[test]
    fn rst_metrics_paddle_sample() {
        let model = embedded_model();
        let audio = read_audio_file(&paddle_sample_path()).unwrap();

        let opts = ReceiveOptions::default();
        let mut dec = crate::ml_decoder::StreamingCwDecoder::with_config(
            model,
            audio.sample_rate as f32,
            6.0,
            1.2,
            0.4,
            opts.decoder_config(),
        )
        .unwrap();
        let chunk = ((audio.sample_rate as f32) * 0.5) as usize;
        for c in audio.samples.chunks(chunk.max(1)) {
            dec.push_audio(c);
        }
        dec.flush();

        let metrics = dec.metrics().expect("paddle sample should yield signal metrics");
        eprintln!(
            "paddle metrics: tone={:?} snr={:?} wpm={:?} rst={:?}",
            metrics.tone_hz, metrics.snr_db, metrics.wpm, metrics.rst
        );

        let tone = metrics.tone_hz.expect("tone_hz");
        assert!(
            (tone - 660.0).abs() < 60.0,
            "tone_hz {tone} not near 660 Hz"
        );
        let wpm = metrics.wpm.expect("wpm");
        assert!((18..=21).contains(&wpm), "wpm {wpm} not in 18..=21");
        assert!(metrics.snr_db.is_some(), "snr_db should be estimated");
        let rst = metrics.rst.as_deref().unwrap_or("");
        assert!(rst.starts_with('5'), "rst {rst:?} should start with 5");
        assert!(rst.ends_with('9'), "rst {rst:?} should end with 9");
    }

    /// A `Read` adapter that returns at most one byte per call, to prove the
    /// streaming readers never return premature EOF on a short pipe read.
    struct OneByteReader<R: Read>(R);

    impl<R: Read> Read for OneByteReader<R> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            if buf.is_empty() {
                return Ok(0);
            }
            self.0.read(&mut buf[..1])
        }
    }

    #[test]
    fn stdin_readers_no_premature_eof_one_byte() {
        // Streaming WAV (0xFFFFFFFF data length), 16-bit mono.
        let data: Vec<i16> = (0..1000).map(|i| (i as f32).sin() as i16).collect();
        let mut bytes = wav_header_bytes(16000, 1, 16, false, data.len() as u32 * 2, true);
        bytes.extend_from_slice(&s16le_bytes(&data));

        let mut wav = RiffWavStream::open(OneByteReader(&bytes[..])).unwrap();
        let mut out = Vec::new();
        loop {
            let n = wav.read_chunk(&mut out).unwrap();
            if n == 0 {
                break;
            }
        }
        assert_eq!(out.len(), 1000, "WAV reader hit premature EOF");

        // Raw s16le.
        let bytes = s16le_bytes(&data);
        let mut raw = RawPcmStream::new(OneByteReader(&bytes[..]), false, 1);
        let mut out = Vec::new();
        loop {
            let n = raw.read_chunk(&mut out).unwrap();
            if n == 0 {
                break;
            }
        }
        assert_eq!(out.len(), 1000, "raw s16le reader hit premature EOF");
    }
}
