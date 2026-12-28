//! Shared `receive` output plumbing: options, a text/morse/JSON sink that
//! consumes `StreamUpdate`s, and a chunk-driving loop reused by the file,
//! stdin, ALSA and PipeWire input paths.

use std::io::Write;

use anyhow::Result;

use crate::jsonfmt::{render_event, EventKind};
use crate::ml_decoder::{DecoderConfig, StreamingCwDecoder, StreamUpdate};
use crate::morse::text_to_morse;

/// `receive` output/decoder options (the ML-specific flags on `receive`).
#[derive(Clone, Debug)]
pub struct ReceiveOptions {
    pub json: bool,
    pub morse: bool,
    pub no_preview: bool,
    pub min_confidence: f32,
    pub min_snr_db: f32,
    pub idle_timeout_s: f32,
    pub click_filter: bool,
}

impl Default for ReceiveOptions {
    fn default() -> Self {
        Self {
            json: false,
            morse: false,
            no_preview: false,
            min_confidence: 0.35,
            min_snr_db: 4.0,
            idle_timeout_s: 3.0,
            click_filter: false,
        }
    }
}

impl ReceiveOptions {
    pub fn decoder_config(&self) -> DecoderConfig {
        DecoderConfig {
            idle_timeout_s: self.idle_timeout_s,
            min_confidence: self.min_confidence,
            min_snr_db: self.min_snr_db,
            no_preview: self.no_preview,
            prosigns: true,
            click_filter: self.click_filter,
        }
    }
}

/// Streaming output sink for `receive`.
///
/// * plain-text mode streams committed text verbatim (spaces preserved) and
///   prints `\n` only on `message_end` or EOF;
/// * `--morse` converts committed words to morse on the fly;
/// * `--json` emits one compact NDJSON object per line, flushed immediately.
pub struct ReceiveSink<W: Write> {
    out: W,
    json: bool,
    morse: bool,
    /// A text line is open (committed text written but no `\n` yet).
    line_open: bool,
    /// Last preview emitted (JSON only, to avoid duplicates).
    last_preview: String,
    /// Morse tokeniser state.
    current_word: String,
    wrote_word: bool,
}

impl<W: Write> ReceiveSink<W> {
    pub fn new(out: W, opts: &ReceiveOptions) -> Self {
        Self {
            out,
            json: opts.json,
            morse: opts.morse,
            line_open: false,
            last_preview: String::new(),
            current_word: String::new(),
            wrote_word: false,
        }
    }

    /// Handle a committed delta + preview + possible `message_end` from one
    /// `push_audio` update.
    pub fn on_update(&mut self, dec: &StreamingCwDecoder, update: &StreamUpdate) -> Result<()> {
        if self.json {
            if !update.preview.is_empty() && update.preview != self.last_preview {
                self.last_preview = update.preview.clone();
                let line = render_event(
                    dec.stream_time_s(),
                    EventKind::Preview(&update.preview),
                    dec.mean_confidence(),
                    update.metrics.as_ref(),
                );
                self.emit_line(&line)?;
            }
            if !update.committed.is_empty() {
                let line = render_event(
                    dec.audio_time_s(),
                    EventKind::Committed(&update.committed, dec.released(), dec.stream_time_s() as f64),
                    update.confidence,
                    update.metrics.as_ref(),
                );
                self.emit_line(&line)?;
            }
            if update.message_end {
                let line = render_event(
                    dec.audio_time_s(),
                    EventKind::End,
                    dec.mean_confidence(),
                    update.metrics.as_ref(),
                );
                self.emit_line(&line)?;
            }
            return Ok(());
        }

        if self.morse {
            self.push_morse(&update.committed)?;
        } else {
            self.push_text(&update.committed)?;
        }

        if update.message_end {
            if self.morse {
                self.flush_morse_word()?;
            }
            self.write_newline()?;
        }
        Ok(())
    }

    /// Finalise the tail committed by `flush` and emit the `end` event if the
    /// transmission ended (audio-clock `message_end` or EOF-with-open-message).
    pub fn finish(
        &mut self,
        dec: &StreamingCwDecoder,
        tail: &str,
        tail_confidence: Option<f32>,
        end: bool,
    ) -> Result<()> {
        if self.json {
            if !tail.is_empty() {
                let line = render_event(
                    dec.audio_time_s(),
                    EventKind::Committed(tail, dec.released(), dec.stream_time_s() as f64),
                    tail_confidence,
                    dec.metrics().as_ref(),
                );
                self.emit_line(&line)?;
            }
            if end {
                let line = render_event(
                    dec.audio_time_s(),
                    EventKind::End,
                    dec.mean_confidence(),
                    dec.metrics().as_ref(),
                );
                self.emit_line(&line)?;
            }
        } else if self.morse {
            self.push_morse(tail)?;
            if end {
                self.flush_morse_word()?;
                self.write_newline()?;
            }
        } else {
            self.push_text(tail)?;
            if end {
                self.write_newline()?;
            }
        }
        self.out.flush()?;
        Ok(())
    }

    fn push_text(&mut self, text: &str) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        self.out.write_all(text.as_bytes())?;
        self.out.flush()?;
        self.line_open = true;
        Ok(())
    }

    fn write_newline(&mut self) -> Result<()> {
        if self.line_open {
            self.out.write_all(b"\n")?;
            self.out.flush()?;
            self.line_open = false;
        }
        Ok(())
    }

    fn push_morse(&mut self, text: &str) -> Result<()> {
        for ch in text.chars() {
            if ch.is_whitespace() {
                self.flush_morse_word()?;
            } else {
                self.current_word.push(ch);
            }
        }
        Ok(())
    }

    fn flush_morse_word(&mut self) -> Result<()> {
        if self.current_word.is_empty() {
            return Ok(());
        }
        let morse = crate::prosign::word_to_morse(&self.current_word, text_to_morse);
        if self.wrote_word {
            self.out.write_all(b" / ")?;
        }
        self.out.write_all(morse.as_bytes())?;
        self.out.flush()?;
        self.wrote_word = true;
        self.line_open = true;
        self.current_word.clear();
        Ok(())
    }

    fn emit_line(&mut self, line: &str) -> Result<()> {
        self.out.write_all(line.as_bytes())?;
        self.out.write_all(b"\n")?;
        self.out.flush()?;
        Ok(())
    }
}

/// Drive a `StreamingCwDecoder` from a chunk source and emit through `sink`.
///
/// `next_chunk` fills `buf` with mono `f32` samples and returns the number
/// written (0 == EOF).
pub fn drive_decoder<F>(
    dec: &mut StreamingCwDecoder,
    sink: &mut ReceiveSink<impl Write>,
    mut next_chunk: F,
) -> Result<()>
where
    F: FnMut(&mut Vec<f32>) -> Result<usize>,
{
    let mut buf: Vec<f32> = Vec::new();
    loop {
        buf.clear();
        let n = next_chunk(&mut buf)?;
        if n == 0 {
            let (tail, tail_conf, end) = dec.flush();
            sink.finish(dec, &tail, tail_conf, end)?;
            return Ok(());
        }
        let update = dec.push_audio(&buf[..n]);
        sink.on_update(dec, &update)?;
    }
}

/// Convenience: build a `StreamingCwDecoder` from the receive options.
pub fn build_decoder(
    model: &std::sync::Arc<crate::ml_decoder::CwModel>,
    input_rate: f32,
    opts: &ReceiveOptions,
) -> Result<StreamingCwDecoder> {
    StreamingCwDecoder::with_config(
        std::sync::Arc::clone(model),
        input_rate,
        6.0,
        1.2,
        0.4,
        opts.decoder_config(),
    )
}
