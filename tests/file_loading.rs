//! FLAC/WAV file loading + end-to-end streaming decoder smoke tests.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use code_smore::file::read_audio_file;
use code_smore::ml_decoder::{CwModel, StreamingCwDecoder};

fn sample_path(rel: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(rel)
        .to_str()
        .unwrap()
        .to_string()
}

#[test]
fn flac_loading_paddle_8k_mono() {
    let audio = read_audio_file(&sample_path("sample/paddle-sample-20wpm.flac")).unwrap();
    assert_eq!(audio.sample_rate, 8000);
    assert_eq!(audio.channels, 1);
    let duration = audio.samples.len() as f64 / audio.sample_rate as f64;
    eprintln!("paddle-sample-20wpm.flac: {duration:.3}s, {} samples", audio.samples.len());
    assert!(
        (duration - 54.55).abs() < 2.0,
        "unexpected duration {duration:.3}s"
    );
}

#[test]
fn flac_loading_indirect_48k_stereo() {
    let audio = read_audio_file(&sample_path("sample/indirect-sample.flac")).unwrap();
    assert_eq!(audio.sample_rate, 48000);
    assert_eq!(audio.channels, 2);
    let duration = audio.samples.len() as f64 / audio.sample_rate as f64;
    eprintln!("indirect-sample.flac: {duration:.3}s, {} samples", audio.samples.len());
    assert!(
        (duration - 112.13).abs() < 2.0,
        "unexpected duration {duration:.3}s"
    );
}

#[test]
fn wav_loading_roundtrip() {
    // Exercise the hound WAV path with a small 16-bit mono file we write here.
    let dir = std::env::temp_dir();
    let path = dir.join("code-smore-test-tone.wav");
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 16000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(&path, spec).unwrap();
    for i in 0..16000i32 {
        writer
            .write_sample(((i as f32 * 0.05).sin() * 8000.0f32) as i16)
            .unwrap();
    }
    writer.finalize().unwrap();

    let audio = read_audio_file(path.to_str().unwrap()).unwrap();
    assert_eq!(audio.sample_rate, 16000);
    assert_eq!(audio.channels, 1);
    assert_eq!(audio.samples.len(), 16000);
    let _ = std::fs::remove_file(&path);
}

/// Run the streaming decoder end-to-end on a short prefix of each sample file
/// (resample → spectrogram → CRNN forward → greedy decode) without panicking.
#[test]
fn streaming_decoder_end_to_end() {
    let model = Arc::new(
        CwModel::from_file(&sample_path("ml/fixtures/parity_v1.bin"))
            .expect("load parity model"),
    );

    for (rel, rate) in [
        ("sample/paddle-sample-20wpm.flac", 8000.0f32),
        ("sample/indirect-sample.flac", 48000.0f32),
    ] {
        let audio = read_audio_file(&sample_path(rel)).unwrap();
        assert_eq!(audio.sample_rate as f32, rate);

        let mut decoder = StreamingCwDecoder::new(Arc::clone(&model), rate).unwrap();
        // Push a few seconds in chunks; exercise push/flush/reset without panics.
        let chunk = (rate * 0.5) as usize;
        let mut n = 0usize;
        let start = Instant::now();
        for c in audio.samples.chunks(chunk) {
            let _update = decoder.push_audio(c);
            n += c.len();
            if n >= (rate * 4.0) as usize {
                break; // enough to exercise at least one window
            }
        }
        let tail = decoder.flush();
        let _ = tail;
        decoder.reset();
        eprintln!(
            "{rel}: streamed {n} samples in {:.1} ms, committed {:?}",
            start.elapsed().as_secs_f64() * 1000.0,
            decoder.committed_text(),
        );
    }
}
