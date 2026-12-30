//! Integration tests for `code_smore::sim` and CLI `receive --sim`.

use std::io::{BufRead, BufReader, Read};
use std::process::{Command, Stdio};
use std::sync::Arc;

use code_smore::ml_decoder::{CwModel, StreamingCwDecoder};
use code_smore::receive::ReceiveOptions;
use code_smore::sim::{BandSim, SimPreset};

#[test]
fn sim_determinism_and_bounds_across_presets() {
    let mut a = BandSim::new(16_000, SimPreset::Normal, 12345);
    let mut b = BandSim::new(16_000, SimPreset::Normal, 12345);

    let mut fa = vec![0.0f32; 16_000];
    let mut fb = vec![0.0f32; 16_000];
    a.fill_f32(&mut fa);
    b.fill_f32(&mut fb);
    assert_eq!(fa, fb, "f32 streams must be bit-identical for identical seeds");

    let mut ia = vec![0i16; 16_000];
    let mut ib = vec![0i16; 16_000];
    a.fill_i16(&mut ia);
    b.fill_i16(&mut ib);
    assert_eq!(ia, ib, "i16 streams must be bit-identical for identical seeds");

    let mut sim = BandSim::new(16_000, SimPreset::Quiet, 777);
    let mut chunk = vec![0.0f32; 8_000];
    for preset in [
        SimPreset::Quiet,
        SimPreset::Normal,
        SimPreset::Busy,
        SimPreset::Dx,
        SimPreset::Normal,
    ] {
        sim.set_preset(preset);
        assert_eq!(sim.preset(), preset);
        for _ in 0..8 {
            sim.fill_f32(&mut chunk);
            for &s in &chunk {
                assert!(s.is_finite(), "non-finite sample in preset {preset}");
                assert!(
                    s.abs() <= 0.9801,
                    "sample {s} exceeded soft-limiter bound in preset {preset}"
                );
            }
        }
    }
}

#[test]
fn quiet_preset_decodes_qso_through_streaming_ml_decoder() {
    let model = Arc::new(CwModel::embedded().expect("load embedded CW model"));
    let opts = ReceiveOptions {
        no_preview: true,
        ..Default::default()
    };
    let mut dec = StreamingCwDecoder::with_config(
        model,
        16_000.0,
        6.0,
        1.2,
        0.4,
        opts.decoder_config(),
    )
    .expect("create streaming decoder");

    let mut sim = BandSim::new(16_000, SimPreset::Quiet, 42);
    let mut buf = vec![0.0f32; 1_600]; // 100 ms chunks
    let mut decoded = String::new();

    for _ in 0..200 {
        // 20 seconds
        sim.fill_f32(&mut buf);
        let update = dec.push_audio(&buf);
        decoded.push_str(&update.committed);
    }
    let (tail, _, _) = dec.flush();
    decoded.push_str(&tail);

    let trimmed = decoded.trim();
    eprintln!("Quiet 20s ML decode (seed 42): {trimmed:?}");
    assert!(
        trimmed.contains("CQ") && trimmed.contains("DE"),
        "expected CQ and DE in Quiet decode, got: {trimmed:?}"
    );
    // At least one callsign token (alphanumeric containing both a letter and a digit).
    let has_callsign = trimmed.split_whitespace().any(|w| {
        w.len() >= 3
            && w.chars().any(|c| c.is_ascii_alphabetic())
            && w.chars().any(|c| c.is_ascii_digit())
    });
    assert!(
        has_callsign,
        "expected a decoded callsign in Quiet decode, got: {trimmed:?}"
    );
}

#[test]
fn cli_receive_sim_defaults_to_quiet_preset() {
    assert_eq!(SimPreset::default(), SimPreset::Quiet);
    let bin = env!("CARGO_BIN_EXE_code-smore");

    // Default `receive --sim` (without --sim-preset) must match `--sim-preset quiet`.
    let out_default = Command::new(bin)
        .args([
            "receive",
            "--sim",
            "--sim-seed",
            "42",
            "--sim-duration",
            "18",
            "--no-preview",
        ])
        .output()
        .expect("run code-smore receive --sim with default preset");
    assert!(
        out_default.status.success(),
        "default --sim failed: status={:?} stderr={}",
        out_default.status,
        String::from_utf8_lossy(&out_default.stderr)
    );
    let default_stdout = String::from_utf8(out_default.stdout).expect("valid utf8 stdout");

    let out_quiet = Command::new(bin)
        .args([
            "receive",
            "--sim",
            "--sim-preset",
            "quiet",
            "--sim-seed",
            "42",
            "--sim-duration",
            "18",
            "--no-preview",
        ])
        .output()
        .expect("run code-smore receive --sim --sim-preset quiet");
    assert!(out_quiet.status.success());
    let quiet_stdout = String::from_utf8(out_quiet.stdout).expect("valid utf8 stdout");

    assert_eq!(
        default_stdout, quiet_stdout,
        "default --sim output should match explicit --sim-preset quiet"
    );
    assert!(
        default_stdout.contains("CQ") && default_stdout.contains("DE"),
        "expected clean unlocked QSO copy from default --sim, got: {default_stdout:?}"
    );
}

#[test]
fn cli_receive_sim_plain_and_json_modes() {
    let bin = env!("CARGO_BIN_EXE_code-smore");

    // Plain-text mode.
    let out = Command::new(bin)
        .args([
            "receive",
            "--sim",
            "--sim-preset",
            "quiet",
            "--sim-seed",
            "42",
            "--sim-duration",
            "18",
            "--no-preview",
        ])
        .output()
        .expect("run code-smore receive --sim");
    assert!(
        out.status.success(),
        "plain --sim failed: status={:?} stderr={}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).expect("valid utf8 stdout");
    eprintln!("CLI plain output: {:?}", stdout.trim());
    assert!(
        stdout.contains("CQ") && stdout.contains("DE"),
        "expected decoded CW text with CQ and DE, got: {stdout:?}"
    );

    // NDJSON mode.
    let out_json = Command::new(bin)
        .args([
            "receive",
            "--sim",
            "--sim-preset",
            "quiet",
            "--sim-seed",
            "42",
            "--sim-duration",
            "18",
            "--no-preview",
            "--json",
        ])
        .output()
        .expect("run code-smore receive --sim --json");
    assert!(
        out_json.status.success(),
        "json --sim failed: status={:?} stderr={}",
        out_json.status,
        String::from_utf8_lossy(&out_json.stderr)
    );
    let json_stdout = String::from_utf8(out_json.stdout).expect("valid utf8 json stdout");
    let lines: Vec<&str> = json_stdout.lines().filter(|l| !l.trim().is_empty()).collect();
    assert!(!lines.is_empty(), "expected NDJSON events from --sim --json");
    for line in &lines {
        assert!(
            line.starts_with('{') && line.ends_with('}'),
            "expected JSON object line, got: {line:?}"
        );
        assert!(
            line.contains("\"t\":"),
            "expected \"t\" timestamp field in NDJSON line: {line:?}"
        );
    }
    let joined = lines.join("\n");
    assert!(
        joined.contains("\"committed\":") && joined.contains("CQ"),
        "expected committed NDJSON events with CQ, got:\n{joined}"
    );
}

#[test]
fn cli_receive_sim_flag_conflicts_and_validation() {
    let bin = env!("CARGO_BIN_EXE_code-smore");

    // --sim conflicts with --stdin
    let out = Command::new(bin)
        .args(["receive", "--sim", "--stdin"])
        .output()
        .expect("run conflicting flags");
    assert!(!out.status.success());

    // --sim-duration must be > 0
    let out = Command::new(bin)
        .args(["receive", "--sim", "--sim-duration", "0"])
        .output()
        .expect("run zero duration");
    assert!(!out.status.success());

    // --sim rejects --legacy-decoder with clear error
    let out = Command::new(bin)
        .args([
            "--legacy-decoder",
            "receive",
            "--sim",
            "--sim-duration",
            "1",
        ])
        .output()
        .expect("run sim with legacy decoder");
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("ML decoder"),
        "expected ML decoder message, got: {stderr:?}"
    );
}

#[test]
fn cli_receive_sim_json_exits_zero_silently_on_broken_pipe() {
    let bin = env!("CARGO_BIN_EXE_code-smore");

    let mut child = Command::new(bin)
        .args([
            "--log",
            "error",
            "receive",
            "--sim",
            "--sim-preset",
            "quiet",
            "--sim-seed",
            "42",
            "--sim-duration",
            "30",
            "--no-preview",
            "--json",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn code-smore receive --sim --json");

    let mut stdout = BufReader::new(child.stdout.take().expect("child stdout"));
    let mut first_line = String::new();
    let n = stdout.read_line(&mut first_line).expect("read first JSON line");
    assert!(n > 0 && first_line.trim().starts_with('{'), "got: {first_line:?}");
    // Close stdout after the first line to trigger BrokenPipe on the child.
    drop(stdout);

    let mut stderr_str = String::new();
    child
        .stderr
        .take()
        .expect("child stderr")
        .read_to_string(&mut stderr_str)
        .expect("read stderr");
    let status = child.wait().expect("wait for child");

    assert!(
        status.success(),
        "expected exit 0 on BrokenPipe, got {status:?}, stderr={stderr_str:?}"
    );
    assert!(
        stderr_str.is_empty(),
        "expected empty stderr on BrokenPipe, got {stderr_str:?}"
    );
}

#[test]
fn cli_receive_sim_no_noise_decodes_cleanly() {
    let bin = env!("CARGO_BIN_EXE_code-smore");

    let out = Command::new(bin)
        .args([
            "receive",
            "--sim",
            "--sim-preset",
            "quiet",
            "--sim-seed",
            "42",
            "--sim-duration",
            "18",
            "--sim-no-noise",
            "--no-preview",
        ])
        .output()
        .expect("run code-smore receive --sim --sim-no-noise");
    assert!(
        out.status.success(),
        "--sim-no-noise failed: status={:?} stderr={}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).expect("valid utf8 stdout");
    assert!(
        stdout.contains("CQ") && stdout.contains("DE"),
        "expected clean CW copy with --sim-no-noise, got: {stdout:?}"
    );
}
