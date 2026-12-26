//! Python ↔ Rust numerical parity tests against `ml/fixtures/parity_v1.*`.
//!
//! The `.npz` fixture is stored (uncompressed), so we parse the ZIP local file
//! headers and the `.npy` array headers directly — no zip/flate2 dependency.

use std::path::Path;

use code_smore::ml_decoder::{ctc_greedy_decode, ctc_greedy_decode_text, CwModel, N_CLASSES};

fn fixture_path(rel: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(rel)
        .to_str()
        .unwrap()
        .to_string()
}

/// Extract STORED (method 0) entries from a ZIP container (the `.npz`).
///
/// NumPy writes the `.npz` with ZIP64 local headers (sizes are `0xFFFFFFFF`
/// and the real sizes live in the ZIP64 extra field), so we resolve those.
fn read_stored_zip(data: &[u8]) -> Vec<(String, Vec<u8>)> {
    let mut entries = Vec::new();
    let mut pos = 0usize;
    while pos + 30 <= data.len() {
        let sig = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap());
        if sig != 0x0403_4b50 {
            break;
        }
        let method = u16::from_le_bytes(data[pos + 8..pos + 10].try_into().unwrap());
        assert_eq!(method, 0, "npz entries are expected to be stored (uncompressed)");
        let comp_size32 = u32::from_le_bytes(data[pos + 18..pos + 22].try_into().unwrap());
        let uncomp_size32 = u32::from_le_bytes(data[pos + 22..pos + 26].try_into().unwrap());
        let name_len = u16::from_le_bytes(data[pos + 26..pos + 28].try_into().unwrap()) as usize;
        let extra_len = u16::from_le_bytes(data[pos + 28..pos + 30].try_into().unwrap()) as usize;
        let name_start = pos + 30;
        let name = std::str::from_utf8(&data[name_start..name_start + name_len])
            .unwrap()
            .to_string();
        let extra_start = name_start + name_len;
        let data_start = extra_start + extra_len;

        let size = if comp_size32 == 0xFFFF_FFFF {
            let (uncomp, comp) = zip64_sizes(
                &data[extra_start..data_start],
                uncomp_size32 == 0xFFFF_FFFF,
                comp_size32 == 0xFFFF_FFFF,
            );
            comp.or(uncomp).unwrap() as usize
        } else {
            comp_size32 as usize
        };

        let entry = data[data_start..data_start + size].to_vec();
        entries.push((name, entry));
        pos = data_start + size;
    }
    entries
}

/// Resolve the ZIP64 uncompressed/compressed sizes from an extra field.
fn zip64_sizes(extra: &[u8], need_uncomp: bool, need_comp: bool) -> (Option<u64>, Option<u64>) {
    let mut uncomp = None;
    let mut comp = None;
    let mut p = 0usize;
    while p + 4 <= extra.len() {
        let id = u16::from_le_bytes([extra[p], extra[p + 1]]);
        let len = u16::from_le_bytes([extra[p + 2], extra[p + 3]]) as usize;
        let body = &extra[p + 4..p + 4 + len];
        if id == 0x0001 {
            let mut q = 0usize;
            if need_uncomp && q + 8 <= body.len() {
                uncomp = Some(u64::from_le_bytes(body[q..q + 8].try_into().unwrap()));
                q += 8;
            }
            if need_comp && q + 8 <= body.len() {
                comp = Some(u64::from_le_bytes(body[q..q + 8].try_into().unwrap()));
            }
        }
        p += 4 + len;
    }
    (uncomp, comp)
}

/// A parsed `.npy` header: element dtype and shape.
struct Npy {
    shape: Vec<usize>,
    dtype_kind: char,
    dtype_size: usize,
    data: Vec<u8>,
}

fn parse_npy(bytes: &[u8]) -> Npy {
    assert_eq!(&bytes[..6], b"\x93NUMPY");
    let header_len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
    let header = std::str::from_utf8(&bytes[10..10 + header_len]).unwrap();

    // dtype: e.g. "descr': '<f4'" or "descr': '<i8'".
    let descr_marker = "descr': '";
    let d0 = header.find(descr_marker).unwrap() + descr_marker.len();
    let d1 = header[d0..].find('\'').unwrap() + d0;
    let descr = &header[d0..d1];
    let dtype_kind = descr.chars().nth(1).unwrap(); // '<f4' -> 'f'
    let dtype_size: usize = descr[2..].parse().unwrap();

    // shape: e.g. "shape': (129, 72)".
    let s0 = header.find("shape': (").unwrap() + "shape': (".len();
    let s1 = header[s0..].find(')').unwrap() + s0;
    let shape_str = &header[s0..s1];
    let shape: Vec<usize> = shape_str
        .split(',')
        .filter(|p| !p.trim().is_empty())
        .map(|p| p.trim().parse::<usize>().unwrap())
        .collect();

    let data = bytes[10 + header_len..].to_vec();
    Npy {
        shape,
        dtype_kind,
        dtype_size,
        data,
    }
}

fn as_f32(npy: &Npy) -> Vec<f32> {
    assert_eq!(npy.dtype_kind, 'f');
    assert_eq!(npy.dtype_size, 4);
    npy.data
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn as_i64(npy: &Npy) -> Vec<i64> {
    assert_eq!(npy.dtype_kind, 'i');
    assert_eq!(npy.dtype_size, 8);
    npy.data
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn load_npz() -> Vec<(String, Vec<u8>)> {
    let bytes = std::fs::read(fixture_path("ml/fixtures/parity_v1.npz")).unwrap();
    read_stored_zip(&bytes)
}

fn json_field<'a>(json: &'a str, key: &str) -> String {
    let needle = format!("\"{key}\": ");
    let i = json.find(&needle).unwrap() + needle.len();
    let rest = &json[i..];
    if rest.starts_with('"') {
        let v = &rest[1..];
        let j = v.find('"').unwrap();
        v[..j].to_string()
    } else {
        let j = rest.find([',', '\n']).unwrap();
        rest[..j].trim().to_string()
    }
}

#[test]
fn parity_spectrogram_logprobs_greedy() {
    let model = CwModel::from_file(&fixture_path("ml/fixtures/parity_v1.bin")).unwrap();

    let entries = load_npz();
    let get = |name: &str| entries.iter().find(|(n, _)| n == name).unwrap().1.clone();

    let pcm = parse_npy(&get("pcm.npy"));
    let spec = parse_npy(&get("spectrogram.npy"));
    let logp = parse_npy(&get("log_probs.npy"));
    let argmax = parse_npy(&get("argmax_indices.npy"));

    assert_eq!(pcm.shape, vec![6400]);
    assert_eq!(spec.shape, vec![129, 72]);
    assert_eq!(logp.shape, vec![65, 45]);
    assert_eq!(argmax.shape, vec![65]);

    let pcm = as_f32(&pcm);
    let spec_npz = as_f32(&spec);
    let logp_npz = as_f32(&logp);
    let argmax_npz = as_i64(&argmax);

    // 1) Spectrogram parity.
    let (_t, spec_rust) = model.compute_spectrogram(&pcm);
    assert_eq!(spec_rust.len(), spec_npz.len());
    let max_spec_diff = spec_rust
        .iter()
        .zip(&spec_npz)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!("max|spectrogram_diff| = {max_spec_diff:e}");
    assert!(
        max_spec_diff < 1e-4,
        "spectrogram parity failed: max diff {max_spec_diff:e}"
    );

    // 2) Log-probabilities parity.
    let (_tp, logp_rust) = model.forward_spectrogram(&spec_rust).unwrap();
    assert_eq!(logp_rust.len(), logp_npz.len());
    let max_logp_diff = logp_rust
        .iter()
        .zip(&logp_npz)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!("max|log_probs_diff| = {max_logp_diff:e}");
    assert!(
        max_logp_diff < 1e-4,
        "log_probs parity failed: max diff {max_logp_diff:e}"
    );

    // 3) Argmax indices parity.
    let argmax_rust: Vec<i64> = (0..logp_npz.len() / N_CLASSES)
        .map(|t| {
            let row = &logp_rust[t * N_CLASSES..(t + 1) * N_CLASSES];
            let mut best = 0;
            let mut best_v = f32::NEG_INFINITY;
            for (j, &v) in row.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best = j;
                }
            }
            best as i64
        })
        .collect();
    assert_eq!(argmax_rust, argmax_npz, "argmax indices mismatch");

    // 4) Greedy CTC decode == greedy_text.
    let greedy = ctc_greedy_decode_text(&logp_rust);
    let _indices = ctc_greedy_decode(&logp_rust);
    let json = std::fs::read_to_string(fixture_path("ml/fixtures/parity_v1.json")).unwrap();
    let greedy_text = json_field(&json, "greedy_text");
    eprintln!("greedy_text (rust) = {greedy:?}, greedy_text (json) = {greedy_text:?}");
    assert_eq!(greedy, greedy_text);
}

#[test]
fn release_inference_latency_6s_window() {
    let model = CwModel::from_file(&fixture_path("ml/fixtures/parity_v1.bin")).unwrap();

    // 6.0 s of 3200 Hz audio -> ~395 spectrogram frames -> ~198 output steps.
    let sr = 3200.0f32;
    let n = (6.0 * sr) as usize;
    let pcm: Vec<f32> = (0..n)
        .map(|i| 0.1 * (2.0 * std::f32::consts::PI * 700.0 * i as f32 / sr).sin())
        .collect();

    let (_t, feat) = model.compute_spectrogram(&pcm);

    // Warm-up (allocations, FFT plan, etc.).
    model.forward_spectrogram(&feat).unwrap();

    let start = std::time::Instant::now();
    let iters = 5;
    for _ in 0..iters {
        model.forward_spectrogram(&feat).unwrap();
    }
    let elapsed = start.elapsed();
    let per_window = elapsed / iters;
    eprintln!(
        "6 s spectrogram window forward pass: {:.2} ms ({} frames, {} output steps)",
        per_window.as_secs_f64() * 1000.0,
        feat.len() / 72,
        (feat.len() / 72 + 1) / 2,
    );
    assert!(per_window.as_secs_f64() < 5.0, "forward pass unexpectedly slow");
}
