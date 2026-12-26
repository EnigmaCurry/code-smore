"""Evaluate a CW CRNN checkpoint (or exported .bin) on WAV/FLAC recordings.

Loads audio with soundfile (falling back to ffmpeg), cleanly resamples to
3200 Hz with scipy ``resample_poly``, decodes with streaming sliding-window
posterior stitching, and reports CER / WER / RTF per file against a JSON
manifest.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from typing import Callable, Optional

import numpy as np
import torch

from . import export, spec
from . import model as model_mod
from .metrics import cer, wer

try:
    import soundfile as sf
except Exception:  # pragma: no cover - soundfile is a declared dependency
    sf = None
from scipy.signal import resample_poly


# --------------------------------------------------------------------------- #
# Audio loading
# --------------------------------------------------------------------------- #
def _resample_to(data: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    if sr == target_sr:
        return data
    up, down = target_sr, sr
    g = math.gcd(up, down)
    up, down = up // g, down // g
    return resample_poly(data, up, down).astype(np.float32)


def _load_ffmpeg(path: str) -> tuple[np.ndarray, int]:
    cmd = [
        "ffmpeg", "-v", "error", "-i", path,
        "-f", "f32le", "-ac", "1", "-ar", str(spec.SR), "-",
    ]
    out = subprocess.run(cmd, capture_output=True, check=True)
    return np.frombuffer(out.stdout, dtype=np.float32).copy(), spec.SR


def load_audio(path: str, target_sr: int = spec.SR) -> np.ndarray:
    """Read any WAV/FLAC into mono float32 at ``target_sr`` (default 3200)."""
    if sf is not None:
        try:
            data, sr = sf.read(path, dtype="float32", always_2d=False)
        except Exception:
            data, sr = _load_ffmpeg(path)
    else:
        data, sr = _load_ffmpeg(path)
    if data.ndim == 2:
        data = data.mean(axis=1)
    data = np.asarray(data, dtype=np.float32)
    return _resample_to(data, int(sr), target_sr)


def load_manifest(path: str) -> list[dict]:
    """Load a manifest JSON: a list of ``{"audio": path, "text": "..."}``.

    Tolerates ``file``/``path``/``wav`` for the audio key and ``text``/``ref``/
    ``reference``/``transcript`` for the ground-truth key, and a wrapping dict
    with a ``samples``/``files``/``items`` list.
    """
    with open(path) as f:
        m = json.load(f)
    if isinstance(m, dict):
        m = m.get("samples") or m.get("files") or m.get("items") or list(m.values())
    out = []
    for item in m:
        audio = item.get("audio") or item.get("file") or item.get("path") or item.get("wav")
        text = (
            item.get("text") or item.get("ref") or item.get("reference")
            or item.get("transcript") or ""
        )
        if audio:
            out.append({"audio": str(audio), "text": str(text)})
    return out


# --------------------------------------------------------------------------- #
# Model loading / decoding
# --------------------------------------------------------------------------- #
def load_model(path: str, device: str = "cpu") -> torch.nn.Module:
    """Load a ``.pt`` checkpoint (train.py format) or exported ``.bin``."""
    if str(path).endswith(".bin"):
        model = export.load_bin(path)
    else:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model = model_mod.CwCrnnCtc()
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        model.load_state_dict(state)
        model = export.fold_batchnorm(model)
    return model.to(device).eval()


def model_logits_fn(model: torch.nn.Module, device: str) -> Callable[[np.ndarray], np.ndarray]:
    def fn(feats: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(np.asarray(feats, dtype=np.float32)).unsqueeze(0).unsqueeze(0).to(device)
        with torch.no_grad():
            lp = model(x)[0].cpu().numpy()
        return lp

    return fn


def decode_pcm(
    model: torch.nn.Module,
    pcm: np.ndarray,
    device: str = "cpu",
    streaming: bool = True,
    window_s: float = 6.0,
    guard_s: float = 1.2,
) -> str:
    fn = model_logits_fn(model, device)
    if streaming:
        lp = spec.streaming_decode(fn, pcm, window_s, guard_s)
    else:
        lp = fn(spec.compute_spectrogram(pcm))
    return spec.ctc_greedy_decode_text(lp)


# --------------------------------------------------------------------------- #
# Manifest evaluation
# --------------------------------------------------------------------------- #
def evaluate_manifest(
    model: torch.nn.Module,
    manifest: list[dict],
    device: str = "cpu",
    streaming: bool = True,
) -> tuple[dict, list[dict]]:
    results = []
    for item in manifest:
        t0 = time.time()
        pcm = load_audio(item["audio"])
        hyp = decode_pcm(model, pcm, device, streaming)
        elapsed = time.time() - t0
        audio_s = len(pcm) / spec.SR
        results.append(
            {
                "audio": item["audio"],
                "ref": item["text"],
                "hyp": hyp,
                "cer": cer(item["text"], hyp),
                "wer": wer(item["text"], hyp),
                "audio_s": audio_s,
                "elapsed_s": elapsed,
                "rtf": elapsed / audio_s if audio_s > 0 else 0.0,
            }
        )
    n = len(results)
    agg = {
        "n": n,
        "cer": sum(r["cer"] for r in results) / n if n else 0.0,
        "wer": sum(r["wer"] for r in results) / n if n else 0.0,
        "rtf": sum(r["rtf"] for r in results) / n if n else 0.0,
    }
    return agg, results


def _pick_device(want: str) -> str:
    if want == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return want


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate a CW CRNN on a manifest")
    p.add_argument("model", help=".pt checkpoint or exported .bin")
    p.add_argument("manifest", help="JSON manifest of {audio, text} entries")
    p.add_argument("--device", default="auto")
    p.add_argument("--no-streaming", action="store_true", help="whole-file decode (no sliding window)")
    p.add_argument("--json", metavar="OUT", help="write per-file JSON results here")
    args = p.parse_args()

    device = _pick_device(args.device)
    model = load_model(args.model, device)
    manifest = load_manifest(args.manifest)
    agg, results = evaluate_manifest(model, manifest, device, streaming=not args.no_streaming)

    for r in results:
        print(
            f"{os.path.basename(r['audio']):24s} "
            f"CER={r['cer']:.3f} WER={r['wer']:.3f} RTF={r['rtf']:.2f}  "
            f"ref='{r['ref']}' hyp='{r['hyp']}'"
        )
    print(
        f"--- {agg['n']} files: "
        f"CER={agg['cer']:.4f} WER={agg['wer']:.4f} RTF={agg['rtf']:.2f} ---"
    )
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"aggregate": agg, "files": results}, f, indent=2)


if __name__ == "__main__":
    main()
