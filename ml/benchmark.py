"""Reproducible benchmark of an exported CW CRNN-CTC model (``smore_cw_v1.bin``).

Five sections, every one driven by fixed ``np.random.default_rng`` seeds:

  a) model vital statistics (parameters per layer, file size / SHA-256, vocab,
     STFT and CTC frame geometry);
  b) the 10 deterministic ``train.py`` validation buckets
     (``make_val_buckets(seed=0)``, 84 clips) — the checkpoint-selection set;
  c) a seeded holdout drawn from the full ``SynthDataset`` training
     distribution, with per-clip metadata, train-mode (SpecAugment ON) versus
     eval-mode (SpecAugment OFF) CTC loss, and stratified CER / WER tables;
  d) a controlled SNR sweep of the neural decoder against the classical FFT
     threshold decoder (``--legacy-decoder``), needs ``--rust-bin``;
  e) sim-to-real transfer on the real ``sample/*.flac`` recordings, in Python
     and (with ``--rust-bin``) through the pure-Rust CLI with wall-clock
     real-time factors.

Accuracy and loss numbers are deterministic for a given seed, model and
library versions.  Wall-clock timings (every ``*_ms`` / ``rtf`` / ``x_realtime``
field, all under ``timing`` keys) depend on the machine.

Run from the repository root:

    python -m ml.benchmark models/smore_cw_v1.bin \\
        --rust-bin target/release/code-smore --json benchmark.json
    python -m ml.benchmark --fast          # smoke test, a few seconds
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Iterable, Optional

import numpy as np
import torch
from torch import nn

from . import eval as eval_mod
from . import export, metrics, spec, synth, train
from .model import CwCrnnCtc, CwCrnnCtcFolded

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL = os.path.join(REPO_ROOT, "models", "smore_cw_v1.bin")
DEFAULT_SEED = 20261230
BATCH_SIZE = 16                       # train.py default
SNR_LEVELS_DB = [-6.0, -3.0, 0.0, 3.0, 6.0, 10.0, 15.0, 20.0, 30.0, 40.0]
FAST_SNR_LEVELS_DB = [-6.0, 0.0, 6.0, 20.0, 40.0]
FISTS = ["paddle", "bug", "straight", "sideswiper"]
# Prosigns the CTC head has no class for; the Rust decoder finds them post hoc
# from the audio envelope when they are keyed as one joined character.
OOV_PROSIGNS = ["<BK>", "<KN>", "<SK>", "<AS>"]
# WAV rate for the Rust CLI: the legacy decoder slides a fixed 1024-sample FFT
# window, which is ~21 ms only at sound-card rates.
RUST_WAV_SR = 48000

SNR_TIERS = ["ultra-clean", "crisp-vhf", "good-moderate", "challenging"]
WPM_BANDS = [("6-12", 6.0, 12.0), ("12-22", 12.0, 22.0), ("22-32", 22.0, 32.0),
             ("32-45", 32.0, 45.0 + 1e-9)]
CORPORA = ["prose", "qso", "callsign-group", "random-seq", "extreme"]
IMPAIRMENTS = [
    ("none", "no impairment tag at all"),
    ("ac2k-clicks", "AC2K-calibrated broadband key-click train"),
    ("carrier-bleed", "key-up residual carrier bleed (-20..-40 dB)"),
    ("onset-chirp", "key-down onset chirp (8-22 Hz)"),
    ("qsb", "QSB fading, depth >= 0.3"),
    ("qrm", "interfering CW carrier mixed in"),
    ("qrn", "QRN static crashes / squelch bursts"),
    ("hum", "mains hum"),
    ("reverb-hangover", "room reverb or >= 10 ms key-up hangover"),
    ("narrow-cw-filter", "narrow 250-800 Hz CW filter around the carrier"),
    ("colored-noise", "non-white noise (FM hiss / band-limited / tilt)"),
    ("drift", "carrier drift or chirp"),
    ("farnsworth", "Farnsworth-stretched character / word gaps"),
    ("two-station", "mid-clip handoff to a second station"),
    ("noise-pad", "1.5-3.5 s noise-only prefix or suffix"),
]


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def score(ref: str, hyp: str) -> dict:
    """Edit statistics of one clip (characters and words)."""
    r = metrics.normalize_text(ref)
    h = metrics.normalize_text(hyp)
    rw, hw = r.split(), h.split()
    return {
        "cer": metrics.cer(ref, hyp),
        "wer": metrics.wer(ref, hyp),
        "char_edits": metrics.levenshtein(r, h),
        "ref_chars": len(r),
        "word_edits": metrics._levenshtein_seq(rw, hw),
        "ref_words": len(rw),
        "exact": r == h,
    }


def aggregate(scores: Iterable[dict]) -> dict:
    """Aggregate per-clip :func:`score` dicts of clips that carry CW.

    ``cer_mean`` / ``wer_mean`` average the per-clip rates (the statistic
    ``train.py`` prints); ``cer_corpus`` / ``wer_corpus`` divide total edits by
    total reference length, so long clips weigh more and one short clip cannot
    dominate.  ``cer_mean_capped`` clips each clip's CER at 1.0 first.
    """
    scores = list(scores)
    n = len(scores)
    if n == 0:
        return {"n": 0}
    chars = sum(s["ref_chars"] for s in scores)
    words = sum(s["ref_words"] for s in scores)
    return {
        "n": n,
        "ref_chars": chars,
        "ref_words": words,
        "cer_mean": float(np.mean([s["cer"] for s in scores])),
        "cer_mean_capped": float(np.mean([min(1.0, s["cer"]) for s in scores])),
        "cer_corpus": sum(s["char_edits"] for s in scores) / max(1, chars),
        "wer_mean": float(np.mean([s["wer"] for s in scores])),
        "wer_corpus": sum(s["word_edits"] for s in scores) / max(1, words),
        "exact_pct": 100.0 * sum(1 for s in scores if s["exact"]) / n,
    }


def log_probs_of(model: nn.Module, pcm: np.ndarray, streaming: bool) -> np.ndarray:
    """Model log-probabilities ``[T', 46]`` for one clip, exactly as
    ``eval.decode_pcm`` computes them (6.0 s window / 1.2 s guard streaming)."""
    fn = eval_mod.model_logits_fn(model, "cpu")
    if streaming:
        return spec.streaming_decode(fn, pcm, 6.0, 1.2)
    return fn(spec.compute_spectrogram(pcm))


def clip_ctc_loss(lp: np.ndarray, text: str, ctc: nn.CTCLoss) -> float:
    """Unmasked CTC loss of one clip from its log-probabilities, with the same
    ``ctc_loss_safe`` closed form for an empty target that ``train.py`` uses."""
    idx = spec.text_to_indices(text)
    t = torch.from_numpy(np.asarray(lp, dtype=np.float32)).unsqueeze(0)
    y = torch.tensor([idx if idx else [0]], dtype=torch.long)
    total, _, _ = train.ctc_loss_safe(
        t, y, torch.tensor([t.shape[1]]), torch.tensor([len(idx)]), ctc
    )
    return float(total.item())


def decode_and_score(model: nn.Module, pcm: np.ndarray, text: str, ctc: nn.CTCLoss) -> dict:
    """Whole-clip and streaming decode of one clip, with scores and losses."""
    out = {}
    for mode, streaming in (("whole", False), ("streaming", True)):
        lp = log_probs_of(model, pcm, streaming)
        hyp = spec.ctc_greedy_decode_text(lp)
        out[mode] = {"hyp": hyp, "loss": clip_ctc_loss(lp, text, ctc), **score(text, hyp)}
    return out


# --------------------------------------------------------------------------- #
# a) Model vital statistics
# --------------------------------------------------------------------------- #
def _param_groups(model: nn.Module) -> dict:
    groups = {"conv1": 0, "conv2": 0, "conv3": 0, "proj": 0, "gru": 0, "head": 0}
    for name, p in model.named_parameters():
        n = p.numel()
        if name.startswith(("conv1.", "bn1.")):
            groups["conv1"] += n
        elif name.startswith(("conv2.", "bn2.")):
            groups["conv2"] += n
        elif name.startswith(("conv3.", "bn3.")):
            groups["conv3"] += n
        elif name.startswith(("backend.fc.", "backend.ln.")):
            groups["proj"] += n
        elif name.startswith("backend.gru."):
            groups["gru"] += n
        elif name.startswith("backend.head."):
            groups["head"] += n
        else:  # pragma: no cover - a new layer must be classified explicitly
            raise ValueError(f"unclassified parameter {name}")
    groups["total"] = sum(groups.values())
    return groups


def model_stats(model_path: str, model: nn.Module) -> dict:
    data = open(model_path, "rb").read()
    dtype = None
    if data[:4] == export.MAGIC:
        dt = struct.unpack_from("<I", data, 8)[0]
        dtype = "f32" if dt == export.DTYPE_F32 else "f16"
    return {
        "path": os.path.relpath(model_path, REPO_ROOT)
        if os.path.abspath(model_path).startswith(REPO_ROOT) else model_path,
        "bytes": len(data),
        "kib": len(data) / 1024.0,
        "sha256": hashlib.sha256(data).hexdigest(),
        "weight_dtype": dtype,
        "params_folded": _param_groups(model if isinstance(model, CwCrnnCtcFolded)
                                       else CwCrnnCtcFolded()),
        "params_unfolded": _param_groups(CwCrnnCtc()),
        "vocab_size": spec.VOCAB_SIZE,
        "vocab": spec.VOCAB,
        "oov_prosigns": OOV_PROSIGNS,
        "frontend": {
            "sample_rate_hz": spec.SR,
            "n_fft": spec.N_FFT,
            "window_ms": 1000.0 * spec.N_FFT / spec.SR,
            "hop_samples": spec.HOP,
            "hop_ms": 1000.0 * spec.HOP / spec.SR,
            "bin_hz": spec.FREQ_RES,
            "n_bins": spec.N_FBIN,
            "band_hz": [spec.F_MIN_HZ, spec.F_MAX_HZ],
            "ctc_frame_samples": spec.OUT_HOP,
            "ctc_frame_ms": 1000.0 * spec.OUT_FRAME_S,
            "ctc_frames_per_s": 1.0 / spec.OUT_FRAME_S,
            "stream_window_s": 6.0,
            "stream_guard_s": 1.2,
            "stream_commit_step_s": 6.0 - 2 * 1.2,
        },
    }


# --------------------------------------------------------------------------- #
# b) train.py validation buckets
# --------------------------------------------------------------------------- #
def run_val_buckets(model: nn.Module, ctc: nn.CTCLoss, cross_check: bool = True) -> dict:
    buckets = train.make_val_buckets(seed=0)
    out: dict = {"seed": 0, "n_clips": sum(len(s) for _, s in buckets), "buckets": {}}
    cw_names = []
    for name, samples in buckets:
        rows = [decode_and_score(model, pcm, text, ctc) for pcm, text in samples]
        audio_s = sum(len(pcm) for pcm, _ in samples) / spec.SR
        if name == "pure-noise":
            entry = {"n": len(samples), "audio_s": audio_s}
            for mode in ("whole", "streaming"):
                fp = [len(metrics.normalize_text(r[mode]["hyp"]).replace(" ", "")) for r in rows]
                entry[mode] = {
                    "fp_chars": int(sum(fp)),
                    "fp_clips": int(sum(1 for c in fp if c > 0)),
                    "blank_loss": float(np.mean([r[mode]["loss"] for r in rows])),
                }
            out["pure_noise"] = entry
            continue
        cw_names.append(name)
        entry = {"n": len(samples), "audio_s": audio_s}
        for mode in ("whole", "streaming"):
            entry[mode] = aggregate(r[mode] for r in rows)
            entry[mode]["ctc_loss"] = float(np.mean([r[mode]["loss"] for r in rows]))
        out["buckets"][name] = entry
    out["cw_bucket_order"] = cw_names
    out["mean"] = {}
    for mode in ("whole", "streaming"):
        out["mean"][mode] = {
            k: float(np.mean([out["buckets"][n][mode][k] for n in cw_names]))
            for k in ("cer_mean", "cer_corpus", "wer_mean", "wer_corpus", "ctc_loss", "exact_pct")
        }
    if cross_check:
        # train.py's own selection criterion must give the same numbers.
        ref = train.evaluate_buckets(model, buckets, "cpu")
        out["train_py_evaluate_buckets"] = {k: float(v) for k, v in ref.items()}
        assert abs(ref["mean"] - out["mean"]["whole"]["cer_mean"]) < 1e-12
        assert ref["pure-noise-fp"] == out["pure_noise"]["whole"]["fp_chars"]
    return out


# --------------------------------------------------------------------------- #
# c) Training-distribution holdout
# --------------------------------------------------------------------------- #
class _SynthProbe:
    """Record what ``synth`` sampled for one clip without touching its RNG.

    ``synth.py`` picks the corpus per token and resolves several impairments
    (QRM, hum, QRN, reverb) with a coin flip inside ``_render``.  The probe
    wraps those module-level helpers with pass-through recorders for the
    duration of a ``with`` block and restores them afterwards.  It draws no
    random numbers, so the generated audio is bit-identical.
    """

    _CORPUS_FUNCS = {
        "_prose_token": "prose",
        "_qso_token": "qso",
        "_callsign_or_group": "callsign-group",
        "_random_seq_token": "random-seq",
        "_extreme_token": "extreme",
    }
    _RENDER_FUNCS = {"_qrm": "qrm", "_hum": "hum", "_qrn": "qrn", "_reverb": "reverb"}

    def __init__(self) -> None:
        self.reset()
        self._saved: dict = {}
        self._in_render = 0
        self._in_token = 0

    def reset(self) -> None:
        self.tokens: list[str] = []
        self.conditions: list[dict] = []
        self.render_calls: set = set()
        self.noise_kinds: list[str] = []

    def __enter__(self) -> "_SynthProbe":
        def wrap(name: str, make: Callable) -> None:
            self._saved[name] = getattr(synth, name)
            setattr(synth, name, make(self._saved[name]))

        for name, label in self._CORPUS_FUNCS.items():
            def make(fn, label=label):
                def inner(*a, **kw):
                    if self._in_token == 0:
                        self.tokens.append(label)
                    self._in_token += 1
                    try:
                        return fn(*a, **kw)
                    finally:
                        self._in_token -= 1
                return inner
            wrap(name, make)

        for name, label in self._RENDER_FUNCS.items():
            def make(fn, label=label):
                def inner(*a, **kw):
                    if self._in_render:
                        self.render_calls.add(label)
                    return fn(*a, **kw)
                return inner
            wrap(name, make)

        def make_render(fn):
            def inner(*a, **kw):
                self._in_render += 1
                try:
                    return fn(*a, **kw)
                finally:
                    self._in_render -= 1
            return inner
        wrap("_render", make_render)

        def make_cond(fn):
            def inner(*a, **kw):
                cond = fn(*a, **kw)
                self.conditions.append(cond)
                return cond
            return inner
        wrap("_sample_condition", make_cond)

        def make_noise(fn):
            def inner(n, rng, kind=None):
                if not self._in_render:
                    self.noise_kinds.append(str(kind))
                return fn(n, rng, kind)
            return inner
        wrap("_noise", make_noise)

        def make_narrow(fn):
            def inner(*a, **kw):
                self.noise_kinds.append("narrow_cw_band")
                return fn(*a, **kw)
            return inner
        wrap("_narrow_cw_band_noise", make_narrow)
        return self

    def __exit__(self, *exc) -> None:
        for name, fn in self._saved.items():
            setattr(synth, name, fn)
        self._saved.clear()


def _snr_tier(cond: dict) -> str:
    if cond.get("clean"):
        return "ultra-clean"
    if cond.get("crisp"):
        return "crisp-vhf"
    # _sample_condition: good-to-moderate is +8..+30 dB, challenging -5..+8 dB.
    return "good-moderate" if cond["snr_db"] >= 8.0 else "challenging"


def _wpm_band(wpm: float) -> str:
    for name, lo, hi in WPM_BANDS:
        if lo <= wpm < hi:
            return name
    return WPM_BANDS[0][0] if wpm < WPM_BANDS[0][1] else WPM_BANDS[-1][0]


def _noise_kind_label(kinds: list[str]) -> str:
    if not kinds:
        return "silence"
    k = kinds[0]
    return "hiss" if k in ("highpass", "tilt") else k


def holdout_clip(seed: int, idx: int, probe: _SynthProbe,
                 min_duration_s: float = 1.0, max_duration_s: float = 10.0):
    """One clip of ``SynthDataset(seed=seed)[idx]`` plus its metadata.

    Mirrors ``SynthDataset.__getitem__`` line for line (same RNG seeding, same
    15% pure-noise share, same ``generate_sample`` call), asking for
    ``return_info`` so the sampled keying / condition can be reported.
    """
    probe.reset()
    rng = np.random.default_rng(seed * 100003 + idx)
    if rng.random() < 0.15:
        dur = min(float(rng.uniform(2.0, 8.0)), max_duration_s)
        pcm = synth.generate_noise_only(rng, dur)
        assert synth.ctc_feasible(pcm, "")
        meta = {"kind": "noise", "noise_kind": _noise_kind_label(probe.noise_kinds)}
        return pcm.astype(np.float32), "", meta
    diff = float(rng.uniform(0.0, 1.0))
    pcm, text, info = synth.generate_sample(
        rng, diff, min_duration_s=min_duration_s, max_duration_s=max_duration_s,
        return_info=True,
    )
    assert synth.ctc_feasible(pcm, text)
    cond = probe.conditions[0]            # station A (B, if any, is sampled later)
    counts = Counter(probe.tokens)
    # Dominant corpus by drawn tokens; ties go to the corpus drawn first.
    corpus = max(counts, key=lambda c: (counts[c], -probe.tokens.index(c)))
    tags = []
    if info.get("click_train"):
        tags.append("ac2k-clicks")
    if float(info.get("bleed_db", 0.0)) > 0.0:
        tags.append("carrier-bleed")
    if float(info.get("onset_chirp_hz", 0.0)) > 0.0:
        tags.append("onset-chirp")
    if float(cond["fade_depth"]) >= 0.3:
        tags.append("qsb")
    for label in ("qrm", "qrn", "hum"):
        if label in probe.render_calls:
            tags.append(label)
    if "reverb" in probe.render_calls or float(cond["hangover_ms"]) >= 10.0:
        tags.append("reverb-hangover")
    if cond.get("narrow_cw"):
        tags.append("narrow-cw-filter")
    if str(cond["noise_kind"]) != "white":
        tags.append("colored-noise")
    if float(info.get("drift_hz", 0.0)) != 0.0 or float(info.get("chirp_hz_s", 0.0)) != 0.0:
        tags.append("drift")
    if info.get("farnsworth"):
        tags.append("farnsworth")
    if info.get("two_station"):
        tags.append("two-station")
    if float(info.get("noise_pad_s", 0.0)) > 0.0:
        tags.append("noise-pad")
    meta = {
        "kind": "cw",
        "snr_db": float(cond["snr_db"]),
        "snr_tier": _snr_tier(cond),
        "fist": str(info["fist"]),
        "wpm": float(info["wpm"]),
        "wpm_band": _wpm_band(float(info["wpm"])),
        "tone_hz": float(info["tone_hz"]),
        "corpus": corpus,
        "corpus_tokens": dict(counts),
        "impairments": tags or ["none"],
    }
    return pcm.astype(np.float32), text, meta


def _loss_pass(model: nn.Module, clips: list, ctc: nn.CTCLoss,
               aug_rng: Optional[np.random.Generator], dropout_seed: Optional[int]) -> dict:
    """Mean CTC loss over ``clips`` in ``train.py``-style batches of 16.

    ``aug_rng`` switches SpecAugment on (``train.spec_augment`` defaults: one
    time mask up to 6 frames at p=0.4, one frequency mask up to 2 bins at
    p=0.2, shared by the whole batch).  ``dropout_seed`` additionally puts the
    GRU in training mode so its inter-layer dropout (p=0.1) is active.  The
    exported model has BatchNorm folded, so batch statistics cannot be used:
    the convolutions always run with the frozen running statistics.

    Each term is weighted by the number of items it covers, so ``total`` is the
    exact per-clip mean, ``cw`` the mean over clips with text (per-clip loss
    normalised by target length, ``reduction="mean"``) and ``blank`` the mean
    over pure-noise clips (mean negative blank log-probability per frame).
    """
    if dropout_seed is not None:
        torch.manual_seed(dropout_seed)
        model.backend.gru.train()
    tot = cw = blank = 0.0
    n = n_cw = n_blank = 0
    try:
        with torch.no_grad():
            for i in range(0, len(clips), BATCH_SIZE):
                x, x_len, y, y_len = synth.collate_cw(clips[i : i + BATCH_SIZE])
                if aug_rng is not None:
                    x = train.spec_augment(x.clone(), aug_rng)
                total, l_cw, l_blank = train.ctc_loss_safe(model(x), y, x_len, y_len, ctc)
                b = int(y_len.shape[0])
                b_cw = int((y_len > 0).sum().item())
                tot += float(total.item()) * b
                cw += float(l_cw.item()) * b_cw
                blank += float(l_blank.item()) * (b - b_cw)
                n, n_cw, n_blank = n + b, n_cw + b_cw, n_blank + (b - b_cw)
    finally:
        model.eval()
    return {
        "total": tot / max(1, n),
        "cw": cw / max(1, n_cw),
        "blank": blank / max(1, n_blank),
        "n": n, "n_cw": n_cw, "n_blank": n_blank,
    }


def _stratify(records: list, key: Callable[[dict], Iterable[str]], order: list[str]) -> dict:
    out = {}
    groups: dict[str, list] = {}
    for r in records:
        for k in key(r):
            groups.setdefault(k, []).append(r)
    for name in order + sorted(set(groups) - set(order)):
        rows = groups.get(name, [])
        if not rows:
            continue
        out[name] = {
            "n": len(rows),
            "mean_snr_db": float(np.mean([r["snr_db"] for r in rows])),
            "mean_wpm": float(np.mean([r["wpm"] for r in rows])),
            "whole": aggregate(r["whole"] for r in rows),
            "streaming": aggregate(r["streaming"] for r in rows),
        }
    return out


def run_holdout(model: nn.Module, ctc: nn.CTCLoss, seed: int, n: int,
                self_check: int = 16) -> dict:
    clips, records = [], []
    with _SynthProbe() as probe:
        for idx in range(n):
            pcm, text, meta = holdout_clip(seed, idx, probe)
            clips.append((pcm, text))
            records.append({"idx": idx, "text": text, "audio_s": len(pcm) / spec.SR, **meta})
    # The metadata path must generate exactly what SynthDataset would.
    ds = synth.SynthDataset(length=n, seed=seed)
    for idx in range(min(n, self_check)):
        pcm, text = ds[idx]
        assert text == clips[idx][1] and np.array_equal(pcm, clips[idx][0]), (
            f"holdout clip {idx} differs from SynthDataset(seed={seed})[{idx}]"
        )

    for rec, (pcm, text) in zip(records, clips):
        res = decode_and_score(model, pcm, text, ctc)
        rec["whole"], rec["streaming"] = res["whole"], res["streaming"]

    cw = [r for r in records if r["kind"] == "cw"]
    noise = [r for r in records if r["kind"] == "noise"]

    loss = {
        "batch_size": BATCH_SIZE,
        "eval": _loss_pass(model, clips, ctc, None, None),
        "train_specaugment": _loss_pass(model, clips, ctc, np.random.default_rng(seed), None),
        "train_specaugment_dropout": _loss_pass(
            model, clips, ctc, np.random.default_rng(seed), seed
        ),
        "specaugment": {"time_masks": 1, "time_width": 6, "time_prob": 0.4,
                        "freq_masks": 1, "freq_width": 2, "freq_prob": 0.2},
        "gru_dropout": 0.1,
    }

    def noise_fp(rows: list) -> dict:
        out = {"n": len(rows), "audio_s": sum(r["audio_s"] for r in rows)}
        for mode in ("whole", "streaming"):
            fp = [len(metrics.normalize_text(r[mode]["hyp"]).replace(" ", "")) for r in rows]
            out[mode] = {
                "fp_clips": int(sum(1 for c in fp if c > 0)),
                "fp_clip_rate_pct": 100.0 * sum(1 for c in fp if c > 0) / max(1, len(rows)),
                "fp_chars": int(sum(fp)),
                "fp_chars_per_minute": 60.0 * sum(fp) / max(1e-9, out["audio_s"]),
            }
        return out

    noise_by_kind = {}
    for kind in ["narrow_cw_band", "cw_band", "white", "hiss", "silence"]:
        rows = [r for r in noise if r["noise_kind"] == kind]
        if rows:
            noise_by_kind[kind] = noise_fp(rows)

    def dist(key: str, order: list[str]) -> dict:
        c = Counter(r[key] for r in cw)
        return {k: c.get(k, 0) for k in order if c.get(k, 0)}

    return {
        "seed": seed,
        "n": n,
        "n_cw": len(cw),
        "n_noise": len(noise),
        "audio_s": sum(r["audio_s"] for r in records),
        "cw_audio_s": sum(r["audio_s"] for r in cw),
        "cw_ref_chars": sum(r["whole"]["ref_chars"] for r in cw),
        "snr_db": {
            "min": min(r["snr_db"] for r in cw), "max": max(r["snr_db"] for r in cw),
            "median": float(np.median([r["snr_db"] for r in cw])),
        },
        "wpm": {
            "min": min(r["wpm"] for r in cw), "max": max(r["wpm"] for r in cw),
            "median": float(np.median([r["wpm"] for r in cw])),
        },
        "distribution": {
            "snr_tier": dist("snr_tier", SNR_TIERS),
            "fist": dist("fist", FISTS),
            "wpm_band": dist("wpm_band", [b[0] for b in WPM_BANDS]),
            "corpus": dist("corpus", CORPORA),
        },
        "ctc_loss": loss,
        "overall": {
            "whole": aggregate(r["whole"] for r in cw),
            "streaming": aggregate(r["streaming"] for r in cw),
        },
        "pure_noise": noise_fp(noise),
        "pure_noise_by_kind": noise_by_kind,
        "by_snr_tier": _stratify(cw, lambda r: [r["snr_tier"]], SNR_TIERS),
        "by_fist": _stratify(cw, lambda r: [r["fist"]], FISTS),
        "by_wpm_band": _stratify(cw, lambda r: [r["wpm_band"]], [b[0] for b in WPM_BANDS]),
        "by_corpus": _stratify(cw, lambda r: [r["corpus"]], CORPORA),
        "by_impairment": _stratify(cw, lambda r: r["impairments"], [t for t, _ in IMPAIRMENTS]),
        "impairment_legend": dict(IMPAIRMENTS),
        "clips": [
            {
                **{k: v for k, v in r.items() if k not in ("whole", "streaming")},
                "hyp_whole": r["whole"]["hyp"], "cer_whole": r["whole"]["cer"],
                "hyp_streaming": r["streaming"]["hyp"], "cer_streaming": r["streaming"]["cer"],
            }
            for r in records
        ],
    }


# --------------------------------------------------------------------------- #
# Rust CLI helpers
# --------------------------------------------------------------------------- #
_CLI_HEADER = re.compile(r"^(Sample rate|Channels|Duration|Opening file|Target bin)\b.*$")
_LEGACY_LINE = re.compile(r"^(?:\[[^\]]*\] > |Final message: )(.*)$")


def rust_receive(rust_bin: str, path: str, extra: list[str]) -> tuple[str, float]:
    """Run ``code-smore receive --file`` and return (decoded text, seconds).

    A decoder that crashes or times out decodes nothing: its text is empty.
    """
    cmd = [rust_bin, "receive", "--file", path, *extra]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600,
                              stdin=subprocess.DEVNULL)
        stdout = proc.stdout
    except subprocess.TimeoutExpired:
        stdout = ""
    elapsed = time.perf_counter() - t0
    legacy = "--legacy-decoder" in extra
    parts = []
    for line in stdout.splitlines():
        line = line.strip()
        if legacy:
            m = _LEGACY_LINE.match(line)
            if m:
                parts.append(m.group(1))
        elif line and not _CLI_HEADER.match(line):
            parts.append(line)
    return " ".join(parts).strip(), elapsed


def write_wav(path: str, pcm: np.ndarray, sr: int = RUST_WAV_SR) -> None:
    """16-bit PCM WAV at ``sr`` (the legacy decoder reads 16-bit WAV only)."""
    import soundfile as sf

    data = eval_mod._resample_to(np.asarray(pcm, dtype=np.float32), spec.SR, sr)
    sf.write(path, np.clip(data, -1.0, 1.0), sr, subtype="PCM_16")


# --------------------------------------------------------------------------- #
# d) Controlled SNR sweep
# --------------------------------------------------------------------------- #
_SWEEP_WPM = {
    "paddle": [18, 20, 22, 25, 28, 32],
    "bug": [18, 20, 22, 25, 28, 30],
    "straight": [10, 12, 13, 15, 18, 20],
    "sideswiper": [15, 18, 20, 22, 25, 28],
}
_SWEEP_RATIO = {"paddle": (2.8, 3.2), "bug": (2.2, 4.0),
                "straight": (2.2, 4.2), "sideswiper": (2.3, 3.2)}
SWEEP_SYSTEMS = ["py_whole", "py_streaming", "rust_ml", "rust_legacy_oracle",
                 "rust_legacy_default"]


def sweep_clip_spec(seed: int, clip_idx: int, target_s: float) -> dict:
    """Message and keying of sweep clip ``clip_idx`` (shared by every SNR)."""
    fist = FISTS[clip_idx % len(FISTS)]
    rep = clip_idx // len(FISTS)
    rng = np.random.default_rng([seed, 4, clip_idx])
    speeds = _SWEEP_WPM[fist]
    wpm = int(speeds[rep % len(speeds)])
    tone_hz = round(float(rng.uniform(360.0, 1080.0)), 1)
    ratio = float(rng.uniform(*_SWEEP_RATIO[fist]))
    rise_ms = float(rng.uniform(6.0, 12.0) if fist == "sideswiper" else rng.uniform(2.0, 8.0))
    want_chars = max(8, int(round(target_s * wpm / 12.0)))
    words: list[str] = []
    while sum(len(w) + 1 for w in words) < want_chars:
        tok = synth._random_token(rng, 0.5, "english_qso").upper()
        if "~" in tok:            # the proper Roger needs an explicit long dah
            continue
        words.append(tok)
    return {"clip": clip_idx, "fist": fist, "wpm": wpm, "tone_hz": tone_hz,
            "ratio": ratio, "rise_ms": rise_ms, "text": " ".join(words)}


def sweep_clip_pcm(seed: int, cs: dict, snr_db: float) -> np.ndarray:
    """Render a sweep clip at ``snr_db``: steady carrier, white noise, receiver
    bandpass, no fading / QRM / QRN / hum / reverb — SNR is the only variable.
    The RNG is re-seeded per clip, so every SNR level shares the same keying
    jitter and the same noise realisation, scaled."""
    rng = np.random.default_rng([seed, 5, cs["clip"]])
    segs = [(False, 0.4, "lead")] + synth._text_to_segments(
        cs["text"], float(cs["wpm"]), cs["ratio"], rng, cs["fist"], None, False, None
    )
    return synth._render(
        segs, tone_hz=cs["tone_hz"], rise_s=cs["rise_ms"] / 1000.0, snr_db=float(snr_db),
        fade_depth=0.0, noise_kind="white", hangover_ms=0.0, qrm_prob=0.0, hum_prob=0.0,
        squelch_prob=0.0, reverb_prob=0.0, bandpass=True, narrow_cw=False,
        min_duration_s=1.0, tail_s=0.5, rng=rng,
    )


def run_snr_sweep(model: nn.Module, seed: int, n_per_point: int,
                  rust_bin: Optional[str], target_s: float, jobs: int,
                  levels: Optional[list[float]] = None) -> dict:
    levels = list(SNR_LEVELS_DB if levels is None else levels)
    specs = [sweep_clip_spec(seed, i, target_s) for i in range(n_per_point)]
    rows = []
    with tempfile.TemporaryDirectory(prefix="smore-bench-") as tmp:
        for si, snr in enumerate(levels):
            for cs in specs:
                pcm = sweep_clip_pcm(seed, cs, snr)
                row = {"snr_db": snr, **{k: cs[k] for k in ("clip", "fist", "wpm", "tone_hz")},
                       "audio_s": len(pcm) / spec.SR, "ref": cs["text"], "hyp": {}}
                row["hyp"]["py_whole"] = eval_mod.decode_pcm(model, pcm, "cpu", streaming=False)
                row["hyp"]["py_streaming"] = eval_mod.decode_pcm(model, pcm, "cpu", streaming=True)
                if rust_bin:
                    row["wav"] = os.path.join(tmp, f"snr{si:02d}_clip{cs['clip']:03d}.wav")
                    write_wav(row["wav"], pcm)
                rows.append(row)

        if rust_bin:
            tasks = []
            for row in rows:
                oracle = ["--legacy-decoder", "--tone", f"{row['tone_hz']}", "--wpm", str(row["wpm"])]
                tasks += [(row, "rust_ml", []), (row, "rust_legacy_oracle", oracle),
                          (row, "rust_legacy_default", ["--legacy-decoder"])]
            with ThreadPoolExecutor(max_workers=jobs) as pool:
                results = pool.map(lambda t: rust_receive(rust_bin, t[0]["wav"], t[2])[0], tasks)
                for (row, name, _), hyp in zip(tasks, results):
                    row["hyp"][name] = hyp
            for row in rows:
                del row["wav"]

    systems = [s for s in SWEEP_SYSTEMS if s in rows[0]["hyp"]]
    for row in rows:
        row["cer"] = {s: metrics.cer(row["ref"], row["hyp"][s]) for s in systems}

    def nospace(text: str) -> str:
        return metrics.normalize_text(text).replace(" ", "")

    def agg(sel: list, system: str) -> dict:
        out = aggregate(score(r["ref"], r["hyp"][system]) for r in sel)
        # Characters only: the legacy decoder's file mode prints almost no word
        # spaces, which would otherwise be charged as one deletion per word.
        ns = aggregate(score(nospace(r["ref"]), nospace(r["hyp"][system])) for r in sel)
        out["cer_corpus_nospace"] = ns["cer_corpus"]
        out["cer_mean_nospace"] = ns["cer_mean"]
        return out

    by_snr, by_snr_fist = {}, {}
    for snr in levels:
        sel = [r for r in rows if r["snr_db"] == snr]
        key = f"{snr:+g}"
        by_snr[key] = {s: agg(sel, s) for s in systems}
        by_snr_fist[key] = {
            fist: {s: agg([r for r in sel if r["fist"] == fist], s) for s in systems}
            for fist in FISTS if any(r["fist"] == fist for r in sel)
        }
    return {
        "seed": seed,
        "snr_levels_db": levels,
        "n_per_point": n_per_point,
        "n_clips": len(rows),
        "systems": systems,
        "system_legend": {
            "py_whole": "smore_cw_v1 in PyTorch, whole clip (blind to tone and WPM)",
            "py_streaming": "smore_cw_v1 in PyTorch, 6.0 s sliding window (blind)",
            "rust_ml": "pure-Rust `code-smore receive --file` (blind, streaming, default gates)",
            "rust_legacy_oracle": "`--legacy-decoder --tone <exact Hz> --wpm <exact WPM>`",
            "rust_legacy_default": "`--legacy-decoder` at its defaults (440 Hz, 20 WPM)",
        },
        "snr_definition": (
            "signal power while keyed (after the receiver bandpass) over white-noise "
            "power in the full 0-1600 Hz audio band at 3200 Hz"
        ),
        "condition": "steady carrier, white noise, 4th-order 200-400..1200-1580 Hz bandpass, "
                     "no fading/QRM/QRN/hum/reverb/hangover",
        "rust_wav": {"sample_rate_hz": RUST_WAV_SR, "format": "PCM_16"} if rust_bin else None,
        "clip_specs": [{k: v for k, v in cs.items()} for cs in specs],
        "audio_s_per_level": sum(r["audio_s"] for r in rows) / len(levels),
        "by_snr": by_snr,
        "by_snr_fist": by_snr_fist,
        "clips": rows,
    }


# --------------------------------------------------------------------------- #
# e) Real recordings
# --------------------------------------------------------------------------- #
def load_real_refs(repo_root: str = REPO_ROOT) -> list[dict]:
    """Reference transcripts and CI ceilings, read from the Rust test that
    enforces them (``tests/real_samples_eval.rs``), so they cannot drift."""
    src = open(os.path.join(repo_root, "tests", "real_samples_eval.rs")).read()
    consts = dict(re.findall(r'const (\w+_REF): &str = "([^"]*)";', src))
    tuples = re.findall(r'\("(sample/[\w.\-]+)",\s*(\w+_REF),\s*([0-9.]+)\)', src)
    out: dict[str, dict] = {}
    for rel, const, ceiling in tuples:
        entry = out.setdefault(rel, {"file": rel, "ref_const": const, "ref": consts[const]})
        # The first table is the default decode, the second `--click-filter`.
        key = "ceiling_default" if "ceiling_default" not in entry else "ceiling_click_filter"
        entry[key] = float(ceiling)
    return list(out.values())


def run_real_samples(model: nn.Module, rust_bin: Optional[str], repeats: int,
                     python_whole: bool = True) -> dict:
    files = []
    for item in load_real_refs():
        path = os.path.join(REPO_ROOT, item["file"])
        if not os.path.exists(path):
            continue
        pcm = eval_mod.load_audio(path)
        audio_s = len(pcm) / spec.SR
        entry = {**item, "audio_s": audio_s, "ref_chars": len(metrics.normalize_text(item["ref"])),
                 "ref_words": len(metrics.normalize_text(item["ref"]).split()), "systems": {}}

        def timing(samples: list[float]) -> dict:
            best = min(samples)
            return {"decode_ms_min": 1000.0 * best,
                    "decode_ms_median": 1000.0 * statistics.median(samples),
                    "repeats": len(samples),
                    "rtf": best / audio_s, "x_realtime": audio_s / best}

        modes = [("py_streaming", True)] + ([("py_whole", False)] if python_whole else [])
        for name, streaming in modes:
            times, hyp = [], ""
            for _ in range(repeats):
                t0 = time.perf_counter()
                hyp = eval_mod.decode_pcm(model, pcm, "cpu", streaming=streaming)
                times.append(time.perf_counter() - t0)
            s = score(item["ref"], hyp)
            entry["systems"][name] = {"hyp": hyp, "cer": s["cer"], "wer": s["wer"],
                                      "char_edits": s["char_edits"], "timing": timing(times)}
        if rust_bin:
            for name, extra in (("rust_default", []), ("rust_click_filter", ["--click-filter"]),
                                ("rust_no_preview", ["--no-preview"])):
                times, hyp = [], ""
                for _ in range(repeats):
                    hyp, elapsed = rust_receive(rust_bin, path, extra)
                    times.append(elapsed)
                s = score(item["ref"], hyp)
                entry["systems"][name] = {"hyp": hyp, "cer": s["cer"], "wer": s["wer"],
                                          "char_edits": s["char_edits"], "timing": timing(times)}
        files.append(entry)

    systems = list(files[0]["systems"]) if files else []
    summary = {}
    total_audio = sum(f["audio_s"] for f in files)
    for s in systems:
        total_ms = sum(f["systems"][s]["timing"]["decode_ms_min"] for f in files)
        summary[s] = {
            "cer_mean": float(np.mean([f["systems"][s]["cer"] for f in files])),
            "wer_mean": float(np.mean([f["systems"][s]["wer"] for f in files])),
            "cer_corpus": sum(f["systems"][s]["char_edits"] for f in files)
            / max(1, sum(f["ref_chars"] for f in files)),
            "timing": {"decode_ms_total": total_ms, "rtf": total_ms / 1000.0 / total_audio,
                       "x_realtime": total_audio / (total_ms / 1000.0)},
        }
    return {
        "files": files,
        "systems": systems,
        "system_legend": {
            "py_streaming": "PyTorch, 6.0 s sliding window, no gates",
            "py_whole": "PyTorch, whole file in one forward pass, no gates",
            "rust_default": "`code-smore receive --file` (confidence + quiet-window gates, "
                            "OOV prosigns, preview passes)",
            "rust_click_filter": "`code-smore receive --click-filter --file`",
            "rust_no_preview": "`code-smore receive --no-preview --file`",
        },
        "total_audio_s": total_audio,
        "summary": summary,
        "timing_note": "Rust wall-clock is the whole CLI process: start-up, FLAC decode, "
                       "resampling to 3200 Hz, inference and printing; best of `repeats` runs.",
    }


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def _pct(x: Optional[float], digits: int = 2) -> str:
    return "—" if x is None else f"{100.0 * x:.{digits}f}%"


def _table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def render_markdown(res: dict) -> str:
    """Markdown tables of every section (pasted into docs/model-benchmarks.md)."""
    md: list[str] = []
    ms = res["model"]
    md.append("## Model\n")
    md.append(_table(
        ["layer", "unfolded (training, BatchNorm)", "folded (inference)"],
        [[k, f"{ms['params_unfolded'][k]:,}", f"{ms['params_folded'][k]:,}"]
         for k in ("conv1", "conv2", "conv3", "proj", "gru", "head", "total")],
    ))
    md.append(f"\n`{ms['path']}`: {ms['bytes']:,} bytes ({ms['kib']:.1f} KiB, {ms['weight_dtype']}), "
              f"SHA-256 `{ms['sha256']}`\n")

    vb = res["val_buckets"]
    md.append("## Validation buckets (`make_val_buckets(seed=0)`)\n")
    rows = []
    for name in vb["cw_bucket_order"] + ["mean"]:
        b = vb["mean"] if name == "mean" else vb["buckets"][name]
        w, s = b["whole"], b["streaming"]
        rows.append([f"**{name}**" if name == "mean" else f"`{name}`",
                     "" if name == "mean" else b["n"],
                     _pct(w["cer_mean"]), _pct(w["cer_corpus"]), _pct(w["wer_mean"]),
                     f"{w['ctc_loss']:.4f}",
                     _pct(s["cer_mean"]), _pct(s["cer_corpus"]), _pct(s["wer_mean"]),
                     f"{s['ctc_loss']:.4f}"])
    md.append(_table(["bucket", "clips", "CER mean (whole)", "CER corpus (whole)",
                      "WER mean (whole)", "CTC loss (whole)", "CER mean (stream)",
                      "CER corpus (stream)", "WER mean (stream)", "CTC loss (stream)"], rows))
    pn = vb["pure_noise"]
    md.append(f"\n`pure-noise-fp`: {pn['n']} clips, {pn['audio_s']:.1f} s — whole-clip "
              f"{pn['whole']['fp_chars']} hallucinated chars in {pn['whole']['fp_clips']} clips; "
              f"streaming {pn['streaming']['fp_chars']} chars in {pn['streaming']['fp_clips']} clips.\n")

    ho = res["holdout"]
    md.append(f"## Training-distribution holdout (N = {ho['n']:,}, seed {ho['seed']})\n")
    L = ho["ctc_loss"]
    md.append(_table(
        ["pass over the same clips", "total", "cw", "blank"],
        [[label, f"{L[k]['total']:.4f}", f"{L[k]['cw']:.4f}", f"{L[k]['blank']:.4f}"]
         for label, k in (("eval (SpecAugment OFF)", "eval"),
                          ("train-style (SpecAugment ON)", "train_specaugment"),
                          ("train-style (SpecAugment ON + GRU dropout 0.1)",
                           "train_specaugment_dropout"))],
    ))
    o = ho["overall"]
    md.append("")
    md.append(_table(
        ["decode", "CW clips", "chars", "CER corpus", "CER mean", "WER corpus", "WER mean",
         "exact clips"],
        [[m, o[m]["n"], f"{o[m]['ref_chars']:,}", _pct(o[m]["cer_corpus"]), _pct(o[m]["cer_mean"]),
          _pct(o[m]["wer_corpus"]), _pct(o[m]["wer_mean"]), f"{o[m]['exact_pct']:.1f}%"]
         for m in ("whole", "streaming")],
    ))
    pn = ho["pure_noise"]
    md.append(f"\nPure noise: {pn['n']} clips, {pn['audio_s']:.0f} s — whole-clip "
              f"{pn['whole']['fp_clips']} FP clips ({pn['whole']['fp_clip_rate_pct']:.2f}%), "
              f"{pn['whole']['fp_chars']} FP chars; streaming {pn['streaming']['fp_clips']} FP clips "
              f"({pn['streaming']['fp_clip_rate_pct']:.2f}%), {pn['streaming']['fp_chars']} FP chars.\n")
    for title, key in (("SNR tier", "by_snr_tier"), ("keying fist", "by_fist"),
                       ("WPM band", "by_wpm_band"), ("dominant text corpus", "by_corpus"),
                       ("impairment", "by_impairment")):
        rows = []
        for name, g in ho[key].items():
            w, s = g["whole"], g["streaming"]
            rows.append([f"`{name}`", g["n"], f"{g['mean_snr_db']:+.1f}", f"{g['mean_wpm']:.1f}",
                         _pct(w["cer_corpus"]), _pct(w["cer_mean"]), _pct(w["wer_corpus"]),
                         f"{w['exact_pct']:.1f}%", _pct(s["cer_corpus"]), _pct(s["wer_corpus"])])
        md.append(f"### By {title}\n")
        md.append(_table([title[0].upper() + title[1:], "clips", "mean SNR dB", "mean WPM", "CER corpus", "CER mean",
                          "WER corpus", "exact clips", "CER corpus (stream)",
                          "WER corpus (stream)"], rows))
        md.append("")

    sw = res.get("snr_sweep")
    if sw:
        md.append(f"## SNR sweep ({sw['n_per_point']} clips per level)\n")
        names = {"py_whole": "CRNN-CTC whole (PyTorch)", "py_streaming": "CRNN-CTC stream (PyTorch)",
                 "rust_ml": "CRNN-CTC (Rust CLI)", "rust_legacy_oracle": "legacy, oracle-tuned",
                 "rust_legacy_default": "legacy, default"}
        for metric, label in (("cer_corpus", "Corpus CER"),
                              ("cer_corpus_nospace", "Corpus CER ignoring word spaces"),
                              ("wer_corpus", "Corpus WER")):
            md.append(f"{label}:\n")
            md.append(_table(["SNR dB"] + [names[s] for s in sw["systems"]],
                             [[k] + [_pct(v[s][metric], 1) for s in sw["systems"]]
                              for k, v in sw["by_snr"].items()]))
            md.append("")
        for key in ("+20", "+6"):
            if key not in sw["by_snr_fist"]:
                continue
            for metric, label in (("cer_corpus", "Corpus CER"),
                                  ("cer_corpus_nospace", "Corpus CER ignoring word spaces")):
                md.append(f"{label} by fist at {key} dB:\n")
                md.append(_table(["fist", "clips"] + [names[s] for s in sw["systems"]],
                                 [[f"`{f}`", v[sw["systems"][0]]["n"]]
                                  + [_pct(v[s][metric], 1) for s in sw["systems"]]
                                  for f, v in sw["by_snr_fist"][key].items()]))
                md.append("")

    rs = res.get("real_samples")
    if rs and rs["files"]:
        md.append("## Real IC-7300 recordings\n")
        rows = []
        for f in rs["files"]:
            for s in rs["systems"]:
                r = f["systems"][s]
                t = r["timing"]
                ceil = {"rust_default": f.get("ceiling_default"),
                        "rust_click_filter": f.get("ceiling_click_filter")}.get(s)
                rows.append([f"`{os.path.basename(f['file'])}`", s, f"{f['audio_s']:.1f}",
                             _pct(r["cer"]), _pct(r["wer"]),
                             "" if ceil is None else f"<= {ceil:.2f}",
                             f"{t['decode_ms_min']:.0f}", f"{t['rtf']:.4f}",
                             f"{t['x_realtime']:.1f}x"])
        md.append(_table(["file", "system", "audio s", "CER", "WER", "CI ceiling", "decode ms",
                          "RTF", "speed"], rows))
        md.append("")
        md.append(_table(["system", "CER mean", "CER corpus", "WER mean", "total decode ms",
                          "RTF", "speed"],
                         [[s, _pct(v["cer_mean"]), _pct(v["cer_corpus"]), _pct(v["wer_mean"]),
                           f"{v['timing']['decode_ms_total']:.0f}", f"{v['timing']['rtf']:.4f}",
                           f"{v['timing']['x_realtime']:.1f}x"]
                          for s, v in rs["summary"].items()]))
        md.append("")
    return "\n".join(md)


def print_summary(res: dict) -> None:
    ms, vb, ho = res["model"], res["val_buckets"], res["holdout"]
    print(f"model   {ms['path']}  {ms['bytes']:,} B ({ms['kib']:.1f} KiB {ms['weight_dtype']})  "
          f"params {ms['params_folded']['total']:,} folded / "
          f"{ms['params_unfolded']['total']:,} unfolded")
    print(f"        sha256 {ms['sha256']}")
    print(f"buckets mean CER whole {_pct(vb['mean']['whole']['cer_mean'])}  "
          f"streaming {_pct(vb['mean']['streaming']['cer_mean'])}  "
          f"pure-noise-fp {vb['pure_noise']['whole']['fp_chars']} / "
          f"{vb['pure_noise']['streaming']['fp_chars']} chars")
    for name in vb["cw_bucket_order"]:
        b = vb["buckets"][name]
        print(f"        {name:13s} CER {_pct(b['whole']['cer_mean']):>7s} / "
              f"{_pct(b['streaming']['cer_mean']):>7s}  WER {_pct(b['whole']['wer_mean']):>7s}  "
              f"loss {b['whole']['ctc_loss']:.4f}")
    L, o, pn = ho["ctc_loss"], ho["overall"], ho["pure_noise"]
    print(f"holdout N={ho['n']} ({ho['n_cw']} CW, {ho['n_noise']} noise)  "
          f"loss eval {L['eval']['total']:.4f} (cw {L['eval']['cw']:.4f} blank {L['eval']['blank']:.4f})"
          f"  train-aug {L['train_specaugment']['total']:.4f} "
          f"(cw {L['train_specaugment']['cw']:.4f} blank {L['train_specaugment']['blank']:.4f})")
    print(f"        CER corpus {_pct(o['whole']['cer_corpus'])} whole / "
          f"{_pct(o['streaming']['cer_corpus'])} streaming  WER corpus "
          f"{_pct(o['whole']['wer_corpus'])} / {_pct(o['streaming']['wer_corpus'])}  "
          f"exact {o['whole']['exact_pct']:.1f}% / {o['streaming']['exact_pct']:.1f}%")
    print(f"        pure noise {pn['n']} clips: {pn['whole']['fp_clips']} / "
          f"{pn['streaming']['fp_clips']} FP clips, {pn['whole']['fp_chars']} / "
          f"{pn['streaming']['fp_chars']} FP chars")
    for key in ("by_snr_tier", "by_fist", "by_wpm_band"):
        print("        " + "  ".join(f"{k} {_pct(v['whole']['cer_corpus'])}"
                                    for k, v in ho[key].items()))
    sw = res.get("snr_sweep")
    if sw:
        print(f"sweep   corpus CER by SNR ({sw['n_per_point']} clips/level): "
              + ", ".join(sw["systems"]))
        for k, v in sw["by_snr"].items():
            print(f"        {k:>4s} dB  " + "  ".join(f"{_pct(v[s]['cer_corpus'], 1):>7s}"
                                                      for s in sw["systems"]))
    rs = res.get("real_samples")
    if rs:
        for f in rs["files"]:
            print(f"real    {os.path.basename(f['file']):26s} {f['audio_s']:6.1f} s  " + "  ".join(
                f"{s} {_pct(r['cer'])} ({r['timing']['x_realtime']:.0f}x)"
                for s, r in f["systems"].items()))


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def run(model_path: str, seed: int, n_synth: int, n_snr_per_point: int,
        rust_bin: Optional[str], fast: bool, timing_repeats: int, jobs: int,
        threads: int = 1) -> dict:
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    model = eval_mod.load_model(model_path, "cpu")
    ctc = nn.CTCLoss(blank=spec.BLANK, zero_infinity=True, reduction="mean")
    res: dict = {
        "benchmark": "ml.benchmark",
        "args": {"model": model_path, "seed": seed, "n_synth": n_synth,
                 "n_snr_per_point": n_snr_per_point, "rust_bin": rust_bin, "fast": fast},
        "environment": {
            "python": platform.python_version(), "torch": torch.__version__,
            "numpy": np.__version__, "platform": platform.platform(),
            "machine": platform.machine(), "cpu_count": os.cpu_count(),
            "torch_threads": torch.get_num_threads(),
        },
    }
    t0 = time.perf_counter()
    res["model"] = model_stats(model_path, model)
    _log("[bench] validation buckets ...")
    res["val_buckets"] = run_val_buckets(model, ctc, cross_check=not fast)
    _log(f"[bench] training-distribution holdout (N={n_synth}) ...")
    res["holdout"] = run_holdout(model, ctc, seed, n_synth, self_check=4 if fast else 16)
    _log(f"[bench] SNR sweep ({n_snr_per_point} clips per level) ...")
    res["snr_sweep"] = run_snr_sweep(model, seed, n_snr_per_point, rust_bin,
                                     target_s=4.0 if fast else 15.0, jobs=jobs,
                                     levels=FAST_SNR_LEVELS_DB if fast else None)
    _log("[bench] real recordings ...")
    # --fast keeps the Python streaming decode of the recordings and skips the
    # slow parts: the whole-file pass and the full-length Rust CLI runs.
    res["real_samples"] = run_real_samples(
        model, None if fast else rust_bin, 1 if fast else timing_repeats,
        python_whole=not fast,
    )
    res["timing"] = {"benchmark_wall_s": time.perf_counter() - t0}
    return res


def main(argv: Optional[list[str]] = None) -> None:
    p = argparse.ArgumentParser(
        description="Reproducible synthetic + real-world benchmark of a CW CRNN-CTC model")
    p.add_argument("model", nargs="?", default=DEFAULT_MODEL,
                   help="exported .bin or .pt checkpoint (default: models/smore_cw_v1.bin)")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--n-synth", type=int, default=1000,
                   help="clips in the training-distribution holdout")
    p.add_argument("--n-snr-per-point", type=int, default=24,
                   help="clips per SNR level in the sweep (cycled over the 4 fists)")
    p.add_argument("--rust-bin", default=None, metavar="PATH",
                   help="target/release/code-smore: also benchmark the pure-Rust CLI "
                        "(streaming, --click-filter, --legacy-decoder)")
    p.add_argument("--fast", action="store_true",
                   help="smoke test in under 10 s: --n-synth 40 --n-snr-per-point 4, five "
                        "SNR levels of short clips, streaming-only Python pass over the "
                        "recordings, no Rust CLI runs of the recordings")
    p.add_argument("--timing-repeats", type=int, default=3,
                   help="runs per recording for wall-clock timing (best is reported)")
    p.add_argument("--threads", type=int, default=1,
                   help="PyTorch intra-op threads (1 is fastest for this small model)")
    p.add_argument("--jobs", type=int, default=os.cpu_count() or 1,
                   help="parallel Rust CLI processes in the SNR sweep (accuracy only)")
    p.add_argument("--json", metavar="OUT.json", help="write the full results here")
    p.add_argument("--markdown", metavar="OUT.md", help="write the result tables here")
    args = p.parse_args(argv)

    if args.fast:
        args.n_synth, args.n_snr_per_point = 40, 4
    if args.rust_bin and not os.path.exists(args.rust_bin):
        raise SystemExit(f"--rust-bin not found: {args.rust_bin}")

    res = run(args.model, args.seed, args.n_synth, args.n_snr_per_point,
              args.rust_bin, args.fast, args.timing_repeats, args.jobs, args.threads)
    print_summary(res)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(res, f, indent=1)
            f.write("\n")
        _log(f"[bench] wrote {args.json}")
    if args.markdown:
        with open(args.markdown, "w") as f:
            f.write(render_markdown(res))
            f.write("\n")
        _log(f"[bench] wrote {args.markdown}")
    _log(f"[bench] done in {res['timing']['benchmark_wall_s']:.1f} s")


if __name__ == "__main__":
    main()
