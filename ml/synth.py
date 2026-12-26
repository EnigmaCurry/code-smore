"""Synthetic 2 m (VHF) CW / SSB / FM(MCW) audio generator + PyTorch Dataset.

Produces baseband audio as it sounds out of a receiver speaker for the 2-metre
amateur band, with realistic keying physics and radio/acoustic impairments.
Everything is numpy/scipy so DataLoader workers can keep a GPU saturated.

The synthesis is intentionally *not* bit-reproducible across numpy versions;
use ``seed=`` (or pass an ``rng``) only when you need a repeatable clip, e.g.
for the parity fixture or the fixed validation buckets.
"""

from __future__ import annotations

import math
from typing import Iterator, Optional

import numpy as np
from scipy import signal as sps

import torch
from torch import nn

from . import spec
from .spec import SR, MORSE, WORD_GAP_UNITS, CHAR_GAP_UNITS, INTRA_GAP_UNITS

# --------------------------------------------------------------------------- #
# Corpus
# --------------------------------------------------------------------------- #
_LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
_DIGITS = list("0123456789")
_ALNUM = _LETTERS + _DIGITS

# Common ham QSO vocabulary / snippets.
QSO_WORDS = [
    "CQ", "CQ", "DE", "RST", "599", "QTH", "NAME", "RIG", "ANT", "73", "73",
    "TU", "K", "KN", "BK", "SK", "QSB", "QRN", "QRM", "OP", "UR", "PWR", "WX",
    "DIPOLE", "YAGI", "WATT", "DB", "ES", "FB", "GM", "GA", "GE", "HW", "HR",
    "TX", "RX", "RPT", "AGN", "PSE", "TNX", "QSL", "QSO", "CALL", "GRID",
]

WORDS = [
    "GOOD", "EVENING", "MORNING", "AFTERNOON", "STATION", "SIGNAL", "REPORT",
    "ANTENNA", "POWER", "WEATHER", "SUNNY", "CLOUDY", "RAIN", "SNOW", "WIND",
    "RADIO", "TRANSCEIVER", "COIL", "BATTERY", "SOLAR", "PORTABLE", "MOBILE",
    "HOME", "FIELD", "CAMP", "MOUNTAIN", "RIVER", "LAKE", "CITY", "TOWN",
    "FIVE", "NINE", "FOUR", "SEVEN", "THREE", "EIGHT", "LOUD", "CLEAR",
    "COPY", "HEAR", "BAND", "VHF", "FM", "SIMPLEX", "REPEATER", "OFFSET",
]

_FREQS = [
    "144.200", "146.520", "145.500", "144.390", "146.940", "147.120",
    "223.500", "432.100", "146.580", "144.240",
]

_DX_PREFIXES = [
    "DL", "G", "F", "JA", "VK", "ZL", "VE", "EA", "I", "ON", "PA", "SM",
    "OH", "SP", "OK", "HB9", "XE", "LU", "PY", "CX", "ZS", "VU", "RA", "UA",
]


def _callsign(rng: np.random.Generator) -> str:
    if rng.random() < 0.7:
        p = "".join(rng.choice(_LETTERS) for _ in range(rng.choice([1, 1, 2, 2])))
        d = rng.choice(_DIGITS)
        s = "".join(rng.choice(_LETTERS) for _ in range(rng.choice([1, 2, 2, 3, 3])))
        cs = p + d + s
    else:
        p = rng.choice(_DX_PREFIXES)
        d = rng.choice(_DIGITS)
        s = "".join(rng.choice(_LETTERS) for _ in range(rng.choice([1, 2, 2, 3])))
        cs = p + d + s
    if rng.random() < 0.25:
        cs += rng.choice(["/P", "/M", "/QRP", "/MM", "/A"])
    return cs


def _grid(rng: np.random.Generator) -> str:
    f1 = rng.choice(_LETTERS[:18])  # A..R
    f2 = rng.choice(_LETTERS[:18])
    g = f1 + f2 + rng.choice(_DIGITS) + rng.choice(_DIGITS)
    if rng.random() < 0.5:
        g += rng.choice(_LETTERS) + rng.choice(_LETTERS)
    return g


def _group(rng: np.random.Generator) -> str:
    return "".join(rng.choice(_ALNUM) for _ in range(int(rng.integers(3, 6))))


def _word(rng: np.random.Generator) -> str:
    return rng.choice(WORDS)


def _freq(rng: np.random.Generator) -> str:
    return rng.choice(_FREQS)


def random_message(rng: np.random.Generator, difficulty: float = 0.5) -> str:
    """One realistic QSO-style message.  ``difficulty`` is unused directly but
    kept in the signature so callers can bias content (e.g. more random groups
    at high difficulty -> fewer hallucinated dictionary words)."""
    parts: list[str] = []
    n = int(rng.integers(2, 6))
    # At high difficulty lean toward random alphanumeric groups (callsign-like),
    # and away from dictionary words, so the model never hallucinates words.
    group_w = 0.10 + 0.35 * float(np.clip(difficulty, 0.0, 1.0))
    qso_w = max(0.02, 0.30 - 0.30 * float(np.clip(difficulty, 0.0, 1.0)))
    raw = np.array([0.24, 0.24, 0.08, 0.08, 0.12, group_w, 0.06, qso_w], dtype=float)
    p = raw / raw.sum()
    cats = ["call", "call", "grid", "freq", "word", "group", "prosign", "qso"]
    for _ in range(n):
        k = rng.choice(cats, p=p)
        if k == "call":
            parts.append(_callsign(rng))
        elif k == "grid":
            parts.append(_grid(rng))
        elif k == "freq":
            parts.append(_freq(rng))
        elif k == "word":
            parts.append(_word(rng))
        elif k == "group":
            parts.append(_group(rng))
        elif k == "prosign":
            parts.append(rng.choice(["=", "+", "=", "KN", "BK", "?"]))
        else:
            parts.append(rng.choice(QSO_WORDS))
    msg = " ".join(parts)
    # Occasional operator error-correction run (five dits).
    if rng.random() < 0.06:
        msg = (msg + " EEEEE") if msg else "EEEEE"
    return msg


# --------------------------------------------------------------------------- #
# Low-level synthesis helpers
# --------------------------------------------------------------------------- #
def _slow_signal(rng: np.random.Generator, n: int, amp: float) -> np.ndarray:
    """Low-frequency (sub-Hz) random signal with ~uniform control points."""
    n_ctrl = max(3, n // 800)
    ctrl = rng.standard_normal(n_ctrl + 2)
    t = np.linspace(0, n - 1, n_ctrl + 2)
    y = np.interp(np.arange(n), t, ctrl)
    y = y - y.mean()
    m = float(np.abs(y).max()) + 1e-9
    return (y / m * amp).astype(np.float32)


def _carrier(tone_hz: float, n: int, rng: np.random.Generator) -> np.ndarray:
    """Tone with slow frequency drift and a gentle linear chirp."""
    t = np.arange(n, dtype=np.float64) / SR
    drift = _slow_signal(rng, n, float(rng.uniform(1.0, 12.0)))
    chirp = float(rng.uniform(-6.0, 6.0))  # Hz per second
    freq = tone_hz + drift.astype(np.float64) + chirp * t
    phase = 2.0 * np.pi * np.cumsum(freq) / SR
    return np.cos(phase).astype(np.float32)


def _jitter(rng: np.random.Generator, sigma: float) -> float:
    return float(np.clip(1.0 + rng.normal(0.0, sigma), 0.6, 1.5))


_FIST_JITTER = {"straight": 2.0, "bug": 1.2, "paddle": 0.6}


def _char_gap_seconds(unit0: float, farn: float, rng: np.random.Generator, js: float) -> float:
    """Character gap (nominal 3 units) with imperfect-human-fist variation:
    occasionally tight (1.5-2.2 dots) or stretched (4-5 dots)."""
    r = rng.random()
    if r < 0.15:
        return float(rng.uniform(1.5, 2.2)) * unit0        # tight / rushed
    if r < 0.30:
        return float(rng.uniform(4.0, 5.0)) * unit0        # stretched / hesitant
    return CHAR_GAP_UNITS * unit0 * farn * _jitter(rng, 0.2 * js)


def _word_gap_seconds(unit0: float, farn: float, rng: np.random.Generator, js: float) -> float:
    """Word gap (nominal 7 units), occasionally short (5-6 dots)."""
    if rng.random() < 0.25:
        return float(rng.uniform(5.0, 6.0)) * unit0        # short word gap
    return WORD_GAP_UNITS * unit0 * farn * _jitter(rng, 0.15 * js)


def _text_to_segments(
    text: str, wpm: float, ratio: float, rng: np.random.Generator, fist: str = "auto"
) -> list[tuple[bool, float, str]]:
    """Expand text into (on, duration_seconds, kind) segments with jitter.

    Standard PARIS timing: dit = 1.2/wpm s, dah = ratio*dit, intra-char gap =
    1 unit, char gap = 3 units, word gap = 7 units.  ``ratio`` is the dit/dah
    length ratio in [2.2, 4.2].  Occasional Farnsworth spacing scales char/word
    gaps up for a slow-code feel at the same element speed.  ``fist`` scales the
    timing jitter: straight-key (sloppiest) > bug > paddle (cleanest), and the
    char/word gaps include realistic human variation (tight/stretched/short).
    """
    if fist == "auto":
        fist = rng.choice(["straight", "bug", "paddle"])
    js = _FIST_JITTER[fist]
    unit0 = 1.2 / wpm
    farnsworth = rng.random() < 0.3
    farn = float(rng.uniform(1.3, 2.6)) if farnsworth else 1.0
    segs: list[tuple[bool, float, str]] = []
    words = text.split()
    for wi, word in enumerate(words):
        if wi > 0:
            segs.append((False, _word_gap_seconds(unit0, farn, rng, js), "word"))
        for ci, ch in enumerate(word):
            code = MORSE.get(ch.upper())
            if not code:
                continue
            if ci > 0:
                segs.append((False, _char_gap_seconds(unit0, farn, rng, js), "char"))
            for ei, sym in enumerate(code):
                if ei > 0:
                    segs.append((False, INTRA_GAP_UNITS * unit0 * _jitter(rng, 0.2 * js), "intra"))
                dur = unit0 if sym == "." else ratio * unit0
                dur *= _jitter(rng, 0.12 * js)
                segs.append((True, max(dur, 0.5 * unit0), "dit" if sym == "." else "dah"))
    return segs


def _write_rc(env: np.ndarray, s: int, e: int, r: int) -> None:
    """Raised-cosine keying ramp on an 'on' segment [s, e)."""
    r = max(1, min(r, (e - s) // 2))
    up = np.arange(r)
    env[s : s + r] = np.maximum(env[s : s + r], 0.5 * (1.0 - np.cos(np.pi * up / r)))
    down = np.arange(r)
    env[e - r : e] = np.maximum(env[e - r : e], 0.5 * (1.0 + np.cos(np.pi * down / r)))
    if e - r > s + r:
        env[s + r : e - r] = 1.0


def _envelope(
    segs: list[tuple[bool, float, str]],
    rise_s: float,
    rng: np.random.Generator,
    click_prob: float = 0.06,
    drift_amp: float = 0.06,
) -> np.ndarray:
    """Keying envelope with raised-cosine shaping, clicks and slow WPM drift."""
    total = sum(d for _, d, _ in segs)
    n_ctrl = max(4, int(total * 4))
    ctrl = rng.standard_normal(n_ctrl + 2)
    scale = float(np.abs(ctrl).max()) + 1e-9
    ctrl_t = np.linspace(0.0, total, n_ctrl + 2)

    def drift(t: float) -> float:
        return 1.0 + drift_amp * float(np.interp(t, ctrl_t, ctrl) / scale)

    n = int(math.ceil(total * (1.0 + drift_amp) * 1.1 * SR)) + spec.N_FFT + 8
    env = np.zeros(n, dtype=np.float32)
    r = max(1, int(round(rise_s * SR)))
    t = 0.0
    for on, dur, _kind in segs:
        d = dur * drift(t)
        s = int(round(t * SR))
        e = max(int(round((t + d) * SR)), s + 1)
        if on:
            _write_rc(env, s, e, r)
            if rng.random() < click_prob:
                p = int(rng.choice([s, max(s, e - 1)]))
                amp = float(rng.uniform(0.05, 0.2) * rng.choice([-1.0, 1.0]))
                n_c = int(rng.integers(1, 4))
                seg = env[p : p + n_c]
                seg[:] = seg + amp * np.linspace(1.0, 0.0, n_c).astype(np.float32)
        t += d
    return env[: max(1, int(math.ceil(t * SR)))]


def _bandpass(sig: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    low = float(rng.uniform(200.0, 400.0))
    high = float(rng.uniform(1200.0, 1580.0))
    sos = sps.butter(4, [low, high], btype="band", fs=SR, output="sos")
    return sps.sosfilt(sos, sig).astype(np.float32)


def _noise(n: int, rng: np.random.Generator, kind: Optional[str] = None) -> np.ndarray:
    """AWGN + colored FM-discriminator hiss (unit RMS)."""
    x = rng.standard_normal(n).astype(np.float32)
    if kind is None:
        kind = rng.choice(["white", "highpass", "bandpass", "tilt"])
    if kind == "highpass":
        sos = sps.butter(4, 900.0, btype="high", fs=SR, output="sos")
        x = sps.sosfilt(sos, x).astype(np.float32)
    elif kind == "bandpass":
        lo = float(rng.uniform(200.0, 600.0))
        hi = float(rng.uniform(lo + 300.0, 1580.0))
        sos = sps.butter(3, [lo, hi], btype="band", fs=SR, output="sos")
        x = sps.sosfilt(sos, x).astype(np.float32)
    elif kind == "tilt":
        a = float(rng.uniform(0.5, 0.95))
        y = np.empty_like(x)
        y[0] = x[0]
        y[1:] = x[1:] - a * x[:-1]
        x = y
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) + 1e-9
    return (x / rms).astype(np.float32)


def _qsb(sig: np.ndarray, rng: np.random.Generator, depth: float = 1.0) -> np.ndarray:
    """Slow QSB fading: sinusoidal + Rayleigh-like, with deep fades."""
    n = len(sig)
    t = np.arange(n, dtype=np.float64) / SR
    f_sin = float(rng.uniform(0.2, 1.5))
    sin_fade = 0.5 + 0.5 * np.cos(2.0 * np.pi * f_sin * t + rng.uniform(0, 2 * np.pi))
    n_ctrl = max(4, n // 1200)
    tc = np.linspace(0, n - 1, n_ctrl + 2)
    re = np.interp(np.arange(n), tc, rng.standard_normal(n_ctrl + 2))
    im = np.interp(np.arange(n), tc, rng.standard_normal(n_ctrl + 2))
    rayl = np.abs(re + 1j * im)
    rayl = rayl / (float(np.sqrt(np.mean(rayl**2))) + 1e-9)
    fade = (0.25 + 0.75 * sin_fade) * rayl
    fade = np.clip(fade, 0.0, 3.0)
    depth = float(np.clip(depth, 0.0, 1.0))
    fade = 1.0 - depth + depth * fade
    return (sig * fade.astype(np.float32)).astype(np.float32)


def _qrm(rng: np.random.Generator, n: int, main_tone: float) -> np.ndarray:
    """Off-frequency interfering CW tone(s), weaker than the target."""
    out = np.zeros(n, dtype=np.float32)
    t = np.arange(n, dtype=np.float64) / SR
    for _ in range(int(rng.integers(1, 3))):
        f = main_tone + float(rng.choice([-1.0, 1.0]) * rng.uniform(40.0, 180.0))
        amp = float(rng.uniform(0.05, 0.4))
        gate = (
            np.sin(2.0 * np.pi * rng.uniform(0.3, 1.5) * t + rng.uniform(0, 2 * np.pi))
            > rng.uniform(-0.5, 0.3)
        ).astype(np.float32)
        out += amp * np.sin(2.0 * np.pi * f * t).astype(np.float32) * gate
    return out


def _hum(rng: np.random.Generator, n: int) -> np.ndarray:
    f = float(rng.choice([50.0, 60.0, 100.0, 120.0]))
    t = np.arange(n, dtype=np.float64) / SR
    amp = float(rng.uniform(0.01, 0.08))
    out = amp * np.sin(2.0 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
    for h in (2, 3):
        out += amp / h * np.sin(2.0 * np.pi * f * h * t + rng.uniform(0, 2 * np.pi))
    return out.astype(np.float32)


def _qrn(rng: np.random.Generator, n: int) -> np.ndarray:
    """QRN static impulse crashes + FM squelch open/close noise bursts."""
    out = np.zeros(n, dtype=np.float32)
    for _ in range(int(rng.integers(0, 4))):
        pos = int(rng.integers(0, max(1, n - 1)))
        amp = float(rng.uniform(0.2, 1.2) * rng.choice([-1.0, 1.0]))
        dur = int(rng.integers(2, 20))
        dur = min(dur, n - pos)
        out[pos : pos + dur] += amp * np.exp(-np.arange(dur) / rng.uniform(1.0, 4.0))
    if rng.random() < 0.6:
        pos = int(rng.integers(0, max(1, n - 200)))
        dur = int(rng.integers(50, 300))
        dur = min(dur, n - pos)
        burst = rng.standard_normal(dur)
        e = np.exp(-np.arange(dur) / (dur * 0.4))
        out[pos : pos + dur] += burst * e * float(rng.uniform(0.3, 1.0))
    return out.astype(np.float32)


def _soft_clip_agc(sig: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    thr = float(rng.uniform(0.7, 1.5))
    sig = np.tanh(sig / thr) * thr
    win = 256
    rms = np.sqrt(np.convolve(sig.astype(np.float64) ** 2, np.ones(win) / win, mode="same"))
    target = float(rng.uniform(0.15, 0.4))
    gain = np.clip(target / (rms + 1e-6), 0.1, 4.0)
    gain = np.convolve(gain, np.ones(128) / 128, mode="same")
    return (sig * gain).astype(np.float32)


def _reverb(sig: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Short room reverb (a couple of feedback combs) + mic coloration."""
    out = sig.astype(np.float64)
    for _ in range(int(rng.integers(1, 4))):
        d = int(rng.uniform(0.005, 0.06) * SR)
        g = float(rng.uniform(0.1, 0.4))
        a = np.zeros(d + 1)
        a[0] = 1.0
        a[d] = -g
        out = sps.lfilter([1.0], a, out)
    sos = sps.butter(2, float(rng.uniform(1000.0, 1550.0)), btype="low", fs=SR, output="sos")
    out = sps.sosfilt(sos, out)
    peak = float(np.abs(out).max()) + 1e-9
    return (out / peak * 0.9).astype(np.float32)


# --------------------------------------------------------------------------- #
# Top-level generator
# --------------------------------------------------------------------------- #
def generate(
    text: str,
    *,
    seed: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
    wpm: Optional[float] = None,
    tone_hz: Optional[float] = None,
    ratio: Optional[float] = None,
    rise_ms: Optional[float] = None,
    snr_db: Optional[float] = None,
    difficulty: float = 0.5,
    fist: str = "auto",
    fade_depth: Optional[float] = None,
    noise_kind: Optional[str] = None,
    hangover_ms: Optional[float] = None,
    min_duration_s: float = 1.0,
    max_duration_s: Optional[float] = None,
    tail_s: float = 0.25,
    qrm_prob: float = 0.6,
    hum_prob: float = 0.5,
    squelch_prob: float = 0.5,
    reverb_prob: float = 0.35,
    bandpass: bool = True,
) -> np.ndarray:
    """Synthesize one CW clip (mono float32 at ``spec.SR``).

    ``difficulty`` in [0, 1] maps SNR from +25 dB (0) to -6 dB (1) when
    ``snr_db`` is not given explicitly.
    """
    if rng is None:
        rng = np.random.default_rng(seed)
    if snr_db is None:
        snr_db = 25.0 - 31.0 * float(np.clip(difficulty, 0.0, 1.0))
    if wpm is None:
        wpm = float(np.exp(rng.uniform(np.log(6.0), np.log(45.0))))
    if tone_hz is None:
        tone_hz = float(rng.uniform(360.0, 1080.0))
    if ratio is None:
        ratio = float(rng.uniform(2.2, 4.2))
    if rise_ms is None:
        rise_ms = float(rng.uniform(1.0, 12.0))
    if fade_depth is None:
        fade_depth = float(rng.uniform(0.1, 1.0))
    rise_s = rise_ms / 1000.0

    segs = _text_to_segments(text, wpm, ratio, rng, fist)
    env = _envelope(segs, rise_s, rng)

    # Key-up acoustic / reverb hangover tail (10-60 ms), as observed in real
    # recordings: convolve the keying envelope with a short exponential room IR
    # so dits ring on and gaps close up.
    if hangover_ms is None:
        hangover_ms = float(rng.uniform(10.0, 60.0)) if rng.random() < 0.5 else 0.0
    if hangover_ms > 0:
        tau = hangover_ms / 1000.0
        L = max(1, int(round(tau * SR * 4)))
        h = np.exp(-np.arange(L) / (tau * SR)).astype(np.float32)
        h /= h.sum()
        env = np.convolve(env, h, mode="same").astype(np.float32)
        env = np.clip(env, 0.0, None)

    if max_duration_s is not None:
        env = env[: max(1, int(round(max_duration_s * SR)))]
    n = env.shape[0]
    carrier = _carrier(tone_hz, n, rng)
    clean = (carrier * env).astype(np.float32)

    # reference power measured on the key-down region of the *clean* tone.
    active = env > 0.5
    ref_power = float(np.mean(clean[active] ** 2)) if np.any(active) else 1e-12
    ref_power = max(ref_power, 1e-12)

    sig = clean
    if rng.random() < qrm_prob:
        sig = sig + _qrm(rng, n, tone_hz)
    if rng.random() < hum_prob:
        sig = sig + _hum(rng, n)
    sig = sig * float(rng.uniform(0.01, 1.0))     # random gain
    sig = _qsb(sig, rng, fade_depth)               # slow fading
    if bandpass:
        sig = _bandpass(sig, rng)                  # receiver filtering

    # noise at target SNR relative to the clean tone power (2.5 kHz reference).
    noise = _noise(n, rng, noise_kind)
    p_noise = float(np.mean(noise.astype(np.float64) ** 2)) + 1e-12
    target_noise_power = ref_power / (10.0 ** (snr_db / 10.0))
    sig = sig + noise * np.sqrt(target_noise_power / p_noise).astype(np.float32)

    if rng.random() < squelch_prob:
        sig = sig + _qrn(rng, n)
    sig = _soft_clip_agc(sig, rng)
    if rng.random() < reverb_prob:
        sig = _reverb(sig, rng)

    # pad to min duration / add squelch tail.
    tail = int(round(tail_s * SR))
    sig = np.concatenate([sig, np.zeros(tail, dtype=np.float32)])
    min_n = int(round(min_duration_s * SR))
    if sig.shape[0] < min_n:
        sig = np.concatenate([sig, np.zeros(min_n - sig.shape[0], dtype=np.float32)])
    # keep DC out and avoid clipping catastrophically.
    sig = sig - float(np.mean(sig))
    peak = float(np.abs(sig).max()) + 1e-9
    sig = (sig / peak * 0.95).astype(np.float32)
    return sig


# --------------------------------------------------------------------------- #
# PyTorch Dataset + collate
# --------------------------------------------------------------------------- #
def featurize_pcm(pcm: np.ndarray) -> tuple[torch.Tensor, int]:
    """pcm float32 mono -> (features [1, T, 72], model output length T')."""
    feats = spec.compute_spectrogram(pcm)
    out_len = spec.feat_out_len(feats.shape[0])
    return torch.from_numpy(feats).unsqueeze(0), out_len


def collate_cw(batch: list[tuple[np.ndarray, str]]):
    """DataLoader collate for (pcm, text) batches -> (x, x_len, y, y_len)."""
    feats, x_lens, targets, y_lens = [], [], [], []
    for pcm, text in batch:
        f, out_len = featurize_pcm(pcm)          # [1, T, 72]
        feats.append(f)
        x_lens.append(out_len)
        idxs = spec.text_to_indices(text)
        targets.append(torch.tensor(idxs, dtype=torch.long))
        y_lens.append(len(idxs))

    Tmax = max(f.shape[1] for f in feats)
    B = len(feats)
    x = torch.zeros(B, 1, Tmax, spec.N_FBIN)
    for i, f in enumerate(feats):
        x[i, :, : f.shape[1], :] = f

    Smax = max(y_lens)
    y = torch.zeros(B, Smax, dtype=torch.long)
    for i, t in enumerate(targets):
        y[i, : len(t)] = t

    return (
        x,
        torch.tensor(x_lens, dtype=torch.long),
        y,
        torch.tensor(y_lens, dtype=torch.long),
    )


class SynthDataset(torch.utils.data.Dataset):
    """Infinite-feeling synthetic CW dataset.

    ``length`` controls the epoch size; every ``__getitem__`` synthesises a
    fresh clip (deterministic per (seed, idx) when ``seed`` is given, otherwise
    OS-seeded so each epoch differs).
    """

    def __init__(
        self,
        length: int = 10000,
        seed: Optional[int] = None,
        difficulty: tuple[float, float] = (0.0, 1.0),
        min_duration_s: float = 1.0,
        max_duration_s: float = 8.0,
    ):
        super().__init__()
        self.length = length
        self.seed = seed
        self.difficulty = difficulty
        self.min_duration_s = min_duration_s
        self.max_duration_s = max_duration_s

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> tuple[np.ndarray, str]:
        if self.seed is None:
            rng = np.random.default_rng()
        else:
            rng = np.random.default_rng(self.seed * 100003 + idx)
        diff = float(rng.uniform(*self.difficulty))
        text = random_message(rng, diff)
        pcm = generate(
            text,
            rng=rng,
            difficulty=diff,
            min_duration_s=self.min_duration_s,
            max_duration_s=self.max_duration_s,
        )
        return pcm.astype(np.float32), text
