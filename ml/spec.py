"""Canonical audio front-end, vocabulary, Morse table, CTC decoding, streaming.

This module is the single source of truth for the exact numerical contract that
the (future) pure-Rust inference engine must reproduce to < 1e-4.  Do not change
any of these constants or the featurisation math without updating the Rust side
and the parity fixture.

Everything here is dependency-light (numpy only) so the Rust authors can read
the formulas straight off the source.
"""

from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------------- #
# Canonical front-end constants
# --------------------------------------------------------------------------- #
SR = 3200                     # sample rate, mono float32
N_FFT = 256                   # window length in samples
HOP = 48                      # hop in samples == 15.0 ms/frame at 3200 Hz
F_BIN_START = 24              # first kept FFT bin (inclusive)
F_BIN_END = 96                # last kept FFT bin (exclusive)
N_FBIN = F_BIN_END - F_BIN_START  # == 72 linear bins

FREQ_RES = SR / N_FFT         # == 12.5 Hz/bin
F_MIN_HZ = F_BIN_START * FREQ_RES          # == 300.0 Hz
F_MAX_HZ = (F_BIN_END - 1) * FREQ_RES      # == 1187.5 Hz

# Conv front-end time downsampling factor (see model.py):
#   conv1 stride (2,2) -> time T -> (T + 1) // 2
#   conv2/conv3 stride (1,2) leave time unchanged.
# So one output time step == 2 * HOP == 96 samples == 30 ms.
OUT_HOP = HOP * 2            # 96 samples per model output time step
OUT_FRAME_S = OUT_HOP / SR   # 0.03 s

# --------------------------------------------------------------------------- #
# Vocabulary  (46 classes; index 0 is the CTC blank)
# --------------------------------------------------------------------------- #
# index 0   "<blank>"
# index 1   " "
# 2..27     "A".."Z"
# 28..37    "0".."9"
# 38 '.'  39 ','  40 '?'  41 '/'  42 '-'  43 '=' (<BT>)  44 '+' (<AR>)
# 45 "R~"   (proper Roger: dit + long dah + dit)
VOCAB: list[str] = (
    ["<blank>", " "]
    + [chr(c) for c in range(ord("A"), ord("Z") + 1)]
    + [str(d) for d in range(10)]
    + [".", ",", "?", "/", "-", "=", "+", "R~"]
)

VOCAB_SIZE = len(VOCAB)

assert VOCAB_SIZE == 46, VOCAB_SIZE

BLANK = 0
SPACE = 1

CHAR_TO_IDX: dict[str, int] = {ch: i for i, ch in enumerate(VOCAB) if i != BLANK}
IDX_TO_CHAR: dict[int, str] = {i: ch for i, ch in enumerate(VOCAB)}

# --------------------------------------------------------------------------- #
# Standard ITU Morse code table
# --------------------------------------------------------------------------- #
# Covers every non-blank, non-space character in the vocabulary plus the space
# (word gap).  "=" is the <BT> double-dash / break prosign, "+" is the <AR> end
# of message prosign.  A space carries no elements; it is the 7-unit word gap.
MORSE: dict[str, str] = {
    "A": ".-", "B": "-...", "C": "-.-.", "D": "-..", "E": ".",
    "F": "..-.", "G": "--.", "H": "....", "I": "..", "J": ".---",
    "K": "-.-", "L": ".-..", "M": "--", "N": "-.", "O": "---",
    "P": ".--.", "Q": "--.-", "R": ".-.", "S": "...", "T": "-",
    "U": "..-", "V": "...-", "W": ".--", "X": "-..-", "Y": "-.--",
    "Z": "--..",
    "0": "-----", "1": ".----", "2": "..---", "3": "...--", "4": "....-",
    "5": ".....", "6": "-....", "7": "--...", "8": "---..", "9": "----.",
    ".": ".-.-.-", ",": "--..--", "?": "..--..", "/": "-..-.", "-": "-....-",
    "=": "-...-", "+": ".-.-.",
}

# Word gap in units of a dit (standard PARIS timing is 7 units).
WORD_GAP_UNITS = 7
CHAR_GAP_UNITS = 3
INTRA_GAP_UNITS = 1


# --------------------------------------------------------------------------- #
# Front-end math
# --------------------------------------------------------------------------- #
def hann(n: int = N_FFT) -> np.ndarray:
    """Periodic Hann window: w[n] = 0.5 * (1 - cos(2*pi*n / N_FFT))."""
    return (0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(n) / n))).astype(np.float32)


def frames_from_pcm(pcm: np.ndarray) -> np.ndarray:
    """Uncentered framing: frame k = pcm[k*HOP : k*HOP + N_FFT].

    If the clip is shorter than N_FFT it is zero-padded to N_FFT (one frame).
    Returns a (T, N_FFT) float32 view (read-only); multiply to copy.
    """
    pcm = np.asarray(pcm, dtype=np.float32)
    if pcm.ndim == 2:
        pcm = pcm[:, 0]  # take first channel if stereo sneaks in
    pcm = pcm.reshape(-1)
    n = pcm.shape[0]
    if n < N_FFT:
        pcm = np.pad(pcm, (0, N_FFT - n))
        n = N_FFT
    nf = (n - N_FFT) // HOP + 1
    shape = (nf, N_FFT)
    strides = (pcm.strides[0] * HOP, pcm.strides[0])
    return np.lib.stride_tricks.as_strided(pcm, shape=shape, strides=strides)


def compute_spectrogram(pcm: np.ndarray) -> np.ndarray:
    """Canonical feature map: pcm (float32, mono) -> (T, 72) float32.

    1. window each frame with the periodic Hann window
    2. unnormalised magnitude of the real FFT: mag = |rfft(frame * w)|
    3. slice bins [F_BIN_START, F_BIN_END) == 72 bins, 300.0..1187.5 Hz
    4. noise_q85_log1p normalisation over the *whole* (T, 72) window:
          q85   = np.quantile(mag, 0.85)          # method="linear", on f32
          peak  = mag.max()                        # peak-relative floor
          floor = max(q85, peak * 1e-3, 1e-5)
          feat  = np.log1p(mag / floor)           # -> f32

    The peak-relative term (``peak * 1e-3``) keeps ultra-clean recordings
    (40..60 dB SNR) bounded.  On such a clip ``q85`` can sink to ~1e-5 of the
    carrier peak, so a plain ``max(q85, 1e-5)`` floor would push the feature
    peak up to ``log1p(1e5) ~= 11.5`` (~3x out of distribution) and blow up the
    Hann sidelobes.  Capping the floor at ``peak * 1e-3`` pins the feature peak
    to ``<= log1p(1e3) ~= 6.91`` and keeps the sidelobes cleanly suppressed.

    The linear quantile is defined exactly as (mag flattened to N = T*72,
    sorted ascending s[0..N-1]):  pos = 0.85*(N-1), lo = floor(pos),
    hi = ceil(pos), q85 = s[lo] + (pos - lo) * (s[hi] - s[lo]).

    Note: np.quantile performs the linear interpolation in the input dtype
    (f32).  A f64 interpolation of the same values differs by at most ~1 ULP
    (~6e-8 relative), which is far below the < 1e-4 parity budget, so a Rust
    engine may compute q85 in either f32 or f64.
    """
    frames = frames_from_pcm(pcm)               # (T, N_FFT) float32
    w = hann(N_FFT)
    windowed = frames * w                        # (T, N_FFT) float32
    mag = np.abs(np.fft.rfft(windowed, axis=-1))  # (T, N_FFT//2 + 1) float32
    mag = mag[:, F_BIN_START:F_BIN_END]          # (T, 72) float32
    q85 = float(np.quantile(mag, 0.85))          # method="linear", interpolated in f32
    peak = float(mag.max()) if mag.size else 0.0
    floor = max(q85, peak * 1e-3, 1e-5)
    feat = np.log1p(mag / floor).astype(np.float32)
    return feat


def feat_out_len(T: int) -> int:
    """Number of model output time steps for an input with T spectrogram frames.

    Matches PyTorch `Conv2d(k=3, s=2, p=1)` on the time axis:
        floor((T + 2*1 - 3) / 2) + 1 == (T + 1) // 2
    """
    return (T + 1) // 2


def pcm_to_feat_out_len(n_samples: int) -> int:
    """Model output time steps for a raw PCM length (handles short clips)."""
    n = max(n_samples, N_FFT)
    T = (n - N_FFT) // HOP + 1
    return feat_out_len(T)


def pcm_to_out_idx(n_samples: int) -> int:
    """Map a sample count (from a window's start) to a model output index.

    The model downsamples time by ``OUT_HOP`` samples per output step (conv1
    stride 2 over HOP-sampled frames).  The constant ``N_FFT/2`` receptive-field
    centre is folded into the guard and cancels out in differences, so the linear
    ``n_samples / OUT_HOP`` map stitches consecutive windows with zero drift.
    Returns 0 for non-positive input (so a committed region that begins exactly
    at the window start uses ``t0 = 0``).
    """
    if n_samples <= 0:
        return 0
    return int(round(n_samples / OUT_HOP))


# --------------------------------------------------------------------------- #
# Text <-> token indices
# --------------------------------------------------------------------------- #
def text_to_indices(text: str) -> list[int]:
    """Uppercase and map text to vocabulary indices (unknown chars are dropped).

    Multi-character tokens are matched atomically, left-to-right: the two-char
    proper-Roger token ``"R~"`` (index 45) is recognised before any single-char
    lookup, so ``"R~"`` never falls apart into ``"R"`` + ``"~"``.
    """
    out: list[int] = []
    s = text.upper()
    i = 0
    while i < len(s):
        if s[i : i + 2] == "R~":
            out.append(CHAR_TO_IDX["R~"])
            i += 2
            continue
        idx = CHAR_TO_IDX.get(s[i])
        if idx is not None:
            out.append(idx)
        i += 1
    return out


def indices_to_text(indices) -> str:
    return "".join(IDX_TO_CHAR.get(int(i), "") for i in indices)


# --------------------------------------------------------------------------- #
# CTC greedy decoding
# --------------------------------------------------------------------------- #
def ctc_greedy_decode(log_probs: np.ndarray, blank: int = BLANK) -> list[int]:
    """Greedy best-path CTC decode: collapse repeats, drop blanks.

    log_probs: (T, C) float (log-probabilities).  Returns token indices.
    """
    log_probs = np.asarray(log_probs)
    idx = log_probs.argmax(axis=-1)
    out: list[int] = []
    prev = blank
    for t in idx:
        t = int(t)
        if t != prev and t != blank:
            out.append(t)
        prev = t
    return out


def ctc_greedy_decode_text(log_probs: np.ndarray, blank: int = BLANK) -> str:
    return indices_to_text(ctc_greedy_decode(log_probs, blank))


# --------------------------------------------------------------------------- #
# Streaming sliding-window posterior stitching
# --------------------------------------------------------------------------- #
def streaming_decode(
    logits_fn,
    pcm: np.ndarray,
    window_s: float = 6.0,
    guard_s: float = 1.2,
) -> np.ndarray:
    """Streaming decode of a long clip with exact non-overlapping committed intervals.

    For a *bidirectional* model the logits at time `t` depend on both past and
    future frames.  We therefore process overlapping windows that each carry:

      * up to ``guard_s`` seconds of *left* context (0 on the first window, so
        the very first audio is NOT dropped),
      * a committed region ``[pos, commit_end)`` whose posteriors we keep,
      * up to ``guard_s`` seconds of *right* context (0 on the last window).

    The committed intervals tile the clip exactly (no gap, no overlap):

      * ``step = window_s - 2 * guard_s`` (3.6 s for the defaults).
      * For each window starting at ``pos`` (initially 0):
        - ``s = max(0, pos - guard_s)``  (the actual left context is ``pos - s``)
        - if ``pos + step + guard_s >= N``: ``commit_end = N``, ``e = N`` (the
          last window commits through the end);
        - else ``commit_end = pos + step``, ``e = commit_end + guard_s``.
        - keep output steps ``[t0:t1)`` with ``t0 = pcm_to_out_idx(pos - s)``
          (exactly 0 on the first window) and ``t1 = logp.shape[0]`` on the last
          window else ``pcm_to_out_idx(commit_end - s)``.
        - advance ``pos = commit_end``.

    ``t1 - t0`` is exactly ``step / OUT_HOP`` on every interior window, so the
    kept pieces concatenate with zero drift.

    `logits_fn(feats[T, 72] float32) -> log_probs[T', 46] float32` is the model.
    Returns the stitched log-probabilities (N_out, 46) for the whole clip.
    """
    pcm = np.asarray(pcm, dtype=np.float32).reshape(-1)
    n = pcm.shape[0]

    ws = int(round(window_s * SR))
    gs = int(round(guard_s * SR))
    step = ws - 2 * gs                     # committed samples per window
    if step <= 0:
        raise ValueError("window_s must exceed 2 * guard_s")

    pieces: list[np.ndarray] = []
    pos = 0
    while pos < n:
        s = max(0, pos - gs)               # actual left context = pos - s
        if pos + step + gs >= n:
            commit_end = n                 # last window: commit through the end
            e = n
        else:
            commit_end = pos + step
            e = commit_end + gs
        win = pcm[s:e]
        feats = compute_spectrogram(win)
        logp = np.asarray(logits_fn(feats), dtype=np.float32)
        # Output step t of this window maps to sample s + t*OUT_HOP (the fixed
        # N_FFT/2 receptive-field centre is folded into the guard and cancels in
        # the differences).  t0 is exactly 0 when the committed region begins at
        # the window start (first window), so the first audio is never dropped.
        t0 = pcm_to_out_idx(pos - s)
        t1 = logp.shape[0] if commit_end >= n else pcm_to_out_idx(commit_end - s)
        t0 = min(t0, logp.shape[0])
        t1 = min(t1, logp.shape[0])
        if t1 > t0:
            pieces.append(logp[t0:t1])
        pos = commit_end

    if not pieces:
        feats = compute_spectrogram(pcm)
        return np.asarray(logits_fn(feats), dtype=np.float32)
    return np.concatenate(pieces, axis=0)


def streaming_decode_text(
    logits_fn, pcm: np.ndarray, window_s: float = 6.0, guard_s: float = 1.2
) -> str:
    return ctc_greedy_decode_text(streaming_decode(logits_fn, pcm, window_s, guard_s))
