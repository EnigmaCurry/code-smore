"""Text metrics (CER / WER) shared by train.py and eval.py."""

from __future__ import annotations


def normalize_text(s: str) -> str:
    """Uppercase, collapse whitespace runs, strip; drop characters outside the
    decoder vocabulary (the model never emits them, so they cannot be matched)."""
    from .spec import VOCAB

    keep = {ch for ch in VOCAB if ch != "<blank>"}
    out = []
    in_space = False
    for ch in s.upper():
        if ch.isspace():
            if not in_space and out:
                out.append(" ")
            in_space = True
            continue
        if ch in keep:
            out.append(ch)
            in_space = False
    text = "".join(out).strip()
    return " ".join(text.split())


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        for j in range(1, m + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[m]


def cer(ref: str, hyp: str) -> float:
    """Character error rate over the normalised character strings (0..1)."""
    r = normalize_text(ref)
    h = normalize_text(hyp)
    if len(r) == 0:
        return 0.0 if len(h) == 0 else 1.0
    return levenshtein(r, h) / len(r)


def wer(ref: str, hyp: str) -> float:
    """Word error rate (0..1)."""
    r = normalize_text(ref).split()
    h = normalize_text(hyp).split()
    if len(r) == 0:
        return 0.0 if len(h) == 0 else 1.0
    return levenshtein(" ".join(r), " ".join(h)) / len(r)
