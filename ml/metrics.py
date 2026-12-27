"""Text metrics (CER / WER) shared by train.py and eval.py."""

from __future__ import annotations


def normalize_text(s: str) -> str:
    """Uppercase, collapse whitespace runs, strip; drop characters outside the
    decoder vocabulary (the model never emits them, so they cannot be matched).

    The multi-character proper-Roger token ``"R~"`` is kept intact so it is
    measured as one atomic symbol instead of ``"R"`` + a dropped ``"~"``.
    """
    from .spec import VOCAB

    keep = {ch for ch in VOCAB if ch != "<blank>"}
    s = s.upper()
    tokens: list[str] = []
    i = 0
    n = len(s)
    while i < n:
        if s[i : i + 2] == "R~":
            tokens.append("R~")
            i += 2
            continue
        ch = s[i]
        if ch.isspace():
            tokens.append(" ")
        elif ch in keep:
            tokens.append(ch)
        i += 1

    out: list[str] = []
    in_space = False
    for tok in tokens:
        if tok == " ":
            if not in_space and out:
                out.append(" ")
            in_space = True
        else:
            out.append(tok)
            in_space = False
    return "".join(out).strip()


def _levenshtein_seq(a, b) -> int:
    """Levenshtein distance between two sequences (characters or words)."""
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        ai = a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[m]


def levenshtein(a: str, b: str) -> int:
    """Character-level Levenshtein distance."""
    return _levenshtein_seq(a, b)


def cer(ref: str, hyp: str) -> float:
    """Character error rate over the normalised character strings (0..1).

    An empty reference reports the number of hallucinated characters so a
    false-positive (pure-noise) decode is measured, not silently mapped to 1.0.
    """
    r = normalize_text(ref)
    h = normalize_text(hyp)
    if len(r) == 0:
        return 0.0 if len(h) == 0 else float(len(h))
    return levenshtein(r, h) / len(r)


def wer(ref: str, hyp: str) -> float:
    """Word error rate (0..1): word-level Levenshtein distance over
    ``ref.split()`` vs ``hyp.split()`` divided by the reference word count.

    An empty reference reports the number of hallucinated words (fp_words)."""
    r = normalize_text(ref).split()
    h = normalize_text(hyp).split()
    if len(r) == 0:
        return 0.0 if len(h) == 0 else float(len(h))
    return _levenshtein_seq(r, h) / len(r)
