"""Synthetic 2 m (VHF) CW / SSB / FM(MCW) audio generator + PyTorch Dataset.

Produces baseband audio as it sounds out of a receiver speaker for the 2-metre
amateur band, with realistic keying physics and radio/acoustic impairments.
Everything is numpy/scipy so DataLoader workers can keep a GPU saturated.

The synthesis is intentionally *not* bit-reproducible across numpy versions;
use ``seed=`` (or pass an ``rng``) only when you need a repeatable clip, e.g.
for the parity fixture or the fixed validation buckets.

The training distribution is deliberately broad (see ``_sample_condition``):
~18% ultra-clean crystal-locked clips (+30..+60 dB, zero augmentation leaks),
~12% crisp VHF line-of-sight (+8..+22 dB), ~43% good-to-moderate (+8..+30 dB),
~27% challenging (-5..+8 dB with QSB / FM hiss / QRM / QRN / reverb /
hangover).  This mirrors the real IC-7300 / IC-705 recordings from 40 dB down
to noisy pickups, so the model is not over-fit to clean synthetic audio.
"""

from __future__ import annotations

import math
import os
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

# ~450 common everyday English words (articles, prepositions, pronouns, verbs,
# nouns, adjectives, adverbs, conjunctions).  Deliberately generic prose — no
# Winnie-the-Pooh or any other copyrighted source text.
_WORDS_TEXT = """
THE A AN THIS THAT THESE THOSE I YOU HE SHE IT WE THEY MY YOUR HIS HER ITS
OUR THEIR ME HIM US THEM WHO WHOM WHOSE WHICH WHAT ALL ANY SOME FEW MANY MUCH
EACH EVERY BOTH EITHER NEITHER NO NONE ONE OTHER ANOTHER SUCH OF IN TO FOR
WITH ON AT FROM BY ABOUT INTO THROUGH DURING BEFORE AFTER ABOVE BELOW BETWEEN
UNDER OVER AGAIN AGAINST WITHOUT WITHIN NEAR OFF UP DOWN OUT AROUND BEHIND
BESIDE ALONG ACROSS TOWARD AND BUT OR NOR SO YET IF BECAUSE ALTHOUGH THOUGH
WHILE UNLESS SINCE UNTIL WHEN WHERE WHETHER THAN BE IS ARE WAS WERE BEEN HAVE
HAS HAD DO DOES DID WILL WOULD CAN COULD SHALL SHOULD MAY MIGHT MUST SAY SAID
GO WENT GONE COME CAME GET GOT MAKE MADE KNOW KNEW KNOWN THINK THOUGHT SEE SAW
SEEN TAKE TOOK TAKEN GIVE GAVE GIVEN USE USED FIND FOUND WANT WANTED NEED
NEEDED LIKE LIKED LOOK LOOKED HEAR HEARD LISTEN WORK WORKED CALL CALLED ASK
ASKED ANSWER TELL TOLD SHOW SHOWED BRING BROUGHT BUY BOUGHT SELL SOLD SEND
SENT RECEIVE RECEIVED READ WRITE WROTE RUN RAN WALK WALKED TALK TALKED SPEAK
SPOKE SIT SAT STAND STOOD PUT LET HELP HELPED TRY TRIED KEEP KEPT HOLD HELD
TURN TURNED OPEN OPENED CLOSE CLOSED START STARTED STOP STOPPED FINISH
FINISHED BUILD BUILT LIVE LIVED DIE DIED GROW GREW EAT ATE DRINK DRANK SLEEP
SLEPT FEEL FELT LEAVE LEFT RETURN RETURNED MOVE MOVED CHANGE CHANGED WATCH
WATCHED WAIT WAITED REMEMBER FORGET FORGOT UNDERSTAND BELIEVE HOPE HOPED WISH
WISHED MEAN MEANT CARRY CARRIED PAY PAID COST PLAN PLANNED TIME DAY NIGHT
MORNING EVENING AFTERNOON WEEK MONTH YEAR HOUR MINUTE MOMENT TODAY TOMORROW
YESTERDAY PEOPLE PERSON MAN WOMAN CHILD CHILDREN FAMILY FRIEND HOUSE HOME ROOM
DOOR WINDOW ROAD STREET CITY TOWN COUNTRY WORLD PLACE AREA POINT END PART SIDE
TOP BOTTOM FRONT BACK LEFT RIGHT WAY LIFE WORK JOB NAME WORD NUMBER GROUP KIND
TYPE THING NOTHING SOMETHING EVERYTHING HAND EYE HEAD FACE VOICE EAR HEART
MIND BODY FOOD WATER AIR FIRE LIGHT SOUND MUSIC RADIO SIGNAL STATION ANTENNA
POWER BATTERY WEATHER RAIN SNOW WIND SUN SKY CLOUD MOUNTAIN RIVER LAKE SEA
OCEAN FOREST TREE FIELD CAMP GROUND EARTH MOON STAR BIRD DOG CAT CAR TRUCK
TRAIN BOAT SHIP PLANE BRIDGE SCHOOL STORE SHOP OFFICE BANK PARK BEACH ISLAND
DESERT HILL VALLEY SPRING SUMMER AUTUMN WINTER NORTH SOUTH EAST WEST QUESTION
ANSWER PROBLEM IDEA STORY BOOK PAGE LETTER PAPER PEN TABLE CHAIR BED WALL
FLOOR ROOF GARDEN FARM VILLAGE MARKET MONEY PRICE SIZE SHAPE COLOR WHITE BLACK
RED BLUE GREEN YELLOW BROWN GREY GOOD BAD BIG SMALL LARGE LITTLE LONG SHORT
TALL HIGH LOW OLD NEW YOUNG HOT COLD WARM COOL FAST SLOW EASY HARD HAPPY SAD
CLEAR LOUD QUIET STRONG WEAK FULL EMPTY RIGHT WRONG TRUE FALSE SAME DIFFERENT
BEST WORST BETTER FIRST LAST NEXT ONLY OWN SURE SAFE DARK BRIGHT HEAVY WIDE
NARROW DEEP SHALLOW CLEAN DIRTY DRY WET EARLY LATE FREE BUSY READY SICK WELL
FINE GREAT NICE KIND FAIR CALM WILD HERE THERE NOW THEN SOON LATER ALWAYS
NEVER OFTEN SOMETIMES USUALLY TOO VERY MORE MOST LESS LEAST ALSO JUST STILL
EVEN QUITE RATHER REALLY ALMOST ENOUGH ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT
NINE TEN
"""
WORDS = list(dict.fromkeys(_WORDS_TEXT.split()))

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


# --------------------------------------------------------------------------- #
# Token generators (the balanced ham + natural-English + punctuation corpus)
# --------------------------------------------------------------------------- #
def _prose_token(rng: np.random.Generator) -> str:
    """One natural-English prose token: a common word, with punctuation (, . ?)
    or a hyphenated compound attached naturally, as in real prose."""
    w = rng.choice(WORDS)
    r = rng.random()
    if r < 0.08:
        return w + ","
    if r < 0.13:
        return w + "."
    if r < 0.16:
        return w + "?"
    if r < 0.22:
        return w + "-" + rng.choice(WORDS)
    return w


def _qso_token(rng: np.random.Generator) -> str:
    """One realistic ham QSO element (CQ / DE / callsign / RST 599 / QTH /
    NAME / RIG / ANT / 73 / TU / K / KN / BK / prosigns / grid / 2m freq).

    Both plain Roger (``"R"``) and proper Roger (``"R~"`` — dit + long dah +
    dit) are injected as first-class QSO elements, so natural exchanges like
    ``"R R~"``, ``"R~ TU"``, ``"R~ DE <CALL>"``, ``"R~ 599"`` and bare ``"R~"``
    arise from normal token sequencing while ``"RST"`` / ``"RIG"`` / ``"R"``
    keep the sharp normal-R boundary well represented.
    """
    r = rng.random()
    if r < 0.14:
        return "CQ"
    if r < 0.22:
        return "DE"
    if r < 0.32:
        return _callsign(rng)
    if r < 0.42:
        return "RST"
    if r < 0.48:
        return "599"
    if r < 0.56:
        return rng.choice(["QTH", "NAME", "RIG", "ANT", "PWR", "WX", "OP", "UR"])
    if r < 0.64:
        return rng.choice(["73", "73", "TU", "K", "KN", "BK", "SK"])
    if r < 0.72:
        return "R"
    if r < 0.80:
        return "R~"
    if r < 0.86:
        return _grid(rng)
    if r < 0.92:
        return _freq(rng)
    return rng.choice(["=", "+", "=", "KN", "BK", "?"])


def _callsign_or_group(rng: np.random.Generator) -> str:
    if rng.random() < 0.6:
        return _callsign(rng)
    return _group(rng)


def _random_seq_token(rng: np.random.Generator) -> str:
    """A random character / digit / punctuation / prosign sequence (incl. EEEEE)."""
    if rng.random() < 0.15:
        return "EEEEE"
    n = int(rng.integers(1, 6))
    chars = _LETTERS + _DIGITS + list(".,?/-=+")
    return "".join(rng.choice(chars) for _ in range(n))


# Extreme / non-English-style Morse corpus (v5c): repeated single/short-element
# runs, merge-trap minimal pairs, and 5-char random alphanumeric groups.
# Space-separated single-character strings (e.g. "E I S H 5") are omitted from
# training draws because they inflated 1-char words (+33% vs v4) and biased CTC
# toward inserting bogus spaces inside real 13-19 WPM words; the non-spaced
# runs, merge traps, and 5-char groups preserve extreme-Morse accuracy without
# shifting the word-space prior.  Every generated character is a single
# spec.VOCAB token, so text_to_indices never drops anything.
_EXTREME_RUNS = ["EEEE", "TTTT", "IIII", "MMMM", "SSSS", "HHHH", "OOOO"]
_EXTREME_PAIRS = [
    "ETET", "EET", "TTM", "TTTO", "EEEEH", "TEN",
    "ET AA", "EE II", "TT MM", "TTT OO", "EEEE HH", "TE NN",
]
_EXTREME_SINGLE_SETS = ["E I S H 5", "T M O 0"]


def _extreme_token(rng: np.random.Generator) -> str:
    """One extreme-corpus token: 45% repeated short-element runs, 30% merge-trap
    minimal pairs, and 25% 5-char random alnum groups (0% space-separated
    single-character sets)."""
    r = rng.random()
    if r < 0.45:
        return rng.choice(_EXTREME_RUNS)
    if r < 0.75:
        return rng.choice(_EXTREME_PAIRS)
    return "".join(rng.choice(_ALNUM) for _ in range(5))


def _random_token(
    rng: np.random.Generator, difficulty: float = 0.5, corpus: Optional[str] = None
) -> str:
    """One message token drawn from the balanced corpus mix.

    Default mix: 44% prose, 28% QSO, 13% callsigns/groups, 10% random, 5%
    extreme (single-element runs / merge-trap pairs / 5-char groups).  The
    ``corpus`` hint narrows it (e.g. ``"english_qso"`` for prose + QSO only).
    ``difficulty`` is accepted for API compatibility but no longer skews the
    mix (the SNR / impairment distribution handles difficulty separately).
    """
    if corpus == "english_qso":
        if rng.random() < 0.5:
            return _prose_token(rng)
        return _qso_token(rng)
    r = rng.random()
    if r < 0.44:
        return _prose_token(rng)
    if r < 0.72:
        return _qso_token(rng)
    if r < 0.85:
        return _callsign_or_group(rng)
    if r < 0.95:
        return _random_seq_token(rng)
    return _extreme_token(rng)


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


def _carrier(
    tone_hz: float, n: int, rng: np.random.Generator,
    drift_hz: float = 0.0, chirp_hz_s: float = 0.0,
    env: Optional[np.ndarray] = None,
    onset_chirp_hz: float = 0.0,
    onset_decay_ms: float = 15.0,
) -> np.ndarray:
    """Tone with optional slow frequency drift, a gentle linear chirp, and
    short transient keying-onset FM chirps.

    ``drift_hz == 0`` and ``chirp_hz_s == 0`` gives a crystal-locked steady
    carrier (used for ultra-clean clips).  Realistic drift is 1-10 Hz with a
    ±0..1.5 Hz/s chirp (never the old ±6 Hz/s which produced 60 Hz/clip).

    ``onset_chirp_hz > 0`` adds a decaying ±10..40 Hz FM transient at each
    key-down edge (over ``onset_decay_ms``), matching the strong chirp measured
    on real fists.  The instantaneous frequency is clipped to 350..1100 Hz so
    the tone stays inside the model's front-end band.
    """
    t = np.arange(n, dtype=np.float64) / SR
    if drift_hz > 0.0:
        drift = _slow_signal(rng, n, drift_hz).astype(np.float64)
    else:
        drift = 0.0
    freq = tone_hz + drift + chirp_hz_s * t
    if onset_chirp_hz > 0.0 and env is not None:
        on = env > 0.5
        up = np.zeros(n, dtype=bool)
        up[1:] = on[1:] & ~on[:-1]
        offset = np.zeros(n, dtype=np.float64)
        tau = max(1e-3, onset_decay_ms / 1000.0)
        decay_len = max(1, int(round(3.0 * tau * SR)))
        for idx in np.flatnonzero(up):
            L = min(decay_len, n - idx)
            if L <= 0:
                continue
            sign = 1.0 if rng.random() < 0.5 else -1.0
            amp = float(rng.uniform(0.5, 1.0)) * float(onset_chirp_hz)
            k = np.arange(L, dtype=np.float64)
            offset[idx : idx + L] += sign * amp * np.exp(-k / (tau * SR))
        freq = np.clip(freq + offset, 350.0, 1100.0)
    phase = 2.0 * np.pi * np.cumsum(freq) / SR
    return np.cos(phase).astype(np.float32)


def _jitter(rng: np.random.Generator, sigma: float) -> float:
    return float(np.clip(1.0 + rng.normal(0.0, sigma), 0.6, 1.5))


# Realistic fist jitter scales (element/timing sigma), not the old 0.40+.
# ``sideswiper`` is a manual cootie key with compressed gaps: intra-char gaps
# 0.45..0.85 units (vs ~1.0) and slightly rushed char/word gaps, but with a
# soft 6-12 ms key edge.
_FIST_JITTER = {"straight": 0.22, "bug": 0.12, "paddle": 0.05, "sideswiper": 0.18}

# Absolute element-duration jitter (seconds), added on top of the multiplicative
# jitter (bounded to <= 0.25 * unit0 in ``_render_char_segs`` so dit < dah
# always holds).  Straight keys show up to ~25 ms of dit jitter on real fists
# (measured 24 ms on the SKCC file); electronic keys are essentially jitter-free.
_FIST_DIT_JITTER_S = {"straight": 0.025, "bug": 0.0, "paddle": 0.0, "sideswiper": 0.0}

# v5c augmentation probabilities (applied ONLY on non-clean auto-sampled clips;
# the ~18% ultra-clean bucket and fixed validation buckets have zero leaks).
_CLEAN_PROB = 0.18
# Click trains are mutually exclusive with room reverb and heavy hangover
# (>= 10 ms) so reverberant echoes are never confused with key clicks.
# Eligible non-reverb / non-hangover clips are ~65% of non-clean, so 0.215
# conditional rate yields ~14% click_train share of non-clean clips (~11.5% overall).
_CLICK_TRAIN_COND_PROB = 0.215
# Residual bleed marginal rate on non-clean clips (~13%):
# ~14% * 0.35 + ~86% * 0.095 ≈ 0.131, coupling ~35% of click clips with bleed.
_BLEED_PROB_WITH_CLICK = 0.35
_BLEED_PROB_BASE = 0.095
_ONSET_CHIRP_PROB = 0.13
_ONSET_CHIRP_RANGE_HZ = (8.0, 22.0)
_TWO_STATION_PROB = 0.07

# Farnsworth: applied across ALL speeds <= 30 WPM (including 12-18 WPM,
# matching v4) with char and word gaps scaled together by farn in [1.2, 1.75]
# so word_gap / char_gap stays >= 7/3 nominally while the model sees realistic
# 4.0-5.0 dit-unit inter-character gaps at 13-20 WPM without over-splitting.
_FARNSWORTH_PROB = 0.14
_FARNSWORTH_MIN = 1.2
_FARNSWORTH_MAX = 1.75


def _pick_fist(rng: np.random.Generator) -> str:
    """Sample a keying style: paddle 40%, bug 20%, straight 20%, sideswiper 20%."""
    r = rng.random()
    if r < 0.40:
        return "paddle"
    if r < 0.60:
        return "bug"
    if r < 0.80:
        return "straight"
    return "sideswiper"


def _timing_units(
    wpm: float, rng: np.random.Generator, farnsworth: Optional[bool] = None,
    eff_wpm: Optional[float] = None,
) -> tuple[float, float]:
    """Return ``(unit0, farn)`` for element/gap timing.

    Farnsworth-style gap stretching (``farnsworth`` forced True, or auto-sampled
    at ``_FARNSWORTH_PROB`` when ``wpm <= 30``): elements run at the character
    speed ``wpm`` while char/word gaps are stretched by ``farn``.  When
    ``eff_wpm`` is omitted, ``farn`` is sampled directly in ``[1.3, 2.0]`` so
    inter-char gaps stay clearly shorter than word gaps.  When ``eff_wpm`` is
    given explicitly, ``farn = min(wpm / eff_wpm, 3.0)`` (clamped to
    ``1.0 <= farn <= 3.0``).
    """
    if wpm <= 0.0:
        raise ValueError(f"wpm must be > 0, got {wpm}")
    if farnsworth is None:
        farnsworth = (wpm <= 30.0) and (rng.random() < _FARNSWORTH_PROB)
    if not farnsworth:
        return 1.2 / wpm, 1.0
    unit0 = 1.2 / wpm
    if eff_wpm is None:
        return unit0, float(rng.uniform(_FARNSWORTH_MIN, _FARNSWORTH_MAX))
    if eff_wpm <= 0.0:
        raise ValueError(f"eff_wpm must be > 0, got {eff_wpm}")
    eff_wpm = min(float(eff_wpm), float(wpm))
    return unit0, min(float(wpm) / eff_wpm, 3.0)


def _intra_gap_seconds(
    unit0: float, rng: np.random.Generator, fist: str, js: float
) -> float:
    """Intra-character gap (nominal 1 unit): sideswipers run compressed
    0.45..0.85 units; everyone else jitters around 1 unit."""
    if fist == "sideswiper":
        return float(rng.uniform(0.45, 0.85)) * unit0
    return INTRA_GAP_UNITS * unit0 * _jitter(rng, js)


def _char_gap_seconds(
    unit0: float, farn: float, rng: np.random.Generator, fist: str
) -> float:
    """Character gap (nominal 3 units): normal jitter 2.3..3.8 units, with a
    rare rushed 1.8..2.3 units on ~8% of straight-key clips.  Sideswipers run
    slightly compressed 2.1..2.9 units (still well below the 5.2-unit min word
    gap)."""
    if fist == "sideswiper":
        return float(rng.uniform(2.1, 2.9)) * unit0 * farn
    if fist == "straight" and rng.random() < 0.08:
        return float(rng.uniform(1.8, 2.3)) * unit0 * farn
    base = float(np.clip(rng.normal(3.0, 0.3), 2.3, 3.8))
    return base * unit0 * farn


def _word_gap_seconds(
    unit0: float, farn: float, rng: np.random.Generator, fist: str
) -> float:
    """Word gap (nominal 7 units): normal jitter 5.8..9.5 units (mean ~7.1).
    Sideswipers run 5.2..7.5 units (matching measured WA7PGE 5.2..8.1u while
    keeping a >2.3-unit margin above sideswiper's 2.9u max char gap).
    Straight keys occasionally rush word gaps (~12% of gaps: 5.4..6.2 units),
    staying strictly separated from char gaps (max 3.8u) so the model's
    <space> boundary never collapses into the 4.0..5.0u human char-gap band.
    Both char and word gaps scale together by ``farn``, preserving the >= 7/3
    nominal word/char ratio on every clip."""
    if fist == "sideswiper":
        return float(rng.uniform(5.2, 7.5)) * unit0 * farn
    if fist == "straight" and rng.random() < 0.12:
        return float(rng.uniform(5.4, 6.2)) * unit0 * farn
    base = float(np.clip(rng.normal(7.1, 0.7), 5.8, 9.5))
    return base * unit0 * farn


def _word_symbols(word: str) -> list[str]:
    """Split a word into atomic render symbols, left-to-right.

    The multi-character proper-Roger token ``"R~"`` is kept as one symbol so it
    is never split into ``"R"`` + ``"~"`` (the latter is not in the Morse table
    and would otherwise be silently dropped).
    """
    syms: list[str] = []
    i = 0
    n = len(word)
    while i < n:
        if word[i : i + 2].upper() == "R~":
            syms.append("R~")
            i += 2
            continue
        syms.append(word[i])
        i += 1
    return syms


def _render_proper_roger(
    unit0: float,
    rng: np.random.Generator,
    js: float,
    fist: str,
    long_dah_s: Optional[float] = None,
) -> tuple[list[tuple[bool, float, str]], float]:
    """Render the proper-Roger ``"R~"``: dit (1 unit) -> intra-char gap -> long
    dah -> intra-char gap -> dit (1 unit).

    The long dah is ``max(8 * unit0, rng.uniform(1.0, 4.0))`` seconds by default
    (always >= 8 dot units AND >= 1.0 s, up to 4.0 s), so it can never be
    confused with a slow 6 WPM regular ``R`` dah (~0.6 s) and still fits inside
    a 6 s streaming window.  ``long_dah_s`` overrides it (used by the fixed
    ``proper-roger`` validation bucket).
    """
    segs: list[tuple[bool, float, str]] = []
    dur = 0.0
    if long_dah_s is not None:
        long_dah = float(long_dah_s)
    else:
        long_dah = max(8.0 * unit0, float(rng.uniform(1.0, 4.0)))

    # dit (1 unit)
    d = unit0 * _jitter(rng, js)
    segs.append((True, max(d, 0.5 * unit0), "dit"))
    dur += max(d, 0.5 * unit0)
    # intra-char gap
    g = _intra_gap_seconds(unit0, rng, fist, js)
    segs.append((False, g, "intra"))
    dur += g
    # long dah
    segs.append((True, long_dah, "dah"))
    dur += long_dah
    # intra-char gap
    g = _intra_gap_seconds(unit0, rng, fist, js)
    segs.append((False, g, "intra"))
    dur += g
    # dit (1 unit)
    d = unit0 * _jitter(rng, js)
    segs.append((True, max(d, 0.5 * unit0), "dit"))
    dur += max(d, 0.5 * unit0)
    return segs, dur


def _text_to_segments(
    text: str,
    wpm: float,
    ratio: float,
    rng: np.random.Generator,
    fist: str = "auto",
    long_dah_s: Optional[float] = None,
    farnsworth: Optional[bool] = None,
    eff_wpm: Optional[float] = None,
) -> list[tuple[bool, float, str]]:
    """Expand text into (on, duration_seconds, kind) segments with jitter.

    Standard PARIS timing: dit = 1.2/wpm s, dah = ratio*dit, intra-char gap =
    1 unit, char gap = 3 units, word gap = 7 units.  ``ratio`` is the dit/dah
    length ratio (iambic 2.8-3.2, straight/bug 2.2-4.2).  Optional Farnsworth
    spacing (``_timing_units``) stretches char/word gaps to a slower effective
    speed at the same element speed.  ``fist`` scales the timing jitter:
    straight-key (sloppiest) > bug > paddle (cleanest).

    The multi-character token ``"R~"`` (proper Roger) is rendered atomically
    (dit + long dah + dit) via ``_render_char_segs``.
    """
    if fist == "auto":
        fist = _pick_fist(rng)
    js = _FIST_JITTER[fist]
    unit0, farn = _timing_units(wpm, rng, farnsworth, eff_wpm)
    segs: list[tuple[bool, float, str]] = []
    words = text.split()
    for wi, word in enumerate(words):
        if wi > 0:
            segs.append((False, _word_gap_seconds(unit0, farn, rng, fist), "word"))
        for ci, sym in enumerate(_word_symbols(word)):
            char_segs, _ = _render_char_segs(sym, unit0, ratio, rng, js, fist, long_dah_s)
            if not char_segs:
                continue
            if ci > 0:
                segs.append((False, _char_gap_seconds(unit0, farn, rng, fist), "char"))
            segs.extend(char_segs)
    return segs


def _render_char_segs(
    ch: str,
    unit0: float,
    ratio: float,
    rng: np.random.Generator,
    js: float,
    fist: str,
    long_dah_s: Optional[float] = None,
) -> tuple[list[tuple[bool, float, str]], float]:
    """Render one symbol's elements (no leading gap).  Returns (segs, dur_s).

    ``"R~"`` (proper Roger) is rendered as dit + long dah + dit (see
    ``_render_proper_roger``); every other symbol comes from the Morse table.
    """
    if ch.upper() == "R~":
        return _render_proper_roger(unit0, rng, js, fist, long_dah_s)
    code = MORSE.get(ch.upper())
    if not code:
        return [], 0.0
    segs: list[tuple[bool, float, str]] = []
    dur = 0.0
    jm = _FIST_DIT_JITTER_S.get(fist, 0.0)  # absolute jitter in seconds (straight keys)
    j_add = min(jm, 0.25 * unit0)  # bound relative to unit0 so dit <= 1.75*unit0 < 1.8*unit0 <= dah
    for ei, sym in enumerate(code):
        if ei > 0:
            g = _intra_gap_seconds(unit0, rng, fist, js)
            segs.append((False, g, "intra"))
            dur += g
        d = unit0 if sym == "." else ratio * unit0
        d *= _jitter(rng, js)
        if j_add > 0.0:
            d += float(rng.uniform(-j_add, j_add))
        d = max(d, 0.5 * unit0 if sym == "." else 1.8 * unit0)
        segs.append((True, d, "dit" if sym == "." else "dah"))
        dur += d
    return segs, dur


def fit_message(
    rng: np.random.Generator,
    difficulty: float,
    *,
    wpm: float,
    ratio: float,
    fist: str = "auto",
    budget_s: float,
    lead_s: float = 0.3,
    corpus: Optional[str] = None,
    internal_pause_prob: float = 0.08,
    farnsworth: Optional[bool] = None,
    eff_wpm: Optional[float] = None,
) -> tuple[str, list[tuple[bool, float, str]]]:
    """Build a message whose Morse rendering fits inside ``budget_s`` seconds.

    Characters are appended one at a time (up to 20 tokens); a character (and
    its preceding gap) is committed only when its *entire* Morse code fits in
    the remaining budget, so the envelope is NEVER truncated mid-character and
    the returned text label matches the audio exactly.  The leading silence
    (``lead_s``) is emitted as a real segment, an occasional internal 1-2 s
    pause is folded into a word gap (~8% of clips), and trailing silence is
    added by the caller.  Multi-word tokens (the extreme corpus's space-separated
    single characters) are split into words so each gets a real word gap.
    Returns ``(text, segs)``.
    """
    if fist == "auto":
        fist = _pick_fist(rng)
    js = _FIST_JITTER[fist]
    unit0, farn = _timing_units(wpm, rng, farnsworth, eff_wpm)

    # A single optional internal pause (1-2 s), applied to the first word gap.
    pause_s: Optional[float] = None
    if rng.random() < internal_pause_prob:
        pause_s = float(rng.uniform(1.0, 2.0))

    text = ""
    segs: list[tuple[bool, float, str]] = []
    if lead_s > 0:
        segs.append((False, lead_s, "lead"))
    dur = lead_s
    for _ in range(int(rng.integers(1, 21))):
        token = _random_token(rng, difficulty, corpus).upper()
        for word in token.split():
            for ci, sym in enumerate(_word_symbols(word)):
                char_segs, char_dur = _render_char_segs(sym, unit0, ratio, rng, js, fist)
                if not char_segs:
                    continue
                gap = 0.0
                gap_kind = "char"
                if text:
                    if ci == 0:
                        gap = _word_gap_seconds(unit0, farn, rng, fist)
                        if pause_s is not None:
                            gap += pause_s
                            pause_s = None
                        gap_kind = "word"
                    else:
                        gap = _char_gap_seconds(unit0, farn, rng, fist)
                if text and dur + gap + char_dur > budget_s:
                    # this whole character (plus its gap) would overflow -> stop.
                    # (The very first character is always committed so the message
                    #  is never empty, even if the budget is tiny / WPM very slow.)
                    return text, segs
                if gap > 0:
                    segs.append((False, gap, gap_kind))
                    dur += gap
                    if gap_kind == "word":
                        # the space token must match the word gap rendered in audio
                        text += " "
                segs.extend(char_segs)
                dur += char_dur
                text += sym
    return text, segs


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


def _add_broadband_clicks(
    sig: np.ndarray,
    env: np.ndarray,
    rng: np.random.Generator,
    amp: float,
    tone_hz: float = 700.0,
) -> np.ndarray:
    """Add AC2K-calibrated trains of broadband / off-carrier key-click bursts
    in key-up gaps before key-down edges.

    Empirically calibrated against real AC2K click failures (``THINGS`` ->
    ``4HINGS``, ``JUNE`` -> ``H2UNE``, ``SKED`` -> ``5KED``, ``HAY`` -> ``5AY``):
    multi-pulse trains (2-7 discrete 22-52 ms bursts spaced 55-95 ms apart
    across the 140-420 ms leading up to a key-down edge) carrying predominantly
    off-carrier sideband energy (outside ``tone_hz +- 230..450 Hz``, 80-180 Hz
    bandwidth plus a 50% wobbled off-carrier ring) mixed with 8% full-passband
    (310-1170 Hz) broadband click splatter.

    Because the dominant click energy sits off-carrier in the 300-1187.5 Hz
    spectrogram band, the CW tone remains human-copyable and recovers sharply
    under a +-150 Hz 2nd-order Butterworth bandpass, while causing extra-dit /
    digit-substitution failures on uncalibrated models (e.g. v4_best).
    Whole-track filtering keeps cost to ~3 ms per 5 s clip.
    """
    n = env.shape[0]
    out = np.asarray(sig, dtype=np.float32).copy()
    if n < 32 or amp <= 0.0:
        return out

    on = env > 0.5
    up = np.flatnonzero(on[1:] & ~on[:-1]) + 1
    down = np.flatnonzero(~on[1:] & on[:-1]) + 1
    if up.size == 0:
        return out

    # Collect INTERNAL key-up gaps >= 90 ms strictly AFTER the first key-down.
    # Never stamp clicks in lead-in silence (0, up[0]): real AC2K key clicks
    # arise from prior key-up / relay chatter inside an ongoing transmission,
    # and lead-in clicks taught the model to drop/corrupt the first character
    # after silence (THEN->BHEN, ONE->MNE, OUR->MUR, RST->NST).
    min_gap = int(round(0.090 * SR))
    gaps: list[tuple[int, int]] = []
    di = 0
    for u in up:
        while di + 1 < down.size and down[di + 1] < u:
            di += 1
        if di < down.size and down[di] < u:
            g0 = int(down[di])
            g1 = int(u)
            if (g1 - g0) >= min_gap:
                gaps.append((g0, g1))
    if not gaps:
        return out

    click_env = np.zeros(n, dtype=np.float32)

    def _stamp_gap(g0: int, g1: int) -> bool:
        gap_s = (g1 - g0) / SR
        train_span_s = min(gap_s - 0.015, float(rng.uniform(0.14, 0.42)))
        if train_span_s < 0.055:
            return False
        spacing_s = float(rng.uniform(0.055, 0.095))
        n_pulses = min(7, max(2, int(round(train_span_s / spacing_s))))
        t_end = g1 - int(round(rng.uniform(0.015, 0.045) * SR))
        gap_gain = float(rng.uniform(0.75, 1.25))
        stamped = False
        for pi in range(n_pulses):
            dur_s = float(rng.uniform(0.022, 0.052))
            dur = max(8, int(round(dur_s * SR)))
            center = t_end - int(round((pi * spacing_s + rng.uniform(-0.012, 0.012)) * SR))
            pos = max(g0 + 4, min(center - dur // 2, g1 - dur - 2))
            if pos < 0 or pos + dur > n:
                continue
            win = np.hanning(dur).astype(np.float32) * (gap_gain * float(rng.uniform(0.65, 1.20)))
            click_env[pos : pos + dur] = np.maximum(click_env[pos : pos + dur], win)
            stamped = True
        return stamped

    # Uniform probability across eligible internal gaps (no fixed 250 ms step
    # threshold that asymmetrically biases char-gap vs word-gap at 13-18 WPM).
    any_click = False
    for g0, g1 in gaps:
        if rng.random() > 0.65:
            continue
        if _stamp_gap(g0, g1):
            any_click = True

    if not any_click:
        # Ensure explicit click_train=True always stamps at least the longest gap.
        g0, g1 = max(gaps, key=lambda g: g[1] - g[0])
        if not _stamp_gap(g0, g1):
            return out

    # Off-carrier click sideband(s) well outside tone_hz +- 150 Hz so +-150 Hz
    # Butterworth bandpass strips them cleanly, bounded inside [305, 1185] Hz.
    off_lo_cfg, off_hi_cfg = 230.0, 450.0
    can_hi = (tone_hz + off_lo_cfg) < 1130.0
    can_lo = (tone_hz - off_lo_cfg) > 340.0
    if can_hi and can_lo:
        r_s = rng.random()
        if r_s < 0.30:
            sides = [1.0, -1.0]
        elif r_s < 0.65:
            sides = [1.0]
        else:
            sides = [-1.0]
    elif can_hi:
        sides = [1.0]
    else:
        sides = [-1.0]

    raw_noise = rng.standard_normal(n).astype(np.float32)
    oob = np.zeros(n, dtype=np.float32)
    for sgn in sides:
        max_off = (1130.0 - tone_hz) if sgn > 0 else (tone_hz - 340.0)
        lo_off = min(off_lo_cfg, max_off)
        hi_off = min(off_hi_cfg, max_off)
        off = float(rng.uniform(lo_off, max(lo_off + 1.0, hi_off)))
        fc = float(np.clip(tone_hz + sgn * off, 340.0, 1130.0))
        bw = float(rng.uniform(80.0, 180.0))
        lo = max(305.0, fc - bw / 2.0)
        hi = min(1185.0, fc + bw / 2.0)
        if hi <= lo + 30.0:
            hi = min(1190.0, lo + 40.0)
        sos_sb = sps.butter(3, [lo, hi], btype="band", fs=SR, output="sos")
        sb_n = sps.sosfilt(sos_sb, raw_noise).astype(np.float32)
        sb_n /= float(np.sqrt(np.mean(sb_n.astype(np.float64) ** 2))) + 1e-9
        drift = _slow_signal(rng, n, 18.0).astype(np.float64)
        ph = 2.0 * np.pi * np.cumsum(fc + drift) / SR + float(rng.uniform(0.0, 2.0 * np.pi))
        sb_t = np.cos(ph).astype(np.float32)
        sb_t /= float(np.sqrt(np.mean(sb_t.astype(np.float64) ** 2))) + 1e-9
        oob += 0.50 * sb_n + 0.50 * sb_t
    oob /= float(np.sqrt(np.mean(oob.astype(np.float64) ** 2))) + 1e-9

    # Small broadband component across 310-1170 Hz for realistic key-click skirts.
    sos_br = sps.butter(2, [310.0, 1170.0], btype="band", fs=SR, output="sos")
    br = sps.sosfilt(sos_br, raw_noise).astype(np.float32)
    br /= float(np.sqrt(np.mean(br.astype(np.float64) ** 2))) + 1e-9
    src = 0.92 * oob + 0.08 * br
    src /= float(np.sqrt(np.mean(src.astype(np.float64) ** 2))) + 1e-9

    out = out + (src * click_env * float(amp * 1.4)).astype(np.float32)
    return out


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
    elif kind == "cw_band":
        # Narrow 200-1000 / 300-1200 Hz CW receiver filter (2 m / HF CW).
        lo = float(rng.uniform(200.0, 300.0))
        hi = float(rng.uniform(1000.0, 1200.0))
        sos = sps.butter(4, [lo, hi], btype="band", fs=SR, output="sos")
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


def _narrow_cw_band_noise(
    n: int,
    rng: np.random.Generator,
    center_hz: Optional[float] = None,
    width_hz: Optional[float] = None,
) -> np.ndarray:
    """Steep narrow CW-filter band noise (unit RMS) mimicking the IC-705 DSP CW
    filter hump: a 6th-order Butterworth bandpass of white noise, 150..600 Hz
    wide, centred anywhere in 400..900 Hz, plus occasional subtle atmospheric
    clicks/pops inside that passband (added as tiny impulses *before* the filter
    so the filter rings them into in-band pops)."""
    center = float(center_hz if center_hz is not None else rng.uniform(400.0, 900.0))
    width = float(width_hz if width_hz is not None else rng.uniform(150.0, 600.0))
    lo = max(30.0, center - width / 2.0)
    hi = min(SR / 2.0 - 30.0, center + width / 2.0)
    if hi <= lo + 40.0:
        hi = lo + 40.0
    x = rng.standard_normal(n).astype(np.float32)
    if rng.random() < 0.7:
        for _ in range(int(rng.integers(1, 5))):
            pos = int(rng.integers(0, max(1, n - 1)))
            amp = float(rng.uniform(0.15, 0.5) * rng.choice([-1.0, 1.0]))
            dur = int(rng.integers(1, 4))
            dur = min(dur, n - pos)
            x[pos : pos + dur] += amp
    sos = sps.butter(6, [lo, hi], btype="band", fs=SR, output="sos")
    x = sps.sosfilt(sos, x).astype(np.float32)
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) + 1e-9
    return (x / rms).astype(np.float32)


def _narrow_cw_filter(sig: np.ndarray, tone_hz: float, rng: np.random.Generator) -> np.ndarray:
    """Narrow IC-705 CW-filter shaping (250..800 Hz band around ``tone_hz``)."""
    width = float(rng.uniform(250.0, 800.0))
    lo = max(30.0, tone_hz - width / 2.0)
    hi = min(SR / 2.0 - 30.0, tone_hz + width / 2.0)
    if hi <= lo + 40.0:
        hi = lo + 40.0
    sos = sps.butter(6, [lo, hi], btype="band", fs=SR, output="sos")
    return sps.sosfilt(sos, sig).astype(np.float32)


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
    """Off-frequency interfering CW tone(s), returned at unit RMS so the caller
    can scale them relative to the target signal (keeping the target dominant)."""
    out = np.zeros(n, dtype=np.float32)
    t = np.arange(n, dtype=np.float64) / SR
    for _ in range(int(rng.integers(1, 3))):
        f = main_tone + float(rng.choice([-1.0, 1.0]) * rng.uniform(40.0, 180.0))
        gate = (
            np.sin(2.0 * np.pi * rng.uniform(0.3, 1.5) * t + rng.uniform(0, 2 * np.pi))
            > rng.uniform(-0.5, 0.3)
        ).astype(np.float32)
        out += np.sin(2.0 * np.pi * f * t).astype(np.float32) * gate
    rms = float(np.sqrt(np.mean(out.astype(np.float64) ** 2))) + 1e-9
    return (out / rms).astype(np.float32)


def _hum(rng: np.random.Generator, n: int) -> np.ndarray:
    f = float(rng.choice([50.0, 60.0, 100.0, 120.0]))
    t = np.arange(n, dtype=np.float64) / SR
    amp = float(rng.uniform(0.01, 0.08))
    out = amp * np.sin(2.0 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
    for h in (2, 3):
        out += amp / h * np.sin(2.0 * np.pi * f * h * t + rng.uniform(0, 2 * np.pi))
    return out.astype(np.float32)


def _qrn(rng: np.random.Generator, n: int) -> np.ndarray:
    """QRN static impulse crashes + FM squelch open/close noise bursts.

    Returned unscaled so the caller can scale them relative to ``target_rms``.
    """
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


def _soft_clip(sig: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Mild soft clipping (a gentle limiter).  A memoryless `tanh` nonlinearity
    applied to the *whole* signal+noise mixture preserves the SNR ratio for the
    (small-signal) operating region and does not pump noise in the gaps."""
    thr = float(rng.uniform(0.7, 1.5))
    return (np.tanh(sig / thr) * thr).astype(np.float32)


def _reverb(sig: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Short room reverb (1-3 feedback combs up to 75 ms, covering acoustic
    speaker-to-mic room reflections like indirect-sample.flac) + mic coloration."""
    out = sig.astype(np.float64)
    for _ in range(int(rng.integers(1, 4))):
        d = int(rng.uniform(0.005, 0.075) * SR)
        g = float(rng.uniform(0.1, 0.42))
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
def _pick_keying(rng: np.random.Generator) -> dict:
    """Sample keying parameters.  Paddle (2.8-3.2 ratio) 40%, straight
    (2.2-4.2 ratio, up to the ~4.17 measured on SKCC straight keys) 20%, bug
    (2.2-4.0) 20%, sideswiper (2.3-3.2, soft 6-12 ms edge, compressed gaps)
    20%."""
    wpm = float(np.exp(rng.uniform(np.log(6.0), np.log(45.0))))
    tone_hz = float(rng.uniform(360.0, 1080.0))
    rise_ms = float(rng.uniform(1.0, 12.0))
    fist = _pick_fist(rng)
    if fist == "paddle":
        ratio = float(rng.uniform(2.8, 3.2))
    elif fist == "sideswiper":
        ratio = float(rng.uniform(2.3, 3.2))
        rise_ms = float(rng.uniform(6.0, 12.0))
    elif fist == "straight":
        # Realistic straight-key / SKCC speeds (6-28 WPM; manual straight keys
        # don't send 45 WPM, and capping WPM keeps additive jitter well-behaved).
        wpm = float(np.exp(rng.uniform(np.log(6.0), np.log(28.0))))
        ratio = float(rng.uniform(2.2, 4.2))
    else:
        ratio = float(rng.uniform(2.2, 4.0))
    return dict(wpm=wpm, tone_hz=tone_hz, ratio=ratio, rise_ms=rise_ms, fist=fist)


def _sample_condition(rng: np.random.Generator) -> dict:
    """Sample one clip's SNR + impairment condition (the sim-to-real split).

    ~18% ultra-clean (+30..+60 dB, crystal-locked, zero impairments and zero
    v5c augmentation leaks), ~12% crisp VHF line-of-sight (narrow CW filter
    noise +8..+22 dB, tiny fading/hangover, gentle linear VFO drift), ~43%
    good-to-moderate (+8..+30 dB), ~27% challenging (-5..+8 dB with QSB,
    colored FM hiss, QRM, QRN, reverb/hangover — matching v4's challenging and
    reverb/hangover shares so reverberant/indirect audio never drifts).
    """
    r = rng.random()
    if r < _CLEAN_PROB:
        return dict(
            snr_db=float(rng.uniform(30.0, 60.0)),
            fade_depth=0.0,
            noise_kind="white",
            hangover_ms=0.0,
            qrm_prob=0.0,
            hum_prob=0.0,
            squelch_prob=0.0,
            reverb_prob=0.0,
            bandpass=False,
            narrow_cw=False,
            steady=True,
            clean=True,
        )
    # 12% overall: crisp VHF CW/SSB line-of-sight channel — narrow CW-filter
    # noise, low QSB/hangover, gentle linear VFO drift, soft key shaping.
    if r < _CLEAN_PROB + 0.12:
        return dict(
            snr_db=float(rng.uniform(8.0, 22.0)),
            fade_depth=float(rng.uniform(0.0, 0.1)),
            noise_kind="cw_band",
            hangover_ms=float(rng.uniform(0.0, 3.0)),
            qrm_prob=0.0,
            hum_prob=0.0,
            squelch_prob=0.0,
            reverb_prob=0.0,
            bandpass=False,
            narrow_cw=bool(rng.random() < 0.20),
            steady=True,
            crisp=True,
        )
    if r < _CLEAN_PROB + 0.12 + 0.43:
        return dict(
            snr_db=float(rng.uniform(8.0, 30.0)),
            fade_depth=float(rng.uniform(0.0, 0.5)),
            noise_kind=rng.choice(["white", "white", "highpass"]),
            hangover_ms=float(rng.uniform(10.0, 55.0)) if rng.random() < 0.22 else 0.0,
            qrm_prob=float(rng.uniform(0.0, 0.3)),
            hum_prob=float(rng.uniform(0.0, 0.3)),
            squelch_prob=float(rng.uniform(0.0, 0.2)),
            reverb_prob=float(rng.uniform(0.0, 0.24)),
            bandpass=True,
            narrow_cw=bool(rng.random() < 0.20),
            steady=rng.random() < 0.5,
        )
    return dict(
        snr_db=float(rng.uniform(-5.0, 8.0)),
        fade_depth=float(rng.uniform(0.3, 1.0)),
        noise_kind=rng.choice(["white", "highpass", "bandpass", "tilt"]),
        hangover_ms=float(rng.uniform(10.0, 55.0)) if rng.random() < 0.38 else 0.0,
        qrm_prob=float(rng.uniform(0.1, 0.6)),
        hum_prob=float(rng.uniform(0.0, 0.4)),
        squelch_prob=float(rng.uniform(0.1, 0.5)),
        reverb_prob=float(rng.uniform(0.12, 0.54)),
        bandpass=True,
        narrow_cw=bool(rng.random() < 0.20),
        steady=rng.random() < 0.5,
    )


def _sample_drift_chirp(
    cond: dict, rng: np.random.Generator, crisp: bool
) -> tuple[float, float]:
    """Carrier drift/chirp for a sampled condition: crisp VHF = gentle linear
    VFO drift, steady = crystal-locked, otherwise 1-10 Hz drift + ±0..1.5 Hz/s."""
    if crisp:
        return 0.0, float(rng.uniform(0.05, 0.4)) * float(rng.choice([-1.0, 1.0]))
    if cond["steady"]:
        return 0.0, 0.0
    return (
        float(rng.uniform(1.0, 10.0)),
        float(rng.uniform(0.0, 1.5)) * float(rng.choice([-1.0, 1.0])),
    )


def _normalize_pad(sig: np.ndarray, min_duration_s: float) -> np.ndarray:
    """Peak-normalize to 0.95 and pad to ``min_duration_s`` (never truncates)."""
    sig = sig - float(np.mean(sig))
    peak = float(np.abs(sig).max()) + 1e-9
    sig = (sig / peak * 0.95).astype(np.float32)
    min_n = int(round(min_duration_s * SR))
    if sig.shape[0] < min_n:
        sig = np.concatenate([sig, np.zeros(min_n - sig.shape[0], dtype=np.float32)])
    return sig


def _render(
    segs,
    *,
    tone_hz: float,
    rise_s: float,
    snr_db: float,
    fade_depth: float,
    noise_kind: Optional[str],
    hangover_ms: Optional[float],
    qrm_prob: float,
    hum_prob: float,
    squelch_prob: float,
    reverb_prob: float,
    bandpass: bool,
    narrow_cw: bool = False,
    min_duration_s: float,
    tail_s: float,
    drift_hz: float = 0.0,
    chirp_hz_s: float = 0.0,
    bleed_db: float = 0.0,
    click_train: bool = False,
    onset_chirp_hz: float = 0.0,
    onset_decay_ms: float = 15.0,
    rng: np.random.Generator,
    return_info: bool = False,
):
    env = _envelope(segs, rise_s, rng)

    # Key-up acoustic / reverb hangover tail (10-55 ms), as observed in real
    # recordings: convolve the keying envelope with a short exponential room IR
    # so dits ring on and gaps close up.  Only ~20% of non-ultra-clean clips
    # (the caller decides; this is the fallback default) so the model masters
    # both crisp direct rigs AND reverberant acoustic/indirect pickup.
    if hangover_ms is None:
        hangover_ms = float(rng.uniform(10.0, 55.0)) if rng.random() < 0.20 else 0.0
    if hangover_ms > 0:
        tau = hangover_ms / 1000.0
        L = max(1, int(round(tau * SR * 4)))
        h = np.exp(-np.arange(L) / (tau * SR)).astype(np.float32)
        h /= h.sum()
        # Causal exponential tail: mode="full"[:n] never shifts the envelope
        # left or clips a leading element when lead_s is small.
        env = np.convolve(env, h, mode="full")[: env.shape[0]].astype(np.float32)
        env = np.clip(env, 0.0, None)

    n = env.shape[0]
    carrier = _carrier(
        tone_hz, n, rng, drift_hz, chirp_hz_s,
        env, onset_chirp_hz, onset_decay_ms,
    )
    clean = (carrier * env).astype(np.float32)

    # Key-up residual carrier bleed: a steady -20..-40 dB copy of the carrier
    # during key-up intervals (the -23..-32 dB BFO/monitor bleed measured on real
    # QSOs), bounded to the transmission (first..last key-down) so the leading /
    # trailing silence stays silent and ramping smoothly without a step jump.
    if bleed_db > 0.0:
        on = env > 0.5
        idx = np.flatnonzero(on)
        if idx.size:
            tx = np.zeros(n, dtype=bool)
            tx[idx[0] : idx[-1] + 1] = True
            bleed_amp = float(10.0 ** (-bleed_db / 20.0))
            eff_env = np.where(tx, np.maximum(env, bleed_amp), env).astype(np.float32)
            clean = (carrier * eff_env).astype(np.float32)

    # AC2K-calibrated broadband / off-carrier key-click trains in key-up gaps
    # (mix of moderate 0.38..0.55 and strong 0.55..0.78 relative amplitudes).
    if click_train:
        clean = _add_broadband_clicks(
            clean, env, rng, float(rng.uniform(0.38, 0.78)), tone_hz=tone_hz
        )

    # Target tone through the channel (fading + bandpass), so the SNR reference
    # is the signal *actually present* (fading included), measured BEFORE gain.
    target = _qsb(clean, rng, fade_depth)
    if bandpass:
        target = _bandpass(target, rng)
    if narrow_cw:
        # Narrow IC-705 CW-filter shaping (250..800 Hz around the carrier) so
        # the model sees CW signals sitting inside a narrow DSP passband too.
        target = _narrow_cw_filter(target, tone_hz, rng)
    active = env > 0.5
    ref_power = float(np.mean(target[active] ** 2)) if np.any(active) else 1e-12
    ref_power = max(ref_power, 1e-12)
    target_rms = float(np.sqrt(ref_power))

    sig = target
    if rng.random() < qrm_prob:
        # Interfering CW scaled relative to the target so it stays dominant.
        sig = sig + _qrm(rng, n, tone_hz) * (target_rms * float(rng.uniform(0.1, 0.6)))
    if rng.random() < hum_prob:
        sig = sig + _hum(rng, n) * target_rms

    # Add noise at the EXACT requested target SNR (relative to ref_power).
    noise = _noise(n, rng, noise_kind)
    p_noise = float(np.mean(noise.astype(np.float64) ** 2)) + 1e-12
    noise = noise * np.sqrt((ref_power / (10.0 ** (snr_db / 10.0))) / p_noise).astype(np.float32)
    sig = sig + noise

    if rng.random() < squelch_prob:
        # QRN impulses/bursts scaled relative to the target RMS (not raw
        # unscaled 0.2-1.2 amplitudes, which drowned ultra-clean clips).
        sig = sig + _qrn(rng, n) * (target_rms * float(rng.uniform(0.3, 1.2)))
    sig = _soft_clip(sig, rng)
    if rng.random() < reverb_prob:
        sig = _reverb(sig, rng)

    # Random overall output gain AFTER mixing signal + noise (SNR-invariant).
    gain = float(rng.uniform(0.01, 1.0))
    sig = sig * gain

    # trailing silence + pad to min duration (never truncates the rendered Morse).
    tail = int(round(tail_s * SR))
    sig = np.concatenate([sig, np.zeros(tail, dtype=np.float32)])
    sig = _normalize_pad(sig, min_duration_s)

    if return_info:
        info = dict(
            snr_db=snr_db,
            gain=gain,
            ref_power=ref_power,
            noise_power=float(np.mean(noise.astype(np.float64) ** 2)),
            target=target,
            noise=noise,
            env=env,
            n=n,
            bleed_db=bleed_db,
            click_train=bool(click_train),
            onset_chirp_hz=onset_chirp_hz,
        )
        return sig, info
    return sig


def generate_noise_only(
    rng: np.random.Generator,
    duration_s: float,
    *,
    kind: Optional[str] = None,
    qrn_prob: float = 0.3,
    hum_prob: float = 0.25,
    center_hz: Optional[float] = None,
    width_hz: Optional[float] = None,
) -> np.ndarray:
    """Realistic *no-CW* receiver audio (``text == ""``): idle noise, open
    squelch, or near-digital silence — so the model learns to emit zero phantom
    characters during pauses.

    ``kind`` selects the base noise regime (``None`` = random, with
    ``"narrow_cw_band"`` sampled at >= 40% of synthetic pure-noise clips):

      * ``"narrow_cw_band"`` — steep 6th-order narrow CW-filter band noise
        (150..600 Hz wide, centred 400..900 Hz) mimicking the IC-705 250/500 Hz
        DSP CW filter humps that sit +15..25 dB above the outer-bin q85 floor.
        ``center_hz`` / ``width_hz`` override the sampled centre/width.
      * ``"cw_band"`` — band-limited CW receiver noise (200-1000 / 300-1200 Hz)
      * ``"white"``    — wideband white noise
      * ``"hiss"``     — FM-discriminator hiss (highpass / tilt colored)
      * ``"silence"``  — near-digital silence (amplitude 1e-4..1e-2, so the
        ``floor = max(q85, peak*1e-3, 1e-5)`` feature normalisation is exercised
        on silence too)

    Optional mains hum and QRN static crashes / squelch bursts are added on top
    (scaled relative to the noise amplitude).  The clip is NOT peak-normalised,
    so near-silence stays genuinely quiet.  Returns float32 mono PCM.
    """
    n = max(int(round(duration_s * SR)), spec.N_FFT)
    if kind is None:
        r = rng.random()
        if r < 0.40:
            kind = "narrow_cw_band"
        elif r < 0.60:
            kind = "cw_band"
        elif r < 0.75:
            kind = "white"
        elif r < 0.90:
            kind = "hiss"
        else:
            kind = "silence"

    if kind == "silence":
        x = rng.standard_normal(n).astype(np.float32)
        rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) + 1e-9
        x = (x / rms).astype(np.float32)
        amp = float(rng.uniform(1e-4, 1e-2))
        # Keep near-silence genuinely quiet: no hum/QRN, just residual noise.
        x = x * amp
    else:
        if kind == "hiss":
            x = _noise(n, rng, rng.choice(["highpass", "tilt"]))
        elif kind == "narrow_cw_band":
            x = _narrow_cw_band_noise(n, rng, center_hz, width_hz)  # unit-RMS
        else:
            x = _noise(n, rng, kind)  # unit-RMS
        amp = float(rng.uniform(0.02, 0.6))
        x = x * amp
        if rng.random() < hum_prob:
            x = x + _hum(rng, n) * (amp * float(rng.uniform(0.3, 1.5)))
        if rng.random() < qrn_prob:
            x = x + _qrn(rng, n) * (amp * float(rng.uniform(1.0, 4.0)))

    x = x - float(np.mean(x))
    return x.astype(np.float32)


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
    tail_s: float = 0.25,
    qrm_prob: float = 0.6,
    hum_prob: float = 0.5,
    squelch_prob: float = 0.5,
    reverb_prob: float = 0.35,
    bandpass: bool = True,
    narrow_cw: bool = False,
    drift_hz: float = 0.0,
    chirp_hz_s: float = 0.0,
    long_dah_s: Optional[float] = None,
    bleed_db: float = 0.0,
    click_train: bool = False,
    onset_chirp_hz: float = 0.0,
    onset_decay_ms: float = 15.0,
    farnsworth: Optional[bool] = False,
    eff_wpm: Optional[float] = None,
) -> np.ndarray:
    """Synthesize one CW clip for an EXPLICIT ``text`` (rendered in full, never
    truncated).  ``difficulty`` maps SNR from +25 dB (0) to -6 dB (1) when
    ``snr_db`` is not given explicitly.  By default the carrier is steady
    (``drift_hz=0``, ``chirp_hz_s=0``); pass non-zero values for drift/chirp.
    The v5/v5b augmentations (``bleed_db`` / ``click_train`` / ``onset_chirp_hz``
    / ``farnsworth``) default off so explicit clips (parity fixture, buckets)
    stay pristine.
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
        if fist == "sideswiper":
            ratio = float(rng.uniform(2.3, 3.2))
        else:
            ratio = float(rng.uniform(2.2, 4.2))
    if rise_ms is None:
        rise_ms = float(rng.uniform(1.0, 12.0))
    if fade_depth is None:
        fade_depth = float(rng.uniform(0.1, 1.0))
    rise_s = rise_ms / 1000.0

    segs = _text_to_segments(
        text, wpm, ratio, rng, fist, long_dah_s, farnsworth, eff_wpm
    )
    return _render(
        segs,
        tone_hz=tone_hz,
        rise_s=rise_s,
        snr_db=snr_db,
        fade_depth=fade_depth,
        noise_kind=noise_kind,
        hangover_ms=hangover_ms,
        qrm_prob=qrm_prob,
        hum_prob=hum_prob,
        squelch_prob=squelch_prob,
        reverb_prob=reverb_prob,
        bandpass=bandpass,
        narrow_cw=narrow_cw,
        min_duration_s=min_duration_s,
        tail_s=tail_s,
        drift_hz=drift_hz,
        chirp_hz_s=chirp_hz_s,
        bleed_db=bleed_db,
        click_train=click_train,
        onset_chirp_hz=onset_chirp_hz,
        onset_decay_ms=onset_decay_ms,
        rng=rng,
    )


def generate_sample(
    rng: np.random.Generator,
    difficulty: float = 0.5,
    *,
    min_duration_s: float = 1.0,
    max_duration_s: float = 10.0,
    tail_s: Optional[float] = None,
    fist: str = "auto",
    snr_db: Optional[float] = None,
    fade_depth: Optional[float] = None,
    noise_kind: Optional[str] = None,
    hangover_ms: Optional[float] = None,
    qrm_prob: Optional[float] = None,
    hum_prob: Optional[float] = None,
    squelch_prob: Optional[float] = None,
    reverb_prob: Optional[float] = None,
    bandpass: Optional[bool] = None,
    narrow_cw: Optional[bool] = None,
    steady: Optional[bool] = None,
    drift_hz: Optional[float] = None,
    chirp_hz_s: Optional[float] = None,
    corpus: Optional[str] = None,
    bleed_db: Optional[float] = None,
    click_train: Optional[bool] = None,
    onset_chirp_hz: Optional[float] = None,
    farnsworth: Optional[bool] = None,
    eff_wpm: Optional[float] = None,
    two_station: Optional[bool] = None,
    return_info: bool = False,
):
    """Generate one training clip whose text is BUILT to fit ``max_duration_s``.

    Characters are appended until the next whole character would overflow the
    budget (plus a drift/hangover margin), so the Morse envelope is never
    truncated mid-character and the returned ``text`` label matches the audio
    exactly.  SNR / impairments come from the broad sim-to-real distribution
    (``_sample_condition``); any explicit ``snr_db`` / ``fade_depth`` /
    ``noise_kind`` / ``hangover_ms`` / ``qrm_prob`` / ``hum_prob`` /
    ``squelch_prob`` / ``reverb_prob`` / ``bandpass`` / ``steady`` / ``drift_hz``
    / ``chirp_hz_s`` argument overrides the sampled value (used by the fixed
    validation buckets).  The v5/v5b augmentations (``bleed_db`` /
    ``click_train`` / ``onset_chirp_hz`` / ``farnsworth`` / ``two_station``)
    auto-sample ONLY on the non-clean *auto-sampling* path (no explicit
    ``snr_db``), so the fixed buckets and the ~20% ultra-clean clips stay
    pristine with zero leaks.  Returns ``(pcm, text)`` or ``(pcm, text, info)``.
    """
    k = _pick_keying(rng)
    if fist != "auto":
        k["fist"] = fist
        if fist == "straight":
            k["wpm"] = min(k["wpm"], 28.0)

    cond = _sample_condition(rng)
    if snr_db is not None:
        cond["snr_db"] = float(snr_db)
    if fade_depth is not None:
        cond["fade_depth"] = float(fade_depth)
    if noise_kind is not None:
        cond["noise_kind"] = noise_kind
    if hangover_ms is not None:
        cond["hangover_ms"] = float(hangover_ms)
    if qrm_prob is not None:
        cond["qrm_prob"] = float(qrm_prob)
    if hum_prob is not None:
        cond["hum_prob"] = float(hum_prob)
    if squelch_prob is not None:
        cond["squelch_prob"] = float(squelch_prob)
    if reverb_prob is not None:
        cond["reverb_prob"] = float(reverb_prob)
    if bandpass is not None:
        cond["bandpass"] = bool(bandpass)
    if narrow_cw is not None:
        cond["narrow_cw"] = bool(narrow_cw)
    if steady is not None:
        cond["steady"] = bool(steady)

    # Carrier drift / chirp: steady (crystal-locked) or modest drift + chirp.
    # The crisp VHF line-of-sight regime (sampled only — never for explicit/
    # bucket overrides) uses a gentle linear VFO drift instead of random drift.
    crisp = bool(cond.get("crisp", False)) and snr_db is None
    if drift_hz is not None:
        d = float(drift_hz)
        c = float(chirp_hz_s or 0.0)
    else:
        d, c = _sample_drift_chirp(cond, rng, crisp)
    if crisp:
        # Soft 6-12 ms key shaping for the crisp channel.
        k["rise_ms"] = float(rng.uniform(6.0, 12.0))

    # v5c signal & timing augmentations (broadband clicks / residual bleed /
    # onset chirp / Farnsworth / two-station).
    # Auto-sample ONLY on the non-clean auto path (snr_db is None and not clean);
    # explicit overrides (fixed validation buckets) and the ~18% ultra-clean
    # bucket draw ZERO extra random features and keep the signal pristine.
    is_clean = bool(cond.get("clean", False)) and snr_db is None
    auto_aug = (snr_db is None) and (not is_clean)
    # Resolve reverb on the auto-aug path so click_train is strictly mutually
    # exclusive with room reverb and heavy hangover (>= 10 ms).
    has_reverb = False
    if auto_aug:
        has_reverb = bool(cond["reverb_prob"] > 0.0 and rng.random() < cond["reverb_prob"])
        cond["reverb_prob"] = 1.0 if has_reverb else 0.0
    is_reverberant = has_reverb or (cond["hangover_ms"] >= 10.0)
    if click_train is None:
        click_train = bool(
            auto_aug and (not is_reverberant) and (rng.random() < _CLICK_TRAIN_COND_PROB)
        )
    if bleed_db is None:
        if auto_aug:
            bleed_p = _BLEED_PROB_WITH_CLICK if click_train else _BLEED_PROB_BASE
            bleed_db = float(rng.uniform(20.0, 40.0)) if (rng.random() < bleed_p) else 0.0
        else:
            bleed_db = 0.0
    if onset_chirp_hz is None:
        onset_chirp_hz = (
            float(rng.uniform(*_ONSET_CHIRP_RANGE_HZ))
            if (auto_aug and rng.random() < _ONSET_CHIRP_PROB)
            else 0.0
        )
    onset_decay_ms = float(rng.uniform(10.0, 30.0)) if onset_chirp_hz > 0.0 else 15.0

    # Farnsworth-style gap stretching across ALL speeds <= 30 WPM (including
    # 12-18 WPM, matching v4) with char/word gaps scaled together by farn in
    # [1.2, 1.75].  Disabled (with zero RNG draws) on ultra-clean clips and
    # fixed validation buckets (explicit snr_db).
    if farnsworth is not None:
        use_farnsworth = bool(farnsworth)
    elif auto_aug:
        use_farnsworth = bool((k["wpm"] <= 30.0) and (rng.random() < _FARNSWORTH_PROB))
    else:
        use_farnsworth = False
    farn_ratio = 1.0
    if use_farnsworth:
        if eff_wpm is None:
            farn_ratio = float(rng.uniform(_FARNSWORTH_MIN, _FARNSWORTH_MAX))
            eff_wpm = k["wpm"] / farn_ratio
        else:
            farn_ratio = min(float(k["wpm"]) / min(float(eff_wpm), float(k["wpm"])), 3.0)

    # Two-station mid-clip pitch/WPM switch: only on the pure non-clean
    # auto-sampling path so clean clips and fixed validation buckets stay clean.
    if two_station is None:
        pure_auto = (
            snr_db is None and fade_depth is None and noise_kind is None
            and hangover_ms is None and qrm_prob is None and hum_prob is None
            and squelch_prob is None and reverb_prob is None and bandpass is None
            and narrow_cw is None and steady is None and drift_hz is None
            and chirp_hz_s is None and fist == "auto"
        )
        two_station = bool(pure_auto and not is_clean and rng.random() < _TWO_STATION_PROB)

    # Random leading and trailing silence.  On auto-sampled clips (including
    # clean clips), 15% start near t=0 (lead_s in [0.0, 0.05] s) so the model
    # never drops/corrupts the first element when real recordings or streaming
    # windows begin right on key-down (causal hangover keeps t=0 safe).
    if snr_db is None and rng.random() < 0.15:
        lead_s = float(rng.uniform(0.0, 0.05))
    else:
        lead_s = float(rng.uniform(0.05, 0.5))
    trail_s = float(rng.uniform(0.15, 0.5)) if tail_s is None else float(tail_s)

    # ~15% of active CW clips get a long quiet noise-only prefix or suffix, so a
    # streaming window that straddles silence + CW learns to emit zero phantom
    # characters in the noise half.  The CW budget shrinks to keep the total
    # inside ``max_duration_s``.
    noise_pad_s = 0.0
    if rng.random() < 0.15:
        noise_pad_s = float(rng.uniform(1.5, 3.5))

    drift_margin = max_duration_s * 0.08 + 0.1  # WPM drift + hangover tail margin
    budget_s = max(0.3, max_duration_s - trail_s - noise_pad_s - drift_margin)

    def render_kw(
        kk: dict, cd: dict, dd: float, cc: float, bd: float, ct: bool, on: float, od: float
    ) -> dict:
        return dict(
            tone_hz=kk["tone_hz"],
            rise_s=kk["rise_ms"] / 1000.0,
            snr_db=cd["snr_db"],
            fade_depth=cd["fade_depth"],
            noise_kind=cd["noise_kind"],
            hangover_ms=cd["hangover_ms"],
            qrm_prob=cd["qrm_prob"],
            hum_prob=cd["hum_prob"],
            squelch_prob=cd["squelch_prob"],
            reverb_prob=cd["reverb_prob"],
            bandpass=cd["bandpass"],
            narrow_cw=cd.get("narrow_cw", False),
            drift_hz=dd,
            chirp_hz_s=cc,
            bleed_db=bd,
            click_train=ct,
            onset_chirp_hz=on,
            onset_decay_ms=od,
            rng=rng,
        )

    if two_station:
        # Station B: independent keying, condition, pitch, WPM, SNR, keyer style.
        kb = _pick_keying(rng)
        shift = float(rng.choice([-1.0, 1.0]) * rng.uniform(10.0, 150.0))
        cand_hz = k["tone_hz"] + shift
        if cand_hz < 350.0 or cand_hz > 1100.0:
            cand_hz = k["tone_hz"] - shift
        kb["tone_hz"] = float(np.clip(cand_hz, 350.0, 1100.0))
        condb = _sample_condition(rng)
        crisp_b = bool(condb.get("crisp", False))
        db, cb = _sample_drift_chirp(condb, rng, crisp_b)
        if crisp_b:
            kb["rise_ms"] = float(rng.uniform(6.0, 12.0))
        auto_aug_b = not bool(condb.get("clean", False))
        has_reverb_b = False
        if auto_aug_b:
            has_reverb_b = bool(condb["reverb_prob"] > 0.0 and rng.random() < condb["reverb_prob"])
            condb["reverb_prob"] = 1.0 if has_reverb_b else 0.0
        is_rev_b = has_reverb_b or (condb["hangover_ms"] >= 10.0)
        ct_b = bool(auto_aug_b and (not is_rev_b) and (rng.random() < _CLICK_TRAIN_COND_PROB))
        if auto_aug_b:
            bleed_p_b = _BLEED_PROB_WITH_CLICK if ct_b else _BLEED_PROB_BASE
            bd_b = float(rng.uniform(20.0, 40.0)) if (rng.random() < bleed_p_b) else 0.0
        else:
            bd_b = 0.0
        on_b = (
            float(rng.uniform(*_ONSET_CHIRP_RANGE_HZ))
            if (auto_aug_b and rng.random() < _ONSET_CHIRP_PROB)
            else 0.0
        )
        od_b = float(rng.uniform(10.0, 30.0)) if on_b > 0.0 else 15.0
        fb = bool(auto_aug_b and (kb["wpm"] <= 30.0) and (rng.random() < _FARNSWORTH_PROB))
        eff_b: Optional[float] = None
        if fb:
            eff_b = kb["wpm"] / float(rng.uniform(_FARNSWORTH_MIN, _FARNSWORTH_MAX))

        pause_s = float(rng.uniform(0.5, 2.0))
        half_pause = pause_s / 2.0
        half = max(0.3, (budget_s - pause_s) / 2.0)
        text_a, segs_a = fit_message(
            rng, difficulty, wpm=k["wpm"], ratio=k["ratio"], fist=k["fist"],
            budget_s=half, lead_s=lead_s, corpus=corpus,
            farnsworth=use_farnsworth, eff_wpm=eff_wpm,
        )
        # Split the 0.5-2.0 s turn-over pause between A's trailing silence and
        # B's leading silence so both channels have realistic noise and B's
        # first element has generous lead-in headroom.
        segs_a.append((False, half_pause, "pause"))
        text_b, segs_b = fit_message(
            rng, difficulty, wpm=kb["wpm"], ratio=kb["ratio"], fist=kb["fist"],
            budget_s=half + half_pause, lead_s=half_pause, corpus=corpus,
            farnsworth=fb, eff_wpm=eff_b,
        )
        # Render each half independently (so B has its own SNR/noise/keying),
        # and apply a ~10 ms cosine crossfade at the join to avoid step clicks.
        pcm_a = _render(segs_a, min_duration_s=0.0, tail_s=0.0,
                        **render_kw(k, cond, d, c, bleed_db, click_train, onset_chirp_hz, onset_decay_ms))
        pcm_b = _render(segs_b, min_duration_s=0.0, tail_s=trail_s,
                        **render_kw(kb, condb, db, cb, bd_b, ct_b, on_b, od_b))
        xf = min(int(round(0.010 * SR)), pcm_a.shape[0], pcm_b.shape[0])
        if xf > 1:
            fade = (0.5 * (1.0 - np.cos(np.pi * np.arange(xf, dtype=np.float32) / (xf - 1)))).astype(np.float32)
            join = pcm_a[-xf:] * (1.0 - fade) + pcm_b[:xf] * fade
            pcm = np.concatenate([pcm_a[:-xf], join, pcm_b[xf:]])
        else:
            pcm = np.concatenate([pcm_a, pcm_b])
        min_n = int(round(min_duration_s * SR))
        if pcm.shape[0] < min_n:
            pcm = np.concatenate([pcm, np.zeros(min_n - pcm.shape[0], dtype=np.float32)])
        text = f"{text_a} {text_b}".strip()
        if noise_pad_s > 0:
            pad = generate_noise_only(rng, noise_pad_s)
            if rng.random() < 0.5:
                pcm = np.concatenate([pad, pcm])
            else:
                pcm = np.concatenate([pcm, pad])
        if return_info:
            info = dict(
                text=text, wpm=k["wpm"], tone_hz=k["tone_hz"], fist=k["fist"],
                snr_db=cond["snr_db"], steady=cond["steady"],
                clean=is_clean,
                narrow_cw=bool(cond.get("narrow_cw", False)),
                crisp=crisp, noise_pad_s=noise_pad_s, drift_hz=d, chirp_hz_s=c,
                two_station=True, tone_hz_b=kb["tone_hz"], wpm_b=kb["wpm"],
                snr_db_b=condb["snr_db"], fist_b=kb["fist"], pause_s=pause_s,
                bleed_db=bleed_db, click_train=click_train,
                onset_chirp_hz=onset_chirp_hz, onset_decay_ms=onset_decay_ms,
                farnsworth=use_farnsworth, farn=farn_ratio,
                reverb=has_reverb, hangover_ms=cond["hangover_ms"],
                lead_s=lead_s,
            )
            return pcm, text, info
        return pcm, text

    text, segs = fit_message(
        rng, difficulty, wpm=k["wpm"], ratio=k["ratio"], fist=k["fist"],
        budget_s=budget_s, lead_s=lead_s, corpus=corpus,
        farnsworth=use_farnsworth, eff_wpm=eff_wpm,
    )
    kw = render_kw(k, cond, d, c, bleed_db, click_train, onset_chirp_hz, onset_decay_ms)
    if return_info:
        pcm, info = _render(segs, return_info=True, min_duration_s=min_duration_s, tail_s=trail_s, **kw)
        if noise_pad_s > 0:
            pad = generate_noise_only(rng, noise_pad_s)
            if rng.random() < 0.5:
                pcm = np.concatenate([pad, pcm])
            else:
                pcm = np.concatenate([pcm, pad])
        info["text"] = text
        info["wpm"] = k["wpm"]
        info["tone_hz"] = k["tone_hz"]
        info["fist"] = k["fist"]
        info["steady"] = cond["steady"]
        info["clean"] = is_clean
        info["narrow_cw"] = bool(cond.get("narrow_cw", False))
        info["crisp"] = crisp
        info["noise_pad_s"] = noise_pad_s
        info["drift_hz"] = d
        info["chirp_hz_s"] = c
        info["two_station"] = False
        info["farnsworth"] = use_farnsworth
        info["farn"] = farn_ratio
        info["reverb"] = has_reverb
        info["hangover_ms"] = cond["hangover_ms"]
        info["lead_s"] = lead_s
        return pcm, text, info
    pcm = _render(segs, min_duration_s=min_duration_s, tail_s=trail_s, **kw)
    if noise_pad_s > 0:
        pad = generate_noise_only(rng, noise_pad_s)
        if rng.random() < 0.5:
            pcm = np.concatenate([pad, pcm])
        else:
            pcm = np.concatenate([pcm, pad])
    return pcm, text


def ctc_feasible(pcm: np.ndarray, text: str) -> bool:
    """True iff CTC can align ``text`` given the clip's model output length.

    CTC requires output_frames >= len(target) + (adjacent identical chars) + 2
    (one extra frame per repeat so a collapse boundary can be emitted).  An
    empty target (pure noise / silence) is feasible whenever the clip spans at
    least one spectrogram frame.
    """
    idxs = spec.text_to_indices(text)
    if not idxs:
        return len(pcm) >= spec.N_FFT
    n_adj = sum(1 for a, b in zip(idxs, idxs[1:]) if a == b)
    out_frames = spec.pcm_to_feat_out_len(len(pcm))
    return out_frames >= len(idxs) + n_adj + 2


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

    Smax = max(1, max(y_lens))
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

    ``noise_dir`` optionally points at a directory of real receiver-noise
    ``.wav``/``.flac`` recordings (resampled to 3200 Hz mono f32 on load).  When
    present, real slices are used for 50% of the pure-noise clips and mixed as
    background noise under ~20% of active CW clips.
    """

    def __init__(
        self,
        length: int = 10000,
        seed: Optional[int] = None,
        difficulty: tuple[float, float] = (0.0, 1.0),
        min_duration_s: float = 1.0,
        max_duration_s: float = 10.0,
        noise_dir: Optional[str] = None,
    ):
        super().__init__()
        self.length = length
        self.seed = seed
        self.difficulty = difficulty
        self.min_duration_s = min_duration_s
        self.max_duration_s = max_duration_s
        self.noise_clips: list[np.ndarray] = []
        if noise_dir and os.path.isdir(noise_dir):
            self.noise_clips = _load_noise_dir(noise_dir)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> tuple[np.ndarray, str]:
        if self.seed is None:
            rng = np.random.default_rng()
        else:
            rng = np.random.default_rng(self.seed * 100003 + idx)
        # ~15% pure-noise / silence-only clips (empty target) so the model
        # learns to emit zero phantom characters during pauses / open squelch.
        if rng.random() < 0.15:
            dur = float(rng.uniform(2.0, 8.0))
            dur = min(dur, self.max_duration_s)
            if self.noise_clips and rng.random() < 0.50:
                pcm = _real_noise_slice(rng, self.noise_clips, dur)
            else:
                pcm = generate_noise_only(rng, dur)
            assert ctc_feasible(pcm, ""), f"CTC infeasible noise sample (idx={idx})"
            return pcm.astype(np.float32), ""
        diff = float(rng.uniform(*self.difficulty))
        pcm, text = generate_sample(
            rng,
            diff,
            min_duration_s=self.min_duration_s,
            max_duration_s=self.max_duration_s,
        )
        if self.noise_clips and rng.random() < 0.20:
            # Real receiver noise mixed UNDER the signal as background.
            noise = _real_noise_slice(rng, self.noise_clips, len(pcm) / SR)
            p_sig = float(np.mean(pcm.astype(np.float64) ** 2)) + 1e-12
            p_noise = float(np.mean(noise.astype(np.float64) ** 2)) + 1e-12
            snr_db = float(rng.uniform(5.0, 20.0))
            scale = float(np.sqrt(p_sig / (10.0 ** (snr_db / 10.0)) / p_noise))
            pcm = pcm + noise * scale
            peak = float(np.abs(pcm).max()) + 1e-9
            pcm = (pcm / peak * 0.95).astype(np.float32)
        assert ctc_feasible(pcm, text), f"CTC infeasible sample (idx={idx})"
        return pcm.astype(np.float32), text


def _load_noise_dir(noise_dir: str) -> list[np.ndarray]:
    """Load every ``.wav``/``.flac`` in ``noise_dir`` as 3200 Hz mono f32."""
    import soundfile as sf
    from scipy.signal import resample_poly

    clips: list[np.ndarray] = []
    for name in sorted(os.listdir(noise_dir)):
        if not name.lower().endswith((".wav", ".flac")):
            continue
        path = os.path.join(noise_dir, name)
        try:
            data, sr = sf.read(path, dtype="float32", always_2d=False)
        except Exception:
            continue
        if data.ndim == 2:
            data = data.mean(axis=1)
        data = np.asarray(data, dtype=np.float32)
        if int(sr) != SR:
            g = math.gcd(int(sr), SR)
            up, down = SR // g, int(sr) // g
            data = resample_poly(data, up, down).astype(np.float32)
        if data.size >= spec.N_FFT:
            clips.append(np.ascontiguousarray(data))
    return clips


def _real_noise_slice(
    rng: np.random.Generator, clips: list[np.ndarray], dur: float
) -> np.ndarray:
    """Sample a random ``dur``-second slice from a real noise clip (random
    gain/polarity), zero-padding only if the clip is shorter than one frame."""
    clip = clips[int(rng.integers(0, len(clips)))]
    n = clip.shape[0]
    want = int(round(dur * SR))
    if want <= n:
        start = int(rng.integers(0, n - want + 1))
        x = clip[start : start + want].copy()
    else:
        want = max(want, spec.N_FFT)
        if n >= spec.N_FFT:
            x = clip.copy()
            if x.size < want:
                x = np.pad(x, (0, want - x.size))
        else:
            x = np.pad(clip, (0, spec.N_FFT - n))
    gain = float(rng.uniform(0.05, 1.0))
    if rng.random() < 0.5:
        gain = -gain
    return (x * gain).astype(np.float32)
