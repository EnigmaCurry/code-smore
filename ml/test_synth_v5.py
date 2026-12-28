"""Regression tests for the v5 ``ml/synth.py`` augmentations.

Covers the seven evidence-backed v5 additions: broadband key-click trains,
key-up residual carrier bleed, stronger keying-onset chirp, straight-key/SKCC
fist profile, Farnsworth spacing, two-station mid-clip pitch/WPM switch, and
the extreme single-element / merge-trap / single-char-spacing corpus.

Run with either::

    python -m unittest ml.test_synth_v5
    pytest ml/test_synth_v5.py

All tests are deterministic (fixed seeds) and only need numpy/scipy/torch (the
same dependencies as ``ml/synth.py``).
"""

from __future__ import annotations

import os
import unittest
from unittest import mock

import numpy as np
from scipy import signal as sps
import torch

from ml import eval as eval_mod, metrics, spec, synth, train

SR = spec.SR


def _valid_text(text: str) -> bool:
    """True iff every token in ``text`` (including ``R~``) maps cleanly into
    ``spec.VOCAB`` with zero dropped characters."""
    if not text:
        return True
    idxs = spec.text_to_indices(text)
    roundtrip = "".join(spec.IDX_TO_CHAR[i] for i in idxs)
    return roundtrip == " ".join(text.upper().split())


def _render_clean(text: str, rng: np.random.Generator, **overrides) -> tuple[np.ndarray, dict]:
    """Render ``text`` through ``_render`` on a clean, quiet channel."""
    segs = synth._text_to_segments(text, 15.0, 3.0, rng, "paddle", None, False, None)
    kw = dict(
        tone_hz=700.0,
        rise_s=0.005,
        snr_db=50.0,
        fade_depth=0.0,
        noise_kind="white",
        hangover_ms=0.0,
        qrm_prob=0.0,
        hum_prob=0.0,
        squelch_prob=0.0,
        reverb_prob=0.0,
        bandpass=False,
        narrow_cw=False,
        min_duration_s=1.0,
        tail_s=0.25,
        drift_hz=0.0,
        chirp_hz_s=0.0,
        bleed_db=0.0,
        click_train=False,
        onset_chirp_hz=0.0,
        rng=rng,
    )
    kw.update(overrides)
    return synth._render(segs, return_info=True, **kw)


def _gap_and_on_masks(env: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(gap, on) boolean sample masks, skipping leading/trailing silence."""
    on = env > 0.5
    gap = ~on
    idx = np.flatnonzero(on)
    if idx.size:
        gap[: idx[0]] = False
        gap[idx[-1] :] = False
    return gap, on


def _spectral_means(pcm: np.ndarray, env: np.ndarray, carrier_hz: float):
    """Mean |STFT| magnitudes in key-up gaps for out-of-band (>carrier+100 Hz)
    and carrier (+-30 Hz) bins, plus the carrier-bin mean while keyed."""
    n = env.shape[0]
    gap, on = _gap_and_on_masks(env)
    frames = spec.frames_from_pcm(pcm[:n])
    w = spec.hann()
    mag = np.abs(np.fft.rfft(frames * w, axis=-1))
    freqs = np.fft.rfftfreq(spec.N_FFT, 1.0 / SR)
    oob = freqs > (carrier_hz + 100.0)
    cbin = np.abs(freqs - carrier_hz) < 30.0

    def mean_over(mask: np.ndarray, bins: np.ndarray) -> float:
        T = mag.shape[0]
        fm = np.zeros(T, dtype=bool)
        for fi in range(T):
            s0 = fi * spec.HOP
            s1 = s0 + spec.N_FFT
            fm[fi] = mask[s0:s1].mean() > 0.95
        return float(mag[fm][:, bins].mean()) if fm.any() else 0.0

    return mean_over(gap, oob), mean_over(gap, cbin), mean_over(on, cbin)


def _dominant_hz(pcm: np.ndarray) -> float:
    win = pcm * np.hanning(len(pcm))
    mag = np.abs(np.fft.rfft(win))
    f = np.fft.rfftfreq(len(pcm), 1.0 / SR)
    band = (f > 300.0) & (f < 1100.0)
    return float(f[band][np.argmax(mag[band])])


class TestSynthV5(unittest.TestCase):
    def test_generate_sample_deterministic(self):
        rng1 = np.random.default_rng(123)
        pcm1, text1 = synth.generate_sample(rng1, 0.5, max_duration_s=5.0)
        rng2 = np.random.default_rng(123)
        pcm2, text2 = synth.generate_sample(rng2, 0.5, max_duration_s=5.0)
        np.testing.assert_array_equal(pcm1, pcm2)
        self.assertEqual(text1, text2)
        self.assertTrue(np.isfinite(pcm1).all())
        self.assertLess(float(np.abs(pcm1).max()), 6.0)

    def test_augmentations_finite_valid_vocab(self):
        cases = [
            dict(click_train=True),
            dict(bleed_db=30.0),
            dict(onset_chirp_hz=30.0),
            dict(farnsworth=True, eff_wpm=15.0),
            dict(fist="straight"),
            dict(click_train=True, bleed_db=25.0, onset_chirp_hz=25.0),
        ]
        base = dict(
            wpm=20.0, tone_hz=650.0, ratio=3.0, snr_db=18.0, fade_depth=0.0,
            noise_kind="white", hangover_ms=0.0, qrm_prob=0.0, hum_prob=0.0,
            squelch_prob=0.0, reverb_prob=0.0, bandpass=True, narrow_cw=False,
        )
        for i, over in enumerate(cases):
            rng = np.random.default_rng(1000 + i)
            pcm = synth.generate("CQ DE K1ABC", rng=rng, **base, **over)
            self.assertTrue(np.isfinite(pcm).all(), f"case {over} non-finite")
            self.assertLessEqual(float(np.abs(pcm).max()), 0.96, f"case {over} amplitude")

    def test_extreme_corpus_vocab(self):
        for i in range(2000):
            rng = np.random.default_rng(i)
            tok = synth._extreme_token(rng).upper()
            self.assertTrue(_valid_text(tok), f"invalid extreme token {tok!r}")

    def test_extreme_single_char_spacing(self):
        rng = np.random.default_rng(3)
        segs = synth._text_to_segments("E I S H 5", 20.0, 3.0, rng, "paddle")
        kinds = [k for _, _, k in segs]
        on_segs = [d for on, d, _ in segs if on]
        self.assertEqual(kinds.count("word"), 4)  # 5 words -> 4 word gaps
        self.assertEqual(len(on_segs), 15)  # E(1)+I(2)+S(3)+H(4)+5(5) elements

    def test_two_station_pitch_shift(self):
        rng = np.random.default_rng(4)
        pcm, text, info = synth.generate_sample(
            rng, 0.5, max_duration_s=8.0, two_station=True, return_info=True
        )
        self.assertTrue(info["two_station"])
        self.assertIn("snr_db", info)
        self.assertIn("snr_db_b", info)
        self.assertNotAlmostEqual(info["tone_hz"], info["tone_hz_b"], delta=5.0)
        self.assertTrue(_valid_text(text))
        self.assertTrue(np.isfinite(pcm).all())
        mid = len(pcm) // 2
        f0 = _dominant_hz(pcm[:mid])
        f1 = _dominant_hz(pcm[mid:])
        # dominant pitch must move toward station B in the second half
        self.assertLess(abs(f1 - info["tone_hz_b"]), abs(f1 - info["tone_hz"]))
        self.assertLess(abs(f0 - info["tone_hz"]), abs(f0 - info["tone_hz_b"]))
        self.assertGreaterEqual(abs(info["tone_hz"] - info["tone_hz_b"]), 10.0)
        self.assertGreaterEqual(info["tone_hz_b"], 350.0)
        self.assertLessEqual(info["tone_hz_b"], 1100.0)
        self.assertGreaterEqual(info["pause_s"], 0.5)
        self.assertLessEqual(info["pause_s"], 2.0)
        self.assertGreater(abs(f0 - f1), 30.0)

    def test_click_trains_raise_oob(self):
        sig0, info0 = _render_clean("CQ DE K1ABC", np.random.default_rng(11), click_train=False)
        sig1, info1 = _render_clean("CQ DE K1ABC", np.random.default_rng(11), click_train=True)
        oob0, _, _ = _spectral_means(sig0, info0["env"], 700.0)
        oob1, _, _ = _spectral_means(sig1, info1["env"], 700.0)
        self.assertGreater(oob1, oob0 * 1.5)

    def test_bleed_raises_carrier_keyup(self):
        rng = np.random.default_rng(12)
        sig0, info0 = _render_clean("CQ DE K1ABC", rng, bleed_db=0.0)
        rng = np.random.default_rng(12)
        sig1, info1 = _render_clean("CQ DE K1ABC", rng, bleed_db=30.0)
        _, cbin0, on0 = _spectral_means(sig0, info0["env"], 700.0)
        _, cbin1, on1 = _spectral_means(sig1, info1["env"], 700.0)
        self.assertGreater(cbin1, cbin0 * 5.0)  # bleed raises key-up carrier power
        self.assertLess(cbin1, on1)  # ... without exceeding key-down power

    def test_farnsworth_stretches_gaps(self):
        rng = np.random.default_rng(5)
        segs_norm = synth._text_to_segments("PARIS PARIS", 25.0, 3.0, rng, "paddle", None, False, None)
        rng = np.random.default_rng(5)
        segs_farn = synth._text_to_segments("PARIS PARIS", 25.0, 3.0, rng, "paddle", None, True, 15.0)
        wg_norm = next(d for on, d, k in segs_norm if k == "word")
        wg_farn = next(d for on, d, k in segs_farn if k == "word")
        self.assertGreater(wg_farn, wg_norm * 1.3)

    def test_onset_chirp_shifts_edge_and_stays_bounded(self):
        rng0 = np.random.default_rng(21)
        sig0, info0 = _render_clean("TTTT", rng0, tone_hz=700.0, onset_chirp_hz=0.0)
        rng1 = np.random.default_rng(21)
        sig1, info1 = _render_clean(
            "TTTT", rng1, tone_hz=700.0, onset_chirp_hz=35.0, onset_decay_ms=20.0
        )
        # Chirp must perturb the waveform measurably at key-down onsets
        n = min(len(sig0), len(sig1))
        self.assertGreater(float(np.max(np.abs(sig0[:n] - sig1[:n]))), 0.1)

        # Boundary clamping: even at 360 Hz or 1080 Hz with 40 Hz chirp, spectral
        # energy stays inside [350, 1100] Hz (dominant pitch within band).
        for base_hz in (360.0, 1080.0):
            sig_b, _ = _render_clean(
                "TTTT", np.random.default_rng(22), tone_hz=base_hz,
                onset_chirp_hz=40.0, onset_decay_ms=25.0,
            )
            self.assertTrue(np.isfinite(sig_b).all())
            dom = _dominant_hz(sig_b)
            self.assertGreaterEqual(dom, 345.0)
            self.assertLessEqual(dom, 1105.0)

    def test_straight_key_skcc_fist_stats(self):
        # Dah/dit ratios reach > 3.8 (up to 4.2) on straight keys
        rng = np.random.default_rng(31)
        ratios = []
        for _ in range(500):
            k = synth._pick_keying(rng)
            if k["fist"] == "straight":
                ratios.append(k["ratio"])
        self.assertGreater(len(ratios), 40)
        self.assertGreater(max(ratios), 3.9)
        self.assertLessEqual(max(ratios), 4.2 + 1e-9)

        # Dit jitter is substantially larger on straight key than paddle, and
        # run-on word gaps appear (< 6.0 units while remaining > 3.8 units).
        unit0 = 1.2 / 15.0  # 80 ms dit
        segs_st = synth._text_to_segments(
            " ".join(["E"] * 60), 15.0, 3.5, np.random.default_rng(32),
            "straight", None, False, None,
        )
        segs_pd = synth._text_to_segments(
            " ".join(["E"] * 60), 15.0, 3.0, np.random.default_rng(32),
            "paddle", None, False, None,
        )
        dits_st = [d for on, d, k in segs_st if k == "dit"]
        dits_pd = [d for on, d, k in segs_pd if k == "dit"]
        self.assertGreater(float(np.std(dits_st)), float(np.std(dits_pd)) * 2.5)
        wgs_st = [d / unit0 for on, d, k in segs_st if k == "word"]
        self.assertTrue(any(w < 6.0 for w in wgs_st), f"expected run-on gaps, got min={min(wgs_st)}")
        self.assertTrue(all(w > 4.5 for w in wgs_st), f"word gap too tight: min={min(wgs_st)}")

    def test_synth_dataset_finite_and_ctc_feasible(self):
        ds = synth.SynthDataset(length=64, seed=77)
        for i in range(64):
            pcm, text = ds[i]
            self.assertTrue(np.isfinite(pcm).all())
            self.assertTrue(_valid_text(text), f"invalid text {text!r}")
            self.assertTrue(synth.ctc_feasible(pcm, text), f"infeasible {text!r}")

    def test_causal_hangover_preserves_leading_element(self):
        # 1) Direct _render check on "E T" at 25 WPM (dit = 48 ms) with 50 ms hangover:
        #    with small lead_s = 20 ms, causal convolution must keep env == 0 before
        #    onset (never shift left) and preserve the full leading "E" dit peak.
        rng = np.random.default_rng(41)
        segs = [(False, 0.02, "lead")] + synth._text_to_segments(
            "E T", 25.0, 3.0, rng, "paddle", None, False, None
        )
        _, info = synth._render(
            segs,
            tone_hz=700.0, rise_s=0.004, snr_db=50.0, fade_depth=0.0,
            noise_kind="white", hangover_ms=50.0, qrm_prob=0.0, hum_prob=0.0,
            squelch_prob=0.0, reverb_prob=0.0, bandpass=False, narrow_cw=False,
            min_duration_s=0.5, tail_s=0.25, rng=rng, return_info=True,
        )
        env = info["env"]
        lead_n = int(round(0.02 * SR)) - 2
        self.assertEqual(float(env[:lead_n].max()), 0.0, "hangover leaked before onset (non-causal)")
        # First "E" dit sits in [20 ms, 100 ms]; must reach a strong peak (not clipped)
        dit_win = env[lead_n : int(round(0.10 * SR))]
        self.assertGreater(float(dit_win.max()), 0.55, "leading 'E' dit clipped under hangover")

        # Even with lead_s = 0.0, causal hangover must preserve the leading "E" dit
        rng0 = np.random.default_rng(42)
        segs0 = synth._text_to_segments("E T", 25.0, 3.0, rng0, "paddle", None, False, None)
        _, info0 = synth._render(
            segs0,
            tone_hz=700.0, rise_s=0.004, snr_db=50.0, fade_depth=0.0,
            noise_kind="white", hangover_ms=50.0, qrm_prob=0.0, hum_prob=0.0,
            squelch_prob=0.0, reverb_prob=0.0, bandpass=False, narrow_cw=False,
            min_duration_s=0.5, tail_s=0.25, rng=rng0, return_info=True,
        )
        env0 = info0["env"]
        self.assertGreater(float(env0[: int(round(0.08 * SR))].max()), 0.55)

        # 2) Two-station Station B starting with "E" under hangover_ms=50.0:
        #    verify both halves render cleanly and Station B's leading "E" is present
        #    in the second half's carrier band (never clipped by non-causal hangover).
        orig_sample_cond = synth._sample_condition

        def force_hangover_cond(r):
            c = orig_sample_cond(r)
            c["clean"] = False
            c["snr_db"] = 35.0
            c["fade_depth"] = 0.0
            c["hangover_ms"] = 50.0
            c["qrm_prob"] = 0.0
            c["hum_prob"] = 0.0
            c["squelch_prob"] = 0.0
            c["reverb_prob"] = 0.0
            c["bandpass"] = False
            c["narrow_cw"] = False
            c["steady"] = True
            return c

        # Force Station A -> "T", Station B -> "E T" so Station B starts with a single dit.
        tok_iter = iter(["T"] + ["E"] + ["T"] * 40)
        with mock.patch.object(synth, "_sample_condition", side_effect=force_hangover_cond), \
             mock.patch.object(synth, "_random_token", side_effect=lambda *a, **kw: next(tok_iter, "T")):
            pcm, text, info_ts = synth.generate_sample(
                np.random.default_rng(43), 0.5, max_duration_s=6.0,
                two_station=True, return_info=True,
            )
        self.assertTrue(info_ts["two_station"])
        self.assertIn("snr_db", info_ts)
        self.assertTrue(np.isfinite(pcm).all())
        self.assertTrue(synth.ctc_feasible(pcm, text))
        # Verify Station B's carrier frequency has at least two distinct tone bursts
        # (its leading "E" plus following "T"s) in the spectrogram.
        S = spec.compute_spectrogram(pcm)
        b_bin = int(round((info_ts["tone_hz_b"] - spec.F_MIN_HZ) / spec.FREQ_RES))
        b_bin = max(1, min(spec.N_FBIN - 2, b_bin))
        b_track = S[:, b_bin - 1 : b_bin + 2].max(axis=1)
        on_frames = b_track > (float(b_track.max()) * 0.45)
        rising = np.flatnonzero(on_frames[1:] & ~on_frames[:-1])
        self.assertGreaterEqual(len(rising), 2, "Station B leading 'E' missing under hangover")

    def test_straight_key_no_dit_dah_inversions(self):
        rng = np.random.default_rng(51)
        straight_count = 0
        for _ in range(500):
            k = synth._pick_keying(rng)
            if k["fist"] != "straight":
                continue
            straight_count += 1
            self.assertLessEqual(k["wpm"], 28.0 + 1e-9)
            segs = synth._text_to_segments(
                "A N R K Q Y 0 5", k["wpm"], k["ratio"], rng, "straight", None, False, None
            )
            dits = [d for on, d, kind in segs if kind == "dit"]
            dahs = [d for on, d, kind in segs if kind == "dah"]
            self.assertLess(max(dits), min(dahs), f"dit>=dah at wpm={k['wpm']}, ratio={k['ratio']}")
        self.assertGreater(straight_count, 50)

        # Stress test even at fast explicit WPM (45 WPM) with minimum ratio (2.2)
        rng_fast = np.random.default_rng(52)
        for _ in range(100):
            segs = synth._text_to_segments(
                "A N R K Q Y", 45.0, 2.2, rng_fast, "straight", None, False, None
            )
            dits = [d for on, d, kind in segs if kind == "dit"]
            dahs = [d for on, d, kind in segs if kind == "dah"]
            self.assertLess(max(dits), min(dahs))

    def test_timing_units_guards_and_caps(self):
        rng = np.random.default_rng(61)
        with self.assertRaises(ValueError):
            synth._timing_units(20.0, rng, farnsworth=True, eff_wpm=0.0)
        with self.assertRaises(ValueError):
            synth._timing_units(20.0, rng, farnsworth=True, eff_wpm=-5.0)
        with self.assertRaises(ValueError):
            synth._timing_units(0.0, rng, farnsworth=False)
        # Auto Farnsworth (eff_wpm=None) stays in [1.3, 2.0]
        for _ in range(100):
            _, farn_auto = synth._timing_units(22.0, rng, farnsworth=True, eff_wpm=None)
            self.assertGreaterEqual(farn_auto, 1.3)
            self.assertLessEqual(farn_auto, 2.0)
        # Explicit extreme ratio capped at 3.0
        _, farn = synth._timing_units(45.0, rng, farnsworth=True, eff_wpm=5.0)
        self.assertLessEqual(farn, 3.0)
        self.assertGreaterEqual(farn, 1.0)

    def test_v5b_clean_bucket_and_augmentation_rates(self):
        rng = np.random.default_rng(2026)
        n_draws = 1200
        n_clean = 0
        clean_leaks = 0
        nc_click = 0
        nc_bleed = 0
        nc_chirp = 0
        nc_farn = 0
        nc_two = 0
        for _ in range(n_draws):
            _, _, info = synth.generate_sample(
                rng, 0.5, max_duration_s=5.0, return_info=True
            )
            if info["clean"]:
                n_clean += 1
                if (
                    info["click_train"]
                    or info["bleed_db"] > 0.0
                    or info["onset_chirp_hz"] > 0.0
                    or info["farnsworth"]
                    or info["two_station"]
                ):
                    clean_leaks += 1
            else:
                if info["click_train"]:
                    nc_click += 1
                if info["bleed_db"] > 0.0:
                    nc_bleed += 1
                    self.assertGreaterEqual(info["bleed_db"], 20.0)
                    self.assertLessEqual(info["bleed_db"], 40.0)
                if info["onset_chirp_hz"] > 0.0:
                    nc_chirp += 1
                    self.assertGreaterEqual(info["onset_chirp_hz"], 8.0)
                    self.assertLessEqual(info["onset_chirp_hz"], 22.0)
                if info["farnsworth"]:
                    nc_farn += 1
                    self.assertGreaterEqual(info["farn"], 1.3)
                    self.assertLessEqual(info["farn"], 2.0)
                if info["two_station"]:
                    nc_two += 1

        clean_frac = n_clean / n_draws
        self.assertGreaterEqual(clean_frac, 0.16)
        self.assertLessEqual(clean_frac, 0.24)
        self.assertEqual(clean_leaks, 0, "v5b augmentations leaked into clean bucket")

        n_nc = n_draws - n_clean
        self.assertGreater(n_nc, 800)
        # Target non-clean rates: click 18-22%, bleed ~15%, chirp 12-15%, farn 6-8%, two_station 6-8%
        self.assertTrue(0.16 <= nc_click / n_nc <= 0.24, f"click={nc_click/n_nc:.3f}")
        self.assertTrue(0.11 <= nc_bleed / n_nc <= 0.19, f"bleed={nc_bleed/n_nc:.3f}")
        self.assertTrue(0.10 <= nc_chirp / n_nc <= 0.18, f"chirp={nc_chirp/n_nc:.3f}")
        self.assertTrue(0.04 <= nc_farn / n_nc <= 0.10, f"farn={nc_farn/n_nc:.3f}")
        self.assertTrue(0.04 <= nc_two / n_nc <= 0.10, f"two_station={nc_two/n_nc:.3f}")

        # Corpus single-char space-separated strings stay rare (<1% overall, ~10-15% of extreme)
        rng_c = np.random.default_rng(777)
        single_sets = set(synth._EXTREME_SINGLE_SETS)
        n_tok = 10000
        overall_single = sum(1 for _ in range(n_tok) if synth._random_token(rng_c) in single_sets)
        extreme_single = sum(1 for _ in range(n_tok) if synth._extreme_token(rng_c) in single_sets)
        self.assertLess(overall_single / n_tok, 0.012, f"overall single_sets={overall_single/n_tok:.4f}")
        self.assertTrue(0.08 <= extreme_single / n_tok <= 0.16, f"extreme single_sets={extreme_single/n_tok:.3f}")

    def test_make_val_buckets_no_v5_leaks(self):
        base = dict(
            fade_depth=0.0, qrm_prob=0.0, hum_prob=0.0, squelch_prob=0.0,
            reverb_prob=0.0, hangover_ms=0.0, noise_kind="white", bandpass=True,
            narrow_cw=False, steady=True, drift_hz=0.0, chirp_hz_s=0.0,
        )
        bucket_defs = [
            ("ultra-clean", dict(snr_db=45.0, fist="paddle", corpus="english_qso", bandpass=False)),
            ("clean", dict(snr_db=25.0)),
            ("indirect", dict(snr_db=24.0, hangover_ms=45.0, hum_prob=1.0, drift_hz=2.0, reverb_prob=0.5)),
            ("straight-key", dict(snr_db=20.0, fist="straight")),
            ("qsb", dict(snr_db=12.0, fade_depth=1.0)),
            ("fm-hiss", dict(snr_db=8.0, noise_kind="highpass")),
            ("qrm", dict(snr_db=10.0, qrm_prob=1.0)),
            ("noisy", dict(snr_db=0.0, noise_kind="white")),
        ]
        for bi, (name, kw) in enumerate(bucket_defs):
            merged = {**base, **kw}
            for i in range(8):
                rng = np.random.default_rng(bi * 101 + i)
                pcm, text, info = synth.generate_sample(
                    rng, 0.5, min_duration_s=2.0, max_duration_s=10.0,
                    return_info=True, **merged,
                )
                self.assertFalse(info["click_train"], f"click leak in {name}[{i}]")
                self.assertEqual(info["bleed_db"], 0.0, f"bleed leak in {name}[{i}]")
                self.assertEqual(info["onset_chirp_hz"], 0.0, f"chirp leak in {name}[{i}]")
                self.assertFalse(info["farnsworth"], f"farnsworth leak in {name}[{i}]")
                self.assertFalse(info["two_station"], f"two_station leak in {name}[{i}]")
                self.assertTrue(synth.ctc_feasible(pcm, text))

        # Full make_val_buckets smoke check (all 10 buckets valid & finite)
        buckets = train.make_val_buckets(seed=0, n_per=4)
        self.assertEqual(len(buckets), 10)
        for name, samps in buckets:
            for pcm, text in samps:
                self.assertTrue(np.isfinite(pcm).all(), f"non-finite in {name}")
                self.assertTrue(synth.ctc_feasible(pcm, text), f"infeasible in {name}")

    def test_adversarial_click_calibration_v4_best(self):
        model_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "models",
            "smore_cw_v1.bin",
        )
        if not os.path.exists(model_path):
            self.skipTest(f"baseline model not found at {model_path}")

        phrases = [
            "SO HPE THINGS START WARMING",
            "OUR WARMEST MONTH IS JUNE",
            "SEVERE WEATHER THIS SEASON",
            "SKED TO HAY FIELD TOMORROW",
            "THINGS TO DO THIS SEASON",
            "HPE TO SEE YOU IN JUNE",
            "WARMING SOONER THAN LATER",
            "SEVERE RAIN THIS SUMMER",
            "HAY BARN SKED AT SEVEN",
            "THINGS START IN JUNE",
            "TO THE SEVERE SEASON",
            "SKED FOR JUNE THINGS",
            "SO HPE TO HEAR YOU",
            "HAY AND THINGS TO SEND",
        ]

        def bp_150(pcm: np.ndarray, f0: float) -> np.ndarray:
            lo = max(30.0, f0 - 150.0)
            hi = min(SR / 2.0 - 30.0, f0 + 150.0)
            sos = sps.butter(2, [lo, hi], btype="band", fs=SR, output="sos")
            return sps.sosfilt(sos, pcm).astype(np.float32)

        def decode_batch(model, pcms: list[np.ndarray]) -> list[str]:
            feats = [spec.compute_spectrogram(p) for p in pcms]
            tmax = max(f.shape[0] for f in feats)
            x = torch.zeros(len(feats), 1, tmax, spec.N_FBIN, dtype=torch.float32)
            lens = []
            for i, f in enumerate(feats):
                x[i, 0, : f.shape[0], :] = torch.from_numpy(f)
                lens.append(spec.feat_out_len(f.shape[0]))
            with torch.no_grad():
                lp = model(x).numpy()
            return [spec.ctc_greedy_decode_text(lp[i, : lens[i]]) for i in range(len(feats))]

        pcms_clean, pcms_click, pcms_bp = [], [], []
        for i, ph in enumerate(phrases):
            tone_hz = float(np.random.default_rng(700 + i).uniform(450.0, 850.0))
            common = dict(
                wpm=20.0, tone_hz=tone_hz, ratio=3.0, rise_ms=5.0, snr_db=20.0,
                fist="paddle", fade_depth=0.0, noise_kind="white", hangover_ms=0.0,
                qrm_prob=0.0, hum_prob=0.0, squelch_prob=0.0, reverb_prob=0.0,
                bandpass=True, narrow_cw=False, bleed_db=0.0,
            )
            pc = synth.generate(ph, rng=np.random.default_rng(1000 + i), click_train=False, **common)
            pk = synth.generate(ph, rng=np.random.default_rng(1000 + i), click_train=True, **common)
            pcms_clean.append(pc)
            pcms_click.append(pk)
            pcms_bp.append(bp_150(pk, tone_hz))

        model = eval_mod.load_model(model_path, "cpu")
        hc = decode_batch(model, pcms_clean)
        hk = decode_batch(model, pcms_click)
        hb = decode_batch(model, pcms_bp)

        clean_cer = float(np.mean([metrics.cer(p, h) for p, h in zip(phrases, hc)]))
        click_cer = float(np.mean([metrics.cer(p, h) for p, h in zip(phrases, hk)]))
        bp_cer = float(np.mean([metrics.cer(p, h) for p, h in zip(phrases, hb)]))

        self.assertLessEqual(clean_cer, 0.02, f"clean CER too high: {clean_cer:.4f}")
        self.assertGreaterEqual(click_cer, 0.08, f"click CER too low (model ignored clicks): {click_cer:.4f}")
        self.assertLessEqual(click_cer, 0.45, f"click CER too destructive: {click_cer:.4f}")
        self.assertLessEqual(bp_cer, 0.04, f"bp+-150 CER did not recover: {bp_cer:.4f}")
        self.assertLessEqual(
            bp_cer, click_cer * 0.35,
            f"bp+-150 did not drop sharply: click={click_cer:.4f} -> bp={bp_cer:.4f}",
        )


if __name__ == "__main__":
    unittest.main()
