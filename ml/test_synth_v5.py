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
        rng = np.random.default_rng(6)
        pcm, text, info = synth.generate_sample(
            rng, 0.5, max_duration_s=8.0, two_station=True, return_info=True
        )
        self.assertTrue(info["two_station"])
        self.assertEqual(info["noise_pad_s"], 0.0)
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
        # Auto Farnsworth (eff_wpm=None) stays in [1.2, 1.75]
        for _ in range(100):
            _, farn_auto = synth._timing_units(22.0, rng, farnsworth=True, eff_wpm=None)
            self.assertGreaterEqual(farn_auto, 1.2)
            self.assertLessEqual(farn_auto, 1.75)
        # Explicit extreme ratio capped at 3.0
        _, farn = synth._timing_units(45.0, rng, farnsworth=True, eff_wpm=5.0)
        self.assertLessEqual(farn, 3.0)
        self.assertGreaterEqual(farn, 1.0)

    def test_v5c_clean_bucket_and_augmentation_rates(self):
        rng = np.random.default_rng(2026)
        n_draws = 1200
        n_clean = 0
        clean_leaks = 0
        nc_click = 0
        nc_bleed = 0
        nc_chirp = 0
        nc_farn = 0
        nc_two = 0
        n_reverb = 0
        n_hang10 = 0
        n_short_lead = 0
        click_reverb_collisions = 0
        click_hang10_collisions = 0
        for _ in range(n_draws):
            _, _, info = synth.generate_sample(
                rng, 0.5, max_duration_s=5.0, return_info=True
            )
            if info["lead_s"] < 0.05:
                n_short_lead += 1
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
                if info["reverb"]:
                    n_reverb += 1
                if info["hangover_ms"] >= 10.0:
                    n_hang10 += 1
                if info["click_train"]:
                    nc_click += 1
                    if info["reverb"]:
                        click_reverb_collisions += 1
                    if info["hangover_ms"] >= 10.0:
                        click_hang10_collisions += 1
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
                    self.assertGreaterEqual(info["farn"], 1.2)
                    self.assertLessEqual(info["farn"], 1.75)
                if info["two_station"]:
                    nc_two += 1

        clean_frac = n_clean / n_draws
        self.assertGreaterEqual(clean_frac, 0.14)
        self.assertLessEqual(clean_frac, 0.22)
        self.assertEqual(clean_leaks, 0, "v5c augmentations leaked into clean bucket")
        self.assertEqual(click_reverb_collisions, 0, "click_train collided with room reverb")
        self.assertEqual(click_hang10_collisions, 0, "click_train collided with heavy hangover")

        # Reverb & hangover shares preserved at/above v4 levels
        self.assertGreaterEqual(n_reverb / n_draws, 0.11, f"reverb too low: {n_reverb/n_draws:.3f}")
        self.assertGreaterEqual(n_hang10 / n_draws, 0.17, f"hang>=10ms too low: {n_hang10/n_draws:.3f}")
        # Short/zero lead-in exposure (~15%) so first-char after t=0 never drops
        self.assertTrue(0.10 <= n_short_lead / n_draws <= 0.20, f"short_lead={n_short_lead/n_draws:.3f}")

        n_nc = n_draws - n_clean
        self.assertGreater(n_nc, 850)
        # Target non-clean rates: click 12-15%, bleed ~13%, chirp ~13%, farn ~12%, two_station ~7%
        self.assertTrue(0.10 <= nc_click / n_nc <= 0.18, f"click={nc_click/n_nc:.3f}")
        self.assertTrue(0.09 <= nc_bleed / n_nc <= 0.18, f"bleed={nc_bleed/n_nc:.3f}")
        self.assertTrue(0.09 <= nc_chirp / n_nc <= 0.17, f"chirp={nc_chirp/n_nc:.3f}")
        self.assertTrue(0.08 <= nc_farn / n_nc <= 0.16, f"farn={nc_farn/n_nc:.3f}")
        self.assertTrue(0.04 <= nc_two / n_nc <= 0.11, f"two_station={nc_two/n_nc:.3f}")

        # Single-char space-separated extreme sets omitted from training draws
        rng_c = np.random.default_rng(777)
        single_sets = set(synth._EXTREME_SINGLE_SETS)
        n_tok = 5000
        overall_single = sum(1 for _ in range(n_tok) if synth._random_token(rng_c) in single_sets)
        extreme_single = sum(1 for _ in range(n_tok) if synth._extreme_token(rng_c) in single_sets)
        self.assertEqual(overall_single, 0, "single-char space-separated set leaked into _random_token")
        self.assertEqual(extreme_single, 0, "single-char space-separated set leaked into _extreme_token")

    def test_click_train_zero_leadin_energy(self):
        # _add_broadband_clicks must inject ZERO energy before the first key-down
        # (0, up[0]) across varying lead-in lengths (0.05..0.50 s).
        for i, lead_s in enumerate([0.05, 0.12, 0.25, 0.35, 0.50] * 4):
            rng = np.random.default_rng(3000 + i)
            segs = [(False, lead_s, "lead")] + synth._text_to_segments(
                "SO HPE THINGS START JUNE", 20.0, 3.0, rng, "paddle", None, False, None
            )
            env = synth._envelope(segs, 0.005, rng)
            on = env > 0.5
            up = np.flatnonzero(on[1:] & ~on[:-1]) + 1
            self.assertGreater(up.size, 0)
            first_up = int(up[0])
            carrier = synth._carrier(650.0, env.shape[0], rng)
            clean = (carrier * env).astype(np.float32)
            clicked = synth._add_broadband_clicks(clean, env, np.random.default_rng(4000 + i), 0.70, tone_hz=650.0)
            # Sample-for-sample identical to clean before first key-down
            np.testing.assert_array_equal(
                clicked[:first_up],
                clean[:first_up],
                err_msg=f"click energy leaked into lead-in (0, {first_up}) for lead_s={lead_s}",
            )
            # And clicks WERE stamped inside internal gaps after first key-down
            diff_after = float(np.max(np.abs(clicked[first_up:] - clean[first_up:])))
            self.assertGreater(diff_after, 0.2, "no internal clicks stamped")

    def test_word_char_gap_separation_invariant(self):
        # Across 1000 sampled clips (all fists, auto Farnsworth), word_gap must
        # never collapse into the clip's char_gap band, median(wg)/median(cg) >= 7/3,
        # and 1-char word fraction stays near v4 (~12-13%).
        rng = np.random.default_rng(9001)
        cg_12_20, wg_12_20 = [], []
        all_wg = []
        clip_ratios = []
        inversions = 0
        tot_words = 0
        one_char_words = 0
        for _ in range(1000):
            k = synth._pick_keying(rng)
            cond = synth._sample_condition(rng)
            is_clean = bool(cond.get("clean", False))
            use_f = (not is_clean) and (k["wpm"] <= 30.0) and (rng.random() < synth._FARNSWORTH_PROB)
            eff = (k["wpm"] / float(rng.uniform(synth._FARNSWORTH_MIN, synth._FARNSWORTH_MAX))) if use_f else None
            text, segs = synth.fit_message(
                rng, 0.5, wpm=k["wpm"], ratio=k["ratio"], fist=k["fist"],
                budget_s=7.0, lead_s=0.2, farnsworth=use_f, eff_wpm=eff,
            )
            unit0 = 1.2 / k["wpm"]
            ws = text.split()
            tot_words += len(ws)
            one_char_words += sum(1 for w in ws if len(w) == 1)
            c_u = [d / unit0 for _, d, kd in segs if kd == "char"]
            w_u = [d / unit0 for _, d, kd in segs if kd == "word" and d / unit0 < 20.0]
            all_wg.extend(w_u)
            if 12.0 <= k["wpm"] <= 20.0:
                cg_12_20.extend(c_u)
                wg_12_20.extend(w_u)
            if c_u and w_u:
                if min(w_u) <= max(c_u):
                    inversions += 1
                clip_ratios.append(float(np.median(w_u) / np.median(c_u)))

        self.assertEqual(inversions, 0, f"word_gap collapsed into char_gap on {inversions} clips")
        self.assertGreaterEqual(min(all_wg), 5.2 - 1e-6, f"word_gap below 5.2u: {min(all_wg):.3f}")
        self.assertGreaterEqual(float(np.median(clip_ratios)), 7.0 / 3.0, f"median wg/cg={np.median(clip_ratios):.3f}")
        self.assertGreaterEqual(float(np.percentile(wg_12_20, 5)), 5.5, "12-20 WPM word_gap p05 too low")
        self.assertGreaterEqual(float(np.percentile(cg_12_20, 95)), 3.9, "12-20 WPM char_gap p95 too squeezed")
        self.assertLessEqual(one_char_words / max(1, tot_words), 0.145, f"1-char words={one_char_words/tot_words:.4f}")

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
