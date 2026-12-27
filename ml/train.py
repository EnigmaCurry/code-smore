"""Train the CW CRNN-CTC model.

Features: CTCLoss(blank=0, zero_infinity=True), AdamW, cosine LR with warmup,
gradient clipping, CUDA + AMP (bf16/fp16) with automatic CPU fallback, mild
SpecAugment, multi-worker DataLoader, deterministic validation buckets, optional
real-FLAC manifest evaluation every N epochs, checkpoint/resume and automatic
export of the best ``.bin``.

Run:  python -m ml.train --out runs/train
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from typing import Optional

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from . import spec, synth
from . import export, metrics
from .model import CwCrnnCtc, count_params


# --------------------------------------------------------------------------- #
# SpecAugment
# --------------------------------------------------------------------------- #
def spec_augment(
    x: torch.Tensor,
    rng: np.random.Generator,
    freq_masks: int = 1,
    time_masks: int = 1,
    freq_width: int = 2,
    time_width: int = 6,
    freq_prob: float = 0.2,
    time_prob: float = 0.4,
) -> torch.Tensor:
    """Mild time masking + tiny *optional* frequency masking on [B, 1, T, F].

    Frequency masking is limited to at most ``freq_width=2`` bins and applied
    with ``freq_prob`` probability, so a 2-3 bin CW carrier is never wiped out
    (the old 6-bin mask on 72 bins erased the whole carrier ~8-10% of the time).
    Time masking (``time_width=6``) is applied with ``time_prob`` probability.
    """
    B, _, T, F = x.shape
    y = x
    for _ in range(time_masks):
        if rng.random() > time_prob:
            continue
        w = int(rng.integers(1, time_width + 1))
        if T - w <= 0:
            continue
        t0 = int(rng.integers(0, T - w))
        y[:, :, t0 : t0 + w, :] = 0.0
    for _ in range(freq_masks):
        if rng.random() > freq_prob:
            continue
        w = int(rng.integers(1, freq_width + 1))
        if F - w <= 0:
            continue
        f0 = int(rng.integers(0, F - w))
        y[:, :, :, f0 : f0 + w] = 0.0
    return y


# --------------------------------------------------------------------------- #
# Device / AMP
# --------------------------------------------------------------------------- #
def detect_amp(device: torch.device):
    if device.type != "cuda":
        return None, None
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16, None
    return torch.float16, torch.amp.GradScaler("cuda")


def ctc_loss_safe(log_probs, y, x_len, y_len, ctc):
    """CUDA-safe CTC loss for batches that may contain empty targets (y_len==0).

    PyTorch's cuDNN CTCLoss can error or NaN on zero-length targets, so empty
    items are handled with the exact closed form: the average negative
    log-probability of the blank symbol over all valid frames, averaged across
    the empty items.  Non-empty items use ``nn.CTCLoss`` as usual.  Both terms
    are computed in fp32 (``log_probs.float()``) so bf16/fp16 AMP can never
    underflow to NaN.  The two parts are combined weighted by their batch
    fraction (``n_non / B`` and ``n_empty / B``), handling all-empty and
    all-non-empty batches cleanly.

    Returns ``(total, cw_loss, blank_loss)`` where ``cw_loss`` / ``blank_loss``
    are the per-item mean component losses (zero when the batch has none of
    that kind).  ``log_probs`` is ``[B, T, C]`` (log-probabilities).
    """
    lp = log_probs.float()                       # [B, T, C] in fp32
    B = lp.shape[0]
    non_empty = y_len > 0
    n_non = int(non_empty.sum().item())
    n_empty = B - n_non

    loss_cw = lp.new_zeros(())
    if n_non > 0:
        idx = non_empty.nonzero(as_tuple=False).view(-1)
        loss_cw = ctc(lp[idx].permute(1, 0, 2), y[idx], x_len[idx], y_len[idx])

    loss_blank = lp.new_zeros(())
    if n_empty > 0:
        idx = (~non_empty).nonzero(as_tuple=False).view(-1)
        T = lp.shape[1]
        blank = spec.BLANK
        xl = x_len[idx]                          # [n_empty]
        mask = torch.arange(T, device=lp.device).unsqueeze(0) < xl.unsqueeze(1)
        neg_log_blank = -lp[idx, :, blank]       # [n_empty, T]
        per_item = (neg_log_blank * mask.to(lp.dtype)).sum(dim=1) / xl.clamp(min=1).to(lp.dtype)
        loss_blank = per_item.mean()

    total = lp.new_zeros(())
    if n_non > 0:
        total = total + loss_cw * (n_non / B)
    if n_empty > 0:
        total = total + loss_blank * (n_empty / B)
    return total, loss_cw, loss_blank


# --------------------------------------------------------------------------- #
# Validation buckets
# --------------------------------------------------------------------------- #
def make_val_buckets(seed: int = 0, n_per: int = 8, min_duration_s: float = 2.0,
                     max_duration_s: float = 10.0):
    """Fixed deterministic (name, [pcm, text]) buckets for validation.

    All buckets are 100% synthetic (no leakage from ``sample/*.flac``) and
    cover the whole clean-to-harsh range the model must master: ultra-clean,
    clean, indirect (hangover + hum + drift), straight-key, QSB, FM hiss, QRM,
    and noisy.
    """
    # Clean-ish base: steady crystal-locked carrier, no fading/QRM/QRN/reverb/
    # hangover, white noise, receiver bandpass.  Each bucket overrides what it
    # needs.  (Explicit zero drift/chirp keeps buckets stable regardless of the
    # sampled crisp regime in `_sample_condition`.)
    base = dict(
        fade_depth=0.0, qrm_prob=0.0, hum_prob=0.0, squelch_prob=0.0,
        reverb_prob=0.0, hangover_ms=0.0, noise_kind="white", bandpass=True,
        narrow_cw=False, steady=True, drift_hz=0.0, chirp_hz_s=0.0,
    )
    buckets = [
        ("ultra-clean", dict(snr_db=45.0, fist="paddle", corpus="english_qso", bandpass=False)),
        ("clean", dict(snr_db=25.0)),
        ("indirect", dict(snr_db=24.0, hangover_ms=45.0, hum_prob=1.0, drift_hz=2.0, reverb_prob=0.5)),
        ("straight-key", dict(snr_db=20.0, fist="straight")),
        ("qsb", dict(snr_db=12.0, fade_depth=1.0)),
        ("fm-hiss", dict(snr_db=8.0, noise_kind="highpass")),
        ("qrm", dict(snr_db=10.0, qrm_prob=1.0)),
        ("noisy", dict(snr_db=0.0, noise_kind="white")),
    ]
    out = []
    for bi, (name, kw) in enumerate(buckets):
        merged = {**base, **kw}
        samples = []
        for i in range(n_per):
            rng = np.random.default_rng(seed * 1009 + bi * 101 + i)
            pcm, text = synth.generate_sample(
                rng, 0.5, min_duration_s=min_duration_s,
                max_duration_s=max_duration_s, **merged
            )
            assert synth.ctc_feasible(pcm, text)
            samples.append((pcm, text))
        out.append((name, samples))

    # proper-roger bucket: 8 deterministic clips mixing "R R~", "R~", "R~ TU"
    # and plain "R" across 10-30 WPM and 1.2-3.5 s long dahs, so the model is
    # scored on the exact long-dah proper-Roger ("R~") vs ordinary-R ("R")
    # boundary.
    roger_texts = ["R R~", "R~", "R~ TU", "R"]
    roger_samples = []
    for i in range(n_per):
        rng = np.random.default_rng(seed * 1009 + 900 + i)
        text = roger_texts[i % len(roger_texts)]
        wpm = float(rng.uniform(10.0, 30.0))
        tone_hz = float(rng.uniform(500.0, 900.0))
        long_dah_s = float(rng.uniform(1.2, 3.5))
        pcm = synth.generate(
            text,
            rng=rng,
            wpm=wpm,
            tone_hz=tone_hz,
            ratio=3.0,
            rise_ms=5.0,
            snr_db=18.0,
            fist="paddle",
            fade_depth=0.0,
            noise_kind="white",
            hangover_ms=0.0,
            qrm_prob=0.0,
            hum_prob=0.0,
            squelch_prob=0.0,
            reverb_prob=0.0,
            bandpass=True,
            min_duration_s=min_duration_s,
            tail_s=0.25,
            long_dah_s=long_dah_s,
        )
        assert synth.ctc_feasible(pcm, text)
        roger_samples.append((pcm, text))
    out.append(("proper-roger", roger_samples))

    # Pure-noise bucket: 12 deterministic no-CW clips (CW filter noise, FM hiss,
    # QRN burst, near-silence, and 4 harsh narrow IC-705 CW-filter noise humps).
    # The target text is "" — the model must emit zero phantom characters.
    # Reported separately as ``pure-noise-fp`` so the ``mean`` stays comparable
    # across the CW buckets.
    noise_specs = [
        dict(kind="cw_band"),
        dict(kind="cw_band", qrn_prob=1.0),
        dict(kind="white"),
        dict(kind="hiss"),
        dict(kind="hiss", qrn_prob=1.0),
        dict(kind="silence"),
        dict(kind="white", hum_prob=1.0),
        dict(kind="cw_band", qrn_prob=1.0, hum_prob=1.0),
        # 4 harsh narrow 250 Hz / 500 Hz IC-705 CW-filter noise hump clips
        # (with & without static ticks) — the exact -38 dBFS failure mode.
        dict(kind="narrow_cw_band", width_hz=250.0, center_hz=700.0, qrn_prob=0.0),
        dict(kind="narrow_cw_band", width_hz=250.0, center_hz=700.0, qrn_prob=1.0),
        dict(kind="narrow_cw_band", width_hz=500.0, center_hz=650.0, qrn_prob=0.0),
        dict(kind="narrow_cw_band", width_hz=500.0, center_hz=650.0, qrn_prob=1.0),
    ]
    noise_samples = []
    for i, nkw in enumerate(noise_specs):
        rng = np.random.default_rng(seed * 1009 + 500 + i)
        dur = float(rng.uniform(4.0, 8.0))
        pcm = synth.generate_noise_only(rng, dur, **nkw)
        assert synth.ctc_feasible(pcm, "")
        noise_samples.append((pcm, ""))
    out.append(("pure-noise", noise_samples))
    return out


def evaluate_buckets(model: nn.Module, buckets, device: str) -> dict:
    from . import eval as eval_mod

    folded = export.fold_batchnorm(model) if isinstance(model, CwCrnnCtc) else model
    folded = folded.eval()
    agg = {}
    cw_names = []
    for name, samples in buckets:
        if name == "pure-noise":
            # Total hallucinated characters across all pure-noise clips (target 0).
            fp = 0
            for pcm, text in samples:
                hyp = eval_mod.decode_pcm(folded, pcm, device, streaming=False)
                fp += len(metrics.normalize_text(hyp).replace(" ", ""))
            agg["pure-noise-fp"] = float(fp)
            continue
        cers = []
        for pcm, text in samples:
            hyp = eval_mod.decode_pcm(folded, pcm, device, streaming=False)
            cers.append(metrics.cer(text, hyp))
        agg[name] = float(np.mean(cers)) if cers else 1.0
        cw_names.append(name)
    agg["mean"] = float(np.mean([agg[n] for n in cw_names]))
    return agg


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    p = argparse.ArgumentParser(description="Train the CW CRNN-CTC model")
    p.add_argument("--out", default="runs/train", help="output dir for checkpoints/bin")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--max-steps", type=int, default=None, help="stop after N steps (smoke)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--grad-clip", type=float, default=5.0)
    p.add_argument("--steps-per-epoch", type=int, default=200)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--min-duration-s", type=float, default=1.0)
    p.add_argument("--max-duration-s", type=float, default=10.0)
    p.add_argument("--val-every", type=int, default=1, help="epochs between validations")
    p.add_argument("--samples-manifest", default=None, help="real FLAC manifest JSON")
    p.add_argument("--manifest-every", type=int, default=5)
    p.add_argument("--noise-dir", default=None,
                   help="directory of real receiver-noise .wav/.flac negatives")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--resume", default=None, help="checkpoint to resume")
    p.add_argument("--no-amp", action="store_true")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cuda" if args.device == "cuda" else "cpu")
    )
    if args.device == "cuda" and device.type != "cuda":
        raise SystemExit("CUDA requested but unavailable")
    amp_dtype, scaler = (None, None) if args.no_amp else detect_amp(device)

    os.makedirs(args.out, exist_ok=True)
    num_workers = args.num_workers if args.num_workers is not None else min(8, os.cpu_count() or 1)

    model = CwCrnnCtc().to(device)
    print(f"[train] device={device} amp={amp_dtype} params={count_params(model):,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    ctc = nn.CTCLoss(blank=spec.BLANK, zero_infinity=True, reduction="mean")

    buckets = make_val_buckets(max_duration_s=args.max_duration_s)

    # ---- dataset / loader ----
    ds = synth.SynthDataset(
        length=args.steps_per_epoch * args.batch_size,
        min_duration_s=args.min_duration_s,
        max_duration_s=args.max_duration_s,
        noise_dir=args.noise_dir,
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=synth.collate_cw,
        drop_last=True,
        persistent_workers=num_workers > 0,
        pin_memory=device.type == "cuda",
    )

    start_epoch = 0
    global_step = 0
    best_cer = float("inf")
    best_manifest_cer = float("inf")
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt.get("epoch", 0)
        global_step = ckpt.get("global_step", 0)
        best_cer = ckpt.get("best_cer", float("inf"))
        best_manifest_cer = ckpt.get("best_manifest_cer", float("inf"))
        print(f"[train] resumed from {args.resume} (epoch {start_epoch}, step {global_step})")

    total_steps = args.epochs * args.steps_per_epoch

    def lr_lambda(step: int) -> float:
        w = max(1, args.warmup_steps)
        if step < w:
            return step / w
        prog = (step - w) / max(1, total_steps - w)
        return 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    for _ in range(global_step):
        sched.step()

    def save(path: str, is_best: bool = False) -> None:
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "epoch": epoch,
                "global_step": global_step,
                "best_cer": best_cer,
                "best_manifest_cer": best_manifest_cer,
                "args": vars(args),
            },
            path,
        )
        if is_best:
            # Auto-export both the f32 and f16 inference binaries whenever the
            # synthetic validation CER improves.
            export.export_model(model, os.path.join(args.out, "best_smore_cw_v1.bin"), "f32")
            export.export_model(model, os.path.join(args.out, "best_smore_cw_v1_f16.bin"), "f16")

    aug_rng = np.random.default_rng(args.seed)
    run_manifest = args.samples_manifest is not None

    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0 = time.time()
        epoch_loss = 0.0
        epoch_loss_cw = 0.0
        epoch_loss_blank = 0.0
        n_batch = 0
        n_cw_batches = 0
        n_blank_batches = 0
        for x, x_len, y, y_len in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            x_len = x_len.to(device)
            y_len = y_len.to(device)

            if model.training:
                x = spec_augment(x, aug_rng)

            opt.zero_grad(set_to_none=True)
            if amp_dtype is not None:
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    log_probs = model(x)
                    loss, loss_cw, loss_blank = ctc_loss_safe(log_probs, y, x_len, y_len, ctc)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    opt.step()
            else:
                log_probs = model(x)
                loss, loss_cw, loss_blank = ctc_loss_safe(log_probs, y, x_len, y_len, ctc)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                opt.step()

            sched.step()
            epoch_loss += float(loss.item())
            if bool((y_len > 0).any().item()):
                epoch_loss_cw += float(loss_cw.item())
                n_cw_batches += 1
            if bool((y_len == 0).any().item()):
                epoch_loss_blank += float(loss_blank.item())
                n_blank_batches += 1
            n_batch += 1
            global_step += 1

            if global_step % 50 == 0:
                print(
                    f"[train] epoch {epoch} step {global_step} "
                    f"loss {epoch_loss / n_batch:.4f} "
                    f"cw {epoch_loss_cw / max(1, n_cw_batches):.4f} "
                    f"blank {epoch_loss_blank / max(1, n_blank_batches):.4f} "
                    f"lr {sched.get_last_lr()[0]:.2e}"
                )
            if args.max_steps is not None and global_step >= args.max_steps:
                break

        epoch_loss /= max(1, n_batch)
        dt = time.time() - t0
        print(
            f"[train] epoch {epoch} done loss={epoch_loss:.4f} "
            f"cw={epoch_loss_cw / max(1, n_cw_batches):.4f} "
            f"blank={epoch_loss_blank / max(1, n_blank_batches):.4f} ({dt:.1f}s)"
        )

        # ---- validation ----
        if (epoch + 1) % args.val_every == 0 or global_step >= total_steps:
            model.eval()
            with torch.no_grad():
                bucket_cer = evaluate_buckets(model, buckets, str(device))
            model.train()
            val_cer = bucket_cer["mean"]
            print("[val] " + " ".join(f"{k}={v:.3f}" for k, v in bucket_cer.items()))
            if val_cer < best_cer:
                best_cer = val_cer
                save(os.path.join(args.out, "checkpoint_best.pt"), is_best=True)
                print(f"[train] new best CER={best_cer:.4f} -> exported best_smore_cw_v1.bin")
            save(os.path.join(args.out, "checkpoint_last.pt"))

        # ---- real manifest ----
        if run_manifest and (epoch + 1) % args.manifest_every == 0:
            from . import eval as eval_mod

            manifest = eval_mod.load_manifest(args.samples_manifest)
            model.eval()
            folded = export.fold_batchnorm(model)
            with torch.no_grad():
                agg, _ = eval_mod.evaluate_manifest(folded, manifest, str(device), streaming=True)
            model.train()
            print(f"[manifest] CER={agg['cer']:.4f} WER={agg['wer']:.4f} RTF={agg['rtf']:.2f}")
            if agg["cer"] < best_manifest_cer:
                best_manifest_cer = agg["cer"]
                export.export_model(model, os.path.join(args.out, "manifest_best_smore_cw_v1.bin"), "f32")
                export.export_model(model, os.path.join(args.out, "manifest_best_smore_cw_v1_f16.bin"), "f16")
                print(f"[train] new best manifest CER={best_manifest_cer:.4f} -> exported manifest_best_smore_cw_v1*.bin")

        if args.max_steps is not None and global_step >= args.max_steps:
            break

    # final export + summary
    model.eval()
    fold_check = export.verify_fold(model, export.fold_batchnorm(model))
    export.export_model(model, os.path.join(args.out, "smore_cw_v1.bin"), "f32")
    export.export_model(model, os.path.join(args.out, "smore_cw_v1_f16.bin"), "f16")
    print(f"[train] final export -> {os.path.join(args.out, 'smore_cw_v1.bin')}")
    print(f"[train] BN fold max|diff| = {fold_check:.3e} (must be < 1e-5)")
    print(f"[train] best validation CER = {best_cer:.4f}")


if __name__ == "__main__":
    main()
