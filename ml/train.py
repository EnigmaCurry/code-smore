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
    # needs.
    base = dict(
        fade_depth=0.0, qrm_prob=0.0, hum_prob=0.0, squelch_prob=0.0,
        reverb_prob=0.0, hangover_ms=0.0, noise_kind="white", bandpass=True,
        steady=True,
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
    return out


def evaluate_buckets(model: nn.Module, buckets, device: str) -> dict:
    from . import eval as eval_mod

    folded = export.fold_batchnorm(model) if isinstance(model, CwCrnnCtc) else model
    folded = folded.eval()
    agg = {}
    for name, samples in buckets:
        cers = []
        for pcm, text in samples:
            hyp = eval_mod.decode_pcm(folded, pcm, device, streaming=False)
            cers.append(metrics.cer(text, hyp))
        agg[name] = float(np.mean(cers)) if cers else 1.0
    agg["mean"] = float(np.mean(list(agg.values())))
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
        n_batch = 0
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
                    loss = ctc(log_probs.permute(1, 0, 2), y, x_len, y_len)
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
                loss = ctc(log_probs.permute(1, 0, 2), y, x_len, y_len)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                opt.step()

            sched.step()
            epoch_loss += float(loss.item())
            n_batch += 1
            global_step += 1

            if global_step % 50 == 0:
                print(
                    f"[train] epoch {epoch} step {global_step} "
                    f"loss {epoch_loss / n_batch:.4f} lr {sched.get_last_lr()[0]:.2e}"
                )
            if args.max_steps is not None and global_step >= args.max_steps:
                break

        epoch_loss /= max(1, n_batch)
        dt = time.time() - t0
        print(f"[train] epoch {epoch} done loss={epoch_loss:.4f} ({dt:.1f}s)")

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
