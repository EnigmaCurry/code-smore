"""BatchNorm folding + dead-simple little-endian binary exporter/importer.

The binary format is documented exhaustively in ``FORMAT.md`` (byte layout,
tensor order, PyTorch GRU gate order and directions).  This module is the
authoritative *writer* and a matching *reader* used for round-trip testing and
by ``eval.py``.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
from typing import Optional

import numpy as np
import torch
from torch import nn

from . import spec, synth
from .model import (
    HIDDEN,
    CwCrnnCtc,
    CwCrnnCtcFolded,
)

MAGIC = b"SMCW"
VERSION = 1
DTYPE_F32 = 0
DTYPE_F16 = 1

# Canonical export order: (export_name, state_dict_key) for a folded model.
TENSOR_ORDER: list[tuple[str, str]] = [
    ("conv1.weight", "conv1.weight"),
    ("conv1.bias", "conv1.bias"),
    ("conv2.weight", "conv2.weight"),
    ("conv2.bias", "conv2.bias"),
    ("conv3.weight", "conv3.weight"),
    ("conv3.bias", "conv3.bias"),
    ("fc.weight", "backend.fc.weight"),
    ("fc.bias", "backend.fc.bias"),
    ("ln.weight", "backend.ln.weight"),
    ("ln.bias", "backend.ln.bias"),
    ("gru.weight_ih_l0", "backend.gru.weight_ih_l0"),
    ("gru.weight_hh_l0", "backend.gru.weight_hh_l0"),
    ("gru.bias_ih_l0", "backend.gru.bias_ih_l0"),
    ("gru.bias_hh_l0", "backend.gru.bias_hh_l0"),
    ("gru.weight_ih_l0_reverse", "backend.gru.weight_ih_l0_reverse"),
    ("gru.weight_hh_l0_reverse", "backend.gru.weight_hh_l0_reverse"),
    ("gru.bias_ih_l0_reverse", "backend.gru.bias_ih_l0_reverse"),
    ("gru.bias_hh_l0_reverse", "backend.gru.bias_hh_l0_reverse"),
    ("gru.weight_ih_l1", "backend.gru.weight_ih_l1"),
    ("gru.weight_hh_l1", "backend.gru.weight_hh_l1"),
    ("gru.bias_ih_l1", "backend.gru.bias_ih_l1"),
    ("gru.bias_hh_l1", "backend.gru.bias_hh_l1"),
    ("gru.weight_ih_l1_reverse", "backend.gru.weight_ih_l1_reverse"),
    ("gru.weight_hh_l1_reverse", "backend.gru.weight_hh_l1_reverse"),
    ("gru.bias_ih_l1_reverse", "backend.gru.bias_ih_l1_reverse"),
    ("gru.bias_hh_l1_reverse", "backend.gru.bias_hh_l1_reverse"),
    ("head.weight", "backend.head.weight"),
    ("head.bias", "backend.head.bias"),
]


# --------------------------------------------------------------------------- #
# BatchNorm folding
# --------------------------------------------------------------------------- #
def fold_batchnorm(model: CwCrnnCtc) -> CwCrnnCtcFolded:
    """Fold every BatchNorm2d into its preceding Conv2d (eval-mode running stats).

    BN in eval mode computes  y = (x - mean)/sqrt(var+eps) * gamma + beta, so
        new_weight_c = conv.weight_c * gamma_c/sqrt(var_c+eps)
        new_bias_c   = (conv.bias_c - mean_c) * gamma_c/sqrt(var_c+eps) + beta_c
    """
    model = model.eval()
    device = next(model.parameters()).device
    folded = CwCrnnCtcFolded().to(device)
    folded.backend.load_state_dict(model.backend.state_dict())
    with torch.no_grad():
        for c_name, bn_name in (("conv1", "bn1"), ("conv2", "bn2"), ("conv3", "bn3")):
            conv = getattr(model, c_name)
            bn = getattr(model, bn_name)
            fconv = getattr(folded, c_name)
            scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
            fconv.weight.copy_(conv.weight * scale.view(-1, 1, 1, 1))
            fconv.bias.copy_((conv.bias - bn.running_mean) * scale + bn.bias)
    return folded.eval()


def verify_fold(model: CwCrnnCtc, folded: CwCrnnCtcFolded, T: int = 200) -> float:
    """Max |folded - unfolded| on a random input; must be < 1e-5.

    Runs the probe on the model's device and disables TF32 (cuDNN/matmul) so
    the check is true mathematical parity: TF32 rounding on Blackwell GPUs can
    otherwise push the difference above 1e-5 for purely numerical reasons.
    """
    model = model.eval()
    folded = folded.eval()
    device = next(model.parameters()).device
    folded = folded.to(device)
    x = torch.randn(2, 1, T, spec.N_FBIN, device=device)

    prev_cudnn = torch.backends.cudnn.allow_tf32
    matmul_backend = getattr(torch.backends.cuda, "matmul", None)
    prev_matmul = matmul_backend.allow_tf32 if matmul_backend is not None else None
    try:
        torch.backends.cudnn.allow_tf32 = False
        if matmul_backend is not None:
            matmul_backend.allow_tf32 = False
        with torch.no_grad():
            a = model(x)
            b = folded(x)
        return float((a - b).abs().max().item())
    finally:
        torch.backends.cudnn.allow_tf32 = prev_cudnn
        if matmul_backend is not None and prev_matmul is not None:
            matmul_backend.allow_tf32 = prev_matmul


# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #
def _tensor_arrays(folded: CwCrnnCtcFolded, dtype: str) -> list[tuple[str, np.ndarray]]:
    sd = folded.state_dict()
    npdt = np.float32 if dtype == "f32" else np.float16
    out = []
    for name, key in TENSOR_ORDER:
        t = sd[key].detach().cpu().float().numpy()
        out.append((name, t.astype(npdt)))
    return out


def export_folded(folded: CwCrnnCtcFolded, path: str, dtype: str = "f32") -> str:
    """Write ``smore_cw_v1.bin`` (little-endian, see FORMAT.md)."""
    if dtype not in ("f32", "f16"):
        raise ValueError("dtype must be 'f32' or 'f16'")
    dt_u32 = DTYPE_F32 if dtype == "f32" else DTYPE_F16
    arrs = _tensor_arrays(folded, dtype)
    vocab = [v.encode("utf-8") for v in spec.VOCAB]

    buf = bytearray()
    buf += MAGIC
    buf += struct.pack(
        "<10I",
        VERSION, dt_u32, spec.SR, spec.N_FFT, spec.HOP,
        spec.F_BIN_START, spec.F_BIN_END, len(spec.VOCAB), HIDDEN, 2,
    )
    buf += struct.pack("<I", len(vocab))
    for vb in vocab:
        buf += struct.pack("<I", len(vb))
        buf += vb
    buf += struct.pack("<I", len(arrs))

    # Compute the exact table size so data offsets are correct.
    entry_sizes = []
    for name, arr in arrs:
        nb = name.encode("utf-8")
        entry_sizes.append(4 + len(nb) + 4 + 4 + 4 * arr.ndim + 8 + 8)
    data_start = len(buf) + sum(entry_sizes)

    off = data_start
    for (name, arr), esz in zip(arrs, entry_sizes):
        nb = name.encode("utf-8")
        shape = list(arr.shape)
        nbytes = int(arr.nbytes)
        buf += struct.pack("<I", len(nb))
        buf += nb
        buf += struct.pack("<I", dt_u32)
        buf += struct.pack("<I", arr.ndim)
        buf += struct.pack("<%dI" % arr.ndim, *shape)
        buf += struct.pack("<Q", off)
        buf += struct.pack("<Q", nbytes)
        off += nbytes

    for _name, arr in arrs:
        buf += arr.tobytes(order="C")

    with open(path, "wb") as f:
        f.write(buf)
    return path


def export_model(model: nn.Module, path: str, dtype: str = "f32") -> CwCrnnCtcFolded:
    """Fold (if necessary) and export.  Returns the folded model."""
    if isinstance(model, CwCrnnCtc):
        folded = fold_batchnorm(model)
    elif isinstance(model, CwCrnnCtcFolded):
        folded = model.eval()
    else:
        raise TypeError("model must be CwCrnnCtc or CwCrnnCtcFolded")
    export_folded(folded, path, dtype)
    return folded


# --------------------------------------------------------------------------- #
# Import (round-trip reader)
# --------------------------------------------------------------------------- #
def load_bin(path: str) -> CwCrnnCtcFolded:
    data = open(path, "rb").read()
    off = 0

    def take(n: int) -> bytes:
        nonlocal off
        b = data[off : off + n]
        off += n
        return b

    magic = take(4)
    if magic != MAGIC:
        raise ValueError(f"bad magic {magic!r}")
    (version, dt_u32, sr, n_fft, hop, fbin_start, fbin_end, vocab_len, hidden, gru_layers) = struct.unpack("<10I", take(40))
    if version != VERSION:
        raise ValueError(f"unsupported version {version}")
    assert (sr, n_fft, hop, fbin_start, fbin_end, vocab_len, hidden, gru_layers) == (
        spec.SR, spec.N_FFT, spec.HOP, spec.F_BIN_START, spec.F_BIN_END,
        len(spec.VOCAB), HIDDEN, 2,
    ), "header constants mismatch"

    (n_vocab,) = struct.unpack("<I", take(4))
    vocab = []
    for _ in range(n_vocab):
        (l,) = struct.unpack("<I", take(4))
        vocab.append(take(l).decode("utf-8"))
    assert vocab == spec.VOCAB, "vocab mismatch"

    (n_tensors,) = struct.unpack("<I", take(4))
    entries = []
    for _ in range(n_tensors):
        (nl,) = struct.unpack("<I", take(4))
        name = take(nl).decode("utf-8")
        (tdtype,) = struct.unpack("<I", take(4))
        (ndim,) = struct.unpack("<I", take(4))
        shape = struct.unpack("<%dI" % ndim, take(4 * ndim))
        (d_off,) = struct.unpack("<Q", take(8))
        (d_nbytes,) = struct.unpack("<Q", take(8))
        entries.append((name, tdtype, shape, d_off, d_nbytes))

    model = CwCrnnCtcFolded()
    key_of = dict(TENSOR_ORDER)
    sd = model.state_dict()
    npdt = np.float32 if dt_u32 == DTYPE_F32 else np.float16
    with torch.no_grad():
        for name, tdtype, shape, d_off, d_nbytes in entries:
            arr = np.frombuffer(data, dtype=npdt, count=int(np.prod(shape)), offset=d_off)
            arr = arr.reshape(shape).astype(np.float32)
            key = key_of[name]
            sd[key].copy_(torch.from_numpy(arr))
    return model.eval()


# --------------------------------------------------------------------------- #
# Deterministic parity fixture
# --------------------------------------------------------------------------- #
def generate_fixture(out_dir: str, seed: int = 1234, dtype: str = "f32") -> dict:
    """Write a deterministic parity fixture for the Rust engine.

    Produces, in ``out_dir``:

      * ``parity_v1.bin``  -- exported (folded) model, f32
      * ``parity_v1.npz``  -- pcm [2s], spectrogram [T,72], log_probs [T',46]
      * ``parity_v1.json`` -- metadata, vocab, greedy text, checksums
    """
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = CwCrnnCtc()
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.uniform_(m.bias, -0.1, 0.1)
    for bn in (model.bn1, model.bn2, model.bn3):
        with torch.no_grad():
            bn.running_mean.uniform_(-0.1, 0.1)
            bn.running_var.uniform_(0.5, 1.5)
            bn.weight.uniform_(0.8, 1.2)
            bn.bias.uniform_(-0.1, 0.1)
    model.eval()
    folded = fold_batchnorm(model)

    rng = np.random.default_rng(seed)
    ref_text = "K1ABC"
    pcm = synth.generate(
        ref_text,
        rng=rng,
        wpm=40.0,
        tone_hz=700.0,
        ratio=3.0,
        rise_ms=5.0,
        difficulty=0.0,
        min_duration_s=2.0,
        qrm_prob=0.0,
        hum_prob=0.0,
        squelch_prob=0.0,
        reverb_prob=0.0,
    )
    n2 = int(round(2.0 * spec.SR))
    if pcm.shape[0] < n2:
        pcm = np.concatenate([pcm, np.zeros(n2 - pcm.shape[0], dtype=np.float32)])
    pcm = pcm[:n2].astype(np.float32)

    spectrogram = spec.compute_spectrogram(pcm)  # [T, 72]
    x = torch.from_numpy(spectrogram).unsqueeze(0).unsqueeze(0)  # [1,1,T,72]
    with torch.no_grad():
        log_probs = folded(x)[0]  # [T', 46]
    log_probs_np = log_probs.numpy().astype(np.float32)
    argmax = log_probs_np.argmax(axis=-1)
    greedy_text = spec.ctc_greedy_decode_text(log_probs_np)

    bin_path = os.path.join(out_dir, "parity_v1.bin")
    npz_path = os.path.join(out_dir, "parity_v1.npz")
    export_folded(folded, bin_path, dtype)
    np.savez(
        npz_path,
        pcm=pcm,
        spectrogram=spectrogram,
        log_probs=log_probs_np,
        argmax_indices=argmax,
    )

    meta = {
        "format": "smore_cw_v1",
        "seed": seed,
        "dtype": dtype,
        "sr": spec.SR,
        "n_fft": spec.N_FFT,
        "hop": spec.HOP,
        "f_bin_start": spec.F_BIN_START,
        "f_bin_end": spec.F_BIN_END,
        "vocab": spec.VOCAB,
        "hidden": HIDDEN,
        "gru_layers": 2,
        "reference_text": ref_text,
        "greedy_text": greedy_text,
        "pcm_shape": list(pcm.shape),
        "spectrogram_shape": list(spectrogram.shape),
        "log_probs_shape": list(log_probs_np.shape),
        "checksums": {
            "pcm_sum": float(pcm.astype(np.float64).sum()),
            "spectrogram_sum": float(spectrogram.astype(np.float64).sum()),
            "log_probs_sum": float(log_probs_np.astype(np.float64).sum()),
            "bin_sha256": hashlib.sha256(open(bin_path, "rb").read()).hexdigest(),
            "npz_sha256": hashlib.sha256(open(npz_path, "rb").read()).hexdigest(),
        },
    }
    json_path = os.path.join(out_dir, "parity_v1.json")
    with open(json_path, "w") as f:
        json.dump(meta, f, indent=2)
    return meta


def _main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Export a CW CRNN model to smore_cw_v1.bin")
    p.add_argument("checkpoint", help="input .pt checkpoint (state_dict or full model)")
    p.add_argument("out", help="output .bin path")
    p.add_argument("--dtype", choices=["f32", "f16"], default="f32")
    p.add_argument("--fixture", metavar="DIR", help="also generate a parity fixture in DIR")
    args = p.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = CwCrnnCtc()
    if isinstance(ckpt, dict) and "model" in ckpt:
        state = ckpt["model"]
    elif isinstance(ckpt, dict):
        state = ckpt
    else:
        state = ckpt.state_dict()
    model.load_state_dict(state)
    folded = export_model(model, args.out, args.dtype)
    print(f"exported {args.out} ({args.dtype})")
    if args.fixture:
        meta = generate_fixture(args.fixture)
        print("fixture ->", meta["greedy_text"])


if __name__ == "__main__":
    _main()
