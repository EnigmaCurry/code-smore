"""CRNN-CTC model for CW (Morse) decoding.

Two variants share the exact same backend:

* ``CwCrnnCtc``        -- training-time model with BatchNorm2d after each conv.
* ``CwCrnnCtcFolded``  -- inference-time model with BatchNorm folded into the
                          preceding conv (this is what the exporter writes).

Numerical contract (must match the Rust engine to < 1e-4):

  input              : [B, 1, T, 72] float32  (72 spectrogram bins from spec.py)
  conv1 (1->24)      : Conv2d(k=3, s=(2,2), p=1)  time T -> (T+1)//2, freq 72->36
  conv2 (24->48)     : Conv2d(k=3, s=(1,2), p=1)  time unchanged, freq 36->18
  conv3 (48->64)     : Conv2d(k=3, s=(1,2), p=1)  time unchanged, freq 18->9
  each conv is followed by BatchNorm2d + SiLU (SiLU == swish == x*sigmoid(x)).

  flatten order      : [B, C, T', F] -> permute(0, 2, 1, 3) -> reshape(B, T', C*F)
                       i.e. channels-major per frequency bin: index = c*F + f.
  projection         : Linear(576, 128) + LayerNorm(128, eps=1e-5) + SiLU
  recurrent          : nn.GRU(128, 96, num_layers=2, batch_first=True,
                       bidirectional=True, dropout=0.1)  ->  [B, T', 192]
  head               : Linear(192, 46) -> log_softmax(dim=-1)
"""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

N_CLASSES = 46
HIDDEN = 96
FC_DIM = 64 * 9  # 576


class _Backend(nn.Module):
    """Shared Linear + LayerNorm + BiGRU + head."""

    def __init__(self, n_classes: int = N_CLASSES, hidden: int = HIDDEN):
        super().__init__()
        self.fc = nn.Linear(FC_DIM, 128)
        self.ln = nn.LayerNorm(128, eps=1e-5)
        self.gru = nn.GRU(
            128,
            hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.1,
        )
        self.head = nn.Linear(2 * hidden, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T', 576]
        x = F.silu(self.ln(self.fc(x)))          # [B, T', 128]
        x, _ = self.gru(x)                        # [B, T', 192]
        x = self.head(x)                          # [B, T', 46]
        return F.log_softmax(x, dim=-1)


class CwCrnnCtc(nn.Module):
    """Training model: Conv2d + BatchNorm2d + SiLU front-end."""

    def __init__(self, n_classes: int = N_CLASSES):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 24, kernel_size=3, stride=(2, 2), padding=1)
        self.bn1 = nn.BatchNorm2d(24)
        self.conv2 = nn.Conv2d(24, 48, kernel_size=3, stride=(1, 2), padding=1)
        self.bn2 = nn.BatchNorm2d(48)
        self.conv3 = nn.Conv2d(48, 64, kernel_size=3, stride=(1, 2), padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.backend = _Backend(n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 1, T, 72]
        x = F.silu(self.bn1(self.conv1(x)))      # [B, 24, T', 36]
        x = F.silu(self.bn2(self.conv2(x)))      # [B, 48, T', 18]
        x = F.silu(self.bn3(self.conv3(x)))      # [B, 64, T', 9]
        B, C, T, F_ = x.shape
        x = x.permute(0, 2, 1, 3).reshape(B, T, C * F_)  # [B, T', 576]
        return self.backend(x)

    @staticmethod
    def out_len(T: int) -> int:
        return (T + 1) // 2


class CwCrnnCtcFolded(nn.Module):
    """Inference model: BatchNorm folded into the conv weights (no BN layers)."""

    def __init__(self, n_classes: int = N_CLASSES):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 24, kernel_size=3, stride=(2, 2), padding=1)
        self.conv2 = nn.Conv2d(24, 48, kernel_size=3, stride=(1, 2), padding=1)
        self.conv3 = nn.Conv2d(48, 64, kernel_size=3, stride=(1, 2), padding=1)
        self.backend = _Backend(n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.conv1(x))                 # [B, 24, T', 36]
        x = F.silu(self.conv2(x))                 # [B, 48, T', 18]
        x = F.silu(self.conv3(x))                 # [B, 64, T', 9]
        B, C, T, F_ = x.shape
        x = x.permute(0, 2, 1, 3).reshape(B, T, C * F_)  # [B, T', 576]
        return self.backend(x)

    @staticmethod
    def out_len(T: int) -> int:
        return (T + 1) // 2


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
