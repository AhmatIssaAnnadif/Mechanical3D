"""Lightweight support-aware 3D regularizer, randomly initialized.

Scores are logits (larger means more plausible *after training*), not costs.
Invalid logits are finite zeros for safe arithmetic, never valid candidates.
The decoder MUST consume valid explicitly. No visibility or confidence claim.
GroupNorm includes zero-filled spatial cells; it is not masked normalization.
"""
from dataclasses import dataclass
import torch
from torch import nn
from mechanical3d.models.cost_volume import CostVolume


@dataclass(frozen=True)
class RegularizedVolume:
    logits: torch.Tensor  # [B,1,D,H,W], float32
    valid: torch.Tensor   # [B,1,D,H,W], bool, unchanged
    source_count: torch.Tensor  # [B,1,D,H,W], int32, unchanged


class MaskedConv3d(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv = nn.Conv3d(cin, cout, 3, padding=1, bias=False)
        self.norm = nn.GroupNorm(4, cout)
        self.act = nn.SiLU()

    def forward(self, x, valid):
        x = self.conv(x.masked_fill(~valid, 0))
        x = self.norm(x.masked_fill(~valid, 0))
        return self.act(x).masked_fill(~valid, 0)


class CostRegularizer3D(nn.Module):
    """17 -> 8 -> 8 -> 8 -> 1; no depth/spatial downsampling.

    Mask every stage so unsupported cells cannot inject learned activations.
    The support fraction is an input feature, not a learned confidence.
    """
    def __init__(self, input_channels=17):
        super().__init__()
        if input_channels < 2:
            raise ValueError('Expected costs plus support channel')
        self.input_channels = input_channels
        self.stem = MaskedConv3d(input_channels, 8)
        self.context1 = MaskedConv3d(8, 8)
        self.context2 = MaskedConv3d(8, 8)
        self.head = nn.Conv3d(8, 1, 1)

    def forward(self, cost: CostVolume):
        x, m, count = cost.volume, cost.valid, cost.source_count
        if x.ndim != 5 or x.shape[1] != self.input_channels or min(x.shape) < 1 or x.dtype != torch.float32:
            raise ValueError('Expected float32 [B,C,D,H,W] cost volume')
        shape = (x.shape[0], 1, *x.shape[2:])
        if m.shape != shape or m.dtype != torch.bool or m.device != x.device:
            raise ValueError('Invalid support mask')
        if count.shape != shape or count.dtype != torch.int32 or count.device != x.device:
            raise ValueError('Invalid source count')
        if (count < 0).any().item() or not torch.equal(m, count > 0):
            raise ValueError('Inconsistent source count and mask')
        x = x.masked_fill(~m, 0)
        if not torch.isfinite(x).all().item():
            raise ValueError('Nonfinite supported costs')
        x = self.stem(x, m)
        x = (x + self.context1(x, m)).masked_fill(~m, 0)
        x = (x + self.context2(x, m)).masked_fill(~m, 0)
        logits = self.head(x).float().masked_fill(~m, 0)
        return RegularizedVolume(logits, m, count)
