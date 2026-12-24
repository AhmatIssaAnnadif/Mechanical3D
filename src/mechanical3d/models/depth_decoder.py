"""Masked probability and inverse-depth regression at the native volume grid.

Larger logits mean more plausible hypotheses. Unsupported pixels are zero
placeholders, never depth estimates. Probabilities are not calibrated confidence.
"""
from dataclasses import dataclass
import torch
from torch import nn
from mechanical3d.models.cost_regularizer import RegularizedVolume


@dataclass(frozen=True)
class DecodedDepth:
    depth: torch.Tensor  # [B,1,H,W], axial Z, camera units
    inverse_depth: torch.Tensor  # [B,1,H,W]
    probability: torch.Tensor  # [B,1,D,H,W], zero on invalid hypotheses
    valid: torch.Tensor  # [B,1,H,W], at least one supported hypothesis
    hypothesis_valid: torch.Tensor  # [B,1,D,H,W]
    source_count: torch.Tensor  # [B,1,D,H,W], unchanged


class DepthDecoder(nn.Module):
    """Parameter-free, FP32 masked softmax and reciprocal mean inverse Z."""
    def forward(self, volume: RegularizedVolume, depth_values: torch.Tensor):
        x, m, count = volume.logits, volume.valid, volume.source_count
        if x.ndim != 5 or x.shape[1] != 1 or min(x.shape) < 1 or not x.is_floating_point():
            raise ValueError('Expected floating [B,1,D,H,W] logits')
        if m.shape != x.shape or m.dtype != torch.bool or m.device != x.device:
            raise ValueError('Invalid hypothesis mask')
        if count.shape != x.shape or count.dtype != torch.int32 or count.device != x.device:
            raise ValueError('Invalid source counts')
        if (count < 0).any().item() or not torch.equal(m, count > 0):
            raise ValueError('Inconsistent counts and support')
        if depth_values.shape != (x.shape[0], x.shape[2]) or not depth_values.is_floating_point() or depth_values.device != x.device:
            raise ValueError('Expected [B,D] floating depth hypotheses on logits device')
        with torch.autocast(device_type=x.device.type, enabled=False):
            d = depth_values.float()
            if not torch.isfinite(d).all().item() or (d <= 0).any().item() or (d[:,1:] <= d[:,:-1]).any().item():
                raise ValueError('Depths must be finite, positive and strictly ascending in FP32')
            inv = d.reciprocal()
            if not torch.isfinite(inv).all().item() or (inv <= 0).any().item():
                raise ValueError('Inverse depths not representable in FP32')
            x = x.float().masked_fill(~m, 0)
            if not torch.isfinite(x).all().item():
                raise ValueError('Nonfinite supported logits')
            valid = m.any(dim=2)
            # All-invalid columns use a harmless finite softmax input, then zero.
            scores = x.masked_fill(~m, -torch.inf)
            scores = torch.where(valid.unsqueeze(2), scores, torch.zeros_like(scores))
            p = torch.softmax(scores, dim=2).masked_fill(~m, 0)
            q = (p * inv[:,None,:,None,None]).sum(dim=2)
            safe_q = torch.where(valid, q, torch.ones_like(q))
            z = safe_q.reciprocal().masked_fill(~valid, 0)
            if not torch.isfinite(z).all().item() or (z[valid] <= 0).any().item():
                raise ValueError('Decoded depth not representable in FP32')
        return DecodedDepth(z, q, p, valid, m, count)
