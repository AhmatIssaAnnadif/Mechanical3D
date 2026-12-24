"""Uncalibrated distribution and geometric support diagnostics (FP32).
No scalar confidence or error in physical units is inferred. Invalid pixels
have zero placeholders and must be interpreted using the returned valid mask.
"""
from dataclasses import dataclass
import torch
from torch import nn
from mechanical3d.models.depth_decoder import DecodedDepth

@dataclass(frozen=True)
class DepthUncertainty:
    normalized_entropy: torch.Tensor  # H(p)/log(number of supported planes); singleton = 0
    peak_probability: torch.Tensor
    relative_depth_std: torch.Tensor  # std(Z)/E[Z], NOT std around harmonic prediction
    expected_source_fraction: torch.Tensor  # E[source_count]/number of source images
    supported_hypothesis_fraction: torch.Tensor
    supported_hypothesis_count: torch.Tensor
    singleton: torch.Tensor
    valid: torch.Tensor

class UncertaintyEstimator(nn.Module):
    """Parameter-free differentiable diagnostics; number of sources is explicit."""
    def forward(self, decoded: DecodedDepth, depth_values: torch.Tensor, num_sources: int):
        p,m,c=decoded.probability,decoded.hypothesis_valid,decoded.source_count
        if type(num_sources) is not int or num_sources<1:
            raise ValueError('num_sources must be a positive integer')
        if p.ndim!=5 or p.shape[1]!=1 or min(p.shape)<1 or not p.is_floating_point():
            raise ValueError('Expected floating [B,1,D,H,W] probabilities')
        if m.shape!=p.shape or m.dtype!=torch.bool or m.device!=p.device:
            raise ValueError('Invalid hypothesis mask')
        if c.shape!=p.shape or c.dtype!=torch.int32 or c.device!=p.device:
            raise ValueError('Invalid source counts')
        if (c<0).any().item() or (c>num_sources).any().item() or not torch.equal(c>0,m):
            raise ValueError('Inconsistent source counts')
        valid=m.any(2)
        if decoded.valid.dtype!=torch.bool or not torch.equal(decoded.valid,valid):
            raise ValueError('Inconsistent pixel validity')
        if depth_values.shape!=(p.shape[0],p.shape[2]) or not depth_values.is_floating_point() or depth_values.device!=p.device:
            raise ValueError('Expected [B,D] floating depth values')
        with torch.autocast(device_type=p.device.type,enabled=False):
            p=p.float(); d=depth_values.float()
            if not torch.isfinite(d).all().item() or (d<=0).any().item() or (d[:,1:]<=d[:,:-1]).any().item():
                raise ValueError('Expected positive finite ascending depths')
            if not torch.isfinite(p).all().item() or (p<0).any().item() or (p[~m]!=0).any().item():
                raise ValueError('Invalid probabilities')
            if not torch.allclose(p.sum(2),valid.float(),atol=2e-6,rtol=0):
                raise ValueError('Probabilities not normalized')
            # Remove invalid cells from the differentiable path, too.
            p=p.masked_fill(~m,0)
            n=m.sum(2); singleton=n==1
            entropy=-(p*p.clamp_min(torch.finfo(p.dtype).tiny).log()).sum(2)
            entropy=(entropy/n.clamp_min(2).float().log()).clamp(0,1).masked_fill(n<2,0)
            peak=p.amax(2).clamp(0,1)
            # Scale by far to avoid squaring raw camera-unit depths.
            z=(d/d[:,-1:])[:,None,:,None,None]
            mean=(p*z).sum(2)
            safe_mean=torch.where(valid,mean,torch.ones_like(mean))
            if (safe_mean<=0).any().item(): raise ValueError('Mean depth not representable')
            # Centered variance, not E[Z^2]-E[Z]^2. Guard sqrt at zero.
            variance=(p*(z-mean.unsqueeze(2)).square()).sum(2)
            positive=variance>0
            std=torch.where(positive,torch.where(positive,variance,torch.ones_like(variance)).sqrt(),torch.zeros_like(variance))
            relative=(std/safe_mean).masked_fill(~valid | singleton,0)
            expected=(p*(c.float()/num_sources)).sum(2).clamp(0,1)
            fraction=n.float()/p.shape[2]
            if not torch.isfinite(relative).all().item(): raise ValueError('Nonfinite depth dispersion')
        return DepthUncertainty(entropy,peak,relative,expected,fraction,n,singleton,valid)
