"""Masked reference-to-source squared feature differences, FP32 accumulation.
The final channel is geometric support fraction, not visibility/confidence.
Unsupported hypotheses have zero costs and zero support; downstream must use
valid explicitly (never treat zero cost alone as evidence of a match).
"""
from dataclasses import dataclass
import torch
from torch import nn
from mechanical3d.geometry.plane_sweep import plane_sweep_warp, require
from mechanical3d.models.feature_extractor import FeatureLevel


@dataclass(frozen=True)
class CostVolume:
    volume: torch.Tensor  # [B,C+1,D,H,W], float32
    valid: torch.Tensor   # [B,1,D,H,W], bool
    source_count: torch.Tensor  # [B,1,D,H,W], int32


class MaskedCostVolume(nn.Module):
    """Input fused FeatureLevel, world-to-camera rotations/translations, axial Z.
    Views: reference at index 0; one or more sources. No learned parameters.
    Reference support and bilinear source support enforced by plane sweep.
    All accumulation and warping are FP32 even under autocast.
    """
    def forward(self, level: FeatureLevel, rotations, translations, depths):
        f, m, K = level.features, level.support, level.intrinsics
        require(f.ndim == 5, 'Expected features [B,V,C,H,W]')
        B,V,C,H,W = f.shape
        require(B>0 and V>=2 and C>0 and H>1 and W>1, 'Invalid feature dimensions')
        require(f.dtype in (torch.float32,torch.float16,torch.bfloat16), 'Expected floating features')
        require(m.shape==(B,V,1,H,W) and m.dtype==torch.bool and m.device==f.device, 'Invalid support')
        require(depths.ndim==2 and depths.shape[0]==B and depths.shape[1]>0, 'Invalid depth shape')
        D=depths.shape[1]
        for a,shape in ((K,(B,V,3,3)),(rotations,(B,V,3,3)),(translations,(B,V,3)),(depths,(B,D))):
            require(a.shape==shape and a.dtype==torch.float32 and a.device==f.device,'Invalid camera/depth tensor')
            require(torch.isfinite(a).all().item(),'Nonfinite camera/depth tensor')
        require((depths>0).all().item() and (depths[:,1:]>depths[:,:-1]).all().item(),'Depths must be positive and strictly ascending')
        with torch.autocast(device_type=f.device.type,enabled=False):
            f=f.float()
            require(torch.isfinite(f).all().item(),'Nonfinite features')
            ref=f[:,0].unsqueeze(2)
            total=f.new_zeros((B,C,D,H,W))
            count=torch.zeros((B,1,D,H,W),device=f.device,dtype=torch.int32)
            for j in range(1,V):
                warped, valid=plane_sweep_warp(f[:,j],K[:,0],rotations[:,0],translations[:,0],K[:,j],rotations[:,j],translations[:,j],depths,m[:,j],m[:,0])
                # Mask before squaring, so invalid projections contribute no
                # gradient to reference or source features.
                delta=torch.where(valid,warped-ref,0.0)
                total=total+delta.square()
                count=count+valid.to(torch.int32)
            mean=total/count.clamp_min(1).float()
            return CostVolume(torch.cat((mean,count.float()/(V-1)),dim=1),count>0,count)
