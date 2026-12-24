"""MechanicalMVS V1: randomly initialized, explicit input-only interface.
Native prediction is at quarter resolution. Full-grid outputs replicate each
native cell (no invented subcell detail or interpolation across invalid cells).
Geometric support is not visibility or calibrated confidence.
"""
from dataclasses import dataclass
import torch
from torch import nn
from mechanical3d.models.feature_extractor import MultiScaleFeatureExtractor
from mechanical3d.models.cost_volume import MaskedCostVolume
from mechanical3d.models.cost_regularizer import CostRegularizer3D
from mechanical3d.models.depth_decoder import DepthDecoder, DecodedDepth
from mechanical3d.models.uncertainty import UncertaintyEstimator, DepthUncertainty

@dataclass(frozen=True)
class MVSOutput:
    depth: torch.Tensor  # [B,1,H,W] axial Z, camera units, invalid zero
    inverse_depth: torch.Tensor
    valid: torch.Tensor
    native: DecodedDepth  # probabilities and hypothesis masks at H/4,W/4
    uncertainty_native: DepthUncertainty
    uncertainty: DepthUncertainty  # replicated diagnostic maps, not calibrated


def lift_native(native: DecodedDepth, uncertainty: DepthUncertainty,
                reference_support: torch.Tensor):
    """Replicate aligned 4x4 cells; intersect with full-grid image support."""
    B,C,H,W=native.depth.shape
    if C!=1 or reference_support.shape!=(B,1,H*4,W*4) or reference_support.dtype!=torch.bool or reference_support.device!=native.depth.device:
        raise ValueError('Expected aligned bool reference_support [B,1,4h,4w]')
    if not torch.equal(native.valid,uncertainty.valid):
        raise ValueError('Native validity mismatch')
    def expand(x): return x.repeat_interleave(4,-2).repeat_interleave(4,-1)
    valid=expand(native.valid)&reference_support
    def lift(x): return expand(x).masked_fill(~valid,0)
    u=DepthUncertainty(lift(uncertainty.normalized_entropy),lift(uncertainty.peak_probability),
        lift(uncertainty.relative_depth_std),lift(uncertainty.expected_source_fraction),
        lift(uncertainty.supported_hypothesis_fraction),lift(uncertainty.supported_hypothesis_count),
        expand(uncertainty.singleton)&valid,valid)
    return MVSOutput(lift(native.depth),lift(native.inverse_depth),valid,native,uncertainty,u)

class MechanicalMVS(nn.Module):
    """Six validated components. Reference view index 0. No target/foreground input.
    Camera poses world-to-camera, intrinsics and depth_values FP32, axial Z.
    Caller may use autocast, but parameters should remain FP32.
    """
    def __init__(self):
        super().__init__()
        self.cnn=MultiScaleFeatureExtractor()
        self.cost_volume=MaskedCostVolume()
        self.regularizer=CostRegularizer3D(self.cnn.output_channels+1)
        self.decoder=DepthDecoder()
        self.uncertainty_estimator=UncertaintyEstimator()

    def forward(self, images, intrinsics, rotations, translations, depth_values, image_support):
        if images.ndim!=5 or images.shape[1]<2 or min(images.shape[-2:])<8:
            raise ValueError('Expected [B,V,3,H,W], V>=2, H,W>=8')
        level=self.cnn(images,image_support,intrinsics)['fused']
        cost=self.cost_volume(level,rotations,translations,depth_values)
        native=self.decoder(self.regularizer(cost),depth_values)
        u=self.uncertainty_estimator(native,depth_values,images.shape[1]-1)
        return lift_native(native,u,image_support[:,0])
