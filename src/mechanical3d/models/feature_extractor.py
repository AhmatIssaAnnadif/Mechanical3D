"""Shared, randomly initialized multiscale CNN for MechanicalMVS V1.

All views use exactly the same weights. Nonoverlapping 2x2 pooling defines
half-pixel-centered grids; odd stride-one convolutions preserve those centers.
Only image_support (not object masks or depth targets) enters this module.
Support describes complete pooling cells, not the CNN receptive field or
visibility. Context may span padded boundaries; unsupported outputs are zero.
"""
from dataclasses import dataclass
import torch
from torch import nn
import torch.nn.functional as F
from mechanical3d.geometry.plane_sweep import resize_intrinsics


@dataclass(frozen=True)
class FeatureLevel:
    features: torch.Tensor  # [B,V,C,H,W]
    support: torch.Tensor   # [B,V,1,H,W], bool
    intrinsics: torch.Tensor  # [B,V,3,3], float32


class ConvBlock(nn.Sequential):
    def __init__(self, cin, cout, kernel=3):
        super().__init__(nn.Conv2d(cin, cout, kernel, padding=kernel//2, bias=False),
                         nn.GroupNorm(4, cout), nn.SiLU())


class MultiScaleFeatureExtractor(nn.Module):
    """Return half (16), quarter (24), eighth (32), and fused quarter (16).

    Input images float32 [B,V,3,H,W], support bool [B,V,1,H,W], K float32
    [B,V,3,3]. H and W must be multiples of eight. No fixed number of views.
    Features may be autocast; camera intrinsics always remain float32.
    No pretrained weights. No fixed foreground gating.
    """
    output_channels = 16

    def __init__(self):
        super().__init__()
        self.half_stage = nn.Sequential(ConvBlock(3,16), ConvBlock(16,16))
        self.quarter_stage = nn.Sequential(ConvBlock(16,24), ConvBlock(24,24))
        self.eighth_stage = nn.Sequential(ConvBlock(24,32), ConvBlock(32,32))
        self.fusion = nn.Sequential(ConvBlock(16+24+32,24,1), ConvBlock(24,16))
        # PyTorch Conv2d default random initialization, GroupNorm affine defaults.

    @staticmethod
    def _pool(x, mask):
        # Masks are strict for the 2x2 grid cell, not the whole receptive field.
        m = F.avg_pool2d(mask.float(),2,2) == 1
        return F.avg_pool2d(x,2,2), m

    def forward(self, images, image_support, intrinsics):
        if images.ndim != 5:
            raise ValueError('images must be [B,V,3,H,W]')
        B,V,C,H,W = images.shape
        if min(B,V,H,W)<=0 or C!=3 or H%8 or W%8 or images.dtype!=torch.float32:
            raise ValueError('Expected float32 RGB and positive H,W multiples of 8')
        if (image_support.shape != (B,V,1,H,W) or image_support.dtype!=torch.bool
                or image_support.device!=images.device):
            raise ValueError('Invalid image_support')
        if (intrinsics.shape != (B,V,3,3) or intrinsics.dtype!=torch.float32
                or intrinsics.device!=images.device):
            raise ValueError('Invalid intrinsics')
        m = image_support.reshape(B*V,1,H,W)
        x = images.reshape(B*V,3,H,W).masked_fill(~m,0)
        x,mh = self._pool(x,m)
        h = self.half_stage(x.masked_fill(~mh,0)).masked_fill(~mh,0)
        x,mq = self._pool(h,mh)
        q = self.quarter_stage(x.masked_fill(~mq,0)).masked_fill(~mq,0)
        x,me = self._pool(q,mq)
        e = self.eighth_stage(x.masked_fill(~me,0)).masked_fill(~me,0)
        # Aligned cell centers: half -> quarter average pooling; eighth ->
        # quarter half-pixel bilinear interpolation. Zeroed coarse context is
        # allowed near padding; the fused support remains the quarter mask.
        coarse = F.interpolate(e,size=q.shape[-2:],mode='bilinear',align_corners=False)
        fused = self.fusion(torch.cat((F.avg_pool2d(h,2,2),q,coarse),dim=1).masked_fill(~mq,0)).masked_fill(~mq,0)
        def level(feat, mask):
            _,ch,hh,ww = feat.shape
            with torch.autocast(device_type=images.device.type,enabled=False):
                K = resize_intrinsics(intrinsics,(H,W),(hh,ww))
            return FeatureLevel(feat.reshape(B,V,ch,hh,ww),mask.reshape(B,V,1,hh,ww),K)
        return {'half':level(h,mh), 'quarter':level(q,mq),
                'eighth':level(e,me), 'fused':level(fused,mq)}
