"""Mechanical3D Aşama 2: differentiable reference-to-source plane sweep.
No data access, pretrained weights or training.
K is expressed in the pixel coordinates of the supplied feature grid.
Extrinsics follow OpenCV world-to-camera X_cam = R @ X_world + t.
Depth hypotheses are positive axial Z in the reference camera, not ray range.
"""
import torch
import torch.nn.functional as F


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def plane_sweep_warp(source, K_ref, R_ref, t_ref, K_src, R_src, t_src,
                     depths, source_support=None, reference_support=None):
    """Return (warped[B,C,D,H,W], valid[B,1,D,H,W]).

    source: [B,C,H,W]; K,R: [B,3,3]; t: [B,3]; depths: [B,D].
    Both grids use H,W and integer pixel centers. K must already match each
    grid (no implicit resize or feature-stride assumption). Optional support
    masks [B,1,H,W] are bool. Only fully supported bilinear samples are valid.
    Positive Z and in-image checks are geometric support, NOT visibility.
    Float32/float64 only; use float32 geometry even in future AMP experiments.
    """
    require(source.ndim == 4, 'Expected source [B,C,H,W]')
    B,C,H,W = source.shape
    require(B>0 and C>0 and H>1 and W>1, 'Invalid feature shape')
    require(depths.ndim == 2 and depths.shape[0] == B and depths.shape[1]>0, 'Expected depths [B,D]')
    require(source.dtype in (torch.float32, torch.float64), 'Use float32 or float64 geometry')
    for name, a, shape in [('K_ref',K_ref,(B,3,3)),('R_ref',R_ref,(B,3,3)),
                           ('t_ref',t_ref,(B,3)),('K_src',K_src,(B,3,3)),
                           ('R_src',R_src,(B,3,3)),('t_src',t_src,(B,3)),
                           ('depths',depths,tuple(depths.shape))]:
        require(tuple(a.shape)==shape and a.device==source.device and a.dtype==source.dtype, 'Invalid '+name)
    for mask in (source_support,reference_support):
        if mask is not None:
            require(mask.shape==(B,1,H,W) and mask.dtype==torch.bool and mask.device==source.device, 'Invalid support mask')
    require(torch.isfinite(depths).all().item() and (depths>0).all().item(), 'Invalid depth hypotheses')
    D = depths.shape[1]
    with torch.autocast(device_type=source.device.type, enabled=False):
        y,x = torch.meshgrid(torch.arange(H,device=source.device,dtype=source.dtype),
                             torch.arange(W,device=source.device,dtype=source.dtype), indexing='ij')
        pix = torch.stack((x,y,torch.ones_like(x))).reshape(1,3,H*W).expand(B,-1,-1)
        rays = torch.linalg.solve(K_ref,pix)
        # Normalize to axial depth even for general homogeneous pinhole K.
        rays = rays / rays[:,2:3,:]
        relative_R = R_src @ R_ref.transpose(1,2)
        relative_t = t_src - (relative_R @ t_ref.unsqueeze(-1)).squeeze(-1)
        src_xyz = (relative_R @ rays)[:,None,:,:] * depths[:,:,None,None] + relative_t[:,None,:,None]
        projected = K_src[:,None,:,:] @ src_xyz
        z = src_xyz[:,:,2,:]
        denom = projected[:,:,2,:]
        finite = torch.isfinite(projected).all(dim=2) & torch.isfinite(z)
        front = finite & (z>1e-8) & (denom.abs()>1e-8)
        safe_denom = torch.where(front,denom,torch.ones_like(denom))
        u = projected[:,:,0,:]/safe_denom
        v = projected[:,:,1,:]/safe_denom
        # Small tolerance for floating-point error at exact pixel boundaries.
        tol = 1e-4 if source.dtype==torch.float32 else 1e-9
        valid = front & torch.isfinite(u) & torch.isfinite(v) & (u>=-tol) & (u<=W-1+tol) & (v>=-tol) & (v<=H-1+tol)
        if reference_support is not None:
            valid = valid & reference_support.reshape(B,1,H*W)
        u = torch.where(valid,u.clamp(0,W-1),torch.zeros_like(u))
        v = torch.where(valid,v.clamp(0,H-1),torch.zeros_like(v))
        # align_corners=False: normalized coordinate of integer pixel center.
        grid = torch.stack((2*(u+.5)/W-1,2*(v+.5)/H-1),dim=-1).reshape(B,D*H,W,2)
        warped = F.grid_sample(source,grid,mode='bilinear',padding_mode='zeros',align_corners=False).reshape(B,C,D,H,W)
        valid = valid.reshape(B,1,D,H,W)
        if source_support is not None:
            support = F.grid_sample(source_support.to(source.dtype),grid,mode='bilinear',padding_mode='zeros',align_corners=False).reshape(B,1,D,H,W)
            valid = valid & (support >= 1-1e-6)
        warped = torch.where(valid,warped,torch.zeros_like(warped))
    return warped,valid



def resize_intrinsics(K, input_hw, output_hw):
    """Pixel-center affine for a half-pixel resize or nonoverlapping pooling.

    Shapes are (height, width). Not a general CNN stride transform: derive
    the affine for the actual convolution/padding geometry separately.
    """
    require(K.shape[-2:] == (3, 3) and K.is_floating_point(), 'Expected floating K [...,3,3]')
    h, w = input_hw
    oh, ow = output_hw
    require(min(h,w,oh,ow)>0, 'Invalid grid size')
    sx, sy = ow/w, oh/h
    A = K.new_tensor([[sx,0,(sx-1)/2],[0,sy,(sy-1)/2],[0,0,1]])
    return A @ K
