"""V1 training objectives, axial depth, world-to-camera poses.
No dataset access. Pseudo-targets are used only by supervised_depth_loss.
All reductions and camera geometry are FP32, even under autocast.
"""
from dataclasses import dataclass
import math
import torch
import torch.nn.functional as F
from mechanical3d.geometry.plane_sweep import resize_intrinsics

KEYS = ('images','intrinsics','rotations','translations','depth_values','image_support')

@dataclass(frozen=True)
class LossTerm:
    value: torch.Tensor
    numerator: torch.Tensor
    denominator: torch.Tensor
    count: torch.Tensor


def reduce_term(value, weight):
    numerator = (value * weight).sum()
    denominator = weight.sum()
    # Preserve the correct mean even when 0 < sum(weights) < 1.
    safe = torch.where(denominator > 0, denominator, torch.ones_like(denominator))
    return LossTerm(numerator / safe, numerator, denominator, (weight > 0).sum())


def robust(x, beta):
    return F.smooth_l1_loss(x, torch.zeros_like(x), beta=beta, reduction='none')


def supervised_depth_loss(depth, pred_valid, target, supervision_weight, beta=.1):
    """Weighted relative Smooth L1, on full-grid predicted and supervised pixels."""
    if depth.shape != target.shape or depth.shape != pred_valid.shape or depth.shape != supervision_weight.shape or pred_valid.dtype != torch.bool:
        raise ValueError('Incompatible supervision shapes/mask')
    with torch.autocast(device_type=depth.device.type, enabled=False):
        z, y, w = depth.float(), target.detach().float(), supervision_weight.detach().float()
        if not torch.isfinite(w).all() or (w < 0).any() or (w > 1).any():
            raise ValueError('Invalid supervision weights')
        if not torch.isfinite(y[w>0]).all() or (y[w>0]<=0).any():
            raise ValueError('Positive weight requires finite positive target')
        if not torch.isfinite(z[pred_valid]).all() or (z[pred_valid]<=0).any():
            raise ValueError('Invalid predicted depth')
        m = pred_valid & (w > 0)
        yy = torch.where(m, y, torch.ones_like(y))
        zz = torch.where(m, z, torch.ones_like(z))
        return reduce_term(robust((zz-yy)/yy, beta), w.masked_fill(~m,0))


def smoothness_loss(inverse_depth, valid, rgb, alpha=10.):
    """Native-grid, mean-normalized inverse depth; RGB edges downweight neighbors."""
    if inverse_depth.shape != valid.shape or valid.dtype != torch.bool or rgb.shape != (valid.shape[0],3,*valid.shape[-2:]):
        raise ValueError('Invalid smoothness inputs')
    with torch.autocast(device_type=inverse_depth.device.type,enabled=False):
        q = inverse_depth.float().masked_fill(~valid,0)
        if not torch.isfinite(q).all() or (q[valid]<=0).any(): raise ValueError('Invalid inverse depth')
        mean = q.sum((2,3),keepdim=True)/valid.sum((2,3),keepdim=True).clamp_min(1)
        q = q/torch.where(mean>0,mean,torch.ones_like(mean))
        rgb = rgb.detach().float()
        dx=(q[...,1:]-q[...,:-1]).abs(); dy=(q[...,1:,:]-q[...,:-1,:]).abs()
        mx=valid[...,1:] & valid[...,:-1]; my=valid[...,1:,:] & valid[...,:-1,:]
        wx=torch.exp(-alpha*(rgb[...,1:]-rgb[...,:-1]).abs().mean(1,keepdim=True))
        wy=torch.exp(-alpha*(rgb[...,1:,:]-rgb[...,:-1,:]).abs().mean(1,keepdim=True))
        # Normalize by valid edge count, not edge weights, so image edges reduce penalty.
        num=(dx*wx*mx).sum()+(dy*wy*my).sum(); count=mx.sum()+my.sum()
        return LossTerm(num/count.clamp_min(1),num,count.float(),count)


def consistency_pair(z_ref,m_ref,z_src,m_src,K_ref,R_ref,t_ref,K_src,R_src,t_src,beta=.1):
    """Reference -> source axial Z log residual; fully supported bilinear footprint.
    Both depth maps receive gradients. No occlusion/visibility oracle or residual gate.
    """
    B,C,H,W=z_ref.shape
    if C!=1 or z_src.shape!=z_ref.shape or m_ref.shape!=z_ref.shape or m_src.shape!=z_src.shape or m_ref.dtype!=torch.bool or m_src.dtype!=torch.bool or min(H,W)<2:
        raise ValueError('Invalid consistency shapes')
    with torch.autocast(device_type=z_ref.device.type, enabled=False):
        zr,zs=z_ref.float(),z_src.float()
        for z,m in ((zr,m_ref),(zs,m_src)):
            if not torch.isfinite(z[m]).all() or (z[m]<=0).any(): raise ValueError('Invalid depth')
        Kr,Rr,tr,Ks,Rs,ts=[x.detach().float() for x in (K_ref,R_ref,t_ref,K_src,R_src,t_src)]
        y,x=torch.meshgrid(torch.arange(H,device=zr.device,dtype=torch.float32),torch.arange(W,device=zr.device,dtype=torch.float32),indexing='ij')
        pix=torch.stack((x,y,torch.ones_like(x))).reshape(1,3,-1).expand(B,-1,-1)
        ray=torch.linalg.solve(Kr,pix); ray=ray/ray[:,2:3]
        rel=Rs@Rr.transpose(-1,-2); shift=ts-(rel@tr.unsqueeze(-1)).squeeze(-1)
        xyz=(rel@ray)*zr.masked_fill(~m_ref,0).reshape(B,1,-1)+shift.unsqueeze(-1)
        p=Ks@xyz; z=xyz[:,2]; den=p[:,2]
        front=(z>1e-8)&(den.abs()>1e-8)&torch.isfinite(p).all(1)
        den=torch.where(front,den,torch.ones_like(den)); u=p[:,0]/den; v=p[:,1]/den
        inside=front&m_ref.reshape(B,-1)&(u>=-1e-4)&(u<=W-1+1e-4)&(v>=-1e-4)&(v<=H-1+1e-4)
        u=torch.where(inside,u.clamp(0,W-1),torch.zeros_like(u)); v=torch.where(inside,v.clamp(0,H-1),torch.zeros_like(v))
        grid=torch.stack((2*(u+.5)/W-1,2*(v+.5)/H-1),-1).reshape(B,H,W,2)
        sampled=F.grid_sample(zs.masked_fill(~m_src,0),grid,align_corners=False,mode='bilinear',padding_mode='zeros')
        coverage=F.grid_sample(m_src.float(),grid,align_corners=False,mode='bilinear',padding_mode='zeros')
        good=inside.reshape(B,1,H,W)&(coverage>=1-1e-6)&(sampled>0)
        a=torch.where(good,z.reshape(B,1,H,W),torch.ones_like(sampled)); b=torch.where(good,sampled,torch.ones_like(sampled))
        return reduce_term(robust(a.log()-b.log(),beta),good.float())


@torch.no_grad()
def source_depth_values(inputs, index):
    """Input-only conservative axial bounds from reference frustum corners.
    If the frustum crosses a source camera plane, use a finite positive floor
    (5% of reference near). Not a full source-scene range or visibility guarantee.
    No target or predicted depth is used to select these ranges.
    """
    K,R,t,d=(inputs[k].float() for k in ('intrinsics','rotations','translations','depth_values'))
    B,D=d.shape; H,W=inputs['images'].shape[-2:]
    with torch.autocast(device_type=d.device.type,enabled=False):
        corners=d.new_tensor([[0,W-1,0,W-1],[0,0,H-1,H-1],[1,1,1,1]]).expand(B,-1,-1)
        rays=torch.linalg.solve(K[:,0],corners); rays=rays/rays[:,2:3]
        rel=R[:,index]@R[:,0].transpose(-1,-2); shift=t[:,index]-(rel@t[:,0,:,None]).squeeze(-1)
        z=(rel@rays)[:,2,None,:]*d[:,[0,-1],None]+shift[:,2,None,None]
        lo=z.amin((1,2)); hi=z.amax((1,2)); floor=d[:,0]*.05
        eligible=hi>floor
        near=torch.maximum(lo-.05*(hi-lo),floor); far=torch.maximum(hi+.05*(hi-lo),near*1.01)
        near=torch.where(eligible,near,d[:,0]); far=torch.where(eligible,far,d[:,-1])
        a=torch.linspace(0,1,D,device=d.device)[None]
        planes=((1-a)/near[:,None]+a/far[:,None]).reciprocal()
        return planes,eligible


def geometry_loss(model, inputs, reference):
    """Predict alternate references with shared weights, compare ref -> each source.
    Use geometric support only; occlusions can cause disagreements. No source GT.
    """
    B,V=inputs['images'].shape[:2]; hw=reference.native.depth.shape[-2:]
    with torch.autocast(device_type=reference.depth.device.type,enabled=False):
        K=resize_intrinsics(inputs['intrinsics'].float(),inputs['images'].shape[-2:],hw)
    R,t=inputs['rotations'],inputs['translations']; n=reference.native
    num=n.depth.sum()*0; den=num.detach(); count=n.valid.sum()*0; pairs=[]
    for j in range(1,V):
        order=[j]+[i for i in range(V) if i!=j]
        d,eligible=source_depth_values(inputs,j)
        a={k:inputs[k][:,order] for k in KEYS if k!='depth_values'}; a['depth_values']=d
        o=model(**a).native
        p=consistency_pair(n.depth,n.valid&eligible[:,None,None,None],o.depth,o.valid,K[:,0],R[:,0],t[:,0],K[:,j],R[:,j],t[:,j])
        num=num+p.numerator; den=den+p.denominator; count=count+p.count
        pairs.append({'source':j,'count':p.count.detach(),'eligible_samples':eligible.sum().detach(),'near':d[:,0].detach(),'far':d[:,-1].detach()})
    return LossTerm(num/den.clamp_min(1),num,den,count),pairs


def training_objective(model, inputs, target, supervision_weight, *, lambda_geo=.1,lambda_smooth=.01):
    """Initial coefficients, to be selected on uCO3D validation only.
    Empty supervision is reported; trainer must skip such batches explicitly.
    """
    if set(inputs)!=set(KEYS): raise ValueError('Explicit input-only model keys required')
    if not all(math.isfinite(x) and x>=0 for x in (lambda_geo,lambda_smooth)): raise ValueError('Invalid loss coefficients')
    o=model(**inputs)
    sup=supervised_depth_loss(o.depth,o.valid,target,supervision_weight)
    rgb=F.avg_pool2d(inputs['images'][:,0].float(),4,4)
    smooth=smoothness_loss(o.native.inverse_depth,o.native.valid,rgb)
    geo,pairs=geometry_loss(model,inputs,o) if lambda_geo else (reduce_term(o.depth*0,o.valid.float()*0),[])
    total=sup.value+lambda_geo*geo.value+lambda_smooth*smooth.value
    return total,{'supervised':sup,'geometry':geo,'smoothness':smooth},o,pairs
