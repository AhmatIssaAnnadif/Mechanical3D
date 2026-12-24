"""Fixed-mask diagnostic metrics for overfitting; not a held-out evaluation."""
import math
import torch
from .losses import supervised_depth_loss

@torch.no_grad()
def depth_metrics(depth, valid, target, weight):
    term=supervised_depth_loss(depth,valid,target,weight)
    m=valid & (weight>0)
    count=int(m.sum()); total=int((weight>0).sum())
    if not count: raise ValueError('Diagnostic sample has no supervised predictions')
    z=depth[m].double(); y=target[m].double(); w=weight[m].double()
    r=(z-y).abs()/y
    return dict(supervised=float(term.value),absrel=float(r.mean()),weighted_absrel=float((r*w).sum()/w.sum()),
                rmse_relative=float(r.square().mean().sqrt()),delta_125=float((torch.maximum(z/y,y/z)<1.25).double().mean()),
                count=count,target_count=total,coverage=count/total,weight=float(w.sum()))

def summarize(rows):
    if not rows: raise ValueError('No samples')
    return {k:sum(r[k] for r in rows)/len(rows) for k in ('supervised','absrel','weighted_absrel','rmse_relative','delta_125','coverage')}

def improvement(before,after):
    if not (math.isfinite(before) and math.isfinite(after) and before>=0 and after>=0): raise ValueError('Invalid metrics')
    return (before-after)/before if before>0 else None

def assess(initial,final,*,min_supervised=.30,min_absrel=.15):
    s=improvement(initial['supervised'],final['supervised']); a=improvement(initial['absrel'],final['absrel'])
    return dict(supervised_reduction=s,absrel_reduction=a,passed=bool(s is not None and a is not None and s>=min_supervised and a>=min_absrel),min_supervised_reduction=min_supervised,min_absrel_reduction=min_absrel)
