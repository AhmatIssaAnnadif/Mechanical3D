"""Real-loader integration, using pooled RGB as proxy features, not a CNN.
Train base/debug uCO3D and input-only Skoltech3D; no model training.
Run from the repository root, in its existing virtual environment.
"""
import sys
import json
import hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'),str(ROOT)]
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from mechanical3d.geometry.plane_sweep import plane_sweep_warp, resize_intrinsics, require


def inspect(batch, label, device):
    # Explicit input allowlist. Never feed pseudo-depth or scanner targets.
    images,K,R,t,d,support = (batch[k].to(device) for k in
        ('images','intrinsics','rotations','translations','depth_values','image_support'))
    images,K,R,t,d = (x.float() for x in (images,K,R,t,d))
    B,V,C,H,W = images.shape
    require((V,C,H,W)==(3,3,192,256) and d.shape==(B,32), 'Unexpected frozen loader shape')
    # Average pooling simulates the pixel geometry of a 1/4 grid only.
    feat = F.avg_pool2d(images.reshape(B*V,C,H,W),4,4).reshape(B,V,C,H//4,W//4)
    mask = (F.avg_pool2d(support.float().reshape(B*V,1,H,W),4,4)==1).reshape(B,V,1,H//4,W//4)
    K = resize_intrinsics(K,(H,W),(H//4,W//4))
    stats=[]
    for j in (1,2):
        src = feat[:,j].detach().clone().requires_grad_()
        w,m = plane_sweep_warp(src,K[:,0],R[:,0],t[:,0],K[:,j],R[:,j],t[:,j],d,mask[:,j],mask[:,0])
        require(w.shape==(B,C,32,48,64) and m.shape==(B,1,32,48,64), 'Unexpected output shape')
        require(torch.isfinite(w).all().item(), 'Nonfinite warp')
        require(not torch.count_nonzero(w.masked_select(~m.expand_as(w))).item(), 'Invalid warp not zero')
        w.sum().backward()
        require(src.grad is not None and torch.isfinite(src.grad).all().item(), 'Invalid gradient')
        n = int(m.sum().item())
        if n: require(src.grad.abs().sum().item()>0, 'Missing supported gradient')
        stats.append({'source':j,'valid_projections':n,'total_projections':m.numel(),'valid_fraction':n/m.numel(),'gradient_l1':src.grad.abs().sum().item()})
    require(any(r['valid_projections'] for r in stats), 'No geometric overlap at any hypothesis in either source for '+label)
    result={'sample':label,'shape':[B,C,32,48,64],'sources':stats}
    print(json.dumps(result),flush=True)
    return result


def main():
    require(Path.cwd().resolve()==ROOT, 'Run from Mechanical3D root')
    import mechanical_mvs_dataset_v2 as u
    import skoltech3d_mvs_dataset as s
    torch.set_num_threads(min(4,torch.get_num_threads()))
    device='cuda' if torch.cuda.is_available() else 'cpu'
    rows=u.read_indices('extended_all')
    results=[]
    for origin in ('base','debug'):
        row=next(r for r in rows['train'] if r['origin']==origin)
        ds=u.MechanicalMVSDataset('train',[row],val_targets=True)
        try:
            batch=next(iter(DataLoader(ds,batch_size=1,num_workers=0)))
            u.check_batch(batch,'train',val_targets=True)
            results.append(inspect(batch,'uco3d_train_'+origin,device))
        finally:
            ds.close()
    ix=s.InputIndex()
    batch=next(iter(DataLoader(s.Skoltech3DDataset(ix,[0]),batch_size=1,num_workers=0)))
    s.check_batch(batch)
    results.append(inspect(batch,'skoltech3d_input_only',device))
    report={'status':'plane_sweep_real_input_smoke_complete','device':device,'torch':str(torch.__version__), 'cuda_version':torch.version.cuda,'gpu':torch.cuda.get_device_name(0) if device=='cuda' else None,'module_sha256':hashlib.sha256((ROOT/'src/mechanical3d/geometry/plane_sweep.py').read_bytes()).hexdigest(),'samples':results,'skoltech_reference_targets_loaded':False,'training_performed':False,'caveats':'Three samples only; pooled RGB proxy, not learned features. uCO3D train loader reads pseudo-targets for its own checks; warp receives only explicit inputs. Validity is projection support, not visibility or depth accuracy. No model VRAM benchmark.'}
    dest=ROOT/'outputs'/'mechanical_mvs_core_v1'/'plane_sweep_smoke.json'
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(dest)
    print(json.dumps(report,indent=2));print('REPORT:',dest)

if __name__=='__main__':main()
