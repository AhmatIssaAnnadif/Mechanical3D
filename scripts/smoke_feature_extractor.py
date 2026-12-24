"""Real-loader CNN + plane sweep smoke; no optimizer or target-based loss."""
import sys
import json
import hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
import torch
from torch.utils.data import DataLoader
from mechanical3d.models.feature_extractor import MultiScaleFeatureExtractor
from mechanical3d.geometry.plane_sweep import plane_sweep_warp, require


def inspect(net,batch,label,device):
    images,K,R,t,d,support=(batch[k].to(device) for k in ('images','intrinsics','rotations','translations','depth_values','image_support'))
    images,K,R,t,d=(a.float() for a in (images,K,R,t,d))
    require(images.shape==(1,3,3,192,256) and d.shape==(1,32),'Unexpected loader dimensions')
    net.zero_grad(set_to_none=True)
    if device=='cuda': torch.cuda.reset_peak_memory_stats()
    levels=net(images,support,K)
    l=levels['fused']; f=l.features.float()
    require(f.shape==(1,3,16,48,64),'Unexpected fused features')
    stats={}
    for name,a in levels.items():
        require(torch.isfinite(a.features).all().item() and torch.isfinite(a.intrinsics).all().item(),'Nonfinite level '+name)
        require(not a.features.masked_select(~a.support.expand_as(a.features)).count_nonzero().item(),'Unsupported features not zero')
        stats[name]={'shape':list(a.features.shape),'support_fraction':a.support.float().mean().item(),'feature_rms':a.features.float().square().mean().sqrt().item()}
    sources=[]; losses=[]
    for j in (1,2):
        w,m=plane_sweep_warp(f[:,j],l.intrinsics[:,0],R[:,0],t[:,0],l.intrinsics[:,j],R[:,j],t[:,j],d,l.support[:,j],l.support[:,0])
        require(w.shape==(1,16,32,48,64) and torch.isfinite(w).all().item(),'Invalid learned warp')
        require(not w.masked_select(~m.expand_as(w)).count_nonzero().item(),'Unsupported warp not zero')
        n=int(m.sum().item())
        sources.append({'source':j,'shape':list(w.shape),'valid_projections':n,'total_projections':m.numel(),'valid_fraction':n/m.numel()})
        if n: losses.append(w.square().sum()/(n*f.shape[2]))
    require(bool(losses),'No supported source projections')
    # Artificial scalar ONLY to test differentiability, not a training objective.
    loss=torch.stack(losses).mean(); loss.backward()
    require(torch.isfinite(loss).item(),'Nonfinite smoke objective')
    for name,p in net.named_parameters():
        require(p.grad is not None and torch.isfinite(p.grad).all().item(),'Missing/nonfinite gradient '+name)
    gradients={}
    for name in ('half_stage','quarter_stage','eighth_stage','fusion'):
        g=sum(p.grad.abs().sum().item() for p in getattr(net,name).parameters())
        require(g>0,'No gradient to '+name); gradients[name]=g
    result={'sample':label,'levels':stats,'sources':sources,'gradient_l1_by_stage':gradients,'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated() if device=='cuda' else None}
    print(json.dumps(result,allow_nan=False),flush=True)
    return result


def main():
    require(Path.cwd().resolve()==ROOT,'Run from Mechanical3D root')
    import mechanical_mvs_dataset_v2 as u
    import skoltech3d_mvs_dataset as s
    torch.set_num_threads(min(4,torch.get_num_threads()))
    torch.manual_seed(2026)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    net=MultiScaleFeatureExtractor().to(device)
    before={k:v.detach().clone() for k,v in net.state_dict().items()}
    rows=u.read_indices('extended_all'); results=[]
    for origin in ('base','debug'):
        row=next(r for r in rows['train'] if r['origin']==origin)
        ds=u.MechanicalMVSDataset('train',[row],val_targets=True)
        try:
            b=next(iter(DataLoader(ds,batch_size=1,num_workers=0)))
            u.check_batch(b,'train',val_targets=True)
            results.append(inspect(net,b,'uco3d_train_'+origin,device))
        finally: ds.close()
    ix=s.InputIndex()
    b=next(iter(DataLoader(s.Skoltech3DDataset(ix,[0]),batch_size=1,num_workers=0)))
    s.check_batch(b)
    results.append(inspect(net,b,'skoltech3d_input_only',device))
    unchanged=all(torch.equal(v,before[k]) for k,v in net.state_dict().items())
    require(unchanged,'Unexpected parameter or buffer update')
    paths=['src/mechanical3d/models/feature_extractor.py','src/mechanical3d/models/__init__.py','src/mechanical3d/geometry/plane_sweep.py','tests/test_feature_extractor.py','scripts/smoke_feature_extractor.py']
    report={'status':'feature_extractor_real_input_smoke_complete','device':device,'torch':str(torch.__version__),'cuda_version':torch.version.cuda,'gpu':torch.cuda.get_device_name(0) if device=='cuda' else None,'seed':2026,'parameters':sum(p.numel() for p in net.parameters()),'trainable_parameters':sum(p.numel() for p in net.parameters() if p.requires_grad),'file_sha256':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},'samples':results,'weights_and_buffers_unchanged':unchanged,'pretrained_weights_used':False,'skoltech_reference_targets_loaded':False,'training_performed':False,'caveats':'Three samples, random weights, float32 smoke, synthetic gradient objective only. uCO3D train loader reads pseudo-targets for its own checks but CNN/warp receive only explicit inputs. Support denotes valid pooling cells/projections, not visibility or complete receptive field. Peak CUDA allocated memory is for this smoke only, not complete MVS training.'}
    dest=ROOT/'outputs/mechanical_mvs_core_v1/feature_extractor_smoke.json'; dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix('.tmp'); tmp.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8'); tmp.replace(dest)
    print(json.dumps(report,indent=2)); print('REPORT:',dest)

if __name__=='__main__': main()
