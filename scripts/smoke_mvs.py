"""Integrated MechanicalMVS real-input smoke; no training or reference evaluation."""
import sys,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
import torch
from torch.utils.data import DataLoader
from mechanical3d.models.mvs import MechanicalMVS
from mechanical3d.geometry.plane_sweep import require

KEYS=('images','intrinsics','rotations','translations','depth_values','image_support')

def inspect(model,batch,label,device,amp=False):
    a={k:batch[k].to(device) for k in KEYS}
    require(a['images'].shape==(1,3,3,192,256) and a['depth_values'].shape==(1,32),'Unexpected loader dimensions')
    model.zero_grad(set_to_none=True)
    if device=='cuda': torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    with torch.autocast(device_type=device,enabled=amp,dtype=torch.float16 if device=='cuda' else torch.bfloat16):
        o=model(**a)
        n=o.native; d=a['depth_values']; s=a['image_support'][:,0]
        require(o.depth.shape==(1,1,192,256) and n.probability.shape==(1,1,32,48,64),'Unexpected output dimensions')
        def expand(x): return x.repeat_interleave(4,-2).repeat_interleave(4,-1)
        require(torch.equal(o.valid,expand(n.valid)&s),'Invalid full-grid support')
        require(torch.equal(o.uncertainty.valid,o.valid),'Uncertainty mask mismatch')
        require(torch.equal(o.depth,expand(n.depth).masked_fill(~o.valid,0)),'Lift changed depth')
        require(torch.equal(o.uncertainty.singleton,expand(o.uncertainty_native.singleton)&o.valid),'Singleton mismatch')
        require(n.probability[~n.hypothesis_valid].count_nonzero().item()==0,'Invalid probabilities')
        prob_error=(n.probability.sum(2)-n.valid.float()).abs().max().item(); require(prob_error<2e-6,'Probability normalization failed')
        for v in (o.depth,o.inverse_depth,o.uncertainty.normalized_entropy,o.uncertainty.peak_probability,o.uncertainty.relative_depth_std,o.uncertainty.expected_source_fraction,o.uncertainty.supported_hypothesis_fraction):
            require(v.shape==o.depth.shape and v.dtype==torch.float32 and torch.isfinite(v).all().item(),'Invalid output')
            require(v[~o.valid].count_nonzero().item()==0,'Invalid placeholders')
        count=int(o.valid.sum().item()); require(count>0,'No supported pixels')
        z=o.depth[o.valid]; require((z>0).all().item() and (z>=d.min()*(1-2e-6)).all().item() and (z<=d.max()*(1+2e-6)).all().item(),'Depth outside range')
        require(torch.allclose(z*o.inverse_depth[o.valid],torch.ones_like(z),atol=2e-6,rtol=0),'Inverse depth mismatch')
        # Artificial objective only: exercise full-grid depth and diagnostics.
        loss=((o.depth/d[:,-1,None,None,None])+o.uncertainty.normalized_entropy+o.uncertainty.relative_depth_std).sum()/count
    loss.backward()
    grads={}
    for module,names in ((model.cnn,('half_stage','quarter_stage','eighth_stage','fusion')),(model.regularizer,('stem','context1','context2','head'))):
        for p in module.parameters(): require(p.grad is not None and torch.isfinite(p.grad).all().item(),'Missing or nonfinite gradient')
        for name in names:
            g=sum(p.grad.abs().sum().item() for p in getattr(module,name).parameters()); require(g>0,'Zero stage gradient '+name); grads[name]=g
    ref_count=int(s.sum().item()); require(count<=ref_count,'Support overflow')
    result={'sample':label,'precision':'amp_fp16' if amp else 'fp32','depth_shape':list(o.depth.shape),'native_depth_shape':list(n.depth.shape),'probability_shape':list(n.probability.shape),'native_valid_pixels':int(n.valid.sum().item()),'full_valid_pixels':count,'full_reference_supported_pixels':ref_count,'full_reference_coverage':count/ref_count,'full_singleton_pixels':int(o.uncertainty.singleton.sum().item()),'probability_sum_max_error':prob_error,'depth_min':z.min().item(),'depth_max':z.max().item(),'gradient_l1_by_stage':grads,'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated() if device=='cuda' else None}
    return result,o.valid.detach().cpu(),n.hypothesis_valid.detach().cpu(),o.depth.detach().cpu()

def main():
    require(Path.cwd().resolve()==ROOT,'Run from Mechanical3D root')
    import mechanical_mvs_dataset_v2 as u
    import skoltech3d_mvs_dataset as s
    torch.set_num_threads(min(4,torch.get_num_threads())); torch.manual_seed(2026)
    device='cuda' if torch.cuda.is_available() else 'cpu'; model=MechanicalMVS().to(device)
    before={k:v.detach().clone() for k,v in model.state_dict().items()}; results=[]
    def check(batch,label):
        fp,m,h,z=inspect(model,batch,label,device); results.append(fp); print(json.dumps(fp,allow_nan=False),flush=True)
        if device=='cuda':
            amp,am,ah,az=inspect(model,batch,label,device,True)
            require(torch.equal(m,am) and torch.equal(h,ah),'AMP changed support')
            amp['support_identical_to_fp32']=True; amp['depth_mae_vs_fp32']=(az-z).abs()[m].mean().item(); amp['depth_mean_relative_difference_vs_fp32']=((az-z).abs()[m]/z[m]).mean().item()
            results.append(amp); print(json.dumps(amp,allow_nan=False),flush=True)
    rows=u.read_indices('extended_all')
    for origin in ('base','debug'):
        row=next(r for r in rows['train'] if r['origin']==origin); ds=u.MechanicalMVSDataset('train',[row],val_targets=True)
        try:
            b=next(iter(DataLoader(ds,batch_size=1,num_workers=0))); u.check_batch(b,'train',val_targets=True); check(b,'uco3d_train_'+origin)
        finally: ds.close()
    ix=s.InputIndex(); b=next(iter(DataLoader(s.Skoltech3DDataset(ix,[0]),batch_size=1,num_workers=0))); s.check_batch(b); check(b,'skoltech3d_input_only')
    unchanged=all(torch.equal(v,before[k]) for k,v in model.state_dict().items()); require(unchanged,'Unexpected parameter/buffer update')
    paths=['src/mechanical3d/models/'+p+'.py' for p in ('mvs','feature_extractor','cost_volume','cost_regularizer','depth_decoder','uncertainty')]+['src/mechanical3d/geometry/plane_sweep.py','tests/test_mvs.py','scripts/smoke_mvs.py']
    report={'status':'mechanical_mvs_real_input_smoke_complete','device':device,'torch':str(torch.__version__),'cuda_version':torch.version.cuda,'gpu':torch.cuda.get_device_name(0) if device=='cuda' else None,'seed':2026,'total_trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),'full_resolution_policy':'aligned_4x4_cell_replication_intersect_image_support','file_sha256':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},'samples':results,'weights_and_buffers_unchanged':unchanged,'pretrained_weights_used':False,'skoltech_reference_targets_loaded':False,'uncertainty_calibrated':False,'training_performed':False,'caveats':'Random weights; three samples; artificial gradient objective; native 48x64 prediction replicated, no learned full-resolution detail; support not visibility. No target loss or accuracy estimate. CUDA allocated peak not training benchmark.'}
    dest=ROOT/'outputs/mechanical_mvs_core_v1/mvs_smoke.json'; dest.parent.mkdir(parents=True,exist_ok=True); tmp=dest.with_suffix('.tmp'); tmp.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8'); tmp.replace(dest); print(json.dumps(report,indent=2)); print('REPORT:',dest)
if __name__=='__main__': main()
