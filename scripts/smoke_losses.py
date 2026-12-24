"""Real uCO3D train-only loss smoke. No optimizer, no validation/test/Skoltech targets."""
import sys,json,hashlib,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
import torch
from torch.utils.data import DataLoader
from mechanical3d.models.mvs import MechanicalMVS
from mechanical3d.training.losses import KEYS,training_objective
from mechanical3d.geometry.plane_sweep import require


def inspect(model,batch,label,device,amp=False):
    a={k:batch[k].to(device) for k in KEYS}
    target=batch['depth_ref_pseudo'].to(device); w=batch['supervision_weight'].to(device)
    require(torch.equal(w,batch['confidence_weight'].to(device)*batch['in_range_mask'].to(device)),'Supervision policy mismatch')
    model.zero_grad(set_to_none=True)
    if device=='cuda': torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    with torch.autocast(device_type=device,enabled=amp,dtype=torch.float16 if device=='cuda' else torch.bfloat16):
        loss,terms,o,pairs=training_objective(model,a,target,w)
    require(loss.dtype==torch.float32 and torch.isfinite(loss).item(),'Invalid objective')
    require(terms['supervised'].count.item()>0,'No overlapping supervised pixels')
    for k,v in terms.items():
        require(torch.isfinite(v.value).item() and v.value.item()>=0 and v.denominator.item()>=0,'Invalid '+k)
    # Check each active objective separately, including source branches for geometry.
    # No optimizer and no parameter update. retain graph for total backward.
    per_term={}
    params=tuple(model.parameters())
    for k,v in terms.items():
        if v.count.item()>0:
            gs=torch.autograd.grad(v.value,params,retain_graph=True,allow_unused=True)
            require(all(g is not None and torch.isfinite(g).all().item() for g in gs),'Nonfinite or missing '+k+' gradient')
            per_term[k]=sum(g.abs().sum().item() for g in gs)
            del gs
        else: per_term[k]=0.
    loss.backward()
    grads={}
    for module,names in ((model.cnn,('half_stage','quarter_stage','eighth_stage','fusion')),(model.regularizer,('stem','context1','context2','head'))):
        for p in module.parameters(): require(p.grad is not None and torch.isfinite(p.grad).all().item(),'Missing/nonfinite total gradient')
        for name in names:
            g=sum(p.grad.abs().sum().item() for p in getattr(module,name).parameters()); require(g>0,'Zero total gradient '+name); grads[name]=g
    if device=='cuda': torch.cuda.synchronize()
    result={'sample':label,'precision':'amp_fp16' if amp else 'fp32','total_loss':loss.item(),
        'terms':{k:{'loss':v.value.item(),'numerator':v.numerator.item(),'denominator':v.denominator.item(),'count':v.count.item(),'gradient_l1':per_term[k]} for k,v in terms.items()},
        'supervised_target_pixels':int((w>0).sum().item()),'supervised_target_weight':w.sum().item(),
        'supervised_pixel_coverage':terms['supervised'].count.item()/int((w>0).sum().item()),
        'supervised_weight_coverage':terms['supervised'].denominator.item()/w.sum().item(),
        'geometry_pairs':[{'source':p['source'],'count':p['count'].item(),'eligible_samples':p['eligible_samples'].item(),'near':p['near'].cpu().tolist(),'far':p['far'].cpu().tolist()} for p in pairs],
        'gradient_l1_by_stage':grads,'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated() if device=='cuda' else None,
        'elapsed_seconds_including_diagnostic_backwards':time.perf_counter()-start}
    return result,o.valid.detach().cpu()


def main():
    require(Path.cwd().resolve()==ROOT,'Run from Mechanical3D root')
    import mechanical_mvs_dataset_v2 as u
    torch.set_num_threads(min(4,torch.get_num_threads())); torch.manual_seed(2026)
    device='cuda' if torch.cuda.is_available() else 'cpu'; model=MechanicalMVS().to(device)
    before={k:v.detach().clone() for k,v in model.state_dict().items()}; results=[]
    rows=u.read_indices('extended_all')
    for origin in ('base','debug'):
        row=next(r for r in rows['train'] if r['origin']==origin); ds=u.MechanicalMVSDataset('train',[row],val_targets=True)
        try:
            b=next(iter(DataLoader(ds,batch_size=1,num_workers=0))); u.check_batch(b,'train',val_targets=True)
            fp,m=inspect(model,b,'uco3d_train_'+origin,device); results.append(fp); print(json.dumps(fp,allow_nan=False),flush=True)
            if device=='cuda':
                amp,am=inspect(model,b,'uco3d_train_'+origin,device,True)
                require(torch.equal(m,am),'AMP changed reference support'); amp['reference_support_identical_to_fp32']=True
                amp['loss_abs_diff_vs_fp32']={k:abs(amp['terms'][k]['loss']-fp['terms'][k]['loss']) for k in fp['terms']}
                # Geometry correspondence masks depend on predictions, not required identical under AMP.
                results.append(amp); print(json.dumps(amp,allow_nan=False),flush=True)
        finally: ds.close()
    unchanged=all(torch.equal(v,before[k]) for k,v in model.state_dict().items()); require(unchanged,'Unexpected weight/buffer modification')
    paths=['src/mechanical3d/training/'+p+'.py' for p in ('__init__','losses')]+['src/mechanical3d/models/'+p+'.py' for p in ('mvs','feature_extractor','cost_volume','cost_regularizer','depth_decoder','uncertainty')]+['src/mechanical3d/geometry/plane_sweep.py','tests/test_losses.py','scripts/smoke_losses.py']
    report={'status':'mechanical_mvs_losses_smoke_complete','device':device,'torch':str(torch.__version__),'gpu':torch.cuda.get_device_name(0) if device=='cuda' else None,'seed':2026,'total_trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),'coefficients':{'supervised':1.,'geometry':.1,'smoothness':.01},'file_sha256':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},'samples':results,'weights_and_buffers_unchanged':unchanged,'pretrained_weights_used':False,'skoltech_reference_targets_loaded':False,'validation_or_test_targets_loaded':False,'optimizer_steps':0,'training_performed':False,'caveats':'Two uCO3D train samples with pseudo-depth, random weights. Source depth predictions use input-derived reference frustum bounds with a positive floor, not a complete source depth range. Geometry is one-way per source and not occlusion-aware; robust penalty does not guarantee visibility. Geometry masks depend on predicted depths; report counts, no error-based censoring. Native-grid smoothness and geometry. Full-grid supervision uses replicated depth cells. Empty overlap is explicitly reported; trainer must skip empty supervision. Provisional loss coefficients; no validation tuning. Diagnostic backward memory/time not training benchmark.'}
    dest=ROOT/'outputs/mechanical_mvs_core_v1/losses_smoke.json'; dest.parent.mkdir(parents=True,exist_ok=True); tmp=dest.with_suffix('.tmp'); tmp.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8'); tmp.replace(dest); print(json.dumps(report,indent=2)); print('REPORT:',dest)
if __name__=='__main__': main()
