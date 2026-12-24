"""Real-loader regularizer smoke, no target loss or optimizer step."""
import sys
import json
import hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
import torch
from torch.utils.data import DataLoader
from mechanical3d.models.feature_extractor import MultiScaleFeatureExtractor
from mechanical3d.models.cost_volume import MaskedCostVolume
from mechanical3d.models.cost_regularizer import CostRegularizer3D
from mechanical3d.geometry.plane_sweep import require


def inspect(cnn,reg,batch,label,device,amp):
    images,K,R,t,d,support=(batch[k].to(device) for k in ('images','intrinsics','rotations','translations','depth_values','image_support'))
    images,K,R,t,d=(a.float() for a in (images,K,R,t,d))
    require(images.shape==(1,3,3,192,256) and d.shape==(1,32),'Unexpected loader dimensions')
    cnn.zero_grad(set_to_none=True); reg.zero_grad(set_to_none=True)
    if device=='cuda': torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    with torch.autocast(device_type=device,enabled=amp,dtype=torch.float16 if device=='cuda' else torch.bfloat16):
        level=cnn(images,support,K)['fused']
        a=MaskedCostVolume()(level,R,t,d)
        b=reg(a)
        require(b.logits.shape==(1,1,32,48,64) and b.logits.dtype==torch.float32,'Unexpected logits')
        require(torch.isfinite(b.logits).all().item(),'Nonfinite logits')
        require(torch.equal(a.valid,b.valid) and torch.equal(a.source_count,b.source_count),'Support changed')
        require(b.logits.masked_select(~b.valid).count_nonzero().item()==0,'Nonzero invalid logits')
        n=int(b.valid.sum().item()); require(n>0,'No supported hypotheses')
        # Artificial gradient objective only. No supervision or optimizer.
        loss=b.logits.square().sum()/n
    loss.backward()
    grads={}
    for net,names in ((cnn,('half_stage','quarter_stage','eighth_stage','fusion')),(reg,('stem','context1','context2','head'))):
        for name,p in net.named_parameters():
            require(p.grad is not None and torch.isfinite(p.grad).all().item(),'Missing/nonfinite gradient '+name)
        for name in names:
            g=sum(p.grad.abs().sum().item() for p in getattr(net,name).parameters()); require(g>0,'No gradient to '+name); grads[name]=g
    vals=b.logits.detach().masked_select(b.valid)
    ref_n=int(level.support[:,0].sum().item()); covered=int(b.valid.any(dim=2).sum().item())
    require(0<covered<=ref_n,'Invalid pixel coverage')
    result={'sample':label,'precision':'amp_fp16' if amp else 'fp32','shape':list(b.logits.shape),'supported_hypotheses':n,'total_hypotheses':b.valid.numel(),'reference_supported_pixels':ref_n,'reference_pixels_with_any_hypothesis':covered,'reference_pixels_without_hypothesis':ref_n-covered,'reference_coverage':covered/ref_n,'logit_min':vals.min().item(),'logit_max':vals.max().item(),'logit_std':vals.std(unbiased=False).item(),'gradient_l1_by_stage':grads,'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated() if device=='cuda' else None}
    print(json.dumps(result,allow_nan=False),flush=True)
    return result,b.source_count.detach().cpu(),b.logits.detach().cpu()


def main():
    require(Path.cwd().resolve()==ROOT,'Run from Mechanical3D root')
    import mechanical_mvs_dataset_v2 as u
    import skoltech3d_mvs_dataset as s
    torch.set_num_threads(min(4,torch.get_num_threads())); torch.manual_seed(2026)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    cnn=MultiScaleFeatureExtractor().to(device); reg=CostRegularizer3D().to(device)
    nets=(cnn,reg); before=[{k:v.detach().clone() for k,v in net.state_dict().items()} for net in nets]
    rows=u.read_indices('extended_all'); results=[]
    def check(batch,label):
        fp,counts,logits=inspect(cnn,reg,batch,label,device,False); results.append(fp)
        if device=='cuda':
            amp,amp_counts,amp_logits=inspect(cnn,reg,batch,label,device,True)
            require(torch.equal(counts,amp_counts),'AMP changed geometric support')
            amp['support_identical_to_fp32']=True
            delta=(amp_logits-logits).abs().masked_select(counts>0)
            amp['logit_mae_vs_fp32']=delta.mean().item(); amp['logit_max_abs_difference_vs_fp32']=delta.max().item()
            results.append(amp)
    for origin in ('base','debug'):
        row=next(r for r in rows['train'] if r['origin']==origin)
        ds=u.MechanicalMVSDataset('train',[row],val_targets=True)
        try:
            b=next(iter(DataLoader(ds,batch_size=1,num_workers=0)))
            u.check_batch(b,'train',val_targets=True); check(b,'uco3d_train_'+origin)
        finally: ds.close()
    ix=s.InputIndex()
    b=next(iter(DataLoader(s.Skoltech3DDataset(ix,[0]),batch_size=1,num_workers=0)))
    s.check_batch(b); check(b,'skoltech3d_input_only')
    unchanged=all(torch.equal(v,old[k]) for net,old in zip(nets,before) for k,v in net.state_dict().items()); require(unchanged,'Unexpected parameter/buffer update')
    paths=['src/mechanical3d/models/cost_regularizer.py','src/mechanical3d/models/cost_volume.py','src/mechanical3d/models/feature_extractor.py','src/mechanical3d/geometry/plane_sweep.py','tests/test_cost_regularizer.py','scripts/smoke_cost_regularizer.py']
    report={'status':'cost_regularizer_real_input_smoke_complete','device':device,'torch':str(torch.__version__),'cuda_version':torch.version.cuda,'gpu':torch.cuda.get_device_name(0) if device=='cuda' else None,'seed':2026,'cnn_parameters':sum(p.numel() for p in cnn.parameters()),'regularizer_parameters':sum(p.numel() for p in reg.parameters()),'total_trainable_parameters':sum(p.numel() for net in nets for p in net.parameters() if p.requires_grad),'file_sha256':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},'samples':results,'weights_and_buffers_unchanged':unchanged,'pretrained_weights_used':False,'skoltech_reference_targets_loaded':False,'training_performed':False,'caveats':'Random logits, three samples, artificial squared-logit objective. uCO3D train loader reads pseudo-targets but never passes them to model. Invalid logits are zero placeholders: decoder must explicitly mask them. GroupNorm includes zero-filled cells. Geometric support is not visibility or accuracy. CUDA peak is not full training VRAM.'}
    dest=ROOT/'outputs/mechanical_mvs_core_v1/cost_regularizer_smoke.json'; dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix('.tmp'); tmp.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8'); tmp.replace(dest)
    print(json.dumps(report,indent=2)); print('REPORT:',dest)

if __name__=='__main__': main()
