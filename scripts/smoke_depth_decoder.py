"""Real-loader depth decoder smoke, no target loss or optimizer step."""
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
from mechanical3d.models.depth_decoder import DepthDecoder


def inspect(cnn,reg,batch,label,device,amp):
    images,K,R,t,d,support=(batch[k].to(device) for k in ('images','intrinsics','rotations','translations','depth_values','image_support'))
    images,K,R,t,d=(a.float() for a in (images,K,R,t,d))
    require(images.shape==(1,3,3,192,256) and d.shape==(1,32),'Unexpected loader dimensions')
    cnn.zero_grad(set_to_none=True); reg.zero_grad(set_to_none=True)
    if device=='cuda': torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    with torch.autocast(device_type=device,enabled=amp,dtype=torch.float16 if device=='cuda' else torch.bfloat16):
        level=cnn(images,support,K)['fused']
        a=reg(MaskedCostVolume()(level,R,t,d))
        b=DepthDecoder()(a,d)
        require(b.depth.shape==(1,1,48,64) and b.probability.shape==(1,1,32,48,64),'Unexpected decoder shapes')
        require(all(v.dtype==torch.float32 and torch.isfinite(v).all().item() for v in (b.depth,b.inverse_depth,b.probability)), 'Nonfinite or non-FP32 decoder output')
        require(torch.equal(b.valid,a.valid.any(2)) and torch.equal(b.hypothesis_valid,a.valid),'Support changed')
        require(b.probability[~a.valid].count_nonzero().item()==0 and b.depth[~b.valid].count_nonzero().item()==0 and b.inverse_depth[~b.valid].count_nonzero().item()==0,'Invalid predictions nonzero')
        error=(b.probability.sum(2)-b.valid.float()).abs().max().item()
        require(error<2e-6,'Probability normalization failed')
        n=int(b.valid.sum().item()); require(n>0,'No supported pixels')
        require((b.depth[b.valid]>0).all().item(),'Nonpositive valid depth')
        planes=d[:,None,:,None,None].expand_as(a.logits)
        lo=planes.masked_fill(~a.valid,torch.inf).amin(2)
        hi=planes.masked_fill(~a.valid,-torch.inf).amax(2)
        require(((b.depth[b.valid]>=lo[b.valid]*(1-2e-6)) & (b.depth[b.valid]<=hi[b.valid]*(1+2e-6))).all().item(),'Depth outside supported envelope')
        # Artificial dimensionless gradient objective, no reference supervision.
        loss=(b.inverse_depth*d[:,0,None,None,None]).sum()/n
    loss.backward()
    grads={}
    for net,names in ((cnn,('half_stage','quarter_stage','eighth_stage','fusion')),(reg,('stem','context1','context2','head'))):
        for name,p in net.named_parameters():
            require(p.grad is not None and torch.isfinite(p.grad).all().item(),'Missing/nonfinite gradient '+name)
        for name in names:
            g=sum(p.grad.abs().sum().item() for p in getattr(net,name).parameters()); require(g>0,'No gradient to '+name); grads[name]=g
    vals=b.depth.detach()[b.valid]; ref_n=int(level.support[:,0].sum().item())
    require(0<n<=ref_n,'Invalid pixel coverage')
    result={'sample':label,'precision':'amp_fp16' if amp else 'fp32','depth_shape':list(b.depth.shape),'probability_shape':list(b.probability.shape),'near':d.min().item(),'far':d.max().item(),'valid_depth_pixels':n,'reference_supported_pixels':ref_n,'reference_pixels_without_hypothesis':ref_n-n,'reference_coverage':n/ref_n,'probability_sum_max_error':error,'invalid_probability_nonzero':0,'invalid_depth_nonzero':0,'depth_min':vals.min().item(),'depth_max':vals.max().item(),'depth_mean':vals.mean().item(),'gradient_l1_by_stage':grads,'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated() if device=='cuda' else None}
    print(json.dumps(result,allow_nan=False),flush=True)
    return result,b.hypothesis_valid.detach().cpu(),b.depth.detach().cpu()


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
        fp,mask,depth=inspect(cnn,reg,batch,label,device,False); results.append(fp)
        if device=='cuda':
            amp,amp_mask,amp_depth=inspect(cnn,reg,batch,label,device,True)
            require(torch.equal(mask,amp_mask),'AMP changed geometric support')
            amp['support_identical_to_fp32']=True
            delta=(amp_depth-depth).abs().masked_select(mask.any(2))
            amp['depth_mae_vs_fp32']=delta.mean().item(); amp['depth_max_abs_difference_vs_fp32']=delta.max().item()
            amp['depth_mean_relative_difference_vs_fp32']=(delta/depth[mask.any(2)]).mean().item()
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
    paths=['src/mechanical3d/models/depth_decoder.py','src/mechanical3d/models/cost_regularizer.py','src/mechanical3d/models/cost_volume.py','src/mechanical3d/models/feature_extractor.py','src/mechanical3d/geometry/plane_sweep.py','tests/test_depth_decoder.py','scripts/smoke_depth_decoder.py']
    report={'status':'depth_decoder_real_input_smoke_complete','device':device,'torch':str(torch.__version__),'cuda_version':torch.version.cuda,'gpu':torch.cuda.get_device_name(0) if device=='cuda' else None,'seed':2026,'cnn_parameters':sum(p.numel() for p in cnn.parameters()),'decoder_parameters':sum(p.numel() for p in DepthDecoder().parameters()),'regularizer_parameters':sum(p.numel() for p in reg.parameters()),'total_trainable_parameters':sum(p.numel() for net in nets for p in net.parameters() if p.requires_grad),'file_sha256':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},'samples':results,'weights_and_buffers_unchanged':unchanged,'pretrained_weights_used':False,'skoltech_reference_targets_loaded':False,'training_performed':False,'caveats':'Random weights, three samples, artificial dimensionless gradient objective. uCO3D train loader reads pseudo-targets but never passes them to model. Native quarter-resolution inverse-depth regression; supported envelope is not a guarantee of visibility or accuracy. Probabilities are uncalibrated. No full-resolution upsampling. CUDA peak is not full training VRAM.'}
    dest=ROOT/'outputs/mechanical_mvs_core_v1/depth_decoder_smoke.json'; dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix('.tmp'); tmp.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8'); tmp.replace(dest)
    print(json.dumps(report,indent=2)); print('REPORT:',dest)

if __name__=='__main__': main()
