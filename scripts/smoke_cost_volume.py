"""Real-loader CNN + masked cost volume smoke. No optimizer or target loss."""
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
from mechanical3d.geometry.plane_sweep import require


def inspect(net,batch,label,device,amp):
    images,K,R,t,d,support=(batch[k].to(device) for k in ('images','intrinsics','rotations','translations','depth_values','image_support'))
    images,K,R,t,d=(a.float() for a in (images,K,R,t,d))
    require(images.shape==(1,3,3,192,256) and d.shape==(1,32),'Unexpected loader dimensions')
    net.zero_grad(set_to_none=True)
    if device=='cuda': torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    with torch.autocast(device_type=device,enabled=amp,dtype=torch.float16 if device=='cuda' else torch.bfloat16):
        level=net(images,support,K)['fused']
        a=MaskedCostVolume()(level,R,t,d)
        costs=a.volume[:,:-1]
        require(a.volume.shape==(1,17,32,48,64) and a.volume.dtype==torch.float32,'Unexpected cost volume')
        require(torch.isfinite(a.volume).all().item() and (costs>=0).all().item(),'Nonfinite or negative costs')
        require(torch.equal(a.valid,a.source_count>0),'Invalid count mask')
        require(torch.equal(a.volume[:,-1:],a.source_count.float()/2),'Invalid support channel')
        require(not costs.masked_select(~a.valid.expand_as(costs)).count_nonzero().item(),'Invalid costs not zero')
        n=int(a.valid.sum().item()); require(n>0,'No valid hypotheses')
        # Artificial gradient objective only. No targets and no weight update.
        loss=costs.sum()/(n*costs.shape[1])
    loss.backward()
    gradients={}
    for name,p in net.named_parameters():
        require(p.grad is not None and torch.isfinite(p.grad).all().item(),'Missing/nonfinite gradient '+name)
    for name in ('half_stage','quarter_stage','eighth_stage','fusion'):
        g=sum(p.grad.abs().sum().item() for p in getattr(net,name).parameters()); require(g>0,'No gradient to '+name); gradients[name]=g
    count=a.source_count.detach(); hist=[int((count==i).sum().item()) for i in range(3)]
    supported_pixels=level.support[:,0]; ref_n=int(supported_pixels.sum().item())
    covered_pixels=int(a.valid.any(dim=2).sum().item())
    require(ref_n>0 and covered_pixels<=ref_n,'Invalid reference coverage')
    result={'sample':label,'precision':'amp_fp16' if amp else 'fp32','shape':list(a.volume.shape),'source_count_histogram':dict(zip(('0','1','2'),hist)), 'valid_voxel_fraction':n/count.numel(),'valid_source_projections':int(count.sum().item()),'reference_supported_pixels':ref_n,'reference_pixels_with_any_hypothesis':covered_pixels,'reference_coverage':covered_pixels/ref_n,'mean_valid_cost':loss.item(),'gradient_l1_by_stage':gradients,'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated() if device=='cuda' else None}
    print(json.dumps(result,allow_nan=False),flush=True)
    return result


def main():
    require(Path.cwd().resolve()==ROOT,'Run from Mechanical3D root')
    import mechanical_mvs_dataset_v2 as u
    import skoltech3d_mvs_dataset as s
    torch.set_num_threads(min(4,torch.get_num_threads())); torch.manual_seed(2026)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    net=MultiScaleFeatureExtractor().to(device)
    before={k:v.detach().clone() for k,v in net.state_dict().items()}
    rows=u.read_indices('extended_all'); results=[]
    def check(b,label):
        results.append(inspect(net,b,label,device,False))
        if device=='cuda':
            amp=inspect(net,b,label,device,True)
            require(amp['source_count_histogram']==results[-1]['source_count_histogram'],'AMP changed geometric support')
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
    unchanged=all(torch.equal(v,before[k]) for k,v in net.state_dict().items()); require(unchanged,'Unexpected parameter/buffer update')
    paths=['src/mechanical3d/models/cost_volume.py','src/mechanical3d/models/feature_extractor.py','src/mechanical3d/geometry/plane_sweep.py','tests/test_cost_volume.py','scripts/smoke_cost_volume.py']
    report={'status':'cost_volume_real_input_smoke_complete','device':device,'torch':str(torch.__version__),'cuda_version':torch.version.cuda,'gpu':torch.cuda.get_device_name(0) if device=='cuda' else None,'seed':2026,'cnn_parameters':sum(p.numel() for p in net.parameters()),'cost_volume_parameters':0,'file_sha256':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},'samples':results,'weights_and_buffers_unchanged':unchanged,'pretrained_weights_used':False,'skoltech_reference_targets_loaded':False,'training_performed':False,'caveats':'Three inputs; random features and artificial scalar for gradient test. uCO3D loader reads pseudo targets, not passed into CNN or cost volume. Counts indicate geometric support, not visibility. Zero cost with zero support is invalid. Peak allocated memory is not full training VRAM.'}
    dest=ROOT/'outputs/mechanical_mvs_core_v1/cost_volume_smoke.json'; dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix('.tmp'); tmp.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8'); tmp.replace(dest)
    print(json.dumps(report,indent=2)); print('REPORT:',dest)

if __name__=='__main__': main()
