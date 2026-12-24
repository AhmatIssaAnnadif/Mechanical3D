"""Two optimizer windows, then replay second window from local checkpoint.
Train split only. Smoke checkpoints are NOT final trained models.
"""
import argparse, hashlib, json, sys, time
from pathlib import Path
from datetime import datetime, timezone
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
import torch
from torch.utils.data import DataLoader
from mechanical3d.models.mvs import MechanicalMVS
from mechanical3d.training.trainer import Trainer


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def need(ok,msg):
    if not ok: raise RuntimeError(msg)
def snapshot(model): return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
def difference(a,b):
    return max((a[k].float()-b[k].float()).abs().max().item() for k in a)
def timed(tr,batches):
    gpu=tr.device.type=='cuda'
    if gpu: torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter(); r=tr.train_window(batches)
    if gpu: torch.cuda.synchronize()
    r['elapsed_seconds']=time.perf_counter()-start
    r['peak_cuda_allocated_bytes']=torch.cuda.max_memory_allocated() if gpu else None
    r['peak_cuda_reserved_bytes']=torch.cuda.max_memory_reserved() if gpu else None
    print(json.dumps(r,allow_nan=False),flush=True); return r

def actual_batches():
    import mechanical_mvs_dataset_v2 as u
    release=ROOT/'outputs/mechanical_mvs_uco3d_release_v1/release.json'
    need(sha(release)=='8d70fba1a7c45fd4ee60d1a5412c715e7e6004f6d5228b89905df3c0e0c8036e','uCO3D release changed')
    report=json.loads((ROOT/'outputs/mechanical_mvs_core_v1/losses_smoke.json').read_text(encoding='utf-8'))
    need(report['status']=='mechanical_mvs_losses_smoke_complete' and report['training_performed'] is False,'Loss smoke missing')
    for name,digest in report['file_sha256'].items(): need(sha(ROOT/name)==digest,'Validated file changed: '+name)
    rows=u.read_indices('extended_all')['train']; need(len(rows)==3372,'Training count mismatch')
    groups={}; seen=set()
    for origin in ('base','debug'):
        groups[origin]=[]
        for r in rows:
            if r['origin']==origin and r['sequence_id'] not in seen:
                need(r['split']=='train','Nontrain row'); groups[origin].append(r); seen.add(r['sequence_id'])
                if len(groups[origin])==2: break
        need(len(groups[origin])==2,'Not enough distinct train sequences')
    selected=[groups[o][i] for i in range(2) for o in ('base','debug')]
    ds=u.MechanicalMVSDataset('train',selected,val_targets=True); batches=[]; identities=[]
    try:
        for b in DataLoader(ds,batch_size=1,num_workers=0,shuffle=False):
            u.check_batch(b,'train',val_targets=True); batches.append(b); identities.append(dict(sequence_id=b['sequence_id'][0],origin=b['origin'][0],frame_numbers=b['frame_numbers'][0].tolist()))
    finally: ds.close()
    return batches, identities,dict(uco3d_release_sha256=sha(release),loader_sha256=sha(ROOT/'mechanical_mvs_dataset_v2.py'),loss_report_sha256=sha(ROOT/'outputs/mechanical_mvs_core_v1/losses_smoke.json'))

def synthetic_batches():
    sys.path.insert(0,str(ROOT/'tests')); from test_mvs import inputs
    torch.manual_seed(42); batches=[]
    for i in range(4):
        b=inputs(full=False); h,w=b['images'].shape[-2:]; b['depth_ref_pseudo']=torch.full((1,1,h,w),1.8+i*.1); b['supervision_weight']=b['image_support'][:,0].float(); batches.append(b)
    return batches,[{'synthetic':i} for i in range(4)],{}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--fp32',action='store_true'); p.add_argument('--synthetic',action='store_true'); args=p.parse_args()
    need(Path.cwd().resolve()==ROOT,'Run from Mechanical3D root')
    torch.set_num_threads(min(4,torch.get_num_threads()))
    config=json.loads((ROOT/'configs/trainer_smoke_v1.json').read_text(encoding='utf-8')); need(config['accumulation']==2,'Smoke requires two microbatches per window')
    device='cuda' if torch.cuda.is_available() else 'cpu'; amp=device=='cuda' and not args.fp32
    batches,identities,provenance=synthetic_batches() if args.synthetic else actual_batches()
    files=['src/mechanical3d/training/trainer.py','scripts/smoke_trainer.py','configs/trainer_smoke_v1.json','tests/test_trainer.py','src/mechanical3d/training/losses.py','src/mechanical3d/models/mvs.py']
    provenance.update(samples=identities,synthetic=args.synthetic,torch=str(torch.__version__),gpu=torch.cuda.get_device_name(0) if device=='cuda' else None,file_sha256={k:sha(ROOT/k) for k in files})
    # Local output only, unique run directory. Never overwrite a previous run.
    dest=ROOT/'outputs/mechanical_mvs_core_v1'/('trainer_synthetic' if args.synthetic else 'trainer_smoke')/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'); dest.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(config['seed']); model=MechanicalMVS().to(device); tr=Trainer(model,amp=amp,config=config); initial=snapshot(model)
    need(sum(p.numel() for p in model.parameters())==40241,'Unexpected parameter count')
    first=timed(tr,batches[:2]); need(first['updated'] and first['accepted']==2,'First window not fully successful'); after1=snapshot(model); need(difference(initial,after1)>0,'Weights unchanged')
    ckpt=dest/'step_0001.pt'; tr.save(ckpt,provenance); digest=sha(ckpt)
    second=timed(tr,batches[2:]); need(second['updated'] and second['accepted']==2,'Second window not fully successful'); expected=snapshot(model); need(difference(after1,expected)>0,'Second step did not change weights')
    del tr,model
    if device=='cuda': torch.cuda.empty_cache()
    need(sha(ckpt)==digest,'Checkpoint changed'); resumed=Trainer(MechanicalMVS().to(device),amp=amp,config=config); resumed.restore(ckpt,provenance)
    need(resumed.steps==1 and resumed.microbatches==2 and difference(snapshot(resumed.model),after1)==0,'Restore mismatch')
    replay=timed(resumed,batches[2:]); need(replay['updated'] and resumed.steps==2 and replay['accepted']==2,'Replay unsuccessful'); final=snapshot(resumed.model)
    drift=difference(expected,final); loss_diff=max(abs(x['total']-y['total']) for x,y in zip(second['microbatches'],replay['microbatches']))
    # CUDA grid_sample backward may not be bitwise deterministic. Use explicit tolerance.
    need(drift<=1e-4 and loss_diff<=1e-4,'Checkpoint replay drift exceeds smoke tolerance')
    last=dest/'step_0002_smoke.pt'; resumed.save(last,provenance)
    report=dict(status='mechanical_mvs_trainer_synthetic_complete' if args.synthetic else 'mechanical_mvs_trainer_smoke_complete',device=device,amp=amp,config=config,provenance=provenance,total_trainable_parameters=40241,optimizer_steps=resumed.steps,unique_train_triplets=0 if args.synthetic else len(identities),windows=[first,second],replayed_window=replay,first_step_max_weight_change=difference(initial,after1),total_max_weight_change=difference(initial,final),checkpoint_replay_max_parameter_difference=drift,checkpoint_replay_max_loss_difference=loss_diff,checkpoint_replay_tolerance=1e-4,checkpoint_sha256={ckpt.name:digest,last.name:sha(last)},checkpoint_resume_passed=True,training_performed=True,smoke_only=True,pretrained_weights_used=False,validation_or_test_targets_loaded=False,skoltech_reference_targets_loaded=False,caveats='Two optimizer updates on the main trajectory, second update replayed for checkpoint verification. Equal weight per nonempty microbatch, not global pixel-weighted accumulation. Four fixed train triplets, not a learning or generalization benchmark. No full epoch, validation or LR tuning. CUDA replay tolerance is not a guarantee of bitwise determinism. Source geometry is not occlusion-aware. Smoke weights must not initialize formal experiments.')
    tmp=dest/'report.tmp'; tmp.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8'); tmp.replace(dest/'report.json'); print(json.dumps({k:v for k,v in report.items() if k not in ('windows','replayed_window','provenance')},indent=2),flush=True); print('REPORT:',dest/'report.json')
if __name__=='__main__': main()
