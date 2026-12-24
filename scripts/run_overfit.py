"""Four fixed TRAIN triplets, fresh weights, no validation/test/reference targets."""
import argparse,json,sys,time,hashlib
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT),str(ROOT/'scripts')]
import torch
from mechanical3d.models.mvs import MechanicalMVS
from mechanical3d.training.trainer import Trainer
from mechanical3d.training.losses import KEYS
from mechanical3d.training.overfit import depth_metrics,summarize,assess
from smoke_trainer import actual_batches,synthetic_batches,sha,need,snapshot,difference

@torch.no_grad()
def evaluate(tr,batches,expected=None):
    tr.model.eval(); rows=[]; masks=[]
    for i,b in enumerate(batches):
        a={k:b[k].to(tr.device) for k in KEYS}
        # FP32 at each evaluation, including initial and final. Identical comparison set.
        o=tr.model(**a); y=b['depth_ref_pseudo'].to(tr.device); w=b['supervision_weight'].to(tr.device)
        mask=o.valid.cpu(); hypotheses=o.native.hypothesis_valid.cpu()
        if expected is not None:
            need(torch.equal(mask,expected[i][0]) and torch.equal(hypotheses,expected[i][1]),'Prediction support changed during diagnostic')
        masks.append((mask,hypotheses))
        r=depth_metrics(o.depth,o.valid,y,w)
        # Uniform distribution over supported hypotheses, same inverse-depth decoder.
        m=o.native.hypothesis_valid; inv=a['depth_values'].float().reciprocal()[:,None,:,None,None]
        q=(m*inv).sum(2)/m.sum(2).clamp_min(1)
        z=torch.where(o.native.valid,torch.where(o.native.valid,q,torch.ones_like(q)).reciprocal(),torch.zeros_like(q))
        z=z.repeat_interleave(4,-2).repeat_interleave(4,-1).masked_fill(~o.valid,0)
        r['uniform_baseline']=depth_metrics(z,o.valid,y,w); rows.append(r)
    return dict(macro=summarize(rows),uniform_baseline=summarize([r['uniform_baseline'] for r in rows]),samples=rows),masks

def atomic_json(path,obj):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8'); tmp.replace(path)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--synthetic',action='store_true'); p.add_argument('--fp32',action='store_true'); args=p.parse_args()
    need(Path.cwd().resolve()==ROOT,'Run from project root'); torch.set_num_threads(min(4,torch.get_num_threads()))
    cfg=json.loads((ROOT/'configs/overfit_v1.json').read_text(encoding='utf-8')); c=cfg['trainer']; epochs=2 if args.synthetic else cfg['epochs']; every=1 if args.synthetic else cfg['evaluate_every']
    need(type(epochs)==int and epochs>0 and type(every)==int and every>0 and c['accumulation']==2,'Invalid diagnostic schedule')
    device='cuda' if torch.cuda.is_available() else 'cpu'; amp=device=='cuda' and not args.fp32
    if not args.synthetic:
        # Reuse the exact audited loader selection; it checks the frozen release and validated losses files.
        need(sha(ROOT/'src/mechanical3d/training/trainer.py')=='a92f85c652eb90c1ed3c8567ba60efef0a9922bc4d602694555662de0c56e4d2','Trainer bytes changed')
        need(sha(ROOT/'scripts/smoke_trainer.py')=='31ae9e7a293999b4052cac9eaacb30325fd3151252e8e5381f0de908f2ffb3ae','Smoke trainer bytes changed')
    batches,ids,prov=synthetic_batches() if args.synthetic else actual_batches()
    need(len(batches)==4,'Expected four fixed batches')
    if not args.synthetic: need(len({i['sequence_id'] for i in ids})==4,'Expected distinct sequences')
    paths=[*sorted((ROOT/'src/mechanical3d').rglob('*.py')),ROOT/'configs/overfit_v1.json',Path(__file__),ROOT/'tests/test_overfit.py',ROOT/'scripts/smoke_trainer.py']
    prov.update(samples=ids,synthetic=args.synthetic,configuration=cfg,effective_epochs=epochs,torch=str(torch.__version__),gpu=torch.cuda.get_device_name(0) if device=='cuda' else None,file_sha256={str(x.relative_to(ROOT)).replace('\\','/'):sha(x) for x in paths})
    dest=ROOT/'outputs/mechanical_mvs_core_v1'/('overfit_synthetic' if args.synthetic else 'overfit_v1')/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'); dest.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(c['seed']); tr=Trainer(MechanicalMVS().to(device),amp=amp,config=c); need(sum(p.numel() for p in tr.model.parameters())==40241,'Parameter count changed')
    initial_weights=snapshot(tr.model); initial,masks=evaluate(tr,batches); history=[dict(epoch=0,optimizer_steps=0,**initial)]
    tr.save(dest/'initial.pt',prov); atomic_json(dest/'history.json',history); print(json.dumps(dict(epoch=0,**initial['macro'],uniform_baseline=initial['uniform_baseline']),allow_nan=False),flush=True)
    peak_alloc=peak_reserved=0; start=time.perf_counter(); train_log=dest/'windows.jsonl'
    for epoch in range(1,epochs+1):
        # Same four triplets in the same order on every epoch. No stochastic data augmentation.
        for j in (0,2):
            if device=='cuda': torch.cuda.reset_peak_memory_stats()
            r=tr.train_window(batches[j:j+2])
            if device=='cuda':
                torch.cuda.synchronize(); peak_alloc=max(peak_alloc,torch.cuda.max_memory_allocated()); peak_reserved=max(peak_reserved,torch.cuda.max_memory_reserved())
            with train_log.open('a',encoding='utf-8') as f: f.write(json.dumps(dict(epoch=epoch,**r),allow_nan=False)+'\n')
            need(r['accepted']==2 and r['updated'] and not r['overflow'],f'Incomplete optimizer window {tr.windows}; inspect windows.jsonl')
        if epoch%every==0 or epoch==epochs:
            result,_=evaluate(tr,batches,masks); history.append(dict(epoch=epoch,optimizer_steps=tr.steps,**result)); atomic_json(dest/'history.json',history)
            tr.save(dest/'latest.pt',prov)
            print(json.dumps(dict(epoch=epoch,optimizer_steps=tr.steps,**result['macro'],peak_cuda_allocated_bytes=peak_alloc if device=='cuda' else None),allow_nan=False),flush=True)
    final=history[-1]; gate=assess(initial['macro'],final['macro'],min_supervised=cfg['min_supervised_reduction'],min_absrel=cfg['min_absrel_reduction']); changed=difference(initial_weights,snapshot(tr.model)); need(changed>0,'No weight update')
    need(tr.steps==epochs*2 and tr.empty==0 and tr.overflows==0,'Unexpected training counters')
    report=dict(status='mechanical_mvs_overfit_synthetic_complete' if args.synthetic else 'mechanical_mvs_overfit_complete',diagnostic_gate=gate,overfit_passed=None if args.synthetic else gate['passed'],device=device,amp=amp,config=cfg,provenance=prov,total_trainable_parameters=40241,unique_train_triplets=0 if args.synthetic else 4,epochs=epochs,optimizer_steps=tr.steps,empty_microbatches=tr.empty,overflows=tr.overflows,initial=initial,final=final,history=history,support_identical=True,max_weight_change=changed,peak_cuda_allocated_bytes=peak_alloc if device=='cuda' else None,peak_cuda_reserved_bytes=peak_reserved if device=='cuda' else None,elapsed_seconds=time.perf_counter()-start,checkpoint_sha256={n:sha(dest/n) for n in ('initial.pt','latest.pt')},training_performed=True,diagnostic_only=True,pretrained_weights_used=False,validation_or_test_targets_loaded=False,skoltech_reference_targets_loaded=False,caveats='Fixed four train triplets, pseudo-targets not metric ground truth. Macro averages weight each sample equally; metrics only on fixed intersection of positive supervision and prediction support; coverage reported. FP32 evaluation; AMP training on CUDA. Uniform supported inverse-depth baseline. Gate is provisional engineering diagnostic, not scientific accuracy or generalization. No occlusion-aware geometry. Native quarter-resolution prediction. Diagnostic checkpoints must not initialize formal experiments. No resume CLI for this short diagnostic; trainer checkpoints include optimizer and RNG.')
    atomic_json(dest/'report.json',report); print(json.dumps({k:v for k,v in report.items() if k not in ('history','provenance','initial','final')},indent=2,allow_nan=False)); print('REPORT:',dest/'report.json')
if __name__=='__main__': main()
