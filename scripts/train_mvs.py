"""First full uCO3D experiment. Epoch-boundary restart; no Test or Skoltech targets."""
import argparse, hashlib, json, math, random, sys, time, uuid
from datetime import datetime, timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT),str(ROOT/'scripts')]
import torch
from torch.utils.data import DataLoader
from mechanical3d.models.mvs import MechanicalMVS
from mechanical3d.training.trainer import Trainer
from mechanical3d.training.losses import KEYS
from smoke_trainer import synthetic_batches,sha,need,snapshot,difference


def write(path,data):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8'); tmp.replace(path)

def read(path): return json.loads(path.read_text(encoding='utf-8'))
def digest(data): return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def metrics(z,y,m):
    z=z[m].double(); y=y[m].double(); n=z.numel()
    if not n:return dict(count=0,absrel=None,rmse_relative=None,rmse_camera_units=None,delta_125=None)
    need(bool(torch.isfinite(z).all() and (z>0).all() and torch.isfinite(y).all() and (y>0).all()),'Bad metric depth')
    rel=(z-y).abs()/y
    return dict(count=n,absrel=float(rel.mean()),rmse_relative=float(rel.square().mean().sqrt()),rmse_camera_units=float((z-y).square().mean().sqrt()),delta_125=float((torch.maximum(z/y,y/z)<1.25).double().mean()))

def summarize(rows,key):
    good=[r[key] for r in rows if r[key]['count']]
    return dict(samples=len(rows),nonempty_samples=len(good),valid_predictions=sum(r['count'] for r in good),**{k:sum(r[k] for r in good)/len(good) if good else None for k in ('absrel','rmse_relative','delta_125')})

@torch.no_grad()
def evaluate(tr,batches,check):
    tr.model.eval(); rows=[]; masks=hashlib.sha256()
    for i,b in enumerate(batches):
        check(b,'val'); a={k:b[k].to(tr.device) for k in KEYS}
        y=b['depth_ref_pseudo'].to(tr.device); target=b['valid_mask'].to(tr.device); inside=b['in_range_mask'].to(tr.device)
        o=tr.model(**a); m=target&o.valid
        masks.update(o.valid.cpu().contiguous().numpy().tobytes()); masks.update(o.native.hypothesis_valid.cpu().contiguous().numpy().tobytes()); masks.update(target.cpu().contiguous().numpy().tobytes()); masks.update(inside.cpu().contiguous().numpy().tobytes())
        h=o.native.hypothesis_valid; inv=a['depth_values'].float().reciprocal()[:,None,:,None,None]
        q=(h*inv).sum(2)/h.sum(2).clamp_min(1); q=torch.where(o.native.valid,q,torch.ones_like(q))
        z=q.reciprocal().repeat_interleave(4,-2).repeat_interleave(4,-1).masked_fill(~o.valid,0)
        rows.append(dict(index=i,sequence_id=b['sequence_id'][0],frame_numbers=b['frame_numbers'][0].tolist(),target_pixels=int(target.sum()),in_range_target_pixels=int(inside.sum()),prediction_target_pixels=int(m.sum()),in_range_prediction_pixels=int((m&inside).sum()),model=metrics(o.depth,y,m),uniform=metrics(z,y,m),model_in_range=metrics(o.depth,y,m&inside),uniform_in_range=metrics(z,y,m&inside)))
    need(bool(rows),'Empty validation'); total=sum(r['target_pixels'] for r in rows); covered=sum(r['prediction_target_pixels'] for r in rows)
    need(total>0 and covered>0,'No evaluable validation pixels')
    summary={k:summarize(rows,k) for k in ('model','uniform','model_in_range','uniform_in_range')}
    summary.update(target_pixels=total,prediction_target_pixels=covered,coverage=covered/total,in_range_target_pixels=sum(r['in_range_target_pixels'] for r in rows),in_range_prediction_pixels=sum(r['in_range_prediction_pixels'] for r in rows),empty_target_samples=sum(r['target_pixels']==0 for r in rows),empty_intersection_samples=sum(r['prediction_target_pixels']==0 for r in rows),support_sha256=masks.hexdigest())
    return summary,rows

def chunks(it,n):
    window=[]
    for b in it:
        window.append(b)
        if len(window)==n: yield window; window=[]
    if window:yield window

def open_data(synthetic):
    if synthetic:
        train,_,_=synthetic_batches(); val=[]
        for i,b in enumerate(train):
            b=dict(b); b['sequence_id']=[f'synthetic_train_{i}']; b['frame_numbers']=torch.tensor([[0,1,2]]); train[i]=b
            v={k:x.clone() for k,x in b.items() if torch.is_tensor(x)}; v['images']=v['images'].flip(-1); v['sequence_id']=[f'synthetic_val_{i}']; v['valid_mask']=v['supervision_weight']>0; v['in_range_mask']=v['valid_mask'].clone(); val.append(v)
        return train,val,lambda b,s:None,lambda:None,dict(synthetic=True,train_count=len(train),val_count=len(val))
    release=ROOT/'outputs/mechanical_mvs_uco3d_release_v1/release.json'
    need(sha(release)=='8d70fba1a7c45fd4ee60d1a5412c715e7e6004f6d5228b89905df3c0e0c8036e','Frozen release changed')
    need(sha(ROOT/'mechanical_mvs_dataset_v2.py')=='a0e1fde8308a6df88052e60b5e3dcd73aff2e9a7e07bdeb7d4e19f774dfcb6cb','Loader changed')
    reportpath=ROOT/'outputs/mechanical_mvs_core_v1/losses_smoke.json'; report=read(reportpath)
    need(report['status']=='mechanical_mvs_losses_smoke_complete' and report['training_performed'] is False,'Missing loss validation')
    for name,h in report['file_sha256'].items():need(sha(ROOT/name)==h,'Validated file changed: '+name)
    need(sha(ROOT/'src/mechanical3d/training/trainer.py')=='a92f85c652eb90c1ed3c8567ba60efef0a9922bc4d602694555662de0c56e4d2','Trainer changed')
    import mechanical_mvs_dataset_v2 as u
    rows=u.read_indices('extended_all'); tr,va=rows['train'],rows['val']; ids=lambda rs:{r['sequence_id'] for r in rs}
    need((len(tr),len(va),len(ids(tr)),len(ids(va)))==(3372,449,269,28),'Frozen counts mismatch')
    need(not ids(tr)&ids(va) and not (ids(tr)|ids(va))&ids(rows['test']),'Split overlap')
    need(all(r['split']=='train' for r in tr) and all(r['split']=='val' for r in va),'Split labels mismatch')
    a=u.MechanicalMVSDataset('train',tr); b=u.MechanicalMVSDataset('val',va,val_targets=True)
    def close():a.close(); b.close()
    return a,b,lambda batch,split:u.check_batch(batch,split,val_targets=True),close,dict(synthetic=False,train_count=len(tr),val_count=len(va),train_sequences=len(ids(tr)),val_sequences=len(ids(va)),train_rows_sha256=digest(tr),val_rows_sha256=digest(va),uco3d_release_sha256=sha(release),loader_sha256=sha(ROOT/'mechanical_mvs_dataset_v2.py'),loss_report_sha256=sha(reportpath))

def batches(ds,indices,synthetic):
    if synthetic:return (ds[i] for i in indices)
    return DataLoader(ds,batch_size=1,sampler=list(indices),num_workers=0)

def committed(dest):
    epochs=sorted(p for p in dest.glob('epoch_[0-9][0-9][0-9]') if p.is_dir())
    need([p.name for p in epochs]==[f'epoch_{i:03d}' for i in range(len(epochs))],'Noncontiguous epochs')
    out=[]
    for p in epochs:
        r=read(p/'summary.json'); need(r['epoch']==int(p.name[-3:]) and sha(p/'checkpoint.pt')==r['checkpoint_sha256'],'Checkpoint integrity failure')
        out.append(r)
    return out

def main():
    p=argparse.ArgumentParser(); p.add_argument('--synthetic',action='store_true'); p.add_argument('--fp32',action='store_true'); p.add_argument('--resume',type=Path); p.add_argument('--stop-after',type=int); args=p.parse_args()
    need(Path.cwd().resolve()==ROOT,'Run from project root'); torch.set_num_threads(min(4,torch.get_num_threads()))
    cfg=read(ROOT/'configs/train_v1.json'); c=cfg['trainer']; epochs=2 if args.synthetic else cfg['epochs']; stop=epochs if args.stop_after is None else args.stop_after
    need(type(epochs)==int and 1<=epochs<=999 and 0<=stop<=epochs and cfg['log_every_windows']>0,'Invalid epoch schedule')
    device='cuda' if torch.cuda.is_available() else 'cpu'; amp=device=='cuda' and not args.fp32
    train,val,check,close,prov=open_data(args.synthetic)
    try:
        paths=[*sorted((ROOT/'src/mechanical3d').rglob('*.py')),Path(__file__),ROOT/'configs/train_v1.json',ROOT/'scripts/smoke_trainer.py']
        prov.update(config=cfg,effective_epochs=epochs,torch=str(torch.__version__),device=device,amp=amp,gpu=torch.cuda.get_device_name(0) if device=='cuda' else None,file_sha256={x.relative_to(ROOT).as_posix():sha(x) for x in paths})
        base=ROOT/'outputs/mechanical_mvs_core_v1'/('train_synthetic_v1' if args.synthetic else 'train_v1'); dest=args.resume.resolve() if args.resume else base/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
        torch.manual_seed(c['seed']); tr=Trainer(MechanicalMVS().to(device),amp=amp,config=c); need(sum(p.numel() for p in tr.model.parameters())==40241,'Parameter count changed')
        if args.resume:
            need(dest.is_relative_to(base.resolve()) and read(dest/'provenance.json')==prov,'Resume provenance mismatch'); hist=committed(dest); need(bool(hist),'No committed checkpoint')
            tr.restore(dest/f'epoch_{hist[-1]["epoch"]:03d}'/'checkpoint.pt',prov)
        else:
            dest.mkdir(parents=True,exist_ok=False); write(dest/'provenance.json',prov); hist=[]
        print('RUN:',dest,flush=True)
        initial_epoch=0 if not hist else hist[-1]['epoch']+1
        for epoch in range(initial_epoch,stop+1):
            stage=dest/f'.epoch_{epoch:03d}_{uuid.uuid4().hex}.pending'; stage.mkdir(); start=time.perf_counter(); stats=dict(windows=0,accepted=0,empty=0,overflows=0,updates=0,target_pixels=0,supervised_pixels=0,peak_cuda_allocated_bytes=0,peak_cuda_reserved_bytes=0); terms={k:dict(numerator=0.,denominator=0.,count=0) for k in ('supervised','geometry','smoothness')}; totals=[]
            if epoch:
                order=list(range(len(train))); random.Random(c['seed']+epoch).shuffle(order)
                with (stage/'windows.jsonl').open('w',encoding='utf-8') as f:
                    for window in chunks(batches(train,order,args.synthetic),c['accumulation']):
                        for b in window:check(b,'train')
                        if device=='cuda':torch.cuda.reset_peak_memory_stats()
                        r=tr.train_window(window); stats['windows']+=1; stats['accepted']+=r['accepted']; stats['empty']+=r['empty']; stats['overflows']+=int(r['overflow']); stats['updates']+=int(r['updated'])
                        for row in r['microbatches']:
                            stats['target_pixels']+=row['target_pixels']; stats['supervised_pixels']+=row['terms']['supervised']['count']
                            if row['used']:
                                totals.append(row['total'])
                                for k,t in row['terms'].items():
                                    for field in terms[k]:terms[k][field]+=t[field]
                        if device=='cuda':
                            stats['peak_cuda_allocated_bytes']=max(stats['peak_cuda_allocated_bytes'],torch.cuda.max_memory_allocated()); stats['peak_cuda_reserved_bytes']=max(stats['peak_cuda_reserved_bytes'],torch.cuda.max_memory_reserved())
                        f.write(json.dumps(r,allow_nan=False)+'\n'); f.flush()
                        if stats['windows']%cfg['log_every_windows']==0:print(json.dumps(dict(epoch=epoch,window=stats['windows'],windows_total=math.ceil(len(train)/c['accumulation']),optimizer_steps=tr.steps,mean_accepted_loss=sum(totals)/len(totals) if totals else None,empty=stats['empty'],overflows=stats['overflows'])),flush=True)
                need(stats['accepted']+stats['empty']==len(train) and stats['updates']>0,'Incomplete training epoch')
            validation,rows=evaluate(tr,batches(val,range(len(val)),args.synthetic),check)
            if hist:need(validation['support_sha256']==hist[0]['validation']['support_sha256'],'Validation support changed')
            train_summary=dict(**stats,mean_accepted_microbatch_loss=sum(totals)/len(totals) if totals else None,terms={k:dict(**t,pooled_loss=t['numerator']/t['denominator'] if t['denominator'] else None) for k,t in terms.items()}) if epoch else None
            write(stage/'validation_samples.json',rows); tr.save(stage/'checkpoint.pt',prov)
            record=dict(epoch=epoch,optimizer_steps=tr.steps,training=train_summary,validation=validation,elapsed_seconds=time.perf_counter()-start,checkpoint_sha256=sha(stage/'checkpoint.pt'))
            write(stage/'summary.json',record); stage.rename(dest/f'epoch_{epoch:03d}'); hist.append(record); write(dest/'history.json',hist)
            print(json.dumps(dict(epoch=epoch,optimizer_steps=tr.steps,train=train_summary,validation=validation),allow_nan=False),flush=True)
        need(bool(hist),'No epoch available'); trained=[r for r in hist if r['epoch']>0]; best=min(trained,key=lambda r:r['validation']['model']['absrel']) if trained else hist[0]; last=hist[-1]; v=best['validation']; initial=hist[0]['validation']; full=last['epoch']==epochs
        report=dict(status=('mechanical_mvs_train_synthetic_complete' if args.synthetic else 'mechanical_mvs_train_v1_complete') if full else 'mechanical_mvs_training_paused_at_epoch_boundary',synthetic=args.synthetic,completed_epochs=last['epoch'],planned_epochs=epochs,optimizer_steps=tr.steps,empty_microbatches=tr.empty,overflows=tr.overflows,total_trainable_parameters=40241,initial_validation=initial,best_epoch=best['epoch'],best_validation=v,best_checkpoint=str(dest/f'epoch_{best["epoch"]:03d}'/'checkpoint.pt'),last_validation=last['validation'],beats_uniform_baseline=v['model']['absrel']<v['uniform']['absrel'],improved_over_initial=v['model']['absrel']<initial['model']['absrel'],training_performed=tr.steps>0,pretrained_weights_used=False,test_targets_loaded=False,skoltech_reference_targets_loaded=False,validation_targets_loaded=not args.synthetic,provenance=prov,caveats='Epoch-boundary resume only; interrupted pending directories retained. Pseudo-depth validation, macro triplet metrics on fixed target/prediction intersection, out-of-range targets included in primary metric; raw RMSE not comparable across scene scales. No calibrated metric accuracy. Equal-weight accepted microbatch accumulation. Best trained epoch selected by validation AbsRel; not a held-out test. No occlusion-aware geometry. CUDA not bitwise deterministic.')
        write(dest/'report.json',report); print(json.dumps({k:v for k,v in report.items() if k!='provenance'},indent=2,allow_nan=False),flush=True); print('REPORT:',dest/'report.json',flush=True)
    finally:close()
if __name__=='__main__':main()
