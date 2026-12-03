"""Exhaustive, resumable tensor audit of the frozen Mechanical3D V2 manifests.
Run beside mechanical_mvs_dataset_v2.py. No training, media edits, tensor cache,
view reselection or Test targets. A failed sequence is retried on the next run.
"""
import argparse
import csv
import hashlib
import json
import math
import platform
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs'
RUN = OUT / 'mechanical_mvs_tensor_audit_v1'
LOADER_SHA = 'a0e1fde8308a6df88052e60b5e3dcd73aff2e9a7e07bdeb7d4e19f774dfcb6cb'
COUNTS = {'train': 3372, 'val': 449, 'test': 397}
SEQ_COUNTS = {'train': 269, 'val': 28, 'test': 28}
BATCH_SIZE = 2


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(p):
    with p.open('rb') as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def load(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def atomic_json(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(p)


def signature(p):
    s = p.stat()
    return {'size': s.st_size, 'mtime_ns': s.st_mtime_ns}


def identity(r):
    return (r['sequence_id'], int(r['ref_frame']), int(r['src1']), int(r['src2']))


def row_info(r):
    return dict(sequence_id=r['sequence_id'], category=r['category'], split=r['split'],
                origin=r['origin'], domain_group=r['domain_group'],
                ref_frame=int(r['ref_frame']), src1=int(r['src1']), src2=int(r['src2']))


def build_config(m, data):
    import torch, numpy as np, cv2
    require({k:len(v) for k,v in data.items()} == COUNTS, 'Unexpected manifest counts')
    require({k:len({r['sequence_id'] for r in v}) for k,v in data.items()} == SEQ_COUNTS,
            'Unexpected sequence counts')
    dirs = {}
    for origin, root in m.ROOTS.items():
        dirs[origin] = {}
        for p in root.glob('*/*/*'):
            if p.is_dir() and len(p.name.split('-')) == 3 and all(x.isdigit() for x in p.name.split('-')):
                require(p.name not in dirs[origin], 'Duplicate media directory: '+p.name)
                dirs[origin][p.name] = p
    media = {}
    for split, rows in data.items():
        for r in rows:
            sid, origin = r['sequence_id'], r['origin']
            key = split + '/' + sid
            if key in media:
                continue
            p = dirs[origin][sid]
            require(p.parent.name == r['category'], 'Media category mismatch: '+sid)
            names = ['rgb_video.mp4','mask_video.mkv']
            if split != 'test': names.append('depth_maps.h5')
            media[key] = {str((p/n).relative_to(ROOT).as_posix()):signature(p/n) for n in names}
    return dict(variant='extended_all', counts=COUNTS, sequence_counts=SEQ_COUNTS,
                manifest_hashes=m.MANIFEST_HASHES, holdout_hashes=m.HASHES,
                split_sha256=m.EXPECTED_SPLIT, loader_sha256=sha(ROOT/'mechanical_mvs_dataset_v2.py'),
                runner_sha256=sha(Path(__file__)), batch_size=BATCH_SIZE, num_workers=0,
                test_targets_loaded=False, val_targets_loaded=True,
                versions=dict(python=platform.python_version(),torch=str(torch.__version__),
                              numpy=np.__version__,opencv=cv2.__version__),
                metadata=signature(m.ROOTS['base']/'metadata.sqlite'), media=media)


def inspect_batch(m, batch, split, rows):
    import torch
    info = m.check_batch(batch, split)
    require(info['samples']==len(rows), 'Batch count mismatch')
    inputs = m.model_inputs(batch)
    require(set(inputs)==set(m.MODEL_INPUT_KEYS), 'Unexpected model input keys')
    require(not set(inputs)&{'depth_ref_pseudo','confidence_weight','supervision_weight','valid_mask','in_range_mask'},
            'Target leaked into model inputs')
    floating = ('images','intrinsics','rotations','translations','extrinsics','projection_matrices','depth_values')
    boolean = ['foreground','image_support']
    if split != 'test':
        floating += ('depth_ref_pseudo',)
        boolean += ['valid_mask','in_range_mask']
    if split == 'train': floating += ('confidence_weight','supervision_weight')
    require(all(batch[k].dtype==torch.float32 for k in floating), 'Wrong float dtype')
    require(all(batch[k].dtype==torch.bool for k in boolean), 'Wrong mask dtype')
    require(batch['frame_numbers'].dtype==torch.int64, 'Wrong frame dtype')
    require((batch['images']>=-1e-5).all().item() and (batch['images']<=1.00001).all().item(), 'RGB outside [0,1]')
    K,R,t,E = (batch[k] for k in ('intrinsics','rotations','translations','extrinsics'))
    require((K[:,:,0,0]>0).all().item() and (K[:,:,1,1]>0).all().item(), 'Nonpositive focal length')
    require(torch.equal(E[:,:,:3,:3],R) and torch.equal(E[:,:,:3,3],t), 'Extrinsic blocks mismatch')
    require(torch.equal(E[:,:,3,:],torch.tensor([0.,0.,0.,1.],dtype=E.dtype).expand_as(E[:,:,3,:])), 'Invalid homogeneous row')
    require(batch['foreground'].flatten(2).any(2).all().item(), 'Empty input foreground')
    require(batch['image_support'].flatten(2).any(2).all().item(), 'Empty input support')
    require(torch.count_nonzero(batch['images'].masked_select(~batch['image_support'].expand_as(batch['images']))).item()==0,
            'Nonzero RGB outside support')
    result=[]
    for j,r in enumerate(rows):
        a = row_info(r)
        for k in ('sequence_id','category','origin','domain_group'):
            require(batch[k][j]==r[k], 'Batch provenance mismatch: '+k)
        require(tuple(batch['frame_numbers'][j].tolist())==identity(r)[1:], 'Frame order mismatch')
        lo,hi=float(r['depth_min']),float(r['depth_max'])
        planes=batch['depth_values'][j]
        expected=1./torch.linspace(1./lo,1./hi,32,dtype=torch.float64)
        require(torch.allclose(planes,expected.float(),rtol=1e-6,atol=0), 'Depth hypotheses changed')
        a['depth_min']=lo; a['depth_max']=hi
        if split != 'test':
            d=batch['depth_ref_pseudo'][j]; valid=batch['valid_mask'][j]; inside=batch['in_range_mask'][j]
            require(torch.equal(inside,valid & (d>=lo) & (d<=hi)), 'Incorrect interval mask')
            n=int(valid.sum()); covered=int(inside.sum())
            a.update(valid_pixels=n,in_range_pixels=covered,empty_target=(n==0),
                     valid_coverage=covered/n if n else None)
        if split == 'train':
            w=batch['confidence_weight'][j]; sw=batch['supervision_weight'][j]
            count=int((w>0).sum()); both=int((w==1).sum())
            weight=float(w.sum(dtype=torch.float64)); sup=float(sw.sum(dtype=torch.float64))
            require(count==int(r['confidence_pixels']) and both==int(r['both_sources_pixels']), 'Confidence count changed')
            require(weight>0 and sup>0, 'Empty supervision')
            cov=sup/weight
            require(math.isclose(cov,float(r['weighted_coverage']),abs_tol=1e-8,rel_tol=0), 'Weighted coverage changed')
            require(n==int(r['valid_pixels']) and math.isclose(a['valid_coverage'],float(r['valid_coverage']),abs_tol=1e-8,rel_tol=0), 'Valid support/coverage changed')
            a.update(confidence_pixels=count,both_sources_pixels=both,confidence_weight_sum=weight,
                     supervision_pixels=int((sw>0).sum()),supervision_weight_sum=sup,weighted_coverage=cov,
                     low_coverage_lt95=(cov<.95))
        result.append(a)
    return result


def valid_checkpoint(cp, split, sid, items, config_hash):
    require(cp['config_sha256']==config_hash and cp['split']==split and cp['sequence_id']==sid,
            'Checkpoint config/identity changed: '+sid)
    if cp['errors']: return False
    require([identity(r) for r in cp['rows']]==[identity(r) for r in items], 'Checkpoint rows mismatch: '+sid)
    require(all(r['split']==split and r['origin']==i['origin'] and r['category']==i['category'] and r['domain_group']==i['domain_group']
                for r,i in zip(cp['rows'],items)), 'Checkpoint provenance mismatch: '+sid)
    require(cp['batches']==math.ceil(len(items)/BATCH_SIZE), 'Checkpoint batch count mismatch')
    return True


def run_sequence(m, split, sid, items, config_hash):
    from torch.utils.data import DataLoader
    start=time.perf_counter(); rows=[]; errors=[]; batches=0; ds=None
    try:
        ds=m.MechanicalMVSDataset(split,items,val_targets=True)
        loader=DataLoader(ds,batch_size=BATCH_SIZE,shuffle=False,num_workers=0,drop_last=False)
        for batch in loader:
            expected=items[len(rows):len(rows)+len(batch['sequence_id'])]
            rows.extend(inspect_batch(m,batch,split,expected));batches+=1
        require(len(rows)==len(items), 'Sequence sample count mismatch')
    except Exception as exc:
        errors.append(dict(phase='load_or_check',type=type(exc).__name__,error=str(exc),
                           next_batch_refs=[r['ref_frame'] for r in items[len(rows):len(rows)+BATCH_SIZE]]))
    finally:
        if ds is not None:
            try: ds.close()
            except Exception as exc: errors.append(dict(phase='cleanup',type=type(exc).__name__,error=str(exc)))
    return dict(split=split,sequence_id=sid,config_sha256=config_hash,rows=rows,errors=errors,
                batches=batches,elapsed_seconds=time.perf_counter()-start)


def summary(rows):
    out=dict(samples=len(rows),sequences=len({r['sequence_id'] for r in rows}),
             by_domain=dict(Counter(r['domain_group'] for r in rows)))
    if rows and 'valid_pixels' in rows[0]:
        n=sum(r['valid_pixels'] for r in rows); c=sum(r['in_range_pixels'] for r in rows)
        out.update(valid_pixels=n,in_range_pixels=c,pixel_weighted_valid_coverage=c/n if n else None,
                   empty_targets=sum(r['empty_target'] for r in rows),
                   empty_target_refs=[dict(sequence_id=r['sequence_id'],ref_frame=r['ref_frame']) for r in rows if r['empty_target']])
    if rows and 'supervision_weight_sum' in rows[0]:
        w=sum(r['confidence_weight_sum'] for r in rows); sw=sum(r['supervision_weight_sum'] for r in rows)
        out.update(confidence_weight_sum=w,supervision_weight_sum=sw,global_weighted_coverage=sw/w,
                   zero_supervision_samples=sum(r['supervision_pixels']==0 for r in rows),
                   coverage_ge99=sum(r['weighted_coverage']>=.99 for r in rows),
                   coverage_ge95=sum(r['weighted_coverage']>=.95 for r in rows),
                   coverage_lt95=sum(r['weighted_coverage']<.95 for r in rows))
    return out


def write_csv(p, rows):
    fields=list(dict.fromkeys(k for r in rows for k in r)) or ['sequence_id','ref_frame']
    tmp=p.with_name(p.name+'.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader();w.writerows(rows)
    tmp.replace(p)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--all',action='store_true',required=True);ap.parse_args()
    require(sha(ROOT/'mechanical_mvs_dataset_v2.py')==LOADER_SHA, 'Loader differs from successful smoke test')
    import mechanical_mvs_dataset_v2 as m
    smoke=load(OUT/'mechanical_mvs_dataloader_smoke_v2_extended_all.json')
    require(smoke['status']=='smoke_complete' and smoke['runner_sha256']==LOADER_SHA and smoke['manifest_hashes']==m.MANIFEST_HASHES
            and smoke['index_counts']==COUNTS and smoke['test_targets_loaded'] is False, 'Smoke report mismatch')
    data=m.read_indices('extended_all')
    config=build_config(m,data);path=RUN/'config.json'
    if path.exists(): require(load(path)==config,'Audit config changed; preserve existing checkpoints and investigate')
    else: atomic_json(path,config)
    ch=sha(path); all_results={}; resumed=0; failures=[]; low=[]; stats={}
    print('FULL TENSOR AUDIT:',COUNTS,'sequences:',SEQ_COUNTS,flush=True)
    for split, rows in data.items():
        groups=defaultdict(list)
        for r in rows: groups[r['sequence_id']].append(r)
        done=[]; batches=0; good_sequences=0
        for i,(sid,items) in enumerate(groups.items(),1):
            p=RUN/'sequences'/split/(sid+'.json'); cp=None
            if p.exists():
                saved=load(p)
                if valid_checkpoint(saved,split,sid,items,ch): cp=saved;resumed+=1
            was_resumed=cp is not None
            if cp is None:
                cp=run_sequence(m,split,sid,items,ch);atomic_json(p,cp)
            if cp['errors']:
                failures.append(dict(split=split,sequence_id=sid,errors=cp['errors'],partial_samples=len(cp['rows'])))
            else:
                valid_checkpoint(cp,split,sid,items,ch);done.extend(cp['rows']);batches+=cp['batches'];good_sequences+=1
            print(f'[{split} {i}/{len(groups)}] {sid}: {len(cp["rows"])}/{len(items)}; errors {len(cp["errors"])}'+(' (resumed)' if was_resumed else ''),flush=True)
        all_results[split]=done
        stats[split]=dict(summary(done),expected_samples=len(rows),fully_audited_sequences=good_sequences,batches=batches)
        write_csv(RUN/(split+'_samples.csv'),done)
    low=[r for r in all_results['train'] if r['low_coverage_lt95']]
    write_csv(RUN/'low_coverage.csv',low)
    require(sha(path)==ch and build_config(m,m.read_indices('extended_all'))==config, 'Inputs changed during audit')
    complete=not failures and all(len(all_results[k])==v for k,v in COUNTS.items())
    if complete:
        t=stats['train']; require((t['coverage_ge99'],t['coverage_ge95'],t['coverage_lt95'])==(3264,3326,46),'Frozen coverage counts differ')
    empty_val=stats['val'].get('empty_targets',0)
    status='incomplete_retry_required' if not complete else ('complete_with_validation_target_review' if empty_val else 'complete_tensor_audit')
    report=dict(status=status,variant='extended_all',config_sha256=ch,loader_sha256=LOADER_SHA,
                expected_samples=sum(COUNTS.values()),audited_samples=sum(len(v) for v in all_results.values()),
                sequences_expected=sum(SEQ_COUNTS.values()),resumed_sequences=resumed,split_stats=stats,
                total_batches=sum(s['batches'] for s in stats.values()),failed_sequences=failures,
                low_coverage_count=len(low),test_targets_loaded=False,training_performed=False,
                output_hashes={p.name:sha(p) for p in RUN.glob('*.csv')},
                caveats='Technical tensor audit, not training or independent accuracy. Test input-only; validation target-empty cases retained and reported. H2 provisional. Pseudo-depth not metric ground truth. Sequence IDs and exact video checks do not prove physical-object independence. Low coverage retained. Failed sequences excluded from audit success totals, never removed from manifests. Resume verifies configuration and checkpoint identities; media signatures are size/mtime, not full content hashes.')
    atomic_json(RUN/'report.json',report);print(json.dumps(report,indent=2,allow_nan=False));print('REPORT:',RUN/'report.json')
    if status!='complete_tensor_audit':sys.exit(1)

if __name__=='__main__':main()
