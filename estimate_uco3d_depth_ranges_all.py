"""Mechanical3D: resumable full TRAIN V2 depth-range audit.
Uses the unchanged development estimator; no holdout or source changes.
"""
import argparse
import gc
import json
import os
import sqlite3
import sys
import tempfile
from pathlib import Path

import numpy as np
import estimate_uco3d_depth_ranges as base

idx, dev = base.idx, base.dev
ROOT, OUT, TRAIN, V2 = base.ROOT, base.OUT, base.TRAIN, base.V2
RUN = OUT / 'uco3d_depth_ranges_train_v1'
FIELDS = ('sequence_id', 'category', 'ref_frame', 'src1', 'src2', 'tier', 'split')
require = base.require


def identity(r):
    return tuple(str(r[k]) for k in FIELDS)


def config_for(split):
    return dict(index_sha256=idx.file_hash(V2/'triplets_all_train.csv'),
                split_sha256=idx.file_hash(idx.SPLIT_PATH),
                provenance_sha256=idx.file_hash(V2/'provenance.json'),
                development_estimator_sha256=idx.file_hash(ROOT/'estimate_uco3d_depth_ranges.py'),
                runner_sha256=idx.file_hash(Path(__file__).resolve()),
                upstream=base.config_now(split), sampling='inverse_depth',
                thresholds=base.summarize([],[])['thresholds'])


def process_sequence(sid, items):
    nums=sorted({n for r in items for n in r['nums']})
    local=[{k:r[k] for k in FIELDS} for r in items]
    errors=[]; views={}; prepared={}; points=None
    with tempfile.TemporaryDirectory(prefix='range_train_',dir=RUN,ignore_cleanup_errors=True) as tmp:
        subset=Path(tmp)/'subset.sqlite'
        with sqlite3.connect(subset) as c:
            c.execute('CREATE TABLE set_lists (frame_number INTEGER, sequence_name TEXT, subset TEXT)')
            c.executemany('INSERT INTO set_lists VALUES (?,?,?)',[(n,sid,'range_dev') for n in nums])
        # Input-only phase: exactly the development estimator, before target access.
        try:
            ds=base.make_dataset(subset,[sid],len(nums),False,True,True)
            for n in nums:
                f=ds[(sid,n)]; views[n]=base.geometry_only(f)
                if points is None:
                    cloud=f.sequence_sparse_point_cloud
                    require(cloud is not None,'Missing aligned sparse point cloud')
                    points=base.arr(cloud.xyz).reshape(-1,3).copy()
            del f,ds;gc.collect()
            for r,row in zip(items,local):
                row.update(base.estimate_range(points,[views[n] for n in r['nums']]))
        except Exception as e:
            errors.append(dict(sequence_id=sid,phase='range_input',error=str(e)))
            # Never publish partly computed bounds as a successful checkpoint.
            local=[dict({k:r[k] for k in FIELDS},range_ok=False,range_mode='input_error') for r in items]
            return local,errors
        # Evaluation phase: no modification of already-computed bounds.
        try:
            raw=base.make_dataset(subset,[sid],len(nums),True,False,False)
            rect=base.make_dataset(subset,[sid],len(nums),True,True,False)
            for n in nums:
                a=raw[(sid,n)]
                with dev.capture_distortion() as calls:b=rect[(sid,n)]
                require(calls and all(d.shape==calls[0][1].shape and np.allclose(d,calls[0][1],atol=1e-10,rtol=0) for _,d in calls),'Optical capture failed')
                f=dev.prepare_h2(a,b,calls[0][1]);prepared[n]=f
                require(all(np.allclose(f[k],views[n][k],atol=1e-6,rtol=0) for k in ('K','R','t','A')) and np.array_equal(f['fg'],views[n]['fg']),'Input-only geometry differs from training geometry')
            del a,b,raw,rect;gc.collect()
            for r,row in zip(items,local):
                try:
                    a,b,c=[prepared[n] for n in r['nums']]
                    w=dev.confidence(a,dev.directed(a,b)[1],dev.directed(a,c)[1])
                    require(int((w>0).sum())==int(r['confidence_pixels']) and int((w==1).sum())==int(r['both_sources_pixels']),'Confidence differs from V2 index')
                    row.update(base.assess_range(row,a,w))
                except Exception as e:
                    errors.append(dict(sequence_id=sid,ref_frame=r['ref_frame'],phase='evaluation',error=str(e)))
        except Exception as e:
            errors.append(dict(sequence_id=sid,phase='evaluation_load',error=str(e)))
    return local,errors


def valid_checkpoint(cp,sid,items,config_hash):
    require(cp['sequence_id']==sid and cp['config_hash']==config_hash,'Checkpoint identity/config mismatch: '+sid)
    rows=cp['rows']
    require([identity(r) for r in rows]==[identity(r) for r in items],'Checkpoint rows mismatch: '+sid)
    if cp['errors']:return False
    for r in rows:
        require(type(r['range_ok']) is bool,'Invalid range status')
        if r['range_ok']:
            require(0<r['depth_min']<r['depth_max'] and np.isfinite([r['depth_min'],r['depth_max']]).all(),'Invalid bounds')
            require(0<=r['weighted_coverage']<=1 and 0<=r['valid_coverage']<=1,'Missing/invalid evaluation')
        else:
            require(r['range_mode']=='insufficient_sfm_support' and r['confidence_pixels']>0,'Unexpected unsupported row')
    return True


def write_csv_atomic(path,rows):
    tmp=path.with_name(path.name+'.tmp')
    dev.write_csv(tmp,rows,list(FIELDS)+['range_ok'])
    tmp.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--all-train',action='store_true',required=True)
    p.parse_args()
    split,development,grouped=base.verify_inputs()
    require(len(grouped)==218 and sum(map(len,grouped.values()))==2695,'Unexpected V2 counts')
    os.environ['UCO3D_DATASET_ROOT']=str(TRAIN);sys.path.insert(0,str(ROOT/'uco3d'))
    RUN.mkdir(exist_ok=True,parents=True)
    config=config_for(split); config_hash=idx.digest(config); config_path=RUN/'config.json'
    if config_path.exists():
        require(idx.load(config_path)==config,'Range checkpoint configuration changed; do not overwrite')
    else:idx.atomic_json(config_path,config)
    checkpoints=RUN/'sequences';checkpoints.mkdir(exist_ok=True)
    # Development first, recomputed with the same estimator, never inferred from rounded terminal values.
    ids=list(development)+sorted(set(grouped)-set(development))
    ready={};pending=[]
    for sid in ids:
        path=checkpoints/f'{sid}.json'
        if path.exists():
            cp=idx.load(path)
            if valid_checkpoint(cp,sid,grouped[sid],config_hash):ready[sid]=cp;continue
        pending.append(sid)
    print(f'RANGE TRAIN: {len(ids)} sequences; 2695 triplets; {len(ready)} resumed; {len(pending)} pending',flush=True)
    for i,sid in enumerate(pending,1):
        rows,errors=process_sequence(sid,grouped[sid])
        cp=dict(sequence_id=sid,config_hash=config_hash,rows=rows,errors=errors)
        valid_checkpoint(cp,sid,grouped[sid],config_hash)
        idx.atomic_json(checkpoints/f'{sid}.json',cp);ready[sid]=cp
        s=base.summarize(rows,errors)
        print(f'[{i}/{len(pending)}] {sid}: ranges {s["ranges_available"]}/{len(rows)}; evaluated {s["evaluated"]}; weighted coverage median {s["median_weighted_coverage"]}; errors {len(errors)}',flush=True)
    require(config_for(split)==config,'Configuration changed during execution')
    rows=[r for sid in ids for r in ready[sid]['rows']]
    errors=[e for sid in ids for e in ready[sid]['errors']]
    require(len(rows)==2695 and len({identity(r) for r in rows})==2695,'Index count mismatch')
    report=base.summarize(rows,errors)
    report.update(status='complete' if not errors else 'incomplete_retry_required',
                  sequences=len(ids),sampling='inverse_depth',
                  unavailable_ranges=sum(not r['range_ok'] for r in rows),
                  failed_sequences=[sid for sid in ids if ready[sid]['errors']],
                  index_sha256=config['index_sha256'],split_sha256=config['split_sha256'],
                  config_sha256=config_hash,
                  caveats='Train V2 only. H2 provisional. SfM and masks required at inference. Full-sequence sparse SfM. Pseudo-depth coverage is diagnostic, not independent GT. Nearest-plane error conditional on covered pixels. No target-derived bounds. No validation/test processed. Low coverage is reported, not used to widen individual intervals or remove rows.')
    write_csv_atomic(RUN/'ranges_all_train.csv',rows)
    report['ranges_csv_sha256']=idx.file_hash(RUN/'ranges_all_train.csv')
    idx.atomic_json(RUN/'report_all_train.json',report)
    print(json.dumps(report,indent=2,allow_nan=False));print('Ranges:',RUN/'ranges_all_train.csv')
    if errors:sys.exit(1)


if __name__=='__main__':main()
