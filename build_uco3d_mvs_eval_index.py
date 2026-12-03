"""Mechanical3D: input-only selection of evaluation triplets.

Run beside the existing project scripts. Development pilot first; val/test
are separate commands. Never loads depth maps, depth masks or dense clouds.
Uses the same H2 crop geometry and sparse interval estimator as Train V2.
"""
import argparse
import csv
import gc
import hashlib
import itertools
import json
import os
import sqlite3
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs'
RUN = OUT / 'uco3d_mvs_eval_index_v1'
SPLIT = OUT / 'uco3d_mvs_split_v1.json'
TRAIN_INDEX = OUT / 'uco3d_mvs_train_index_v2' / 'triplets_all_train.csv'
TRAIN_RANGES = OUT / 'uco3d_depth_ranges_train_v1' / 'ranges_all_train.csv'
TRAIN_REPORT = TRAIN_RANGES.parent / 'report_all_train.json'
RULE = dict(anchor_start=20, anchor_step=10, anchor_end_margin=19,
            source_offsets=[5, 10, 15], min_sparse_support=30,
            min_sparse_overlap=0.50, angle_deg=[2.0, 35.0],
            normalized_baseline=[0.01, 0.5], min_source_source_angle=2.0,
            sampling='inverse_depth', planes=32)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_json(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write_json(p, data):
    temp = p.with_name(p.name + '.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(p)


def write_csv(p, rows):
    keys = list(dict.fromkeys(['sequence_id', 'category', 'split', 'ref_frame',
                              'src1', 'src2', 'status'] + [k for r in rows for k in r]))
    tmp = p.with_name(p.name + '.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)
    tmp.replace(p)


def angle(a, b):
    norm = np.linalg.norm(a)*np.linalg.norm(b)
    if not np.isfinite(norm) or norm <= 1e-12:
        return float('nan')
    return float(np.degrees(np.arccos(np.clip(np.dot(a,b)/norm,-1,1))))


def center(v):
    # OpenCV convention X_cam = R @ X_world + t.
    return -np.asarray(v['R'],dtype=float).T @ np.asarray(v['t'],dtype=float).reshape(3)


def anchor_candidates(frame_ids):
    # Use positions in the ordered annotation list, not video frame numbers.
    n = len(frame_ids)
    for j in range(RULE['anchor_start'], n-RULE['anchor_end_margin'], RULE['anchor_step']):
        left = [frame_ids[j-d] for d in RULE['source_offsets'] if j-d >= 0]
        right = [frame_ids[j+d] for d in RULE['source_offsets'] if j+d < n]
        if left and right:
            yield frame_ids[j], left, right


def choose_triplet(ref, left, right, views, supports, points, estimate_range):
    if ref not in views:
        return None, 'reference_load_failed'
    mask, uv, z = supports[ref]
    if mask.sum() < RULE['min_sparse_support']:
        return None, 'insufficient_reference_sparse_support'
    target = np.median(points[mask], axis=0)
    ref_center = center(views[ref])
    ref_z = float(np.median(z[mask]))
    require(ref_z > 0 and np.isfinite(ref_z), 'Invalid reference depth')

    def candidate(n):
        if n not in views:
            return None
        common = int((mask & supports[n][0]).sum())
        overlap = common / int(mask.sum())
        c = center(views[n]); a = angle(ref_center-target,c-target)
        b = float(np.linalg.norm(c-ref_center)/ref_z)
        if (common < RULE['min_sparse_support'] or overlap < RULE['min_sparse_overlap']
            or not RULE['angle_deg'][0] <= a <= RULE['angle_deg'][1]
            or not RULE['normalized_baseline'][0] <= b <= RULE['normalized_baseline'][1]):
            return None
        return dict(n=n, overlap=overlap, angle=a, baseline=b, center=c)

    ls = [c for n in left if (c:=candidate(n)) is not None]
    rs = [c for n in right if (c:=candidate(n)) is not None]
    if not ls or not rs:
        return None, 'no_input_supported_source_on_both_sides'
    pairs = []
    for a,b in itertools.product(ls,rs):
        diversity = angle(a['center']-target,b['center']-target)
        if not diversity >= RULE['min_source_source_angle']:
            continue
        bounds = estimate_range(points,[views[ref],views[a['n']],views[b['n']]])
        if not bounds['range_ok']:
            continue
        # Prefer common sparse support, then angular diversity; deterministic tie break.
        score = (min(a['overlap'],b['overlap']), a['overlap']+b['overlap'],
                 diversity, -a['n'], -b['n'])
        pairs.append((score,a,b,diversity,bounds))
    if not pairs:
        return None, 'no_pair_with_diversity_and_range'
    _,a,b,diversity,bounds = max(pairs,key=lambda x:x[0])
    result = dict(src1=a['n'],src2=b['n'],sparse_overlap1=a['overlap'],sparse_overlap2=b['overlap'],
                  angle1_deg=a['angle'],angle2_deg=b['angle'],source_source_angle_deg=diversity,
                  normalized_baseline1=a['baseline'],normalized_baseline2=b['baseline'])
    result.update(bounds)
    return result, 'accepted'


def verify(base):
    report = read_json(TRAIN_REPORT)
    require(report['status']=='complete' and report['triplets']==2695 and report['ranges_available']==2695
            and not report['errors'], 'Train range audit not complete')
    require(report['index_sha256']==sha(TRAIN_INDEX) and report['split_sha256']==sha(SPLIT)
            and report['ranges_csv_sha256']==sha(TRAIN_RANGES), 'Train artifacts changed')
    split, dev_ids, grouped = base.verify_inputs()
    groups = split['split']
    require({k:len(groups[k]) for k in ('train','val','test','review')}==
            dict(train=222,val=28,test=28,review=14),'Unexpected split sizes')
    all_ids = [s for k in ('train','val','test','review') for s in groups[k]]
    require(len(set(all_ids))==len(all_ids)==292 and set(dev_ids)<=set(groups['train']), 'Split leakage')
    config = dict(rule=RULE, split_sha256=sha(SPLIT), train_index_sha256=sha(TRAIN_INDEX),
                  train_range_sha256=sha(TRAIN_RANGES), runner_sha256=sha(Path(__file__)),
                  range_estimator_sha256=sha(ROOT/'estimate_uco3d_depth_ranges.py'),
                  upstream=base.config_now(split))
    return groups,dev_ids,config


def metadata(base,sid):
    # SQLite in read-only mode, no changes to the official database.
    with sqlite3.connect(Path(base.DB).resolve().as_uri()+'?mode=ro',uri=True) as con:
        r = con.execute('SELECT category FROM sequence_annots WHERE sequence_name=?',(sid,)).fetchone()
        ids = [int(x[0]) for x in con.execute('SELECT frame_number FROM frame_annots WHERE sequence_name=? ORDER BY frame_number',(sid,))]
    require(r is not None and len(ids)==len(set(ids)) and len(ids)>40,'Incomplete metadata: '+sid)
    return r[0],ids


def process(base,sid,label):
    category, ids = metadata(base,sid)
    anchors = list(anchor_candidates(ids))
    nums = sorted({n for ref,l,r in anchors for n in [ref]+l+r})
    views={}; supports={}; points=None; errors=[]; rows=[]
    with tempfile.TemporaryDirectory(prefix='eval_',dir=RUN,ignore_cleanup_errors=True) as td:
        subset=Path(td)/'subset.sqlite'
        with sqlite3.connect(subset) as c:
            c.execute('CREATE TABLE set_lists (frame_number INTEGER, sequence_name TEXT, subset TEXT)')
            c.executemany('INSERT INTO set_lists VALUES (?,?,?)',[(n,sid,'range_dev') for n in nums])
        ds=base.make_dataset(subset,[sid],len(nums),False,True,True)
        for n in nums:
            try:
                f=ds[(sid,n)]
                if points is None:
                    cloud=f.sequence_sparse_point_cloud
                    require(cloud is not None,'Missing sparse cloud')
                    points=base.arr(cloud.xyz).reshape(-1,3).astype(np.float64,copy=True)
                    points=points[np.isfinite(points).all(axis=1)]
                v=base.geometry_only(f)
                supports[n]=base.projected_support(points,v)
                views[n]=v
            except Exception as e:
                errors.append(dict(frame=n,error=str(e)))
        del ds;gc.collect()
        for ref,left,right in anchors:
            row=dict(sequence_id=sid,category=category,split=label,ref_frame=ref)
            try:
                result,status=choose_triplet(ref,left,right,views,supports,points,base.estimate_range)
                row['status']=status
                if result is not None:row.update(result)
            except Exception as e:
                row['status']='technical_error';errors.append(dict(frame=ref,error=str(e)))
            rows.append(row)
    return dict(sequence_id=sid,rows=rows,errors=errors,frames_expected=len(nums),frames_loaded=len(views))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split',choices=['development','val','test'],required=True)
    args=p.parse_args()
    import estimate_uco3d_depth_ranges as base
    groups,dev_ids,config=verify(base)
    os.environ['UCO3D_DATASET_ROOT']=str(base.TRAIN)
    sys.path.insert(0,str(ROOT/'uco3d'))
    RUN.mkdir(parents=True,exist_ok=True)
    config_path=RUN/'config.json'
    if config_path.exists():require(read_json(config_path)==config,'Configuration changed; use a new version')
    else:
        require(args.split=='development','Run development first')
        write_json(config_path,config)
    if args.split!='development':
        pilot=read_json(RUN/'development'/'report.json')
        require(pilot['status']=='complete' and pilot['accepted_triplets']>0 and pilot['config_sha256']==sha(config_path), 'Complete pilot first')
    ids=list(dev_ids if args.split=='development' else groups[args.split]);label='train' if args.split=='development' else args.split
    dest=RUN/args.split; cpdir=dest/'sequences';cpdir.mkdir(parents=True,exist_ok=True)
    all_cp=[]
    print(f'INPUT-ONLY INDEX: {args.split}; {len(ids)} sequences',flush=True)
    for i,sid in enumerate(ids,1):
        cpfile=cpdir/(sid+'.json')
        cp=None
        if cpfile.exists():
            old=read_json(cpfile)
            require(old['config_sha256']==sha(config_path) and old['sequence_id']==sid,'Checkpoint mismatch')
            if not old['errors']:cp=old
        if cp is None:
            try:cp=process(base,sid,label)
            except Exception as e:cp=dict(sequence_id=sid,rows=[],errors=[dict(error=str(e))],frames_expected=0,frames_loaded=0)
            cp['config_sha256']=sha(config_path);write_json(cpfile,cp)
        all_cp.append(cp)
        print(f'[{i}/{len(ids)}] {sid}: {sum(r["status"]=="accepted" for r in cp["rows"])}/{len(cp["rows"])} anchors; frames {cp["frames_loaded"]}/{cp["frames_expected"]}; errors {len(cp["errors"])}',flush=True)
    rows=[r for cp in all_cp for r in cp['rows']]
    accepted=[r for r in rows if r['status']=='accepted']
    errors=[dict(sequence_id=cp['sequence_id'],**e) for cp in all_cp for e in cp['errors']]
    require(len({(r['sequence_id'],r['ref_frame']) for r in rows})==len(rows),'Duplicate anchor')
    require(all(r['sequence_id'] in ids and r['split']==label for r in rows),'Unexpected split membership')
    write_csv(dest/'anchors.csv',rows);write_csv(dest/'triplets.csv',accepted)
    report=dict(status='incomplete_retry_required' if errors else 'complete',split=args.split,
                sequences=len(ids),sequences_with_triplets=len({r['sequence_id'] for r in accepted}),
                zero_triplet_sequences=sorted(set(ids)-{r['sequence_id'] for r in accepted}),
                anchors=len(rows),accepted_triplets=len(accepted),
                rejected_anchor_reasons={s:sum(r['status']==s for r in rows) for s in sorted({r['status'] for r in rows}-{'accepted'})},
                frames_expected=sum(c['frames_expected'] for c in all_cp),frames_loaded=sum(c['frames_loaded'] for c in all_cp),
                errors=errors,config_sha256=sha(config_path),triplets_sha256=sha(dest/'triplets.csv'),
                caveats='Input-only selection. No pseudo-depth or depth masks loaded. Sparse silhouette overlap is not measured visibility. H2 crop convention provisional. Full-sequence SfM required. Prior dataset triage used pseudo-depth; not a completely blind sample. No metric accuracy or training claim. Report rejected anchors when evaluating.')
    if accepted:
        report['median_min_sparse_overlap']=float(np.median([min(r['sparse_overlap1'],r['sparse_overlap2']) for r in accepted]))
        report['median_relative_range_width']=float(np.median([r['relative_range_width'] for r in accepted]))
    write_json(dest/'report.json',report);print(json.dumps(report,indent=2,allow_nan=False));print('Index:',dest/'triplets.csv')
    if errors:sys.exit(1)


if __name__=='__main__':main()
