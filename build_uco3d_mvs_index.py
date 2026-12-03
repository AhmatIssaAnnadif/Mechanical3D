"""Mechanical3D: freeze sequence-level partitions and build a resumable TRAIN triplet index.
Run beside the previous scripts. No downloads, no dense tensor cache, no training.
Validation/test are reserved, not processed by this program.
"""
import argparse
import csv
import hashlib
import json
import os
import random
import sqlite3
import sys
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np
import prepare_uco3d_mvs_triplets as dev
from download_uco3d_training import ROOT, TRAIN, OUT, PLAN, DB, MODS, dest_for, metadata_check, diverse_order

SEED = 42
STRIDE = 10  # annotated positions, not video frame IDs
OFFSETS = dev.OFFSETS
MIN_SOURCE_ANGLE = 2.0  # extra heuristic: avoid nearly identical source camera positions
SPLIT_PATH = OUT / 'uco3d_mvs_split_v1.json'
RUN = OUT / 'uco3d_mvs_train_index_v1'
TRIAGE = OUT / 'uco3d_sequence_triage_v1.json'
DEVELOPMENT = OUT / 'uco3d_mvs_triplet_report_batch_10.json'


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def partition(samples, tiers, forced):
    """Approximate category stratification with global 80/10/10 target; keep train coverage."""
    eligible = {s['sequence_id'] for s in samples if tiers[s['sequence_id']] in 'AB'}
    forced = set(forced) & eligible
    groups = defaultdict(list)
    cats = {s['sequence_id']: s['category'] for s in samples}
    for sid in sorted(eligible):
        groups[cats[sid]].append(sid)
    rng = random.Random(SEED)
    available = {}
    for cat, ids in sorted(groups.items()):
        a = [sid for sid in ids if sid not in forced]
        rng.shuffle(a)
        available[cat] = a
    held = {'val': [], 'test': []}
    counts = {k: Counter() for k in held}
    target = round(.1 * len(eligible))
    # Alternating allocation avoids filling one holdout at the expense of the other.
    for _ in range(target):
        for name in ('val', 'test'):
            candidates = [cat for cat in available if available[cat]
                          and len(groups[cat]) - counts['val'][cat] - counts['test'][cat] > 1]
            if not candidates:
                raise ValueError('Cannot create requested holdouts while retaining train coverage')
            cat = max(candidates, key=lambda c: (.1*len(groups[c])-counts[name][c],
                                                  len(available[c]), c))
            sid = available[cat].pop()
            held[name].append(sid)
            counts[name][cat] += 1
    train = eligible - set(held['val']) - set(held['test'])
    result = {'train': sorted(train), 'val': sorted(held['val']), 'test': sorted(held['test']),
              'review': sorted(set(tiers) - eligible)}
    flat = [sid for ids in result.values() for sid in ids]
    if len(flat) != len(set(flat)) or set(flat) != set(tiers) or not forced <= train:
        raise RuntimeError('Split integrity failure')
    return result


def freeze_split(samples):
    groups = load(TRIAGE)['sequence_ids']
    tiers = {sid: k for k in 'ABC' for sid in groups[k]}
    ids = {s['sequence_id'] for s in samples}
    if len(samples) != 292 or len(ids) != 292 or sum(map(len, groups.values())) != 292 or set(tiers) != ids:
        raise ValueError('V3 and triage mismatch')
    pilot = load(DEVELOPMENT)
    dev_ids = pilot['development_sequence_ids']
    if pilot['errors'] or len(dev_ids) != 10 or not set(dev_ids) <= set(groups['A']):
        raise ValueError('Expected successful 10-sequence development report')
    # Also reserve earlier smoke/audit/crop pilots, even when their IDs differ.
    earlier = [s['sequence_id'] for s in diverse_order(samples)[:10]]
    crop = load(OUT/'uco3d_crop_report_batch_10.json')
    crop_ids = {r['sequence_id'] for r in crop['frames']}
    forced = set(dev_ids) | set(earlier) | crop_ids
    if not forced <= ids:
        raise ValueError('Unknown development sequence')
    debug = {p.parent.name for p in (ROOT/'data'/'uco3d_debug').rglob('rgb_video.mp4')}
    if len(debug) != 52 or debug & ids:
        raise ValueError('Debug count or overlap unexpected; inspect before splitting')
    split = partition(samples, tiers, forced)
    report = dict(status='frozen_sequence_partition_after_sampled_audit', seed=SEED,
                  input_hashes={p.name: file_hash(p) for p in (PLAN, TRIAGE, DEVELOPMENT, OUT/'uco3d_crop_report_batch_10.json')},
                  split=split, tiers=tiers, forced_train=sorted(forced & set(split['train'])),
                  development_sequence_ids=dev_ids, debug_ids=sorted(debug),
                  caveats='Sequence ID grouping, not verified physical-object deduplication. All sequences underwent sampled audit before partition. No holdout tuning; independent Skoltech3D/local parts still needed.')
    if SPLIT_PATH.exists():
        if load(SPLIT_PATH) != report:
            raise RuntimeError('Frozen split differs. Do not overwrite; investigate inputs.')
    else:
        atomic_json(SPLIT_PATH, report)
    print('FROZEN SPLIT:', {k:len(v) for k,v in split.items()}, flush=True)
    for name, members in split.items():
        print(name, dict(Counter(tiers[sid] for sid in members)))
    print('Reserved development IDs in train:', len(report['forced_train']))
    print('Split:', SPLIT_PATH)
    return report


def schedule(numbers):
    # Leave a full temporal candidate window on either side.
    refs = range(max(OFFSETS), len(numbers)-max(OFFSETS), STRIDE)
    return {numbers[i]: ([numbers[i-d] for d in OFFSETS], [numbers[i+d] for d in OFFSETS]) for i in refs}


def choose_sources(ref, left, right, fs, cache):
    a = fs[ref]
    y,x = np.where(a['safe'])
    if not len(x): return None, 'no_safe_reference_pixels'
    target = np.median(dev.world_points(a,y,x),axis=0)
    passed = {'left': 0, 'right': 0}
    def ok(src):
        return cache[ref,src][0]['accepted'] and cache[src,ref][0]['accepted']
    left = [n for n in left if ok(n)]; right = [n for n in right if ok(n)]
    if not left or not right: return None, 'no_bidirectional_source_on_both_sides'
    best = None; diversity = False
    for i,j in product(left,right):
        vi,vj=target-dev.center(fs[i]),target-dev.center(fs[j])
        den=np.linalg.norm(vi)*np.linalg.norm(vj)
        if den<=1e-12: continue
        angle=float(np.degrees(np.arccos(np.clip(vi@vj/den,-1,1))))
        if angle < MIN_SOURCE_ANGLE: continue
        diversity=True
        weight=dev.confidence(a,cache[ref,i][1],cache[ref,j][1])
        n=int((weight>0).sum()); both=int((weight==1).sum())
        frac=n/max(1,int(a['valid'].sum()))
        if n<dev.MIN_POINTS or frac<dev.MIN_CONF_FRAC: continue
        score=(float(weight.sum()),both,-max(abs(i-ref),abs(j-ref)),-i,-j)
        row=dict(ref_frame=ref,src1=i,src2=j,confidence_pixels=n,both_sources_pixels=both,
                 confidence_fraction=frac,source_source_angle_deg=angle,
                 src1_angle_deg=cache[ref,i][0]['angle_deg'],src2_angle_deg=cache[ref,j][0]['angle_deg'],
                 src1_overlap=cache[ref,i][0]['overlap'],src2_overlap=cache[ref,j][0]['overlap'])
        if best is None or score>best[0]: best=(score,row)
    return (best[1],None) if best else (None,'insufficient_joint_confidence' if diversity else 'insufficient_source_angle')


def build_one(sid, cat, choices, raw_ds, rect_ds):
    fs={}; failures=[]
    nums=sorted({n for r,(l,h) in choices.items() for n in [r]+l+h})
    for n in nums:
        try:
            raw=raw_ds[(sid,n)]
            with dev.capture_distortion() as calls: rect=rect_ds[(sid,n)]
            if not calls or not all(d.shape==calls[0][1].shape and np.allclose(d,calls[0][1],atol=1e-10,rtol=0) for _,d in calls):
                raise ValueError('Optical model capture failed')
            fs[n]=dev.prepare_h2(raw,rect,calls[0][1])
        except Exception as e:
            failures.append(dict(frame=n,error=str(e)))
    cache={}; accepted=[]; rejected=[]
    # All per-direction pair flags are retained as aggregated diagnostics, not masks on disk.
    for ref,(left,right) in choices.items():
        if ref not in fs:
            rejected.append(dict(ref_frame=ref,reason='reference_load_failed'));continue
        l=[n for n in left if n in fs];r=[n for n in right if n in fs]
        for src in l+r:
            for a,b in ((ref,src),(src,ref)):
                if (a,b) not in cache: cache[a,b]=dev.directed(fs[a],fs[b])
        row,reason=choose_sources(ref,l,r,fs,cache)
        if row: accepted.append(dict(sequence_id=sid,category=cat,**row))
        else: rejected.append(dict(ref_frame=ref,reason=reason))
    return dict(sequence_id=sid,category=cat,frames_expected=len(nums),frames_loaded=len(fs),
                anchors=len(choices),directional_pairs=len(cache),
                accepted_pairs=sum(v[0]['accepted'] for v in cache.values()),
                triplets=accepted,rejected=rejected,errors=failures)


def make_datasets(schedule_map, ids):
    # Dedicated temporary list; source annotations remain unchanged.
    subset=TRAIN/'set_lists'/'set_lists_mvs_train_index_v1.sqlite'
    subset.parent.mkdir(parents=True,exist_ok=True)
    rows=[(n,sid,'train_index') for sid,choices in schedule_map.items()
          for n in sorted({n for r,(l,h) in choices.items() for n in [r]+l+h})]
    with sqlite3.connect(subset) as conn:
        conn.execute('CREATE TABLE IF NOT EXISTS set_lists (frame_number INTEGER, sequence_name TEXT, subset TEXT)')
        conn.execute('DELETE FROM set_lists')
        conn.executemany('INSERT INTO set_lists VALUES (?,?,?)',rows)
    os.environ['UCO3D_DATASET_ROOT']=str(TRAIN)
    sys.path.insert(0,str(ROOT/'uco3d'))
    from uco3d import UCO3DDataset,UCO3DFrameDataBuilder
    def ds(flag):
        builder=UCO3DFrameDataBuilder(apply_alignment=True,load_images=True,load_depths=True,load_masks=True,load_depth_masks=True,
            load_point_clouds=False,load_segmented_point_clouds=False,load_sparse_point_clouds=False,load_gaussian_splats=False,
            box_crop=False,load_frames_from_videos=True,undistort_loaded_blobs=flag)
        obj=UCO3DDataset(sqlite_metadata_file=str(DB),subset_lists_file=str(subset),subsets=['train_index'],frame_data_builder=builder,pick_sequences=tuple(ids))
        if len(obj)!=len(rows): raise ValueError('Unexpected subset length')
        return obj
    return ds(False),ds(True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--split-only',action='store_true')
    mode.add_argument('--development',action='store_true')
    mode.add_argument('--all-train',action='store_true')
    args=p.parse_args()
    samples=load(PLAN)['sequences']; plan={s['sequence_id']:s for s in samples}
    split=freeze_split(samples)
    if args.split_only:return
    all_ids=split['split']['train']
    ids=split['development_sequence_ids'] if args.development else all_ids
    assert set(ids)<=set(all_ids)
    # Invalidate old checkpoints if the actual source code or split changes.
    deps=['build_uco3d_mvs_index.py','prepare_uco3d_mvs_triplets.py','prepare_uco3d_mvs_geometry.py',
          'compare_uco3d_depth_domains.py','audit_uco3d_distortion.py','audit_uco3d_training.py','download_uco3d_training.py']
    config=dict(split_digest=digest(split),stride=STRIDE,offsets=list(OFFSETS),min_source_angle=MIN_SOURCE_ANGLE,
                sources={name:file_hash(ROOT/name) for name in deps},metadata_size=DB.stat().st_size,
                metadata_mtime_ns=DB.stat().st_mtime_ns)
    RUN.mkdir(parents=True,exist_ok=True)
    state=RUN/'config.json'
    if state.exists() and load(state)!=config: raise RuntimeError('Checkpoint configuration changed; retain old results and create a new version')
    if not state.exists(): atomic_json(state,config)
    cache_dir=RUN/'sequences';cache_dir.mkdir(exist_ok=True)
    existing={};pending=[]
    for sid in ids:
        path=cache_dir/f'{sid}.json'
        if path.exists():
            r=load(path)
            if r['sequence_id']==sid and not r['errors'] and r['frames_loaded']==r['frames_expected'] and len(r['triplets'])+len(r['rejected'])==r['anchors']:
                existing[sid]=r;continue
        pending.append(sid)
    print(f'TRAIN INDEX: {len(ids)} requested; {len(existing)} resumed; {len(pending)} pending',flush=True)
    if pending:
        for sid in pending:
            for m in MODS:
                f=dest_for(plan[sid],m)
                if not f.is_file() or f.stat().st_size!=int(plan[sid]['files'][m]['size_bytes']):raise RuntimeError(f'Missing/incorrect file: {f}')
        numbers=metadata_check([plan[sid] for sid in pending])
        schedule_map={sid:schedule(nums) for sid,nums in numbers.items()}
        raw_ds,rect_ds=make_datasets(schedule_map,pending)
        for k,sid in enumerate(pending,1):
            row=build_one(sid,plan[sid]['category'],schedule_map[sid],raw_ds,rect_ds)
            atomic_json(cache_dir/f'{sid}.json',row);existing[sid]=row
            print(f'[{k}/{len(pending)}] {row["category"]} {sid}: frames {row["frames_loaded"]}/{row["frames_expected"]}; triplets {len(row["triplets"])}/{row["anchors"]}; errors {len(row["errors"])}',flush=True)
    results=[existing[sid] for sid in ids]
    good=[r for r in results if not r['errors'] and r['frames_loaded']==r['frames_expected']]
    triplets=[dict(r,tier=split['tiers'][r['sequence_id']],split='train') for a in good for r in a['triplets']]
    tag='development' if args.development else 'all_train'
    path=RUN/f'triplets_{tag}.csv'
    dev.write_csv(path,triplets,['sequence_id','category','ref_frame','src1','src2','split'])
    report=dict(status='complete' if len(good)==len(ids) else 'incomplete_retry_required',
                requested_sequences=len(ids),fully_loaded_sequences=len(good),
                sequences_with_triplets=len({r['sequence_id'] for r in triplets}),
                frames_expected=sum(r['frames_expected'] for r in results),frames_loaded=sum(r['frames_loaded'] for r in results),
                anchors=sum(r['anchors'] for r in results),accepted_triplets=len(triplets),
                rejected_anchor_reasons=dict(Counter(x['reason'] for r in results for x in r['rejected'])),
                median_confidence_fraction=float(np.median([r['confidence_fraction'] for r in triplets])) if triplets else None,
                zero_triplet_sequences=[r['sequence_id'] for r in good if not r['triplets']],
                failed_sequences=[r['sequence_id'] for r in results if r not in good],
                by_tier={tier:dict(sequences=sum(split['tiers'][r['sequence_id']]==tier for r in good),
                                   triplets=sum(r['tier']==tier for r in triplets)) for tier in 'AB'},
                caveats='Pseudo-depth-selected training triplets only. No validation/test processing, depth ranges or calibrated confidence. H2 provisional. No tensors cached; reproduce masks later using same functions.')
    atomic_json(RUN/f'report_{tag}.json',report)
    print(json.dumps(report,indent=2));print('Index:',path)
    if len(good)!=len(ids):sys.exit(1)

if __name__=='__main__':main()
