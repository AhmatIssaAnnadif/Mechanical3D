"""Mechanical3D: resumable H2 train-candidate index for the audited Debug data.
Reuse the original schedule and build_one without modifying any frozen artifacts.
No holdout processing, range estimation, downloads or automatic merge.
"""
import argparse
import collections
import gc
import json
import os
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path

import audit_uco3d_debug_extension_v2 as ext

pre = ext.pre
ROOT, OUT, DEBUG, TRAIN, DEST = ext.ROOT, ext.OUT, ext.DEBUG, ext.TRAIN, ext.DEST
AUDIT = DEST / 'audit_53_v2'
RUN = DEST / 'mvs_index_v1'
require, sha = ext.require, ext.sha
EXPECTED_AUDIT_CONFIG = 'aefe2253746db723714405c29fefb2e69d7dca998c0b5724adeb8abe700230ff'
EXPECTED_TRIAGE = '71519b857fe4331da4f0f08ceb251261e817babbe429ce2e9ea7d0c6eedce138'
PRIMARY = {'156-6699-92799', '20-38390-68010', '4-91751-93241'}


def scheduled_frames(choices):
    return sorted({n for ref, (left, right) in choices.items() for n in [ref]+left+right})


def verify_inputs(idx, triage):
    ext.frozen()
    report = pre.load(AUDIT/'report.json')
    ac = pre.load(AUDIT/'config.json')
    require(report['status']=='complete_provisional_triage' and report['audited']==53
            and not report['blocked'] and not report['technical_errors'], 'Audit V2 not complete')
    require(sha(AUDIT/'config.json')==report['config_sha256']==EXPECTED_AUDIT_CONFIG
            and sha(AUDIT/'triage.csv')==report['triage_csv_sha256']==EXPECTED_TRIAGE,
            'Audit V2 artifact hash differs from approved report')
    require(report['tier_counts']=={'A':44,'B':8,'C':1} and report['sequence_ids']['C']==[ext.EXTRA]
            and set(report['primary_category_AB'])==PRIMARY, 'Unexpected triage')
    old = idx.load(idx.RUN/'config.json')
    for name,h in {**ac['sources'],**old['sources']}.items():
        require(sha(ROOT/name)==h,'Upstream source changed: '+name)
    require(ac['preflight_sha256']==sha(DEST/'preflight.json'), 'Preflight changed')
    require(ac['metadata']=={'full':ext.stat_signature(TRAIN/'metadata.sqlite'),
                             'debug':ext.stat_signature(DEBUG/'metadata.sqlite')}, 'Metadata changed')
    candidates,specs,blocked,diffs=ext.collect(True)
    require(not blocked and len(candidates)==53 and set(candidates)==set(ac['candidate_ids'])
            and diffs==ac['metadata_differences'], 'Current metadata/inventory differs from V2')
    media={sid:{n:ext.stat_signature(ROOT/r['relative_path']/n) for n in pre.REQUIRED}
           for sid,r in candidates.items()}
    require(media==ac['media'], 'Media changed since audit')
    tiers={sid:k for k in 'ABC' for sid in report['sequence_ids'][k]}
    require(len(tiers)==53 and set(tiers)==set(candidates), 'Audit IDs mismatch')
    ids=sorted(s for s,k in tiers.items() if k in ('A','B'))
    require(len(ids)==52 and all(specs[s]['origin']=='debug' for s in ids), 'Unexpected candidates')
    split=idx.load(idx.SPLIT_PATH)
    require(not set(ids).intersection(s for members in split['split'].values() for s in members), 'Split leakage')
    require(set(ids)==set(split['debug_ids']), 'Debug IDs differ from frozen inventory')
    # Verify each triage label by the original classifier and checkpoint schedule.
    checkpoints={}
    for sid in sorted(candidates):
        p=AUDIT/'sequences'/f'{sid}.json'; cp=pre.load(p)
        fs,ps=__import__('audit_uco3d_training').sampling(specs[sid]['numbers'])
        require(cp['sequence_id']==sid and cp['config_sha256']==EXPECTED_AUDIT_CONFIG
                and not cp['technical_errors'] and triage.classify(cp['summary'])[0]==tiers[sid]
                and [r['frame'] for r in cp['frames']]==fs
                and [(r['ref_frame'],r['src_frame'],r['offset_positions']) for r in cp['pairs']]==ps,
                'Audit checkpoint mismatch: '+sid)
        checkpoints[sid]=sha(p)
    config=dict(frozen_hashes=pre.EXPECTED,audit_report_sha256=sha(AUDIT/'report.json'),
                audit_config_sha256=EXPECTED_AUDIT_CONFIG,triage_sha256=EXPECTED_TRIAGE,
                audit_checkpoint_sha256=checkpoints,upstream_sources=old['sources'],
                audit_sources=ac['sources'],runner_sha256=sha(Path(__file__)),
                metadata=ac['metadata'],media=media,candidate_ids=ids,
                stride=idx.STRIDE,offsets=list(idx.OFFSETS),min_source_angle=idx.MIN_SOURCE_ANGLE,
                policy='Original Train V2 H2 selection; sequence excluded from published candidate CSV if any frame errors; no range or merge yet')
    return ids,specs,tiers,config


def check_checkpoint(cp,sid,choices,config_hash):
    require(cp['sequence_id']==sid and cp['config_sha256']==config_hash,'Checkpoint identity mismatch: '+sid)
    require(cp['anchors']==len(choices) and cp['frames_expected']==len(scheduled_frames(choices)), 'Checkpoint schedule mismatch: '+sid)
    rows=cp['triplets']; rejected=cp['rejected']
    require(len(rows)+len(rejected)==len(choices),'Incomplete anchor accounting: '+sid)
    require(len({r['ref_frame'] for r in rows+rejected})==len(choices)
            and {r['ref_frame'] for r in rows+rejected}==set(choices),'Anchor IDs mismatch: '+sid)
    for r in rows:
        left,right=choices[r['ref_frame']]
        require(r['sequence_id']==sid and r['src1'] in left and r['src2'] in right,'Source IDs mismatch: '+sid)
    return not cp['errors'] and cp['frames_loaded']==cp['frames_expected']


def run_one(idx,sid,spec,choices):
    from uco3d import UCO3DDataset,UCO3DFrameDataBuilder
    nums=scheduled_frames(choices)
    old_env=os.environ.get('UCO3D_DATASET_ROOT')
    os.environ['UCO3D_DATASET_ROOT']=str(DEBUG)
    raw=rect=None
    try:
        with tempfile.TemporaryDirectory(prefix='h2_',dir=RUN,ignore_cleanup_errors=True) as td:
            subset=Path(td)/'subset.sqlite'
            with closing(sqlite3.connect(subset)) as con:
                con.execute('CREATE TABLE set_lists (frame_number INTEGER, sequence_name TEXT, subset TEXT)')
                con.executemany('INSERT INTO set_lists VALUES (?,?,?)',[(n,sid,'train_index') for n in nums]);con.commit()
            def make(flag):
                builder=UCO3DFrameDataBuilder(dataset_root=str(DEBUG),apply_alignment=True,
                    load_images=True,load_depths=True,load_masks=True,load_depth_masks=True,
                    load_point_clouds=False,load_segmented_point_clouds=False,load_sparse_point_clouds=False,
                    load_gaussian_splats=False,box_crop=False,load_frames_from_videos=True,
                    undistort_loaded_blobs=flag)
                ds=UCO3DDataset(sqlite_metadata_file=str(TRAIN/'metadata.sqlite'),subset_lists_file=str(subset),
                    subsets=['train_index'],frame_data_builder=builder,pick_sequences=(sid,))
                require(len(ds)==len(nums),'Unexpected subset length')
                return ds
            raw,rect=make(False),make(True)
            result=idx.build_one(sid,spec['category'],choices,raw,rect)
            raw=rect=None;gc.collect()
            return result
    finally:
        raw=rect=None;gc.collect()
        if old_env is None:os.environ.pop('UCO3D_DATASET_ROOT',None)
        else:os.environ['UCO3D_DATASET_ROOT']=old_env


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--all-debug',action='store_true',required=True);ap.parse_args()
    import build_uco3d_mvs_index as idx
    import filter_uco3d_training as triage
    sys.path.insert(0,str(ROOT/'uco3d'))
    ids,specs,tiers,config=verify_inputs(idx,triage)
    RUN.mkdir(exist_ok=True,parents=True);cpdir=RUN/'sequences';cpdir.mkdir(exist_ok=True)
    path=RUN/'config.json'
    if path.exists():require(pre.load(path)==config,'Configuration changed; preserve old outputs')
    else:ext.atomic_json(path,config)
    ch=sha(path); results=[]; errors=[]; resumed=0
    print(f'DEBUG H2 INDEX: {len(ids)} candidates; no holdout processing',flush=True)
    for i,sid in enumerate(ids,1):
        spec=specs[sid]; choices=idx.schedule(spec['numbers']); p=cpdir/f'{sid}.json'; cp=None
        if p.exists():
            saved=pre.load(p)
            if check_checkpoint(saved,sid,choices,ch):cp=saved;resumed+=1
        if cp is None:
            try:
                cp=run_one(idx,sid,spec,choices);cp['config_sha256']=ch
                check_checkpoint(cp,sid,choices,ch);ext.atomic_json(p,cp)
            except Exception as exc:
                errors.append(dict(sequence_id=sid,phase='sequence',error=str(exc)))
                print(f'[{i}/{len(ids)}] {sid}: ERROR {exc}',flush=True);continue
        results.append(cp)
        errors.extend(dict(sequence_id=sid,phase='frame',**e) for e in cp['errors'])
        if cp['frames_loaded']!=cp['frames_expected'] and not cp['errors']:
            errors.append(dict(sequence_id=sid,phase='sequence',error='Incomplete frame loading'))
        print(f'[{i}/{len(ids)}] {spec["category"]}/{sid}: frames {cp["frames_loaded"]}/{cp["frames_expected"]}; triplets {len(cp["triplets"])}/{cp["anchors"]}; errors {len(cp["errors"])}',flush=True)
    ext.frozen()
    require(sha(path)==ch and sha(AUDIT/'report.json')==config['audit_report_sha256']
            and sha(AUDIT/'config.json')==EXPECTED_AUDIT_CONFIG and sha(AUDIT/'triage.csv')==EXPECTED_TRIAGE,
            'Configuration or audit changed during run')
    require(config['metadata']=={'full':ext.stat_signature(TRAIN/'metadata.sqlite'), 'debug':ext.stat_signature(DEBUG/'metadata.sqlite')},'Metadata changed during run')
    for sid,media in config['media'].items():
        require(media=={n:ext.stat_signature(ROOT/specs[sid]['relative_path']/n) for n in pre.REQUIRED},'Media changed: '+sid)
    good=[r for r in results if not r['errors'] and r['frames_loaded']==r['frames_expected']]
    rows=[dict(t,tier=tiers[r['sequence_id']],split='train',origin='debug',
               domain_group='primary_category' if r['sequence_id'] in PRIMARY else 'auxiliary_category',
               relative_path=specs[r['sequence_id']]['relative_path']) for r in good for t in r['triplets']]
    require(len(rows)==len({(r['sequence_id'],r['ref_frame']) for r in rows}), 'Duplicate triplet reference')
    ext.write_csv(RUN/'triplets.csv',rows,['sequence_id','category','ref_frame','src1','src2','tier','split','origin','domain_group','relative_path'])
    import numpy as np
    report=dict(status='complete_candidate_index' if len(good)==len(ids) and not errors else 'incomplete_retry_required',
        candidates=len(ids),fully_loaded_sequences=len(good),resumed=resumed,
        frames_expected=sum(len(scheduled_frames(idx.schedule(specs[s]['numbers']))) for s in ids),
        frames_loaded=sum(r['frames_loaded'] for r in results),
        anchors=sum(len(idx.schedule(specs[s]['numbers'])) for s in ids),accepted_triplets=len(rows),
        provisional_triplets_excluded=sum(len(r['triplets']) for r in results if r not in good),
        sequences_with_triplets=len({r['sequence_id'] for r in rows}),
        zero_triplet_sequences=[r['sequence_id'] for r in good if not r['triplets']],
        failed_sequences=sorted(set(ids)-{r['sequence_id'] for r in good}),errors=errors,
        rejected_anchor_reasons=dict(collections.Counter(x['reason'] for r in results for x in r['rejected'])),
        by_tier={k:sum(r['tier']==k for r in rows) for k in 'AB'},
        by_domain={k:dict(sequences_with_triplets=len({r['sequence_id'] for r in rows if r['domain_group']==k}),triplets=sum(r['domain_group']==k for r in rows)) for k in ('primary_category','auxiliary_category')},
        median_confidence_fraction=float(np.median([r['confidence_fraction'] for r in rows])) if rows else None,
        config_sha256=ch,triplets_sha256=sha(RUN/'triplets.csv'),
        caveats='Training candidates only. H2 provisional; pseudo-depth selection; no SfM intervals yet. Category membership not proof of physical rigidity or usefulness. No physical-object deduplication. Original train/val/test untouched; no merge.')
    ext.atomic_json(RUN/'report.json',report)
    print(json.dumps(report,indent=2,allow_nan=False));print('Index:',RUN/'triplets.csv')
    if report['status']!='complete_candidate_index':sys.exit(1)

if __name__=='__main__':main()
