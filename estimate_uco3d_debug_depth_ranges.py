"""Mechanical3D: input-only SfM ranges for the frozen Debug H2 candidates.
Uses existing range estimator and confidence functions; no holdout data or merge.
Run from project root: python estimate_uco3d_debug_depth_ranges.py --all-debug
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

import numpy as np
import build_uco3d_debug_mvs_index as debug
import build_uco3d_mvs_index as idx
import estimate_uco3d_depth_ranges as base
import filter_uco3d_training as triage
import prepare_uco3d_mvs_triplets as dev

ext=debug.ext
ROOT, OUT, DEBUG, TRAIN, DEST=debug.ROOT,debug.OUT,debug.DEBUG,debug.TRAIN,debug.DEST
SOURCE=debug.RUN
RUN=DEST/'depth_ranges_v1'
require,sha=debug.require,debug.sha
CONFIG_HASH='73244ef142ac653e145c664edc674fded44ad4968294706f284b37e08e99355f'
INDEX_HASH='5e63514e5306cdc622d41e46a6342d9d0abf1ae4c0cedac4fe8bd2816a739f98'
KEYS=('sequence_id','ref_frame','src1','src2')
META=('sequence_id','category','ref_frame','src1','src2','tier','split','origin','domain_group','relative_path')


def identity(row):
    return (row['sequence_id'],*(int(row[k]) for k in KEYS[1:]))


def verify():
    ids,specs,tiers,expected=debug.verify_inputs(idx,triage)
    require(debug.pre.load(SOURCE/'config.json')==expected,'Debug H2 configuration changed')
    report=debug.pre.load(SOURCE/'report.json')
    require(report['status']=='complete_candidate_index' and report['candidates']==52 and report['fully_loaded_sequences']==52
            and report['accepted_triplets']==677 and not report['errors'] and not report['failed_sequences'], 'Debug H2 index incomplete')
    require(sha(SOURCE/'config.json')==report['config_sha256']==CONFIG_HASH and sha(SOURCE/'triplets.csv')==report['triplets_sha256']==INDEX_HASH,'Debug index changed')
    ev=debug.pre.load(OUT/'uco3d_mvs_eval_index_v1'/'config.json')
    require(sha(ROOT/'estimate_uco3d_depth_ranges.py')==ev['range_estimator_sha256'],'Original range estimator changed')
    require(sha(OUT/'uco3d_mvs_eval_index_v1'/'config.json')=='6d75424445e9fd4f0f3da04956b1d0e4568254d0c092025e4d5d7b0019ed686b','Evaluation configuration changed')
    require(base.N_PLANES==32,'Unexpected hypothesis count')
    expected_rows={}; hashes={}
    for sid in ids:
        p=SOURCE/'sequences'/f'{sid}.json';cp=debug.pre.load(p)
        require(debug.check_checkpoint(cp,sid,idx.schedule(specs[sid]['numbers']),CONFIG_HASH),'Incomplete H2 checkpoint: '+sid)
        hashes[sid]=sha(p)
        for r in cp['triplets']:
            k=identity(r);require(k not in expected_rows,'Duplicate checkpoint identity')
            expected_rows[k]=dict(r,tier=tiers[sid],split='train',origin='debug',
                domain_group='primary_category' if sid in debug.PRIMARY else 'auxiliary_category',relative_path=specs[sid]['relative_path'])
    rows=base.read_csv(SOURCE/'triplets.csv');grouped=collections.defaultdict(list);seen=set()
    for r in rows:
        k=identity(r);require(k not in seen and k in expected_rows,'Invalid CSV identity')
        exp=expected_rows[k]
        require(all(r.get(a)==str(b) for a,b in exp.items()),'CSV/checkpoint difference: '+str(k))
        seen.add(k);grouped[k[0]].append(r)
    require(len(rows)==len(seen)==len(expected_rows)==677 and len(grouped)==51 and set(seen)==set(expected_rows),'Unexpected triplet totals')
    require(set(ids)-set(grouped)=={'12-10308-28681'},'Unexpected zero-triplet sequence')
    config=dict(index_sha256=INDEX_HASH,index_config_sha256=CONFIG_HASH,
        index_report_sha256=sha(SOURCE/'report.json'),checkpoint_sha256=hashes,
        frozen_hashes=debug.pre.EXPECTED,media=expected['media'],metadata=expected['metadata'],
        sources={**expected['upstream_sources'],**expected['audit_sources'],
                 'build_uco3d_debug_mvs_index.py':sha(ROOT/'build_uco3d_debug_mvs_index.py'),
                 'estimate_uco3d_depth_ranges.py':sha(ROOT/'estimate_uco3d_depth_ranges.py'),
                 Path(__file__).name:sha(Path(__file__))},
        sampling='inverse_depth',planes=base.N_PLANES,
        thresholds=dict(min_points=base.MIN_POINTS,min_cells=base.MIN_CELLS,cell_px=base.CELL,
            percentiles=[base.P_LOW,base.P_HIGH],margin_median=base.MARGIN_MEDIAN,margin_span=base.MARGIN_SPAN),
        policy='Input-only bounds; target coverage diagnostic only; no merge; no holdout targets')
    return grouped,specs,config


def make_dataset(subset,sid,count,depth,rectify,sparse):
    from uco3d import UCO3DDataset,UCO3DFrameDataBuilder
    builder=UCO3DFrameDataBuilder(dataset_root=str(DEBUG),apply_alignment=True,load_images=True,load_masks=True,
        load_depths=depth,load_depth_masks=depth,load_point_clouds=False,load_segmented_point_clouds=False,
        load_sparse_point_clouds=sparse,load_gaussian_splats=False,box_crop=False,load_frames_from_videos=True,
        undistort_loaded_blobs=rectify)
    ds=UCO3DDataset(sqlite_metadata_file=str(TRAIN/'metadata.sqlite'),subset_lists_file=str(subset),
        subsets=['range_dev'],frame_data_builder=builder,pick_sequences=(sid,))
    require(len(ds)==count,'Unexpected subset length');return ds


def run_one(sid,items,config_hash):
    nums=sorted({n for r in items for n in identity(r)[1:]})
    views={};prepared={};rows=[];errors=[];ds=raw=rect=f=a=b=None
    with tempfile.TemporaryDirectory(prefix='range_',dir=RUN,ignore_cleanup_errors=True) as td:
        subset=Path(td)/'subset.sqlite'
        with closing(sqlite3.connect(subset)) as con:
            con.execute('CREATE TABLE set_lists (frame_number INTEGER, sequence_name TEXT, subset TEXT)')
            con.executemany('INSERT INTO set_lists VALUES (?,?,?)',[(n,sid,'range_dev') for n in nums]);con.commit()
        try:
            # Phase 1: all bounds fixed before any target data are loaded.
            ds=make_dataset(subset,sid,len(nums),False,True,True);points=None
            for n in nums:
                f=ds[(sid,n)];views[n]=base.geometry_only(f)
                if points is None:
                    cloud=f.sequence_sparse_point_cloud
                    require(cloud is not None,'Missing aligned sparse SfM cloud')
                    points=base.arr(cloud.xyz).reshape(-1,3).copy()
            f=ds=None;gc.collect()
            for r in items:
                row={k:r[k] for k in META}
                row.update(base.estimate_range(points,[views[n] for n in identity(r)[1:]]));rows.append(row)
        except Exception as e:
            errors.append(dict(sequence_id=sid,phase='range_input',error=str(e)))
            rows=[dict({k:r[k] for k in META},range_ok=False,range_mode='input_error') for r in items]
        finally:
            f=ds=None;gc.collect()
        if not errors:
            try:
                raw=make_dataset(subset,sid,len(nums),True,False,False)
                rect=make_dataset(subset,sid,len(nums),True,True,False)
                for n in nums:
                    a=raw[(sid,n)]
                    with dev.capture_distortion() as calls:b=rect[(sid,n)]
                    require(calls and all(d.shape==calls[0][1].shape and np.allclose(d,calls[0][1],atol=1e-10,rtol=0) for _,d in calls),'Optical capture failed')
                    f=dev.prepare_h2(a,b,calls[0][1]);prepared[n]=f
                    require(all(np.allclose(f[k],views[n][k],atol=1e-6,rtol=0) for k in ('K','R','t','A')) and np.array_equal(f['fg'],views[n]['fg']),'Input/target geometry mismatch')
                a=b=f=raw=rect=None;gc.collect()
                for r,row in zip(items,rows):
                    try:
                        ref,s1,s2=[prepared[n] for n in identity(r)[1:]]
                        w=dev.confidence(ref,dev.directed(ref,s1)[1],dev.directed(ref,s2)[1])
                        require(int((w>0).sum())==int(r['confidence_pixels']) and int((w==1).sum())==int(r['both_sources_pixels']),'Confidence differs from H2 index')
                        row.update(base.assess_range(row,ref,w))
                    except Exception as e:errors.append(dict(sequence_id=sid,ref_frame=r['ref_frame'],phase='target_diagnostic',error=str(e)))
            except Exception as e:errors.append(dict(sequence_id=sid,phase='target_load',error=str(e)))
            finally:a=b=f=raw=rect=None;gc.collect()
    return dict(sequence_id=sid,config_sha256=config_hash,rows=rows,errors=errors)


def check_checkpoint(cp,sid,items,ch):
    require(cp['sequence_id']==sid and cp['config_sha256']==ch,'Range checkpoint configuration mismatch')
    rows=cp['rows']
    require([identity(r) for r in rows]==[identity(r) for r in items],'Range checkpoint identities mismatch')
    require(all(all(r.get(k)==src[k] for k in META) for r,src in zip(rows,items)),'Range checkpoint metadata mismatch')
    if cp['errors']:return False
    for r in rows:
        require(isinstance(r['range_ok'],bool) and 'confidence_pixels' in r,'Incomplete diagnostic checkpoint')
        if r['range_ok']:
            require(np.isfinite([r['depth_min'],r['depth_max'],r['weighted_coverage']]).all() and 0<r['depth_min']<r['depth_max'] and 0<=r['weighted_coverage']<=1,'Invalid range checkpoint')
    return True


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--all-debug',action='store_true',required=True);p.parse_args()
    sys.path.insert(0,str(ROOT/'uco3d'));os.environ['UCO3D_DATASET_ROOT']=str(DEBUG)
    grouped,specs,config=verify()
    RUN.mkdir(parents=True,exist_ok=True);cpdir=RUN/'sequences';cpdir.mkdir(exist_ok=True)
    path=RUN/'config.json'
    if path.exists():require(debug.pre.load(path)==config,'Range configuration changed; preserve previous run')
    else:ext.atomic_json(path,config)
    ch=sha(path);all_rows=[];errors=[];resumed=0
    print(f'DEBUG SFM RANGES: {len(grouped)} sequences; 677 candidate triplets',flush=True)
    for i,(sid,items) in enumerate(sorted(grouped.items()),1):
        cpfile=cpdir/f'{sid}.json';cp=None
        if cpfile.exists():
            saved=debug.pre.load(cpfile)
            if check_checkpoint(saved,sid,items,ch):cp=saved;resumed+=1
        if cp is None:
            cp=run_one(sid,items,ch);check_checkpoint(cp,sid,items,ch);ext.atomic_json(cpfile,cp)
        all_rows.extend(cp['rows']);errors.extend(cp['errors']);s=base.summarize(cp['rows'],cp['errors'])
        print(f'[{i}/{len(grouped)}] {sid}: ranges {s["ranges_available"]}/{len(items)}; evaluated {s["evaluated"]}; median coverage {s["median_weighted_coverage"]}; errors {len(cp["errors"])}',flush=True)
    _,_,current=verify();require(current==config and sha(path)==ch,'Inputs changed during run')
    require(len(all_rows)==677 and len({identity(r) for r in all_rows})==677,'Range output identity mismatch')
    result=base.summarize(all_rows,errors)
    result.update(status='incomplete_retry_required' if errors else 'complete_candidate_ranges',
        sequences=len(grouped),resumed=resumed,sampling='inverse_depth',config_sha256=ch,index_sha256=INDEX_HASH,
        unavailable=[{k:r[k] for k in KEYS}|{'reason':r['range_mode']} for r in all_rows if not r['range_ok']],
        zero_covered_confidence=[{k:r[k] for k in KEYS} for r in all_rows if r.get('weighted_coverage')==0],
        by_domain={k:base.summarize([r for r in all_rows if r['domain_group']==k],[]) for k in ('primary_category','auxiliary_category')},
        caveats='No merge or holdout processing. H2 provisional. Full-sequence aligned sparse SfM and masks required at inference; silhouette overlap is not visibility. Target coverage is diagnostic, not metric ground truth. Low coverage never widens bounds. Unavailable ranges and zero covered confidence require explicit review before merge.')
    ext.write_csv(RUN/'ranges.csv',all_rows,[*META,'range_ok','range_mode'])
    result['ranges_csv_sha256']=sha(RUN/'ranges.csv');ext.atomic_json(RUN/'report.json',result)
    print(json.dumps(result,indent=2,allow_nan=False));print('Ranges:',RUN/'ranges.csv')
    if errors:sys.exit(1)

if __name__=='__main__':main()
