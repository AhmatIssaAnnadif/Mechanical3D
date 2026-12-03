"""Mechanical3D: development-only SfM depth ranges, no target-derived bounds.
Run beside the existing project scripts. No downloads or source edits.
"""
import argparse
import csv
import gc
import json
import os
import sqlite3
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from download_uco3d_training import ROOT, TRAIN, OUT, DB
from prepare_uco3d_mvs_geometry import arr, camera_to_cv, crop_affine, warp, WIDTH, HEIGHT
import build_uco3d_mvs_index as idx
import prepare_uco3d_mvs_triplets as dev
from diagnose_uco3d_mvs_resume import config_now, differences

N_PLANES = 32
MIN_POINTS = 30
MIN_CELLS = 8
CELL = 16
P_LOW, P_HIGH = 2, 98
MARGIN_MEDIAN = .10
MARGIN_SPAN = .25
V2 = OUT / 'uco3d_mvs_train_index_v2'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def geometry_only(frame):
    """Exactly the same foreground crop and camera convention as prepare_frame.
    No depth, depth mask or confidence is read here.
    """
    fg = arr(frame.fg_probability).squeeze()
    require(fg.ndim == 2 and np.isfinite(fg).all(), 'Invalid foreground')
    cm = np.ones_like(fg, dtype=bool)
    if frame.mask_crop is not None:
        crop = arr(frame.mask_crop).squeeze()
        require(crop.shape == fg.shape and np.isfinite(crop).all(), 'Invalid crop support')
        cm = crop > .5
    fg = (fg > .5) & cm
    A, _ = crop_affine(fg)
    K, R, t = camera_to_cv(frame.camera, fg.shape)
    mask = warp(fg.astype(np.uint8), A, WIDTH, HEIGHT, cv2.INTER_NEAREST) > 0
    return dict(K=A@K, R=R, t=t, A=A, fg=mask)


def projected_support(points, view):
    uv, z = dev.project(view, points)
    h,w = view['fg'].shape
    inside = np.isfinite(uv).all(axis=1) & np.isfinite(z) & (z>0)
    inside &= (uv[:,0]>=0)&(uv[:,0]<=w-1)&(uv[:,1]>=0)&(uv[:,1]<=h-1)
    ids = np.flatnonzero(inside)
    xy = np.rint(uv[ids]).astype(int)
    hits = np.zeros(len(points), dtype=bool)
    hits[ids] = view['fg'][xy[:,1],xy[:,0]]
    return hits, uv, z


def cell_count(uv, mask):
    xy = np.floor(uv[mask]/CELL).astype(int)
    return len(np.unique(xy, axis=0))


def estimate_range(points, views):
    """Pure input-only estimator. All clouds and camera poses must share a frame.
    Prefer ref + >=1 source silhouette; reference-only fallback is labelled.
    Silhouette membership is not proof of visibility or object membership.
    """
    points = np.asarray(points, dtype=np.float64)
    require(points.ndim==2 and points.shape[1]==3, 'Invalid sparse cloud shape')
    points = points[np.isfinite(points).all(axis=1)]
    require(len(views)==3, 'Expected exactly three views')
    ref, uv, z = projected_support(points, views[0])
    src1, _, _ = projected_support(points, views[1])
    src2, _, _ = projected_support(points, views[2])
    multi = ref & (src1 | src2)
    n_ref, n_multi = int(ref.sum()), int(multi.sum())
    c_ref, c_multi = cell_count(uv, ref), cell_count(uv, multi)
    row = dict(sparse_points=len(points), reference_mask_points=n_ref,
               multiview_mask_points=n_multi, reference_cells=c_ref, multiview_cells=c_multi)
    if n_multi >= MIN_POINTS and c_multi >= MIN_CELLS:
        keep, mode = multi, 'multiview_silhouette'
    elif n_ref >= MIN_POINTS and c_ref >= MIN_CELLS:
        keep, mode = ref, 'reference_only_fallback'
    else:
        return dict(row, range_ok=False, range_mode='insufficient_sfm_support')
    qlo, med, qhi = np.percentile(z[keep], [P_LOW,50,P_HIGH])
    margin = max(MARGIN_MEDIAN*med, MARGIN_SPAN*(qhi-qlo))
    near = max(.1*qlo, qlo-margin)
    far = qhi+margin
    require(np.isfinite([near,far]).all() and 0<near<far, 'Invalid range')
    return dict(row, range_ok=True, range_mode=mode, used_points=int(keep.sum()),
                sparse_q02=float(qlo), sparse_median=float(med), sparse_q98=float(qhi),
                margin=float(margin), depth_min=float(near), depth_max=float(far),
                relative_range_width=float((far-near)/med))


def hypotheses(near, far):
    return (np.linspace(near,far,N_PLANES),
            1./np.linspace(1./near,1./far,N_PLANES))


def weighted_quantile(values, weights, q):
    order=np.argsort(values); values=values[order]; weights=weights[order]
    return float(values[min(len(values)-1,np.searchsorted(np.cumsum(weights),q*weights.sum(),side='left'))])


def assess_range(row, ref, weights):
    """Evaluation ONLY, cannot influence the already-computed range."""
    d=ref['depth']; valid=ref['valid']; weights=np.asarray(weights,dtype=np.float64)
    require(d.shape==weights.shape==valid.shape and np.isfinite(weights).all(), 'Invalid evaluation shapes')
    require((weights>=0).all() and (weights[~valid]==0).all(), 'Invalid confidence')
    use=valid & (weights>0)
    require(use.any(), 'No confident pseudo-depth pixels')
    result=dict(valid_pixels=int(valid.sum()), confidence_pixels=int(use.sum()), confidence_weight_sum=float(weights.sum()))
    if not row['range_ok']:return result
    near,far=row['depth_min'],row['depth_max']
    inside=(d>=near)&(d<=far)
    result.update(valid_coverage=float(inside[valid].mean()),
                  confidence_coverage=float(inside[use].mean()),
                  weighted_coverage=float(weights[inside].sum()/weights.sum()),
                  weighted_below=float(weights[d<near].sum()/weights.sum()),
                  weighted_above=float(weights[d>far].sum()/weights.sum()))
    # Evaluate only in-range confident pixels; coverage is reported separately.
    m=use&inside
    if m.any():
        v,w=d[m].astype(np.float64),weights[m]
        for name,planes in zip(('linear','inverse'),hypotheses(near,far)):
            j=np.clip(np.searchsorted(planes,v),1,len(planes)-1)
            error=np.minimum(abs(v-planes[j]),abs(v-planes[j-1]))/v
            result[name+'_nearest_rel_p50']=weighted_quantile(error,w,.5)
            result[name+'_nearest_rel_p95']=weighted_quantile(error,w,.95)
    return result


def make_dataset(subset, ids, expected, depth, rectify, sparse):
    from uco3d import UCO3DDataset, UCO3DFrameDataBuilder
    builder=UCO3DFrameDataBuilder(apply_alignment=True,load_images=True,load_masks=True,
        load_depths=depth,load_depth_masks=depth,load_point_clouds=False,
        load_segmented_point_clouds=False,load_sparse_point_clouds=sparse,load_gaussian_splats=False,
        box_crop=False,load_frames_from_videos=True,undistort_loaded_blobs=rectify)
    ds=UCO3DDataset(sqlite_metadata_file=str(DB),subset_lists_file=str(subset),subsets=['range_dev'],
        frame_data_builder=builder,pick_sequences=tuple(ids))
    require(len(ds)==expected,'Unexpected subset length')
    return ds


def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def verify_inputs():
    split=idx.load(idx.SPLIT_PATH); config=idx.load(idx.RUN/'config.json')
    prov=idx.load(V2/'provenance.json'); report=idx.load(V2/'report_all_train.json')
    require(not differences(config,config_now(split)),'Current configuration differs from V1; investigate first')
    require(prov['v1_config']==config and prov['split_sha256']==idx.file_hash(idx.SPLIT_PATH),'V2 provenance mismatch')
    require(prov['v1_csv_sha256']==idx.file_hash(idx.RUN/'triplets_all_train.csv'),'V1 CSV changed')
    for sid,sha in prov['checkpoint_sha256'].items():
        require(sha==idx.file_hash(idx.RUN/'sequences'/f'{sid}.json'),'V1 checkpoint changed: '+sid)
    require(report['status']=='complete_with_documented_frame_exclusion','V2 incomplete')
    rows=read_csv(V2/'triplets_all_train.csv')
    require(len(rows)==report['accepted_triplets']==2695,'Unexpected V2 index length')
    keys=set(); grouped=defaultdict(list)
    for r in rows:
        sid=r['sequence_id']; nums=tuple(int(r[k]) for k in ('ref_frame','src1','src2'))
        require(sid in split['split']['train'] and r['split']=='train' and len(set(nums))==3,'Invalid V2 triplet')
        require((sid,nums[0]) not in keys,'Duplicate V2 reference');keys.add((sid,nums[0]))
        require(not(sid=='32-34309-32422' and 135 in nums),'Excluded frame present')
        grouped[sid].append(dict(r,nums=nums))
    ids=split['development_sequence_ids']
    require(len(ids)==10 and set(ids)<=set(grouped),'Development IDs missing')
    return split, ids, grouped


def summarize(rows, errors):
    good=[r for r in rows if r.get('range_ok') and 'weighted_coverage' in r]
    def median(key):
        a=[r[key] for r in good if key in r];return float(np.median(a)) if a else None
    modes=defaultdict(int)
    for r in rows:modes[r.get('range_mode','error')]+=1
    return dict(status='development_only' if not errors else 'development_with_errors',
        triplets=len(rows),ranges_available=sum(bool(r.get('range_ok')) for r in rows),evaluated=len(good),
        range_modes=dict(modes),median_weighted_coverage=median('weighted_coverage'),
        median_valid_coverage=median('valid_coverage'),
        ranges_with_coverage_ge_95pct=sum(r['weighted_coverage']>=.95 for r in good),
        ranges_with_coverage_ge_99pct=sum(r['weighted_coverage']>=.99 for r in good),
        median_relative_range_width=median('relative_range_width'),
        median_linear_nearest_rel_p95=median('linear_nearest_rel_p95'),
        median_inverse_nearest_rel_p95=median('inverse_nearest_rel_p95'),errors=errors,
        thresholds=dict(min_points=MIN_POINTS,min_cells=MIN_CELLS,cell_px=CELL,percentiles=[P_LOW,P_HIGH],
                        margin_median=MARGIN_MEDIAN,margin_span=MARGIN_SPAN,planes=N_PLANES),
        caveats='Training development only. SfM and silhouettes required at inference; full-sequence SfM, not three-view-only SfM. H2 provisional. Sparse mask membership approximate, no true visibility test. Pseudo-depth coverage not independent metric ground truth. Nearest-plane error conditional on in-range pixels; not model prediction error. No target-derived bounds or holdout processing.')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--development',action='store_true',required=True);p.parse_args()
    split,ids,grouped=verify_inputs()
    os.environ['UCO3D_DATASET_ROOT']=str(TRAIN);sys.path.insert(0,str(ROOT/'uco3d'))
    OUT.mkdir(exist_ok=True,parents=True)
    all_rows=[];errors=[]
    print('RANGE DEVELOPMENT:',len(ids),'sequences;',sum(len(grouped[s]) for s in ids),'triplets',flush=True)
    for sid in ids:
        items=grouped[sid]; nums=sorted({n for r in items for n in r['nums']})
        local=[]; views={}; prepared={}; points=None
        with tempfile.TemporaryDirectory(prefix='range_dev_',dir=OUT,ignore_cleanup_errors=True) as tmp:
            subset=Path(tmp)/'subset.sqlite'
            with sqlite3.connect(subset) as c:
                c.execute('CREATE TABLE set_lists (frame_number INTEGER, sequence_name TEXT, subset TEXT)')
                c.executemany('INSERT INTO set_lists VALUES (?,?,?)',[(n,sid,'range_dev') for n in nums])
            # Phase 1: depth loading disabled. Bounds are fixed before target access.
            try:
                ds=make_dataset(subset,[sid],len(nums),False,True,True)
                for n in nums:
                    f=ds[(sid,n)]; views[n]=geometry_only(f)
                    if points is None:
                        cloud=f.sequence_sparse_point_cloud
                        require(cloud is not None,'Missing aligned sparse point cloud')
                        points=arr(cloud.xyz).reshape(-1,3).copy()
                del f,ds;gc.collect()
                for r in items:
                    base={k:r[k] for k in ('sequence_id','category','ref_frame','src1','src2','tier','split')}
                    base.update(estimate_range(points,[views[n] for n in r['nums']]))
                    local.append(base)
            except Exception as e:
                errors.append(dict(sequence_id=sid,phase='range_input',error=str(e)))
                local=[dict({k:r[k] for k in ('sequence_id','category','ref_frame','src1','src2','tier','split')},range_ok=False,range_mode='input_error') for r in items]
                all_rows.extend(local);print(sid,'INPUT ERROR',e,flush=True);continue
            # Phase 2: target access for audit only, exact training confidence recreation.
            try:
                raw=make_dataset(subset,[sid],len(nums),True,False,False)
                rect=make_dataset(subset,[sid],len(nums),True,True,False)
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
                        m1=dev.directed(a,b)[1];m2=dev.directed(a,c)[1]
                        w=dev.confidence(a,m1,m2)
                        require(int((w>0).sum())==int(r['confidence_pixels']) and int((w==1).sum())==int(r['both_sources_pixels']),'Confidence differs from V2 index')
                        row.update(assess_range(row,a,w))
                    except Exception as e:errors.append(dict(sequence_id=sid,ref_frame=r['ref_frame'],phase='evaluation',error=str(e)))
            except Exception as e:errors.append(dict(sequence_id=sid,phase='evaluation_load',error=str(e)))
        all_rows.extend(local)
        s=summarize(local,[])
        print(sid,f"ranges {s['ranges_available']}/{len(items)}; evaluated {s['evaluated']}; weighted coverage median {s['median_weighted_coverage']}",flush=True)
    report=summarize(all_rows,errors)
    report['index_sha256']=idx.file_hash(V2/'triplets_all_train.csv');report['split_sha256']=idx.file_hash(idx.SPLIT_PATH)
    report['development_sequence_ids']=ids
    path=OUT/'uco3d_depth_ranges_development_v1.csv'
    dev.write_csv(path,all_rows,['sequence_id','ref_frame','range_ok'])
    idx.atomic_json(OUT/'uco3d_depth_ranges_report_development_v1.json',report)
    print(json.dumps(report,indent=2,allow_nan=False));print('Ranges:',path)
    if errors:sys.exit(1)

if __name__=='__main__':main()
