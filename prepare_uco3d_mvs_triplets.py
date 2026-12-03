"""Mechanical3D: development-only MVS triplets, H2 provisional.
Run from project root alongside the previous scripts. No training split,
no bulk cache, no downloads, no changes to original data.
"""
import argparse
import csv
import json
import os
import sqlite3
import sys
from collections import Counter
from itertools import product

import cv2
import numpy as np

from download_uco3d_training import ROOT, TRAIN, OUT, PLAN, DB, metadata_check
from prepare_uco3d_mvs_geometry import prepare_frame, warp, WIDTH, HEIGHT
from compare_uco3d_depth_domains import hypotheses
from audit_uco3d_distortion import capture_distortion

# Provisional development thresholds, NOT calibrated confidence probabilities.
OFFSETS = (5, 10, 15)
ANCHORS = (.2, .5, .8)
MIN_POINTS = 100
MIN_OVERLAP = .50
MIN_AGREEMENT = .60
MAX_MEDIAN_ERROR = .05
MIN_ANGLE, MAX_ANGLE = 2., 35.
MIN_BASELINE, MAX_BASELINE = .01, .5  # baseline / reference median axial depth
DOMAIN_TOL = .02
DEPTH_TOL = .05
CYCLE_TOL_PX = 2.
MIN_CONF_FRAC = .20


def prepare_h2(raw, rect, coeffs):
    """Use official rectified RGB/K + unchanged HDF5 depth, with a conservative
    optical-ambiguity gate. Agreement of H1/H2 is not proof of native domain.
    """
    h = hypotheses(raw, rect, coeffs)
    p = prepare_frame(rect)
    a,b = h['depth']
    common = h['common']
    stable = common & (np.abs(a-b) <= DOMAIN_TOL * np.maximum(b, 1e-8))
    # Same nearest-neighbour pixel transform as the reference depth.
    stable = warp(stable.astype(np.uint8), p['A'], WIDTH, HEIGHT, cv2.INTER_NEAREST)>0
    valid = p['valid_mask'][0].copy()
    safe = stable & valid
    return dict(rgb=p['rgb'], K=p['K'], R=p['R'], t=p['t'], A=p['A'],
                depth=p['depth'][0], valid=valid, safe=safe,
                fg=p['foreground'][0], image_support=p['image_support'][0],
                domain_fraction=float(safe.sum()/max(1,valid.sum())),
                map_iou=h['mask_iou'])


def world_points(f, y, x):
    rays = np.column_stack([x,y,np.ones(len(x))]) @ np.linalg.inv(f['K']).T
    return (rays*f['depth'][y,x,None]-f['t'])@f['R']


def project(f, world):
    q=world@f['R'].T+f['t']; z=q[:,2]
    uv=np.full((len(q),2),np.nan)
    good=np.isfinite(q).all(axis=1)&(z>1e-8)
    uv[good]=(q[good]@f['K'].T)[:,:2]/z[good,None]
    return uv,z


def center(f):
    return -f['R'].T@f['t']


def directed(a,b):
    """All safe reference pixels; positive projected Z; nearest target depth;
    depth consistency and backprojection cycle. No censoring of reported errors.
    Behind/front mismatches are not distinguished as true occlusions.
    """
    y,x=np.where(a['safe']); n=len(x)
    agreement_mask=np.zeros_like(a['safe'])
    result=dict(sampled=n, comparable=0, overlap=0., agreement5=0.,
                median_absrel=None, cycle_agreement=0., baseline_normalized=None,
                angle_deg=None, accepted=False)
    if n==0:return result,agreement_mask
    world=world_points(a,y,x)
    origin_a,origin_b=center(a),center(b)
    target=np.median(world,axis=0)
    va,vb=target-origin_a,target-origin_b
    denom=np.linalg.norm(va)*np.linalg.norm(vb)
    if denom>1e-12:
        result['angle_deg']=float(np.degrees(np.arccos(np.clip(va@vb/denom,-1,1))))
    result['baseline_normalized']=float(np.linalg.norm(origin_a-origin_b)/np.median(a['depth'][y,x]))
    uv,z=project(b,world)
    h,w=b['safe'].shape
    inside=np.isfinite(uv).all(axis=1)&(z>0)&(uv[:,0]>=0)&(uv[:,0]<=w-1)&(uv[:,1]>=0)&(uv[:,1]<=h-1)
    ids=np.flatnonzero(inside)
    u,v=np.rint(uv[ids]).astype(int).T
    keep=b['safe'][v,u]; ids,u,v=ids[keep],u[keep],v[keep]
    result['comparable']=int(len(ids));result['overlap']=float(len(ids)/n)
    if not len(ids):return result,agreement_mask
    rel=np.abs(z[ids]-b['depth'][v,u])/b['depth'][v,u]
    back,back_z=project(a,world_points(b,v,u))
    cycle=np.linalg.norm(back-np.column_stack([x[ids],y[ids]]),axis=1)
    depth_ok=rel<=DEPTH_TOL
    good=depth_ok & np.isfinite(cycle)&(cycle<=CYCLE_TOL_PX)&(back_z>0)
    agreement_mask[y[ids[good]],x[ids[good]]]=True
    result.update(agreement5=float(depth_ok.mean()),median_absrel=float(np.median(rel)),cycle_agreement=float(good.mean()))
    angle=result['angle_deg']; baseline=result['baseline_normalized']
    result['accepted']=bool(len(ids)>=MIN_POINTS and result['overlap']>=MIN_OVERLAP
        and result['agreement5']>=MIN_AGREEMENT and result['median_absrel']<=MAX_MEDIAN_ERROR
        and angle is not None and MIN_ANGLE<=angle<=MAX_ANGLE
        and MIN_BASELINE<=baseline<=MAX_BASELINE)
    return result,agreement_mask


def confidence(a,m1,m2):
    count=m1.astype(np.uint8)+m2.astype(np.uint8)
    weight=(count.astype(np.float32)/2)*a['safe']
    return weight


def choose(ref, left, right, frames, cache):
    # Require one earlier and one later source (temporal diversity only).
    # Prefer coverage verified by both directions; choose pair jointly for support.
    options=[]
    for i,j in product(left,right):
        if not (cache[ref,i][0]['accepted'] and cache[i,ref][0]['accepted']
                and cache[ref,j][0]['accepted'] and cache[j,ref][0]['accepted']):continue
        weight=confidence(frames[ref],cache[ref,i][1],cache[ref,j][1])
        n=int((weight>0).sum()); frac=n/max(1,int(frames[ref]['valid'].sum()))
        if n<MIN_POINTS or frac<MIN_CONF_FRAC:continue
        both=int((weight==1).sum())
        score=(float(weight.sum()),both,-max(abs(i-ref),abs(j-ref)),-i,-j)
        options.append((score,i,j,weight,frac))
    if not options:return None
    _,i,j,w,frac=max(options,key=lambda r:r[0])
    return i,j,w,frac


def write_csv(path, rows, fallback):
    fields=list(dict.fromkeys(k for row in rows for k in row)) or fallback
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        wr=csv.DictWriter(f,fieldnames=fields);wr.writeheader();wr.writerows(rows)


def save_example(path, sid, numbers, fs, weight):
    # Development example only. No GT-derived depth hypotheses are exported.
    np.savez_compressed(path, sequence_id=np.array(sid), frame_numbers=np.array(numbers),
        images=np.stack([f['rgb'] for f in fs]).astype(np.float32),
        intrinsics=np.stack([f['K'] for f in fs]).astype(np.float32),
        rotations=np.stack([f['R'] for f in fs]).astype(np.float32),
        translations=np.stack([f['t'] for f in fs]).astype(np.float32),
        foreground=np.stack([f['fg'][None] for f in fs]),
        image_support=np.stack([f['image_support'][None] for f in fs]),
        depth_ref_pseudo=fs[0]['depth'][None].astype(np.float32),
        valid_mask=fs[0]['valid'][None], domain_stable_mask=fs[0]['safe'][None],
        confidence_weight=weight[None].astype(np.float32))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--limit',type=int,default=10)
    args=p.parse_args()
    if not 1<=args.limit<=10:p.error('Use 1..10 development sequences only')
    crop=json.loads((OUT/'uco3d_crop_report_batch_10.json').read_text(encoding='utf-8-sig'))
    ids=list(dict.fromkeys(r['sequence_id'] for r in crop['frames'] if r['ok']))[:args.limit]
    if len(ids)!=args.limit:raise ValueError('Insufficient development IDs')
    plan={s['sequence_id']:s for s in json.loads(PLAN.read_text(encoding='utf-8-sig'))['sequences']}
    triage=json.loads((OUT/'uco3d_sequence_triage_v1.json').read_text(encoding='utf-8-sig'))['sequence_ids']
    if not set(ids)<=set(triage['A']):raise ValueError('Development IDs not all group A')
    ns=metadata_check([plan[s] for s in ids]); schedules={}; candidates={}
    for sid,nums in ns.items():
        choices={}
        for q in ANCHORS:
            i=round(q*(len(nums)-1))
            choices[nums[i]]=([nums[i-d] for d in OFFSETS if i-d>=0], [nums[i+d] for d in OFFSETS if i+d<len(nums)])
        candidates[sid]=choices
        schedules[sid]=sorted({n for ref,(l,r) in choices.items() for n in [ref]+l+r})
    tag=f'batch_{len(ids)}'; subset=TRAIN/'set_lists'/f'set_lists_mvs_triplet_dev_{tag}.sqlite'
    subset.parent.mkdir(parents=True,exist_ok=True)
    with sqlite3.connect(subset) as c:
        c.execute('CREATE TABLE IF NOT EXISTS set_lists (frame_number INTEGER, sequence_name TEXT, subset TEXT)')
        c.execute('DELETE FROM set_lists');c.executemany('INSERT INTO set_lists VALUES (?,?,?)',[(n,s,'triplet_dev') for s,nums in schedules.items() for n in nums])
    os.environ['UCO3D_DATASET_ROOT']=str(TRAIN);sys.path.insert(0,str(ROOT/'uco3d'))
    from uco3d import UCO3DDataset,UCO3DFrameDataBuilder
    def dataset(flag):
        builder=UCO3DFrameDataBuilder(apply_alignment=True,load_images=True,load_depths=True,load_masks=True,load_depth_masks=True,
            load_point_clouds=False,load_segmented_point_clouds=False,load_sparse_point_clouds=False,load_gaussian_splats=False,
            box_crop=False,load_frames_from_videos=True,undistort_loaded_blobs=flag)
        ds=UCO3DDataset(sqlite_metadata_file=str(DB),subset_lists_file=str(subset),subsets=['triplet_dev'],frame_data_builder=builder,pick_sequences=tuple(ids))
        if len(ds)!=sum(map(len,schedules.values())):raise ValueError('Unexpected dataset length')
        return ds
    raw_ds,rect_ds=dataset(False),dataset(True)
    frames_rows=[];pair_rows=[];triplets=[];rejected=[];errors=[];examples=[]
    examples_dir=OUT/f'uco3d_mvs_triplet_examples_{tag}';examples_dir.mkdir(parents=True,exist_ok=True)
    for sid in ids:
        fs={}; cat=plan[sid]['category']; print(f'\n{cat} {sid}',flush=True)
        for n in schedules[sid]:
            try:
                raw=raw_ds[(sid,n)]
                with capture_distortion() as calls:rect=rect_ds[(sid,n)]
                if not calls or not all(d.shape==calls[0][1].shape and np.allclose(d,calls[0][1],atol=1e-10,rtol=0) for _,d in calls):raise ValueError('Optical model capture failed')
                f=prepare_h2(raw,rect,calls[0][1]);fs[n]=f
                frames_rows.append(dict(sequence_id=sid,category=cat,frame=n,valid_pixels=int(f['valid'].sum()),stable_pixels=int(f['safe'].sum()),domain_fraction=f['domain_fraction'],mask_map_iou=f['map_iou']))
            except Exception as e:
                errors.append(dict(sequence_id=sid,frame=n,error=str(e)));print(f'  FRAME {n} ERROR {e}',flush=True)
        cache={}; saved=False
        for ref,(left,right) in candidates[sid].items():
            if ref not in fs:
                rejected.append(dict(sequence_id=sid,ref_frame=ref,reason='reference_load_failed'));continue
            l=[n for n in left if n in fs];r=[n for n in right if n in fs]
            for src in l+r:
                for a,b in ((ref,src),(src,ref)):
                    if (a,b) not in cache:
                        metrics,m=directed(fs[a],fs[b]);cache[a,b]=(metrics,m)
                        pair_rows.append(dict(sequence_id=sid,category=cat,ref_frame=a,src_frame=b,**metrics))
            result=choose(ref,l,r,fs,cache)
            if result is None:
                rejected.append(dict(sequence_id=sid,ref_frame=ref,reason='no_bidirectional_pair_combination_with_confidence_support'))
                print(f'  REF {ref}: REJECTED',flush=True);continue
            i,j,weight,frac=result
            row=dict(sequence_id=sid,category=cat,ref_frame=ref,src1=i,src2=j,confidence_pixels=int((weight>0).sum()),both_sources_pixels=int((weight==1).sum()),confidence_fraction=frac,
                src1_angle_deg=cache[ref,i][0]['angle_deg'],src2_angle_deg=cache[ref,j][0]['angle_deg'],src1_overlap=cache[ref,i][0]['overlap'],src2_overlap=cache[ref,j][0]['overlap'])
            triplets.append(row)
            print(f'  REF {ref} -> {i}, {j} OK conf={frac:.1%} both={row["both_sources_pixels"]} angles={row["src1_angle_deg"]:.1f}/{row["src2_angle_deg"]:.1f}',flush=True)
            if not saved:
                path=examples_dir/f'{sid}_{ref}.npz';save_example(path,sid,[ref,i,j],[fs[ref],fs[i],fs[j]],weight);examples.append(str(path));saved=True
        print(f'  FRAMES {len(fs)}/{len(schedules[sid])}',flush=True)
    for name,rows,fields in [('frames',frames_rows,['sequence_id','frame']),('pairs',pair_rows,['sequence_id','ref_frame','src_frame']),('triplets',triplets,['sequence_id','ref_frame','src1','src2']),('rejected',rejected,['sequence_id','ref_frame','reason'])]:
        write_csv(OUT/f'uco3d_mvs_{name}_{tag}.csv',rows,fields)
    report=dict(status='development_only_H2_provisional',sequences=len(ids),development_sequence_ids=ids,
        expected_frames=sum(map(len,schedules.values())),loaded_frames=len(frames_rows),expected_anchors=sum(map(len,candidates.values())),
        directional_pairs=len(pair_rows),accepted_directional_pairs=sum(r['accepted'] for r in pair_rows),
        accepted_triplets=len(triplets),rejected_anchors=len(rejected),sequences_with_triplets=len({r['sequence_id'] for r in triplets}),
        median_confidence_fraction=float(np.median([r['confidence_fraction'] for r in triplets])) if triplets else None,
        median_domain_stable_fraction=float(np.median([r['domain_fraction'] for r in frames_rows])) if frames_rows else None,
        thresholds=dict(min_points=MIN_POINTS,min_overlap=MIN_OVERLAP,min_agreement=MIN_AGREEMENT,max_median_error=MAX_MEDIAN_ERROR,angle_deg=[MIN_ANGLE,MAX_ANGLE],normalized_baseline=[MIN_BASELINE,MAX_BASELINE],domain_tol=DOMAIN_TOL,depth_tol=DEPTH_TOL,cycle_tol_px=CYCLE_TOL_PX,min_confidence_fraction=MIN_CONF_FRAC),
        errors=errors,examples=examples,caveats='H2 provisional; H1/H2 agreement and pseudo-depth cycles not independent GT; temporal source diversity, not guaranteed angular diversity; no exact occlusion handling; thresholds development only; no depth range yet; no final split.')
    path=OUT/f'uco3d_mvs_triplet_report_{tag}.json';path.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print('\nMVS TRIPLET DEVELOPMENT SUMMARY');print(json.dumps(report,indent=2));print('Report:',path)
    if errors:sys.exit(1)

if __name__=='__main__':main()
