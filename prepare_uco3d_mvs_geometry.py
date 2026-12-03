"""Mechanical3D: object-centred crop and camera convention test.
No downloads, no training, no edits to source data. Outputs only diagnostics.
The input loader uses undistort_loaded_blobs=False intentionally. Pinhole
projection checks validate the coordinate transform, not optical distortion.
"""
import argparse
import csv
import json
import math
import os
import sqlite3
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from download_uco3d_training import ROOT, TRAIN, OUT, PLAN, DB, diverse_order, metadata_check
from audit_uco3d_training import inspect_frame

WIDTH, HEIGHT = 256, 192
CONTEXT = 0.20  # total extra width/height, 10% on each side before aspect fit
MAX_SCALE = 2.0  # avoid extreme magnification of tiny objects
PROJECTION_TOL = 0.02  # pixels, numerical check only


def arr(t):
    return t.detach().cpu().numpy().astype(np.float64)


def camera_to_cv(camera, shape):
    """Column vectors: X_cv=R@X_world+t; x right, y down, z forward."""
    h, w = shape
    if not camera.in_ndc or not np.array_equal(arr(camera.image_size).reshape(-1), [h, w]):
        raise ValueError('Unexpected camera image size or convention')
    f = arr(camera.focal_length).reshape(2)
    p = arr(camera.principal_point).reshape(2)
    k = min(h, w) / 2.0
    K = np.array([[k*f[0], 0, w/2-k*p[0]], [0, k*f[1], h/2-k*p[1]], [0,0,1.]])
    S = np.diag([-1.,-1.,1.])
    R = S @ arr(camera.R).reshape(3,3).T
    t = S @ arr(camera.T).reshape(3)
    if not all(np.isfinite(x).all() for x in (K,R,t)) or min(K[0,0],K[1,1]) <= 0:
        raise ValueError('Invalid camera')
    if np.linalg.norm(R.T@R-np.eye(3)) >= 1e-3 or abs(np.linalg.det(R)-1) >= 1e-3:
        raise ValueError('Invalid rotation')
    return K,R,t


def crop_affine(fg, width=WIDTH, height=HEIGHT, context=CONTEXT):
    yy,xx = np.where(fg)
    if not len(xx): raise ValueError('Empty foreground')
    x0,x1,y0,y1 = int(xx.min()),int(xx.max()),int(yy.min()),int(yy.max())
    bw,bh = x1-x0+1,y1-y0+1
    s = min(width/((1+context)*bw), height/((1+context)*bh), MAX_SCALE)
    cx,cy = (x0+x1)/2,(y0+y1)/2
    A = np.array([[s,0,(width-1)/2-s*cx], [0,s,(height-1)/2-s*cy], [0,0,1.]])
    return A,(x0,y0,x1+1,y1+1)


def warp(x,A,width,height,interp):
    return cv2.warpAffine(np.ascontiguousarray(x), A[:2], (width,height),
                          flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def prepare_frame(frame, width=WIDTH, height=HEIGHT):
    """Reusable transform; no optical rectification. Arrays CHW or HW, float32.
    A acts on pixel centres in the same convention as the original camera.
    Depth values are never scaled by image zoom. Invalid output depth is zero.
    """
    info, cache = inspect_frame(frame,{})
    if not info['ok'] or cache is None: raise ValueError('Original frame failed audit')
    _,depth,valid,_ = cache
    rgb = arr(frame.image_rgb).astype(np.float32).transpose(1,2,0)
    fg = arr(frame.fg_probability).squeeze() > .5
    cm = np.ones_like(fg) if frame.mask_crop is None else arr(frame.mask_crop).squeeze() > .5
    fg &= cm
    A,bbox = crop_affine(fg,width,height)
    K,R,t = camera_to_cv(frame.camera,depth.shape)
    nearest = cv2.INTER_NEAREST
    support = warp(cm.astype(np.uint8),A,width,height,nearest).astype(bool)
    new_fg = warp(fg.astype(np.uint8),A,width,height,nearest).astype(bool) & support
    new_valid = warp(valid.astype(np.uint8),A,width,height,nearest).astype(bool) & new_fg
    clean_depth = np.where(valid,depth,0).astype(np.float32)
    new_depth = warp(clean_depth,A,width,height,nearest)
    new_valid &= np.isfinite(new_depth) & (new_depth>0)
    new_depth[~new_valid] = 0
    new_rgb = warp(np.where(cm[...,None],rgb,0),A,width,height,cv2.INTER_LINEAR)
    new_rgb[~support]=0
    if not new_valid.any(): raise ValueError('No valid object depth after resize')
    if new_rgb.shape != (height,width,3) or not np.isfinite(new_rgb).all():
        raise ValueError('Invalid resized RGB')
    dist = getattr(frame.camera,'colmap_distortion_coeffs',None)
    distortion = None if dist is None else arr(dist).reshape(-1)
    return dict(rgb=np.ascontiguousarray(new_rgb.transpose(2,0,1)), depth=new_depth[None],
                valid_mask=new_valid[None], foreground=new_fg[None], image_support=support[None],
                K=(A@K).astype(np.float64), R=R, t=t, A=A, K_original=K,
                bbox_xyxy=bbox, distortion=distortion, original_valid=valid, original_fg=fg,
                original_depth=depth, original_rgb=rgb)


def project(K,R,t,world):
    xyz=world@R.T+t
    p=xyz@K.T
    return p[:,:2]/p[:,2:3]


def projection_test(frame,result):
    """Compare independent matrix conversion with local uCO3D camera methods."""
    y,x = np.where(result['original_valid'])
    take=np.linspace(0,len(x)-1,min(256,len(x)),dtype=int)
    x,y=x[take],y[take]
    z=result['original_depth'][y,x]
    c=frame.camera
    xyz=torch.tensor(np.stack([x,y,z],axis=1),dtype=c.R.dtype,device=c.R.device)[None]
    with torch.no_grad():
        world=c.unproject_screen_points(xyz,world_coordinates=True)
        original=arr(c.transform_points_screen(world,eps=1e-5)).reshape(-1,2)
    world=arr(world).reshape(-1,3)
    expected=(np.c_[original,np.ones(len(original))] @ result['A'].T)[:,:2]
    old=project(result['K_original'],result['R'],result['t'],world)
    new=project(result['K'],result['R'],result['t'],world)
    e0=float(np.linalg.norm(old-original,axis=1).max())
    e1=float(np.linalg.norm(new-expected,axis=1).max())
    # Verify inverse projection with original axial Z and new continuous pixels.
    rays=np.c_[expected,np.ones(len(expected))]@np.linalg.inv(result['K']).T
    back=(rays*z[:,None]-result['t'])@result['R']
    relative=float(np.max(np.linalg.norm(back-world,axis=1)/np.maximum(z,1e-8)))
    return e0,e1,relative


def preview(result,path):
    def img(rgb): return cv2.cvtColor(np.uint8(np.clip(rgb,0,1)*255),cv2.COLOR_RGB2BGR)
    a=img(result['original_rgb'])
    x0,y0,x1,y1=result['bbox_xyxy']
    cv2.rectangle(a,(x0,y0),(x1-1,y1-1),(0,255,0),3)
    h,w=a.shape[:2]
    s=min(WIDTH/w,HEIGHT/h); nw,nh=max(1,round(w*s)),max(1,round(h*s))
    base=np.zeros((HEIGHT,WIDTH,3),np.uint8)
    base[(HEIGHT-nh)//2:(HEIGHT-nh)//2+nh,(WIDTH-nw)//2:(WIDTH-nw)//2+nw]=cv2.resize(a,(nw,nh),interpolation=cv2.INTER_AREA)
    b=img(result['rgb'].transpose(1,2,0)); c=b.copy()
    mask=result['valid_mask'][0]
    c[mask]=(0.45*c[mask]+0.55*np.array([0,255,0])).astype(np.uint8)
    canvas=np.concatenate([base,b,c],axis=1)
    header=np.zeros((24,canvas.shape[1],3),np.uint8)
    for i,txt in enumerate(('Original + bbox','MVS RGB 256x192','Valid depth (green)')):
        cv2.putText(header,txt,(i*WIDTH+5,17),cv2.FONT_HERSHEY_SIMPLEX,.47,(255,255,255),1,cv2.LINE_AA)
    path.parent.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(path),np.concatenate([header,canvas],axis=0)):
        raise OSError(f'Cannot write {path}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--limit',type=int,default=10)
    args=p.parse_args()
    if args.limit<1: p.error('--limit must be positive')
    plan=json.loads(PLAN.read_text(encoding='utf-8-sig'))['sequences']
    triage=json.loads((OUT/'uco3d_sequence_triage_v1.json').read_text(encoding='utf-8-sig'))['sequence_ids']
    flat=[sid for k in 'ABC' for sid in triage[k]]
    ids=[s['sequence_id'] for s in plan]
    if len(flat)!=len(set(flat)) or len(ids)!=len(set(ids)) or set(flat)!=set(ids):
        raise RuntimeError('Triage and V3 plan do not match')
    allowed=set(triage['A'])
    samples=diverse_order([s for s in plan if s['sequence_id'] in allowed])[:args.limit]
    if not samples: raise RuntimeError('No group A samples')
    numbers=metadata_check(samples)
    schedule={sid:sorted({fs[0],fs[len(fs)//2],fs[-1]}) for sid,fs in numbers.items()}
    tag=f'batch_{len(samples)}'
    subset=TRAIN/'set_lists'/f'set_lists_mvs_crop_{tag}.sqlite'
    subset.parent.mkdir(exist_ok=True,parents=True)
    with sqlite3.connect(subset) as conn:
        conn.execute('CREATE TABLE IF NOT EXISTS set_lists (frame_number INTEGER, sequence_name TEXT, subset TEXT)')
        conn.execute('DELETE FROM set_lists')
        conn.executemany('INSERT INTO set_lists VALUES (?,?,?)',[(n,sid,'crop_test') for sid,fs in schedule.items() for n in fs])
    os.environ['UCO3D_DATASET_ROOT']=str(TRAIN)
    sys.path.insert(0,str(ROOT/'uco3d'))
    from uco3d import UCO3DDataset,UCO3DFrameDataBuilder
    builder=UCO3DFrameDataBuilder(apply_alignment=True,load_images=True,load_depths=True,load_masks=True,
        load_depth_masks=True,load_point_clouds=False,load_segmented_point_clouds=False,load_sparse_point_clouds=False,
        load_gaussian_splats=False,box_crop=False,load_frames_from_videos=True,undistort_loaded_blobs=False)
    ds=UCO3DDataset(sqlite_metadata_file=str(DB),subset_lists_file=str(subset),subsets=['crop_test'],
        frame_data_builder=builder,pick_sequences=tuple(schedule))
    expected=sum(map(len,schedule.values()))
    if len(ds)!=expected: raise RuntimeError(f'Unexpected dataset length: {len(ds)} != {expected}')
    print(f'MVS CROP TEST: {len(samples)} group A sequences, {expected} frames; 256x192',flush=True)
    rows=[]
    for sample in samples:
        sid=sample['sequence_id']
        for n in schedule[sid]:
            r=dict(sequence_id=sid,category=sample['category'],frame=n,ok=False)
            try:
                f=ds[(sid,n)]; res=prepare_frame(f)
                e0,e1,er=projection_test(f,res)
                dist=res['distortion']; dmax=None if dist is None or not dist.size else float(np.abs(dist).max())
                pinhole=(dmax is not None and dmax<=1e-8)
                before=float(res['original_valid'].mean()); after=float(res['valid_mask'].mean())
                r.update(ok=bool(e0<=PROJECTION_TOL and e1<=PROJECTION_TOL and er<=1e-4),
                    original_valid_pixels=int(res['original_valid'].sum()),output_valid_pixels=int(res['valid_mask'].sum()),
                    original_valid_fraction=before,output_valid_fraction=after,occupancy_ratio=after/before,
                    original_fg_pixels=int(res['original_fg'].sum()),output_fg_pixels=int(res['foreground'].sum()),
                    scale=float(res['A'][0,0]),bbox_xyxy=list(res['bbox_xyxy']),
                    original_projection_max_px=e0,crop_projection_max_px=e1,roundtrip_relative=er,
                    distortion_max_abs=dmax,pinhole_zero_distortion=pinhole,K=res['K'].tolist(),R=res['R'].tolist(),t=res['t'].tolist(),A=res['A'].tolist())
                if n==schedule[sid][len(schedule[sid])//2]:
                    preview(res,OUT/f'uco3d_crop_previews_{tag}'/f'{sid}_{n}.png')
                print(f'{sample["category"]} {sid} {n} {"OK" if r["ok"] else "FAIL"} valid={r["output_valid_pixels"]} occupancy={100*after:.2f}% projection={e1:.6f}px distortion={dmax}',flush=True)
            except Exception as exc:
                r['ok']=False; r['error']=str(exc); print(f'{sid} {n} ERROR: {exc}',flush=True)
            rows.append(r)
    good=[r for r in rows if r['ok']]
    report=dict(status='crop_coordinate_test_only',expected_frames=expected,successful_frames=len(good),
        zero_distortion_frames=sum(r['pinhole_zero_distortion'] for r in good),
        median_output_valid_pixels=float(np.median([r['output_valid_pixels'] for r in good])) if good else None,
        median_occupancy_ratio=float(np.median([r['occupancy_ratio'] for r in good])) if good else None,
        max_crop_projection_error_px=max((r['crop_projection_max_px'] for r in good),default=None),
        caveats='No optical undistortion, no multi-view triplet validation, no metric accuracy claim. Depth nearest-neighbour; RGB bilinear; occupancy gain is not new detail.',frames=rows)
    jp=OUT/f'uco3d_crop_report_{tag}.json'; cp=OUT/f'uco3d_crop_frames_{tag}.csv'
    jp.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with cp.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    print('\nCROP GEOMETRY SUMMARY')
    for k,v in report.items():
        if k!='frames': print(k,':',v)
    print('Reports:',jp,cp,sep='\n')
    print('Original data unchanged. No training split created.')
    if len(good)!=expected: sys.exit(1)

if __name__=='__main__': main()
