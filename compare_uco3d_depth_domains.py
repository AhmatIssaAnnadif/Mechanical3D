"""Paired diagnostic of native HDF5 depth coordinates, not a calibration proof.
Requires the previously validated Mechanical3D scripts and the crop report.
No downloads, no original data changes. Both hypotheses share rectified RGB/K.
"""
import argparse
import csv
import json
import os
import sqlite3
import sys
from collections import defaultdict

import cv2
import numpy as np
from download_uco3d_training import ROOT, TRAIN, OUT, DB, PLAN, metadata_check
from prepare_uco3d_mvs_geometry import arr, camera_to_cv
from audit_uco3d_distortion import capture_distortion

MIN_POINTS = 100
STRIDE = 4
HYPOTHESES = ('raw_remapped', 'already_rectified')


def remap(x, mx, my, interp):
    return cv2.remap(np.ascontiguousarray(x), mx, my, interp,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def support(frame):
    d = arr(frame.depth_map).squeeze()
    cm = getattr(frame, 'mask_crop', None)
    cm = np.ones(d.shape, bool) if cm is None else arr(cm).squeeze() > .5
    fg = arr(frame.fg_probability).squeeze() > .5
    dm = arr(frame.depth_mask).squeeze() > .5
    if not (d.ndim == 2 and cm.shape == fg.shape == dm.shape == d.shape):
        raise ValueError('Unexpected depth/mask shapes')
    return d, cm, fg, dm


def hypotheses(raw, rect, coeffs):
    d0, c0, f0, m0 = support(raw)
    d1, c1, f1, m1 = support(rect)
    if not np.array_equal(d0, d1, equal_nan=True) or not np.array_equal(m0,m1):
        raise ValueError('Loader changed depth or depth mask: assumptions no longer valid')
    K0,R0,t0 = camera_to_cv(raw.camera,d0.shape)
    K1,R1,t1 = camera_to_cv(rect.camera,d1.shape)
    if not np.allclose(R0,R1,atol=1e-5,rtol=0) or not np.allclose(t0,t1,atol=1e-5,rtol=1e-6):
        raise ValueError('Rectification changed extrinsics')
    h,w = d0.shape
    mx,my = cv2.initUndistortRectifyMap(K0, coeffs, None, K1, (w,h), cv2.CV_32FC1)
    yy,xx = np.indices((h,w),dtype=np.float32)
    shift = np.hypot(mx-xx,my-yy)
    # Compare mask with official corrected foreground as a check on the canvas map.
    mapped_fg = remap((f0&c0).astype(np.float32),mx,my,cv2.INTER_LINEAR)>.5
    rect_fg = f1&c1
    iou = float((mapped_fg&rect_fg).sum()/max(1,(mapped_fg|rect_fg).sum()))
    valid0 = m0 & c0 & np.isfinite(d0) & (d0>0)
    # No interpolation across invalid depth: nearest neighbour for both data paths.
    da = remap(np.where(valid0,d0,0).astype(np.float32),mx,my,cv2.INTER_NEAREST)
    va = remap(valid0.astype(np.uint8),mx,my,cv2.INTER_NEAREST)>0
    db = np.where(m1 & c1 & np.isfinite(d1) & (d1>0),d1,0).astype(np.float32)
    # Use the same rectified foreground and exclude a narrow boundary for comparison.
    interior = cv2.erode(rect_fg.astype(np.uint8),np.ones((3,3),np.uint8))>0
    va &= interior & np.isfinite(da)&(da>0)
    vb = interior & np.isfinite(db)&(db>0)
    common = va & vb
    return dict(K=K1,R=R1,t=t1,depth=(da,db),valid=(va,vb),common=common,
                shift=shift, mask_iou=iou, valid_counts=[int(va.sum()),int(vb.sum())],
                common_count=int(common.sum()), map_shift_p95=float(np.percentile(shift[interior],95)) if interior.any() else None)


def project(frame, world):
    xyz = world @ frame['R'].T + frame['t']
    z = xyz[:,2]
    p = xyz @ frame['K'].T
    uv = np.full((len(z),2),np.nan)
    good = np.isfinite(xyz).all(axis=1)&(z>1e-8)
    uv[good] = p[good,:2]/z[good,None]
    return uv,z


def lookup(frame, uv, mode):
    h,w = frame['common'].shape
    ok = np.isfinite(uv).all(axis=1)
    ok &= (uv[:,0]>=-.5)&(uv[:,0]<w-.5)&(uv[:,1]>=-.5)&(uv[:,1]<h-.5)
    ids = np.flatnonzero(ok)
    xy = np.rint(uv[ids]).astype(int)
    x,y = xy[:,0],xy[:,1]
    inside = (x>=0)&(x<w)&(y>=0)&(y<h)
    ids,x,y = ids[inside],x[inside],y[inside]
    keep = frame['common'][y,x]
    ids,x,y = ids[keep],x[keep],y[keep]
    d = np.full(len(uv),np.nan)
    s = np.full(len(uv),np.nan)
    d[ids] = frame['depth'][mode][y,x]
    s[ids] = frame['shift'][y,x]
    return d,s


def paired_metrics(ea, eb, mask, prefix=''):
    mask = mask & np.isfinite(ea)&np.isfinite(eb)
    a,b = ea[mask],eb[mask]
    result = {prefix+'n':int(len(a))}
    for name,e in zip(HYPOTHESES,(a,b)):
        result[prefix+name+'_median_absrel'] = float(np.median(e)) if len(e) else None
        result[prefix+name+'_mean_absrel'] = float(np.mean(e)) if len(e) else None
        result[prefix+name+'_agreement_5pct'] = float(np.mean(e<=.05)) if len(e) else None
    result[prefix+'paired_median_delta_raw_minus_rect'] = float(np.median(a-b)) if len(a) else None
    return result


def compare_pair(a,b):
    y,x = np.where(a['common'][::STRIDE,::STRIDE]); y*=STRIDE; x*=STRIDE
    uv = np.c_[x,y,np.ones(len(x))]
    rays = uv @ np.linalg.inv(a['K']).T
    errors=[]; shifts=[]
    for mode in range(2):
        world=(rays*a['depth'][mode][y,x,None]-a['t'])@a['R']
        p,z=project(b,world)
        d,s=lookup(b,p,mode)
        e=np.full(len(x),np.nan)
        keep=np.isfinite(d)&(d>0)&(z>0)
        e[keep]=np.abs(z[keep]-d[keep])/d[keep]
        errors.append(e); shifts.append(s)
    common=np.isfinite(errors[0])&np.isfinite(errors[1])
    high=(a['shift'][y,x]>=.5)|(np.minimum(shifts[0],shifts[1])>=.5)
    r=dict(sampled=int(len(x)),common_fraction=float(common.sum()/max(1,len(x))))
    r.update(paired_metrics(*errors,common))
    r.update(paired_metrics(*errors,common&high,'shift_ge_0p5_'))
    return r


def compare_cloud(frame, world, cell=4):
    uv,z=project(frame,world)
    h,w=frame['common'].shape
    good=np.isfinite(uv).all(axis=1)&(z>0)&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
    ids=np.flatnonzero(good)
    if len(ids):
        xy=np.floor(uv[ids]/cell).astype(np.int64)
        key=xy[:,1]*((w+cell-1)//cell)+xy[:,0]
        order=np.lexsort((z[ids],key))
        sorted_keys=key[order]
        first=np.r_[True,sorted_keys[1:]!=sorted_keys[:-1]]
        ids=ids[order[first]]
    p,z=uv[ids],z[ids]
    da,shift=lookup(frame,p,0); db,_=lookup(frame,p,1)
    common=np.isfinite(da)&np.isfinite(db)&(z>0)
    ea=np.abs(da-z)/z; eb=np.abs(db-z)/z
    r=dict(cloud_points=int(len(world)),front_cell_points=int(len(ids)),cell_px=cell)
    r.update(paired_metrics(ea,eb,common))
    r.update(paired_metrics(ea,eb,common&(shift>=.5),'shift_ge_0p5_'))
    return r


def summarize(rows, prefix=''):
    rows=[r for r in rows if r.get(prefix+'n',0)>=MIN_POINTS]
    groups=defaultdict(list)
    for r in rows: groups[r['sequence_id']].append(r)
    vals=[]
    for sid,rs in groups.items():
        a=float(np.median([r[prefix+HYPOTHESES[0]+'_median_absrel'] for r in rs]))
        b=float(np.median([r[prefix+HYPOTHESES[1]+'_median_absrel'] for r in rs]))
        vals.append((a,b))
    return dict(supported_comparisons=len(rows),supported_sequences=len(vals),
                median_sequence_raw_remapped=float(np.median([a for a,b in vals])) if vals else None,
                median_sequence_already_rectified=float(np.median([b for a,b in vals])) if vals else None,
                median_paired_sequence_delta_raw_minus_rect=float(np.median([a-b for a,b in vals])) if vals else None,
                raw_lower=sum(a<b for a,b in vals),rectified_lower=sum(b<a for a,b in vals),ties=sum(a==b for a,b in vals))


def write_csv(path,rows):
    if not rows: return
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--limit',type=int,default=10)
    args=p.parse_args()
    if not 1<=args.limit<=10:p.error('limit must be 1..10 (development sequences only)')
    crop=json.loads((OUT/'uco3d_crop_report_batch_10.json').read_text(encoding='utf-8-sig'))
    ids=list(dict.fromkeys(r['sequence_id'] for r in crop['frames'] if r['ok']))[:args.limit]
    if len(ids)!=args.limit: raise ValueError('Not enough successful crop sequences')
    by_id={s['sequence_id']:s for s in json.loads(PLAN.read_text(encoding='utf-8-sig'))['sequences']}
    numbers=metadata_check([by_id[s] for s in ids]); schedules={}; pairs={}; anchors={}
    for sid,ns in numbers.items():
        centers=[round(q*(len(ns)-1)) for q in (.2,.5,.8)]
        anchors[sid]={ns[i] for i in centers}; links=set()
        for i in centers:
            for delta in (-5,5):
                j=i+delta
                if 0<=j<len(ns):links.update(((ns[i],ns[j]),(ns[j],ns[i])))
        pairs[sid]=sorted(links);schedules[sid]=sorted({n for pair in links for n in pair})
    tag=f'batch_{len(ids)}'
    subset=TRAIN/'set_lists'/f'set_lists_depth_domain_{tag}.sqlite'
    with sqlite3.connect(subset) as conn:
        conn.execute('CREATE TABLE IF NOT EXISTS set_lists (frame_number INTEGER, sequence_name TEXT, subset TEXT)')
        conn.execute('DELETE FROM set_lists');conn.executemany('INSERT INTO set_lists VALUES (?,?,?)',[(n,sid,'diagnostic') for sid,ns in schedules.items() for n in ns])
    os.environ['UCO3D_DATASET_ROOT']=str(TRAIN);sys.path.insert(0,str(ROOT/'uco3d'))
    from uco3d import UCO3DDataset,UCO3DFrameDataBuilder
    def dataset(flag):
        builder=UCO3DFrameDataBuilder(apply_alignment=True,load_images=True,load_depths=True,load_masks=True,load_depth_masks=True,
            load_point_clouds=False,load_segmented_point_clouds=flag,load_sparse_point_clouds=False,load_gaussian_splats=False,
            box_crop=False,load_frames_from_videos=True,undistort_loaded_blobs=flag)
        ds=UCO3DDataset(sqlite_metadata_file=str(DB),subset_lists_file=str(subset),subsets=['diagnostic'],frame_data_builder=builder,pick_sequences=tuple(ids))
        if len(ds)!=sum(map(len,schedules.values())):raise ValueError('Unexpected dataset size')
        return ds
    raw_ds,rect_ds=dataset(False),dataset(True)
    frames=[];pair_rows=[];cloud_rows=[];errors=[]
    for sid in ids:
        cache={};cat=by_id[sid]['category']
        print(f'\n{cat} {sid}',flush=True)
        for n in schedules[sid]:
            base=dict(sequence_id=sid,category=cat,frame=n)
            try:
                raw=raw_ds[(sid,n)]
                with capture_distortion() as calls:rect=rect_ds[(sid,n)]
                if not calls or not all(d.shape==calls[0][1].shape and np.allclose(d,calls[0][1],atol=1e-10,rtol=0) for _,d in calls):raise ValueError('Cannot establish actual optical model')
                f=hypotheses(raw,rect,calls[0][1]); cache[n]=f
                frames.append(dict(base,ok=True,mask_iou=f['mask_iou'],common_count=f['common_count'],raw_valid=f['valid_counts'][0],rect_valid=f['valid_counts'][1],map_shift_p95=f['map_shift_p95']))
                if n in anchors[sid]:
                    cloud=rect.sequence_segmented_point_cloud
                    world=arr(cloud.xyz).reshape(-1,3);world=world[np.isfinite(world).all(axis=1)]
                    cloud_rows.append(dict(base,**compare_cloud(f,world)))
            except Exception as exc:
                errors.append(dict(base,error=str(exc)));print(f'  FRAME {n} ERROR {exc}',flush=True)
        for i,j in pairs[sid]:
            if i in cache and j in cache:
                try:pair_rows.append(dict(sequence_id=sid,category=cat,ref=i,src=j,**compare_pair(cache[i],cache[j])))
                except Exception as exc:errors.append(dict(sequence_id=sid,ref=i,src=j,error=str(exc)))
        print('  frames',len(cache),'/',len(schedules[sid]),'cloud:',summarize([r for r in cloud_rows if r['sequence_id']==sid]),'pairs:',summarize([r for r in pair_rows if r['sequence_id']==sid]),flush=True)
    report=dict(status='paired_diagnostic_not_proof',expected_frames=sum(map(len,schedules.values())),loaded_frames=len(frames),expected_pairs=sum(map(len,pairs.values())),pairs_compared=len(pair_rows),cloud_comparisons=len(cloud_rows),errors=errors,
        median_mask_map_iou=float(np.median([r['mask_iou'] for r in frames])) if frames else None,
        min_mask_map_iou=min((r['mask_iou'] for r in frames),default=None),
        cloud=summarize(cloud_rows),cloud_shift_ge_0p5=summarize(cloud_rows,'shift_ge_0p5_'),
        multiview=summarize(pair_rows),multiview_shift_ge_0p5=summarize(pair_rows,'shift_ge_0p5_'),
        caveats='Axial Z assumed; approximate canvas remap; nearest depth sampling; no exact visibility; cloud not independent of SfM depth alignment; shift subset is model-based at 800px; no metric claim or automatic decision.')
    for name,rows in [('frames',frames),('pairs',pair_rows),('cloud',cloud_rows)]:write_csv(OUT/f'uco3d_depth_domain_{name}_{tag}.csv',rows)
    jp=OUT/f'uco3d_depth_domain_report_{tag}.json';jp.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print('\nDEPTH DOMAIN SUMMARY\n'+json.dumps(report,indent=2,allow_nan=False),flush=True)
    print('Report:',jp,'\nNo source data changed. No depth domain adopted.')
    if errors:sys.exit(1)

if __name__=='__main__':main()
