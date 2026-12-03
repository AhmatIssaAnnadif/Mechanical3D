"""Mechanical3D: sampled frame and cross-view audit of the downloaded V3 plan.
Read-only on data; writes audit reports only. No downloads, no training.
"""
import argparse
import collections
import csv
import json
import math
import os
import sqlite3
import sys
from pathlib import Path

import numpy as np
import torch

# Reuse the manifest, path validation and SQL already tested by the downloader.
from download_uco3d_training import (
    ROOT, TRAIN, OUT, PLAN, DB, MODS, dest_for, metadata_check, diverse_order,
)


def array(t):
    return t.detach().cpu().float().numpy()


def finite_median(values):
    values = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(np.median(values)) if values else None


def sampling(numbers):
    """Three distributed anchors; +/-5 and +/-15 annotated positions, both directions."""
    n = len(numbers)
    positions = {0, n - 1}
    pairs = set()
    for q in (.2, .5, .8):
        i = round(q * (n - 1))
        positions.add(i)
        for delta in (-15, -5, 5, 15):
            j = i + delta
            if 0 <= j < n:
                positions.add(j)
                pairs.add((numbers[i], numbers[j], abs(delta)))
                pairs.add((numbers[j], numbers[i], abs(delta)))
    return sorted(numbers[i] for i in positions), sorted(pairs)


def inspect_frame(frame, base):
    r = dict(base, loaded=True, ok=False)
    image = frame.image_rgb
    d = array(frame.depth_map).squeeze()
    dm = array(frame.depth_mask).squeeze()
    fg = array(frame.fg_probability).squeeze()
    if d.ndim != 2 or dm.shape != d.shape or fg.shape != d.shape:
        raise ValueError('Depth/mask shapes differ')
    crop = getattr(frame, 'mask_crop', None)
    cm = np.ones(d.shape, dtype=bool)
    if crop is not None:
        crop = array(crop).squeeze()
        if crop.shape != d.shape or not np.isfinite(crop).all():
            raise ValueError('Invalid crop mask')
        cm = crop > .5
    fg_valid = np.isfinite(fg) & (fg > .5) & cm
    valid = fg_valid & np.isfinite(dm) & (dm > .5) & np.isfinite(d) & (d > 0)
    image_ok = (image.ndim == 3 and image.shape[0] == 3
                and tuple(image.shape[-2:]) == d.shape and bool(torch.isfinite(image).all()))
    c = frame.camera
    R, T = array(c.R).reshape(3, 3), array(c.T).reshape(3)
    focal, pp = array(c.focal_length).reshape(-1), array(c.principal_point).reshape(-1)
    ortho = float(np.linalg.norm(R.T @ R - np.eye(3)))
    det = float(np.linalg.det(R))
    center = -T @ R.T
    size = array(c.image_size).reshape(-1)
    camera_ok = (all(np.isfinite(x).all() for x in (R, T, focal, pp, size, center))
                 and focal.size == pp.size == 2 and (focal > 0).all()
                 and ortho < 1e-3 and abs(det - 1) < 1e-3
                 and size.size == 2 and np.array_equal(size, d.shape))
    dist = getattr(c, 'colmap_distortion_coeffs', None)
    dist = array(dist) if dist is not None else None
    distortion_max = float(np.abs(dist).max()) if dist is not None and dist.size and np.isfinite(dist).all() else None
    vals = d[valid]
    r.update(height=d.shape[0], width=d.shape[1], image_ok=bool(image_ok),
             camera_ok=bool(camera_ok), masks_finite=bool(np.isfinite(dm).all() and np.isfinite(fg).all()),
             crop_pixels=int(cm.sum()), foreground_pixels=int(fg_valid.sum()),
             valid_pixels=int(valid.sum()), valid_image_fraction=float(valid.mean()),
             valid_foreground_fraction=float(valid.sum()/max(1,fg_valid.sum())),
             valid_crop_fraction=float(valid.sum()/max(1,cm.sum())),
             depth_median=float(np.median(vals)) if vals.size else None,
             depth_p05=float(np.percentile(vals,5)) if vals.size else None,
             depth_p95=float(np.percentile(vals,95)) if vals.size else None,
             rotation_error=ortho if math.isfinite(ortho) else None,
             rotation_det=det if math.isfinite(det) else None,
             distortion_max_abs=distortion_max,
             distortion_available=dist is not None,
             distortion_finite=bool(np.isfinite(dist).all()) if dist is not None else None)
    r['ok'] = bool(image_ok and camera_ok and r['masks_finite'] and vals.size and (dist is None or np.isfinite(dist).all()))
    # Keep only what the reprojection uses, not the RGB or point clouds.
    return r, (c, d, valid, center) if r['ok'] else None


def cross_view(ref, src, stride=6):
    """Reference axial depth -> world -> source camera. No error-based filtering."""
    ca, da, ma, center_a = ref
    cb, db, mb, center_b = src
    yy, xx = np.where(ma[::stride, ::stride])
    yy, xx = yy * stride, xx * stride
    n = len(xx)
    result = {'sampled_ref_pixels': n, 'in_frame_pixels': 0, 'comparable_pixels': 0,
              'in_frame_fraction': None, 'common_valid_fraction': None,
              'median_abs_rel': None, 'mean_abs_rel': None, 'mean_signed_rel': None,
              'agreement_2pct': None, 'agreement_5pct': None, 'agreement_10pct': None,
              'behind_5pct': None, 'front_5pct': None, 'support_ge_100': False,
              'baseline': float(np.linalg.norm(center_a-center_b))}
    if not n:
        return result
    xyz = np.stack([xx, yy, da[yy, xx]], axis=-1).astype(np.float32)
    points = torch.from_numpy(xyz)[None].to(device=ca.R.device, dtype=ca.R.dtype)
    with torch.no_grad():
        world = ca.unproject_screen_points(points, world_coordinates=True)
        proj = array(cb.transform_points_screen(world, eps=1e-5)).reshape(-1, 2)
        z = array(cb.transform_points_to_camera_coords(world)).reshape(-1, 3)[:, 2]
    h, w = db.shape
    inside = (np.isfinite(proj).all(axis=1) & np.isfinite(z) & (z > 0)
              & (proj[:,0] >= 0) & (proj[:,0] <= w-1)
              & (proj[:,1] >= 0) & (proj[:,1] <= h-1))
    idx = np.flatnonzero(inside)
    u = np.rint(proj[idx,0]).astype(int)
    v = np.rint(proj[idx,1]).astype(int)
    good = mb[v,u]
    obs = db[v[good],u[good]].astype(np.float64)
    rel = (z[idx[good]].astype(np.float64) - obs) / obs
    result.update(in_frame_pixels=int(idx.size), comparable_pixels=int(rel.size),
                  in_frame_fraction=float(idx.size/n), common_valid_fraction=float(rel.size/n),
                  support_ge_100=bool(rel.size >= 100))
    if rel.size:
        a = np.abs(rel)
        result.update(median_abs_rel=float(np.median(a)), mean_abs_rel=float(a.mean()),
                      mean_signed_rel=float(rel.mean()), agreement_2pct=float((a <= .02).mean()),
                      agreement_5pct=float((a <= .05).mean()), agreement_10pct=float((a <= .10).mean()),
                      behind_5pct=float((rel > .05).mean()), front_5pct=float((rel < -.05).mean()))
    return result


FRAME_FIELDS = ('sequence_id category frame loaded ok height width image_ok camera_ok masks_finite crop_pixels '
    'foreground_pixels valid_pixels valid_image_fraction valid_foreground_fraction valid_crop_fraction '
    'depth_median depth_p05 depth_p95 rotation_error rotation_det distortion_max_abs distortion_available '
    'distortion_finite error').split()
PAIR_FIELDS = ('sequence_id category ref_frame src_frame offset_positions sampled_ref_pixels in_frame_pixels '
    'comparable_pixels in_frame_fraction common_valid_fraction median_abs_rel mean_abs_rel mean_signed_rel '
    'agreement_2pct agreement_5pct agreement_10pct behind_5pct front_5pct support_ge_100 baseline error').split()
SEQ_FIELDS = ('sequence_id category super_category metadata_candidate_frames sampled_frames frames_ok '
    'pairs_planned pairs_with_comparison pairs_support_ge_100 median_valid_pixels median_valid_image_fraction '
    'median_valid_foreground_fraction median_pair_abs_rel median_pair_common_valid_fraction '
    'median_pair_agreement_5pct median_pair_abs_rel_offset5 median_pair_abs_rel_offset15 '
    'segmented_points_metadata distortion_max_abs basic_ok error').split()


def summarize(sample, numbers, rows, pairs):
    good = [r for r in rows if r['ok']]
    supported = [r for r in pairs if r.get('support_ge_100')]
    med = lambda rs, key: finite_median([r.get(key) for r in rs])
    dist = [r['distortion_max_abs'] for r in rows if r.get('distortion_max_abs') is not None]
    return dict(sequence_id=sample['sequence_id'], category=sample['category'], super_category=sample['super_category'],
                metadata_candidate_frames=len(numbers), sampled_frames=len(rows), frames_ok=len(good),
                pairs_planned=len(pairs), pairs_with_comparison=sum(r.get('comparable_pixels',0)>0 for r in pairs),
                pairs_support_ge_100=len(supported), median_valid_pixels=med(good,'valid_pixels'),
                median_valid_image_fraction=med(good,'valid_image_fraction'),
                median_valid_foreground_fraction=med(good,'valid_foreground_fraction'),
                median_pair_abs_rel=med(supported,'median_abs_rel'),
                median_pair_common_valid_fraction=med(pairs,'common_valid_fraction'),
                median_pair_agreement_5pct=med(supported,'agreement_5pct'),
                median_pair_abs_rel_offset5=med([r for r in supported if r['offset_positions']==5],'median_abs_rel'),
                median_pair_abs_rel_offset15=med([r for r in supported if r['offset_positions']==15],'median_abs_rel'),
                segmented_points_metadata=sample.get('metadata_quality',{}).get('segmented_points'),
                distortion_max_abs=max(dist) if dist else None, basic_ok=bool(rows and len(good)==len(rows)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--limit', type=int, default=10)
    group.add_argument('--all',action='store_true')
    args=parser.parse_args()
    if args.limit<1: parser.error('--limit must be positive')
    plan=json.loads(PLAN.read_text(encoding='utf-8-sig'))
    samples=plan['sequences']
    if not samples or plan.get('archive_errors') or plan.get('status')!='complete_scan':
        raise RuntimeError('Invalid V3 plan')
    numbers=metadata_check(samples)
    samples=diverse_order(samples)
    if not args.all: samples=samples[:args.limit]
    for s in samples:
        for m in MODS:
            p=dest_for(s,m)
            if not p.is_file() or p.stat().st_size!=int(s['files'][m]['size_bytes']):
                raise RuntimeError(f'Missing or wrong-size file: {p}')
    schedule={s['sequence_id']:sampling(numbers[s['sequence_id']]) for s in samples}
    tag='all' if args.all else f'batch_{len(samples)}'
    OUT.mkdir(exist_ok=True)
    subset=TRAIN/'set_lists'/f'set_lists_geometry_audit_{tag}.sqlite'
    subset.parent.mkdir(exist_ok=True)
    with sqlite3.connect(subset) as conn:
        conn.execute('CREATE TABLE IF NOT EXISTS set_lists (frame_number INTEGER, sequence_name TEXT, subset TEXT)')
        conn.execute('DELETE FROM set_lists')
        conn.executemany('INSERT INTO set_lists VALUES (?, ?, ?)',
            [(f,sid,'audit') for sid,(fs,_) in schedule.items() for f in fs])
    os.environ['UCO3D_DATASET_ROOT']=str(TRAIN)
    sys.path.insert(0,str(ROOT/'uco3d'))
    from uco3d import UCO3DDataset, UCO3DFrameDataBuilder
    builder=UCO3DFrameDataBuilder(apply_alignment=True, load_images=True, load_depths=True,
        load_masks=True, load_depth_masks=True, load_point_clouds=False, load_segmented_point_clouds=False,
        load_sparse_point_clouds=False, load_gaussian_splats=False, box_crop=False,
        load_frames_from_videos=True, undistort_loaded_blobs=False)
    dataset=UCO3DDataset(sqlite_metadata_file=str(DB),subset_lists_file=str(subset),subsets=['audit'],
        frame_data_builder=builder,pick_sequences=tuple(s['sequence_id'] for s in samples))
    expected=sum(len(fs) for fs,_ in schedule.values())
    if len(dataset)!=expected: raise RuntimeError(f'Dataset length {len(dataset)} != expected {expected}')
    print(f'AUDIT: {len(samples)} sequences, {expected} sampled frames; no downloads',flush=True)
    paths=[OUT/f'uco3d_audit_{kind}_{tag}.csv' for kind in ('frames','pairs','sequences')]
    summaries=[]
    frame_total=frame_ok=pair_total=pair_supported=0
    with paths[0].open('w',newline='',encoding='utf-8-sig') as f1, paths[1].open('w',newline='',encoding='utf-8-sig') as f2, paths[2].open('w',newline='',encoding='utf-8-sig') as f3:
        writers=[csv.DictWriter(f,fieldnames=fields) for f,fields in zip((f1,f2,f3),(FRAME_FIELDS,PAIR_FIELDS,SEQ_FIELDS))]
        for w in writers: w.writeheader()
        for i,s in enumerate(samples,1):
            sid=s['sequence_id']; fs,ps=schedule[sid]
            base={'sequence_id':sid,'category':s['category']}
            rows=[]; pairs=[]; cache={}
            for f in fs:
                r=dict(base,frame=f,loaded=False,ok=False)
                try:
                    frame=dataset[(sid,f)]
                    r['loaded']=True
                    r, data=inspect_frame(frame,r)
                    if data is not None: cache[f]=data
                    del frame
                except Exception as exc: r['error']=str(exc)
                rows.append(r)
                writers[0].writerow(r)
            for a,b,delta in ps:
                r=dict(base,ref_frame=a,src_frame=b,offset_positions=delta)
                try:
                    if a not in cache or b not in cache: raise ValueError('Invalid reference/source frame')
                    r.update(cross_view(cache[a],cache[b]))
                except Exception as exc: r['error']=str(exc)
                pairs.append(r); writers[1].writerow(r)
            summary=summarize(s,numbers[sid],rows,pairs)
            summaries.append(summary); writers[2].writerow(summary)
            frame_total+=len(rows); frame_ok+=summary['frames_ok']; pair_total+=len(pairs); pair_supported+=summary['pairs_support_ge_100']
            for f in (f1,f2,f3): f.flush()
            err=summary['median_pair_abs_rel']; ov=summary['median_pair_common_valid_fraction']
            fmt=lambda v: 'NA' if v is None else f'{100*v:.2f}%'
            print(f'[{i}/{len(samples)}] {s["category"]}/{sid} frames {summary["frames_ok"]}/{len(rows)} pairs>=100 {summary["pairs_support_ge_100"]}/{len(pairs)} med AbsRel={fmt(err)} overlap={fmt(ov)}',flush=True)
            if not summary['basic_ok']:
                print('  FRAME ERROR:',next((r.get('error','quality check failed') for r in rows if not r['ok']),'unknown'),flush=True)
            if any('error' in r for r in pairs): print('  PAIR ERROR:',next(r['error'] for r in pairs if 'error' in r),flush=True)
    report=dict(sequences=len(samples),sequences_basic_ok=sum(r['basic_ok'] for r in summaries),frames_tested=frame_total,
        frames_ok=frame_ok,pairs_tested=pair_total,pairs_support_ge_100=pair_supported,
        median_sequence_abs_rel=finite_median([r['median_pair_abs_rel'] for r in summaries]),
        median_sequence_common_valid_fraction=finite_median([r['median_pair_common_valid_fraction'] for r in summaries]),
        median_sequence_agreement_5pct=finite_median([r['median_pair_agreement_5pct'] for r in summaries]),
        sampling='3 anchors at 20%,50%,80%; +/-5 and +/-15 annotation positions, both directions; endpoints; pixel stride 6',
        caveats='Raw axial-depth assumption; nearest pixel; no distortion correction or explicit occlusion resolution. Supported pairs have >=100 comparisons, not quality-approved. No metric units. Not a full frame audit.',
        sequence_results=summaries)
    jp=OUT/f'uco3d_audit_summary_{tag}.json'
    jp.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print('\nAUDIT SUMMARY')
    for k,v in report.items():
        if k!='sequence_results': print(f'{k}: {v}')
    print('REPORTS:',*(str(p) for p in (*paths,jp)),sep='\n')
    return 0 if frame_ok==frame_total and pair_supported>0 else 1


if __name__=='__main__':
    sys.exit(main())
