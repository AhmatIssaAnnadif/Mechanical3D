"""Compare the local uCO3D loader with/without optical undistortion.
Diagnostic only: no assumption about the native HDF5 depth coordinate system.
"""
import argparse
import csv
import inspect
import json
import os
import sqlite3
import sys
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

from prepare_uco3d_mvs_geometry import camera_to_cv, arr
from download_uco3d_training import ROOT, TRAIN, OUT, DB

@contextmanager
def capture_distortion():
    """Capture actual coefficient vectors passed to OpenCV by the local loader."""
    calls = []
    originals = {}
    for name, index in [('undistort', 2), ('initUndistortRectifyMap', 1),
                        ('getOptimalNewCameraMatrix', 1)]:
        original = getattr(cv2, name)
        originals[name] = original
        def wrapper(*args, _fn=original, _name=name, _idx=index, **kwargs):
            d = args[_idx] if len(args) > _idx else kwargs.get('distCoeffs')
            if d is not None:
                calls.append((_name, np.asarray(d, dtype=np.float64).reshape(-1).copy()))
            return _fn(*args, **kwargs)
        setattr(cv2, name, wrapper)
    try:
        yield calls
    finally:
        for name, original in originals.items():
            setattr(cv2, name, original)


def mask(frame):
    fg = arr(frame.fg_probability).squeeze() > .5
    cm = getattr(frame, 'mask_crop', None)
    if cm is not None:
        fg &= arr(cm).squeeze() > .5
    return fg


def valid(frame):
    d = arr(frame.depth_map).squeeze()
    return mask(frame) & (arr(frame.depth_mask).squeeze() > .5) & np.isfinite(d) & (d > 0)


def distortion_shift(K, coeffs, fg, A):
    """At sampled pixel coordinates, compare pinhole vs distorted projection
    of the same unit rays, using the coefficient order actually sent to cv2.
    Report displacement in the original 800 canvas and the crop scale.
    This is a model diagnostic, not a measured calibration residual.
    """
    if coeffs.size not in (4,5,8,12,14) or not np.isfinite(coeffs).all():
        raise ValueError('Unsupported OpenCV coefficient vector')
    y, x = np.where(fg)
    if not len(x): raise ValueError('Empty foreground')
    take = np.linspace(0, len(x)-1, min(len(x), 4096), dtype=int)
    uv = np.stack([x[take], y[take]], axis=1).astype(np.float64)
    rays = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(K).T
    projected, _ = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), K, coeffs)
    delta = projected.reshape(-1,2) - uv
    a = np.linalg.norm(delta, axis=1)
    b = np.linalg.norm(delta @ A[:2,:2].T, axis=1)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Nonfinite distortion displacement')
    return dict(shift_p50_800_px=float(np.median(a)), shift_p95_800_px=float(np.percentile(a,95)),
                shift_max_800_px=float(a.max()), shift_p50_crop_px=float(np.median(b)),
                shift_p95_crop_px=float(np.percentile(b,95)), shift_max_crop_px=float(b.max()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--limit', type=int, default=10)
    args = p.parse_args()
    if args.limit < 1: p.error('--limit must be positive')
    # Exactly the already inspected crop frames; no new test objects selected.
    old = json.loads((OUT/'uco3d_crop_report_batch_10.json').read_text(encoding='utf-8-sig'))
    rows = [r for r in old['frames'] if r['ok']]
    ids = list(dict.fromkeys(r['sequence_id'] for r in rows))[:args.limit]
    rows = [r for r in rows if r['sequence_id'] in ids]
    if not rows: raise RuntimeError('Empty crop schedule')
    os.environ['UCO3D_DATASET_ROOT'] = str(TRAIN)
    sys.path.insert(0, str(ROOT/'uco3d'))
    from uco3d import UCO3DDataset, UCO3DFrameDataBuilder
    from uco3d.dataset_utils.utils import undistort_frame_data_opencv
    tag = f'batch_{len(ids)}'
    # Record the actual local implementation instead of guessing COLMAP order.
    source_path = OUT/f'uco3d_distortion_local_source_{tag}.txt'
    sections = []
    for fn in [undistort_frame_data_opencv, UCO3DFrameDataBuilder.build,
               getattr(UCO3DFrameDataBuilder, '_load_mask_depth_from_video', None)]:
        if fn is None: continue
        try: sections.append(f'FILE: {inspect.getsourcefile(fn)}\n{inspect.getsource(fn)}')
        except (OSError, TypeError) as exc: sections.append(str(exc))
    source_path.write_text('\n\n'.join(sections), encoding='utf-8')
    print('LOCAL UNDISTORT FUNCTION:\n', sections[0], flush=True)
    subset = TRAIN/'set_lists'/f'set_lists_distortion_diagnostic_{tag}.sqlite'
    with sqlite3.connect(subset) as conn:
        conn.execute('CREATE TABLE IF NOT EXISTS set_lists (frame_number INTEGER, sequence_name TEXT, subset TEXT)')
        conn.execute('DELETE FROM set_lists')
        conn.executemany('INSERT INTO set_lists VALUES (?,?,?)', [(r['frame'],r['sequence_id'],'diagnostic') for r in rows])
    def dataset(flag):
        builder = UCO3DFrameDataBuilder(apply_alignment=True, load_images=True, load_depths=True,
            load_masks=True, load_depth_masks=True, load_point_clouds=False,
            load_segmented_point_clouds=False, load_sparse_point_clouds=False,
            load_gaussian_splats=False, box_crop=False, load_frames_from_videos=True,
            undistort_loaded_blobs=flag)
        ds = UCO3DDataset(sqlite_metadata_file=str(DB), subset_lists_file=str(subset),
            subsets=['diagnostic'], frame_data_builder=builder, pick_sequences=tuple(ids))
        if len(ds)!=len(rows): raise RuntimeError(f'Unexpected dataset length {len(ds)}')
        return ds
    raw_ds, corrected_ds = dataset(False), dataset(True)
    results = []
    print(f'DISTORTION DIAGNOSTIC: {len(ids)} sequences, {len(rows)} frames', flush=True)
    for row in rows:
        sid, n = row['sequence_id'], row['frame']
        r = dict(sequence_id=sid, category=row['category'], frame=n, ok=False)
        try:
            raw = raw_ds[(sid,n)]
            with capture_distortion() as calls:
                corrected = corrected_ds[(sid,n)]
            a, b = arr(raw.depth_map).squeeze(), arr(corrected.depth_map).squeeze()
            f0, f1 = mask(raw), mask(corrected)
            K0,R0,t0 = camera_to_cv(raw.camera, a.shape)
            K1,R1,t1 = camera_to_cv(corrected.camera,b.shape)
            d0 = getattr(raw.camera,'colmap_distortion_coeffs',None)
            d1 = getattr(corrected.camera,'colmap_distortion_coeffs',None)
            im0, im1 = arr(raw.image_rgb), arr(corrected.image_rgb)
            r.update(raw_coeffs=None if d0 is None else arr(d0).reshape(-1).tolist(),
                     corrected_coeffs=None if d1 is None else arr(d1).reshape(-1).tolist(),
                     cv2_calls=[{'function': name,'coeffs': d.tolist()} for name,d in calls],
                     depth_array_equal=bool(np.array_equal(a,b,equal_nan=True)),
                     depth_mask_equal=bool(np.array_equal(arr(raw.depth_mask),arr(corrected.depth_mask),equal_nan=True)),
                     rgb_mean_abs_change=float(np.mean(np.abs(im0-im1))) if im0.shape==im1.shape else None,
                     foreground_iou=float((f0&f1).sum()/max(1,(f0|f1).sum())) if f0.shape==f1.shape else None,
                     valid_pixels_raw=int(valid(raw).sum()), valid_pixels_corrected_loader=int(valid(corrected).sum()),
                     K_raw=K0.tolist(), K_corrected=K1.tolist(),
                     rotation_max_change=float(np.abs(R0-R1).max()), translation_max_change=float(np.abs(t0-t1).max()))
            if calls and all(d.shape==calls[0][1].shape and np.allclose(d,calls[0][1],rtol=0,atol=1e-10) for _,d in calls):
                r.update(distortion_shift(K0,calls[0][1],f0,np.asarray(row['A'],dtype=np.float64)))
            else:
                r['shift_note']='OpenCV coefficients not captured uniquely; inspect local source.'
            r['ok']=True
            print(f"{sid} {n} OK depth_equal={r['depth_array_equal']} mask_equal={r['depth_mask_equal']} "
                  f"fg_iou={r['foreground_iou']} crop_shift_p95={r.get('shift_p95_crop_px','UNKNOWN')}",flush=True)
        except Exception as exc:
            r['error']=str(exc)
            print(f'{sid} {n} ERROR {exc}',flush=True)
        results.append(r)
    good=[r for r in results if r['ok']]
    shifts=[r['shift_p95_crop_px'] for r in good if 'shift_p95_crop_px' in r]
    summary=dict(status='diagnostic_only_depth_coordinate_domain_not_established', expected_frames=len(rows), successful_frames=len(good),
        identical_depth_frames=sum(r['depth_array_equal'] for r in good), identical_depth_mask_frames=sum(r['depth_mask_equal'] for r in good),
        frames_with_shift_estimate=len(shifts), median_frame_p95_crop_shift_px=float(np.median(shifts)) if shifts else None,
        max_frame_p95_crop_shift_px=max(shifts,default=None), frames=results)
    jp=OUT/f'uco3d_distortion_report_{tag}.json'; cp=OUT/f'uco3d_distortion_frames_{tag}.csv'
    jp.write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    with cp.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in results for k in r))); w.writeheader(); w.writerows(results)
    print('\nDISTORTION SUMMARY')
    for k,v in summary.items():
        if k!='frames': print(k,':',v)
    print('Reports:',jp,cp,source_path,sep='\n')
    print('No original data changed. No depth rectification adopted.')
    if len(good)!=len(rows): sys.exit(1)

if __name__=='__main__': main()
