"""Mechanical3D: read-only checkpoint and frame-135 diagnostic.
Run beside build_uco3d_mvs_index.py. No downloads, no changes to existing
checkpoints, split or source data. Writes a separate diagnostic report/subset.
"""
import argparse
import hashlib
import json
import os
import sqlite3
import sys
import traceback
import zipfile
from pathlib import Path

import numpy as np
import build_uco3d_mvs_index as idx
from audit_uco3d_training import inspect_frame

SID = '32-34309-32422'
FRAME = 135
DEPS = ['build_uco3d_mvs_index.py', 'prepare_uco3d_mvs_triplets.py',
        'prepare_uco3d_mvs_geometry.py', 'compare_uco3d_depth_domains.py',
        'audit_uco3d_distortion.py', 'audit_uco3d_training.py',
        'download_uco3d_training.py']
OFFICIAL_SHA = '3645abdfa6450db31559bba7ded5ca01823a1d7d067cc83e6b5a5b17b017195a'


def differences(old, new, prefix=''):
    if isinstance(old, dict) and isinstance(new, dict):
        out = []
        for k in sorted(set(old) | set(new)):
            name = f'{prefix}.{k}' if prefix else k
            if k not in old or k not in new:
                out.append(dict(field=name, saved=old.get(k), current=new.get(k),
                                missing_saved=k not in old, missing_current=k not in new))
            else:
                out.extend(differences(old[k], new[k], name))
        return out
    return [] if old == new else [dict(field=prefix, saved=old, current=new)]


def config_now(split):
    stat = idx.DB.stat()
    return dict(split_digest=idx.digest(split), stride=idx.STRIDE,
                offsets=list(idx.OFFSETS), min_source_angle=idx.MIN_SOURCE_ANGLE,
                sources={name: idx.file_hash(idx.ROOT / name) for name in DEPS},
                metadata_size=stat.st_size, metadata_mtime_ns=stat.st_mtime_ns)


def verify_database():
    """Optional byte comparison with the previously verified official archive."""
    archive = idx.TRAIN / 'metadata.zip'
    chunk = 8 * 1024**2
    print('Checking official archive SHA256...', flush=True)
    sha = hashlib.sha256()
    with archive.open('rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            sha.update(block)
    actual = sha.hexdigest()
    result = dict(archive_sha256=actual, archive_sha256_ok=actual == OFFICIAL_SHA,
                  database_matches_archive=False)
    if actual != OFFICIAL_SHA:
        return result
    with zipfile.ZipFile(archive) as z:
        members = [m for m in z.infolist() if Path(m.filename).name == 'metadata.sqlite']
        if len(members) != 1:
            raise ValueError('Expected exactly one metadata.sqlite in archive')
        member = members[0]
        if member.file_size != idx.DB.stat().st_size:
            result['reason'] = 'size mismatch'
            return result
        print('Comparing database bytes with official archive (read-only)...', flush=True)
        done = 0
        last = -1
        with z.open(member) as source, idx.DB.open('rb') as local:
            while True:
                a = source.read(chunk)
                b = local.read(chunk)
                if a != b:
                    result['reason'] = 'byte mismatch'
                    result['first_different_block_offset'] = done
                    return result
                if not a:
                    break
                done += len(a)
                percent = int(100 * done / member.file_size)
                if percent // 10 != last:
                    last = percent // 10
                    print(f'  {percent}% compared', flush=True)
        result.update(database_matches_archive=True, compared_bytes=done)
    return result


def frame_diagnostic():
    # Separate diagnostic subset, never the index builder's subset.
    subset = idx.OUT / 'uco3d_resume_diagnostic_subset.sqlite'
    with sqlite3.connect(subset) as conn:
        conn.execute('CREATE TABLE IF NOT EXISTS set_lists (frame_number INTEGER, sequence_name TEXT, subset TEXT)')
        conn.execute('DELETE FROM set_lists')
        conn.execute('INSERT INTO set_lists VALUES (?,?,?)', (FRAME, SID, 'diagnostic'))
    os.environ['UCO3D_DATASET_ROOT'] = str(idx.TRAIN)
    sys.path.insert(0, str(idx.ROOT / 'uco3d'))
    from uco3d import UCO3DDataset, UCO3DFrameDataBuilder
    report = {}
    frames = {}
    calls = []
    for name, flag in [('raw', False), ('rectified', True)]:
        try:
            builder = UCO3DFrameDataBuilder(apply_alignment=True, load_images=True,
                load_depths=True, load_masks=True, load_depth_masks=True,
                load_point_clouds=False, load_segmented_point_clouds=False,
                load_sparse_point_clouds=False, load_gaussian_splats=False,
                box_crop=False, load_frames_from_videos=True, undistort_loaded_blobs=flag)
            ds = UCO3DDataset(sqlite_metadata_file=str(idx.DB), subset_lists_file=str(subset),
                              subsets=['diagnostic'], frame_data_builder=builder, pick_sequences=(SID,))
            if len(ds) != 1:
                raise ValueError(f'Expected one frame, found {len(ds)}')
            with idx.dev.capture_distortion() as captured:
                frame = ds[(SID, FRAME)]
            if flag:
                calls = captured
            frames[name] = frame
            info, _ = inspect_frame(frame, dict(sequence_id=SID, frame=FRAME))
            reasons = []
            for key in ('image_ok', 'camera_ok', 'masks_finite'):
                if not info[key]:
                    reasons.append(key + '=False')
            if info['valid_pixels'] == 0:
                reasons.append('no_valid_object_depth')
            if info['distortion_finite'] is False:
                reasons.append('nonfinite_distortion')
            report[name] = dict(audit=info, failure_reasons=reasons)
        except Exception as e:
            report[name] = dict(error=str(e), traceback=traceback.format_exc())
        print(name.upper(), json.dumps(report[name], indent=2, default=str), flush=True)
    try:
        if len(frames) != 2 or not calls:
            raise ValueError('Cannot reproduce H2: missing frame or optical model')
        if not all(d.shape == calls[0][1].shape and np.allclose(d, calls[0][1], atol=1e-10, rtol=0) for _, d in calls):
            raise ValueError('Optical model capture failed')
        p = idx.dev.prepare_h2(frames['raw'], frames['rectified'], calls[0][1])
        report['prepare_h2'] = dict(ok=True, valid_pixels=int(p['valid'].sum()), safe_pixels=int(p['safe'].sum()))
    except Exception as e:
        report['prepare_h2'] = dict(ok=False, error=str(e), traceback=traceback.format_exc())
    print('PREPARE_H2', json.dumps(report['prepare_h2'], indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-db', action='store_true', help='Compare full database with verified metadata ZIP; reads many GiB')
    args = parser.parse_args()
    state = idx.RUN / 'config.json'
    saved = idx.load(state)
    split = idx.load(idx.SPLIT_PATH)
    before = config_now(split)
    diff = differences(saved, before)
    print('CHECKPOINT DIFFERENCES:', json.dumps(diff, indent=2), flush=True)
    print('DIFFERENCE COUNT:', len(diff), flush=True)
    report = dict(sequence_id=SID, frame=FRAME, differences_before=diff,
                  saved_checkpoint=str(state), source_data_changed_by_script=False)
    if args.verify_db:
        try:
            report['database_verification'] = verify_database()
        except Exception as e:
            report['database_verification'] = dict(error=str(e), traceback=traceback.format_exc())
        print('DATABASE VERIFICATION:', json.dumps(report['database_verification'], indent=2), flush=True)
    report['frame_diagnostic'] = frame_diagnostic()
    report['differences_after'] = differences(saved, config_now(split))
    print('CHECKPOINT DIFFERENCES AFTER DIAGNOSTIC:', json.dumps(report['differences_after'], indent=2), flush=True)
    path = idx.OUT / 'uco3d_mvs_resume_diagnostic.json'
    idx.atomic_json(path, report)
    print('Report:', path)
    print('No checkpoint, frozen split or original data overwritten.')


if __name__ == '__main__':
    main()
