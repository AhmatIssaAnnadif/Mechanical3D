"""Mechanical3D: selective, restartable uCO3D V3 download.
Default: ten sequences from different categories; --all: whole V3 plan.
Use --smoke to load three annotated frames per downloaded sequence.
"""
import argparse
import collections
import contextlib
import io
import json
import os
import re
import shutil
import sqlite3
import sys
import tempfile
import time
import zipfile
import zlib
from pathlib import Path
from urllib.parse import quote

import requests

ROOT = Path(__file__).resolve().parent
TRAIN = ROOT / 'data' / 'uco3d_training'
OUT = ROOT / 'outputs'
PLAN = OUT / 'uco3d_sequence_download_plan_v3.json'
DB = TRAIN / 'metadata.sqlite'
GIB, MIB = 1024**3, 1024**2
RESERVE = 50 * GIB
BUDGET = 35 * GIB
BASE = 'https://huggingface.co/datasets/facebook/uco3d/resolve/main/'
MODS = {
    'rgb_videos': 'rgb_video.mp4',
    'mask_videos': 'mask_video.mkv',
    'depth_maps': 'depth_maps.h5',
    'segmented_point_clouds': 'segmented_point_cloud.ply',
    'sparse_point_clouds': 'sparse_point_cloud.ply',
}
SESSION = requests.Session()


class RangeReader(io.RawIOBase):
    def __init__(self, name, size):
        super().__init__()
        self.url = BASE + quote(name, safe='/')
        self.size, self.pos = int(size), 0
        self.transferred = 0

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, offset, whence=0):
        if whence not in (0, 1, 2):
            raise ValueError('Invalid whence')
        pos = (0, self.pos, self.size)[whence] + offset
        if pos < 0:
            raise OSError('Negative seek')
        self.pos = pos
        return pos

    def read(self, size=-1):
        remaining = max(0, self.size - self.pos)
        n = remaining if size is None or size < 0 else min(size, remaining)
        if not n:
            return b''
        if n > 32 * MIB:
            raise RuntimeError('Remote read exceeds 32 MiB; refusing.')
        start, end = self.pos, self.pos + n - 1
        expected = f'bytes {start}-{end}/{self.size}'
        headers = {'Range': f'bytes={start}-{end}', 'Accept-Encoding': 'identity'}
        for attempt in range(3):
            try:
                with SESSION.get(self.url, headers=headers, stream=True,
                                 allow_redirects=True, timeout=(20, 120)) as r:
                    if r.status_code == 200:
                        raise RuntimeError('HTTP Range refused; full download blocked.')
                    r.raise_for_status()
                    if r.status_code != 206 or r.headers.get('Content-Range') != expected:
                        raise RuntimeError(f'Unexpected range: {r.status_code}, {r.headers.get("Content-Range")}')
                    data = r.raw.read(n + 1)
                    if len(data) != n:
                        raise OSError('Incomplete HTTP range')
                self.pos += n
                self.transferred += n
                return data
            except RuntimeError:
                raise
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)


def crc_file(path):
    crc = 0
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * MIB), b''):
            crc = zlib.crc32(block, crc)
    return crc & 0xffffffff


def dest_for(sample, modality):
    parts = [sample['super_category'], sample['category'], sample['sequence_id'], MODS[modality]]
    if any(not isinstance(p, str) or p in ('', '.', '..') or '/' in p or '\\' in p or ':' in p for p in parts):
        raise ValueError('Unsafe path components')
    info = sample['files'][modality]
    if info['member'].replace('\\', '/').split('/')[-4:] != parts:
        raise ValueError('ZIP member does not match sequence')
    if not re.fullmatch(r'part_[a-z_]+_\d+\.zip', info['archive']):
        raise ValueError('Unexpected archive name')
    path = TRAIN.joinpath(*parts)
    if not path.resolve().is_relative_to(TRAIN.resolve()):
        raise ValueError('Destination escapes training root')
    return path


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)


def metadata_check(samples):
    ids = [s['sequence_id'] for s in samples]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate sequence IDs in plan')
    uri = DB.resolve().as_uri() + '?mode=ro'
    frames = {}
    with sqlite3.connect(uri, uri=True) as conn:
        for start in range(0, len(ids), 200):
            batch = ids[start:start+200]
            marks = ','.join('?' for _ in batch)
            seqs = {r[0]: (r[1], r[2]) for r in conn.execute(
                f'SELECT sequence_name, super_category, category FROM sequence_annots WHERE sequence_name IN ({marks})', batch)}
            for s in samples[start:start+200]:
                if seqs.get(s['sequence_id']) != (s['super_category'], s['category']):
                    raise ValueError(f'Missing or inconsistent metadata: {s["sequence_id"]}')
            sql = f'''SELECT DISTINCT sequence_name, frame_number FROM frame_annots
                      WHERE sequence_name IN ({marks}) AND _viewpoint_R IS NOT NULL
                      AND _viewpoint_T IS NOT NULL AND _viewpoint_focal_length IS NOT NULL
                      AND _viewpoint_principal_point IS NOT NULL AND _mask_mass > 0
                      ORDER BY sequence_name, frame_number'''
            for sid, frame in conn.execute(sql, batch):
                frames.setdefault(sid, []).append(int(frame))
    for sid in ids:
        if len(frames.get(sid, [])) < 150:
            raise ValueError(f'Fewer than 150 annotated candidate frames: {sid}')
    return frames


def diverse_order(samples):
    groups = collections.defaultdict(collections.deque)
    for s in samples:
        groups[s['category']].append(s)
    # Representative first batch across categories, rather than just bolts.
    result = []
    while groups:
        for cat in sorted(groups):
            result.append(groups[cat].popleft())
            if not groups[cat]:
                del groups[cat]
    return result


def fetch(sample, modality, stack, cache):
    info = sample['files'][modality]
    path = dest_for(sample, modality)
    size, crc = int(info['size_bytes']), int(info['crc32'])
    if size <= 0 or not 0 <= crc <= 0xffffffff:
        raise ValueError('Invalid size/CRC in plan')
    if path.exists():
        if path.stat().st_size == size and crc_file(path) == crc:
            return 'existing_verified'
        raise RuntimeError(f'Existing file differs; not overwritten: {path}')
    if shutil.disk_usage(TRAIN).free - size < RESERVE:
        raise RuntimeError('Disk reserve of 50 GiB would be exceeded')
    name = info['archive']
    if name not in cache:
        reader = stack.enter_context(RangeReader(name, info['archive_size_bytes']))
        zf = stack.enter_context(zipfile.ZipFile(reader))
        cache[name] = (reader, zf)
    reader, zf = cache[name]
    if reader.size != int(info['archive_size_bytes']):
        raise ValueError('Archive size differs within manifest')
    zi = zf.getinfo(info['member'])
    if zi.file_size != size or zi.CRC != crc or zi.compress_size != int(info['compressed_bytes']):
        raise RuntimeError('ZIP index differs from plan')
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    written, actual_crc = 0, 0
    try:
        with tempfile.NamedTemporaryFile(mode='wb', dir=path.parent,
                                         prefix=path.name + '.', suffix='.part', delete=False) as dst:
            temp = Path(dst.name)
            with zf.open(zi) as src:
                for block in iter(lambda: src.read(4 * MIB), b''):
                    if written + len(block) > size:
                        raise RuntimeError('File larger than expected')
                    if shutil.disk_usage(TRAIN).free - len(block) < RESERVE:
                        raise RuntimeError('Disk reserve reached')
                    dst.write(block)
                    written += len(block)
                    actual_crc = zlib.crc32(block, actual_crc)
            dst.flush()
            os.fsync(dst.fileno())
        if written != size or actual_crc & 0xffffffff != crc:
            raise RuntimeError('Extracted size or CRC mismatch')
        if path.exists():
            raise FileExistsError(path)
        temp.rename(path)
        return 'downloaded_verified'
    finally:
        if temp is not None and temp.exists():
            temp.unlink()


def smoke_test(samples, frames):
    import numpy as np
    import torch
    os.environ['UCO3D_DATASET_ROOT'] = str(TRAIN)
    sys.path.insert(0, str(ROOT / 'uco3d'))
    from uco3d import UCO3DDataset, UCO3DFrameDataBuilder
    # New diagnostic subset, not the final train/validation/test split.
    subset = TRAIN / 'set_lists' / 'set_lists_download_smoke.sqlite'
    subset.parent.mkdir(parents=True, exist_ok=True)
    # Recreate only this script's own temporary subset contents.
    with sqlite3.connect(subset) as conn:
        conn.execute('CREATE TABLE IF NOT EXISTS set_lists (frame_number INTEGER, sequence_name TEXT, subset TEXT)')
        conn.execute('DELETE FROM set_lists')
        conn.executemany('INSERT INTO set_lists VALUES (?, ?, ?)',
                         [(f, s['sequence_id'], 'smoke') for s in samples for f in frames[s['sequence_id']]])
    builder = UCO3DFrameDataBuilder(apply_alignment=True, load_images=True,
        load_depths=True, load_masks=True, load_depth_masks=True,
        load_point_clouds=False, load_segmented_point_clouds=False,
        load_sparse_point_clouds=False, load_gaussian_splats=False,
        box_crop=False, load_frames_from_videos=True, undistort_loaded_blobs=False)
    dataset = UCO3DDataset(sqlite_metadata_file=str(DB), subset_lists_file=str(subset),
        subsets=['smoke'], frame_data_builder=builder,
        pick_sequences=tuple(s['sequence_id'] for s in samples))
    rows = []
    for s in samples:
        sid = s['sequence_id']
        nums = frames[sid]
        for f in sorted({nums[0], nums[len(nums)//2], nums[-1]}):
            r = {'sequence_id': sid, 'category': s['category'], 'frame': f, 'ok': False}
            try:
                frame = dataset[(sid, f)]
                def arr(t): return t.detach().cpu().float().numpy()
                d = arr(frame.depth_map).squeeze()
                dm = arr(frame.depth_mask).squeeze()
                fg = arr(frame.fg_probability).squeeze()
                crop = getattr(frame, 'mask_crop', None)
                if d.ndim != 2 or dm.shape != d.shape or fg.shape != d.shape:
                    raise ValueError('Depth or mask shape mismatch')
                valid = np.isfinite(d) & (d > 0) & (dm > .5) & (fg > .5)
                if crop is not None:
                    cm = arr(crop).squeeze()
                    if cm.shape != d.shape: raise ValueError('Crop mask shape mismatch')
                    valid &= cm > .5
                image = frame.image_rgb
                c = frame.camera
                R, T = arr(c.R).reshape(3,3), arr(c.T).reshape(3)
                focal, pp = arr(c.focal_length), arr(c.principal_point)
                camera_ok = (all(np.isfinite(x).all() for x in (R,T,focal,pp))
                             and (focal > 0).all() and np.linalg.norm(R.T@R-np.eye(3)) < 1e-3
                             and abs(np.linalg.det(R)-1) < 1e-3)
                image_ok = image.ndim == 3 and image.shape[0] == 3 and tuple(image.shape[-2:]) == d.shape and bool(torch.isfinite(image).all())
                r.update(valid_pixels=int(valid.sum()), valid_fraction=float(valid.mean()),
                         camera_ok=bool(camera_ok), image_ok=bool(image_ok),
                         ok=bool(camera_ok and image_ok and valid.any()))
            except Exception as exc:
                r['error'] = str(exc)
            rows.append(r)
            print('SMOKE', sid, f, 'OK' if r['ok'] else 'FAIL', r.get('valid_pixels', r.get('error')), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--limit', type=int, default=10, help='First N sequences (default 10)')
    mode.add_argument('--all', action='store_true', help='Download whole V3 selection')
    parser.add_argument('--smoke', action='store_true', help='Test 3 annotated frames per sequence in the requested batch')
    args = parser.parse_args()
    if args.limit <= 0:
        parser.error('--limit must be positive')
    plan = json.loads(PLAN.read_text(encoding='utf-8-sig'))
    samples = plan['sequences']
    if not samples or plan.get('status') != 'complete_scan' or plan.get('archive_errors'):
        raise RuntimeError('Plan is empty or inventory incomplete')
    total = 0
    for s in samples:
        if set(s['files']) != set(MODS): raise ValueError('Incomplete modality list')
        size = sum(int(v['size_bytes']) for v in s['files'].values())
        if size != int(s['size_bytes']): raise ValueError('Inconsistent sequence size')
        for m in MODS: dest_for(s,m)
        total += size
    if total > BUDGET: raise RuntimeError('V3 plan exceeds 35 GiB')
    frames = metadata_check(samples)
    batch = diverse_order(samples)
    if not args.all: batch = batch[:args.limit]
    pending = sum(int(s['files'][m]['size_bytes']) for s in batch for m in MODS if not dest_for(s,m).exists())
    free = shutil.disk_usage(TRAIN).free
    if free - pending < RESERVE: raise RuntimeError('Insufficient free disk space for requested batch')
    print(f'PLAN: {len(samples)} sequences, {total/GIB:.3f} GiB; metadata OK')
    print(f'BATCH: {len(batch)} sequences; missing file size {pending/GIB:.3f} GiB; free {free/GIB:.2f} GiB')
    OUT.mkdir(exist_ok=True)
    report_path = OUT / ('uco3d_training_download_all.json' if args.all else f'uco3d_training_download_batch_{len(batch)}.json')
    report = {'planned_sequences': len(samples), 'batch_sequences': len(batch), 'complete_sequences': [], 'files': [], 'errors': [], 'smoke': []}
    write_json(report_path, report)
    try:
        with contextlib.ExitStack() as stack:
            cache = {}
            for i, s in enumerate(batch, 1):
                sid = s['sequence_id']
                print(f'[{i}/{len(batch)}] {s["category"]}/{sid}', flush=True)
                try:
                    for m in MODS:
                        result = fetch(s, m, stack, cache)
                        report['files'].append({'sequence_id': sid, 'modality': m, 'status': result})
                        print(' ', m, result, flush=True)
                    report['complete_sequences'].append(sid)
                except Exception as exc:
                    report['errors'].append({'sequence_id': sid, 'error': str(exc)})
                    raise
                finally:
                    write_json(report_path, report)
            report['range_bytes_successful_reads'] = sum(reader.transferred for reader, _ in cache.values())
        if args.smoke:
            report['smoke'] = smoke_test(batch, frames)
    except KeyboardInterrupt:
        report['errors'].append({'error': 'Interrupted by user; rerun same command to resume verified files'})
    except Exception as exc:
        if not report['errors']: report['errors'].append({'error': str(exc)})
        print('ERROR:', exc, flush=True)
    finally:
        report['free_GiB'] = shutil.disk_usage(TRAIN).free / GIB
        write_json(report_path, report)
    print(f'VERIFIED SEQUENCES: {len(report["complete_sequences"])}/{len(batch)}')
    print(f'VERIFIED FILES: {len(report["files"])}/{5*len(batch)}')
    if args.smoke:
        print(f'SMOKE: {sum(r["ok"] for r in report["smoke"])}/{3*len(batch)}')
    print(f'FREE: {report["free_GiB"]:.2f} GiB')
    print('REPORT:', report_path)
    ok = not report['errors'] and len(report['complete_sequences']) == len(batch)
    if args.smoke: ok &= len(report['smoke']) == 3*len(batch) and all(r['ok'] for r in report['smoke'])
    print('SUCCESS' if ok else 'INCOMPLETE OR SMOKE CHECK FAILED')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
