"""List Skoltech3D remote ZIP directories, without extracting members.
Python standard library only. Run at Mechanical3D root. No uCO3D changes.
"""
import argparse
import csv
import hashlib
import io
import json
import re
import shutil
import subprocess
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
PRE = ROOT / 'outputs/skoltech3d_preflight_v1'
DEST = PRE / 'zip_inventory_v1'
HOST = 'https://storage.yandexcloud.net/skoltech3d/'
COMMIT = '2557b8a0720ca97c1099792938d9ba82e9e7136e'
SCENES = ('large_sprinkler christmas_tree_stand crane_toy yellow_bike_wheel green_funnels '
          'dumbbells red_telescope vintage_camera yellow_toy_truck yellow_toy_bus white_box '
          'round_box plastic_micro_cover yellow_coffee_mill rubiks_cube colanders black_dewar '
          'orange_mini_vacuum steel_grater steel_samovar').split()
LIGHT = 'ambient@best'  # candidate only; never silently substitute another light
COMMON = ['dataset.all.calibration.zip', 'dataset.all.stl.reconstruction.cleaned.zip',
          'dataset.all.stl.occluded_space.zip', 'dataset.all.stl.validation.aligned.zip',
          'addons.all.proj_depth.stl.clean_rec@tis_right.undist.zip']
RGB_ARCHIVES = {f'dataset.{s}.tis_right.rgb.undistorted.zip': s for s in SCENES}
LIMIT = 64 * 1024**2  # maximum response and total requested bytes per archive


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


class RangeReader(io.RawIOBase):
    """Seekable HTTP reader for zipfile's central-directory parser (ZIP64 too)."""
    def __init__(self, url, size):
        super().__init__()
        self.url, self.size, self.pos = url, size, 0
        self.transferred, self.requests, self.etag, self.last_modified = 0, 0, None, None

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, offset, whence=0):
        p = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset if whence == 2 else -1
        if p < 0: raise OSError('Negative/invalid seek')
        self.pos = p
        return p

    def read(self, n=-1):
        require(not self.closed, 'Reader closed')
        n = max(0, self.size-self.pos) if n is None or n < 0 else min(n, max(0, self.size-self.pos))
        if n == 0: return b''
        a, b = self.pos, self.pos+n-1
        for attempt in range(3):
            # Budget includes attempts, to prevent unexpected large reads.
            require(n <= LIMIT and self.transferred+n <= LIMIT, 'ZIP directory read exceeds 64 MiB budget')
            self.transferred += n; self.requests += 1
            headers = {'Range': f'bytes={a}-{b}', 'Accept-Encoding': 'identity'}
            if self.etag and not self.etag.startswith('W/'):
                headers['If-Match'] = self.etag
            try:
                with urlopen(Request(self.url, headers=headers), timeout=40) as r:
                    require(r.status == 206, f'Expected HTTP 206, got {r.status}; no full body read')
                    require(r.headers.get('Content-Range','') == f'bytes {a}-{b}/{self.size}', 'Content-Range mismatch')
                    require(r.headers.get('Content-Encoding','identity').lower() == 'identity', 'Unexpected content encoding')
                    tag, modified = r.headers.get('ETag'), r.headers.get('Last-Modified')
                    if self.requests == 1 or self.etag is None: self.etag = tag
                    if self.last_modified is None: self.last_modified = modified
                    require(tag == self.etag and modified == self.last_modified, 'Remote archive validator changed')
                    data = r.read(n+1)
                    require(len(data) == n, 'Incomplete or oversized range response')
                self.pos += n
                return data
            except (OSError, TimeoutError) as exc:
                if attempt == 2: raise
                time.sleep(1+attempt)
        raise RuntimeError('Unreachable')


def classify(archive, name):
    # Exact paths from official conf.tsv. Unknown patterns remain unselected.
    p = name.split('/')
    if archive in RGB_ARCHIVES:
        s = RGB_ARCHIVES[archive]
        if len(p)==7 and p[:5]==['dataset',s,'tis_right','rgb','undistorted'] and re.fullmatch(r'\d{4}\.png',p[6]):
            v=int(p[6][:4]); light=p[5]
            return s, 'rgb', light, v, 'core' if light==LIGHT and 0<=v<100 else ''
    if archive==COMMON[0]:
        if name=='dataset/calibration/tis_right/rgb/cameras.txt': return '', 'intrinsics', '', '', 'core'
        if len(p)==5 and p[0]=='dataset' and p[1] in SCENES and p[2:]==['tis_right','rgb','images.txt']:
            return p[1], 'poses', '', '', 'core'
    if len(p)>=3 and p[1] in SCENES:
        s=p[1]
        if archive==COMMON[1] and name==f'dataset/{s}/stl/reconstruction/cleaned.ply': return s,'mesh','','','core'
        if archive==COMMON[2] and name==f'dataset/{s}/stl/occluded_space.ply': return s,'occluded','','','core'
        if archive==COMMON[3] and re.fullmatch(rf'dataset/{re.escape(s)}/stl/validation/aligned/\d{{4}}\.ply',name):
            return s,'validation_scan','','','optional'
        if archive==COMMON[4] and len(p)==5 and p[:4]==['addons',s,'proj_depth','stl.clean_rec@tis_right.undist'] and re.fullmatch(r'\d{4}\.png',p[4]):
            v=int(p[4][:4]); return s,'reference_depth','',v,'core' if 0<=v<100 else ''
    return '', 'other', '', '', ''


def scan(item):
    archive=item['archive']; size=item['bytes']; url=item['url']
    require(url==HOST+archive and item['range_supported'] is True and isinstance(size,int) and size>0,'Unexpected remote inventory entry')
    rows=[]; names=set()
    with RangeReader(url,size) as reader:
        with zipfile.ZipFile(reader,'r') as z:
            for f in z.infolist():
                if f.is_dir(): continue
                name=f.filename
                require(name not in names,'Duplicate ZIP name: '+name); names.add(name)
                require(not name.startswith('/') and '\\' not in name and ':' not in name and all(x not in ('','.','..') for x in name.split('/')), 'Unsafe ZIP path: '+name)
                s,kind,light,v,selection=classify(archive,name)
                if selection:
                    require(not f.flag_bits&1 and f.compress_type in (zipfile.ZIP_STORED,zipfile.ZIP_DEFLATED), 'Unsupported selected member: '+name)
                    require(f.file_size>0 and f.compress_size>0,'Empty selected member: '+name)
                rows.append(dict(archive=archive,path=name,scene=s,modality=kind,light=light,view=v,selection=selection,
                                 compressed_bytes=f.compress_size,uncompressed_bytes=f.file_size,crc32=f'{f.CRC:08x}',
                                 header_offset=f.header_offset,compression=f.compress_type))
        meta=dict(archive=archive,url=url,archive_bytes=size,members=len(rows),directory_requested_bytes=reader.transferred,
                  requests=reader.requests,etag=reader.etag,last_modified=reader.last_modified)
    return rows,meta


def totals(rows):
    return dict(files=len(rows),compressed_bytes=sum(r['compressed_bytes'] for r in rows),
                uncompressed_bytes=sum(r['uncompressed_bytes'] for r in rows))


def summarize(rows):
    core=[r for r in rows if r['selection']=='core']; optional=[r for r in rows if r['selection']=='optional']
    per_scene={}; missing=[]
    for s in SCENES:
        sr=[r for r in core if r['scene']==s]; opt=[r for r in optional if r['scene']==s]
        all_rgb=[r for r in rows if r['scene']==s and r['modality']=='rgb']
        lights=Counter(r['light'] for r in all_rgb)
        counts=Counter(r['modality'] for r in sr)
        for kind in ('rgb','reference_depth'):
            ids=[r['view'] for r in sr if r['modality']==kind]
            if sorted(ids)!=list(range(100)): missing.append(dict(scene=s,modality=kind,actual=len(ids),missing_views=sorted(set(range(100))-set(ids))))
        for kind in ('mesh','occluded','poses'):
            if counts[kind]!=1: missing.append(dict(scene=s,modality=kind,actual=counts[kind]))
        per_scene[s]=dict(rgb_lights=dict(sorted(lights.items())),core_by_modality=dict(counts),core=totals(sr),optional_validation=totals(opt))
    if sum(r['modality']=='intrinsics' for r in core)!=1: missing.append(dict(scene='shared',modality='intrinsics'))
    return core,optional,per_scene,missing


def write_csv(path, rows):
    fields=['archive','path','scene','modality','light','view','selection','compressed_bytes','uncompressed_bytes','crc32','header_offset','compression']
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--inventory',action='store_true',required=True);ap.parse_args()
    commit=subprocess.check_output(['git','-C',str(ROOT/'research/sk3d_data'),'rev-parse','HEAD'],text=True).strip()
    require(commit==COMMIT,'Unexpected Skoltech3D commit')
    source=PRE/'remote_inventory.json'; inv=json.loads(source.read_text(encoding='utf-8-sig'))
    items=inv['files']; expected=set(RGB_ARCHIVES)|set(COMMON)
    require(len(items)==25 and {r['archive'] for r in items}==expected,'Unexpected archive set')
    require(not DEST.exists(),'Output already exists; preserve it and inspect its report')
    rows=[]; meta=[]; errors=[]
    for i,item in enumerate(items,1):
        try:
            rr,mm=scan(item);rows.extend(rr);meta.append(mm)
            print(f'[{i}/25] {item["archive"]}: {len(rr)} members; directory requests {mm["directory_requested_bytes"]/1024**2:.3f} MiB',flush=True)
        except Exception as e:
            errors.append(dict(archive=item['archive'],error=f'{type(e).__name__}: {e}'))
            print(f'[{i}/25] ERROR {item["archive"]}: {e}',flush=True)
    core,optional,per_scene,missing=summarize(rows)
    free=shutil.disk_usage(ROOT).free; reserve=20*1024**3
    report=dict(status='inventory_complete' if not errors and not missing else 'review_required',
        commit=commit,source_inventory_sha256=sha(source),light_candidate=LIGHT,archives_expected=25,archives_read=len(meta),
        all_members=len(rows),directory_requested_bytes=sum(m['directory_requested_bytes'] for m in meta),
        core=totals(core),optional_validation=totals(optional),core_by_modality={k:totals([r for r in core if r['modality']==k]) for k in sorted({r['modality'] for r in core})},
        free_disk_bytes=free,proposed_reserve_bytes=reserve,core_fits_with_reserve=free-totals(core)['uncompressed_bytes']>=reserve,
        core_plus_optional_fits_with_reserve=free-totals(core+optional)['uncompressed_bytes']>=reserve,
        missing=missing,errors=errors,archives=meta,per_scene=per_scene,
        caveats='Central-directory metadata only; no member decoded, CRC not yet verified. Compressed member sizes exclude HTTP/local header overhead; extracted sizes exclude filesystem overhead. Optional validation scans not expected for all scenes. No automatic download or scene selection. ETag/Last-Modified not a content SHA256. Proposed 20 GiB reserve is adjustable, not a guarantee of training storage.')
    DEST.mkdir(parents=True,exist_ok=False)
    write_csv(DEST/'members.csv',rows);write_csv(DEST/'candidate_members.csv',core+optional)
    report['csv_sha256']={n:sha(DEST/n) for n in ('members.csv','candidate_members.csv')}
    (DEST/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('archives','per_scene')},indent=2))
    for s,r in per_scene.items():
        print(s,'RGB lights:',r['rgb_lights'],'core GiB:',round(r['core']['uncompressed_bytes']/1024**3,3),flush=True)
    print('REPORT:',DEST/'report.json')
    if report['status']!='inventory_complete':raise SystemExit(1)

if __name__=='__main__': main()
