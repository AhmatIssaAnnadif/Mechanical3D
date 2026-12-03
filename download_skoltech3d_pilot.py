"""Skoltech3D input-only pilot: 3 RGB views per candidate scene + calibration.
Run at Mechanical3D root. No reference scans/depths, full ZIPs or uCO3D changes.
Requires the original inventory script and existing OpenCV for preview sheets.
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import zipfile
import zlib
from collections import defaultdict
from pathlib import Path

import inventory_skoltech3d_remote_zip as inv

ROOT, PRE = inv.ROOT, inv.PRE
INDEX = inv.DEST
DEST = ROOT / 'data/raw/skoltech3d/inputs'
OUT = PRE / 'pilot_v1'
VIEWS = {0, 33, 66}
HASHES = {'members.csv':'53a67e8bfa698a7212c8d1f1efa615ee125f3b534cf8ec14d8336d2ad734407f',
          'candidate_members.csv':'d985fb83b3ffe170963c54f29a9e46206a63261cba101e969f1cf9470319eea2'}
SOURCE_SHA = '0a82e67b63f07c86e4b2e078e3c16920fe2f80e92d2e860e2da6c9b51e4f44a8'
RESERVE = 20 * 1024**3
CHUNK = 4 * 1024**2
require = inv.require


def load(p): return json.loads(p.read_text(encoding='utf-8-sig'))


def read_rows(p):
    with p.open(encoding='utf-8-sig', newline='') as f: return list(csv.DictReader(f))


def verify_inputs():
    require(subprocess.check_output(['git','-C',str(ROOT/'research/sk3d_data'),'rev-parse','HEAD'],text=True).strip()==inv.COMMIT,'Repository commit changed')
    report=load(INDEX/'report.json')
    require(report['status']=='inventory_complete' and report['commit']==inv.COMMIT and report['light_candidate']==inv.LIGHT and not report['missing'] and not report['errors'],'Inventory not complete')
    require(report['source_inventory_sha256']==SOURCE_SHA==inv.sha(PRE/'remote_inventory.json'),'Remote inventory changed')
    require(report['csv_sha256']==HASHES and all(inv.sha(INDEX/n)==h for n,h in HASHES.items()),'ZIP inventory changed')
    rows=read_rows(INDEX/'candidate_members.csv'); require(len(rows)==4131,'Unexpected candidate count')
    selected=[]
    for r in rows:
        scene,kind,light,view,selection=inv.classify(r['archive'],r['path'])
        require((scene,kind,light,str(view),selection)==tuple(r[k] for k in ('scene','modality','light','view','selection')),'Candidate path/classification mismatch')
        if selection=='core' and (kind in ('intrinsics','poses') or (kind=='rgb' and view in VIEWS)):
            selected.append(r)
    require(len(selected)==81 and len({r['path'] for r in selected})==81,'Pilot count mismatch')
    for s in inv.SCENES:
        require({int(r['view']) for r in selected if r['scene']==s and r['modality']=='rgb'}==VIEWS,'Missing pilot RGB: '+s)
        require(sum(r['scene']==s and r['modality']=='poses' for r in selected)==1,'Missing poses: '+s)
    require(sum(r['modality']=='intrinsics' for r in selected)==1,'Missing intrinsics')
    archives={r['archive']:r for r in report['archives']}
    remote={r['archive']:r for r in load(PRE/'remote_inventory.json')['files']}
    require(len(archives)==len(remote)==25,'Archive inventory mismatch')
    for name,a in archives.items():
        require(a['url']==remote[name]['url']==inv.HOST+name and a['archive_bytes']==remote[name]['bytes'],'Archive URL or size mismatch')
    return selected,archives


def target(r):
    p=DEST.joinpath(*r['path'].split('/'))
    require(p.resolve().is_relative_to(DEST.resolve()),'Unsafe destination')
    return p


def inspect_local(p,r):
    require(p.is_file() and not p.is_symlink() and p.stat().st_size==int(r['uncompressed_bytes']),'Local size/type mismatch: '+str(p))
    h=hashlib.sha256(); crc=0; n=0
    with p.open('rb') as f:
        for b in iter(lambda:f.read(CHUNK),b''):
            h.update(b);crc=zlib.crc32(b,crc);n+=len(b)
    require(n==int(r['uncompressed_bytes']) and f'{crc:08x}'==r['crc32'],'Local CRC mismatch; preserve file for review: '+str(p))
    return h.hexdigest()


def check_member(info,r):
    require(info.filename==r['path'] and info.file_size==int(r['uncompressed_bytes']) and info.compress_size==int(r['compressed_bytes']) and info.header_offset==int(r['header_offset']) and info.compress_type==int(r['compression']) and f'{info.CRC:08x}'==r['crc32'] and not info.flag_bits&1,'Remote ZIP member changed: '+r['path'])


def check_remote(reader,meta):
    require(reader.etag==meta['etag'] and reader.last_modified==meta['last_modified'],'Remote archive validators changed: '+meta['archive'])


def extract(z,info,r,p):
    p.parent.mkdir(parents=True,exist_ok=True)
    require(not p.exists(),'Destination already exists: '+str(p))
    # zipfile verifies CRC on reading the member to EOF; verify size, CRC and SHA again locally.
    tmp=None
    try:
        with tempfile.NamedTemporaryFile(prefix='.sk3d_pilot_',suffix='.part',dir=p.parent,delete=False) as f:
            tmp=Path(f.name); n=0
            with z.open(info) as src:
                for b in iter(lambda:src.read(CHUNK),b''):
                    n+=len(b);require(n<=info.file_size,'Oversized ZIP member');f.write(b)
            require(n==info.file_size,'Truncated ZIP member')
        h=inspect_local(tmp,r)
        require(not p.exists(),'Destination appeared during extraction')
        # Atomic publication on the same filesystem; intended for a single runner.
        os.replace(tmp,p);tmp=None
        return h
    finally:
        if tmp is not None:tmp.unlink(missing_ok=True)


def previews(rows):
    import cv2
    import numpy as np
    # Open RGB only. Preserve aspect ratio and add scene/view labels.
    images={}; shapes={}
    for r in rows:
        if r['modality']!='rgb':continue
        p=target(r); a=cv2.imdecode(np.fromfile(str(p),dtype=np.uint8),cv2.IMREAD_COLOR)
        require(a is not None and a.ndim==3 and a.shape[2]==3 and min(a.shape[:2])>0,'RGB decode failed: '+str(p))
        shapes[r['path']]=list(a.shape)
        h,w=a.shape[:2]; scale=min(260/w,176/h)
        b=cv2.resize(a,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA)
        tile=np.full((208,280,3),242,np.uint8)
        y=8+(176-b.shape[0])//2;x=(280-b.shape[1])//2;tile[y:y+b.shape[0],x:x+b.shape[1]]=b
        cv2.putText(tile,f"{r['scene']} / {int(r['view']):04d}",(6,198),cv2.FONT_HERSHEY_SIMPLEX,.44,(25,25,25),1,cv2.LINE_AA)
        images[(r['scene'],int(r['view']))]=tile
    paths=[]
    for i in range(0,len(inv.SCENES),10):
        sheet=np.vstack([np.hstack([images[(s,v)] for v in sorted(VIEWS)]) for s in inv.SCENES[i:i+10]])
        p=OUT/f'preview_{i//10+1}.jpg';ok,data=cv2.imencode('.jpg',sheet,[cv2.IMWRITE_JPEG_QUALITY,92]);require(ok,'Preview encoding failed');data.tofile(str(p));paths.append(p.name)
    return shapes,paths


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--pilot',action='store_true',required=True);ap.parse_args()
    selected,archives=verify_inputs(); OUT.mkdir(parents=True,exist_ok=True)
    pending=0;existing={}; groups=defaultdict(list)
    for r in selected:
        p=target(r);groups[r['archive']].append(r)
        if p.exists():existing[r['path']]=inspect_local(p,r)
        else:pending+=int(r['uncompressed_bytes'])
    require(shutil.disk_usage(ROOT).free>=RESERVE+pending+512*1024**2,'Insufficient free space with 20 GiB reserve and 512 MiB margin')
    print('PILOT:',len(selected),'files;',len(existing),'already CRC-verified;',round(pending/1024**2,2),'MiB pending',flush=True)
    receipts=[];requested=0
    for i,(name,rr) in enumerate(groups.items(),1):
        meta=archives[name]; downloaded=0
        # Original reader limits total requested bytes to 64 MiB per archive.
        # Fail instead of expanding the limit or falling back to a full ZIP.
        with inv.RangeReader(meta['url'],meta['archive_bytes']) as reader:
            with zipfile.ZipFile(reader,'r') as z:
                check_remote(reader,meta)
                for r in rr:
                    info=z.getinfo(r['path']);check_member(info,r)
                    p=target(r);h=existing.get(r['path'])
                    if h is None:
                        h=extract(z,info,r,p);downloaded+=1
                    receipts.append(dict(path=p.relative_to(ROOT).as_posix(),archive=name,member=r['path'],scene=r['scene'],modality=r['modality'],view=r['view'],bytes=info.file_size,crc32=r['crc32'],sha256=h))
                check_remote(reader,meta)
            requested+=reader.transferred
        print(f'[{i}/{len(groups)}] {name}: {len(rr)} verified, {downloaded} new',flush=True)
    shapes,sheets=previews(selected)
    require(len(shapes)==60 and len(receipts)==81,'Incomplete pilot')
    verify_inputs()
    report=dict(status='pilot_input_complete',commit=inv.COMMIT,light=inv.LIGHT,scenes=inv.SCENES,views=sorted(VIEWS),rgb_decoded=len(shapes),pose_files=20,intrinsics_files=1,files_verified=len(receipts),new_files=len(receipts)-len(existing),bytes_on_disk=sum(r['bytes'] for r in receipts),range_requested_bytes=requested,reference_files_downloaded=0,calibration_geometry_validated=False,free_disk_bytes=shutil.disk_usage(ROOT).free,inventory_hashes=HASHES,preview_files=sheets,rgb_shapes=shapes,files=receipts,caveats='RGB-only visual pilot, not final scene selection, camera or metric validation. CRC checks match inventoried archive members; local SHA256 records acquired bytes. No reference geometry/depth read. No uCO3D changes. No model tuning on these scenes.')
    tmp=OUT/'report.json.tmp';tmp.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(OUT/'report.json')
    print(json.dumps({k:v for k,v in report.items() if k not in ('files','rgb_shapes','scenes')},indent=2));print('REPORT:',OUT/'report.json')

if __name__=='__main__':main()
