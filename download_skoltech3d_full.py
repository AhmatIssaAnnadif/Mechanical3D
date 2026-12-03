"""Acquire the frozen Skoltech3D selection via bounded HTTP range ZIP reads.
Run at Mechanical3D root. Single runner; no full ZIP download or uCO3D writes.
References are acquired as bytes, not used to prepare inputs or train a model.
"""
import argparse
import hashlib
import json
import os
import shutil
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import download_skoltech3d_pilot as pilot
import freeze_skoltech3d_selection as freeze

inv = pilot.inv
ROOT, PRE = pilot.ROOT, pilot.PRE
SELECTION = freeze.DEST
DATA = ROOT / 'data/raw/skoltech3d'
RUN = PRE / 'acquisition_v1'
MIB = 1024**2
RESERVE = 20 * 1024**3
MARGIN = 512 * MIB
require, load = pilot.require, pilot.load


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(4*MIB), b''):
            h.update(b)
    return h.hexdigest()


def atomic_json(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(tmp, p)


class AcquisitionReader(inv.RangeReader):
    """Reuse seek implementation, but bound total reads by selected members.
    The inventory reader's 64 MiB total cap is too small for full acquisition.
    Never accept HTTP 200, even if a server ignores Range.
    """
    def __init__(self, meta, selected_compressed_bytes):
        super().__init__(meta['url'], meta['archive_bytes'])
        self.etag = meta['etag']
        self.last_modified = meta['last_modified']
        # Covers central directory/local headers and up to 3 attempts per read.
        self.budget = 3*(selected_compressed_bytes + 64*MIB)

    def read(self, n=-1):
        require(not self.closed, 'Reader closed')
        remaining = max(0, self.size-self.pos)
        n = remaining if n is None or n < 0 else min(n, remaining)
        if n == 0:
            return b''
        require(n <= 16*MIB, 'Single range exceeds 16 MiB cap')
        a, b = self.pos, self.pos+n-1
        headers = {'Range': f'bytes={a}-{b}', 'Accept-Encoding': 'identity'}
        if self.etag and not self.etag.startswith('W/'):
            headers['If-Match'] = self.etag
        for attempt in range(3):
            require(self.transferred+n <= self.budget, 'Selected range budget exceeded')
            self.transferred += n
            self.requests += 1
            try:
                with urlopen(Request(self.url, headers=headers), timeout=60) as r:
                    require(r.status == 206, f'Expected HTTP 206, got {r.status}; no full body read')
                    require(r.headers.get('Content-Range','') == f'bytes {a}-{b}/{self.size}', 'Content-Range mismatch')
                    require(r.headers.get('Content-Encoding','identity').lower() == 'identity', 'Unexpected encoding')
                    require(r.headers.get('ETag') == self.etag and r.headers.get('Last-Modified') == self.last_modified,
                            'Remote archive validators differ from frozen inventory')
                    data = r.read(n+1)
                    if len(data) != n:
                        raise OSError('Incomplete or oversized range response')
                self.pos += n
                return data
            except HTTPError as exc:
                if exc.code not in (408,429,500,502,503,504) or attempt == 2:
                    raise
            except (OSError, URLError, TimeoutError):
                if attempt == 2:
                    raise
            time.sleep(2**attempt)
        raise RuntimeError('Range retries exhausted')


def target(r):
    role = r['storage_role']
    require(role in ('inputs','reference'), 'Unknown storage role')
    path = r['path'].split('/')
    require(all(x not in ('','.','..') and '\\' not in x and ':' not in x for x in path), 'Unsafe member path')
    base = DATA / role
    p = base.joinpath(*path)
    require(p.resolve().is_relative_to(base.resolve()) and p.resolve().is_relative_to(ROOT.resolve()), 'Unsafe destination')
    require(not p.is_symlink(), 'Symlink destination: '+str(p))
    return p


def verify_selection():
    pilot_rows, archives = pilot.verify_inputs()
    s = load(SELECTION/'selection.json')
    require(s['status']=='frozen_external_scene_selection' and s['commit']==inv.COMMIT and s['camera']=='tis_right'
            and s['light']==inv.LIGHT and s['all_scenes_role']=='external_evaluation_only'
            and s['training_or_hyperparameter_selection'] is False and s['reference_media_read'] is False,
            'Frozen selection mismatch')
    require([r['scene'] for r in s['scenes']]==inv.SCENES and s['groups']==freeze.GROUPS,'Frozen scene groups changed')
    require(all(sha(ROOT/n)==h for n,h in s['input_sha256'].items()), 'Frozen selection source changed')
    plan = SELECTION/'selected_members.csv'
    require(sha(plan)==s['plan_sha256'], 'Frozen selected members changed')
    rows = pilot.read_rows(plan)
    candidates = pilot.read_rows(inv.DEST/'candidate_members.csv')
    require(len(rows)==len(candidates)==4131,'Unexpected plan size')
    original = {r['path']:r for r in candidates}
    lookup = freeze.group_lookup()
    for r in rows:
        require(r['path'] in original, 'Unknown selected member')
        expected = dict(original[r['path']], domain_group=lookup.get(r['scene'],'shared'),
                        storage_role='inputs' if r['modality'] in ('rgb','poses','intrinsics') else 'reference')
        require(r==expected, 'Selected row changed: '+r['path'])
    core, optional = freeze.validate_plan(rows)
    require(s['core_plan']==freeze.totals(core) and s['optional_plan']==freeze.totals(optional),'Plan totals changed')
    p = load(pilot.OUT/'report.json')
    require(p['status']=='pilot_input_complete' and p['files_verified']==81,'Pilot report mismatch')
    prior = {r['member']:r for r in p['files']}
    require(len(prior)==len(p['files'])==81 and set(prior)=={r['path'] for r in pilot_rows},'Pilot receipt mismatch')
    for r in pilot_rows:
        path = pilot.target(r)
        receipt = prior[r['path']]
        require(receipt['path']==path.relative_to(ROOT).as_posix() and receipt['archive']==r['archive']
                and receipt['sha256']==pilot.inspect_local(path,r), 'Pilot file changed: '+r['path'])
    return core, optional, archives, prior


def receipt(r,h):
    return dict(path=target(r).relative_to(ROOT).as_posix(),member=r['path'],archive=r['archive'],scene=r['scene'],
                modality=r['modality'],view=r['view'],storage_role=r['storage_role'],selection=r['selection'],
                bytes=int(r['uncompressed_bytes']),crc32=r['crc32'],sha256=h)


def check_receipt(r, saved, actual_hash):
    require(saved==receipt(r,actual_hash), 'Recorded acquisition receipt mismatch: '+r['path'])


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--download',action='store_true',required=True)
    ap.add_argument('--include-validation-scans',action='store_true')
    args=ap.parse_args()
    core,optional,archives,pilot_prior=verify_selection()
    rows=core+optional if args.include_validation_scans else core
    groups=defaultdict(list)
    for r in rows:groups[r['archive']].append(r)
    # Separate receipt namespaces: core-only and core+optional runs do not overwrite one another.
    out=RUN/('core_plus_validation' if args.include_validation_scans else 'core')
    config=dict(selection_sha256=sha(SELECTION/'selection.json'), plan_sha256=sha(SELECTION/'selected_members.csv'),
                include_validation_scans=args.include_validation_scans,expected=freeze.totals(rows),runner_sha256=sha(Path(__file__)),
                reserve_bytes=RESERVE,margin_bytes=MARGIN,reader='bounded_http_range_v1')
    out.mkdir(parents=True,exist_ok=True)
    cpdir=out/'archives';cpdir.mkdir(exist_ok=True)
    cp=out/'config.json'
    if cp.exists():require(load(cp)==config,'Acquisition configuration changed; preserve checkpoints')
    else:atomic_json(cp,config)
    cfg_hash=sha(cp)
    existing={}; pending=0; recorded={}
    # Check all completed archive receipts before starting network access.
    for name,rr in groups.items():
        p=cpdir/(name+'.json')
        if p.exists():
            saved=load(p)
            require(saved['config_sha256']==cfg_hash and saved['archive']==name,'Archive checkpoint mismatch')
            items={r['member']:r for r in saved['files']}
            require(len(items)==len(saved['files'])==len(rr) and set(items)=={r['path'] for r in rr},'Archive receipt identities mismatch')
            recorded.update(items)
        for r in rr:
            p=target(r)
            if p.exists():
                h=pilot.inspect_local(p,r)
                if r['path'] in recorded:check_receipt(r,recorded[r['path']],h)
                if r['path'] in pilot_prior:require(h==pilot_prior[r['path']]['sha256'],'Pilot SHA changed')
                existing[r['path']]=h
            else:
                require(r['path'] not in recorded and r['path'] not in pilot_prior,'Previously recorded file missing: '+r['path'])
                pending+=int(r['uncompressed_bytes'])
    require(shutil.disk_usage(ROOT).free>=RESERVE+MARGIN+pending,'Insufficient space for remaining files, reserve and margin')
    print(f'ACQUISITION: {len(rows)} files; {len(existing)} locally verified; {pending/1024**3:.3f} GiB pending',flush=True)
    all_receipts=[];requested=0;new_files=0;resumed_archives=0
    for i,(name,rr) in enumerate(groups.items(),1):
        missing=[r for r in rr if r['path'] not in existing]
        m=archives[name]; receipts=[];transfer=0
        if missing:
            with AcquisitionReader(m,sum(int(r['compressed_bytes']) for r in missing)) as reader:
                with zipfile.ZipFile(reader,'r') as z:
                    # Verify central-directory entries for the full selected archive subset.
                    for r in rr:pilot.check_member(z.getinfo(r['path']),r)
                    for j,r in enumerate(missing,1):
                        p=target(r)
                        require(shutil.disk_usage(ROOT).free>=RESERVE+MARGIN+int(r['uncompressed_bytes']),'Disk reserve reached')
                        existing[r['path']]=pilot.extract(z,z.getinfo(r['path']),r,p)
                        new_files+=1
                        if j%25==0 or j==len(missing):print(f'  {name}: {j}/{len(missing)} new files',flush=True)
                transfer=reader.transferred
        else:resumed_archives+=1
        for r in rr:receipts.append(receipt(r,existing[r['path']]))
        atomic_json(cpdir/(name+'.json'),dict(config_sha256=cfg_hash,archive=name,files=receipts))
        all_receipts.extend(receipts);requested+=transfer
        print(f'[{i}/{len(groups)}] {name}: {len(rr)} verified; {len(missing)} new; {transfer/MIB:.2f} MiB requested',flush=True)
    # Confirm input provenance and every acquired local member again before final publication.
    verify_selection()
    require(sha(cp)==cfg_hash,'Acquisition config changed')
    require(len(all_receipts)==len(rows),'Incomplete acquisition')
    lookup={r['member']:r for r in all_receipts}
    for r in rows:check_receipt(r,lookup[r['path']],pilot.inspect_local(target(r),r))
    report=dict(status='complete_selected_acquisition' if args.include_validation_scans else 'complete_core_acquisition',
                config_sha256=cfg_hash,selection_sha256=config['selection_sha256'],plan_sha256=config['plan_sha256'],
                scenes=20,files_verified=len(all_receipts),new_files_this_run=new_files,archives_without_new_files=resumed_archives,
                files_by_modality=dict(Counter(r['modality'] for r in rows)),files_by_role=dict(Counter(r['storage_role'] for r in rows)),
                bytes_on_disk=sum(r['bytes'] for r in all_receipts),range_requested_bytes_this_run=requested,
                free_disk_bytes=shutil.disk_usage(ROOT).free,reserve_bytes=RESERVE,full_core_acquisition_complete=True,
                optional_validation_acquired=args.include_validation_scans,calibration_geometry_validated=False,
                reference_geometry_validated=False,reference_media_decoded=False,training_performed=False,
                files=all_receipts,caveats='CRC and SHA256 verify acquisition bytes, not camera geometry or reference accuracy. SHA256 for newly acquired bytes is a local baseline, not an official checksum. References downloaded separately, not decoded or used for model inputs. Uncheckpointed existing files recovered against ZIP CRC/size. No uCO3D writes, no full ZIP download.')
    atomic_json(out/'report.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='files'},indent=2));print('REPORT:',out/'report.json')

if __name__=='__main__':main()
