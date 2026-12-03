"""Mechanical3D Aşama 1 archival transaction. No permanent file deletion.
Default --preview; --apply explicitly moves plan files, verifies releases before/after,
then tests loaders; --rollback restores original paths from journal.
Run from the original Mechanical3D root, with all other project processes stopped.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
import subprocess
import sys
import tempfile

PLAN_NAME = 'mechanical3d_cleanup_plan_v1.json'
PLAN_SHA = 'b2db7e3aa59521429be3fbf514ef393bf0a55e8476905062d06904bf8079e62c'
ARCHIVE = 'archive/asama1_20261203'
RELEASES = {'uco3d':'8d70fba1a7c45fd4ee60d1a5412c715e7e6004f6d5228b89905df3c0e0c8036e',
            'skoltech3d':'f8fe50aa2de99b264094f22301637f6222f13df072874a7231692899e45dfd36'}

def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))

def link(p):
    try:s=p.lstat()
    except FileNotFoundError:return False
    return p.is_symlink() or bool(getattr(s,'st_file_attributes',0)&getattr(stat,'FILE_ATTRIBUTE_REPARSE_POINT',0x400))

def path(root,name):
    require(isinstance(name,str) and '\\' not in name and ':' not in name,'Unsafe path: '+str(name))
    p=PurePosixPath(name)
    require(bool(p.parts) and not p.is_absolute() and '..' not in p.parts and p.as_posix()==name,'Unsafe relative path '+name)
    q=root
    for part in p.parts:
        q=q/part;require(not link(q),'Link/junction refused: '+str(q))
    return q

def write_atomic(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=p.parent,prefix='.journal_',delete=False) as f:
        temp=Path(f.name);json.dump(obj,f,indent=2);f.flush();os.fsync(f.fileno())
    # Only our own journal is replaced, never a research file.
    os.replace(temp,p)

def load_plan(root):
    p=path(root,PLAN_NAME);require(sha(p)==PLAN_SHA,'Plan bytes changed; use original download')
    plan=read(p);require(plan['status']=='proposed_reversible_cleanup_v1' and plan['archive_root']==ARCHIVE,'Plan identity')
    require(len(plan['moves'])==1638 and len(plan['script_classification'])==79,'Plan counts')
    require(len({r['path'].casefold() for r in plan['moves']})==len(plan['moves']),'Duplicate path')
    return plan

def preflight(root,plan):
    import inventory_mechanical3d_cleanup as inv
    a=inv.inventory(root)
    require(a['status']=='inventory_complete','Inventory incomplete')
    require({k:r['sha256'] for k,r in a['releases'].items()}==RELEASES,'Release baseline changed')
    require(a['releases']==plan['releases'],'Release inventory changed')
    current={r['path']:r for r in a['root_python_scripts']}
    baseline={r['path']:r for r in plan['script_classification']}
    require(set(current)==set(baseline)|{Path(__file__).name},'Root scripts changed since inventory; regenerate plan before applying')
    for n,r in baseline.items():
        require(current[n]['sha256']==r['sha256'],'Root script changed: '+n)
    allfiles={r['path']:r for k in ('root_files','output_files','other_files') for r in a[k]}
    require(not path(root,ARCHIVE).exists(),'Archive already exists; do not apply again (use rollback or inspect journal)')
    records=[]
    for r in plan['moves']:
        n=r['path'];p=path(root,n);q=path(root,ARCHIVE+'/files/'+n)
        require(n in allfiles and not allfiles[n]['protected_by'] and allfiles[n]['bytes']==r['bytes'],'Protected/missing/size changed: '+n)
        if n.endswith('.py'):
            require(n in baseline and baseline[n]['decision']=='archive' and not current[n]['dependency_of_frozen_script_hint'],'Python dependency: '+n)
        require('/' not in n or n.startswith('outputs/'),'Unexpected move scope')
        require(p.is_file() and not q.exists(),'Missing source or destination collision: '+n)
        h=sha(p)
        if 'sha256' in r:require(h==r['sha256'],'Source script hash changed: '+n)
        records.append(dict(r,sha256=h))
    return records

def run(root,*args):
    print('VERIFY COMMAND:',*args,flush=True)
    subprocess.run([sys.executable,'-B',*args],cwd=root,check=True)

def verify_releases(root):
    run(root,'freeze_mechanical_mvs_uco3d.py','--verify')
    run(root,'freeze_mechanical_mvs_skoltech3d.py','--verify')
    import inventory_mechanical3d_cleanup as inv
    _,r,_=inv.protected_paths(root)
    require({k:v.get('sha256') for k,v in r.items()}==RELEASES,'Release SHA changed')

def smoke(root):
    # Small independent checks, never invoke --smoke (would rewrite frozen reports).
    code='''import torch
from torch.utils.data import DataLoader
import mechanical_mvs_dataset_v2 as u
import skoltech3d_mvs_dataset as s
torch.set_num_threads(min(4,torch.get_num_threads()))
rows=u.read_indices('extended_all')
for split, subset in [('train',[next(r for r in rows['train'] if r['origin']=='base')]),('train',[next(r for r in rows['train'] if r['origin']=='debug')]),('val',rows['val'][:1]),('test',rows['test'][:1])]:
    ds=u.MechanicalMVSDataset(split,subset,val_targets=True)
    try:
        b=next(iter(DataLoader(ds,batch_size=1,num_workers=0)))
        u.check_batch(b,split,val_targets=True)
        print('UCO3D LOADER OK',split,subset[0]['origin'],flush=True)
    finally:ds.close()
ix=s.InputIndex()
a=next(iter(DataLoader(s.Skoltech3DDataset(ix,[0]),batch_size=1,num_workers=0)))
s.check_batch(a)
t=next(iter(DataLoader(s.Skoltech3DReferenceDataset(ix,[0]),batch_size=1,num_workers=0)))
s.check_batch(a,t)
print('SKOLTECH LOADER OK',flush=True)
'''
    run(root,'-c',code)

def same(p,r):return p.is_file() and p.stat().st_size==r['bytes'] and sha(p)==r['sha256']

def transfer(root,records,restore=False):
    # All original/destination identities checked before doing any moves. Restore can
    # resume after interruption: exactly one side must exist and match its journal hash.
    work=[]
    for r in records:
        src=path(root,r['path']);dst=path(root,ARCHIVE+'/files/'+r['path'])
        require(src.exists()!=dst.exists(),'Ambiguous source/archive state: '+r['path'])
        existing=src if src.exists() else dst
        require(same(existing,r),'File changed: '+str(existing))
        if restore and existing==dst:work.append((dst,src,r))
        elif not restore and existing==src:work.append((src,dst,r))
        elif not restore:raise RuntimeError('Already moved: '+r['path'])
    for i,(src,dst,r) in enumerate(work,1):
        dst.parent.mkdir(parents=True,exist_ok=True)
        require(not dst.exists() and same(src,r),'Move collision/change: '+r['path'])
        src.rename(dst) # same filesystem; preserve bytes and timestamps
        require(same(dst,r),'Post-move hash mismatch: '+r['path'])
        if i%250==0 or i==len(work):print(('RESTORED' if restore else 'ARCHIVED'),i,'/',len(work),flush=True)
    return len(work)

def prune_empty(root,records):
    dirs=set()
    for r in records:
        p=PurePosixPath(r['path'])
        for parent in p.parents:
            if len(parent.parts)>1 and parent.parts[0]=='outputs':dirs.add(parent.as_posix())
    removed=[]
    for n in sorted(dirs,key=lambda n:(-n.count('/'),n)):
        p=path(root,n)
        if p.is_dir() and not any(p.iterdir()):p.rmdir();removed.append(n)
    return removed

def apply(root,plan):
    records=preflight(root,plan)
    print('PRE-MOVE CHECKS',len(records),'files;',sum(r['bytes'] for r in records),'bytes',flush=True)
    verify_releases(root)
    # Recheck after potentially long verification, before opening transaction.
    require(preflight(root,plan)==records,'Preflight changed during verification')
    ar=path(root,ARCHIVE);ar.mkdir(parents=True,exist_ok=False)
    journal=ar/'journal.json';j=dict(plan_sha256=PLAN_SHA,status='moving',records=records)
    write_atomic(journal,j)
    try:
        transfer(root,records)
        verify_releases(root);smoke(root)
        j['removed_empty_directories']=prune_empty(root,records)
        j['status']='archived_and_verified';write_atomic(journal,j)
    except BaseException:
        print('POST-MOVE FAILURE / INTERRUPTION: restoring original paths...',flush=True)
        try:
            transfer(root,records,restore=True);j['status']='rolled_back_after_failure';write_atomic(journal,j)
        except BaseException as exc:
            print('Automatic restoration incomplete; preserve archive, use --rollback:',exc,flush=True)
        raise
    print(json.dumps(dict(status=j['status'],archived_files=len(records),archived_bytes=sum(r['bytes'] for r in records),root_python_scripts_archived=33,permanently_deleted_files=0,releases_unchanged=True,loader_checks_passed=True,journal=str(journal)),indent=2))

def rollback(root,plan):
    journal=path(root,ARCHIVE+'/journal.json');j=read(journal)
    require(j['plan_sha256']==PLAN_SHA,'Journal plan mismatch')
    records=j['records'];require(len(records)==len(plan['moves']),'Journal count')
    for r,p in zip(records,plan['moves']):
        require(all(r[k]==v for k,v in p.items()) and len(r['sha256'])==64,'Journal entry differs from plan')
    transfer(root,records,restore=True)
    j['status']='restored';write_atomic(journal,j)
    print('ORIGINAL PATHS RESTORED. Archive journal retained. Verifying releases...',flush=True)
    verify_releases(root);smoke(root)
    print('ROLLBACK VERIFIED')

def self_test():
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);p=root/'outputs'/'pilot'/'a.json';p.parent.mkdir(parents=True);p.write_bytes(b'abc')
        r=dict(path='outputs/pilot/a.json',bytes=3,sha256=sha(p))
        transfer(root,[r]);q=path(root,ARCHIVE+'/files/'+r['path']);require(q.read_bytes()==b'abc' and not p.exists(),'Move test')
        require(prune_empty(root,[r])==['outputs/pilot'],'Prune test')
        q.write_bytes(b'xyz')
        try:transfer(root,[r],restore=True)
        except RuntimeError:pass
        else:raise AssertionError('Corruption accepted')
        q.write_bytes(b'abc');transfer(root,[r],restore=True);require(p.read_bytes()==b'abc' and not q.exists(),'Rollback test')
        require(transfer(root,[r],restore=True)==0,'Idempotent rollback')
        for bad in ('../escape','C:/escape','outputs/../escape'):
            try:path(root,bad)
            except RuntimeError:pass
            else:raise AssertionError('Unsafe path accepted')
    print('CLEANUP SELF TEST OK (archive, rollback, hash corruption, empty directory pruning, path safety)',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);g=ap.add_mutually_exclusive_group();g.add_argument('--preview',action='store_true');g.add_argument('--apply',action='store_true');g.add_argument('--rollback',action='store_true');g.add_argument('--self-test',action='store_true');a=ap.parse_args();self_test()
    if a.self_test:return
    root=Path.cwd().resolve();require(Path(__file__).resolve().parent==root and (root/'data').is_dir() and (root/'outputs').is_dir(),'Run from Mechanical3D root')
    plan=load_plan(root)
    if a.apply:apply(root,plan)
    elif a.rollback:rollback(root,plan)
    else:
        records=preflight(root,plan)
        print(json.dumps(dict(status='preview_ok',archive_root=ARCHIVE,files_to_archive=len(records),bytes_to_archive=sum(r['bytes'] for r in records),summary=plan['summary'],protected_root_scripts=43,permanent_deletions=0,raw_data_moves=0),indent=2));print('NO PROJECT FILES MOVED OR DELETED')

if __name__=='__main__':main()
