"""Read-only project inventory for a controlled Mechanical3D cleanup.
No move, deletion, media decoding, dependency execution or release changes.
Only writes a NEW timestamped JSON inventory to the project root.
Run with Python 3.11 from the Mechanical3D root, or use --root.
"""
import argparse
import ast
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
import tempfile

RELEASES = {
    'uco3d': ('outputs/mechanical_mvs_uco3d_release_v1/release.json', 'frozen_uco3d_technical_release'),
    'skoltech3d': ('outputs/skoltech3d_preflight_v1/skoltech3d_release_v1/release.json', 'frozen_skoltech3d_technical_release'),
}
SKIP = {'.git', '.venv', 'venv', '.idea', '.vs', 'node_modules'}
CACHE = {'__pycache__', '.pytest_cache', '.mypy_cache', '.ruff_cache'}


def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def safe_relative(name):
    if not isinstance(name, str):
        raise ValueError('Non-string path in release')
    p = PurePosixPath(name.replace('\\', '/'))
    if not p.parts or p.is_absolute() or '..' in p.parts or ':' in name:
        raise ValueError('Unsafe path in release: '+name)
    return p.as_posix()


def is_link(p):
    st = p.lstat()
    return p.is_symlink() or bool(getattr(st, 'st_file_attributes', 0) & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0x400))


def protected_paths(root):
    owners = defaultdict(set)
    releases = {}
    metadata = {}
    for label, (name, status) in RELEASES.items():
        p = root/name
        try:
            if not p.is_file() or is_link(p):
                raise ValueError('Missing or linked release: '+name)
            r = json.loads(p.read_text(encoding='utf-8-sig'))
            if r.get('status') != status:
                raise ValueError('Unexpected release status')
            maps = {'file_sha256': r['file_sha256']}
            if label == 'uco3d':
                maps.update(media_signatures=r['media_signatures'], media_sha256=r['media_sha256'])
            else:
                maps.update(media_inventory=r['media_inventory'])
            local = defaultdict(set)
            for kind, mapping in maps.items():
                if not isinstance(mapping, dict) or not mapping:
                    raise ValueError('Missing/invalid '+kind)
                for raw in mapping:
                    local[safe_relative(raw)].add(kind)
            local[name].add('release')
            local[str(PurePosixPath(name).parent/'README.md')].add('documentation')
            for path, kinds in local.items():
                owners[path].add(label)
                metadata[(label, path)] = sorted(kinds)
            releases[label] = {'status':status, 'path':name, 'sha256':digest(p),
                               'protected_paths':len(local), 'map_counts':{k:len(v) for k,v in maps.items()}}
        except (OSError, ValueError, KeyError, TypeError) as e:
            releases[label] = {'status':'unavailable', 'path':name, 'error':str(e)}
    return owners, releases, metadata


def scan(root):
    entries, dirs, skipped, errors = [], [], [], []
    for base, names, files in os.walk(root, topdown=True, followlinks=False, onerror=lambda e:errors.append(str(e))):
        base = Path(base)
        for n in sorted(names):
            p = base/n; rel = p.relative_to(root).as_posix()
            try:
                if n in SKIP or is_link(p):
                    skipped.append({'path':rel,'reason':'excluded environment/repository' if n in SKIP else 'symlink or junction'})
                    names.remove(n)
                else:
                    dirs.append(rel)
            except OSError as e:
                names.remove(n); errors.append(str(e))
        for n in sorted(files):
            p = base/n; rel = p.relative_to(root).as_posix()
            try:
                if is_link(p):
                    skipped.append({'path':rel,'reason':'symlink or junction'}); continue
                st = p.stat()
                if stat.S_ISREG(st.st_mode):
                    entries.append((rel,st.st_size))
            except OSError as e:
                errors.append(str(e))
    return sorted(entries), sorted(dirs), sorted(skipped,key=lambda x:x['path']), errors


def inspect_scripts(root, entries):
    # Static hints only; imports may be dynamic, and external programs may depend on paths.
    root_py = {Path(n).stem:n for n,_ in entries if '/' not in n and n.endswith('.py')}
    result = []
    for name in sorted(root_py.values()):
        p = root/name
        record = {'path':name, 'local_imports':[], 'mentioned_root_scripts':[], 'path_literals':[]}
        try:
            record['sha256'] = digest(p)
            source = p.read_text(encoding='utf-8-sig',errors='replace')
            record['mentioned_root_scripts'] = sorted(n for n in root_py.values() if n!=name and n in source)
            tree = ast.parse(source, filename=name)
            imports, hints = set(), set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imports.update(a.name.split('.')[0] for a in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imports.add(node.module.split('.')[0])
                elif isinstance(node, ast.Constant) and isinstance(node.value,str):
                    v=node.value
                    if len(v)<240 and '\n' not in v and (v.endswith('.py') or v.startswith(('outputs/','data/','research/','outputs\\','data\\','research\\')) or v in {'outputs','data','research'}):
                        hints.add(v)
            record['local_imports'] = sorted(root_py[n] for n in imports if n in root_py and root_py[n]!=name)
            record['path_literals'] = sorted(hints)
        except (OSError, SyntaxError) as e:
            record['inspection_error'] = str(e)
        result.append(record)
    return result


def inventory(root):
    owners,releases,metadata = protected_paths(root)
    entries,dirs,skipped,errors = scan(root)
    existing = {n for n,_ in entries}
    scripts=inspect_scripts(root,entries)
    missing=sorted(set(owners)-existing)
    # Direct and transitive root Python imports + filename mentions, conservative hints.
    by_script={x['path']:x for x in scripts}
    closure={n for n in owners if n in by_script}
    pending=list(closure)
    while pending:
        n=pending.pop()
        for d in by_script[n]['local_imports']+by_script[n]['mentioned_root_scripts']:
            if d not in closure:
                closure.add(d); pending.append(d)
    reverse=defaultdict(set)
    for x in scripts:
        for n in x['local_imports']+x['mentioned_root_scripts']:
            reverse[n].add(x['path'])
    for x in scripts:
        n=x['path'];x['protected_by']=sorted(owners.get(n,[]));x['dependency_of_frozen_script_hint']=n in closure
        x['referenced_by_root_scripts']=sorted(reverse[n])
    summaries=defaultdict(lambda:dict(files=0,bytes=0,release_protected_files=0,release_protected_bytes=0,extensions=Counter()))
    root_files=[];output_files=[];other_files=[];caches=[]
    for name,size in entries:
        parts=PurePosixPath(name).parts
        owner=sorted(owners.get(name,[]))
        suffix=PurePosixPath(name).suffix.lower() or '(none)'
        group='/' .join(parts[:min(len(parts)-1, 3 if name.startswith('outputs/skoltech3d_preflight_v1/') else 2)]) if len(parts)>1 else '(root)'
        top=parts[0] if len(parts)>1 else '(root)'
        for key in {top,group}:
            s=summaries[key];s['files']+=1;s['bytes']+=size;s['extensions'][suffix]+=1
            if owner:s['release_protected_files']+=1;s['release_protected_bytes']+=size
        row={'path':name,'bytes':size,'protected_by':owner}
        if len(parts)==1:root_files.append(row)
        elif parts[0]=='outputs':output_files.append(row)
        else:other_files.append(row)
        if any(p in CACHE for p in parts[:-1]) or suffix in ('.pyc','.pyo'):
            caches.append(row)
    return dict(status='inventory_complete' if not missing and not errors and all(r['status']!='unavailable' for r in releases.values()) else 'inventory_requires_review',
        generated_utc=datetime.now(timezone.utc).isoformat(), root=str(root), releases=releases,
        totals=dict(files=len(entries),bytes=sum(s for _,s in entries),directories=len(dirs),root_python_scripts=len(scripts),protected_paths=len(owners),missing_protected_paths=len(missing),cache_files=len(caches),cache_bytes=sum(r['bytes'] for r in caches)),
        directory_summary=dict(sorted(summaries.items())), top_level_directories=[n for n in dirs if '/' not in n],
        directories=dirs, root_files=root_files,root_python_scripts=scripts,output_files=output_files,other_files=other_files,
        missing_protected_paths=missing,release_path_membership=[{'path':n,'owners':sorted(o),'fields':{l:metadata[l,n] for l in sorted(o)}} for n,o in sorted(owners.items())],
        cache_candidates_for_review=caches,skipped=skipped,scan_errors=errors,
        caveats=['Inventory only. Absence from release lists is NOT proof of safe deletion.','Static root-script import and filename hints are incomplete; dynamic dependencies may be missed.','No media hashes rechecked. No data, Python source or output files changed.','Excluded directories and symlinks/junctions are not traversed. Sizes are logical bytes, not reclaimable disk space.'])


def self_test():
    with tempfile.TemporaryDirectory() as d:
        root=Path(d); (root/'legacy.py').write_text('import helper\n',encoding='utf-8');(root/'helper.py').write_text('x=1\n',encoding='utf-8')
        (root/'outputs').mkdir();(root/'outputs'/'tmp.txt').write_text('test',encoding='utf-8')
        for label,(name,status) in RELEASES.items():
            p=root/name;p.parent.mkdir(parents=True,exist_ok=True)
            (p.parent/'README.md').write_text('readme',encoding='utf-8')
            r={'status':status,'file_sha256':{'legacy.py':'0'*64}}
            if label=='uco3d':r.update(media_signatures={'outputs/tmp.txt':{'size':4}},media_sha256={'outputs/tmp.txt':'0'*64})
            else:r.update(media_inventory={'outputs/tmp.txt':{'bytes':4}})
            p.write_text(json.dumps(r),encoding='utf-8')
        a=inventory(root)
        assert a['status']=='inventory_complete' and not a['missing_protected_paths']
        scripts={x['path']:x for x in a['root_python_scripts']}
        assert scripts['legacy.py']['protected_by']==['skoltech3d','uco3d'] and scripts['helper.py']['dependency_of_frozen_script_hint']
        assert next(x for x in a['output_files'] if x['path']=='outputs/tmp.txt')['protected_by']==['skoltech3d','uco3d']
        (root/'legacy.py').unlink();assert inventory(root)['missing_protected_paths']==['legacy.py']
        try:safe_relative('../outside')
        except ValueError:pass
        else:raise AssertionError('Unsafe path accepted')
    print('INVENTORY SELF TEST OK (release lists, import closure, missing files, path safety)')


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--self-test',action='store_true');a=ap.parse_args()
    self_test()
    if a.self_test:return
    root=a.root.resolve()
    if not (root/'outputs').is_dir() or not (root/'data').is_dir():raise SystemExit('Run from Mechanical3D root (data/ and outputs/ required).')
    print('Scanning file names and sizes; no media decoding or file changes...',flush=True)
    result=inventory(root)
    name='Mechanical3D_cleanup_inventory_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.json'
    p=root/name
    with p.open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps({'status':result['status'],'totals':result['totals'],'releases':result['releases']},indent=2,ensure_ascii=False))
    print('REPORT:',p)
    print('NO FILES MOVED OR DELETED. Upload this JSON for the cleanup plan.')

if __name__=='__main__':main()
