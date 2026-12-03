"""Prepare a clean Mechanical3D development workspace without changing V1 data.
Run from Mechanical3D root. --preview is read-only; --apply creates only new
workspace files and adds a backed-up Git ignore block; --clean-cache deletes
only unprotected root Python bytecode. No raw data moves or deletions.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

# Prevent this maintenance command from regenerating local bytecode caches.
sys.dont_write_bytecode = True
RELEASES = {'uco3d': '8d70fba1a7c45fd4ee60d1a5412c715e7e6004f6d5228b89905df3c0e0c8036e',
            'skoltech3d': 'f8fe50aa2de99b264094f22301637f6222f13df072874a7231692899e45dfd36'}
MARKER = b'# BEGIN Mechanical3D workspace policy v1'
GIT_BLOCK = b'''# BEGIN Mechanical3D workspace policy v1
# Local data, experiment outputs, model weights and archived research.
/data/
/outputs/
/archive/
/models/
/uco3d/
/research/
/.venv/
/venv/
__pycache__/
*.py[cod]
.pytest_cache/
.mypy_cache/
.ruff_cache/
*.egg-info/
.env
.env.*
!.env.example
/Mechanical3D_cleanup_inventory_*.json
# END Mechanical3D workspace policy v1
'''
FILES = {
 'pyproject.toml': '''[build-system]
requires = ["setuptools>=61"]
build-backend = "setuptools.build_meta"

[project]
name = "mechanical3d"
version = "0.1.0"
description = "Experimental mechanical-part multi-view reconstruction research"
requires-python = ">=3.11"
# Runtime dependencies will be declared when implemented and tested.

[tool.setuptools.packages.find]
where = ["src"]
include = ["mechanical3d*"]
''',
 'src/mechanical3d/__init__.py': '''"""Mechanical3D research package; model implementation not yet started."""\n__version__ = "0.1.0"\n''',
 'src/mechanical3d/geometry/__init__.py': '"""Camera geometry and differentiable projection primitives."""\n',
 'tests/test_workspace.py': '''"""A packaging smoke test, not a neural-network accuracy test."""
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

class WorkspaceTest(unittest.TestCase):
    def test_package_import(self):
        import mechanical3d
        import mechanical3d.geometry
        self.assertEqual(mechanical3d.__version__, "0.1.0")

if __name__ == "__main__":
    unittest.main()
''',
 'configs/README.md': '''# Experiment configurations

New training and evaluation configurations belong here. Keep parameters separate from code.
Initial planned settings: 3 views, 256 x 192 RGB, 32 inverse-depth hypotheses.
These are design choices, not validated final hyperparameters. Do not change frozen V1 manifests.
''',
 'scripts/README.md': '''# Command-line entry points

New maintenance, training and evaluation entry points belong here. Reusable implementation belongs in `src/mechanical3d/`.
Historical V1 root scripts must remain in their original locations for release verification.
Run commands from the Mechanical3D project root using its existing virtual environment.
''',
 'documentation/ARCHITECTURE.md': '''# Mechanical3D workspace architecture

## Frozen research layer (Aşama 1)

The historical root Python scripts, `uco3d/`, `research/`, `data/` and `outputs/` retain their original paths. The two releases contain path-bound provenance and hashes. Do not relocate or edit their dependencies in place.

- uCO3D: 3,372 train, 449 validation, 397 test triplets; approximate pseudo-depth supervision.
- Skoltech3D: 2,000 external evaluation triplets, no training or hyperparameter selection.
- Archive: `archive/asama1_20261203/` contains the 1,638 previously moved files and restoration journal.
- Keep the existing `README.md`, release manifests, annotations and acquisition receipts.
- Keep all test depth maps even though they are deliberately excluded from the uCO3D V1 media hash list.

## New software layer (Aşama 2 onward)

`src/mechanical3d/` is the importable package. Add modules only when implemented:

| Module | Responsibility |
|---|---|
| geometry | Camera transforms, plane sweep, fusion |
| data | Adapters around frozen datasets; future capture pipeline |
| models | Shared CNN, cost volume, regularizer, depth decoder |
| training | Losses, optimizer, training and checkpoint logic |
| evaluation | Depth and 3D metrics, baselines |
| measurement | Metric scale and geometric dimension extraction |
| error_prediction | Dimension error estimation |
| nbv | Candidate ranking, subset-safe active acquisition |

`configs/`: experiment parameters. `scripts/`: entry points. `tests/`: automated tests.
`models/`: local trained weights, not model source code. `experiments/`: protocols and summaries.
`outputs/`: local generated results; new runs should use separate run directories, never overwrite V1.

## Design rules

- Model inputs and targets remain separate. Test and external reference data are not training inputs.
- Every new geometry operation needs synthetic tests for pixel conventions and projection, followed by real-data checks.
- Document random seeds, environment, release hashes, configurations, runtime and peak memory.
- Do not claim metric accuracy or industrial readiness before independent physical measurement.
- NBV needs subset-only poses, tracks and depth bounds; the current full-sequence preprocessing is not NBV-safe.
- Preserve existing releases; a future relocation requires an explicitly migrated, separately verified release, not a silent edit.

## Working with the package

From the root in PowerShell:

```powershell
python -B -m unittest discover -s tests -p test_workspace.py
$env:PYTHONPATH = "$PWD\\src"
python -B -c "import mechanical3d; print(mechanical3d.__version__)"
```

No model training or package installation is performed by the workspace preparation script.
''',
 'documentation/GIT_POLICY.md': '''# Local Git and research data policy

The workspace initializer does not initialize Git, commit, push, or modify the Git index.
The ignore block prevents newly untracked local data, outputs, model weights, external source trees and archival files from being added accidentally. It does not untrack files already in Git.

Review `git status --short`, `git ls-files`, existing remotes, and the effective ignore rules before any commit. Do not use `git add .` without reviewing the resulting changes. Track new code, small configurations, tests and appropriate documentation selectively.

Keep release manifests, external repository revisions, license information, and independent backups outside any public upload workflow. Review university/project intellectual-property obligations and dataset/dependency licenses before commercial use or sharing.

The initializer preserves the existing root README. The original `.gitignore` bytes are backed up under `archive/workspace_setup_v1/gitignore.before` if a managed block is appended.
''',
}
OLD_EMPTY = ('src/data','src/evaluation','src/geometry','src/models','src/utils')


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def is_candidate(name):
    # No depth_maps.h5, RGB video, sparse/segmented cloud, or extracted metadata.
    return name == 'data/uco3d_training/metadata.zip' or (
        name.startswith('data/uco3d_debug/') and
        ('/gaussian_splats/' in name or name.endswith('/point_cloud.ply')))


def workspace_plan(root, path, protected):
    create, existing = [], []
    for name, content in FILES.items():
        p = path(root, name)
        require(name not in protected, 'Protected workspace destination: '+name)
        if p.exists():
            require(p.is_file(), 'Destination is not a file: '+name)
            # Existing user files are never overwritten. Incompatible package setup
            # should be reviewed rather than merged automatically.
            require(p.read_bytes() == content.encode('utf-8'), 'Existing different file; review manually: '+name)
            existing.append(name)
        else:
            create.append(name)
    g = path(root, '.gitignore')
    require('.gitignore' not in protected, 'Protected gitignore')
    prior = g.read_bytes() if g.exists() else b''
    if MARKER in prior:
        require(GIT_BLOCK in prior, 'Managed Git block changed; review manually')
        add_git = False
    else:
        require(b'# END Mechanical3D workspace policy v1' not in prior, 'Incomplete Git block')
        backup = path(root, 'archive/workspace_setup_v1/gitignore.before')
        require(not backup.exists() or backup.read_bytes() == prior, 'Gitignore backup differs; review manually')
        add_git = True
    empty = []
    for name in OLD_EMPTY:
        p = path(root, name)
        if p.is_dir() and not any(p.iterdir()):
            empty.append(name)
    return dict(create=create, existing=existing, append_gitignore=add_git, old_empty_directories=empty), prior


def apply_workspace(root, path, plan, prior):
    # Exclusive creation protects against accidental overwriting.
    for name in plan['create']:
        p = path(root, name)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open('xb') as f:
            f.write(FILES[name].encode('utf-8'))
    if plan['append_gitignore']:
        g = path(root, '.gitignore')
        require((g.read_bytes() if g.exists() else b'') == prior, 'Gitignore changed during setup')
        backup = path(root, 'archive/workspace_setup_v1/gitignore.before')
        backup.parent.mkdir(parents=True, exist_ok=True)
        if not backup.exists():
            with backup.open('xb') as f:
                f.write(prior)
        with g.open('ab') as f:
            f.write((b'\n' if prior and not prior.endswith(b'\n') else b'') + b'\n' + GIT_BLOCK)
    removed = []
    for name in plan['old_empty_directories']:
        p = path(root, name)
        if p.is_dir() and not any(p.iterdir()):
            p.rmdir()
            removed.append(name)
    return removed


def self_test():
    # Use the same path helper in integration; isolated local helper for tests.
    def local_path(root, name):
        return root/name
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root/'src/data').mkdir(parents=True)
        (root/'src/models').mkdir()
        (root/'src/models/keep.txt').write_text('keep')
        (root/'.gitignore').write_bytes(b'old-rule')
        p, old = workspace_plan(root, local_path, set())
        require(len(p['create']) == len(FILES) and p['old_empty_directories'] == ['src/data'], 'Plan')
        require(apply_workspace(root, local_path, p, old) == ['src/data'], 'Apply')
        require((root/'.gitignore').read_bytes().startswith(b'old-rule\n') and (root/'archive/workspace_setup_v1/gitignore.before').read_bytes() == b'old-rule', 'Git backup')
        p, old = workspace_plan(root, local_path, set())
        require(not p['create'] and not p['append_gitignore'] and not p['old_empty_directories'], 'Idempotence')
        require((root/'src/models/keep.txt').read_text() == 'keep', 'Nonempty folder preserved')
        try:
            workspace_plan(root, local_path, {'pyproject.toml'})
        except RuntimeError:
            pass
        else:
            raise AssertionError('Protected path accepted')
        (root/'pyproject.toml').write_text('custom')
        try:
            workspace_plan(root, local_path, set())
        except RuntimeError:
            pass
        else:
            raise AssertionError('Existing different file accepted')
    require(is_candidate('data/uco3d_training/metadata.zip') and is_candidate('data/uco3d_debug/a/gaussian_splats/meta.json') and not is_candidate('data/uco3d_training/a/depth_maps.h5') and not is_candidate('data/uco3d_debug/a/sparse_point_cloud.ply'), 'Candidate scope')
    print('WORKSPACE SELF TEST OK (exclusive creation, Git backup, idempotence, protection, nonempty folders, media scope)', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group(required=True)
    for flag in ('preview','apply','clean-cache','self-test'):
        group.add_argument('--'+flag, action='store_true')
    a = ap.parse_args()
    self_test()
    if a.self_test:
        return
    root = Path.cwd().resolve()
    require((root/'outputs').is_dir() and (root/'data').is_dir(), 'Run from Mechanical3D root')
    sys.path.insert(0, str(root))
    import reorganize_mechanical3d_v1 as v1
    import inventory_mechanical3d_cleanup as inv
    path = v1.path
    owners, releases, _ = inv.protected_paths(root)
    require({k:r.get('sha256') for k,r in releases.items()} == RELEASES, 'Release identity changed')
    plan = v1.load_plan(root)
    j = read(path(root, v1.ARCHIVE+'/journal.json'))
    require(j['status']=='archived_and_verified' and j['plan_sha256']==v1.PLAN_SHA and len(j['records'])==1638, 'Stage 1 not complete')
    for rec, original in zip(j['records'], plan['moves']):
        require(all(rec[k]==v for k,v in original.items()), 'Archive journal mismatch')
        src = path(root, rec['path']); dst = path(root, v1.ARCHIVE+'/files/'+rec['path'])
        require(not src.exists() and v1.same(dst,rec), 'Archive file missing/modified: '+rec['path'])
    if a.clean_cache:
        # Only the root cache, never vendor folders or the virtual environment.
        cache = path(root, '__pycache__')
        entries = []
        if cache.is_dir():
            for p in sorted(cache.glob('*.pyc')):
                n = p.relative_to(root).as_posix()
                p = path(root, n)
                require(n not in owners and p.is_file(), 'Unsafe cache entry: '+n)
                entries.append((p,p.stat().st_size))
        for p,_ in entries:
            p.unlink()
        if cache.is_dir() and not any(cache.iterdir()):
            cache.rmdir()
        print(json.dumps(dict(status='root_cache_cleaned',deleted_bytecode=len(entries),deleted_bytes=sum(n for _,n in entries),raw_data_deleted=0),indent=2))
        return
    wp, prior = workspace_plan(root, path, owners)
    entries, _, _, errors = inv.scan(root)
    require(not errors,'Inventory scan errors')
    candidates = [(n,b) for n,b in entries if n not in owners and is_candidate(n)]
    summary = dict(status='workspace_preview_ok',**wp,archive_files_verified=1638,
                   external_backup_candidates=len(candidates),external_backup_candidate_bytes=sum(b for _,b in candidates),
                   raw_data_moves=0,permanent_deletions=0,release_hashes=RELEASES)
    if not a.apply:
        print(json.dumps(summary,indent=2)); print('NO PROJECT FILES CHANGED'); return
    v1.verify_releases(root)
    require(workspace_plan(root,path,owners)==(wp,prior),'Workspace changed during checks')
    removed = apply_workspace(root,path,wp,prior)
    subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','tests','-p','test_workspace.py'],cwd=root,check=True)
    v1.verify_releases(root)
    v1.smoke(root)
    summary.update(status='workspace_ready',created_files=len(wp['create']),removed_empty_directories=removed,release_checks_passed=True,loader_checks_passed=True,package_test_passed=True)
    print(json.dumps(summary,indent=2))

if __name__ == '__main__':
    main()
