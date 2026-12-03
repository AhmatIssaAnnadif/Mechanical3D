"""Freeze the audited Skoltech3D external-evaluation release, without decoding
media or changing inputs. Run from Mechanical3D root.
--freeze --hash-media: rehash all 4131 acquired files before publication.
--verify: verify release metadata, dependencies and media sizes (upstream pilot
  verification also reads 81 input files); --verify --hash-media: full rehash.
--self-test: synthetic checks, no project files required.
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
import tempfile

TENSOR_CFG='df6a7757e2452c0850b062a50d02135f5361f52cfb256429e4e838f424be2ea2'
LOADER='be7c1ae2fbb27b775439f12a59e3c541fdc94efb97edfe5dc7b44a4fbd9dc285'
FREEZE='452e53f969260693a9fef953fdc33bf19e187d24e3dd12dcb2d7a1e55af6d5f7'
PLAN='e298d1e587f52714ebcc90ee98a9d5f5bb8501708d38cd7c492e7e882629800b'
FG='b7291b5cbd8a37bdd23becced190d2b3438af38ed5d97268830ff9227077191f'
STATS=dict(samples=2000,valid_pixels=10786449,in_range_pixels=10783345,outside_range_pixels=3104,valid_outside_advisory_foreground=72166,empty_targets=0)
SMOKE=dict(samples=60,valid_pixels=345096,in_range_pixels=345093,outside_range_pixels=3,valid_outside_advisory_foreground=1484,empty_targets=0)
MODALITIES=dict(rgb=2000,poses=20,intrinsics=1,reference_depth=2000,mesh=20,occluded=20,validation_scan=70)

def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def load(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def rel(root,p):
    p=Path(p).resolve();return p.relative_to(root.resolve()).as_posix()

def validate_stats(r):
    require(r['status']=='skoltech3d_full_tensor_audit_complete' and r['config_sha256']==TENSOR_CFG and r['loader_sha256']==LOADER,'Tensor audit identity')
    require(r['stats']==STATS and r['smoke_stats']==SMOKE and r['smoke_reproduced'] is True,'Audit statistics changed')
    require((r['scenes'],r['samples'],r['input_checks'],r['target_checks'],r['batches'])==(20,2000,2000,2000,1000),'Incomplete tensor audit')
    require(r['range_coverage']==STATS['in_range_pixels']/STATS['valid_pixels'],'Range coverage mismatch')
    require(r['outside_advisory_fraction']==STATS['valid_outside_advisory_foreground']/STATS['valid_pixels'],'Advisory coverage mismatch')
    require(all(r[k] is False for k in ('training_performed','metric_calibration_validated','nbv_subset_safe','input_only_reference_media_read')) and r['explicit_evaluation_targets_loaded'] is True,'Evaluation policy mismatch')
    require({k:v['samples'] for k,v in r['by_foreground_mode'].items()}=={'approximate_mask':1300,'roi_only':700},'Foreground counts')
    require(sum(x['outside_range_pixels'] for x in r['per_scene'] if x['scene']!='round_box')==0,'Unexpected outside-range scene')

def check_file(root,name,h):
    p=root/name
    require(rel(root,p)==name and p.is_file() and not p.is_symlink() and sha(p)==h,'File changed: '+name)

def verify_inventory(root,inventory,hash_media):
    # The CRC/SHA full acquisition check is carried out separately with inspect_local.
    for name,m in inventory.items():
        p=root/name
        require(rel(root,p)==name and p.is_file() and not p.is_symlink() and p.stat().st_size==m['bytes'],'Media path/size changed: '+name)
        if hash_media: require(sha(p)==m['sha256'],'Media SHA changed: '+name)

def readme():
    return '''# Mechanical3D — Skoltech3D technical release V1

External evaluation only: 20 scenes, 2,000 reference views, one frozen triplet per view.
Camera: tis_right, ambient@best. Three RGB images, 256 x 192, 32 inverse-depth hypotheses.
Use `skoltech3d_mvs_dataset.InputIndex`, `Skoltech3DDataset`, and the separate
`Skoltech3DReferenceDataset`. Use `model_inputs(batch)` to isolate model inputs.
No training, model selection, threshold tuning or scene exclusion based on these references.

Primary depth evaluation: all finite positive reference targets at the frozen network
resolution; do not censor by advisory foreground or near/far. Count missing predictions
and report coverage separately. Report per-scene and pooled results, and optionally
in-range diagnostics separately. Full-native reconstruction evaluation is a separate task.

1,300 approximate masks and 700 ROI-only views; RGB is not erased by masks.
ROI-only foreground is image support, not true segmentation. 46 manual masks archived.
The 3,104 valid network-resolution depths outside the range (round_box) remain targets.

83,493 feature tracks, not necessarily unique object points. Supplied poses may be
scanner-refined. Mesh/depth/pose agreement is internal, sampled consistency only;
independent metric calibration has not been established. No accuracy claim in mm.
Full-sequence tracks, crop preprocessing and priors are NOT safe for subset-only AI-NBV.
Use a separate subset-only protocol for active view selection.

All acquired media are verified against local acquisition SHA256 and ZIP CRC32 during
freeze; hashes are local integrity baselines, not independently signed publisher hashes.
`--verify` checks recorded dependencies, receipts and media sizes; it does not rehash
all media. `--verify --hash-media` rechecks all acquired bytes. No tensor audit is rerun.
'''

def self_test():
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);p=root/'sample.bin';p.write_bytes(b'abc');h=sha(p)
        check_file(root,'sample.bin',h);inv={'sample.bin':{'bytes':3,'sha256':h}}
        verify_inventory(root,inv,True);p.write_bytes(b'abd');verify_inventory(root,inv,False)
        try:verify_inventory(root,inv,True)
        except RuntimeError:pass
        else:raise RuntimeError('Same-size corruption accepted')
        try:check_file(root,'sample.bin',h)
        except RuntimeError:pass
        else:raise RuntimeError('Changed metadata accepted')
        p.write_bytes(b'longer')
        try:verify_inventory(root,inv,False)
        except RuntimeError:pass
        else:raise RuntimeError('Size corruption accepted')
    print('RELEASE SELF TEST OK (hashes, metadata, size, same-size corruption)',flush=True)

def run(args):
    import audit_skoltech3d_inputs as au
    import build_skoltech3d_sparse_tracks as st
    import skoltech3d_mvs_dataset as ds
    import audit_skoltech3d_mvs_dataset as ta
    root=au.ROOT.resolve();pre=au.PRE;out=pre/'skoltech3d_release_v1';rp=out/'release.json';doc=out/'README.md'
    require(sha(ds.__file__)==LOADER,'Loader changed')
    if args.verify:require(rp.is_file(),'No release: run --freeze --hash-media first')
    if args.freeze:require(not rp.exists(),'Release exists: use --verify')
    require(not args.freeze or args.hash_media,'Freeze requires --hash-media')
    ad=pre/'skoltech3d_tensor_audit_v1';cfg=load(ad/'config.json');rep=load(ad/'report.json')
    require(sha(ad/'config.json')==TENSOR_CFG and sha(ta.__file__)==cfg['runner_sha256'],'Audit config or runner changed');validate_stats(rep)
    # Use the unchanged audit runner's verify mode: receipts and metadata, not tensor decoding.
    ta.run(True)
    paths=set()
    def add(p,expected=None):
        p=Path(p).resolve();name=rel(root,p);require(p.is_file(),'Missing dependency '+name)
        if expected is not None:check_file(root,name,expected)
        paths.add(p)
    lp=pre/'mvs_input_freeze_v1'/'release.json';add(lp,FREEZE);lock=load(lp)
    require(lock['policy']['role']=='external_evaluation_only' and lock['policy']['input_changes_from_reference'] is False,'Frozen role changed')
    for n,h in lock['sources_sha256'].items():add(root/n,h)
    add(ad/'config.json',TENSOR_CFG);add(ad/'report.json')
    for s,h in rep['scene_receipt_sha256'].items():add(ad/'scenes'/f'{s}.json',h)
    require(len(rep['scene_receipt_sha256'])==20,'Tensor checkpoints')
    smoke=pre/'skoltech3d_dataloader_smoke_v1'/'report.json';add(smoke,cfg['smoke_report_sha256'])
    # Explicit audit and sparse/plan dependency closure.
    dp=pre/'reference_depth_audit_v1';gp=pre/'reference_geometry_audit_v1'
    add(dp/'report.json',rep['source_hashes']['depth_report']);add(gp/'report.json',rep['source_hashes']['geometry_report'])
    dr=load(dp/'report.json');gr=load(gp/'report.json');add(dp/'config.json',dr['config_sha256']);add(gp/'config.json',gr['config_sha256'])
    require(dr['depth_maps_verified']==2000 and dr['summary']['valid']==583886818 and dr['summary']['valid_in_range']==583717304 and dr['summary']['crop_coverage']==1.,'Depth audit totals')
    require(gr['ply_files_verified']==110 and gr['sampled_views_passed']==100 and gr['sampled_rays']==gr['rays_hitting_mesh']==409600 and not gr['scenes_with_warnings'],'Geometry audit totals')
    for folder,r in ((dp,dr),(gp,gr)):
        require(len(r['scene_sha256'])==20 and r['inputs_modified'] is False,'Reference receipts')
        for s,h in r['scene_sha256'].items():add(folder/'scenes'/f'{s}.json',h)
    cr=pre/'input_camera_audit_v1';c=load(cr/'report.json')
    for n,h in c['output_sha256'].items():add(cr/n,h)
    sparse=pre/'sparse_tracks_v1';sr=load(sparse/'report.json');add(sparse/'config.json',sr['config_sha256'])
    require(sr['tracks']==83493 and sr['observations']==478144 and sr['views_with_tracks']==2000,'Sparse totals')
    for s,h in sr['scene_receipt_sha256'].items():
        d=sparse/'scenes'/s;add(d/'receipt.json',h);r=st.check_scene(d,s,sr['config_sha256']);require(r==next(x for x in sr['scenes'] if x['scene']==s),'Sparse receipt mismatch')
        for n,x in r['output_sha256'].items():add(d/n,x)
    plan=pre/'mvs_triplets_ranges_v1';pr=load(plan/'report.json');add(plan/'manifest.json',PLAN)
    for s,h in pr['scene_receipt_sha256'].items():
        d=plan/'scenes'/s;add(d/'receipt.json',h);add(d/'triplets.json',load(d/'receipt.json')['triplets_sha256'])
    fg=pre/'foreground_global_release_v1';add(fg/'manifest.json',FG);fm=load(fg/'manifest.json');add(fg/'config.json',fm['config_sha256']);add(fg/'report.json')
    for n,h in load(fg/'config.json')['source_sha256'].items():add(root/n,h)
    for r in fm['rows']:
        if r['mask'] is not None:add(root/r['mask']['path'],r['mask']['sha256'])
        if r['manual_mask_archive'] is not None:
            m=r['manual_mask_archive'];p=root/m['mask_path'];add(p,m['mask_sha256']);add(p.parent/'receipt.json',m['receipt_sha256'])
    for d in fm['decisions']:
        add(fg/'decisions'/d['scene']/f"page_{d['page']}.json",d['receipt_sha256'])
    # Code dependencies used directly by the frozen loader, audits and acquisition.
    for module in (au,st,ds,ta,au.full,au.full.pilot,au.full.inv,au.full.freeze):add(module.__file__)
    for folder in (ad,dp,gp,sparse,plan,fg):
        conf=load(folder/'config.json');runner=conf.get('runner_sha256')
        names={ad:'audit_skoltech3d_mvs_dataset.py',dp:'freeze_audit_skoltech3d_depths.py',gp:'audit_skoltech3d_reference_geometry.py',sparse:'build_skoltech3d_sparse_tracks.py',plan:'prepare_skoltech3d_mvs_triplets.py',fg:'finalize_skoltech3d_foreground.py'}
        if runner:add(root/names[folder],runner)
    for n,h in load(cr/'config.json')['source_sha256'].items():add(root/n,h)
    for n,h in load(au.full.SELECTION/'selection.json')['input_sha256'].items():add(root/n,h)
    add(Path(__file__))
    # Reuse acquisition's own manifest/receipt validation and check every acquired byte.
    _,receipts=au.verify_inputs();core,opt,_,_=au.full.verify_selection();rows=core+opt
    require(Counter(r['modality'] for r in rows)==MODALITIES and len(rows)==4131,'Acquisition modalities')
    inventory={}
    for i,r in enumerate(rows,1):
        p=au.full.target(r);rec=receipts[r['path']];name=rel(root,p)
        require(name==rec['path'] and name not in inventory and p.is_file() and p.stat().st_size==rec['bytes'],'Acquisition receipt mismatch '+name)
        if args.hash_media:require(au.full.pilot.inspect_local(p,r)==rec['sha256'],'Acquisition SHA changed '+name)
        inventory[name]={k:rec[k] for k in ('bytes','sha256','crc32','storage_role','modality')}
        if i%250==0 or i==len(rows):print('MEDIA '+('CRC/SHA VERIFIED' if args.hash_media else 'SIZE VERIFIED'),i,'/4131',flush=True)
    require(Counter(m['storage_role'] for m in inventory.values())=={'inputs':2021,'reference':2110},'Storage role counts')
    # Validate depth/geometry receipts against the acquisition hash baseline.
    for s in rep['scene_receipt_sha256']:
        for r in load(dp/'scenes'/f'{s}.json')['rows']:
            name=f"data/raw/skoltech3d/reference/addons/{s}/proj_depth/stl.clean_rec@tis_right.undist/{r['view']:04d}.png"
            require(inventory[name]['sha256']==r['reference_sha256'],'Depth hash differs from acquisition')
        for r in load(gp/'scenes'/f'{s}.json')['ply_files']:
            require(receipts[r['member']]['sha256']==r['sha256'],'PLY hash differs from acquisition')
    file_hashes={rel(root,p):sha(p) for p in sorted(paths)}
    text=readme().encode('utf-8');doc_hash=hashlib.sha256(text).hexdigest()
    record=dict(status='frozen_skoltech3d_technical_release',role='external_evaluation_only',scenes=20,samples=2000,views_per_triplet=3,image_size=[192,256],depth_hypotheses=32,training_samples=0,checkpoints_verified=20,media_files=4131,media_hashes_verified_at_freeze=4131,media_modalities=MODALITIES,media_inventory=inventory,file_sha256=file_hashes,documentation_sha256=doc_hash,tensor_audit_summary=rep,reference_media_read_at_freeze=True,reference_media_decoded_at_freeze=False,training_performed=False,metric_calibration_validated=False,nbv_subset_safe=False,source_hashes=rep['source_hashes'],caveats='Technical release only; full-sequence preprocessing; supplied poses may be scanner-refined. Hashes local baseline, no independent metric calibration, no external-reference-based tuning.')
    if args.verify:
        require(load(rp)==record and sha(doc)==doc_hash,'Frozen release changed')
    else:
        # Publish release JSON last. An interrupted README write is safe to resume.
        for n,h in file_hashes.items():check_file(root,n,h)
        verify_inventory(root,inventory,False)
        if doc.exists():require(sha(doc)==doc_hash,'Existing README differs')
        else:st.atomic(doc,lambda f:f.write(text))
        require(not rp.exists(),'Release appeared during freeze');st.write(rp,record)
        require(load(rp)==record and sha(doc)==doc_hash,'Release publication mismatch')
    print(json.dumps(dict(status=record['status'],operation='verify' if args.verify else 'freeze',scenes=20,samples=2000,training_samples=0,checkpoints_verified=20,file_hashes=len(file_hashes),media_files=4131,media_hashes_verified_this_run=4131 if args.hash_media else 0,media_sizes_verified=4131,training_performed=False,metric_calibration_validated=False,nbv_subset_safe=False,release_sha256=sha(rp)),indent=2),flush=True)
    print('RELEASE:',rp,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
    for mode in ('freeze','verify','self-test'):g.add_argument('--'+mode,action='store_true')
    p.add_argument('--hash-media',action='store_true');args=p.parse_args();self_test()
    if not args.self_test:run(args)
