"""Record the completed Mechanical3D uCO3D release. No training or decoding.
Run in the project root. --hash-media additionally hashes audited media bytes
(excludes Test depth files). --verify checks an existing release without editing it.
"""
import argparse
import csv
import hashlib
import json
import math
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs'
AUDIT = OUT / 'mechanical_mvs_tensor_audit_v1'
RELEASE = OUT / 'mechanical_mvs_uco3d_release_v1'
CONFIG_SHA = 'b496b070a5d774d412b3f505aeb4b22a7ff5d20b3ea3e19c31e348b7522c0202'
LOADER_SHA = 'a0e1fde8308a6df88052e60b5e3dcd73aff2e9a7e07bdeb7d4e19f774dfcb6cb'
AUDIT_HASHES = {
    'low_coverage.csv': 'bf04518a25f539c1b611af399b113e0bab01add68e0a6f95c29776440fdae002',
    'test_samples.csv': '4b34916cb56492c42b342d89dd287739f011be67087163598b8fddfe88ac97b8',
    'train_samples.csv': 'bb7a80ffa0afe72d25ca99f456c93b57573b063be55490288b0fa6428943b2fc',
    'val_samples.csv': '0251bb211767fc6058bc82ab0c114917ac0897b7da12408d448ec4035ed2f8a7',
}
COUNTS = {'train':3372,'val':449,'test':397}
SEQ_COUNTS = {'train':269,'val':28,'test':28}


def require(ok,msg):
    if not ok: raise RuntimeError(msg)


def sha(p):
    with p.open('rb') as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()


def load(p): return json.loads(p.read_text(encoding='utf-8-sig'))


def sig(p):
    s=p.stat();return dict(size=s.st_size,mtime_ns=s.st_mtime_ns)


def rel(p):return p.relative_to(ROOT).as_posix()


def csv_equivalent(path,rows):
    # Audit CSV is written from checkpoint rows using DictWriter.
    with path.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f); fields=reader.fieldnames; actual=list(reader)
    require(fields and len(fields)==len(set(fields)), 'Bad CSV header: '+str(path))
    require(set(fields)=={k for r in rows for k in r}, 'CSV fields differ: '+str(path))
    expected=[{k:'' if r.get(k) is None else str(r[k]) for k in fields} for r in rows]
    require(actual==expected,'Checkpoint/CSV content mismatch: '+str(path))


def verify_release():
    record=load(RELEASE/'release.json')
    require(record['status']=='frozen_uco3d_technical_release','Invalid release status')
    require(sha(RELEASE/'README.md')==record['documentation_sha256'],'README changed')
    for name,h in record['file_sha256'].items():require(sha(ROOT/name)==h,'Frozen file changed: '+name)
    for name,s in record['media_signatures'].items():require(sig(ROOT/name)==s,'Media stat changed: '+name)
    for name,h in record['media_sha256'].items():require(sha(ROOT/name)==h,'Media bytes changed: '+name)
    print(json.dumps(dict(status='release_verified',files=len(record['file_sha256']),media_signatures=len(record['media_signatures']),media_hashes=len(record['media_sha256'])),indent=2))


def make_readme(report,media_hashed):
    t=report['split_stats']['train'];v=report['split_stats']['val']
    return f'''# Mechanical3D — uCO3D release V1

## Status
Technical preparation and exhaustive tensor audit complete. No network training,
metric accuracy validation, or Test target loading has been performed.

## Frozen training variants
| Variant | Train triplets | Train sequences |
|---|---:|---:|
| Base | 2695 | 218 |
| Extended Primary | 2734 | 221 |
| Extended All | 3372 | 269 |

Validation: 449 triplets / 28 sequences. Test: 397 / 28. Extended All plus
holdouts: 4218 triplets / 325 distinct sequence IDs, 12654 image uses (not unique images).
The Debug extension adds 677 triplets from 51 sequences: 39 primary-category and
638 auxiliary-category triplets. The three training variants are nested, not additive.

## Source locations and interface
- Media: `data/uco3d_training` and `data/uco3d_debug` (no copies).
- Common metadata: `data/uco3d_training/metadata.sqlite`.
- Train manifests: `outputs/uco3d_mvs_train_extended_v1/`.
- Validation: `outputs/uco3d_mvs_eval_index_v1/val/triplets.csv`.
- Test: `outputs/uco3d_mvs_eval_index_v2/test/triplets.csv`.
- Dataset: `mechanical_mvs_dataset_v2.py`; select via `read_indices(variant)`.
- RGB float32 [3,3,192,256], reference first, [0,1]; OpenCV world-to-camera
  convention Xc = R Xw + t. Projection P = K[R|t]. Crop-adjusted intrinsics.
- 32 increasing axial-depth hypotheses uniformly spaced in inverse depth.
- Use `model_inputs(batch)` to separate model inputs from supervision.
- Train: H2 pseudo-depth, valid/in-range masks, confidence in {{0,0.5,1}};
  supervision = confidence * in_range_mask. Val: reference pseudo-depth only;
  report all valid and in-range metrics separately. Test currently input-only.
- Windows: num_workers=0 validated; batch_size=2 used in audit.

## Audit results
| Split | Samples | Sequences | Batches | Valid pixels | In-range pixels |
|---|---:|---:|---:|---:|---:|
| Train | 3372 | 269 | {t['batches']} | {t['valid_pixels']} | {t['in_range_pixels']} |
| Val | 449 | 28 | {v['batches']} | {v['valid_pixels']} | {v['in_range_pixels']} |
| Test | 397 | 28 | 207 | Not loaded | Not loaded |

2204 batches; zero failed sequences, zero empty Train/Val targets, zero Train
samples without supervision. Train global weighted coverage:
{100*t['global_weighted_coverage']:.6f}%; unweighted global valid coverage:
{100*t['pixel_weighted_valid_coverage']:.6f}%. Val global valid coverage:
{100*v['pixel_weighted_valid_coverage']:.6f}%. Counts are cumulative pixel uses.
Train: 3264 triplets >=99% coverage, 62 from 95% to <99%, 46 below 95%.
The low-coverage cases are retained and documented; no target-derived widening.

## Exclusions and limitations
- Original train sequence 32-34309-32422: frame 135 lacks valid object depth.
- Test sequence 89-90898-40705: frames 90, 110, 115 have empty foreground.
- Extra bolt 1089-32142-55841: C; insufficient sampled pair support.
- Debug shopping cart 12-10308-28681: B, zero accepted H2 triplets.
- 20 of 345 on-disk sequences have no accepted triplet (15 C, 5 A/B).
- Mouse 62387-12826-25112: 8 retained samples, median weighted coverage 32.69%.
- H2 is provisional; axial pseudo-depth in scene units is not metric ground truth.
- SfM bounds need aligned full-sequence sparse SfM and silhouettes; silhouette
  membership is not measured visibility. Training view selection uses pseudo-depth;
  holdout selection uses input geometry, but prior triage used pseudo-depth.
- Sequence-ID and exact RGB duplicate checks do not prove physical-object independence.
- Validation/Test are unchanged; reserve Test for final evaluation, not tuning.
- Coverage and nearest-plane errors are not model accuracy or FDM dimensional accuracy.
- This release records audit artifacts and source dependencies; media stat checks
  use size/mtime. Full hashes of the audited media and metadata at release: {media_hashed}.
  Even when enabled, these hashes are a new baseline, not historical content proof.
  Test depth files are deliberately excluded from the media hash list.

## Next work
Independent Skoltech3D preparation and physical mechanical-part acquisition,
metric scale and repeated dimensional measurements. Architecture and training
remain future work. Compare nested train variants at comparable training budgets.

## Verification
Run `python .\\freeze_mechanical_mvs_uco3d.py --verify` from Mechanical3D.
See `release.json` for file hashes, audit provenance and media signatures.
'''


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--verify',action='store_true');ap.add_argument('--hash-media',action='store_true')
    args=ap.parse_args()
    if args.verify:
        require(not args.hash_media,'Use --verify alone for an existing release');verify_release();return
    require(not RELEASE.exists(),'Release already exists; use --verify, do not overwrite')
    require(sha(ROOT/'mechanical_mvs_dataset_v2.py')==LOADER_SHA,'Loader changed')
    require(sha(AUDIT/'config.json')==CONFIG_SHA,'Audit configuration changed')
    config=load(AUDIT/'config.json');report=load(AUDIT/'report.json')
    require(sha(ROOT/'audit_mechanical_mvs_dataset.py')==config['runner_sha256'],'Audit runner changed')
    require(report['status']=='complete_tensor_audit' and report['variant']=='extended_all' and report['config_sha256']==CONFIG_SHA and report['loader_sha256']==LOADER_SHA,'Audit report mismatch')
    require(report['expected_samples']==report['audited_samples']==4218 and report['sequences_expected']==325 and report['total_batches']==2204 and not report['failed_sequences'] and report['test_targets_loaded'] is False and report['training_performed'] is False,'Audit not complete')
    require(report['output_hashes']==AUDIT_HASHES and report['low_coverage_count']==46,'Unexpected audit output')
    for name,h in AUDIT_HASHES.items():require(sha(AUDIT/name)==h,'Audit CSV changed: '+name)
    import mechanical_mvs_dataset_v2 as m
    import audit_mechanical_mvs_dataset as a
    data=m.read_indices('extended_all')  # existing source/manifest checks, no decoding
    require(a.build_config(m,data)==config,'Current media signatures, environment or configuration changed')
    print('MANIFESTS AND AUDIT CONFIG VERIFIED',flush=True)
    paths={Path(__file__).resolve(), ROOT/'mechanical_mvs_dataset_v2.py',ROOT/'audit_mechanical_mvs_dataset.py',AUDIT/'config.json',AUDIT/'report.json'}
    paths.update(AUDIT/name for name in AUDIT_HASHES)
    all_rows={}; all_cps=[]
    for split, items in data.items():
        groups=defaultdict(list)
        for r in items:groups[r['sequence_id']].append(r)
        require(len(items)==COUNTS[split] and len(groups)==SEQ_COUNTS[split],'Unexpected split counts')
        folder=AUDIT/'sequences'/split
        require({p.stem for p in folder.glob('*.json')}==set(groups),'Checkpoint ID set differs: '+split)
        rows=[];batches=0
        for sid,rr in groups.items():
            p=folder/(sid+'.json');cp=load(p)
            require(a.valid_checkpoint(cp,split,sid,rr,CONFIG_SHA),'Failed audit checkpoint: '+sid)
            rows.extend(cp['rows']);batches+=cp['batches'];paths.add(p);all_cps.append(p)
        stats=dict(a.summary(rows),expected_samples=len(items),fully_audited_sequences=len(groups),batches=batches)
        require(stats==report['split_stats'][split],'Checkpoint/report stats differ: '+split)
        csv_equivalent(AUDIT/(split+'_samples.csv'),rows);all_rows[split]=rows
        print(split.upper(),len(rows),'samples;',len(groups),'checkpoints verified',flush=True)
    train=report['split_stats']['train'];val=report['split_stats']['val']
    require(train['zero_supervision_samples']==train['empty_targets']==val['empty_targets']==0,'Empty supervision/targets')
    require((train['valid_pixels'],train['in_range_pixels'],train['confidence_weight_sum'],train['supervision_weight_sum'])==(41694068,41371098,28701364.0,28623031.0),'Train report totals differ')
    require((val['valid_pixels'],val['in_range_pixels'])==(5834872,5806515),'Val report totals differ')
    low=[r for r in all_rows['train'] if r['low_coverage_lt95']]
    require(len(low)==46,'Low-coverage count changed');csv_equivalent(AUDIT/'low_coverage.csv',low)
    # Capture original merge sources and upstream script dependencies already checked by V2.
    merge=m.MANIFEST/'report.json';mr=load(merge);paths.add(merge)
    merge_runner=ROOT/'merge_uco3d_train_extended_v2.py'
    require(sha(merge_runner)==mr['runner_sha256'],'Merge runner changed')
    paths.add(merge_runner)
    paths.update(m.MANIFEST/n for n in m.MANIFEST_HASHES)
    paths.update(OUT/n for n in mr['input_hashes'])
    dc=load(OUT/'uco3d_debug_extension_v1/depth_ranges_v1/config.json')
    paths.update(ROOT/n for n in dc['sources'])
    bc=load(OUT/'uco3d_depth_ranges_train_v1/config.json')
    paths.update(ROOT/n for n in bc['upstream']['sources'])
    paths.update([ROOT/'estimate_uco3d_depth_ranges.py',ROOT/'estimate_uco3d_depth_ranges_all.py',ROOT/'build_uco3d_mvs_eval_index.py',
        OUT/'mechanical_mvs_dataloader_smoke_v2_extended_all.json',OUT/'uco3d_mvs_train_index_v2/provenance.json',
        OUT/'uco3d_mvs_train_index_v2/report_all_train.json',OUT/'uco3d_depth_ranges_train_v1/report_all_train.json',
        OUT/'uco3d_debug_extension_v1/audit_53_v2/report.json',OUT/'uco3d_debug_extension_v1/mvs_index_v1/report.json',
        OUT/'uco3d_debug_extension_v1/depth_ranges_v1/report.json',OUT/'uco3d_mvs_eval_index_v1/val/report.json',
        OUT/'uco3d_mvs_eval_index_v2/test/report.json'])
    # Include audit-used media, and sparse/segmented clouds used in earlier preparation.
    media={name:s for group in config['media'].values() for name,s in group.items()}
    media['data/uco3d_training/metadata.sqlite']=config['metadata']
    media['data/uco3d_debug/metadata.sqlite']=dc['metadata']['debug']
    for group in config['media'].values():
        folder=(ROOT/next(iter(group))).parent
        for n in ('sparse_point_cloud.ply','segmented_point_cloud.ply'):
            p=folder/n;media[rel(p)]=sig(p)
    for name,s in media.items():require(sig(ROOT/name)==s,'Media changed: '+name)
    media_hashes={}
    if args.hash_media:
        for i,name in enumerate(sorted(media),1):
            media_hashes[name]=sha(ROOT/name)
            if i%100==0 or i==len(media):print('MEDIA HASHES',i,'/',len(media),flush=True)
    paths.update(p for p in (ROOT/'uco3d'/'uco3d').rglob('*.py') if p.is_file())
    hashes={rel(p):sha(p) for p in sorted(paths)}
    # Stage both new files; publish only after final consistency checks.
    with tempfile.TemporaryDirectory(prefix='uco3d_release_stage_',dir=OUT) as tmp:
        stage=Path(tmp)/RELEASE.name;stage.mkdir()
        (stage/'README.md').write_text(make_readme(report,args.hash_media),encoding='utf-8')
        record=dict(status='frozen_uco3d_technical_release',created_utc=datetime.now(timezone.utc).isoformat(),
                    variants=mr['variants'],audit_summary=report,checkpoints_verified=len(all_cps),
                    documentation_sha256=sha(stage/'README.md'),file_sha256=hashes,
                    media_signatures=media,media_sha256=media_hashes,
                    caveats='No image/depth decoding, no Test depth access, no training. Media size/mtime not content identity; optional SHA256 records current bytes only. No independent metric accuracy or physical-object deduplication.')
        (stage/'release.json').write_text(json.dumps(record,indent=2,allow_nan=False),encoding='utf-8')
        for name,h in hashes.items():require(sha(ROOT/name)==h,'File changed during freeze: '+name)
        for name,s in media.items():require(sig(ROOT/name)==s,'Media changed during freeze: '+name)
        require(not RELEASE.exists(),'Release destination appeared');stage.rename(RELEASE)
    print(json.dumps(dict(status=record['status'],samples=4218,sequences=325,checkpoints_verified=len(all_cps),file_hashes=len(hashes),media_signatures=len(media),media_hashes=len(media_hashes),test_targets_loaded=False,training_performed=False),indent=2))
    print('RELEASE:',RELEASE)

if __name__=='__main__':main()
