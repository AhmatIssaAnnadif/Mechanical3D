"""Mechanical3D: sampled audit of the Debug extension, using the original V3 rules.

V2: permit only documented optional per-frame path differences in video mode.
No downloads, no data copies, no changes to frozen train/val/test or source scripts.
Run from the project root. Optional extra Bolt is audited, not automatically admitted.
"""
import argparse
import collections
import csv
import gc
import json
import os
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path, PurePosixPath

import preflight_uco3d_debug_extension as pre

ROOT, OUT, DEBUG, TRAIN = pre.ROOT, pre.OUT, pre.DEBUG, pre.TRAIN
DEST = pre.DEST
EXTRA = '1089-32142-55841'
require = pre.require
sha = pre.sha

# Compare the actual geometry/loader fields, not merely annotation IDs.
SEQ_COLS = (
    'sequence_name', 'category', 'super_category', '_video_path', '_video_length',
    '_mask_video_path', '_mask_video_length', '_depth_video_path', '_depth_video_length',
    '_sparse_point_cloud_path', '_sparse_point_cloud_n_points',
    '_segmented_point_cloud_path', '_segmented_point_cloud_n_points',
    '_alignment_R', '_alignment_T', '_alignment_scale',
)
FRAME_COLS = (
    'frame_number', 'frame_timestamp', '_image_path', '_image_size', '_depth_path',
    '_depth_scale_adjustment', '_depth_mask_path', '_mask_path', '_mask_mass',
    '_mask_bounding_box_xywh', '_viewpoint_R', '_viewpoint_T',
    '_viewpoint_focal_length', '_viewpoint_principal_point',
    '_viewpoint_colmap_distortion_coeffs', '_viewpoint_intrinsics_format',
)


def metadata(conn, sid):
    s = conn.execute('SELECT '+','.join(SEQ_COLS)+' FROM sequence_annots WHERE sequence_name=?',
                     (sid,)).fetchall()
    f = conn.execute('SELECT '+','.join(FRAME_COLS)+' FROM frame_annots WHERE sequence_name=? ORDER BY frame_number',
                     (sid,)).fetchall()
    require(len(s)==1, 'Missing or duplicate sequence annotation: '+sid)
    ids=[int(r[0]) for r in f]
    require(ids and len(set(ids))==len(ids), 'Missing or duplicate frame annotation: '+sid)
    return s[0],f


# Only these three unused per-frame file paths may differ in video/HDF5 mode.
# Depth-mask paths, media-container paths and all geometry remain exact checks.
OPTIONAL_FRAME_PATHS = {
    '_image_path': ('images', '.jpg'),
    '_depth_path': ('depths', '.exr'),
    '_mask_path': ('masks', '.png'),
}


def allowed_video_path_difference(col, debug_value, full_value, sid):
    if col not in OPTIONAL_FRAME_PATHS or debug_value is not None or not isinstance(full_value,str):
        return False
    folder, suffix = OPTIONAL_FRAME_PATHS[col]
    p = PurePosixPath(full_value)
    return (not p.is_absolute() and len(p.parts)==3 and p.parts[:2]==(folder,sid)
            and p.suffix.lower()==suffix and p.stem.startswith('frame')
            and p.stem[5:].isdigit() and '\\' not in full_value)


def differences(a,b):
    sa,fa=a; sb,fb=b
    seq=[k for k,x,y in zip(SEQ_COLS,sa,sb) if x!=y]
    ca={int(r[0]):r for r in fa}; cb={int(r[0]):r for r in fb}
    counts=collections.Counter(); allowed=collections.Counter(); unexpected=collections.Counter()
    sid=sa[SEQ_COLS.index('sequence_name')]
    for n in sorted(ca.keys()&cb.keys()):
        for k,x,y in zip(FRAME_COLS,ca[n],cb[n]):
            if x==y:continue
            counts[k]+=1
            if allowed_video_path_difference(k,x,y,sid):allowed[k]+=1
            else:unexpected[k]+=1
    return dict(sequence_fields=seq, frame_field_difference_counts=dict(counts),
                allowed_video_path_difference_counts=dict(allowed),
                unexpected_frame_field_difference_counts=dict(unexpected),
                frame_ids_only_debug=sorted(ca.keys()-cb.keys()),
                frame_ids_only_full=sorted(cb.keys()-ca.keys()))


def match_metadata(d):
    return not any(d[k] for k in ('sequence_fields','unexpected_frame_field_difference_counts',
                                  'frame_ids_only_debug','frame_ids_only_full'))


def exact_metadata(d):
    return not any(d[k] for k in ('sequence_fields','frame_field_difference_counts',
                                  'frame_ids_only_debug','frame_ids_only_full'))


def db_open(path):
    conn=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
    conn.execute('PRAGMA query_only=ON')
    return conn


def stat_signature(path):
    s=path.stat()
    return dict(size=s.st_size,mtime_ns=s.st_mtime_ns)


def atomic_json(path,data):
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False,ensure_ascii=False),encoding='utf-8')
    tmp.replace(path)


def write_csv(path,rows,fields):
    fields=list(dict.fromkeys(list(fields)+[k for r in rows for k in r]))
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    tmp.replace(path)


def frozen():
    for rel,expected in pre.EXPECTED.items():
        require(sha(OUT/rel)==expected,'Frozen artifact changed: '+rel)


def collect(include_extra):
    frozen()
    prior=pre.load(DEST/'preflight.json')
    require(prior['status']=='preflight_only' and prior['ready_for_geometry_audit']==52
            and not prior['blocked'] and prior['frozen_hashes']==pre.EXPECTED,
            'Preflight missing, incomplete or stale')
    a,b=pre.inventory(DEBUG),pre.inventory(TRAIN)
    groups=pre.load(OUT/'uco3d_mvs_split_v1.json')['split']
    ids=[sid for k in ('train','val','test','review') for sid in groups[k]]
    require(len(ids)==len(set(ids))==292,'Frozen split invalid')
    require(len(a)==52 and len(b)==293 and not set(a)&set(b) and set(b)-set(ids)=={EXTRA}
            and set(ids)<=set(b),'Inventory changed; redo preflight')
    require(not set(a)&set(ids),'Debug ID overlap')
    with (DEST/'inventory.csv').open(encoding='utf-8-sig',newline='') as f:
        old={r['sequence_id']:r for r in csv.DictReader(f)}
    require(set(old)==set(a),'Debug IDs differ from preflight')
    for sid,r in a.items():
        require(all(r[k]==old[sid][k] for k in ('category','relative_path','supercategory')),
                'Debug path/category changed: '+sid)
    candidates={sid:dict(r,origin='debug') for sid,r in a.items()}
    if include_extra:
        candidates[EXTRA]=dict(b[EXTRA],origin='extra_training')
    # Test exact duplicates against the frozen original collection and within extension.
    original={sid:b[sid] for sid in ids}
    _, cross=pre.binary_matches(candidates,original)
    _, within=pre.binary_matches(candidates,candidates)
    _, extra_debug=pre.binary_matches(a,{EXTRA:b[EXTRA]})
    # Keep a duplicate of the unselected extra out of the Debug audit as well.
    reasons=collections.defaultdict(list)
    for sid,other in cross:reasons[sid].append('exact_rgb_duplicate_original:'+other)
    for sid,other in within:
        reasons[sid].append('exact_rgb_duplicate_extension:'+other)
    if not include_extra:
        for sid,other in extra_debug:reasons[sid].append('exact_rgb_duplicate_extra:'+other)
    primary={r['category'] for r in original.values()}
    meta_diffs={}; specs={}; blocked=[]
    full_db=TRAIN/'metadata.sqlite'; debug_db=DEBUG/'metadata.sqlite'
    with closing(db_open(full_db)) as full, closing(db_open(debug_db)) as debug:
        for sid,r in sorted(candidates.items()):
            why=list(reasons[sid])
            if r['missing_or_empty']:why.append('missing_or_empty_required_media')
            try:
                s,fr=metadata(full,sid)
                if s[1]!=r['category'] or s[2]!=r['supercategory']:
                    why.append('official_metadata_category_mismatch')
                if r['origin']=='debug':
                    diff=differences(metadata(debug,sid),(s,fr))
                    meta_diffs[sid]=diff
                    if not match_metadata(diff):why.append('metadata_geometry_or_path_values_differ')
                # Explicit loader paths for core media must resolve to the inventory.
                data_root=DEBUG if r['origin']=='debug' else TRAIN
                for col,name in (
                    ('_video_path','rgb_video.mp4'),('_mask_video_path','mask_video.mkv'),
                    ('_depth_video_path','depth_maps.h5'),
                    ('_sparse_point_cloud_path','sparse_point_cloud.ply'),
                    ('_segmented_point_cloud_path','segmented_point_cloud.ply'),
                ):
                    value=s[SEQ_COLS.index(col)]
                    if not isinstance(value,str) or (data_root/Path(value)).resolve()!=(ROOT/r['relative_path']/name).resolve():
                        why.append('official_media_path_mismatch:'+col)
                nums=[int(x[0]) for x in fr]
                specs[sid]=dict(r,super_category=r['supercategory'],numbers=nums,
                                in_primary_categories=r['category'] in primary,
                                metadata_quality={'segmented_points':s[SEQ_COLS.index('_segmented_point_cloud_n_points')]})
            except Exception as e:
                why.append('metadata_error:'+str(e))
            if why:blocked.append(dict(sequence_id=sid,origin=r['origin'],category=r['category'],reasons=sorted(set(why))))
    return candidates,specs,blocked,meta_diffs


def run_one(audit, sample, config_hash, cpdir):
    sid=sample['sequence_id']; nums=sample['numbers']
    fs,ps=audit.sampling(nums)
    root=DEBUG if sample['origin']=='debug' else TRAIN
    old_env=os.environ.get('UCO3D_DATASET_ROOT')
    os.environ['UCO3D_DATASET_ROOT']=str(root)
    rows=[]; pairs=[]; technical=[]
    cache={}; ds=None
    try:
        from uco3d import UCO3DDataset, UCO3DFrameDataBuilder
        with tempfile.TemporaryDirectory(prefix='audit_',dir=cpdir,ignore_cleanup_errors=True) as td:
            subset=Path(td)/'subset.sqlite'
            with closing(sqlite3.connect(subset)) as con:
                con.execute('CREATE TABLE set_lists (frame_number INTEGER, sequence_name TEXT, subset TEXT)')
                con.executemany('INSERT INTO set_lists VALUES (?,?,?)',[(n,sid,'audit') for n in fs])
                con.commit()
            builder=UCO3DFrameDataBuilder(dataset_root=str(root),apply_alignment=True,load_images=True,load_depths=True,
                load_masks=True,load_depth_masks=True,load_point_clouds=False,
                load_segmented_point_clouds=False,load_sparse_point_clouds=False,
                load_gaussian_splats=False,box_crop=False,load_frames_from_videos=True,
                undistort_loaded_blobs=False)
            ds=UCO3DDataset(sqlite_metadata_file=str(TRAIN/'metadata.sqlite'),subset_lists_file=str(subset),
                subsets=['audit'],frame_data_builder=builder,pick_sequences=(sid,))
            require(len(ds)==len(fs),'Unexpected subset length')
            for n in fs:
                r=dict(sequence_id=sid,category=sample['category'],frame=n,loaded=False,ok=False)
                try:
                    frame=ds[(sid,n)]
                    r['loaded']=True
                    r,data=audit.inspect_frame(frame,r)
                    if data is not None:cache[n]=data
                    del frame
                except Exception as e:
                    r['error']=str(e)
                    technical.append(dict(phase='frame',frame=n,error=str(e)))
                rows.append(r)
            for x,y,delta in ps:
                r=dict(sequence_id=sid,category=sample['category'],ref_frame=x,src_frame=y,offset_positions=delta)
                if x not in cache or y not in cache:
                    r['error']='Invalid reference/source frame'
                else:
                    try:r.update(audit.cross_view(cache[x],cache[y]))
                    except Exception as e:
                        r['error']=str(e)
                        technical.append(dict(phase='pair',ref_frame=x,src_frame=y,error=str(e)))
                pairs.append(r)
            del ds,builder
            ds=None
            cache.clear();gc.collect()
    except Exception as e:
        technical.append(dict(phase='dataset',error=str(e)))
    finally:
        ds=None;cache.clear();gc.collect()
        if old_env is None:os.environ.pop('UCO3D_DATASET_ROOT',None)
        else:os.environ['UCO3D_DATASET_ROOT']=old_env
    summary=audit.summarize(sample,nums,rows,pairs)
    return dict(sequence_id=sid,config_sha256=config_hash,frames=rows,pairs=pairs,
                summary=summary,technical_errors=technical)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--include-extra-bolt',action='store_true')
    args=ap.parse_args()
    import audit_uco3d_training as audit
    import filter_uco3d_training as triage
    sys.path.insert(0,str(ROOT/'uco3d'))
    old=pre.load(OUT/'uco3d_mvs_train_index_v1'/'config.json')
    for name,digest in old['sources'].items():
        require(sha(ROOT/name)==digest,'Original pipeline source changed: '+name)
    db_sig=stat_signature(TRAIN/'metadata.sqlite')
    require(db_sig['size']==old['metadata_size'] and db_sig['mtime_ns']==old['metadata_mtime_ns'],
            'Official metadata signature changed; investigate before continuing')
    candidates,specs,blocked,diffs=collect(args.include_extra_bolt)
    run=DEST/('audit_53_v2' if args.include_extra_bolt else 'audit_52_v2')
    cpdir=run/'sequences';cpdir.mkdir(exist_ok=True,parents=True)
    config=dict(frozen_hashes=pre.EXPECTED,preflight_sha256=sha(DEST/'preflight.json'),
                sources={n:sha(ROOT/n) for n in ('audit_uco3d_training.py','filter_uco3d_training.py',
                    'download_uco3d_training.py','preflight_uco3d_debug_extension.py',Path(__file__).name)},
                metadata={'full':db_sig,'debug':stat_signature(DEBUG/'metadata.sqlite')},
                media={sid:{n:stat_signature(ROOT/r['relative_path']/n) for n in pre.REQUIRED
                            if (ROOT/r['relative_path']/n).is_file()} for sid,r in candidates.items()},
                candidate_ids=sorted(candidates),blocked=blocked,
                metadata_differences=diffs,include_extra_bolt=args.include_extra_bolt,
                metadata_policy='v2: only NULL Debug to matching individual image/depth/mask relative path allowed; video/HDF5 mode; all other checked fields exact',
                sampling='original V3 sampling and cross_view; original classify')
    config_path=run/'config.json'
    if config_path.exists():
        require(pre.load(config_path)==config,'Audit configuration changed; preserve old outputs')
    else:atomic_json(config_path,config)
    ch=sha(config_path)
    atomic_json(run/'metadata_comparison.json',dict(debug_checked=len(diffs),
                debug_exact_metadata=sum(exact_metadata(d) for d in diffs.values()),
                debug_video_mode_compatible=sum(match_metadata(d) for d in diffs.values()),
                differences={sid:d for sid,d in diffs.items() if not exact_metadata(d)},blocked=blocked))
    blocked_ids={r['sequence_id'] for r in blocked}
    ready=[s for s in sorted(specs) if s not in blocked_ids]
    print(f'EXTENSION AUDIT: {len(candidates)} candidates; {len(ready)} ready; {len(blocked)} blocked',flush=True)
    frames=[]; pairs=[]; summaries=[]; results=[]; errors=[]
    for i,sid in enumerate(ready,1):
        s=specs[sid]; path=cpdir/(sid+'.json'); cp=None
        if path.exists():
            prior=pre.load(path)
            require(prior['sequence_id']==sid and prior['config_sha256']==ch,'Checkpoint mismatch: '+sid)
            if not prior['technical_errors']:
                fs,ps=audit.sampling(s['numbers'])
                require([r['frame'] for r in prior['frames']]==fs and
                        [(r['ref_frame'],r['src_frame'],r['offset_positions']) for r in prior['pairs']]==ps,
                        'Checkpoint schedule mismatch: '+sid)
                cp=prior
        if cp is None:
            cp=run_one(audit,s,ch,cpdir);atomic_json(path,cp)
        summary=cp['summary'];label,why=triage.classify(summary)
        if cp['technical_errors']:
            label='C';why=sorted(set(why+['technical_error_retry_required']))
            errors.extend(dict(sequence_id=sid,**e) for e in cp['technical_errors'])
        frames.extend(cp['frames']);pairs.extend(cp['pairs']);summaries.append(summary)
        results.append(dict(summary,origin=s['origin'],relative_path=s['relative_path'],
                            in_primary_categories=s['in_primary_categories'],quality_tier=label,
                            review_reasons=';'.join(why)))
        print(f'[{i}/{len(ready)}] {s["category"]}/{sid} '
              f'frames {summary["frames_ok"]}/{summary["sampled_frames"]}; '
              f'pairs>=100 {summary["pairs_support_ge_100"]}/{summary["pairs_planned"]}; '
              f'AbsRel={summary["median_pair_abs_rel"]}; overlap={summary["median_pair_common_valid_fraction"]}; '
              f'tier={label}; technical_errors={len(cp["technical_errors"])}',flush=True)
    frozen()
    for sid,r in candidates.items():
        require(config['media'][sid]=={n:stat_signature(ROOT/r['relative_path']/n) for n in pre.REQUIRED
                if (ROOT/r['relative_path']/n).is_file()},'Media changed during audit: '+sid)
    require(config['metadata']=={'full':stat_signature(TRAIN/'metadata.sqlite'),
            'debug':stat_signature(DEBUG/'metadata.sqlite')},'Metadata changed during audit')
    require(len(results)+len(blocked)==len(candidates),'Missing audit result')
    write_csv(run/'frames.csv',frames,audit.FRAME_FIELDS)
    write_csv(run/'pairs.csv',pairs,audit.PAIR_FIELDS)
    write_csv(run/'sequences.csv',summaries,audit.SEQ_FIELDS)
    write_csv(run/'triage.csv',results,audit.SEQ_FIELDS)
    groups={k:sorted(r['sequence_id'] for r in results if r['quality_tier']==k) for k in 'ABC'}
    report=dict(status='review_required' if blocked or errors else 'complete_provisional_triage',
                candidates=len(candidates),audited=len(results),blocked=blocked,technical_errors=errors,
                frames_tested=len(frames),frames_ok=sum(r['ok'] for r in frames),
                pairs_tested=len(pairs),pairs_support_ge_100=sum(r.get('support_ge_100',False) for r in pairs),
                median_sequence_abs_rel=audit.finite_median([r['median_pair_abs_rel'] for r in summaries]),
                median_sequence_overlap=audit.finite_median([r['median_pair_common_valid_fraction'] for r in summaries]),
                debug_metadata_exact=sum(exact_metadata(d) for d in diffs.values()),
                debug_metadata_video_mode_compatible=sum(match_metadata(d) for d in diffs.values()),
                allowed_path_difference_counts=dict(sum((collections.Counter(d['allowed_video_path_difference_counts']) for d in diffs.values()),collections.Counter())),
                tier_counts={k:len(v) for k,v in groups.items()},sequence_ids=groups,
                primary_category_AB=[r['sequence_id'] for r in results if r['quality_tier'] in 'AB' and r['in_primary_categories']],
                other_category_AB=[r['sequence_id'] for r in results if r['quality_tier'] in 'AB' and not r['in_primary_categories']],
                extra_bolt=next((r for r in results if r['sequence_id']==EXTRA),None),
                config_sha256=ch,triage_csv_sha256=sha(run/'triage.csv'),
                caveats='Original raw sampled V3 triage; no metric ground truth. C is review, not deletion. Only three unused per-frame paths may differ under the documented video/HDF5 rule; all other compared fields are exact. No physical-object deduplication. A/B are candidates only; H2 triplet/range audit and domain relevance review still required. Frozen splits unchanged; no original media modified.')
    atomic_json(run/'report.json',report)
    print(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False))
    print('Reports:',run)
    if errors or blocked:sys.exit(1)


if __name__=='__main__':
    main()
