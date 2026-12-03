"""Mechanical3D: freeze three training manifests, without loading target or video data.
Run beside previous project scripts. Does not alter any original artifact.
"""
import argparse
import csv
import hashlib
import json
import math
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs'
EXT = OUT / 'uco3d_debug_extension_v1'
DEST = OUT / 'uco3d_mvs_train_extended_v1'
BASE_IDX = 'uco3d_mvs_train_index_v2/triplets_all_train.csv'
BASE_RNG = 'uco3d_depth_ranges_train_v1/ranges_all_train.csv'
DBG_IDX = 'uco3d_debug_extension_v1/mvs_index_v1/triplets.csv'
DBG_RNG = 'uco3d_debug_extension_v1/depth_ranges_v1/ranges.csv'
VAL = 'uco3d_mvs_eval_index_v1/val/triplets.csv'
TEST = 'uco3d_mvs_eval_index_v2/test/triplets.csv'
SPLIT = 'uco3d_mvs_split_v1.json'
HASHES = {
    SPLIT:'a93bf214c10de1e4005ebc2022d1178287ddc23f9c2d69d96b978adf9771acce',
    BASE_IDX:'c7080f316dd4581fa120c3844c8a2bf74ef18a08f6b64807e2f259e8547054f5',
    BASE_RNG:'c581faf5065e2a5a69d712beb23eb8ba8596b1170021a3235ffd18a9219bcd85',
    VAL:'df9900fdbb588589634728523e83ecef3b5999dddfa9ff49ef84bbe8779850ae',
    TEST:'f2f45f58201c9532400908e6d280c10fcd636aa3c8f9764cbd9700852bb04f0c',
    DBG_IDX:'5e63514e5306cdc622d41e46a6342d9d0abf1ae4c0cedac4fe8bd2816a739f98',
    DBG_RNG:'25e8f0d88a0b46ff3f3a4cca0f337165575ef5f3eac2c088acb67d3a847322f3',
    'uco3d_debug_extension_v1/mvs_index_v1/config.json':'73244ef142ac653e145c664edc674fded44ad4968294706f284b37e08e99355f',
    'uco3d_debug_extension_v1/depth_ranges_v1/config.json':'c00ff6029e09ad213218700c06b41911a369060add95f4d4b71e9b74fe216c56',
    'uco3d_debug_extension_v1/audit_53_v2/triage.csv':'71519b857fe4331da4f0f08ceb251261e817babbe429ce2e9ea7d0c6eedce138',
    'uco3d_debug_extension_v1/audit_53_v2/config.json':'aefe2253746db723714405c29fefb2e69d7dca998c0b5724adeb8abe700230ff',
    'uco3d_depth_ranges_train_v1/config.json':'d163a68925416d0045e509131fd63676745e30a5e3078d975af246c8116c15fc',
    'uco3d_mvs_eval_index_v1/config.json':'6d75424445e9fd4f0f3da04956b1d0e4568254d0c092025e4d5d7b0019ed686b',
}
PRIMARY = {'156-6699-92799','20-38390-68010','4-91751-93241'}
MEDIA = ('rgb_video.mp4','mask_video.mkv','depth_maps.h5','segmented_point_cloud.ply','sparse_point_cloud.ply')
NUMS = ('ref_frame','src1','src2')


def require(ok,msg):
    if not ok: raise ValueError(msg)


def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def load(p): return json.loads(p.read_text(encoding='utf-8-sig'))


def csvrows(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))


def key(r): return (r['sequence_id'],*(int(r[n]) for n in NUMS))


def unique(rows):
    d={key(r):r for r in rows}
    require(len(d)==len(rows),'Duplicate triplet identity')
    require(len({k[:2] for k in d})==len(rows),'Duplicate reference anchor')
    return d


def inventory(root):
    d={}
    for p in sorted(root.glob('*/*/*')):
        if not p.is_dir() or not all(x.isdigit() for x in p.name.split('-')) or len(p.name.split('-'))!=3: continue
        require(p.name not in d,'Duplicate directory ID: '+p.name)
        d[p.name]=p
    return d


def join(index,ranges,origin,dirs,allowed,tiers):
    lookup=unique(ranges); mapping=unique(index)
    require(set(lookup)==set(mapping),'Index/range identities differ: '+origin)
    result=[]
    for i in index:
        k=key(i); r=lookup[k]; sid=k[0]
        require(sid in allowed and sid in dirs and i['split']=='train' and len(set(k[1:]))==3,'Invalid training membership/views: '+str(k))
        require(i['tier']==tiers[sid] and i['tier'] in ('A','B'),'Invalid tier: '+sid)
        for field in ('category','tier','split'):
            require(i[field]==r[field], 'Index/range metadata mismatch: '+str(k))
        require(i['category']==dirs[sid].parent.name,'Category/directory mismatch: '+sid)
        path=dirs[sid].relative_to(ROOT).as_posix()
        domain='base_mechanical' if origin=='base' else ('primary_category' if sid in PRIMARY else 'auxiliary_category')
        if origin=='debug':
            for field,val in [('origin','debug'),('domain_group',domain),('relative_path',path)]:
                require(i[field]==r[field]==val,'Debug provenance mismatch: '+str(k))
        require(r['range_ok'].lower()=='true' and r['range_mode']=='multiview_silhouette','Unavailable/unexpected range: '+str(k))
        lo,hi,cov,valid=map(float,(r['depth_min'],r['depth_max'],r['weighted_coverage'],r['valid_coverage']))
        require(all(map(math.isfinite,(lo,hi,cov,valid))) and 0<lo<hi and 0<cov<=1 and 0<=valid<=1,'Invalid bounds/coverage: '+str(k))
        require(int(i['confidence_pixels'])==int(r['confidence_pixels'])>0,'Confidence count mismatch: '+str(k))
        require(0<=int(i['both_sources_pixels'])<=int(i['confidence_pixels']),'Invalid confidence counts')
        require(not(sid=='32-34309-32422' and 135 in k[1:]),'Excluded Train frame present')
        row=dict(i)
        for field,value in r.items():
            if field not in row: row[field]=value
            elif field not in ('confidence_pixels',*NUMS): require(row[field]==value,'Conflicting shared field: '+field+' '+str(k))
        row.update(origin=origin,domain_group=domain,relative_path=path,media_root='data/uco3d_training' if origin=='base' else 'data/uco3d_debug',sampling='inverse_depth',planes=32,low_coverage_lt95=str(cov<.95))
        result.append(row)
    for sid in {r['sequence_id'] for r in result}:
        for name in MEDIA:
            p=dirs[sid]/name
            require(p.is_file() and p.stat().st_size>0,'Missing/empty media: '+str(p))
    return result


def stats(rows):
    c=[float(r['weighted_coverage']) for r in rows]
    return dict(triplets=len(rows),sequences=len({r['sequence_id'] for r in rows}),by_tier=dict(Counter(r['tier'] for r in rows)),by_domain=dict(Counter(r['domain_group'] for r in rows)),coverage_ge99=sum(x>=.99 for x in c),coverage_ge95=sum(x>=.95 for x in c),coverage_lt95=sum(x<.95 for x in c))


def write_csv(p,rows,fields=None):
    fields=fields or list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def verify_hashes():
    for name, h in HASHES.items():
        path = OUT / name
        if name == 'uco3d_depth_ranges_train_v1/config.json':
            config = load(path)
            actual = hashlib.sha256(
                json.dumps(config, sort_keys=True, separators=(',', ':')).encode()
            ).hexdigest()
        else:
            actual = sha(path)
        require(actual == h, 'Frozen artifact changed: ' + name)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.parse_args()
    verify_hashes()
    split=load(OUT/SPLIT); groups=split['split']; tiers=split['tiers']
    flat=[s for g in groups.values() for s in g]
    require(len(flat)==len(set(flat))==292 and {k:len(v) for k,v in groups.items()}==dict(train=222,val=28,test=28,review=14),'Unexpected split')
    audit=load(EXT/'audit_53_v2/report.json'); dr=load(EXT/'depth_ranges_v1/report.json'); di=load(EXT/'mvs_index_v1/report.json')
    require(audit['status']=='complete_provisional_triage' and not audit['blocked'] and not audit['technical_errors'] and audit['tier_counts']=={'A':44,'B':8,'C':1},'Debug audit incomplete')
    dt={s:k for k in 'ABC' for s in audit['sequence_ids'][k]}; debug_ids=set(audit['sequence_ids']['A']+audit['sequence_ids']['B'])
    require(len(dt)==53 and debug_ids==set(split['debug_ids']) and len(debug_ids)==52 and not debug_ids.intersection(flat),'Debug membership mismatch')
    require(di['status']=='complete_candidate_index' and di['accepted_triplets']==677 and not di['errors'] and not di['failed_sequences'] and di['triplets_sha256']==HASHES[DBG_IDX],'Debug index report incomplete')
    require(dr['status']=='complete_candidate_ranges' and dr['triplets']==dr['ranges_available']==dr['evaluated']==677 and not dr['errors'] and not dr['unavailable'] and not dr['zero_covered_confidence'] and dr['sampling']=='inverse_depth' and dr['index_sha256']==HASHES[DBG_IDX] and dr['ranges_csv_sha256']==HASHES[DBG_RNG],'Debug range report incomplete')
    br=load((OUT/BASE_RNG).parent/'report_all_train.json')
    require(br['status']=='complete' and br['triplets']==br['ranges_available']==br['evaluated']==2695 and not br['errors'] and br['sampling']=='inverse_depth' and br['index_sha256']==HASHES[BASE_IDX] and br['ranges_csv_sha256']==HASHES[BASE_RNG],'Base range report incomplete')
    require(br['thresholds']==dr['thresholds'],'Different range thresholds')
    bdirs=inventory(ROOT/'data/uco3d_training'); ddirs=inventory(ROOT/'data/uco3d_debug')
    require(set(ddirs)==debug_ids and not set(ddirs).intersection(bdirs) and set(bdirs)==set(flat)|{'1089-32142-55841'},'Disk inventory changed')
    # Confirm current file signatures against the range configuration for Debug.
    cfg=load(EXT/'depth_ranges_v1/config.json')
    # The upstream audit stat_signature function defines the exact recorded format.
    import audit_uco3d_debug_extension_v2 as upstream
    require(cfg['metadata']=={'full':upstream.stat_signature(ROOT/'data/uco3d_training/metadata.sqlite'),'debug':upstream.stat_signature(ROOT/'data/uco3d_debug/metadata.sqlite')},'Metadata changed')
    for sid,expected in cfg['media'].items():
        p=(ddirs if sid in ddirs else bdirs)[sid]
        require(expected=={n:upstream.stat_signature(p/n) for n in MEDIA},'Media changed: '+sid)
    for name,expected in cfg['sources'].items():require(sha(ROOT/name)==expected,'Upstream code changed: '+name)
    base=join(csvrows(OUT/BASE_IDX),csvrows(OUT/BASE_RNG),'base',bdirs,set(groups['train']),tiers)
    debug=join(csvrows(OUT/DBG_IDX),csvrows(OUT/DBG_RNG),'debug',ddirs,debug_ids,dt)
    require(len(base)==2695 and len(debug)==677,'Unexpected triplet count')
    require(len({r['sequence_id'] for r in base})==218 and len({r['sequence_id'] for r in debug})==51,'Unexpected sequence counts')
    require(debug_ids-{r['sequence_id'] for r in debug}=={'12-10308-28681'},'Unexpected empty Debug sequence')
    for path,label,count in [(VAL,'val',449),(TEST,'test',397)]:
        rows=csvrows(OUT/path); unique(rows)
        require(len(rows)==count and {r['sequence_id'] for r in rows}==set(groups[label]) and all(r['split']==label for r in rows),'Holdout index mismatch')
    primary=[r for r in debug if r['domain_group']=='primary_category']; all_rows=base+debug
    unique(all_rows)
    require(len(primary)==39 and len(all_rows)==3372,'Unexpected domain count')
    require(stats(base)['coverage_lt95']==30 and stats(debug)['coverage_lt95']==16 and stats(debug)['coverage_ge99']==652 and stats(primary)['coverage_ge99']==39,'Coverage totals differ from audit')
    low=[r for r in all_rows if float(r['weighted_coverage'])<.95]
    mouse=[r for r in debug if r['sequence_id']=='62387-12826-25112']
    require(len(mouse)==8,'Mouse count mismatch')
    from statistics import median
    variants={'base':base,'extended_primary':base+primary,'extended_all':all_rows}
    require(not DEST.exists(),'Destination already exists; preserve published manifest and inspect report')
    # Stage on same filesystem and publish only after all checks pass.
    with tempfile.TemporaryDirectory(prefix='train_extended_stage_',dir=OUT) as td:
        stage=Path(td)/DEST.name;stage.mkdir()
        fields=list(dict.fromkeys(k for r in all_rows for k in r))
        for name,rows in variants.items():write_csv(stage/(name+'.csv'),rows,fields)
        write_csv(stage/'low_coverage.csv',low,fields)
        report=dict(status='complete_frozen_training_manifests',variants={k:stats(v) for k,v in variants.items()},debug=stats(debug),validation_triplets=449,test_triplets=397,
            all_triplets_extended=4218,low_coverage_retained=len(low),mouse=dict(sequence_id='62387-12826-25112',triplets=len(mouse),median_weighted_coverage=median(float(r['weighted_coverage']) for r in mouse)),
            zero_triplet_debug=['12-10308-28681'],review_extra=['1089-32142-55841'],input_hashes=HASHES,
            input_hash_modes={
                name: ('canonical_json' if name == 'uco3d_depth_ranges_train_v1/config.json' else 'raw_file')
                for name in HASHES
            },
            base_range_config_file_sha256=sha(OUT/'uco3d_depth_ranges_train_v1/config.json'),
            output_hashes={p.name:sha(p) for p in stage.glob('*.csv')},runner_sha256=sha(Path(__file__)),
            caveats='Manifest freeze only; no tensor or model validation. Low coverage kept exactly as in base policy; use confidence times in-range mask. No target-derived bounds. H2 and pseudo-depth provisional. ID separation and prior exact RGB duplicate checks do not prove physical-object deduplication. No holdout targets loaded. No media copied. Base and holdouts unchanged.')
        (stage/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
        verify_hashes();stage.rename(DEST)
    print(json.dumps(report,indent=2,allow_nan=False));print('MANIFESTS:',DEST)

if __name__=='__main__':main()
