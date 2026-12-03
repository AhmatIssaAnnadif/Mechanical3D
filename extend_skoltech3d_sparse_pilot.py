"""Extend the frozen RGB/known-pose sparse pilot to all 20 scenes, 20 views each.
No scanner media, pose estimation, foreground filtering or training.
Reuses original sparse implementation without modifying previous outputs.
"""
import argparse
import csv
import json
import shutil
import tempfile
from pathlib import Path
import cv2
import numpy as np
import pilot_skoltech3d_sparse as sp

ROOT, PRE = sp.ROOT, sp.PRE
OUT = PRE / 'sparse_pilot_20scenes_v1'
require, sha, load = sp.require, sp.sha, sp.load
FIELDS = ['scene','view_a','view_b','mutual_matches','epipolar_inliers','triangulated',
          'median_reprojection_px','median_parallax_deg']

def check_arrays(path, summary, rows):
    n = int(summary['pairwise_points'])
    with np.load(path, allow_pickle=False) as z:
        shapes = {'points_world':(n,3),'view_ids':(n,2),'pixels_working':(n,2,2),
                  'reprojection_max_px':(n,), 'parallax_deg':(n,), 'sampson_px':(n,), 'K_working':(3,3)}
        require(set(z.files)==set(shapes),'Unexpected NPZ fields')
        for k,shape in shapes.items():
            a=z[k]; require(a.shape==shape and np.isfinite(a).all(),'Invalid array: '+k)
        ids=z['view_ids']; uv=z['pixels_working']
        require(np.issubdtype(ids.dtype,np.integer) and np.isin(ids,sp.VIEWS).all() and (ids[:,0]<ids[:,1]).all(),'Invalid view IDs')
        require((uv>=0).all() and (uv[...,0]<sp.W).all() and (uv[...,1]<sp.H).all(),'Invalid pixels')
        require((z['reprojection_max_px']<=sp.REPROJ+1e-9).all() and (z['sampson_px']<=sp.EPI+1e-9).all() and (z['parallax_deg']>=sp.PARALLAX-1e-9).all(),'Geometric thresholds violated')
        counts={tuple(map(int,p)):int(c) for p,c in zip(*np.unique(ids,axis=0,return_counts=True))}
        require(len(rows)==summary['pairs'] and summary['views']==len(sp.VIEWS),'Pair/view count mismatch')
        pairs=set()
        for r in rows:
            pair=(int(r['view_a']),int(r['view_b'])); count=int(r['triangulated'])
            require(r['scene']==summary['scene'] and pair not in pairs and pair[0]<pair[1] and all(v in sp.VIEWS for v in pair),'Invalid pair identity')
            require(0<=count<=int(r['epipolar_inliers'])<=int(r['mutual_matches']) and counts.get(pair,0)==count,'Pair count mismatch')
            pairs.add(pair)
        require(set(counts)<=pairs and sum(counts.values())==n,'NPZ point counts mismatch')
        require(sum(int(r['triangulated'])>0 for r in rows)==summary['pairs_with_points'] and len(np.unique(ids))==summary['views_with_points'],'Support count mismatch')
        for key in ('mutual_matches','epipolar_inliers'):
            require(sum(int(r[key]) for r in rows)==summary[key],key+' mismatch')

def write_pairs(path, rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=FIELDS); w.writeheader(); w.writerows(rows)

def read_pairs(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        r=csv.DictReader(f); require(r.fieldnames==FIELDS,'Pair CSV schema changed');return list(r)

def self_test():
    sp.self_test()
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'test.npz'; summary=dict(scene='test',views=20,pairs=1,pairs_with_points=1,views_with_points=2,pairwise_points=1,mutual_matches=1,epipolar_inliers=1)
        rows=[dict(scene='test',view_a=0,view_b=5,mutual_matches=1,epipolar_inliers=1,triangulated=1,median_reprojection_px=.1,median_parallax_deg=5.)]
        np.savez(p,points_world=np.ones((1,3)),view_ids=np.array([[0,5]]),pixels_working=np.ones((1,2,2)),reprojection_max_px=np.array([.1]),parallax_deg=np.array([5.]),sampson_px=np.array([.2]),K_working=np.eye(3))
        check_arrays(p,summary,rows);write_pairs(p.with_suffix('.csv'),rows);check_arrays(p,summary,read_pairs(p.with_suffix('.csv')))
        rows[0]['triangulated']=0
        try:check_arrays(p,summary,rows)
        except RuntimeError:pass
        else:raise RuntimeError('Incorrect counts accepted')
    print('EXTENSION SELF TEST OK (NPZ shapes, pair counts, CSV roundtrip, mismatch rejection)',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);g=ap.add_mutually_exclusive_group(required=True);g.add_argument('--pilot',action='store_true');g.add_argument('--self-test',action='store_true');args=ap.parse_args()
    self_test()
    if args.self_test:return
    rgb,receipts,audit_hash=sp.provenance()
    old=load(sp.OUT/'report.json');pc=load(sp.OUT/'config.json')
    require(old['status']=='complete_sparse_pilot' and old['pairwise_points']==13140 and old['reference_media_read'] is False,'Previous sparse pilot mismatch')
    require(sha(sp.OUT/'config.json')=='7b25e5309c591768ee5d3ffa533d1604aa1e5feb2d33b6e432768abf06b0702d','Previous config hash mismatch')
    require(all(sha(sp.OUT/n)==h for n,h in old['output_sha256'].items()),'Previous sparse files changed')
    require(pc['audit_report_sha256']==audit_hash and pc['runner_sha256']==sha(Path(sp.__file__)) and pc['views']==list(sp.VIEWS) and pc['scenes']==list(sp.SCENES) and pc['working_size']==[sp.W,sp.H] and pc['ratio']==sp.RATIO and pc['sampson_max_px']==sp.EPI and pc['reprojection_max_px']==sp.REPROJ and pc['parallax_min_deg']==sp.PARALLAX,'Previous sparse configuration or source changed')
    scenes=list(sp.audit.full.inv.SCENES);require(len(set(scenes))==20 and set(sp.SCENES)<=set(scenes),'Scene list mismatch')
    prior={s['scene']:s for s in old['scenes']};require(set(prior)==set(sp.SCENES),'Previous scenes mismatch')
    old_pairs=read_pairs(sp.OUT/'pairs.csv')
    sources={p.relative_to(ROOT).as_posix():sha(p) for p in (Path(__file__),Path(sp.__file__),sp.OUT/'report.json',sp.OUT/'config.json',sp.SOURCE/'report.json')}
    cfg=dict(source_sha256=sources,scenes=scenes,views=list(sp.VIEWS),working_size=[sp.W,sp.H],reuse_scenes=list(sp.SCENES),opencv=cv2.__version__,numpy=np.__version__,reference_media_read=False,foreground_filtered=False,depth_ranges_generated=False)
    OUT.mkdir(parents=True,exist_ok=True); cp=OUT/'config.json'
    if cp.exists():require(load(cp)==cfg,'Extension config changed; preserve previous outputs')
    else:sp.audit.full.atomic_json(cp,cfg)
    cfg_hash=sha(cp);folder=OUT/'scenes';folder.mkdir(exist_ok=True)
    summaries=[];all_rows=[];hashes={}
    for i,s in enumerate(scenes,1):
        dest=folder/s
        if not dest.exists():
            with tempfile.TemporaryDirectory(prefix=s+'_',dir=OUT) as tmp:
                stage=Path(tmp)/s;stage.mkdir()
                if s in prior:
                    summary=prior[s];rows=[r for r in old_pairs if r['scene']==s];shutil.copyfile(sp.OUT/f'{s}.npz',stage/f'{s}.npz');origin='reused_verified_pilot'
                else:
                    summary,rows,sheet=sp.run_scene(s,rgb,receipts,stage);origin='new_triangulation'
                    ok,buf=cv2.imencode('.jpg',sheet,[cv2.IMWRITE_JPEG_QUALITY,93]);require(ok,'Preview encode failed');buf.tofile(str(stage/'preview.jpg'))
                check_arrays(stage/f'{s}.npz',summary,rows);write_pairs(stage/'pairs.csv',rows)
                receipt=dict(config_sha256=cfg_hash,origin=origin,summary=summary,output_sha256={p.name:sha(p) for p in stage.iterdir() if p.is_file()})
                sp.audit.full.atomic_json(stage/'receipt.json',receipt);stage.rename(dest)
        receipt=load(dest/'receipt.json');summary=receipt['summary'];rows=read_pairs(dest/'pairs.csv')
        expected={f'{s}.npz','pairs.csv'}|({'preview.jpg'} if s not in prior else set())
        require(receipt['config_sha256']==cfg_hash and summary['scene']==s and set(receipt['output_sha256'])==expected and all(sha(dest/n)==h for n,h in receipt['output_sha256'].items()),'Scene checkpoint changed: '+s)
        require(receipt['origin']==('reused_verified_pilot' if s in prior else 'new_triangulation'),'Scene origin mismatch')
        if s in prior:require(summary==prior[s] and sha(dest/f'{s}.npz')==sha(sp.OUT/f'{s}.npz'),'Reused points changed')
        check_arrays(dest/f'{s}.npz',summary,rows);summaries.append(dict(summary,origin=receipt['origin']));all_rows.extend(rows)
        hashes.update({p.relative_to(OUT).as_posix():sha(p) for p in dest.iterdir() if p.is_file()})
        print(f'[{i}/20] '+json.dumps(summaries[-1],allow_nan=False),flush=True)
    require(all(sha(ROOT/n)==h for n,h in sources.items()) and sha(cp)==cfg_hash,'Source changed during run')
    write_pairs(OUT/'pairs.csv',all_rows)
    hashes.update({'config.json':sha(cp),'pairs.csv':sha(OUT/'pairs.csv')})
    report=dict(status='complete_sparse_extension_pilot',scenes_processed=len(summaries),views_total=sum(s['views'] for s in summaries),reused_scenes=4,new_scenes=16,pairs_total=len(all_rows),pairwise_points=sum(s['pairwise_points'] for s in summaries),scenes_with_points=sum(s['pairwise_points']>0 for s in summaries),scenes=summaries,reference_media_read=False,foreground_filtered=False,depth_ranges_generated=False,poses_estimated=False,metric_calibration_validated=False,training_performed=False,output_sha256=hashes,caveats='Complete processing does not imply every view has support. Pairwise triangulations may duplicate points or include background. Official poses may be scanner-refined. No reference media, no masks, no bundle adjustment. Reused previews remain in original sparse_pilot_v1/preview.jpg.')
    sp.audit.full.atomic_json(OUT/'report.json',report);print(json.dumps({k:v for k,v in report.items() if k not in ('output_sha256','scenes')},indent=2));print('REPORT:',OUT/'report.json')

if __name__=='__main__':main()
