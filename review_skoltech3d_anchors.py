"""Review six geometrically diverse RGB anchors per remaining Skoltech3D scene.
Separate, resumable output; never overwrite old reviews or read scanner media.
"""
import argparse
from collections import Counter
from pathlib import Path
import json
import tempfile
import cv2
import numpy as np
import review_skoltech3d_foreground as rv

OUT = rv.PRE / 'foreground_anchor_review_v1'
FROZEN = rv.PRE / 'sprinkler_foreground_release_v1'
EXPECTED_SPRINKLER = '382b6ce6569e1a4c2261f34ed40d56212b466c74dc46f22ab1d84d533bc917be'
N = 6
PRIORITY = ['yellow_bike_wheel','green_funnels','plastic_micro_cover','steel_grater',
            'white_box','black_dewar','red_telescope','steel_samovar']


def angle(a, b):
    return float(np.degrees(np.arccos(np.clip((np.trace(a @ b.T)-1)/2, -1, 1))))


def choose(poses, views, n=N):
    views = sorted(set(views))
    rv.require(1 <= n <= len(views) and set(views) <= set(poses), 'Invalid anchor pool')
    selected = [views[0]]
    while len(selected) < n:
        def score(v):
            r,c = poses[v]
            return (round(min(angle(r,poses[j][0]) for j in selected), 9),
                    round(min(float(np.linalg.norm(c-poses[j][1])) for j in selected),9), -v)
        selected.append(max((v for v in views if v not in selected), key=score))
    return sorted(selected)


def self_test():
    def rot(a):
        a=np.deg2rad(a); c,s=np.cos(a),np.sin(a)
        return np.array([[c,-s,0],[s,c,0],[0,0,1.]])
    poses={i:(rot(i*18),np.array([np.cos(i),np.sin(i),0.])) for i in range(20)}
    ids=choose(poses,list(range(20)))
    rv.require(len(ids)==len(set(ids))==6 and 0 in ids, 'Anchor selection test')
    rv.require(ids==choose(poses,list(reversed(range(20)))), 'Determinism test')
    rv.require(max(min(angle(poses[v][0],poses[j][0]) for j in ids) for v in poses)<=36.00001,'Coverage test')
    rv.self_test()
    print('ANCHOR SELF TEST OK (diversity, determinism, receipt integrity)',flush=True)


def run(args):
    rgb,receipts,audit_hash=rv.sp.provenance()
    hc=rv.load(rv.hy.OUT/'config.json'); hr=rv.load(rv.hy.OUT/'report.json')
    rv.require(hr['status']=='hybrid_foreground_candidates_complete' and hr['candidates_generated']==400 and hr['reference_media_read'] is False,'Unexpected hybrid pilot')
    rv.hy.verify_hashes(rv.hy.OUT,hr)
    rv.require(all(rv.sha(rv.ROOT/n)==h for n,h in hc['source_sha256'].items()),'Hybrid source changed')
    frozen=rv.load(FROZEN/'report.json')
    rv.require(frozen['status']=='frozen_rgb_foreground_scene' and frozen['masks_verified']==100 and frozen['manifest_sha256']==EXPECTED_SPRINKLER and rv.sha(FROZEN/'manifest.json')==EXPECTED_SPRINKLER,'Sprinkler release mismatch')
    views=list(hc['views']); scenes=[s for s in hc['scenes'] if s!='large_sprinkler']
    rv.require(len(scenes)==len(set(scenes))==19 and views==list(range(0,100,5)) and hc['working_size']==[rv.W,rv.H],'Pilot identity mismatch')
    scenes=[s for s in PRIORITY if s in scenes]+[s for s in scenes if s not in PRIORITY]
    selected=list(dict.fromkeys(args.scene)) if args.scene else scenes
    rv.require(set(selected)<=set(scenes),'Unknown scene or frozen sprinkler')
    plan={}; rows={}
    for s in scenes:
        source=rv.hy.OUT/'scenes'/s
        rr=rv.load(source/'frames.json')
        rv.require([r['view'] for r in rr]==views and all(r['scene']==s for r in rr),'Frame identity mismatch')
        rows[s]={r['view']:r for r in rr}
        camera=rv.load(rv.sp.SOURCE/'cameras'/f'{s}.json')
        poses={p['view']:(np.asarray(p['R'],float),np.asarray(p['center'],float)) for p in camera['poses']}
        rv.require(set(poses)==set(range(100)) and all(r.shape==(3,3) and c.shape==(3,) and np.isfinite(r).all() and np.isfinite(c).all() for r,c in poses.values()),'Invalid camera set')
        ids=choose(poses,views)
        max_gap=max(min(angle(poses[v][0],poses[j][0]) for j in ids) for v in poses)
        plan[s]={'views':ids,'max_nearest_rotation_deg':max_gap}
        print(f'PLAN {s}: {ids}; max nearest angle={max_gap:.2f} deg',flush=True)
    cfg=dict(working_size=[rv.W,rv.H],scenes=scenes,plan=plan,anchors_per_scene=N,
             camera_audit_sha256=audit_hash,hybrid_config_sha256=rv.sha(rv.hy.OUT/'config.json'),
             hybrid_report_sha256=rv.sha(rv.hy.OUT/'report.json'),sprinkler_manifest_sha256=EXPECTED_SPRINKLER,
             source_sha256={p.name:rv.sha(p) for p in [Path(__file__),Path(rv.__file__),Path(rv.hy.__file__),Path(rv.fg.__file__),Path(rv.sp.__file__)]},
             opencv=cv2.__version__,numpy=np.__version__,reference_media_read=False,
             method='farthest rotation sampling; camera center distance tie-break; human RGB review')
    OUT.mkdir(parents=True,exist_ok=True); cp=OUT/'config.json'
    if cp.exists():rv.require(rv.load(cp)==cfg,'Anchor configuration changed; preserve previous version')
    else:rv.fg.write_json(cp,cfg)
    ch=rv.sha(cp)
    def report():
        summaries=[]; all_saved=[]
        for s in scenes:
            saved=[]
            for v in plan[s]['views']:
                d=OUT/'scenes'/s/f'{v:04d}'
                if d.exists():saved.append(rv.check_receipt(d,s,v,rows[s][v]['mask_sha256'],ch))
            all_saved+=saved
            c=Counter(r['status'] for r in saved)
            summaries.append(dict(scene=s,anchors_planned=N,recorded=len(saved),mask_accepted=c['mask_accepted'],roi_only=c['roi_only'],unresolved=c['unresolved'],remaining=N-len(saved),ready_for_loo=(c['mask_accepted']==N)))
        c=Counter(r['status'] for r in all_saved)
        result=dict(status='anchor_review_complete' if len(all_saved)==19*N else 'anchor_review_partial',anchors_planned=19*N,recorded=len(all_saved),mask_accepted=c['mask_accepted'],roi_only=c['roi_only'],unresolved=c['unresolved'],remaining=19*N-len(all_saved),scenes_ready_for_loo=sum(r['ready_for_loo'] for r in summaries),scenes=summaries,rows=all_saved,config_sha256=ch,reference_media_read=False,caveats='Six anchors are a starting point. Human RGB masks are not independent ground truth. No new propagation or automatic approval performed.')
        rv.fg.write_json(OUT/'report.json',result)
        print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2),flush=True)
        print('REPORT:',OUT/'report.json',flush=True)
    if args.plan:
        report();return
    try:
        for s in selected:
            src=rv.hy.OUT/'scenes'/s; folder=OUT/'scenes'/s;folder.mkdir(parents=True,exist_ok=True)
            for v in plan[s]['views']:
                row=rows[s][v];d=folder/f'{v:04d}';h=row['mask_sha256']
                if d.exists():rv.check_receipt(d,s,v,h,ch);continue
                stem=f'{s}_{v:04d}';p=src/'masks'/f'{stem}.png'
                rv.require(rv.sha(p)==h,'Candidate mask changed')
                masks=[(row['method'],rv.fg.load_mask(p))]
                for name,meta in sorted(row['alternatives'].items()):
                    p=src/'alternatives'/f'{stem}_{name}.png'
                    rv.require(rv.sha(p)==meta['sha256'],'Alternative changed')
                    masks.append((name,rv.fg.load_mask(p)))
                p=rv.sp.audit.checked_path(rgb[(s,v)],receipts)
                im=cv2.imdecode(np.fromfile(str(p),np.uint8),cv2.IMREAD_COLOR)
                rv.require(im is not None and im.shape==(1952,2368,3),'RGB decode failed')
                im=cv2.resize(im,(rv.W,rv.H),interpolation=cv2.INTER_AREA)
                decision=rv.review(im,masks,s,v,row['flags'])
                if decision is None:return
                r=rv.save_review(d,s,v,h,ch,decision)
                print(f"SAVED ANCHOR {s}/{v:04d}: {r['status']}",flush=True)
    finally:
        cv2.destroyAllWindows();report()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--all',action='store_true');g.add_argument('--scene',action='append');g.add_argument('--plan',action='store_true');g.add_argument('--self-test',action='store_true')
    args=p.parse_args();self_test()
    if not args.self_test:run(args)
