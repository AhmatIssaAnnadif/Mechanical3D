"""RGB correspondences and pairwise triangulation with supplied Skoltech3D poses.
No masks, scanner data, pose estimation, bundle adjustment or model training.
Run from Mechanical3D root next to audit_skoltech3d_inputs.py.
"""
import argparse
import csv
import json
import math
from pathlib import Path
from collections import defaultdict
import numpy as np
import cv2
import audit_skoltech3d_inputs as audit

ROOT, PRE = audit.ROOT, audit.PRE
SOURCE = PRE / 'input_camera_audit_v1'
OUT = PRE / 'sparse_pilot_v1'
SCENES = ('white_box', 'vintage_camera', 'crane_toy', 'steel_grater')
VIEWS = tuple(range(0, 100, 5))
W, H = 1184, 976
RATIO, EPI, REPROJ, PARALLAX = .75, 2., 2., 1.
require, sha, load = audit.require, audit.sha, audit.load


def resize_k(K, width, height, old_w, old_h):
    sx, sy = width/old_w, height/old_h
    return np.array([[sx,0,(sx-1)/2],[0,sy,(sy-1)/2],[0,0,1.]]) @ K


def skew(t):
    x,y,z = t
    return np.array([[0,-z,y],[z,0,-x],[-y,x,0.]])


def camera(p):
    return tuple(np.asarray(p[k], np.float64) for k in ('R','t','center'))


def fundamental(K, a, b):
    R1,t1,_=a; R2,t2,_=b
    R=R2@R1.T; t=t2-R@t1
    Ki=np.linalg.inv(K)
    F=Ki.T@skew(t)@R@Ki
    norm=np.linalg.norm(F)
    require(norm>1e-15,'Degenerate baseline')
    return F/norm


def hom(x): return np.column_stack([x,np.ones(len(x))])


def sampson(F, u, v):
    a,b=hom(u),hom(v)
    Fa=a@F.T; Ftb=b@F
    denom=np.sum(Fa[:,:2]**2,axis=1)+np.sum(Ftb[:,:2]**2,axis=1)
    return np.sqrt(np.sum(b*Fa,axis=1)**2/np.maximum(denom,1e-30))


def project(K, a, X):
    R,t,_=a; cam=X@R.T+t; p=cam@K.T
    with np.errstate(divide='ignore',invalid='ignore'):
        return p[:,:2]/p[:,2:],cam[:,2]


def triangulate(K,a,b,u,v):
    if not len(u): return np.empty((0,3)),np.empty(0),np.empty(0),np.empty(0,dtype=bool)
    R1,t1,C1=a;R2,t2,C2=b
    P1=K@np.column_stack([R1,t1]);P2=K@np.column_stack([R2,t2])
    Q=cv2.triangulatePoints(P1,P2,u.T.astype(np.float64),v.T.astype(np.float64)).T
    with np.errstate(divide='ignore',invalid='ignore'):
        X=Q[:,:3]/Q[:,3:4]
        p1,z1=project(K,a,X);p2,z2=project(K,b,X)
        err=np.maximum(np.linalg.norm(p1-u,axis=1),np.linalg.norm(p2-v,axis=1))
        A=X-C1; B=X-C2
        cos=np.sum(A*B,axis=1)/(np.linalg.norm(A,axis=1)*np.linalg.norm(B,axis=1))
        angle=np.degrees(np.arccos(np.clip(cos,-1,1)))
    ok=np.isfinite(X).all(axis=1)&np.isfinite(err)&np.isfinite(angle)&(np.abs(Q[:,3])>1e-12)&(z1>0)&(z2>0)&(err<=REPROJ)&(angle>=PARALLAX)
    return X,err,angle,ok


def reciprocal_matches(matcher,d1,d2):
    if d1 is None or d2 is None or min(len(d1),len(d2))<2: return np.empty((0,2),np.int32)
    def good(a,b):
        return {m.queryIdx:m.trainIdx for pair in matcher.knnMatch(a,b,k=2) if len(pair)==2 for m,n in [pair] if m.distance<RATIO*n.distance}
    f,g=good(d1,d2),good(d2,d1)
    return np.array([(i,j) for i,j in sorted(f.items()) if g.get(j)==i],dtype=np.int32).reshape(-1,2)


def choose_pairs(poses):
    pairs=set()
    for i in VIEWS:
        R,_,C=poses[i]; candidates=[]
        for j in VIEWS:
            if i==j:continue
            S,_,D=poses[j]
            angle=np.degrees(np.arccos(np.clip(R[2]@S[2],-1,1)))
            if 3<=angle<=35 and np.linalg.norm(C-D)>1e-6:
                candidates.append((abs(angle-12),j))
        for _,j in sorted(candidates)[:3]:pairs.add(tuple(sorted((i,j))))
    return sorted(pairs)


def self_test():
    K=np.array([[800.,0,500.],[0,810.,400.],[0,0,1.]])
    K2=resize_k(K,500,400,1000,800)
    require(np.allclose(K2[:2,2],[249.75,199.75]),'Resize pixel centers')
    a=(np.eye(3),np.zeros(3),np.zeros(3));b=(np.eye(3),np.array([-.2,0,0]),np.array([.2,0,0]))
    X=np.array([[.1,.02,1.],[.05,-.1,2.],[-.2,.03,1.5]])
    u,_=project(K,a,X);v,_=project(K,b,X); F=fundamental(K,a,b)
    require(np.max(sampson(F,u,v))<1e-9,'Epipolar test')
    bad=v+np.array([0.,20.]);require(np.min(sampson(F,u,bad))>EPI,'Epipolar rejection test')
    Y,e,ang,ok=triangulate(K,a,b,u,v)
    require(ok.all() and np.max(np.abs(Y-X))<1e-9,'Triangulation test')
    behind=-X;u0,_=project(K,a,behind);v0,_=project(K,b,behind)
    require(not triangulate(K,a,b,u0,v0)[3].any(),'Negative depth test')
    matcher=cv2.BFMatcher(cv2.NORM_L2);d=np.eye(4,dtype=np.float32)
    require(len(reciprocal_matches(matcher,d,d))==4,'Reciprocal match test')
    require(hasattr(cv2,'SIFT_create'),'OpenCV SIFT unavailable')
    print('SELF TEST OK (pixel centers, epipolar, triangulation, cheirality, matching)',flush=True)


def provenance():
    inputs, receipts=audit.verify_inputs() # pilot bytes and metadata; no reference media
    report=load(SOURCE/'report.json')
    require(report['status']=='complete_input_camera_audit' and report['views_passed']==2000 and report['scenes_complete']==20 and not report['errors'] and report['reference_media_read'] is False,'Camera audit incomplete')
    hashes=report['output_sha256']; expected={'config.json','frames.csv'}|{f'cameras/{s}.json' for s in audit.full.inv.SCENES}
    require(set(hashes)==expected and all(sha(SOURCE/n)==h for n,h in hashes.items()),'Camera audit outputs changed')
    cfg=load(SOURCE/'config.json'); require(all(sha(ROOT/n)==h for n,h in cfg['source_sha256'].items()),'Camera audit source changed')
    with (SOURCE/'frames.csv').open(encoding='utf-8-sig',newline='') as f: frames=list(csv.DictReader(f))
    frames_by={(r['scene'],int(r['view'])):r for r in frames}
    rgb={(r['scene'],int(r['view'])):r for r in inputs if r['modality']=='rgb'}
    require(len(frames)==len(frames_by)==len(rgb)==2000 and set(frames_by)==set(rgb),'RGB identity mismatch')
    for k,r in rgb.items():
        a=frames_by[k];b=receipts[r['path']]
        require(a['rgb_path']==b['path'] and a['rgb_sha256']==b['sha256'],'RGB provenance mismatch')
    return rgb,receipts,sha(SOURCE/'report.json')


def quant(x):
    return float(np.median(x)) if len(x) else None


def run_scene(scene,rgb,receipts,out):
    data=load(SOURCE/'cameras'/f'{scene}.json');require(data['scene']==scene,'Camera scene mismatch')
    K=resize_k(np.array(data['K_cv']),W,H,data['width'],data['height'])
    poses={p['view']:camera(p) for p in data['poses']}
    require(set(poses)==set(range(100)),'Pose set mismatch')
    sift=cv2.SIFT_create(nfeatures=2500); matcher=cv2.BFMatcher(cv2.NORM_L2)
    features={}; thumbs={}
    for v in VIEWS:
        p=audit.checked_path(rgb[(scene,v)],receipts)
        image=cv2.imdecode(np.fromfile(str(p),np.uint8),cv2.IMREAD_COLOR)
        require(image is not None and image.shape==(data['height'],data['width'],3),'RGB decode/size mismatch')
        image=cv2.resize(image,(W,H),interpolation=cv2.INTER_AREA)
        kp,des=sift.detectAndCompute(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),None)
        features[v]=(np.array([k.pt for k in kp],dtype=np.float64).reshape(-1,2),des)
        if v in (0,35,65): thumbs[v]=cv2.resize(image,(296,244),interpolation=cv2.INTER_AREA)
    pairs=choose_pairs(poses); stats=[]; clouds=[]; views=[]; uvs=[]; errors=[]; angles=[]; epi_errors=[]; accepted_per_view=defaultdict(int)
    for i,j in pairs:
        p,d=features[i];q,f=features[j];matches=reciprocal_matches(matcher,d,f)
        u=p[matches[:,0]];v=q[matches[:,1]]
        se=sampson(fundamental(K,poses[i],poses[j]),u,v); mask=se<=EPI
        X,e,a,ok=triangulate(K,poses[i],poses[j],u[mask],v[mask]);n=int(ok.sum())
        stats.append(dict(scene=scene,view_a=i,view_b=j,mutual_matches=len(matches),epipolar_inliers=int(mask.sum()),triangulated=n,median_reprojection_px=quant(e[ok]),median_parallax_deg=quant(a[ok])))
        if n:
            clouds.append(X[ok]);views.append(np.tile([i,j],(n,1)));uvs.append(np.stack([u[mask][ok],v[mask][ok]],axis=1));errors.append(e[ok]);angles.append(a[ok]);epi_errors.append(se[mask][ok]);accepted_per_view[i]+=n;accepted_per_view[j]+=n
    def cat(xs,shape): return np.concatenate(xs,axis=0) if xs else np.empty(shape)
    X=cat(clouds,(0,3)); vid=cat(views,(0,2)).astype(np.int32);uv=cat(uvs,(0,2,2));e=cat(errors,(0,));a=cat(angles,(0,));se=cat(epi_errors,(0,))
    np.savez_compressed(out/f'{scene}.npz',points_world=X,view_ids=vid,pixels_working=uv,reprojection_max_px=e,parallax_deg=a,sampson_px=se,K_working=K)
    tiles=[]
    for v,tile in thumbs.items():
        points=np.concatenate([uv[vid[:,k]==v,k,:] for k in (0,1)],axis=0)
        for x,y in points:
            xy=(np.array([x,y])+.5)*.25-.5
            cv2.circle(tile,tuple(np.rint(xy).astype(int)),1,(0,255,255),-1)
        cv2.putText(tile,f'{scene} / {v:04d}',(5,235),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1,cv2.LINE_AA);tiles.append(tile)
    sheet=np.hstack(tiles)
    summary=dict(scene=scene,views=len(VIEWS),pairs=len(pairs),pairs_with_points=sum(r['triangulated']>0 for r in stats),views_with_points=len(accepted_per_view),keypoints_total=sum(len(p) for p,d in features.values()),mutual_matches=sum(r['mutual_matches'] for r in stats),epipolar_inliers=sum(r['epipolar_inliers'] for r in stats),pairwise_points=len(X),median_reprojection_px=quant(e),median_parallax_deg=quant(a),median_sampson_px=quant(se))
    return summary,stats,sheet


def main():
    ap=argparse.ArgumentParser(description=__doc__);g=ap.add_mutually_exclusive_group(required=True);g.add_argument('--pilot',action='store_true');g.add_argument('--self-test',action='store_true');args=ap.parse_args()
    self_test()
    if args.self_test:return
    require(not OUT.exists(),'Output exists; preserve it before running a new pilot')
    rgb,receipts,audit_hash=provenance();OUT.mkdir(parents=True,exist_ok=False)
    cfg=dict(audit_report_sha256=audit_hash,runner_sha256=sha(Path(__file__)),scenes=SCENES,views=VIEWS,working_size=[W,H],sift_features=2500,ratio=RATIO,sampson_max_px=EPI,reprojection_max_px=REPROJ,parallax_min_deg=PARALLAX,pair_policy='up to 3 partners per view, optical axis difference 3-35 deg, closest to 12 deg',reference_media_read=False)
    audit.full.atomic_json(OUT/'config.json',cfg)
    summaries=[];rows=[];sheets=[]
    for s in SCENES:
        r,rr,sheet=run_scene(s,rgb,receipts,OUT);summaries.append(r);rows.extend(rr);sheets.append(sheet);print(json.dumps(r,allow_nan=False),flush=True)
    with (OUT/'pairs.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['scene','view_a','view_b','mutual_matches','epipolar_inliers','triangulated','median_reprojection_px','median_parallax_deg']);w.writeheader();w.writerows(rows)
    ok,buf=cv2.imencode('.jpg',np.vstack(sheets),[cv2.IMWRITE_JPEG_QUALITY,93]);require(ok,'Preview encoding failed');buf.tofile(str(OUT/'preview.jpg'))
    require(sha(SOURCE/'report.json')==audit_hash,'Audit report changed')
    report=dict(status='complete_sparse_pilot',scenes=summaries,scenes_with_points=sum(r['pairwise_points']>0 for r in summaries),pairwise_points=sum(r['pairwise_points'] for r in summaries),reference_media_read=False,foreground_filtered=False,depth_ranges_generated=False,poses_estimated=False,metric_calibration_validated=False,training_performed=False,output_sha256={p.name:sha(p) for p in sorted(OUT.iterdir()) if p.is_file()},caveats='Supplied poses may be scanner refined. Pairwise points are not unique tracks; no bundle adjustment, no foreground masks, no depth ranges. Pixel errors are at half resolution and conditioned on acceptance; not independent accuracy. Pilot diagnostics only, no external scene exclusion or model tuning.')
    audit.full.atomic_json(OUT/'report.json',report);print(json.dumps(report,indent=2,allow_nan=False));print('REPORT:',OUT/'report.json')

if __name__=='__main__': main()
