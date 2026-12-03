"""Full RGB/pose sparse support: ROI SIFT, reciprocal matches, multi-view tracks.
All 20 scenes; no scanner depth/mesh, no pose optimization, no training.
Run beside the existing Mechanical3D scripts: --build or --verify.
"""
import argparse
import hashlib
import json
import os
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
import cv2
import numpy as np

W,H=1184,976
MANIFEST='b7291b5cbd8a37bdd23becced190d2b3438af38ed5d97268830ff9227077191f'
FOREGROUND_CONFIG='1b603d3c36e4b956ac626f176d7a2e1c95d89be630d9425db022bce0398f08d0'
PARAMS=dict(sift_features=2500,ratio=.75,sampson_max_px=2.,reprojection_max_px=2.,parallax_min_deg=1.,pair_axis_range_deg=[3.,35.],partner_targets_deg=[5.,12.],partners_per_target=2,advisory_mask_dilation_px=5,track_min_views=2)

def require(ok,msg):
    if not ok:raise RuntimeError(msg)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def load(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def atomic(p,writer):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix='.sparse_',dir=p.parent)
    try:
        with os.fdopen(fd,'wb') as f:
            writer(f);f.flush();os.fsync(f.fileno())
        for k in range(12):
            try:os.replace(tmp,p);break
            except PermissionError as e:
                if getattr(e,'winerror',None) not in (5,32,33) or k==11:raise
                print('WINDOWS WRITE RETRY',p.name,k+1,flush=True);time.sleep(min(.25*2**k,3))
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def write(p,obj):atomic(p,lambda f:f.write((json.dumps(obj,indent=2,allow_nan=False)+'\n').encode()))

def choose_pairs(poses):
    pairs=set()
    for i,(R,_,C) in sorted(poses.items()):
        candidates=[]
        for j,(S,_,D) in sorted(poses.items()):
            if i==j:continue
            a=float(np.degrees(np.arccos(np.clip(R[2]@S[2],-1,1))))
            if 3<=a<=35 and np.linalg.norm(C-D)>1e-6:candidates.append((a,j))
        selected=set()
        for target in PARAMS['partner_targets_deg']:
            ranked=sorted(candidates,key=lambda x:(abs(x[0]-target),x[1]))
            selected.update([j for _,j in ranked if j not in selected][:2])
        pairs.update(tuple(sorted((i,j))) for j in selected)
    return sorted(pairs)

class Tracks:
    # Node = (view, keypoint id). Reject merges with conflicting same-view observations.
    def __init__(self):self.parent={};self.members={};self.conflicts=0
    def find(self,k):
        if k not in self.parent:self.parent[k]=k;self.members[k]={k[0]:k[1]}
        r=k
        while self.parent[r]!=r:r=self.parent[r]
        while self.parent[k]!=k:
            old=k;k=self.parent[k];self.parent[old]=r
        return r
    def join(self,a,b):
        x,y=self.find(a),self.find(b)
        if x==y:return
        u,v=self.members[x],self.members[y]
        if set(u)&set(v):self.conflicts+=1;return
        if len(u)<len(v):x,y=y,x;u,v=v,u
        self.parent[y]=x;u.update(v);del self.members[y]
    def groups(self):return [sorted(m.items()) for m in self.members.values() if len(m)>=2]

def fit_track(K,poses,views,uv):
    # DLT using normalized camera rays; reject whole inconsistent track (no label-based pruning).
    q=np.column_stack([uv,np.ones(len(uv))])@np.linalg.inv(K).T
    P=np.stack([np.column_stack(poses[int(v)][:2]) for v in views])
    A=np.stack([q[:,0,None]*P[:,2]-P[:,0],q[:,1,None]*P[:,2]-P[:,1]],axis=1).reshape(-1,4)
    try:_,_,vh=np.linalg.svd(A,full_matrices=False)
    except np.linalg.LinAlgError:return None
    if abs(vh[-1,3])<=1e-12:return None
    X=vh[-1,:3]/vh[-1,3]
    C=np.stack([poses[int(v)][2] for v in views]);cam=P[:,:,:3]@X+P[:,:,3]
    if not np.isfinite(X).all() or np.any(cam[:,2]<=0):return None
    pix=cam@K.T;err=np.linalg.norm(pix[:,:2]/pix[:,2:]-uv,axis=1)
    rays=X-C;norm=np.linalg.norm(rays,axis=1)
    if np.any(norm<=1e-12):return None
    rays/=norm[:,None]
    angle=float(np.degrees(np.arccos(np.clip(np.min(rays@rays.T),-1,1))))
    if not np.isfinite(err).all() or err.max()>2. or angle<1.:return None
    return X,err,angle

def crop_mask(box):
    x,y,w,h=box
    require(all(isinstance(i,int) for i in box) and min(x,y)>=0 and min(w,h)>0 and x+w<=W and y+h<=H,'Bad ROI')
    m=np.zeros((H,W),np.uint8);m[y:y+h,x:x+w]=255;return m

def mask_labels(mask,uv):
    if mask is None:return np.full(len(uv),-1,np.int8)
    dil=cv2.dilate(mask,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11)))
    xy=np.rint(uv).astype(int);xy[:,0]=np.clip(xy[:,0],0,W-1);xy[:,1]=np.clip(xy[:,1],0,H-1)
    return np.where(mask[xy[:,1],xy[:,0]]>0,2,np.where(dil[xy[:,1],xy[:,0]]>0,1,0)).astype(np.int8)

def self_test():
    t=Tracks();t.join((0,0),(1,0));t.join((1,0),(2,0));t.join((0,1),(2,0));require(t.conflicts==1 and sorted(t.groups())==[[(0,0),(1,0),(2,0)]],'Track merge/conflict test')
    K=np.array([[800.,0,500.],[0,800.,400.],[0,0,1.]])
    poses={v:(np.eye(3),np.array([-v*.15,0.,0.]),np.array([v*.15,0.,0.])) for v in range(3)}
    X=np.array([.12,.03,1.8]);uv=[]
    for R,t,C in poses.values():p=K@(R@X+t);uv.append(p[:2]/p[2])
    uv=np.array(uv);r=fit_track(K,poses,[0,1,2],uv)
    require(r is not None and np.max(abs(r[0]-X))<1e-9,'Track DLT test')
    uv[2,1]+=30;require(fit_track(K,poses,[0,1,2],uv) is None,'Inconsistent track test')
    m=crop_mask([10,20,30,40]);require(m.sum()==30*40*255,'ROI test')
    require(mask_labels(m,np.array([[12.,22.],[8.,22.],[1.,1.]])).tolist()==[2,1,0],'Advisory label test')
    require(mask_labels(None,np.zeros((2,2))).tolist()==[-1,-1],'Missing mask test')
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'a.json';write(p,{'a':1});write(p,{'a':2});require(load(p)=={'a':2},'Atomic write test')
    print('SPARSE TRACK SELF TEST OK (conflicts, DLT, outlier rejection, ROI, advisory labels, atomic writes)',flush=True)

def run_scene(sp,s,rows,rgb,receipts,out,cfg_hash):
    data=sp.load(sp.SOURCE/'cameras'/f'{s}.json')
    K=sp.resize_k(np.asarray(data['K_cv']),W,H,data['width'],data['height'])
    poses={p['view']:sp.camera(p) for p in data['poses']};require(set(poses)==set(range(100)),'Camera coverage')
    features={};labels={};sift=cv2.SIFT_create(nfeatures=2500);bf=cv2.BFMatcher(cv2.NORM_L2)
    for v in range(100):
        row=rows[v];p=sp.audit.checked_path(rgb[(s,v)],receipts)
        im=cv2.imdecode(np.fromfile(str(p),np.uint8),cv2.IMREAD_COLOR)
        require(im is not None and im.shape==(1952,2368,3),'Invalid RGB')
        im=cv2.resize(im,(W,H),interpolation=cv2.INTER_AREA)
        roi=crop_mask(row['crop_box_half'])
        kp,des=sift.detectAndCompute(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),roi)
        uv=np.array([k.pt for k in kp],np.float64).reshape(-1,2)
        m=None
        if row['mask'] is not None:
            meta=row['mask'];p=sp.ROOT/meta['path'];require(sha(p)==meta['sha256'],'Mask changed')
            m=cv2.imdecode(np.fromfile(str(p),np.uint8),cv2.IMREAD_UNCHANGED)
            require(m is not None and m.shape==(H,W) and np.isin(m,[0,1,255]).all() and 0<np.count_nonzero(m)<W*H,'Invalid mask')
            m=(m!=0).astype(np.uint8)
        labels[v]=mask_labels(m,uv);features[v]=(uv,des)
    print(s,'features',sum(len(x[0]) for x in features.values()),flush=True)
    pairs=choose_pairs(poses);require(bool(pairs),'No eligible pairs')
    edges=[];stats=[];observed=Counter()
    for n,(i,j) in enumerate(pairs,1):
        u,d=features[i];v,e=features[j];matches=sp.reciprocal_matches(bf,d,e)
        p,q=u[matches[:,0]],v[matches[:,1]]
        se=sp.sampson(sp.fundamental(K,poses[i],poses[j]),p,q);sel=se<=2.
        X,err,ang,ok=sp.triangulate(K,poses[i],poses[j],p[sel],q[sel]);ids=matches[sel][ok]
        for (a,b),r,a0 in zip(ids,err[ok],ang[ok]):edges.append((float(r),-float(a0),i,int(a),j,int(b)))
        observed[i]+=len(ids);observed[j]+=len(ids)
        stats.append(dict(view_a=i,view_b=j,mutual_matches=len(matches),epipolar_inliers=int(sel.sum()),triangulated=len(ids)))
        if n%50==0:print(s,'pairs',n,'/',len(pairs),flush=True)
    tr=Tracks()
    for _,_,i,a,j,b in sorted(edges):tr.join((i,a),(j,b))
    groups=tr.groups();points=[];offset=[0];views=[];pixels=[];keyids=[];labs=[];errors=[];parallax=[];support=[];rejected=0
    for group in sorted(groups):
        vv=[v for v,k in group];uv=np.array([features[v][0][k] for v,k in group]);fit=fit_track(K,poses,vv,uv)
        if fit is None:rejected+=1;continue
        X,err,a=fit;ll=[int(labels[v][k]) for v,k in group];known=sum(x>=0 for x in ll);hits=sum(x>=1 for x in ll)
        # Advisory only; outside-mask tracks retained, unknown ROI-only tracks retained.
        support.append(1 if known>=2 and hits>=2 and hits/known>=.6 else (0 if known>=2 else -1))
        points.append(X);views.extend(vv);pixels.extend(uv);keyids.extend(k for v,k in group);labs.extend(ll);errors.extend(err);offset.append(len(views));parallax.append(a)
    lengths=np.diff(offset);counts=Counter(views);P=np.asarray(points,np.float64).reshape(-1,3)
    arrays=dict(points_world=P,track_offsets=np.asarray(offset,np.int64),observation_view_ids=np.asarray(views,np.int32),observation_keypoint_ids=np.asarray(keyids,np.int32),observation_pixels_working=np.asarray(pixels,np.float64).reshape(-1,2),observation_mask_label=np.asarray(labs,np.int8),observation_reprojection_px=np.asarray(errors,np.float64),track_max_parallax_deg=np.asarray(parallax,np.float64),track_advisory_support=np.asarray(support,np.int8),K_working=K)
    out.mkdir(parents=True,exist_ok=True)
    atomic(out/'tracks.npz',lambda f:np.savez_compressed(f,**arrays));write(out/'pairs.json',stats)
    # Short support audit; report zero-coverage views, do not exclude silently.
    r=dict(scene=s,config_sha256=cfg_hash,views_processed=100,views_with_features=sum(len(x[0])>0 for x in features.values()),pairs=len(pairs),pairs_with_points=sum(x['triangulated']>0 for x in stats),pairwise_triangulations=len(edges),track_merge_conflicts=tr.conflicts,track_groups=len(groups),tracks_rejected=rejected,tracks=len(P),tracks_3plus=int((lengths>=3).sum()),observations=len(views),views_with_tracks=len(counts),views_without_tracks=[v for v in range(100) if not counts[v]],advisory_supported_tracks=support.count(1),advisory_low_support_tracks=support.count(0),advisory_unknown_tracks=support.count(-1),median_reprojection_px=float(np.median(errors)) if errors else None,median_max_parallax_deg=float(np.median(parallax)) if parallax else None,per_view=[dict(view=v,features=len(features[v][0]),pairwise_observations=observed[v],track_observations=counts[v]) for v in range(100)],output_sha256={n:sha(out/n) for n in ('tracks.npz','pairs.json')},reference_media_read=False)
    write(out/'receipt.json',r);return r

def check_scene(folder,s,ch):
    r=load(folder/'receipt.json');require(r['scene']==s and r['config_sha256']==ch and r['views_processed']==100 and r['reference_media_read'] is False,'Checkpoint identity')
    require(set(r['output_sha256'])=={'tracks.npz','pairs.json'} and all(sha(folder/n)==h for n,h in r['output_sha256'].items()),'Checkpoint hashes')
    with np.load(folder/'tracks.npz',allow_pickle=False) as z:
        X=z['points_world'];o=z['track_offsets'];v=z['observation_view_ids'];k=z['observation_keypoint_ids'];uv=z['observation_pixels_working'];l=z['observation_mask_label'];e=z['observation_reprojection_px'];a=z['track_max_parallax_deg'];q=z['track_advisory_support']
        require(X.shape==(r['tracks'],3) and o.shape==(len(X)+1,) and o[0]==0 and o[-1]==len(v)==r['observations'] and (np.diff(o)>=2).all(),'CSR shape')
        require(uv.shape==(len(v),2) and k.shape==l.shape==e.shape==v.shape and a.shape==q.shape==(len(X),),'Observation shape')
        require(np.isfinite(X).all() and np.isfinite(uv).all() and np.isfinite(e).all() and np.isfinite(a).all() and (e<=2.).all() and (a>=1.).all() and ((v>=0)&(v<100)).all() and (k>=0).all() and np.isin(l,[-1,0,1,2]).all() and np.isin(q,[-1,0,1]).all(),'Track integrity')
        require(len(set(zip(v.tolist(),k.tolist())))==len(v),'Repeated feature observation')
        require(all(len(set(v[x:y]))==y-x for x,y in zip(o[:-1],o[1:])),'Repeated view in track')
        require(r['tracks_3plus']==int((np.diff(o)>=3).sum()) and r['views_with_tracks']==len(set(v.tolist())),'Track count mismatch')
    return r

def run(verify):
    import pilot_skoltech3d_sparse as sp
    sp.self_test();require((sp.W,sp.H)==(W,H) and (sp.RATIO,sp.EPI,sp.REPROJ,sp.PARALLAX)==(.75,2.,2.,1.),'Pilot parameter mismatch')
    rgb,receipts,audit_hash=sp.provenance()
    fg=sp.PRE/'foreground_global_release_v1';m=load(fg/'manifest.json');r=load(fg/'report.json');c=load(fg/'config.json')
    require(sha(fg/'manifest.json')==MANIFEST==r['manifest_sha256'] and sha(fg/'config.json')==FOREGROUND_CONFIG==m['config_sha256']==r['config_sha256'],'Frozen foreground changed')
    require(r['status']=='frozen_skoltech3d_rgb_foreground_preparation' and r['views']==2000 and r['strict_silhouette_constraints']==0 and all(x['reference_media_read'] is False for x in (r,m,c)) and c['camera_audit_sha256']==audit_hash,'Foreground release mismatch')
    require(all(sha(sp.ROOT/n)==h for n,h in c['source_sha256'].items()),'Foreground source changed')
    rows=defaultdict(dict)
    for row in m['rows']:
        s,v=row['scene'],row['view'];require(v not in rows[s] and not row['strict_silhouette_constraint'] and not row['rgb_zeroing_allowed'],'Bad foreground row')
        require(row['crop_origin']=='roi_visual_review' and row['crop_box_native']==[2*x for x in row['crop_box_half']],'Crop provenance')
        require(row['foreground_mode'] in ('roi_only','approximate_mask') and (row['mask'] is None)==(row['foreground_mode']=='roi_only'),'Mask mode')
        x,y,w,h=row['crop_box_half'];require(min(x,y)>=0 and min(w,h)>0 and x+w<=W and y+h<=H,'Crop bounds')
        if row['mask'] is not None:
            meta=row['mask'];require(sha(sp.ROOT/meta['path'])==meta['sha256'],'Frozen mask changed')
        if row['manual_mask_archive'] is not None:
            meta=row['manual_mask_archive'];require(sha(sp.ROOT/meta['mask_path'])==meta['mask_sha256'],'Archived mask changed')
        rows[s][v]=row
    scenes=sorted(rows);require(len(scenes)==20 and all(set(rows[s])==set(range(100)) for s in scenes) and set(rgb)=={(s,v) for s in scenes for v in rows[s]},'View coverage')
    out=sp.PRE/'sparse_tracks_v1';cp=out/'config.json'
    cfg=dict(runner_sha256=sha(__file__),pilot_runner_sha256=sha(sp.__file__),foreground_manifest_sha256=MANIFEST,foreground_config_sha256=FOREGROUND_CONFIG,camera_audit_sha256=audit_hash,working_size=[W,H],scenes=scenes,params=PARAMS,opencv=cv2.__version__,numpy=np.__version__,reference_media_read=False)
    if cp.exists():require(load(cp)==cfg,'Sparse config changed; preserve prior run')
    else:require(not verify,'Build first');write(cp,cfg)
    ch=sha(cp);summaries=[]
    for s in scenes:
        folder=out/'scenes'/s
        if not (folder/'receipt.json').exists():require(not verify,'Incomplete scene '+s);run_scene(sp,s,rows[s],rgb,receipts,folder,ch)
        rr=check_scene(folder,s,ch);summaries.append(rr);print('SCENE',json.dumps({k:v for k,v in rr.items() if k not in ('per_view','output_sha256')},allow_nan=False),flush=True)
    report=dict(status='complete_sparse_tracks' if all(x['tracks']>0 and x['views_with_tracks']==100 for x in summaries) else 'sparse_tracks_complete_with_coverage_warnings',config_sha256=ch,scenes_processed=20,views_processed=2000,views_with_tracks=sum(x['views_with_tracks'] for x in summaries),pairwise_triangulations=sum(x['pairwise_triangulations'] for x in summaries),tracks=sum(x['tracks'] for x in summaries),tracks_3plus=sum(x['tracks_3plus'] for x in summaries),observations=sum(x['observations'] for x in summaries),advisory_supported_tracks=sum(x['advisory_supported_tracks'] for x in summaries),reference_media_read=False,depth_ranges_generated=False,metric_calibration_validated=False,training_performed=False,scene_receipt_sha256={s:sha(out/'scenes'/s/'receipt.json') for s in scenes},scenes=summaries,caveats='Supplied poses may be scanner refined. Tracks are distinct feature tracks, not guaranteed unique physical points. ROI features can include background; mask labels are advisory, never a hard exclusion. Accepted reprojection is not independent accuracy. No visibility inferred for unobserved views.')
    rp=out/'report.json'
    if rp.exists():require(load(rp)==report,'Report changed')
    else:require(not verify,'Missing report');write(rp,report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('scenes','scene_receipt_sha256')},indent=2),flush=True);print('REPORT:',rp)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
    for mode in ('build','verify','self-test'):g.add_argument('--'+mode,action='store_true')
    args=p.parse_args();self_test()
    if not args.self_test:run(args.verify)
