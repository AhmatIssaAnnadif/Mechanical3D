"""RGB/pose-only MVS triplets and sparse axial-depth range candidates.
Run beside build_skoltech3d_sparse_tracks.py from Mechanical3D root.
No scanner depth/mesh reads; no training. All 2000 reference views retained.
--build creates scene checkpoints; --verify checks completed output.
"""
import argparse
import json
from collections import Counter
from pathlib import Path
import tempfile
import numpy as np

W,H=1184,976
SPARSE_SHA='e8bd6f087d01de68594bf4d126e12a495c1a147f74f477247bbd1c9e6101d7bf'
FG_SHA='b7291b5cbd8a37bdd23becced190d2b3438af38ed5d97268830ff9227077191f'
FG_CFG='1b603d3c36e4b956ac626f176d7a2e1c95d89be630d9425db022bce0398f08d0'
P=dict(axis_min_deg=3.,axis_max_deg=35.,axis_target_deg=12.,min_baseline=1e-6,
       min_points=30,min_cells=8,grid=[16,12],quantiles=[.02,.98],
       median_padding=.10,span_padding=.25,near_floor_fraction=.10,hypotheses=32)

def require(ok,msg):
    if not ok:raise RuntimeError(msg)

def angle(a,b):
    return float(np.degrees(np.arccos(np.clip(a[2]@b[2],-1.,1.))))

def choose_sources(ref,poses,labels,track_support):
    # labels: -2 absent, -1 observed without mask, 0 outside, 1 dilated, 2 inside.
    ids=np.flatnonzero(labels[:,ref]>=-1)
    R,_,C=poses[ref]; candidates=[]
    for j,(S,_,D) in sorted(poses.items()):
        if j==ref:continue
        a=angle(R,S)
        if not P['axis_min_deg']<=a<=P['axis_max_deg'] or np.linalg.norm(C-D)<=P['min_baseline']:continue
        shared=labels[ids,j]>=-1
        # Unknown and outside-mask observations still count; advisory hits get extra weight.
        wt=1.+.5*(track_support[ids]==1)+.5*((labels[ids,ref]>=1)&(labels[ids,j]>=1))
        score=float(wt[shared].sum()); geom=1./(1.+abs(a-P['axis_target_deg'])/20.)
        candidates.append(dict(view=j,angle=a,shared=shared,weight=wt,weighted=score,geom=geom))
    require(len(candidates)>=2,f'Fewer than two eligible source cameras for {ref}')
    a=max(candidates,key=lambda c:(c['weighted']*c['geom'],c['geom'],-c['view']))
    def second(c):
        novel=c['shared']&~a['shared']
        separation=angle(poses[a['view']][0],poses[c['view']][0])
        score=(float(c['weight'][novel].sum())+.5*c['weighted'])*c['geom']
        return score, min(separation,20.),c['geom'],-c['view']
    b=max((c for c in candidates if c['view']!=a['view']),key=second)
    return [a['view'],b['view']],dict(eligible_sources=len(candidates),
        reference_tracks=len(ids),shared_counts=[int(c['shared'].sum()) for c in (a,b)],
        shared_union=int((a['shared']|b['shared']).sum()),shared_all_three=int((a['shared']&b['shared']).sum()),
        optical_axis_deg=[a['angle'],b['angle']],source_axis_separation_deg=angle(poses[a['view']][0],poses[b['view']][0]),
        selection_mode='observed_track_overlap' if (a['shared']|b['shared']).any() else 'geometry_only_no_shared_tracks')

def inside(uv,box):
    x,y,w,h=box
    return np.isfinite(uv).all(axis=1)&(uv[:,0]>=x)&(uv[:,0]<x+w)&(uv[:,1]>=y)&(uv[:,1]<y+h)

def cells(uv,box):
    x,y,w,h=box;gx,gy=P['grid'];u=uv[inside(uv,box)]
    if not len(u):return 0
    xy=np.floor((u-[x,y])/[w,h]*[gx,gy]).astype(int)
    xy=np.clip(xy,[0,0],[gx-1,gy-1])
    return len(np.unique(xy[:,0]+gx*xy[:,1]))

def interval(z):
    z=np.asarray(z,float);z=z[np.isfinite(z)&(z>0)]
    require(len(z)>0,'No positive finite depth')
    lo,hi=np.quantile(z,P['quantiles']);med=float(np.median(z))
    pad=max(P['median_padding']*med,P['span_padding']*(hi-lo))
    near=max(P['near_floor_fraction']*lo,lo-pad);far=hi+pad
    require(np.isfinite([near,far]).all() and 0<near<far,'Invalid range')
    return float(near),float(far)

def inverse_grid(near,far):
    d=1./np.linspace(1./near,1./far,P['hypotheses'])
    require(np.isfinite(d).all() and (np.diff(d)>0).all(),'Invalid inverse-depth grid')
    return d.tolist()

def range_for_ref(ref,src,pose,K,X,labels,support,uv,box,mode):
    R,t,_=pose;cam=X@R.T+t;z=cam[:,2];p=cam@K.T
    with np.errstate(divide='ignore',invalid='ignore'):projected=p[:,:2]/p[:,2:]
    pos=np.isfinite(z)&(z>0);obs=pos&(labels[:,ref]>=-1)&inside(uv,box)
    shared=obs&((labels[:,src[0]]>=-1)|(labels[:,src[1]]>=-1))
    ref_ad=obs&(labels[:,ref]>=1)&(support==1)
    shared_ad=ref_ad&((labels[:,src[0]]>=1)|(labels[:,src[1]]>=1))
    tiers=[]
    if mode=='approximate_mask':tiers.extend([('shared_advisory',shared_ad),('reference_advisory',ref_ad)])
    tiers.extend([('shared_roi_observations',shared),('reference_roi_observations',obs)])
    stats={name:dict(points=int(sel.sum()),cells=cells(uv[sel],box)) for name,sel in tiers}
    name=None;local=None
    for n,sel in tiers:
        if stats[n]['points']>=P['min_points'] and stats[n]['cells']>=P['min_cells']:
            name=n;local=interval(z[sel]);break
    # A projection into an unobserved view is not a visibility assertion.
    # Conservative scene envelope from all ROI-projected tracks, including background.
    prior=pos&inside(projected,box);prior_mode='scene_projected_roi'
    if int(prior.sum())<P['min_points']:
        prior=pos;prior_mode='scene_positive_depth_fallback'
    require(prior.any(),'No positive scene depth prior')
    prior_range=interval(z[prior]);near,far=prior_range
    # Never make the final interval narrower than the scene prior or qualified local interval.
    if local is not None:near=min(near,local[0]);far=max(far,local[1])
    # When local support is sparse, preserve its extrema too (few samples, not robust quantiles).
    elif obs.any():
        zz=z[obs];lo=float(zz.min());hi=float(zz.max());pad=.10*float(np.median(zz))
        near=min(near,max(.1*lo,lo-pad));far=max(far,hi+pad)
    flags=[]
    if local is None:flags.append('insufficient_local_spatial_support')
    elif name.startswith('reference_'):flags.append('reference_only_local_range')
    if mode=='roi_only' or name is None or name.endswith('roi_observations'):flags.append('object_background_not_separated')
    if prior_mode!='scene_projected_roi':flags.append('scene_prior_without_roi_restriction')
    if far/near>3.:flags.append('wide_depth_ratio')
    d=inverse_grid(near,far)
    return dict(near=near,far=far,depth_values=d,depth_convention='axial_camera_z',depth_unit='camera_pose_units_unverified',
        range_origin=name or 'scene_prior_fallback',local_range=list(local) if local else None,local_support=stats,
        scene_prior_mode=prior_mode,scene_prior_points=int(prior.sum()),scene_prior_range=list(prior_range),
        observed_reference_tracks=int(obs.sum()),observed_shared_tracks=int(shared.sum()),range_flags=flags,
        scene_prior_is_visibility=False,full_scene_preprocessing=True)

def self_test():
    def rot(a):
        a=np.deg2rad(a);c,s=np.cos(a),np.sin(a);return np.array([[c,0,s],[0,1,0],[-s,0,c]])
    poses={i:(rot(i*8),np.array([-.1*i,0,0]),np.array([.1*i,0,0])) for i in range(5)}
    labels=np.full((40,5),-2,np.int8);labels[:,0]=2;labels[:25,1]=2;labels[20:,2]=2;labels[:4,3]=0
    support=np.ones(40,np.int8);src,diag=choose_sources(0,poses,labels,support)
    require(set(src)=={1,2} and diag['shared_union']==40,'Source overlap / coverage test')
    absent=labels.copy();absent[:,1:]=-2
    require(choose_sources(0,poses,absent,support)[1]['selection_mode']=='geometry_only_no_shared_tracks','Geometry fallback test')
    K=np.array([[100.,0,50.],[0,100.,50.],[0,0,1.]])
    uv=np.array([(10+20*(i%5),10+20*(i//5)) for i in range(40)],float)
    z=np.linspace(1.,2.,40);X=np.column_stack([(uv[:,0]-50)*z/100,(uv[:,1]-50)*z/100,z])
    box=[0,0,200,200];pose=(np.eye(3),np.zeros(3),np.zeros(3))
    out=range_for_ref(0,[1,2],pose,K,X,labels,support,uv,box,'approximate_mask')
    require(out['range_origin']=='shared_advisory' and out['near']<1 and out['far']>2 and len(out['depth_values'])==32,'Local range test')
    low=labels.copy();low[2:,0]=-2
    out=range_for_ref(0,[1,2],pose,K,X,low,support,uv,box,'roi_only')
    require(out['range_origin']=='scene_prior_fallback' and 'insufficient_local_spatial_support' in out['range_flags'],'Sparse fallback test')
    require(cells(np.repeat([[10.,10.]],40,axis=0),box)==1,'Spatial coverage test')
    require(np.allclose(inverse_grid(1.,2.)[::31],[1.,2.]),'Inverse grid endpoints')
    print('MVS PLAN SELF TEST OK (source overlap, geometry fallback, depth intervals, spatial cells, inverse grid)',flush=True)

def make_rows(sp,s,folder,fgrows):
    data=sp.load(sp.SOURCE/'cameras'/f'{s}.json');K=sp.resize_k(np.asarray(data['K_cv']),W,H,data['width'],data['height'])
    poses={r['view']:sp.camera(r) for r in data['poses']};require(set(poses)==set(range(100)),'Camera coverage')
    with np.load(folder/'tracks.npz',allow_pickle=False) as a:
        X=a['points_world'];o=a['track_offsets'];v=a['observation_view_ids'];pix=a['observation_pixels_working'];lab=a['observation_mask_label'];support=a['track_advisory_support']
        require(np.allclose(K,a['K_working'],rtol=0,atol=1e-10),'Working K mismatch')
    tids=np.repeat(np.arange(len(X)),np.diff(o));labels=np.full((len(X),100),-2,np.int8);labels[tids,v]=lab
    result=[]
    for ref in range(100):
        src,sel=choose_sources(ref,poses,labels,support);r=fgrows[ref]
        uv=np.full((len(X),2),np.nan);q=v==ref;uv[tids[q]]=pix[q]
        ran=range_for_ref(ref,src,poses[ref],K,X,labels,support,uv,r['crop_box_half'],r['foreground_mode'])
        result.append(dict(scene=s,reference_view=ref,source_views=src,view_ids=[ref]+src,
            foreground_modes=[fgrows[j]['foreground_mode'] for j in [ref]+src],
            crop_boxes_native=[fgrows[j]['crop_box_native'] for j in [ref]+src],selection=sel,depth_range=ran,
            reference_media_read=False,nbv_subset_safe=False))
    return result

def summarize(rows):
    return dict(views=len(rows),range_origins=dict(Counter(r['depth_range']['range_origin'] for r in rows)),
        selection_modes=dict(Counter(r['selection']['selection_mode'] for r in rows)),
        range_flags=dict(Counter(f for r in rows for f in r['depth_range']['range_flags'])),
        shared_union_min=min(r['selection']['shared_union'] for r in rows),
        shared_union_median=float(np.median([r['selection']['shared_union'] for r in rows])),
        depth_ratio_min=min(r['depth_range']['far']/r['depth_range']['near'] for r in rows),
        depth_ratio_median=float(np.median([r['depth_range']['far']/r['depth_range']['near'] for r in rows])),
        depth_ratio_max=max(r['depth_range']['far']/r['depth_range']['near'] for r in rows))

def check_rows(rows,s,fgrows):
    require(len(rows)==100 and [r['reference_view'] for r in rows]==list(range(100)),'Reference coverage')
    for r in rows:
        ids=r['view_ids'];d=r['depth_range'];sel=r['selection']
        require(r['scene']==s and ids==[r['reference_view']]+r['source_views'] and len(set(ids))==3 and set(ids)<=set(range(100)),'Triplet identity')
        require(r['crop_boxes_native']==[fgrows[j]['crop_box_native'] for j in ids] and r['foreground_modes']==[fgrows[j]['foreground_mode'] for j in ids],'Crop/mode identity')
        require(r['reference_media_read'] is False and r['nbv_subset_safe'] is False and d['scene_prior_is_visibility'] is False,'Policy mismatch')
        require(0<d['near']<d['far'] and np.allclose(d['depth_values'],inverse_grid(d['near'],d['far']),rtol=1e-12,atol=0),'Depth grid mismatch')
        require(all(P['axis_min_deg']<=a<=P['axis_max_deg'] for a in sel['optical_axis_deg']) and 0<=sel['shared_all_three']<=min(sel['shared_counts'])<=sel['shared_union']<=sel['reference_tracks'],'Selection integrity')
        require(sel['shared_union']==sum(sel['shared_counts'])-sel['shared_all_three'],'Shared counts mismatch')
    return summarize(rows)

def run(verify):
    import build_skoltech3d_sparse_tracks as st
    import pilot_skoltech3d_sparse as sp
    sha,load,write=st.sha,st.load,st.write
    rgb,receipts,audit_hash=sp.provenance();pre=sp.PRE;fg=pre/'foreground_global_release_v1';sr=pre/'sparse_tracks_v1'
    mc=load(fg/'config.json');m=load(fg/'manifest.json');mr=load(fg/'report.json');sc=load(sr/'config.json');rep=load(sr/'report.json')
    require(sha(fg/'manifest.json')==FG_SHA==mr['manifest_sha256'] and sha(fg/'config.json')==FG_CFG==m['config_sha256']==mr['config_sha256'],'Foreground release changed')
    require(sha(sr/'config.json')==SPARSE_SHA==rep['config_sha256'] and sc['foreground_manifest_sha256']==FG_SHA and sc['foreground_config_sha256']==FG_CFG,'Sparse configuration changed')
    require(sc['runner_sha256']==sha(st.__file__) and sc['pilot_runner_sha256']==sha(sp.__file__) and sc['params']==st.PARAMS,'Sparse source changed')
    require(sc['camera_audit_sha256']==mc['camera_audit_sha256']==audit_hash and all(x['reference_media_read'] is False for x in [mc,m,mr,sc,rep]),'Camera or reference policy changed')
    require(mr['status']=='frozen_skoltech3d_rgb_foreground_preparation' and mr['views']==2000 and rep['status']=='complete_sparse_tracks' and rep['views_with_tracks']==2000 and rep['tracks']==83493 and rep['observations']==478144,'Source report mismatch')
    require(all(sha(sp.ROOT/n)==h for n,h in mc['source_sha256'].items()),'Foreground source changed')
    fgrows={}
    for r in m['rows']:
        s,j=r['scene'],r['view'];d=fgrows.setdefault(s,{})
        require(j not in d and r['crop_box_native']==[2*x for x in r['crop_box_half']] and not r['strict_silhouette_constraint'] and not r['rgb_zeroing_allowed'],'Invalid foreground row');d[j]=r
        if r['mask'] is not None:require(sha(sp.ROOT/r['mask']['path'])==r['mask']['sha256'],'Mask changed')
        if r['manual_mask_archive'] is not None:
            a=r['manual_mask_archive'];require(sha(sp.ROOT/a['mask_path'])==a['mask_sha256'],'Archived mask changed')
    scenes=sorted(fgrows);require(scenes==sc['scenes'] and len(scenes)==20 and all(set(d)==set(range(100)) for d in fgrows.values()),'Scene coverage')
    require(set(rgb)=={(s,j) for s in scenes for j in fgrows[s]},'RGB coverage mismatch')
    recs={r['scene']:r for r in rep['scenes']}
    for s in scenes:
        folder=sr/'scenes'/s
        require(sha(folder/'receipt.json')==rep['scene_receipt_sha256'][s] and st.check_scene(folder,s,SPARSE_SHA)==recs[s],'Sparse checkpoint changed')
    out=pre/'mvs_triplets_ranges_v1';cp=out/'config.json'
    cfg=dict(runner_sha256=sha(__file__),sparse_config_sha256=SPARSE_SHA,sparse_report_sha256=sha(sr/'report.json'),foreground_manifest_sha256=FG_SHA,foreground_config_sha256=FG_CFG,camera_audit_sha256=audit_hash,scenes=scenes,params=P,working_size=[W,H],numpy=np.__version__,reference_media_read=False,nbv_subset_safe=False)
    if cp.exists():require(load(cp)==cfg,'MVS plan configuration changed')
    else:require(not verify,'Build first');write(cp,cfg)
    ch=sha(cp);summaries=[];all_rows=[];hashes={}
    for s in scenes:
        d=out/'scenes'/s;rp=d/'receipt.json';mp=d/'triplets.json'
        if rp.exists():
            r=load(rp);require(r['scene']==s and r['config_sha256']==ch and r['triplets_sha256']==sha(mp),'MVS checkpoint changed');rows=load(mp)
            require(r['summary']==check_rows(rows,s,fgrows[s]),'Checkpoint statistics mismatch')
        else:
            require(not verify,'Missing scene '+s);rows=make_rows(sp,s,sr/'scenes'/s,fgrows[s]);summary=check_rows(rows,s,fgrows[s]);write(mp,rows)
            r=dict(scene=s,config_sha256=ch,triplets_sha256=sha(mp),summary=summary);write(rp,r)
        summaries.append(dict(scene=s,**r['summary']));all_rows.extend(rows);hashes[s]=sha(rp);print('SCENE',json.dumps(summaries[-1]),flush=True)
    require(len(all_rows)==2000 and len({(r['scene'],r['reference_view']) for r in all_rows})==2000,'Final coverage mismatch')
    mp=out/'manifest.json';manifest=dict(config_sha256=ch,rows=all_rows,reference_media_read=False,nbv_subset_safe=False)
    if mp.exists():require(load(mp)==manifest,'Manifest changed')
    else:require(not verify,'Missing manifest');write(mp,manifest)
    report=dict(status='mvs_triplets_and_depth_ranges_complete',config_sha256=ch,manifest_sha256=sha(mp),scenes_processed=20,triplets=2000,views_per_triplet=3,depth_hypotheses=32,summary=summarize(all_rows),scene_receipt_sha256=hashes,scenes=summaries,reference_media_read=False,metric_calibration_validated=False,training_performed=False,nbv_subset_safe=False,caveats='One triplet per reference. Full-sequence tracks and scene prior are not NBV subset-safe. Scene projections are not visibility. Depth intervals are candidate search bounds in camera units, not validated metric or dense surface coverage. ROI may contain background; masks are advisory. Supplied poses may be scanner refined.')
    rp=out/'report.json'
    if rp.exists():require(load(rp)==report,'Report changed')
    else:require(not verify,'Missing report');write(rp,report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('scenes','scene_receipt_sha256')},indent=2),flush=True);print('REPORT:',rp)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);g=ap.add_mutually_exclusive_group(required=True)
    for a in ['build','verify','self-test']:g.add_argument('--'+a,action='store_true')
    args=ap.parse_args();self_test()
    if not args.self_test:run(args.verify)
