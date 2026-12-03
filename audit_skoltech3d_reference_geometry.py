"""Read-only PLY inventory and sampled mesh/depth/pose consistency audit.
No changes to frozen inputs; no calibration fitting, scaling or training.
Run from Mechanical3D root with --audit. Open3D required for the real audit.
"""
import argparse
from pathlib import Path
from collections import Counter
import json
import numpy as np

FREEZE='452e53f969260693a9fef953fdc33bf19e187d24e3dd12dcb2d7a1e55af6d5f7'
DEPTH_CFG='e4fadb800b254b018d614df64712954c698cb1532e2b8c90e309a8aa06b4606e'
VIEWS=[0,25,50,75,99]
N=4096
# Diagnostic criteria fixed before running raycasts; not a metrology tolerance.
GATE=dict(min_hit_fraction=.99,min_fraction_within_rel_005=.95,max_median_relative_error=.001)

def require(ok,msg):
    if not ok:raise RuntimeError(msg)

def rays(K,R,t,uv):
    q=np.column_stack([uv,np.ones(len(uv))])@np.linalg.inv(K).T
    q=q/q[:,2,None]
    C=-R.T@t
    return np.column_stack([np.broadcast_to(C,q.shape),q@R]).astype(np.float32),np.linalg.norm(q,axis=1)

def sample(z,n=N):
    ids=np.flatnonzero(np.isfinite(z)&(z>0))
    require(len(ids)>0,'No valid reference depth')
    # deterministic equal-population raster strata, no mask filtering
    ids=ids[((np.arange(min(n,len(ids)))+.5)*len(ids)/min(n,len(ids))).astype(np.int64)]
    y,x=np.unravel_index(ids,z.shape)
    return np.column_stack([x,y]),z[y,x].astype(np.float64)

def compare(pred,gt,norm):
    hit=np.isfinite(pred)&(pred>0)
    a=pred[hit];b=gt[hit];e=np.abs(a-b);rel=e/b
    radial=np.abs(a*norm[hit]-b)/b
    def med(x):return float(np.median(x)) if len(x) else None
    r=dict(samples=len(gt),hits=int(hit.sum()),hit_fraction=float(hit.mean()),
           median_abs_error_camera_units=med(e),p95_abs_error_camera_units=float(np.quantile(e,.95)) if len(e) else None,
           median_relative_error=med(rel),median_radial_relative_error=med(radial),
           fraction_within_rel_005=float(np.count_nonzero(rel<=.005)/len(gt)),
           median_mesh_to_depth_ratio=med(a/b))
    r['gate_passed']=bool(r['hit_fraction']>=GATE['min_hit_fraction'] and r['fraction_within_rel_005']>=GATE['min_fraction_within_rel_005'] and r['median_relative_error'] is not None and r['median_relative_error']<=GATE['max_median_relative_error'])
    return r

def self_test():
    K=np.array([[800.,0,400.],[0,800.,300.],[0,0,1.]])
    R=np.array([[0.,0,1.],[0,1.,0],[-1.,0,0]])
    t=np.array([.2,-.1,.3]);uv=np.array([[400.,300.],[600.,400.],[100.,150.]])
    rr,n=rays(K,R,t,uv);C=rr[:,:3];D=rr[:,3:]
    X=C+2*D;cam=X@R.T+t
    require(np.allclose(cam[:,2],2,atol=1e-6),'Axial ray convention')
    p=cam@K.T;require(np.allclose(p[:,:2]/p[:,2,None],uv,atol=1e-4),'Ray reprojection')
    require(compare(np.full(3,2.),np.full(3,2.),n)['gate_passed'],'Gate pass')
    require(not compare(np.full(3,2000.),np.full(3,2.),n)['gate_passed'],'Scale mismatch')
    require(not compare(np.array([2.,np.inf,2.]),np.full(3,2.),n)['gate_passed'],'Miss counted')
    z=np.array([[1.,np.nan],[2.,3.]]);u,d=sample(z,3);require(d.tolist()==[1.,2.,3.],'Sample validity')
    print('REFERENCE GEOMETRY SELF TEST OK (rays, pixel centers, axial depth, scale mismatch, misses, sampling)',flush=True)

def mesh_info(mesh):
    v=np.asarray(mesh.vertices);f=np.asarray(mesh.triangles)
    require(v.ndim==2 and v.shape[1]==3 and len(v)>0 and np.isfinite(v).all(),'Invalid vertices')
    require(f.ndim==2 and f.shape[1]==3 and len(f)>0 and f.min()>=0 and f.max()<len(v),'Invalid triangle indices')
    lo=v.min(axis=0);hi=v.max(axis=0)
    return dict(vertices=len(v),triangles=len(f),bbox_min=lo.tolist(),bbox_max=hi.tolist(),bbox_extent=(hi-lo).tolist())

def run():
    import open3d as o3d
    import build_skoltech3d_sparse_tracks as st
    import freeze_audit_skoltech3d_depths as da
    import audit_skoltech3d_inputs as au
    sha,load,write=st.sha,st.load,st.write
    root=au.ROOT;pre=au.PRE;lp=pre/'mvs_input_freeze_v1'/'release.json';dp=pre/'reference_depth_audit_v1'
    require(sha(lp)==FREEZE,'Input freeze changed');lock=load(lp)
    require(lock['status']=='frozen_skoltech3d_mvs_inputs' and lock['policy']['role']=='external_evaluation_only' and all(sha(root/n)==h for n,h in lock['sources_sha256'].items()),'Frozen input source changed')
    dr=load(dp/'report.json')
    require(sha(dp/'config.json')==DEPTH_CFG==dr['config_sha256'] and dr['input_freeze_sha256']==FREEZE and dr['status']=='reference_depth_coverage_audit_complete' and dr['depth_maps_verified']==2000 and not dr['inputs_modified'],'Depth audit changed')
    require(dr['summary']['valid']==583886818 and dr['summary']['valid_in_range']==583717304,'Depth audit counts changed')
    require(sha(da.__file__)==lock['runner_sha256'],'Depth runner changed')
    _,receipts=au.verify_inputs();core,opt,_,_=au.full.verify_selection()
    meshes=[r for r in core+opt if r['modality'] in ('mesh','occluded','validation_scan')]
    require(Counter(r['modality'] for r in meshes)=={'mesh':20,'occluded':20,'validation_scan':70},'PLY inventory mismatch')
    depths={(r['scene'],int(r['view'])):r for r in core if r['modality']=='reference_depth'}
    require(len(depths)==2000,'Depth inventory mismatch')
    camroot=pre/'input_camera_audit_v1';cr=load(camroot/'report.json');scenes=sorted(dr['scene_sha256'])
    require(len(scenes)==20 and all(sha(dp/'scenes'/f'{s}.json')==dr['scene_sha256'][s] for s in scenes),'Depth checkpoint changed')
    out=pre/'reference_geometry_audit_v1';cp=out/'config.json'
    cfg=dict(runner_sha256=sha(__file__),input_freeze_sha256=FREEZE,depth_report_sha256=sha(dp/'report.json'),camera_report_sha256=sha(camroot/'report.json'),views=VIEWS,samples_per_view=N,gate=GATE,open3d=o3d.__version__,numpy=np.__version__,reference_only=True,fit_scale=False)
    if cp.exists():require(load(cp)==cfg,'Geometry configuration changed')
    else:write(cp,cfg)
    ch=sha(cp);allsc=[];hashes={}
    # Exercise actual ray engine before reading real meshes.
    tri=o3d.geometry.TriangleMesh();tri.vertices=o3d.utility.Vector3dVector([[-2,-2,2],[2,-2,2],[0,2,2]]);tri.triangles=o3d.utility.Vector3iVector([[0,1,2]])
    engine=o3d.t.geometry.RaycastingScene();engine.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(tri))
    ans=engine.cast_rays(o3d.core.Tensor(np.array([[0,0,0,.2,0,1]],np.float32)))['t_hit'].numpy()
    require(np.allclose(ans,[2.],atol=1e-5),'Open3D ray parameter test');del engine,tri
    print('OPEN3D RAYCAST SELF TEST OK',flush=True)
    def checked(r):
        require(r['storage_role']=='reference','Not reference')
        p=au.full.target(r);h=au.full.pilot.inspect_local(p,r);require(h==receipts[r['path']]['sha256'],'Reference hash mismatch '+r['path']);return p,h
    for s in scenes:
        camfile=camroot/'cameras'/f'{s}.json';require(sha(camfile)==cr['output_sha256'][f'cameras/{s}.json'],'Camera file changed')
        cam=load(camfile);K=np.asarray(cam['K_cv']);poses={p['view']:p for p in cam['poses']};require(cam['scene']==s and (cam['width'],cam['height'])==(da.W,da.H) and set(poses)==set(range(100)),'Camera mismatch')
        drows={r['view']:r for r in load(dp/'scenes'/f'{s}.json')['rows']}
        pp=out/'scenes'/f'{s}.json';old=load(pp) if pp.exists() else None
        sr=sorted([r for r in meshes if r['scene']==s],key=lambda r:(r['modality']!='mesh',r['path']))
        require(sum(r['modality']=='mesh' for r in sr)==sum(r['modality']=='occluded' for r in sr)==1,'Missing scene meshes')
        files=[];preds=[]
        for r in sr:
            path,h=checked(r);ident=dict(member=r['path'],modality=r['modality'],sha256=h)
            if old is not None:
                prev=next(x for x in old['ply_files'] if x['member']==r['path']);require(all(prev[k]==v for k,v in ident.items()),'PLY checkpoint mismatch');files.append(prev);continue
            mesh=o3d.io.read_triangle_mesh(str(path));info=mesh_info(mesh);files.append(dict(**ident,**info))
            if r['modality']=='mesh':
                engine=o3d.t.geometry.RaycastingScene();engine.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
            del mesh
        for v in VIEWS:
            path,h=checked(depths[s,v]);require(h==drows[v]['reference_sha256'],'Depth receipt changed');ident=dict(view=v,depth_sha256=h)
            if old is not None:
                prev=next(x for x in old['ray_checks'] if x['view']==v);require(all(prev[k]==val for k,val in ident.items()),'Ray checkpoint mismatch');preds.append(prev);continue
            z=da.decode(path);uv,gt=sample(z);p=poses[v];rr,norm=rays(K,np.asarray(p['R']),np.asarray(p['t']),uv)
            hit=engine.cast_rays(o3d.core.Tensor(rr))['t_hit'].numpy().astype(np.float64)
            preds.append(dict(**ident,**compare(hit,gt,norm)))
        if old is None:del engine
        rec=dict(scene=s,config_sha256=ch,ply_files=files,ray_checks=preds,all_sampled_views_passed=all(r['gate_passed'] for r in preds))
        if old is not None:require(old==rec,'Scene checkpoint mismatch')
        else:write(pp,rec)
        hashes[s]=sha(pp);allsc.append(rec)
        print('SCENE',s,'PLY',len(files),'ray views passed',sum(r['gate_passed'] for r in preds),'/',len(preds),'worst median relative error',max((r['median_relative_error'] for r in preds if r['median_relative_error'] is not None),default=None),flush=True)
    require(sha(lp)==FREEZE and all(sha(root/n)==h for n,h in lock['sources_sha256'].items()),'Frozen source changed during audit')
    rs=[r for s in allsc for r in s['ray_checks']];counts=Counter(r['modality'] for s in allsc for r in s['ply_files']);require(sum(counts.values())==110 and len(rs)==100,'Incomplete geometry audit')
    bad=[s['scene'] for s in allsc if not s['all_sampled_views_passed']]
    report=dict(status='reference_geometry_consistency_audit_complete' if not bad else 'reference_geometry_consistency_review_required',config_sha256=ch,input_freeze_sha256=FREEZE,ply_files_verified=sum(counts.values()),ply_modalities=dict(counts),scenes=20,sampled_views=len(rs),sampled_rays=sum(r['samples'] for r in rs),rays_hitting_mesh=sum(r['hits'] for r in rs),sampled_views_passed=sum(r['gate_passed'] for r in rs),scenes_with_warnings=bad,scene_sha256=hashes,reference_media_read=True,mesh_depth_pose_consistency_sampled=not bad,metric_calibration_validated=False,inputs_modified=False,training_performed=False,caveats='Raw axial Z compared to cleaned mesh in supplied world units, no fitted scale. Sampled agreement is internal consistency, not independent metric calibration. Occluding and validation meshes structurally checked only, not accuracy or occlusion evaluation. Reference masks may remove occluded surfaces. No reference-derived input tuning.')
    rp=out/'report.json'
    if rp.exists():require(load(rp)==report,'Report changed')
    else:write(rp,report)
    print(json.dumps(report,indent=2));print('REPORT:',rp)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True);g.add_argument('--audit',action='store_true');g.add_argument('--self-test',action='store_true');a=p.parse_args();self_test()
    if a.audit:run()
