"""Freeze external MVS inputs, then audit reference depth coverage separately.
No tuning, no target-derived input changes. Run from Mechanical3D root.
--freeze verifies all input media; --audit-depths reads scanner depth only
AFTER a matching input freeze. Mesh/unit calibration is a later audit.
"""
import argparse
from pathlib import Path
from collections import Counter
import json
import tempfile
import numpy as np
from PIL import Image

PLAN_SHA='24f7dfde735ad66ccc830406467569801bd57cc24622a60c9ec2902a631f81bf'
MANIFEST_SHA='e298d1e587f52714ebcc90ee98a9d5f5bb8501708d38cd7c492e7e882629800b'
W,H=2368,1952
POLICY=dict(role='external_evaluation_only',input_changes_from_reference=False,training_or_hyperparameter_selection=False,
    scene_exclusion_from_reference=False,depth_encoding='RGBA bytes little-endian float32',valid='finite and strictly positive',
    comparison='raw decoded depth versus frozen camera-unit near/far; conditional on same units and axial convention',
    coverage_denominator='all valid native reference pixels; crop and range intersection also reported separately',
    mask_used_for_reference_validity=False,nbv_subset_safe=False,metric_calibration_validated=False)

def require(ok,msg):
    if not ok:raise RuntimeError(msg)

def decode(path,size=(W,H)):
    with Image.open(path) as im:
        require(im.format=='PNG' and im.mode=='RGBA' and im.size==size,'Unexpected reference PNG format/size: '+str(path))
        a=np.asarray(im)
    require(a.dtype==np.uint8 and a.shape==(size[1],size[0],4),'Invalid RGBA bytes')
    return np.ascontiguousarray(a).view('<f4').reshape(size[1],size[0])

def measure(z,box,near,far):
    h,w=z.shape;x,y,bw,bh=box
    require(all(isinstance(i,int) for i in box) and min(x,y)>=0 and min(bw,bh)>0 and x+bw<=w and y+bh<=h,'Invalid crop')
    require(np.isfinite([near,far]).all() and 0<near<far,'Invalid frozen range')
    valid=np.isfinite(z)&(z>0);inside=valid&(z>=near)&(z<=far)
    crop=np.s_[y:y+bh,x:x+bw];n=int(valid.sum());c=int(valid[crop].sum());i=int(inside.sum());ci=int(inside[crop].sum())
    vals=z[valid];q=np.quantile(vals,[0,.02,.5,.98,1]).tolist() if n else None
    return dict(pixels=int(z.size),valid=n,nan=int(np.isnan(z).sum()),positive_inf=int(np.isposinf(z).sum()),negative_inf=int(np.isneginf(z).sum()),finite_nonpositive=int((np.isfinite(z)&(z<=0)).sum()),
        valid_in_crop=c,valid_in_range=i,valid_in_crop_and_range=ci,below_near=int((valid&(z<near)).sum()),above_far=int((valid&(z>far)).sum()),
        raw_depth_quantiles=q)

def summary(rows):
    keys=('pixels','valid','nan','positive_inf','negative_inf','finite_nonpositive','valid_in_crop','valid_in_range','valid_in_crop_and_range','below_near','above_far')
    d={k:sum(r[k] for r in rows) for k in keys}
    def frac(a,b):return a/b if b else None
    d.update(views=len(rows),empty_valid_views=sum(r['valid']==0 for r in rows),empty_crop_views=sum(r['valid_in_crop']==0 for r in rows),
        crop_coverage=frac(d['valid_in_crop'],d['valid']),range_coverage_full=frac(d['valid_in_range'],d['valid']),
        range_coverage_crop=frac(d['valid_in_crop_and_range'],d['valid_in_crop']),joint_coverage_full=frac(d['valid_in_crop_and_range'],d['valid']),
        views_below_95pct_joint=sum(r['valid']>0 and r['valid_in_crop_and_range']/r['valid']<.95 for r in rows),
        views_below_95pct_range_crop=sum(r['valid_in_crop']>0 and r['valid_in_crop_and_range']/r['valid_in_crop']<.95 for r in rows))
    return d

def self_test():
    z=np.array([[1.,2.,np.nan,0.],[np.inf,3.,-1.,4.]],dtype='<f4')
    with tempfile.TemporaryDirectory() as td:
        p=Path(td)/'d.png';Image.fromarray(z.view(np.uint8).reshape(2,4,4),'RGBA').save(p)
        d=decode(p,(4,2));require(np.array_equal(d,z,equal_nan=True),'Float PNG roundtrip')
        m=measure(d,[0,0,2,2],1.5,3.5)
        require(m['valid']==4 and m['valid_in_crop']==3 and m['valid_in_range']==2 and m['valid_in_crop_and_range']==2 and m['below_near']==1 and m['above_far']==1,'Coverage test')
        require(summary([m])['joint_coverage_full']==.5,'Aggregation test')
        e=measure(np.full((2,4),np.nan),[0,0,4,2],1,2)
        require(summary([e])['range_coverage_crop'] is None,'Empty reference test')
    print('DEPTH AUDIT SELF TEST OK (RGBA float32, invalid values, crop/range denominators)',flush=True)

def context():
    import prepare_skoltech3d_mvs_triplets as plan
    import build_skoltech3d_sparse_tracks as st
    import pilot_skoltech3d_sparse as sp
    # Existing verification rechecks upstream config, manifests, tracks and masks.
    plan.run(True)
    sha,load=st.sha,st.load
    p=sp.PRE/'mvs_triplets_ranges_v1';r=load(p/'report.json');m=load(p/'manifest.json')
    require(sha(p/'config.json')==PLAN_SHA==r['config_sha256']==m['config_sha256'] and sha(p/'manifest.json')==MANIFEST_SHA==r['manifest_sha256'],'Frozen plan changed')
    require(r['status']=='mvs_triplets_and_depth_ranges_complete' and r['triplets']==2000 and r['reference_media_read'] is False and m['nbv_subset_safe'] is False,'Plan status mismatch')
    inputs,receipts=sp.audit.verify_inputs()
    rows={(x['scene'],x['reference_view']):x for x in m['rows']}
    require(len(rows)==len(m['rows'])==2000,'Plan coverage')
    root=sp.ROOT;acq=sp.audit.ACQ
    files=[p/'config.json',p/'manifest.json',p/'report.json',sp.PRE/'foreground_global_release_v1'/'manifest.json',sp.PRE/'sparse_tracks_v1'/'report.json',sp.SOURCE/'report.json',acq/'config.json',acq/'report.json',sp.audit.full.SELECTION/'selection.json',sp.audit.full.SELECTION/'selected_members.csv']
    lock=dict(status='frozen_skoltech3d_mvs_inputs',triplets=2000,scenes=20,views_per_triplet=3,depth_hypotheses=32,verified_input_files=2021,reference_media_read=False,training_performed=False,
        runner_sha256=sha(__file__),sources_sha256={x.resolve().relative_to(root.resolve()).as_posix():sha(x) for x in files},plan_manifest_sha256=MANIFEST_SHA,policy=POLICY)
    return st,sp,inputs,receipts,rows,lock

def run(mode):
    st,sp,inputs,receipts,rows,lock=context();sha,load,write=st.sha,st.load,st.write
    out=sp.PRE/'mvs_input_freeze_v1';lp=out/'release.json'
    if mode=='freeze':
        if lp.exists():require(load(lp)==lock,'Input freeze mismatch')
        for k,r in enumerate(inputs,1):
            sp.audit.checked_path(r,receipts)
            if k%250==0:print('INPUTS VERIFIED',k,'/2021',flush=True)
        require(len(inputs)==2021,'Input count')
        if not lp.exists():write(lp,lock)
        print(json.dumps(lock,indent=2));print('INPUT FREEZE:',lp,'SHA256:',sha(lp));return
    require(lp.is_file() and load(lp)==lock,'Run --freeze before reference audit; no reference depth read yet')
    lh=sha(lp)
    # Selection verification reads input pilot bytes and metadata only.
    core,opt,_,_=sp.audit.full.verify_selection()
    refs=[r for r in core if r['modality']=='reference_depth']
    refmap={(r['scene'],int(r['view'])):r for r in refs}
    require(len(refs)==len(refmap)==2000 and set(refmap)==set(rows),'Reference depth identities mismatch')
    aout=sp.PRE/'reference_depth_audit_v1';cp=aout/'config.json'
    cfg=dict(input_freeze_sha256=lh,runner_sha256=sha(__file__),policy=POLICY,views=2000,working_native_size=[W,H],numpy=np.__version__)
    if cp.exists():require(load(cp)==cfg,'Audit configuration changed')
    else:write(cp,cfg)
    ch=sha(cp);allrows=[];scenes=[];hashes={}
    for s in sorted({k[0] for k in rows}):
        p=aout/'scenes'/f'{s}.json';rr=[]
        # Rehash depth bytes even on resume; completed metrics bound to frozen checkpoint.
        old=load(p) if p.exists() else None
        if old is not None:require(old['scene']==s and old['config_sha256']==ch and len(old['rows'])==100 and old['summary']==summary(old['rows']),'Audit checkpoint mismatch')
        for v in range(100):
            r=refmap[s,v];t=rows[s,v];path=sp.audit.full.target(r);receipt=receipts[r['path']]
            require(r['storage_role']=='reference' and r['path']==f'addons/{s}/proj_depth/stl.clean_rec@tis_right.undist/{v:04d}.png','Unexpected reference path')
            h=sp.audit.full.pilot.inspect_local(path,r);require(h==receipt['sha256'],'Reference depth hash mismatch')
            b=t['crop_boxes_native'][0];d=t['depth_range'];ident=dict(scene=s,view=v,reference_sha256=h,crop_box_native=b,near=d['near'],far=d['far'],range_origin=d['range_origin'],foreground_mode=t['foreground_modes'][0])
            if old is not None:
                row=old['rows'][v];require(all(row[k]==val for k,val in ident.items()),'Audit row identity mismatch')
            else:row=dict(**ident,**measure(decode(path),b,d['near'],d['far']))
            rr.append(row)
        stat=summary(rr);result=dict(scene=s,config_sha256=ch,summary=stat,rows=rr)
        if old is None:write(p,result)
        else:require(old==result,'Audit result mismatch')
        hashes[s]=sha(p);allrows.extend(rr);scenes.append(dict(scene=s,**stat));print('SCENE',json.dumps(dict(scene=s,**stat)),flush=True)
    require(len(allrows)==2000 and sha(lp)==lh and all(sha(sp.ROOT/n)==h for n,h in lock['sources_sha256'].items()),'Input freeze changed')
    byorigin={k:summary([r for r in allrows if r['range_origin']==k]) for k in sorted({r['range_origin'] for r in allrows})}
    report=dict(status='reference_depth_coverage_audit_complete',config_sha256=ch,input_freeze_sha256=lh,depth_maps_verified=2000,reference_media_read=True,meshes_read=False,metric_calibration_validated=False,training_performed=False,inputs_modified=False,
        summary=summary(allrows),by_range_origin=byorigin,scenes=scenes,scene_sha256=hashes,caveats='Raw numeric comparisons assume identical units and axial depth; mesh/pose consistency still to check. Reference valid pixels not filtered by RGB masks. Coverage is not MVS prediction accuracy. No reference-based input tuning.')
    rp=aout/'report.json'
    if rp.exists():require(load(rp)==report,'Audit report changed')
    else:write(rp,report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('scenes','scene_sha256')},indent=2));print('REPORT:',rp)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);g=ap.add_mutually_exclusive_group(required=True)
    for m in ('freeze','audit-depths','self-test'):g.add_argument('--'+m,action='store_true')
    a=ap.parse_args();self_test()
    if not a.self_test:run('freeze' if a.freeze else 'audit')
