"""Exhaustive Skoltech3D evaluation tensor audit; unchanged input/target loaders.
--all audits 2000 triplets with per-scene restart; --verify checks saved receipts.
No model, no training, no target-based changes. Run from Mechanical3D root.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile
import numpy as np
import torch
from torch.utils.data import DataLoader
import skoltech3d_mvs_dataset as ds

LOADER_SHA='be7c1ae2fbb27b775439f12a59e3c541fdc94efb97edfe5dc7b44a4fbd9dc285'
SOURCES=dict(freeze=ds.FREEZE,plan=ds.PLAN,foreground=ds.FG,
 depth_report='2e8958f2697bd8f25dda33dc55522db2cdee0cb7cddc77ddb0926d1a5b9205ee',
 geometry_report='582fc477a42f9acaa227ec8158579febda77d133883e9411585ce9fb344dc7ec')
SMOKE=dict(samples=60,valid_pixels=345096,in_range_pixels=345093,outside_range_pixels=3,valid_outside_advisory_foreground=1484,empty_targets=0)
FIELDS=tuple(SMOKE)
BATCH=2

require=ds.require

def sum_rows(rows):
    return {k:sum(r[k] for r in rows) for k in FIELDS}

def equal(a,b):
    return set(a)==set(b) and all(torch.equal(a[k],b[k]) if torch.is_tensor(a[k]) else a[k]==b[k] for k in a)

def validate_input(b,ix,indices):
    ds.check_batch(b)
    require(set(b)=={'scene_id','sequence_id','category','origin','domain_group','frame_numbers','images','intrinsics','rotations','translations','extrinsics','projection_matrices','foreground','image_support','depth_values','crop_affines','foreground_modes','range_origin'},'Unexpected input fields')
    for k in ('images','intrinsics','rotations','translations','extrinsics','projection_matrices','depth_values'):
        require(b[k].dtype==torch.float32,'Input dtype '+k)
    require(b['frame_numbers'].dtype==torch.int64 and b['crop_affines'].dtype==torch.float64 and b['foreground'].dtype==b['image_support'].dtype==torch.bool,'Input mask/identity dtype')
    require((b['image_support'].flatten(2).sum(-1)>0).all().item(),'Empty image support')
    require(torch.equal(b['extrinsics'][:,:,3,:],torch.tensor([0.,0.,0.,1.]).expand_as(b['extrinsics'][:,:,3,:])),'Extrinsic bottom row')
    for j,i in enumerate(indices):
        row=ix.rows[i];s=row['scene'];ids=row['view_ids'];K,poses=ix.cams[s]
        require(b['scene_id'][j]==b['sequence_id'][j]==b['category'][j]==s and b['origin'][j]=='skoltech3d' and b['domain_group'][j]=='external_evaluation','Input identity')
        require(b['frame_numbers'][j].tolist()==ids and b['foreground_modes'][j]=='|'.join(row['foreground_modes']) and b['range_origin'][j]==row['depth_range']['range_origin'],'Plan identity')
        require(torch.equal(b['depth_values'][j],torch.tensor(row['depth_range']['depth_values'],dtype=torch.float32)),'Depth planes differ from freeze')
        for k,(v,box,mode) in enumerate(zip(ids,row['crop_boxes_native'],row['foreground_modes'])):
            A,sl,_,_,_=ds.layout(box);R,t=poses[v]
            require(np.array_equal(b['crop_affines'][j,k].numpy(),A),'Crop affine mismatch')
            require(np.allclose(b['intrinsics'][j,k].numpy(),A@K,rtol=1e-6,atol=1e-5),'Intrinsic transform mismatch')
            require(np.array_equal(b['rotations'][j,k].numpy(),R.astype(np.float32)) and np.array_equal(b['translations'][j,k].numpy(),t.astype(np.float32)),'Pose mismatch')
            support=np.zeros((ds.HEIGHT,ds.WIDTH),bool);support[sl]=True
            require(np.array_equal(b['image_support'][j,k,0].numpy(),support),'Letterbox support mismatch')
            if mode=='roi_only':require(torch.equal(b['foreground'][j,k],b['image_support'][j,k]),'ROI-only foreground mismatch')

def measure_batch(b,t,ix,indices):
    require(set(t)=={'scene_id','reference_view','depth_ref_scanner','valid_mask','in_range_mask','crop_affine'},'Unexpected target fields')
    require(t['depth_ref_scanner'].dtype==torch.float32 and t['valid_mask'].dtype==t['in_range_mask'].dtype==torch.bool and t['crop_affine'].dtype==torch.float64 and t['reference_view'].dtype==torch.int64,'Target dtype')
    totals=ds.check_batch(b,t);rows=[]
    for j,i in enumerate(indices):
        r=ix.rows[i];v=t['valid_mask'][j];inside=t['in_range_mask'][j];n=int(v.sum())
        rows.append(dict(scene=r['scene'],reference_view=r['reference_view'],range_origin=r['depth_range']['range_origin'],foreground_mode=r['foreground_modes'][0],samples=1,valid_pixels=n,in_range_pixels=int(inside.sum()),outside_range_pixels=int((v&~inside).sum()),valid_outside_advisory_foreground=int((v&~b['foreground'][j,0]).sum()),empty_targets=int(n==0)))
    require(sum_rows(rows)==totals,'Batch aggregation mismatch');return rows

def validate_receipt(rec,s,ids,ix,ch):
    require(rec['scene']==s and rec['config_sha256']==ch and rec['input_checks']==100 and rec['target_checks']==100 and rec['batches']==50 and rec['repeated_sample_equal'] is True,'Scene receipt identity')
    rr=rec['rows'];require(len(rr)==len(ids)==100,'Scene count')
    for a,i in zip(rr,ids):
        row=ix.rows[i];require(a['scene']==s and a['reference_view']==row['reference_view'] and a['range_origin']==row['depth_range']['range_origin'] and a['foreground_mode']==row['foreground_modes'][0],'Receipt row identity')
        require(all(type(a[k]) is int and a[k]>=0 for k in FIELDS) and a['samples']==1 and a['valid_pixels']<=ds.WIDTH*ds.HEIGHT and a['in_range_pixels']+a['outside_range_pixels']==a['valid_pixels'] and a['valid_outside_advisory_foreground']<=a['valid_pixels'] and a['empty_targets']==int(a['valid_pixels']==0),'Receipt statistics')
    require(rec['stats']==sum_rows(rr),'Scene stats mismatch')
    return rr

def aggregate(rows,key):
    return {k:sum_rows([r for r in rows if r[key]==k]) for k in sorted({r[key] for r in rows})}

def self_test():
    # Exercise actual dataset preprocessing and batch checks, not a real scanner file.
    from types import SimpleNamespace
    box=[100,200,1000,500];K=np.array([[1800.,0,1180.],[0,1800.,975.],[0,0,1.]])
    rgb=np.full((ds.NH,ds.NW,3),127,np.uint8);mask=np.zeros((ds.NH//2,ds.NW//2),np.uint8)
    mask[100:350,50:300]=255
    im,k,A,fg,sup=ds.image_arrays(rgb,mask,box,K)
    poses={i:(np.eye(3),np.array([.1*i,0,0])) for i in range(3)}
    z=np.full((ds.NH,ds.NW),np.nan,np.float32);z[200:700,100:600]=2;z[200:700,600:1100]=4
    d,v,inside,_=ds.target_arrays(z,box,1.,3.);planes=(1/np.linspace(1,1/3,32)).tolist()
    r=dict(scene='synthetic',reference_view=0,view_ids=[0,1,2],crop_boxes_native=[box]*3,foreground_modes=['approximate_mask']*3,depth_range=dict(depth_values=planes,range_origin='synthetic'))
    ix=SimpleNamespace(rows=[r],cams={'synthetic':(K,poses)})
    E=np.repeat(np.eye(4)[None],3,axis=0);E[:,:3,3]=[p[1] for p in poses.values()]
    a=dict(scene_id='synthetic',sequence_id='synthetic',category='synthetic',origin='skoltech3d',domain_group='external_evaluation',frame_numbers=torch.tensor([0,1,2]),images=torch.tensor(np.stack([im]*3)),intrinsics=torch.tensor(np.stack([k]*3),dtype=torch.float32),rotations=torch.tensor(E[:,:3,:3],dtype=torch.float32),translations=torch.tensor(E[:,:3,3],dtype=torch.float32),extrinsics=torch.tensor(E,dtype=torch.float32),projection_matrices=torch.tensor(np.stack([k]*3)@E[:,:3,:],dtype=torch.float32),foreground=torch.tensor(np.stack([fg[None]]*3)),image_support=torch.tensor(np.stack([sup[None]]*3)),depth_values=torch.tensor(planes,dtype=torch.float32),crop_affines=torch.tensor(np.stack([A]*3)),foreground_modes='approximate_mask|approximate_mask|approximate_mask',range_origin='synthetic')
    t=dict(scene_id='synthetic',reference_view=0,depth_ref_scanner=torch.tensor(d[None]),valid_mask=torch.tensor(v[None]),in_range_mask=torch.tensor(inside[None]),crop_affine=torch.tensor(A))
    b=next(iter(DataLoader([a],batch_size=1)));target=next(iter(DataLoader([t],batch_size=1)))
    validate_input(b,ix,[0]);rows=measure_batch(b,target,ix,[0]);require(rows[0]['outside_range_pixels']==16384 and rows[0]['valid_outside_advisory_foreground']==16384,'Outside target preservation')
    bad=dict(b,valid_mask=target['valid_mask'])
    try:validate_input(bad,ix,[0])
    except RuntimeError:pass
    else:raise RuntimeError('Target leak accepted')
    require(sum_rows(rows)==aggregate(rows,'range_origin')['synthetic'],'Aggregation')
    print('FULL TENSOR AUDIT SELF TEST OK (identity, affine, dtype, target isolation, coverage, aggregation)',flush=True)

def run(verify):
    import build_skoltech3d_sparse_tracks as st
    sha,load,write=st.sha,st.load,st.write
    require(sha(ds.__file__)==LOADER_SHA,'Loader changed')
    ix=ds.InputIndex();require(ix.source_hashes=={k:SOURCES[k] for k in ('freeze','plan','foreground')},'Frozen index mismatch')
    smoke=ix.pre/'skoltech3d_dataloader_smoke_v1'/'report.json';sm=load(smoke)
    require(sm['status']=='skoltech3d_dataloader_smoke_complete' and sm['runner_sha256']==LOADER_SHA and sm['source_hashes']==SOURCES and sm['stats']==SMOKE and sm['samples']==60 and sm['scenes']==20 and sm['input_only_reference_media_read'] is False and sm['explicit_evaluation_targets_loaded'] is True and sm['training_performed'] is False,'Smoke provenance mismatch')
    require(sm['per_scene']=={s:3 for s in ix.scenes},'Smoke scene mismatch')
    # Explicit input-only batch before constructing reference loader. No training/model call.
    if not verify:
        a=ds.Skoltech3DDataset(ix,[0]);b=next(iter(DataLoader(a,batch_size=1,num_workers=0)));validate_input(b,ix,[0]);require(equal(a[0],a[0]),'Input reproducibility')
        print('INPUT ONLY CHECK OK',flush=True)
    refs=ds.Skoltech3DReferenceDataset(ix);require(refs.source_hashes=={k:SOURCES[k] for k in ('depth_report','geometry_report')},'Reference audit changed')
    out=ix.pre/'skoltech3d_tensor_audit_v1';cp=out/'config.json'
    cfg=dict(runner_sha256=sha(__file__),loader_sha256=LOADER_SHA,source_hashes=SOURCES,smoke_report_sha256=sha(smoke),scenes=ix.scenes,samples=2000,batch_size=BATCH,num_workers=0,image_size=[ds.HEIGHT,ds.WIDTH],depth_hypotheses=32,torch=str(torch.__version__),numpy=np.__version__,opencv=ds.cv2.__version__,role='external_evaluation_only',target_filter='finite positive only; no silhouette/range censorship')
    if cp.exists():require(load(cp)==cfg,'Audit config changed; preserve original')
    else:require(not verify,'Run --all first');write(cp,cfg)
    ch=sha(cp);allrows=[];hashes={};summaries=[]
    for s in ix.scenes:
        ids=sorted([i for i,r in enumerate(ix.rows) if r['scene']==s],key=lambda i:ix.rows[i]['reference_view']);require([ix.rows[i]['reference_view'] for i in ids]==list(range(100)),'Scene plan coverage')
        rp=out/'scenes'/f'{s}.json'
        if rp.exists():rec=load(rp);rr=validate_receipt(rec,s,ids,ix,ch)
        else:
            require(not verify,'Missing scene '+s);inputs=ds.Skoltech3DDataset(ix,ids)
            # Reuse verified target index; no repeated metadata scans per scene.
            import copy
            targets=copy.copy(refs);targets.indices=ids
            li=DataLoader(inputs,batch_size=BATCH,shuffle=False,num_workers=0);lt=iter(DataLoader(targets,batch_size=BATCH,shuffle=False,num_workers=0))
            rr=[];nb=0
            for j,b in enumerate(li):
                batchids=ids[j*BATCH:(j+1)*BATCH];validate_input(b,ix,batchids);t=next(lt);rr.extend(measure_batch(b,t,ix,batchids));nb+=1
            require(next(lt,None) is None and nb==50 and len(rr)==100,'Unpaired batch')
            require(equal(inputs[0],inputs[0]) and equal(targets[0],targets[0]),'Repeated sample mismatch')
            rec=dict(scene=s,config_sha256=ch,input_checks=100,target_checks=100,batches=nb,repeated_sample_equal=True,stats=sum_rows(rr),rows=rr)
            validate_receipt(rec,s,ids,ix,ch);write(rp,rec)
        hashes[s]=sha(rp);allrows.extend(rr);summaries.append(dict(scene=s,**rec['stats']));print('SCENE',json.dumps(summaries[-1]),flush=True)
    require(len(allrows)==2000 and len({(r['scene'],r['reference_view']) for r in allrows})==2000,'Full audit identity')
    smoke_stats=sum_rows([r for r in allrows if r['reference_view'] in (0,51,99)])
    require(smoke_stats==SMOKE,'Smoke replay differs')
    stats=sum_rows(allrows);require(stats['valid_pixels']>0,'No valid targets')
    report=dict(status='skoltech3d_full_tensor_audit_complete' if not stats['empty_targets'] else 'skoltech3d_full_tensor_audit_coverage_warning',config_sha256=ch,loader_sha256=LOADER_SHA,source_hashes=SOURCES,scenes=20,samples=2000,input_checks=2000,target_checks=2000,batches=1000,stats=stats,range_coverage=stats['in_range_pixels']/stats['valid_pixels'],outside_advisory_fraction=stats['valid_outside_advisory_foreground']/stats['valid_pixels'],smoke_reproduced=True,smoke_stats=smoke_stats,by_range_origin=aggregate(allrows,'range_origin'),by_foreground_mode=aggregate(allrows,'foreground_mode'),scene_receipt_sha256=hashes,per_scene=summaries,input_only_reference_media_read=False,explicit_evaluation_targets_loaded=True,training_performed=False,metric_calibration_validated=False,nbv_subset_safe=False,caveats='Audit at network resolution. Valid targets are not censored by masks/ranges. Per-scene checkpoints reused on resume; --verify checks receipts and metadata, not all media bytes again. Supplied poses may be scanner-refined. No input or target tuning.')
    rp=out/'report.json'
    if rp.exists():require(load(rp)==report,'Frozen audit report changed')
    else:require(not verify,'Missing report');write(rp,report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('scene_receipt_sha256','per_scene')},indent=2));print('REPORT:',rp)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
    for mode in ('all','verify','self-test'):g.add_argument('--'+mode,action='store_true')
    a=p.parse_args();torch.set_num_threads(min(4,torch.get_num_threads()));ds.self_test();self_test()
    if not a.self_test:run(a.verify)
