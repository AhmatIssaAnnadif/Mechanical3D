"""Skoltech3D external evaluation only. Input Dataset never opens reference media.
Separate reference Dataset returns targets in the same frozen crop, no mask/range censorship.
Run --smoke or --self-test from Mechanical3D root.
"""
import argparse
import json
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

WIDTH, HEIGHT = 256, 192
NW, NH = 2368, 1952
FREEZE = '452e53f969260693a9fef953fdc33bf19e187d24e3dd12dcb2d7a1e55af6d5f7'
PLAN = 'e298d1e587f52714ebcc90ee98a9d5f5bb8501708d38cd7c492e7e882629800b'
FG = 'b7291b5cbd8a37bdd23becced190d2b3438af38ed5d97268830ff9227077191f'
DEPTH = 'e4fadb800b254b018d614df64712954c698cb1532e2b8c90e309a8aa06b4606e'
GEOM = '41ad6469fab229c3f106917d996262125a8642713b43ad1c9be76e5595c42b39'
MODEL_INPUT_KEYS = ('images','intrinsics','rotations','translations','depth_values','image_support','foreground')

def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def model_inputs(batch): return {k:batch[k] for k in MODEL_INPUT_KEYS}

def tensor(a,dtype): return torch.from_numpy(np.array(a,copy=True,order='C')).to(dtype)

def layout(box):
    x,y,w,h=box
    require(len(box)==4 and all(isinstance(v,int) for v in box) and min(x,y)>=0 and min(w,h)>0 and x+w<=NW and y+h<=NH,'Invalid crop')
    scale=min(WIDTH/w,HEIGHT/h)
    rw=max(1,min(WIDTH,int(round(w*scale))));rh=max(1,min(HEIGHT,int(round(h*scale))))
    left=(WIDTH-rw)//2;top=(HEIGHT-rh)//2
    sx,sy=rw/w,rh/h
    A=np.array([[sx,0,left-sx*x+(sx-1)/2],[0,sy,top-sy*y+(sy-1)/2],[0,0,1.]],np.float64)
    # Center-aligned nearest native pixel, same mapping for depth and binary masks.
    ix=x+np.minimum(w-1,np.floor((np.arange(rw)+.5)*w/rw).astype(int))
    iy=y+np.minimum(h-1,np.floor((np.arange(rh)+.5)*h/rh).astype(int))
    return A,(slice(top,top+rh),slice(left,left+rw)),ix,iy,(rw,rh)

def image_arrays(rgb,mask,box,K):
    require(rgb.shape==(NH,NW,3) and rgb.dtype==np.uint8,'Native RGB shape')
    A,sl,ix,iy,size=layout(box);x,y,w,h=box
    rgb_out=np.zeros((HEIGHT,WIDTH,3),np.uint8);support=np.zeros((HEIGHT,WIDTH),bool)
    rgb_out[sl]=cv2.resize(rgb[y:y+h,x:x+w],size,interpolation=cv2.INTER_AREA if size[0]<=w and size[1]<=h else cv2.INTER_LINEAR)
    support[sl]=True
    fg=support.copy()
    if mask is not None:
        require(mask.shape==(NH//2,NW//2) and np.isin(mask,[0,1,255]).all(),'Invalid half-size advisory mask')
        fg[sl]=mask[np.ix_(iy//2,ix//2)]!=0
    return rgb_out.transpose(2,0,1).astype(np.float32)/255., A@K, A, fg, support

def target_arrays(z,box,near,far):
    require(z.shape==(NH,NW) and 0<near<far,'Depth shape/range')
    A,sl,ix,iy,_=layout(box)
    sampled=z[np.ix_(iy,ix)].astype(np.float32)
    valid=np.isfinite(sampled)&(sampled>0)
    d=np.zeros((HEIGHT,WIDTH),np.float32);v=np.zeros_like(d,dtype=bool)
    d[sl]=np.where(valid,sampled,0);v[sl]=valid
    inside=v&(d>=near)&(d<=far)
    return d,v,inside,A

class InputIndex:
    def __init__(self):
        import audit_skoltech3d_inputs as au
        import build_skoltech3d_sparse_tracks as st
        self.au,self.st=au,st;self.root=au.ROOT;self.pre=au.PRE;sha,load=st.sha,st.load
        lp=self.pre/'mvs_input_freeze_v1'/'release.json';require(sha(lp)==FREEZE,'Freeze changed');lock=load(lp)
        require(lock['status']=='frozen_skoltech3d_mvs_inputs' and lock['policy']['role']=='external_evaluation_only' and all(sha(self.root/n)==h for n,h in lock['sources_sha256'].items()),'Frozen input provenance changed')
        mp=self.pre/'mvs_triplets_ranges_v1'/'manifest.json';fp=self.pre/'foreground_global_release_v1'/'manifest.json'
        require(sha(mp)==PLAN and sha(fp)==FG,'Manifest changed');self.rows=load(mp)['rows'];self.fg={(r['scene'],r['view']):r for r in load(fp)['rows']}
        self.keys=[(r['scene'],r['reference_view']) for r in self.rows];self.scenes=sorted({s for s,v in self.keys})
        require(len(self.rows)==len(set(self.keys))==len(self.fg)==2000 and len(self.scenes)==20 and set(self.keys)==set(self.fg)=={(s,v) for s in self.scenes for v in range(100)},'Identity coverage')
        inputs,self.receipts=au.verify_inputs();self.rgb={(r['scene'],int(r['view'])):r for r in inputs if r['modality']=='rgb'}
        require(set(self.rgb)==set(self.keys),'RGB coverage')
        cr=self.pre/'input_camera_audit_v1';report=load(cr/'report.json');self.cams={}
        for s in self.scenes:
            p=cr/'cameras'/f'{s}.json';require(sha(p)==report['output_sha256'][f'cameras/{s}.json'],'Camera changed');c=load(p)
            require(c['scene']==s and (c['width'],c['height'])==(NW,NH),'Camera identity')
            self.cams[s]=(np.asarray(c['K_cv'],float),{r['view']:(np.asarray(r['R'],float),np.asarray(r['t'],float)) for r in c['poses']})
            require(set(self.cams[s][1])==set(range(100)),'Camera views')
        for r in self.rows:
            s=r['scene'];ids=r['view_ids'];d=r['depth_range'];require(ids==[r['reference_view']]+r['source_views'] and len(set(ids))==3 and r['reference_media_read'] is False and r['nbv_subset_safe'] is False,'Triplet identity')
            require(r['crop_boxes_native']==[self.fg[s,v]['crop_box_native'] for v in ids] and r['foreground_modes']==[self.fg[s,v]['foreground_mode'] for v in ids],'Crop identity')
            for b in r['crop_boxes_native']:layout(b)
            require(0<d['near']<d['far'] and np.allclose(d['depth_values'],1/np.linspace(1/d['near'],1/d['far'],32),rtol=1e-12,atol=0),'Frozen depth grid')
        for r in self.fg.values():
            require(not r['strict_silhouette_constraint'] and not r['rgb_zeroing_allowed'] and (r['mask'] is None)==(r['foreground_mode']=='roi_only'),'Foreground policy')
        self.source_hashes=dict(freeze=FREEZE,plan=PLAN,foreground=FG)

class Skoltech3DDataset(Dataset):
    """Input-only; RGB remains intact inside crop. ROI-only foreground means unknown, not GT."""
    def __init__(self,index,indices=None): self.index=index;self.indices=list(range(len(index.rows))) if indices is None else list(indices)
    def __len__(self): return len(self.indices)
    def __getitem__(self,i):
        ix=self.index;r=ix.rows[self.indices[i]];s=r['scene'];ids=r['view_ids'];K,poses=ix.cams[s];images=[];ks=[];rs=[];ts=[];aa=[];fg=[];supports=[]
        for v,b in zip(ids,r['crop_boxes_native']):
            p=ix.au.checked_path(ix.rgb[s,v],ix.receipts);im=cv2.imdecode(np.fromfile(str(p),np.uint8),cv2.IMREAD_COLOR);require(im is not None,'RGB decode')
            m=ix.fg[s,v]['mask'];mask=None
            if m is not None:
                p=ix.root/m['path'];require(ix.st.sha(p)==m['sha256'],'Mask changed');mask=cv2.imdecode(np.fromfile(str(p),np.uint8),cv2.IMREAD_UNCHANGED);require(mask is not None,'Mask decode')
            rgb,k,a,f,sup=image_arrays(cv2.cvtColor(im,cv2.COLOR_BGR2RGB),mask,b,K)
            R,t=poses[v];images.append(rgb);ks.append(k);aa.append(a);rs.append(R);ts.append(t);fg.append(f[None]);supports.append(sup[None])
        E=np.broadcast_to(np.eye(4),(3,4,4)).copy();E[:,:3,:3]=rs;E[:,:3,3]=ts;P=np.asarray(ks)@E[:,:3,:]
        return dict(scene_id=s,sequence_id=s,category=s,origin='skoltech3d',domain_group='external_evaluation',frame_numbers=tensor(ids,torch.int64),images=tensor(images,torch.float32),intrinsics=tensor(ks,torch.float32),rotations=tensor(rs,torch.float32),translations=tensor(ts,torch.float32),extrinsics=tensor(E,torch.float32),projection_matrices=tensor(P,torch.float32),foreground=tensor(fg,torch.bool),image_support=tensor(supports,torch.bool),depth_values=tensor(r['depth_range']['depth_values'],torch.float32),crop_affines=tensor(aa,torch.float64),foreground_modes='|'.join(r['foreground_modes']),range_origin=r['depth_range']['range_origin'])

class Skoltech3DReferenceDataset(Dataset):
    """Explicit evaluation targets only. No targets returned by the input Dataset."""
    def __init__(self,index,indices=None):
        import freeze_audit_skoltech3d_depths as da
        self.index=index;self.indices=list(range(len(index.rows))) if indices is None else list(indices);self.da=da
        sha,load=index.st.sha,index.st.load;dp=index.pre/'reference_depth_audit_v1';gp=index.pre/'reference_geometry_audit_v1'
        dr,gr=load(dp/'report.json'),load(gp/'report.json')
        require(sha(dp/'config.json')==DEPTH==dr['config_sha256'] and sha(gp/'config.json')==GEOM==gr['config_sha256'],'Reference audit changed')
        require(dr['input_freeze_sha256']==gr['input_freeze_sha256']==FREEZE and dr['status']=='reference_depth_coverage_audit_complete' and gr['status']=='reference_geometry_consistency_audit_complete' and dr['depth_maps_verified']==2000 and gr['sampled_views_passed']==100 and not dr['inputs_modified'] and not gr['inputs_modified'],'Reference audit incomplete')
        require(load(gp/'config.json')['depth_report_sha256']==sha(dp/'report.json'),'Depth report changed')
        self.depth_rows={}
        for s in index.scenes:
            p=dp/'scenes'/f'{s}.json';g=gp/'scenes'/f'{s}.json';require(sha(p)==dr['scene_sha256'][s] and sha(g)==gr['scene_sha256'][s],'Reference scene receipt changed')
            for r in load(p)['rows']:self.depth_rows[s,r['view']]=r
        core,_,_,_=index.au.full.verify_selection();self.refs={(r['scene'],int(r['view'])):r for r in core if r['modality']=='reference_depth'}
        require(set(self.refs)==set(self.depth_rows)==set(index.keys),'Reference coverage')
        self.source_hashes=dict(depth_report=sha(dp/'report.json'),geometry_report=sha(gp/'report.json'))
    def __len__(self):return len(self.indices)
    def __getitem__(self,i):
        ix=self.index;r=ix.rows[self.indices[i]];s,v=r['scene'],r['reference_view'];b=r['crop_boxes_native'][0];d=r['depth_range'];rec=self.depth_rows[s,v];row=self.refs[s,v]
        require(row['storage_role']=='reference' and row['path']==f'addons/{s}/proj_depth/stl.clean_rec@tis_right.undist/{v:04d}.png' and rec['crop_box_native']==b and rec['near']==d['near'] and rec['far']==d['far'],'Reference identity')
        p=ix.au.full.target(row);h=ix.au.full.pilot.inspect_local(p,row);require(h==rec['reference_sha256']==ix.receipts[row['path']]['sha256'],'Reference hash changed')
        z,valid,inside,A=target_arrays(self.da.decode(p),b,d['near'],d['far'])
        return dict(scene_id=s,reference_view=v,depth_ref_scanner=tensor(z[None],torch.float32),valid_mask=tensor(valid[None],torch.bool),in_range_mask=tensor(inside[None],torch.bool),crop_affine=tensor(A,torch.float64))

def check_batch(b,target=None):
    B=len(b['scene_id']);shapes=dict(images=(B,3,3,HEIGHT,WIDTH),intrinsics=(B,3,3,3),rotations=(B,3,3,3),translations=(B,3,3),extrinsics=(B,3,4,4),projection_matrices=(B,3,3,4),foreground=(B,3,1,HEIGHT,WIDTH),image_support=(B,3,1,HEIGHT,WIDTH),depth_values=(B,32),frame_numbers=(B,3),crop_affines=(B,3,3,3))
    for k,shape in shapes.items():require(tuple(b[k].shape)==shape and torch.isfinite(b[k]).all().item(),'Tensor shape/finite '+k)
    require(set(model_inputs(b))==set(MODEL_INPUT_KEYS) and not {'depth_ref_scanner','valid_mask','in_range_mask'}&set(b),'Target leak')
    require(((b['images']>=0)&(b['images']<=1)).all().item() and not (b['foreground']&~b['image_support']).any().item(),'RGB/support')
    require((b['images']*~b['image_support']).abs().max().item()==0,'Padding RGB')
    R=b['rotations'];E=b['extrinsics'];K=b['intrinsics'];planes=b['depth_values']
    require(torch.allclose(R.transpose(-2,-1)@R,torch.eye(3).expand_as(R),atol=1e-4,rtol=0) and torch.allclose(torch.linalg.det(R),torch.ones_like(torch.linalg.det(R)),atol=1e-4,rtol=0),'Rotation')
    require(torch.equal(E[:,:,:3,:3],R) and torch.equal(E[:,:,:3,3],b['translations']) and torch.allclose(K@E[:,:,:3,:],b['projection_matrices'],atol=1e-3,rtol=1e-5),'Projection')
    require((planes>0).all().item() and (torch.diff(planes,dim=-1)>0).all().item(),'Planes')
    if target is None:return dict(samples=B)
    require(list(b['scene_id'])==list(target['scene_id']) and torch.equal(b['frame_numbers'][:,0],target['reference_view']) and torch.equal(b['crop_affines'][:,0],target['crop_affine']),'Target alignment')
    z,v,inside=[target[k] for k in ('depth_ref_scanner','valid_mask','in_range_mask')]
    require(all(tuple(a.shape)==(B,1,HEIGHT,WIDTH) for a in (z,v,inside)) and torch.isfinite(z).all().item(),'Target shape/finite')
    require(not (v&~b['image_support'][:,0]).any().item() and not (inside&~v).any().item() and (z[v]>0).all().item() and (z[~v]==0).all().item(),'Target validity')
    # Float32 plane endpoint rounding may differ by one ulp; compare with tolerance only for audit.
    lo=planes[:,0,None,None,None];hi=planes[:,-1,None,None,None];expected=v&(z>=lo)&(z<=hi)
    mismatch=inside^expected;require(not (mismatch&(torch.abs(z-lo)>1e-6*lo)&(torch.abs(z-hi)>1e-6*hi)).any().item(),'Range mask mismatch')
    return dict(samples=B,valid_pixels=int(v.sum()),in_range_pixels=int(inside.sum()),outside_range_pixels=int((v&~inside).sum()),valid_outside_advisory_foreground=int((v&~b['foreground'][:,0]).sum()),empty_targets=int((v.flatten(1).sum(1)==0).sum()))

def self_test():
    box=[100,200,1000,500];A,sl,ix,iy,size=layout(box);require(size==(256,128),'Letterbox shape')
    require(np.allclose(A@np.array([100.,200.,1]),[(256/1000-1)/2,32+(128/500-1)/2,1]),'Pixel centers')
    rgb=np.full((NH,NW,3),120,np.uint8);mask=np.zeros((NH//2,NW//2),np.uint8);mask[200:250,150:200]=255
    im,K,B,fg,sup=image_arrays(rgb,mask,box,np.eye(3));require(np.array_equal(A,K) and np.array_equal(A,B) and sup.sum()==256*128 and (im[:,sup&~fg]>0).all(),'No foreground RGB zeroing')
    z=np.full((NH,NW),np.nan,np.float32);z[200:700,100:1100]=2;z[200:700,600:1100]=4
    d,v,inside,C=target_arrays(z,box,1.,3.);require(v.sum()==256*128 and inside.sum()==v.sum()//2 and (d[v&~inside]==4).all() and np.array_equal(C,A),'Out-of-range target preservation')
    require(np.array_equal(image_arrays(rgb,None,box,np.eye(3))[3],sup),'ROI-only support')
    print('SKOLTECH DATASET SELF TEST OK (letterbox, pixel centers, advisory RGB, nearest depth, out-of-range preservation)',flush=True)

def smoke():
    ix=InputIndex();ids=[i for i,r in enumerate(ix.rows) if r['reference_view'] in (0,51,99)]
    require(len(ids)==60,'Smoke selection');ds=Skoltech3DDataset(ix,ids)
    # Run the input-only check before constructing the explicit reference loader.
    a=ds[0];b=ds[0];require(all(torch.equal(a[k],b[k]) if torch.is_tensor(a[k]) else a[k]==b[k] for k in a),'Repeated sample differs')
    check_batch(next(iter(DataLoader(ds,batch_size=2,num_workers=0))))
    print('INPUT-ONLY SMOKE OK (no target keys; deterministic)',flush=True)
    targets=Skoltech3DReferenceDataset(ix,ids);stats=Counter();per=Counter()
    for b,t in zip(DataLoader(ds,batch_size=2,shuffle=False,num_workers=0),DataLoader(targets,batch_size=2,shuffle=False,num_workers=0)):
        stat=check_batch(b,t);stats.update(stat);per.update(b['scene_id']);print('BATCH',list(b['scene_id']),b['frame_numbers'][:,0].tolist(),stat,flush=True)
    require(stats['samples']==60 and len(per)==20 and set(per.values())=={3},'Smoke coverage')
    report=dict(status='skoltech3d_dataloader_smoke_complete',runner_sha256=ix.st.sha(__file__),source_hashes={**ix.source_hashes,**targets.source_hashes},samples=60,scenes=20,batch_size=2,num_workers=0,image_size=[HEIGHT,WIDTH],depth_hypotheses=32,stats=dict(stats),per_scene=dict(per),input_only_reference_media_read=False,explicit_evaluation_targets_loaded=True,training_performed=False,metric_calibration_validated=False,nbv_subset_safe=False,caveats='Smoke only. Letterbox and nearest center sampling; reference valid pixels not intersected with advisory masks or depth range. ROI-only foreground equals image support, not object truth. No training or tuning.')
    p=ix.pre/'skoltech3d_dataloader_smoke_v1'/'report.json';ix.st.write(p,report);print(json.dumps(report,indent=2));print('REPORT:',p)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True);g.add_argument('--smoke',action='store_true');g.add_argument('--self-test',action='store_true');a=p.parse_args();self_test()
    if a.smoke:smoke()
