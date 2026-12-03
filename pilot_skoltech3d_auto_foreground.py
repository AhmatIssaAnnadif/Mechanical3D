"""Generate RGB-only GrabCut candidates on the existing 80-view sparse pilot.
No reference media, no automatic mask approval, no changes to previous outputs.
Run beside pilot_skoltech3d_foreground.py and pilot_skoltech3d_sparse.py.
"""
import argparse
import csv
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial import cKDTree
import pilot_skoltech3d_foreground as fg
import pilot_skoltech3d_sparse as sp

ROOT, PRE = sp.ROOT, sp.PRE
OUT = PRE / 'auto_foreground_pilot_v1'
MANUAL = PRE / 'foreground_pilot_v1'
W,H = sp.W,sp.H
require,sha,load = sp.require,sp.sha,sp.load
RADIUS = 40.0
MIN_NEIGHBORS = 3  # distinct rounded pixels, including the query pixel
MIN_POINTS = 4
MARGIN_FRACTION = .25  # each side, relative to extent of dense support
MIN_MARGIN = 32

def auto_box(uv, width=W, height=H):
    uv=np.asarray(uv,dtype=np.float64).reshape(-1,2)
    uv=uv[np.isfinite(uv).all(axis=1)]
    uv=uv[(uv[:,0]>=0)&(uv[:,0]<width)&(uv[:,1]>=0)&(uv[:,1]<height)]
    xy=np.unique(np.rint(uv).astype(np.int32),axis=0)
    xy=xy[(xy[:,0]<width)&(xy[:,1]<height)]
    if len(xy)<MIN_POINTS:return None,len(xy),0
    counts=cKDTree(xy).query_ball_point(xy,RADIUS,return_length=True)
    dense=xy[counts>=MIN_NEIGHBORS]
    if len(dense)<MIN_POINTS:return None,len(xy),len(dense)
    lo=dense.min(axis=0); hi=dense.max(axis=0)+1
    pad=np.maximum(MIN_MARGIN,np.ceil((hi-lo)*MARGIN_FRACTION)).astype(int)
    x,y=np.maximum(lo-pad,0); xx,yy=np.minimum(hi+pad,[width,height])
    box=tuple(map(int,(x,y,xx-x,yy-y)))
    if box[2]*box[3]>=width*height or min(box[2:])<4:return None,len(xy),len(dense)
    return box,len(xy),len(dense)

def compare(a,b):
    a=a.astype(bool);b=b.astype(bool)
    inter=int((a&b).sum());union=int((a|b).sum())
    return dict(manual_iou=inter/union if union else None,
                manual_coverage=inter/int(b.sum()) if b.any() else None,
                candidate_precision_vs_manual=inter/int(a.sum()) if a.any() else None)

def self_test():
    fg.self_test()
    uv=np.array([[70,70],[75,70],[70,75],[75,75],[75,75],[250,250],[np.nan,0]])
    box,n,d=auto_box(uv,300,300)
    require((n,d)==(5,4) and box==(38,38,70,70),'ROI dense support or isolated outlier test')
    require(auto_box([[1,1],[1,1]])[0] is None,'Duplicate-only support accepted')
    b,n,d=auto_box([[0,0],[3,3],[4,4],[6,6]],100,100)
    require(b[:2]==(0,0),'Clipped ROI test')
    a=np.array([[1,1],[0,0]],np.uint8);b=np.array([[1,0],[1,0]],np.uint8)
    c=compare(a,b);require(c['manual_iou']==1/3 and c['manual_coverage']==.5 and c['candidate_precision_vs_manual']==.5,'Mask metrics test')
    print('AUTO ROI SELF TEST OK (outliers, duplicates, clipping, overlap metrics)',flush=True)

def checked_sources():
    rgb,receipts,audit_hash=sp.provenance()
    prior=load(sp.OUT/'report.json'); pc=load(sp.OUT/'config.json')
    require(prior['status']=='complete_sparse_pilot' and prior['pairwise_points']==13140 and prior['reference_media_read'] is False,'Sparse pilot mismatch')
    require(all(sha(sp.OUT/n)==h for n,h in prior['output_sha256'].items()),'Sparse pilot output changed')
    require(pc['audit_report_sha256']==audit_hash and pc['views']==list(sp.VIEWS) and pc['scenes']==list(sp.SCENES) and pc['working_size']==[W,H],'Sparse configuration mismatch')
    mr=load(MANUAL/'report.json');mc=load(MANUAL/'config.json')
    require(mr['status']=='foreground_pilot_complete' and mr['accepted_masks']==12 and mr['observations']==3207 and mr['in_mask']==2929 and mr['in_dilated_mask']==3146 and mr['reference_media_read'] is False,'Manual pilot mismatch')
    require(mc['sparse_report_sha256']==sha(sp.OUT/'report.json') and mc['camera_audit_sha256']==audit_hash and mc['working_size']==[W,H] and mc['dilation_radius_px']==fg.RADIUS,'Manual pilot provenance mismatch')
    manual={}
    require(len(mr['rows'])==12,'Manual rows mismatch')
    for r in mr['rows']:
        k=r['scene'],int(r['view']);stem=f'{k[0]}_{k[1]:04d}'
        p=MANUAL/'masks'/f'{stem}.png';j=p.with_suffix('.json')
        require(r['status']=='accepted' and load(j)==r and sha(p)==r['mask_sha256'],'Manual mask provenance mismatch')
        manual[k]=(p,r)
    require(set(manual)=={(s,v) for s in sp.SCENES for v in fg.VIEWS},'Manual identities changed')
    paths=[sp.OUT/'report.json',sp.OUT/'config.json',MANUAL/'report.json',MANUAL/'config.json',Path(__file__),Path(fg.__file__),Path(sp.__file__)]
    cfg=dict(source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in paths},camera_audit_sha256=audit_hash,
             scenes=list(sp.SCENES),views=list(sp.VIEWS),working_size=[W,H],neighbor_radius_px=RADIUS,
             min_neighbors=MIN_NEIGHBORS,min_distinct_points=MIN_POINTS,margin_fraction_per_side=MARGIN_FRACTION,
             min_margin_px=MIN_MARGIN,grabcut_iterations=5,dilation_radius_px=fg.RADIUS,
             reference_media_read=False,automatic_approval=False,opencv=cv2.__version__,numpy=np.__version__)
    return rgb,receipts,manual,cfg

def main():
    ap=argparse.ArgumentParser(description=__doc__);g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--pilot',action='store_true');g.add_argument('--self-test',action='store_true');args=ap.parse_args()
    self_test()
    if args.self_test:return
    rgb,receipts,manual,cfg=checked_sources()
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'masks').mkdir(exist_ok=True);(OUT/'sheets').mkdir(exist_ok=True)
    cp=OUT/'config.json'
    if cp.exists():require(load(cp)==cfg,'Pilot configuration changed; preserve output')
    else:fg.write_json(cp,cfg)
    cfg_hash=sha(cp);rows=[];sheets=[];summaries=[]
    for s in sp.SCENES:
        with np.load(sp.OUT/f'{s}.npz',allow_pickle=False) as z:
            ids=z['view_ids'];pix=z['pixels_working']
        require(ids.ndim==2 and ids.shape[1]==2 and pix.shape==(len(ids),2,2),'Invalid sparse arrays')
        tiles=[];sr=[]
        for v in sp.VIEWS:
            p=sp.audit.checked_path(rgb[(s,v)],receipts)
            im=cv2.imdecode(np.fromfile(str(p),np.uint8),cv2.IMREAD_COLOR)
            require(im is not None and im.shape==(1952,2368,3),'RGB decode failed')
            im=cv2.resize(im,(W,H),interpolation=cv2.INTER_AREA)
            uv=np.concatenate([pix[ids[:,k]==v,k,:] for k in (0,1)],axis=0)
            box,unique,dense=auto_box(uv)
            stem=f'{s}_{v:04d}';mp=OUT/'masks'/f'{stem}.png';jp=mp.with_suffix('.json')
            mask=None;reason=None
            if jp.exists():
                row=load(jp);require(row['config_sha256']==cfg_hash and row['scene']==s and row['view']==v and row['box']==(list(box) if box else None),'Resume identity mismatch')
                if row['mask_sha256'] is not None:
                    require(sha(mp)==row['mask_sha256'],'Saved candidate mask changed');mask=fg.load_mask(mp)
                else:require(not mp.exists(),'Unexpected mask without receipt')
            else:
                require(not mp.exists(),'Uncheckpointed mask exists; preserve for review')
                if box is None:reason='insufficient_or_unusable_ROI'
                else:
                    try:
                        mask=fg.grab(im,box)
                        if not mask.any():mask=None;reason='empty_grabcut'
                    except (cv2.error,RuntimeError) as exc:reason=f'grabcut_failed: {exc}'
                metrics=dict(manual_iou=None,manual_coverage=None,candidate_precision_vs_manual=None)
                if mask is not None:
                    if (s,v) in manual:metrics=compare(mask,fg.load_mask(manual[(s,v)][0]))
                    tmp=mp.with_name(mp.stem+'.tmp.png');fg.save_png(tmp,mask);tmp.replace(mp)
                row=dict(scene=s,view=v,config_sha256=cfg_hash,status='candidate_review_pending' if mask is not None else 'no_candidate',
                         reason=reason,box=list(box) if box else None,distinct_pixels=unique,dense_pixels=dense,
                         observations=len(uv),mask_sha256=sha(mp) if mask is not None else None,
                         mask_fraction=float(mask.mean()) if mask is not None else None,
                         in_mask=int(fg.sample(mask,uv).sum()) if mask is not None else None,
                         in_dilated_mask=int(fg.sample(fg.dilate(mask),uv).sum()) if mask is not None else None,
                         manual_comparison=(s,v) in manual,**metrics)
                fg.write_json(jp,row)
            sr.append(row);rows.append(row)
            overlay=fg.overlay(im,mask,uv) if mask is not None else im.copy()
            if box:
                x,y,w,h=box;cv2.rectangle(overlay,(x,y),(x+w-1,y+h-1),(255,180,0),2)
            tile=cv2.resize(overlay,(296,244),interpolation=cv2.INTER_AREA)
            label=f'{s}/{v:04d}'+(' FAIL' if mask is None else (f" IoU {row['manual_iou']:.2f}" if row['manual_iou'] is not None else ' review'))
            cv2.rectangle(tile,(0,226),(295,243),(0,0,0),-1);cv2.putText(tile,label,(4,239),cv2.FONT_HERSHEY_SIMPLEX,.40,(255,255,255),1,cv2.LINE_AA)
            tiles.append(tile)
        sheet=np.vstack([np.hstack(tiles[i:i+4]) for i in range(0,len(tiles),4)])
        q=OUT/'sheets'/f'{s}.jpg';ok,buf=cv2.imencode('.jpg',sheet,[cv2.IMWRITE_JPEG_QUALITY,93]);require(ok,'Sheet encode failed');buf.tofile(str(q));sheets.append(q)
        scores=[r['manual_iou'] for r in sr if r['manual_iou'] is not None]
        summary=dict(scene=s,views=len(sr),candidates=sum(r['mask_sha256'] is not None for r in sr),manual_comparisons=len(scores),manual_iou_median=float(np.median(scores)) if scores else None,manual_iou_min=min(scores) if scores else None)
        summaries.append(summary);print(json.dumps(summary),flush=True)
    require(len(rows)==80 and sha(cp)==cfg_hash,'Incomplete pilot or config changed')
    require(all(sha(ROOT/n)==h for n,h in cfg['source_sha256'].items()),'Source changed during pilot')
    with (OUT/'frames.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    scores=[r['manual_iou'] for r in rows if r['manual_iou'] is not None]
    report=dict(status='auto_foreground_candidates_complete',views_processed=len(rows),candidates_generated=sum(r['mask_sha256'] is not None for r in rows),no_candidate=sum(r['mask_sha256'] is None for r in rows),manual_comparisons_attempted=12,manual_comparisons_available=len(scores),manual_iou_median=float(np.median(scores)) if scores else None,manual_iou_min=min(scores) if scores else None,auto_masks_approved=0,scenes=summaries,reference_media_read=False,points_3d_filtered=False,depth_ranges_generated=False,output_sha256={p.relative_to(OUT).as_posix():sha(p) for p in [cp,OUT/'frames.csv',*sheets,*sorted((OUT/'masks').iterdir())]},caveats='ROI from dense pairwise RGB observations, not guaranteed object extent. Manual GrabCut masks are comparison proxies, not ground truth. All candidates require review; no model tuning or scene exclusion, no reference media read. Dilated masks are diagnostic only.')
    fg.write_json(OUT/'report.json',report);print(json.dumps({k:v for k,v in report.items() if k!='output_sha256'},indent=2));print('REPORT:',OUT/'report.json')

if __name__=='__main__':main()
