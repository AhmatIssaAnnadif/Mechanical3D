"""400-view RGB-only foreground pilot. Preserve all existing pilots; no approval.
Use the frozen 20-scene sparse extension. Run next to the existing scripts.
"""
import argparse
import csv
import json
import tempfile
from pathlib import Path
from collections import Counter
import cv2
import numpy as np
from scipy.spatial import cKDTree
import extend_skoltech3d_sparse_pilot as ext
import pilot_skoltech3d_auto_foreground as v1
import pilot_skoltech3d_white_box_v2 as v2

sp, fg = v1.sp, v1.fg
ROOT, PRE = sp.ROOT, sp.PRE
W, H = sp.W, sp.H
OUT = PRE / 'hybrid_foreground_pilot_v1'
require, sha, load = sp.require, sp.sha, sp.load
REUSE = {'white_box':'white_box_v2','vintage_camera':'sparse_v1','crane_toy':'sparse_v1'}
STEEL_REVIEW = {0,45,70,95}

def unique_uv(uv, w=W, h=H):
    uv=np.asarray(uv,dtype=np.float64).reshape(-1,2)
    uv=uv[np.isfinite(uv).all(axis=1)]
    uv=uv[(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)]
    p=np.unique(np.floor(uv+.5).astype(np.int32),axis=0)
    return p[(p[:,0]<w)&(p[:,1]<h)]

def robust_box(uv,w=W,h=H):
    p=unique_uv(uv,w,h)
    if len(p)<4:return None
    n=cKDTree(p).query_ball_point(p,40.,return_length=True)
    dense=p[n>=3]
    # Fall back to all points if dense support is too scarce; do not require
    # a single cluster (some scenes contain multiple objects).
    q=dense if len(dense)>=8 and len(dense)>=.45*len(p) else p
    lo,hi=np.percentile(q,[3,97],axis=0) if len(q)>=15 else (q.min(0),q.max(0))
    extent=np.maximum(hi-lo+1,1.)
    pad=np.maximum(48.,.35*extent)
    a=np.maximum(np.floor(lo-pad).astype(int),0)
    b=np.minimum(np.ceil(hi+pad+1).astype(int),[w,h])
    size=b-a
    if min(size)<4 or np.prod(size)>=.85*w*h:return None
    return tuple(map(int,(*a,*size)))

def contrast(image,uv):
    """Conservative alternative for bright objects on dark background.
    No hole fill or closing: preserve dark through-holes, and allow multiple
    supported components. Not suitable for all materials; never auto-approved.
    """
    g=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    edge=np.concatenate([g[:20].ravel(),g[-20:].ravel(),g[:,:20].ravel(),g[:,-20:].ravel()])
    if np.median(edge)>45:return None
    t,b=cv2.threshold(cv2.GaussianBlur(g,(5,5),0),0,255,cv2.THRESH_BINARY|cv2.THRESH_OTSU)
    if t<30:return None
    n,labels,stats,_=cv2.connectedComponentsWithStats(b,8)
    p=unique_uv(uv,image.shape[1],image.shape[0])
    if not len(p):return None
    hit=labels[p[:,1],p[:,0]]; counts=np.bincount(hit,minlength=n)
    keep=[k for k in range(1,n) if stats[k,cv2.CC_STAT_AREA]>=max(24,.0001*g.size) and counts[k]>=2]
    if not keep:return None
    m=np.isin(labels,keep).astype(np.uint8)
    if not .0003<=m.mean()<=.45 or fg.sample(fg.dilate(m),p).mean()<.50:return None
    return m

def valid_mask(m):
    return m is not None and m.shape==(H,W) and np.isin(m,[0,1]).all() and .0003<=m.mean()<=.65

def make_grab(im,box):
    if box is None:return None
    try:
        m=fg.grab(im,box)
        return m if valid_mask(m) else None
    except (cv2.error,RuntimeError):return None

def metrics(m,uv):
    if m is None:return dict(area=None,bbox=None,support=None,support_dilated=None,border=None)
    x,y,w,h=cv2.boundingRect(m)
    p=unique_uv(uv)
    return dict(area=float(m.mean()),bbox=[x,y,w,h],support=float(fg.sample(m,p).mean()) if len(p) else None,
        support_dilated=float(fg.sample(fg.dilate(m),p).mean()) if len(p) else None,
        border=bool(x==0 or y==0 or x+w==W or y+h==H))

def verify_hashes(folder,report):
    require(all(sha(folder/n)==h for n,h in report['output_sha256'].items()),'Changed outputs: '+str(folder))

def sources():
    rgb,receipts,manual,_=v1.checked_sources()
    e=load(ext.OUT/'report.json'); c=load(ext.OUT/'config.json')
    scenes=list(sp.audit.full.inv.SCENES)
    require(e['status']=='complete_sparse_extension_pilot' and e['scenes_processed']==20 and e['views_total']==400 and e['pairs_total']==815 and e['pairwise_points']==72560 and e['reference_media_read'] is False and c['scenes']==scenes and c['views']==list(sp.VIEWS) and c['working_size']==[W,H],'Unexpected extended pilot')
    verify_hashes(ext.OUT,e)
    require(all(sha(ROOT/n)==h for n,h in c['source_sha256'].items()),'Extended source changed')
    a=load(v1.OUT/'report.json'); b=load(v2.OUT/'report.json')
    require(a['status']=='auto_foreground_candidates_complete' and a['candidates_generated']==77 and b['status']=='white_box_v2_candidates_complete' and b['candidates_generated']==20 and a['reference_media_read'] is False and b['reference_media_read'] is False,'Previous mask reports mismatch')
    verify_hashes(v1.OUT,a);verify_hashes(v2.OUT,b)
    paths=[Path(__file__),Path(ext.__file__),Path(v1.__file__),Path(v2.__file__),Path(fg.__file__),Path(sp.__file__),ext.OUT/'report.json',v1.OUT/'report.json',v2.OUT/'report.json',v1.MANUAL/'report.json',sp.SOURCE/'report.json']
    cfg=dict(source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in paths},scenes=scenes,views=list(sp.VIEWS),working_size=[W,H],reuse=REUSE,robust_quantiles=[3,97],robust_margin=.35,robust_min_margin_px=48,reference_media_read=False,automatic_approval=False,opencv=cv2.__version__,numpy=np.__version__,notes='Robust GrabCut first for new scenes; V1 fallback then contrast. Alternatives and neighbor checks are diagnostics, not validated mask selection.')
    return rgb,receipts,manual,cfg

def save_image(p,a):
    ok,b=cv2.imencode('.jpg',a,[cv2.IMWRITE_JPEG_QUALITY,93]);require(ok,'JPEG encoding failed');b.tofile(str(p))

def process_scene(s,stage,rgb,receipts,manual,cfg_hash):
    src=ext.OUT/'scenes'/s
    rec=load(src/'receipt.json');ext.check_arrays(src/f'{s}.npz',rec['summary'],ext.read_pairs(src/'pairs.csv'))
    with np.load(src/f'{s}.npz',allow_pickle=False) as z:ids=z['view_ids'];pix=z['pixels_working']
    poses=load(sp.SOURCE/'cameras'/f'{s}.json')['poses']; axes={p['view']:np.asarray(p['R'])[2] for p in poses}
    (stage/'masks').mkdir();(stage/'alternatives').mkdir()
    rows=[];tiles=[]
    for v in sp.VIEWS:
        p=sp.audit.checked_path(rgb[(s,v)],receipts)
        im=cv2.imdecode(np.fromfile(str(p),np.uint8),cv2.IMREAD_COLOR)
        require(im is not None and im.shape==(1952,2368,3),'Invalid RGB')
        im=cv2.resize(im,(W,H),interpolation=cv2.INTER_AREA)
        uv=np.concatenate([pix[ids[:,k]==v,k,:] for k in (0,1)],axis=0)
        stem=f'{s}_{v:04d}'; box0,_,_=v1.auto_box(uv);box1=robust_box(uv)
        alternatives={}
        if s in REUSE:
            folder=v2.OUT if s=='white_box' else v1.OUT
            m=fg.load_mask(folder/'masks'/f'{stem}.png');method=REUSE[s]
            require(valid_mask(m),'Invalid reused mask')
        else:
            a=make_grab(im,box1);b=make_grab(im,box0) if box0!=box1 else a
            c=contrast(im,uv)
            candidates={'robust_grabcut':a,'sparse_v1':b,'contrast_unfilled':c}
            method=next((k for k,m in candidates.items() if m is not None),'none')
            m=candidates.get(method)
            for k,alt in candidates.items():
                if k!=method and alt is not None:
                    q=stage/'alternatives'/f'{stem}_{k}.png';fg.save_png(q,alt)
                    alternatives[k]=dict(iou=float(v1.compare(alt,m)['manual_iou']),area=float(alt.mean()),sha256=sha(q))
        d=metrics(m,uv);flags=[]
        if m is None:flags.append('no_candidate')
        else:
            if d['border']:flags.append('image_border_contact')
            if d['support_dilated'] is None or d['support_dilated']<.8:flags.append('low_sparse_retention')
            if any(a['iou']<.70 for a in alternatives.values()):flags.append('method_disagreement')
        if len(unique_uv(uv))<12:flags.append('few_distinct_pixels')
        if s=='steel_grater' and v in STEEL_REVIEW:flags.append('known_v1_defect')
        if s=='white_box' and v in (0,25,70,90):flags.append('known_dark_side_loss')
        if s in ('plastic_micro_cover','black_dewar','red_telescope','steel_samovar'):flags.append('optical_challenge')
        manual_iou=None
        if m is not None and (s,v) in manual:manual_iou=v1.compare(m,fg.load_mask(manual[(s,v)][0]))['manual_iou']
        if manual_iou is not None and manual_iou<.90:flags.append('manual_iou_below_0.90')
        h=None
        if m is not None:
            q=stage/'masks'/f'{stem}.png';fg.save_png(q,m);h=sha(q)
        row=dict(scene=s,view=v,status='candidate_review_pending' if m is not None else 'no_candidate',method=method,mask_sha256=h,unique_pixels=len(unique_uv(uv)),observations=len(uv),v1_roi=box0,robust_roi=box1,manual_iou=manual_iou,alternatives=alternatives,flags=flags,**d)
        rows.append(row)
        overlay=fg.overlay(im,m,uv) if m is not None else im.copy()
        tiles.append(cv2.resize(overlay,(296,244),interpolation=cv2.INTER_AREA))
    # Nearby camera directions are a diagnostic only; no mask/ROI modified.
    for r in rows:
        if r['area'] is None:continue
        near=sorted([q for q in rows if q['view']!=r['view'] and q['area'] is not None],key=lambda q:float(np.arccos(np.clip(axes[r['view']]@axes[q['view']],-1,1))))[:4]
        if len(near)>=3:
            ratio=r['area']/float(np.median([q['area'] for q in near]));r['neighbor_area_ratio']=ratio
            if not .55<=ratio<=1.8:r['flags'].append('neighbor_area_outlier')
    for r,tile in zip(rows,tiles):
        cv2.rectangle(tile,(0,226),(295,243),(0,0,0),-1)
        label=f"{s}/{r['view']:04d} "+('FAIL' if r['mask_sha256'] is None else ('CHECK' if r['flags'] else 'review'))
        cv2.putText(tile,label,(3,239),cv2.FONT_HERSHEY_SIMPLEX,.40,(255,255,255),1,cv2.LINE_AA)
    save_image(stage/'preview.jpg',np.vstack([np.hstack(tiles[i:i+4]) for i in range(0,20,4)]))
    fg.write_json(stage/'frames.json',rows)
    fg.write_json(stage/'receipt.json',dict(config_sha256=cfg_hash,scene=s,output_sha256={p.relative_to(stage).as_posix():sha(p) for p in sorted(stage.rglob('*')) if p.is_file()}))
    return rows

def self_test():
    fg.self_test()
    p=np.array([[x,y] for x in range(100,170,5) for y in range(100,170,5)]+[[450,450],[480,480]])
    box=robust_box(p,500,500);x,y,w,h=box
    require(x<=100 and y<=100 and x+w>165 and y+h>165 and x+w<450,'Robust ROI outlier test')
    require(robust_box([[1,1]]*20) is None,'Duplicate test')
    im=np.zeros((300,400,3),np.uint8);im[80:220,90:260]=210;im[125:175,140:200]=0
    uv=np.array([[110,100],[120,110],[240,200],[230,190],[130,100]])
    m=contrast(im,uv);require(m is not None and m[100,110] and not m[150,170] and not m[0,0],'Contrast through-hole test')
    print('HYBRID SELF TEST OK (robust ROI, duplicates, contrast preserves hole)',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);g=ap.add_mutually_exclusive_group(required=True);g.add_argument('--pilot',action='store_true');g.add_argument('--self-test',action='store_true');args=ap.parse_args()
    self_test()
    if args.self_test:return
    rgb,receipts,manual,cfg=sources();OUT.mkdir(parents=True,exist_ok=True);cp=OUT/'config.json'
    if cp.exists():require(load(cp)==cfg,'Changed configuration; preserve old outputs')
    else:fg.write_json(cp,cfg)
    cfg_hash=sha(cp);folder=OUT/'scenes';folder.mkdir(exist_ok=True)
    rows=[];summaries=[];hashes={}
    for i,s in enumerate(cfg['scenes'],1):
        dest=folder/s
        if not dest.exists():
            with tempfile.TemporaryDirectory(prefix=s+'_',dir=OUT) as tmp:
                stage=Path(tmp)/s;stage.mkdir();process_scene(s,stage,rgb,receipts,manual,cfg_hash);stage.rename(dest)
        r=load(dest/'receipt.json');require(r['config_sha256']==cfg_hash and r['scene']==s,'Checkpoint identity mismatch');verify_hashes(dest,r)
        sr=load(dest/'frames.json');require([q['view'] for q in sr]==list(sp.VIEWS) and all(q['scene']==s for q in sr),'Scene frame mismatch')
        for q in sr:
            if q['mask_sha256'] is not None:
                require(sha(dest/'masks'/f'{s}_{q["view"]:04d}.png')==q['mask_sha256'],'Mask hash mismatch')
        mi=[q['manual_iou'] for q in sr if q['manual_iou'] is not None]
        summary=dict(scene=s,views=len(sr),candidates=sum(q['mask_sha256'] is not None for q in sr),flagged=sum(bool(q['flags']) for q in sr),methods=dict(Counter(q['method'] for q in sr)),manual_iou_median=float(np.median(mi)) if mi else None,manual_iou_min=min(mi) if mi else None)
        summaries.append(summary);rows.extend(sr);hashes.update({p.relative_to(OUT).as_posix():sha(p) for p in sorted(dest.rglob('*')) if p.is_file()});print(f'[{i}/20] '+json.dumps(summary),flush=True)
    require(len(rows)==400 and all(sha(ROOT/n)==h for n,h in cfg['source_sha256'].items()) and sha(cp)==cfg_hash,'Incomplete or changed provenance')
    # Flat CSV includes JSON-encoded diagnostics for review.
    fields=sorted(set().union(*(r.keys() for r in rows)))
    with (OUT/'frames.csv').open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=fields);wr.writeheader();wr.writerows({k:json.dumps(v) if isinstance(v,(list,dict,tuple)) else v for k,v in r.items()} for r in rows)
    hashes.update({'config.json':sha(cp),'frames.csv':sha(OUT/'frames.csv')})
    report=dict(status='hybrid_foreground_candidates_complete',views_processed=len(rows),scenes_processed=len(summaries),candidates_generated=sum(r['mask_sha256'] is not None for r in rows),no_candidate=sum(r['mask_sha256'] is None for r in rows),flagged_views=sum(bool(r['flags']) for r in rows),flag_counts=dict(Counter(f for r in rows for f in r['flags'])),methods=dict(Counter(r['method'] for r in rows)),auto_masks_approved=0,scenes=summaries,reference_media_read=False,points_3d_filtered=False,depth_ranges_generated=False,output_sha256=hashes,caveats='All masks are candidates; flags are heuristic and unflagged masks may be wrong. Neighbor area uses official camera axes. Sparse retention is not accuracy. Reused methods selected after RGB inspection; no independent ground-truth masks. No scanner media read or scene excluded.')
    fg.write_json(OUT/'report.json',report);print(json.dumps({k:v for k,v in report.items() if k not in ('scenes','output_sha256')},indent=2));print('REPORT:',OUT/'report.json')

if __name__=='__main__':main()
