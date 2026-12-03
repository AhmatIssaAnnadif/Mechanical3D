"""White-box RGB silhouette pilot, independent of SIFT density.
Run beside pilot_skoltech3d_auto_foreground.py. No reference media read.
All masks remain candidates. V1 and manual files are read-only.
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pilot_skoltech3d_auto_foreground as v1

sp, fg = v1.sp, v1.fg
W,H = v1.W,v1.H
ROOT,PRE = v1.ROOT,v1.PRE
OUT = PRE / 'white_box_foreground_v2'
SCENE = 'white_box'
require,sha,load = v1.require,v1.sha,v1.load

def candidate(image):
    """RGB contrast only: Otsu, closing, largest external contour, fill.
    Fill internal dark regions because this object is a recessed solid.
    A generic perforated-object segmentation must NOT use this rule blindly.
    """
    require(image.ndim==3 and image.shape[2]==3 and image.dtype==np.uint8,
            'Expected uint8 BGR image')
    h,w = image.shape[:2]
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    smooth=cv2.GaussianBlur(gray,(5,5),0)
    threshold,binary=cv2.threshold(smooth,0,255,cv2.THRESH_BINARY|cv2.THRESH_OTSU)
    closed=cv2.morphologyEx(binary,cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))
    contours,_=cv2.findContours(closed,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    result={'otsu_threshold':float(threshold),'mask_fraction':None,'box':None,
            'touches_border':None,'reason':None}
    if not contours:
        result['reason']='no_contour';return None,result
    c=max(contours,key=cv2.contourArea)
    mask=np.zeros((h,w),np.uint8)
    cv2.drawContours(mask,[c],-1,1,cv2.FILLED)
    x,y,bw,bh=cv2.boundingRect(c)
    fraction=float(mask.mean())
    touches=bool(x==0 or y==0 or x+bw==w or y+bh==h)
    result.update(mask_fraction=fraction,box=[x,y,bw,bh],touches_border=touches)
    # Broad sanity gates, not evidence of mask correctness.
    if not .005 <= fraction <= .65 or min(bw,bh)<8:
        result['reason']='implausible_area_or_extent';return None,result
    # Border contact is reported, not rejected: a real object may be truncated.
    return mask,result

def self_test():
    a=np.full((200,300,3),10,np.uint8)
    a[160:]=30  # darker table
    a[45:155,75:225]=200
    a[70:125,105:180]=20  # dark recess, not a through-hole
    a[15:19,15:19]=250  # isolated highlight
    m,d=candidate(a)
    truth=np.zeros(a.shape[:2],bool);truth[45:155,75:225]=True
    require(m is not None and m[100,130]==1 and m[16,16]==0 and m[180,140]==0,
            'Recess/background/isolated highlight test')
    require(v1.compare(m,truth)['manual_iou']>.97,'Synthetic shape overlap test')
    m,d=candidate(np.zeros_like(a))
    require(m is None,'Empty image rejection test')
    m,d=candidate(np.full_like(a,255))
    require(m is None,'Full foreground rejection test')
    print('SELF TEST OK (RGB contrast, recess fill, isolated highlight, table, empty/full rejection)',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    modes=ap.add_mutually_exclusive_group(required=True)
    modes.add_argument('--pilot',action='store_true')
    modes.add_argument('--self-test',action='store_true')
    args=ap.parse_args()
    self_test()
    if args.self_test:return
    rgb,receipts,manual,source_cfg=v1.checked_sources()
    prev=load(v1.OUT/'report.json')
    require(prev['status']=='auto_foreground_candidates_complete' and
            prev['views_processed']==80 and prev['candidates_generated']==77 and
            prev['auto_masks_approved']==0 and prev['reference_media_read'] is False,
            'Unexpected V1 report')
    hashes=prev['output_sha256']
    require(all(sha(v1.OUT/n)==h for n,h in hashes.items()),'V1 output changed')
    with (v1.OUT/'frames.csv').open(encoding='utf-8-sig',newline='') as f:
        oldrows=[r for r in csv.DictReader(f) if r['scene']==SCENE]
    old={int(r['view']):r for r in oldrows}
    require(len(oldrows)==len(old)==20 and set(old)==set(sp.VIEWS),
            'Unexpected V1 white_box view identities')
    paths=[Path(__file__),Path(v1.__file__),v1.OUT/'report.json',
           v1.OUT/'config.json',v1.OUT/'frames.csv']
    source_hashes=dict(source_cfg['source_sha256'])
    source_hashes.update({p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    cfg=dict(source_sha256=source_hashes,scene=SCENE,views=list(sp.VIEWS),
             working_size=[W,H],method='RGB Otsu + 7px closing + largest external contour fill',
             gaussian_kernel=5,closing_kernel=7,area_fraction_gate=[.005,.65],
             manual_comparison_only=True,reference_media_read=False,
             automatic_approval=False,opencv=cv2.__version__,numpy=np.__version__)
    # A completed V1 or manual pilot is never overwritten. Run V2 only once;
    # if interrupted preserve its directory before starting another run.
    require(not OUT.exists(),'V2 output exists; preserve it before a new run')
    OUT.mkdir(parents=True);(OUT/'masks').mkdir()
    fg.write_json(OUT/'config.json',cfg)
    rows=[];tiles=[]
    with np.load(sp.OUT/f'{SCENE}.npz',allow_pickle=False) as z:
        ids=z['view_ids'];pix=z['pixels_working']
    require(ids.ndim==2 and ids.shape[1]==2 and pix.shape==(len(ids),2,2),'Bad sparse arrays')
    for v in sp.VIEWS:
        p=sp.audit.checked_path(rgb[(SCENE,v)],receipts)
        im=cv2.imdecode(np.fromfile(str(p),np.uint8),cv2.IMREAD_COLOR)
        require(im is not None and im.shape==(1952,2368,3),'RGB shape changed')
        im=cv2.resize(im,(W,H),interpolation=cv2.INTER_AREA)
        uv=np.concatenate([pix[ids[:,k]==v,k,:] for k in (0,1)],axis=0)
        # Generate before loading manual mask: manual mask never used to choose V2.
        m,diag=candidate(im)
        stem=f'{SCENE}_{v:04d}'
        mp=OUT/'masks'/f'{stem}.png'
        row=dict(scene=SCENE,view=v,status='candidate_review_pending' if m is not None else 'no_candidate',
                 **diag,observations=len(uv),in_mask=None,in_dilated_mask=None,
                 mask_sha256=None,v1_status=old[v]['status'],
                 manual_comparison=(SCENE,v) in manual,
                 v1_manual_iou=None,v2_manual_iou=None,
                 v2_manual_coverage=None,v2_precision_vs_manual=None)
        if m is not None:
            fg.save_png(mp,m)
            row.update(mask_sha256=sha(mp),in_mask=int(fg.sample(m,uv).sum()),
                       in_dilated_mask=int(fg.sample(fg.dilate(m),uv).sum()))
        if (SCENE,v) in manual:
            ref=fg.load_mask(manual[(SCENE,v)][0])
            if old[v]['mask_sha256']:
                op=v1.OUT/'masks'/f'{stem}.png'
                require(sha(op)==old[v]['mask_sha256'],'V1 mask hash mismatch')
                row['v1_manual_iou']=v1.compare(fg.load_mask(op),ref)['manual_iou']
            if m is not None:
                met=v1.compare(m,ref)
                row.update(v2_manual_iou=met['manual_iou'],
                           v2_manual_coverage=met['manual_coverage'],
                           v2_precision_vs_manual=met['candidate_precision_vs_manual'])
        vis=fg.overlay(im,m,uv) if m is not None else im.copy()
        tile=cv2.resize(vis,(296,244),interpolation=cv2.INTER_AREA)
        label=f'{SCENE}/{v:04d} '+('FAIL' if m is None else
              (f"IoU {row['v2_manual_iou']:.2f}" if row['v2_manual_iou'] is not None else 'review'))
        cv2.rectangle(tile,(0,226),(295,243),(0,0,0),-1)
        cv2.putText(tile,label,(4,239),cv2.FONT_HERSHEY_SIMPLEX,.40,(255,255,255),1,cv2.LINE_AA)
        tiles.append(tile);rows.append(row)
        print(json.dumps(row,allow_nan=False),flush=True)
    sheet=np.vstack([np.hstack(tiles[i:i+4]) for i in range(0,len(tiles),4)])
    ok,b=cv2.imencode('.jpg',sheet,[cv2.IMWRITE_JPEG_QUALITY,93])
    require(ok,'Preview encoding failed');b.tofile(str(OUT/'preview.jpg'))
    with (OUT/'frames.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    require(all(sha(ROOT/n)==h for n,h in source_hashes.items()),'Source changed during V2')
    scores=[r['v2_manual_iou'] for r in rows if r['v2_manual_iou'] is not None]
    report=dict(status='white_box_v2_candidates_complete',views_processed=len(rows),
                candidates_generated=sum(r['mask_sha256'] is not None for r in rows),
                no_candidate=sum(r['mask_sha256'] is None for r in rows),
                border_touch_candidates=sum(r['mask_sha256'] is not None and r['touches_border'] for r in rows),
                manual_comparisons_available=len(scores),
                manual_iou_median=float(np.median(scores)) if scores else None,
                manual_iou_min=min(scores) if scores else None,
                comparisons=[{k:r[k] for k in ('view','v1_manual_iou','v2_manual_iou','v2_manual_coverage','v2_precision_vs_manual')}
                             for r in rows if r['manual_comparison']],
                auto_masks_approved=0,reference_media_read=False,points_3d_filtered=False,
                depth_ranges_generated=False,
                output_sha256={p.relative_to(OUT).as_posix():sha(p) for p in sorted(OUT.rglob('*')) if p.is_file()},
                caveats='Targeted RGB-only white_box method developed after visual review of V1. Manual masks are comparison proxies, not independent ground truth. Filled recesses are appropriate only if they are not through-holes. All masks require review. No reference geometry, model training, scene exclusion or modification of V1.')
    fg.write_json(OUT/'report.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='output_sha256'},indent=2,allow_nan=False))
    print('REPORT:',OUT/'report.json')

if __name__=='__main__':main()
