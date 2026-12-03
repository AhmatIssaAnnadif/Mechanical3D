"""Human review of the frozen 400-view RGB foreground pilot. No scanner reads.
Run beside pilot_skoltech3d_hybrid_foreground.py. Existing outputs are read-only.
--scene NAME (repeatable), --priority (8 scenes), or --all (20 scenes).
All modes share resumable output.
"""
import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
import pilot_skoltech3d_hybrid_foreground as hy

sp, fg = hy.sp, hy.fg
ROOT, PRE, W, H = hy.ROOT, hy.PRE, hy.W, hy.H
OUT = PRE / 'foreground_review_v1'
require, sha, load = hy.require, hy.sha, hy.load
PRIORITY = ('large_sprinkler','yellow_bike_wheel','green_funnels','plastic_micro_cover',
            'steel_grater','white_box','yellow_toy_truck','rubiks_cube')
DW, DH = 888, 732
TITLE = 'Mechanical3D RGB review'


def padded_box(box, fraction=.20, minimum=24):
    x,y,w,h=map(int,box)
    require(w>0 and h>0 and x>=0 and y>=0 and x+w<=W and y+h<=H,'Invalid box')
    px=max(minimum,int(np.ceil(w*fraction))); py=max(minimum,int(np.ceil(h*fraction)))
    a,b=max(0,x-px),max(0,y-py); c,d=min(W,x+w+px),min(H,y+h+py)
    return a,b,c-a,d-b


def rect_working(rect):
    x,y,w,h=map(int,rect)
    if min(w,h)<=0:return None
    a,b=max(0,int(np.floor(x*W/DW))),max(0,int(np.floor(y*H/DH)))
    c,d=min(W,int(np.ceil((x+w)*W/DW))),min(H,int(np.ceil((y+h)*H/DH)))
    return (a,b,c-a,d-b) if min(c-a,d-b)>=4 else None


def display_rect(im):
    title='Draw full object ROI - ENTER / SPACE; C cancel'
    cv2.namedWindow(title,cv2.WINDOW_AUTOSIZE)
    r=cv2.selectROI(title,cv2.resize(im,(DW,DH),interpolation=cv2.INTER_AREA),False,False)
    cv2.destroyWindow(title)
    return rect_working(r)


def mask_ok(m):
    return m is not None and m.shape==(H,W) and np.isin(m,[0,1]).all() and 0<int(m.sum())<W*H


def map_pixel(x,y,box):
    a,b,w,h=box
    return (int(np.clip(np.floor(a+(x+.5)*w/DW),a,a+w-1)),
            int(np.clip(np.floor(b+(y+.5)*h/DH),b,b+h-1)))


def review(im, candidates, scene, view, flags):
    # Masks are 0/1. Paint edits are explicitly human, not automatic.
    idx=0; m=candidates[0][1].copy(); method=candidates[0][0]
    zoom=False; show=True; brush=10; previous=None; last=None; mode=0
    box=(0,0,W,H); roi=None
    def mouse(event,x,y,buttons,param):
        nonlocal m,previous,last,mode,method
        if event in (cv2.EVENT_LBUTTONDOWN,cv2.EVENT_RBUTTONDOWN):
            previous=m.copy(); mode=1 if event==cv2.EVENT_LBUTTONDOWN else -1
            last=map_pixel(x,y,box);method='manual_paint'
            cv2.circle(m,last,brush,1 if mode==1 else 0,-1)
        elif event==cv2.EVENT_MOUSEMOVE and mode and last is not None:
            pressed=(buttons & (cv2.EVENT_FLAG_LBUTTON if mode==1 else cv2.EVENT_FLAG_RBUTTON))
            if pressed:
                p=map_pixel(x,y,box);cv2.line(m,last,p,1 if mode==1 else 0,2*brush+1);last=p
            else:mode=0;last=None
        elif event in (cv2.EVENT_LBUTTONUP,cv2.EVENT_RBUTTONUP):mode=0;last=None
    cv2.namedWindow(TITLE,cv2.WINDOW_AUTOSIZE);cv2.setMouseCallback(TITLE,mouse)
    print(f'\n{scene}/{view:04d} | {method} | flags={flags}',flush=True)
    print('A accept | B new GrabCut ROI | T alternative | Z zoom | V overlay | F ROI only | S unresolved | Q pause',flush=True)
    print('Left mouse adds / Right removes; U undo; + / - brush; R reset',flush=True)
    try:
        while True:
            # Keep current zoom stable while painting. Z toggles full frame / current extent.
            a,b,w,h=box
            crop=im[b:b+h,a:a+w].copy(); mc=m[b:b+h,a:a+w].astype(bool)
            if show:
                crop[mc]=(crop[mc].astype(np.float32)*.63+np.array([0,180,0])*.37).astype(np.uint8)
                cs,_=cv2.findContours(mc.astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(crop,cs,-1,(0,255,0),1)
            screen=cv2.resize(crop,(DW,DH),interpolation=cv2.INTER_LINEAR)
            cv2.putText(screen,f'{scene}/{view:04d} {method} brush={brush}',(8,22),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
            cv2.imshow(TITLE,screen)
            k=cv2.waitKey(30)&255
            if k in (ord('q'),27) or cv2.getWindowProperty(TITLE,cv2.WND_PROP_VISIBLE)<1:return None
            if k==ord('a'):
                if not mask_ok(m):print('Empty/full mask; correct or use F/S.',flush=True);continue
                # User validates complete object coverage. 10% per-side crop margin (minimum 16 px).
                return 'mask_accepted',m,tuple(cv2.boundingRect(m)),method
            if k==ord('s'):return 'unresolved',None,None,'human_review'
            if k==ord('v'):show=not show
            if k==ord('z'):
                zoom=not zoom;box=padded_box(cv2.boundingRect(m),.50,64) if zoom and mask_ok(m) else (0,0,W,H)
            if k==ord('u') and previous is not None:
                m,previous=previous,None;method='manual_undo'
            if k in (ord('+'),ord('=')):brush=min(80,brush+3)
            if k==ord('-'):brush=max(2,brush-3)
            if k in (ord('r'),ord('t')):
                if k==ord('t'):idx=(idx+1)%len(candidates)
                else:idx=0
                previous=m.copy();method,m=candidates[idx][0],candidates[idx][1].copy();zoom=False;box=(0,0,W,H)
            if k in (ord('b'),ord('f')):
                roi=display_rect(im)
                if roi is None:continue
                if k==ord('f'):return 'roi_only',None,roi,'manual_rectangle'
                try:new=fg.grab(im,roi)
                except (cv2.error,RuntimeError) as e:print('GrabCut failed:',e,flush=True);continue
                if not mask_ok(new):print('Invalid GrabCut mask; use paint or F.',flush=True);continue
                previous=m.copy();m=new;method='manual_roi_grabcut';zoom=False;box=(0,0,W,H)
    finally:
        cv2.destroyAllWindows()


def check_receipt(dest, scene, view, source_hash, cfg_hash):
    r=load(dest/'receipt.json')
    require(r['scene']==scene and r['view']==view and r['candidate_sha256']==source_hash and r['config_sha256']==cfg_hash,'Review identity mismatch')
    require(r['status'] in ('mask_accepted','roi_only','unresolved'),'Review status invalid')
    require(r['reference_media_read'] is False,'Reference policy mismatch')
    if r['status']=='mask_accepted':
        p=dest/'mask.png';require(sha(p)==r['mask_sha256'],'Reviewed mask changed')
        m=fg.load_mask(p);require(mask_ok(m) and list(cv2.boundingRect(m))==r['object_box'],'Reviewed bbox mismatch')
        require(abs(float(m.mean())-r['mask_fraction'])<1e-12,'Reviewed area mismatch')
    else:require(not (dest/'mask.png').exists() and r['mask_sha256'] is None,'Unexpected accepted mask')
    if r['status']=='unresolved':require(r['object_box'] is None and r['crop_box'] is None,'Unresolved ROI')
    else:require(list(padded_box(r['object_box'],.10,16))==r['crop_box'],'Crop ROI mismatch')
    return r


def save_review(dest, scene, view, source_hash, cfg_hash, decision):
    status,m,box,method=decision
    require(status in ('mask_accepted','roi_only','unresolved'),'Invalid decision')
    require((status=='mask_accepted')==(m is not None),'Mask/status mismatch')
    require((status=='unresolved')==(box is None),'ROI/status mismatch')
    with tempfile.TemporaryDirectory(prefix='review_',dir=dest.parent) as tmp:
        stage=Path(tmp)/'frame';stage.mkdir()
        r=dict(scene=scene,view=view,status=status,method=method,config_sha256=cfg_hash,
               candidate_sha256=source_hash,mask_sha256=None,mask_fraction=None,
               object_box=list(box) if box is not None else None,
               crop_box=list(padded_box(box,.10,16)) if box is not None else None,
               reference_media_read=False)
        if m is not None:
            require(mask_ok(m) and tuple(cv2.boundingRect(m))==tuple(box),'Invalid reviewed mask')
            fg.save_png(stage/'mask.png',m);r.update(mask_sha256=sha(stage/'mask.png'),mask_fraction=float(m.mean()))
        fg.write_json(stage/'receipt.json',r);check_receipt(stage,scene,view,source_hash,cfg_hash);stage.rename(dest)
    return r


def self_test():
    require(rect_working((0,0,DW,DH))==(0,0,W,H),'ROI transform test')
    require(map_pixel(0,0,(100,200,200,100))==(100,200),'Mouse mapping test')
    require(map_pixel(DW-1,DH-1,(100,200,200,100))==(299,299),'Mouse mapping test 2')
    require(padded_box((0,0,100,100),.10,16)==(0,0,116,116),'Padding test')
    m=np.zeros((H,W),np.uint8);m[50:90,100:130]=1
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'test';s='test';h='a'*64;c='b'*64
        r=save_review(p,s,0,h,c,('mask_accepted',m,cv2.boundingRect(m),'synthetic'))
        require(r==check_receipt(p,s,0,h,c),'Receipt roundtrip')
        for name,decision in [('roi',('roi_only',None,(2,3,40,50),'manual_rectangle')),('unresolved',('unresolved',None,None,'human_review'))]:
            r=save_review(Path(tmp)/name,s,5,h,c,decision);require(r['status']==name or name=='roi' and r['status']=='roi_only','Decision test')
        (p/'mask.png').write_bytes(b'bad')
        try:check_receipt(p,s,0,h,c)
        except RuntimeError:pass
        else:raise RuntimeError('Corrupt mask accepted')
    print('REVIEW SELF TEST OK (ROI, mouse mapping, crop, decisions, hash checks)',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__);g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--priority',action='store_true');g.add_argument('--all',action='store_true');g.add_argument('--scene',action='append',choices=list(sp.audit.full.inv.SCENES));g.add_argument('--self-test',action='store_true');args=ap.parse_args()
    self_test()
    if args.self_test:return
    rgb,receipts,audit_hash=sp.provenance()
    source=load(hy.OUT/'report.json');hc=load(hy.OUT/'config.json')
    require(source['status']=='hybrid_foreground_candidates_complete' and source['views_processed']==400 and source['candidates_generated']==400 and source['flagged_views']==223 and source['reference_media_read'] is False,'Unexpected hybrid pilot')
    hy.verify_hashes(hy.OUT,source)
    require(all(sha(ROOT/n)==h for n,h in hc['source_sha256'].items()),'Hybrid source changed')
    scenes=list(hc['scenes']);views=list(hc['views']);require(len(scenes)==len(set(scenes))==20 and len(views)==20 and hc['working_size']==[W,H],'Pilot identity mismatch')
    paths=[Path(__file__),Path(hy.__file__),Path(fg.__file__),Path(sp.__file__),hy.OUT/'report.json',hy.OUT/'config.json',sp.SOURCE/'report.json']
    cfg=dict(source_sha256={p.resolve().relative_to(ROOT.resolve()).as_posix():sha(p) for p in paths},working_size=[W,H],scenes=scenes,views=views,method='human review RGB; candidate selection, GrabCut, paint or ROI-only',camera_audit_sha256=audit_hash,reference_media_read=False,opencv=cv2.__version__,numpy=np.__version__,crop_margin_per_side=.10,crop_min_margin=16)
    OUT.mkdir(parents=True,exist_ok=True);cp=OUT/'config.json'
    if cp.exists():require(load(cp)==cfg,'Review configuration changed; preserve previous reviews')
    else:fg.write_json(cp,cfg)
    ch=sha(cp);all_rows={}
    for s in scenes:
        src=hy.OUT/'scenes'/s; rows=load(src/'frames.json');require([r['view'] for r in rows]==views and all(r['scene']==s for r in rows),'Invalid scene rows')
        all_rows[s]={r['view']:r for r in rows}
    selected=list(dict.fromkeys(args.scene)) if args.scene else (list(PRIORITY) if args.priority else list(PRIORITY)+[s for s in scenes if s not in PRIORITY])
    def report():
        saved=[]
        for s in scenes:
            for v in views:
                d=OUT/'scenes'/s/f'{v:04d}'
                if d.exists():saved.append(check_receipt(d,s,v,all_rows[s][v]['mask_sha256'],ch))
        counts=Counter(r['status'] for r in saved)
        summary=dict(status='foreground_review_complete' if len(saved)==400 else 'foreground_review_partial',views_recorded=len(saved),mask_accepted=counts['mask_accepted'],roi_only=counts['roi_only'],unresolved=counts['unresolved'],remaining_unreviewed=400-len(saved),reference_media_read=False,points_3d_filtered=False,depth_ranges_generated=False,rows=saved,caveats='Human RGB review, not independent ground truth. ROI-only and unresolved views have no approved silhouette. No scanner or training data changed.')
        fg.write_json(OUT/'report.json',summary);print(json.dumps({k:v for k,v in summary.items() if k!='rows'},indent=2),flush=True);print('REPORT:',OUT/'report.json',flush=True)
    try:
        for s in selected:
            src=hy.OUT/'scenes'/s;folder=OUT/'scenes'/s;folder.mkdir(parents=True,exist_ok=True)
            # Review flagged views first, but also inspect every unflagged view.
            for v in sorted(views,key=lambda v:(not bool(all_rows[s][v]['flags']),v)):
                row=all_rows[s][v];d=folder/f'{v:04d}';h=row['mask_sha256']
                if d.exists():check_receipt(d,s,v,h,ch);continue
                stem=f'{s}_{v:04d}';p=src/'masks'/f'{stem}.png';require(sha(p)==h,'Candidate mask changed')
                masks=[(row['method'],fg.load_mask(p))]
                for name,meta in sorted(row['alternatives'].items()):
                    p=src/'alternatives'/f'{stem}_{name}.png';require(sha(p)==meta['sha256'],'Alternative changed');masks.append((name,fg.load_mask(p)))
                p=sp.audit.checked_path(rgb[(s,v)],receipts);im=cv2.imdecode(np.fromfile(str(p),np.uint8),cv2.IMREAD_COLOR);require(im is not None and im.shape==(1952,2368,3),'RGB changed')
                im=cv2.resize(im,(W,H),interpolation=cv2.INTER_AREA)
                decision=review(im,masks,s,v,row['flags'])
                if decision is None:return
                r=save_review(d,s,v,h,ch,decision);print(f"SAVED {s}/{v:04d}: {r['status']}",flush=True)
    finally:
        cv2.destroyAllWindows();report()

if __name__=='__main__':main()
