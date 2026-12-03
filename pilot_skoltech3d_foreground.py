"""RGB-only GrabCut pilot on 12 views, with human approval.
Run beside pilot_skoltech3d_sparse.py. No scanner data or uCO3D writes.
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np

SCENES = ("white_box", "vintage_camera", "crane_toy", "steel_grater")
VIEWS = (0, 35, 65)
W, H = 1184, 976
DW, DH = 888, 732
RADIUS = 5

def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def grab(image, box):
    x,y,w,h = map(int,box)
    require(x>=0 and y>=0 and w>=4 and h>=4 and x+w<=image.shape[1] and y+h<=image.shape[0], "Invalid ROI")
    require(w*h < image.shape[0]*image.shape[1], "ROI must leave known background")
    labels=np.zeros(image.shape[:2],np.uint8)
    cv2.setRNGSeed(42)
    cv2.grabCut(image,labels,(x,y,w,h),np.zeros((1,65),np.float64),
                np.zeros((1,65),np.float64),5,cv2.GC_INIT_WITH_RECT)
    return ((labels==cv2.GC_FGD)|(labels==cv2.GC_PR_FGD)).astype(np.uint8)

def dilate(mask):
    return cv2.dilate(mask,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*RADIUS+1,2*RADIUS+1)))

def sample(mask,uv):
    uv=np.asarray(uv,dtype=np.float64).reshape(-1,2)
    valid=np.isfinite(uv).all(axis=1)
    xy=np.zeros(uv.shape,dtype=np.int64)
    xy[valid]=np.floor(uv[valid]+.5).astype(np.int64)
    x,y=xy.T
    valid &= (x>=0)&(x<mask.shape[1])&(y>=0)&(y<mask.shape[0])
    ok=np.zeros(len(uv),bool)
    ok[valid]=mask[y[valid],x[valid]]!=0
    return ok

def display_box(rect):
    x,y,w,h=rect
    x0=int(np.floor(x*W/DW)); y0=int(np.floor(y*H/DH))
    x1=min(W,int(np.ceil((x+w)*W/DW))); y1=min(H,int(np.ceil((y+h)*H/DH)))
    return x0,y0,x1-x0,y1-y0

def overlay(image,mask,uv):
    a=image.copy()
    inside=mask.astype(bool)
    a[inside]=(a[inside].astype(np.float32)*.65+np.array([0,180,0])*.35).astype(np.uint8)
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(a,contours,-1,(0,255,0),1)
    keep=sample(dilate(mask),uv)
    for point,ok in zip(uv,keep):
        if np.isfinite(point).all():
            cv2.circle(a,tuple(np.rint(point).astype(int)),2,(0,255,255) if ok else (0,0,255),-1)
    return a

def self_test():
    image=np.zeros((120,160,3),np.uint8)
    cv2.rectangle(image,(50,35),(100,80),(180,190,220),-1)
    m=grab(image,(40,25,75,65))
    require(m[50,70]==1 and m[0,0]==0,"GrabCut synthetic failure")
    require(sample(m,[[70,50],[0,0],[-2,5],[np.nan,0]]).tolist()==[True,False,False,False],"Mask sampling failure")
    require(np.all(dilate(m)>=m),"Dilation failure")
    require(display_box((0,0,DW,DH))==(0,0,W,H),"ROI coordinate transform failure")
    print("SELF TEST OK (GrabCut, mask sampling, dilation, ROI transform)",flush=True)

def save_png(path,mask):
    ok,b=cv2.imencode(".png",mask*255);require(ok,"PNG encode failed")
    b.tofile(str(path))

def load_mask(path):
    m=cv2.imdecode(np.fromfile(str(path),np.uint8),cv2.IMREAD_GRAYSCALE)
    require(m is not None and m.shape==(H,W) and np.isin(m,[0,255]).all(),"Invalid saved mask")
    return (m>0).astype(np.uint8)

def write_json(path,obj):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(path)

def select(image,uv,scene,v):
    name="Mechanical3D - draw ROI"
    show=cv2.resize(image,(DW,DH),interpolation=cv2.INTER_AREA)
    while True:
        print(f"{scene}/{v:04d}: draw box around ENTIRE object; ENTER confirms, C cancels.",flush=True)
        cv2.namedWindow(name,cv2.WINDOW_NORMAL)
        cv2.resizeWindow(name,DW,DH)
        rect=cv2.selectROI(name,show,showCrosshair=True,fromCenter=False)
        cv2.destroyWindow(name)
        if min(rect[2:])<=0:
            return None
        box=display_box(rect)
        try:
            mask=grab(image,box)
        except (cv2.error,RuntimeError) as exc:
            print("GrabCut failed; redraw ROI:",exc,flush=True)
            continue
        if not mask.any():
            print("Empty mask; redraw ROI.",flush=True);continue
        review=cv2.resize(overlay(image,mask,uv),(DW,DH),interpolation=cv2.INTER_AREA)
        title="Review: A accept / R redraw / S mark review / Q quit"
        cv2.imshow(title,review)
        print("A accept mask; R redraw; S mark this view unresolved; Q quit.",flush=True)
        while True:
            key=cv2.waitKey(0)&0xff
            if key in (ord("a"),ord("r"),ord("s"),ord("q"),27):break
        cv2.destroyWindow(title)
        if key==ord("a"):return mask,box,"accepted"
        if key==ord("s"):return mask,box,"review_required"
        if key in (ord("q"),27):return None

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--pilot",action="store_true");g.add_argument("--self-test",action="store_true")
    args=ap.parse_args()
    self_test()
    if args.self_test:return
    import pilot_skoltech3d_sparse as sparse
    require((sparse.W,sparse.H)==(W,H),"Sparse resolution changed")
    rgb,receipts,audit_hash=sparse.provenance()
    source=sparse.OUT; out=sparse.PRE/"foreground_pilot_v1"
    prev=sparse.load(source/"report.json")
    require(prev["status"]=="complete_sparse_pilot" and prev["pairwise_points"]==13140
            and prev["reference_media_read"] is False,"Sparse pilot mismatch")
    require(all(sparse.sha(source/n)==h for n,h in prev["output_sha256"].items()),"Sparse output hash mismatch")
    prevcfg=sparse.load(source/"config.json")
    require(prevcfg["audit_report_sha256"]==audit_hash and prevcfg["working_size"]==[W,H],"Sparse provenance mismatch")
    config=dict(sparse_report_sha256=sparse.sha(source/"report.json"),camera_audit_sha256=audit_hash,
                runner_sha256=sparse.sha(Path(__file__)),scenes=list(SCENES),views=list(VIEWS),
                working_size=[W,H],dilation_radius_px=RADIUS,method="manual RGB rectangle + GrabCut, human approval",
                reference_media_read=False)
    out.mkdir(parents=True,exist_ok=True)
    cfg=out/"config.json"
    if cfg.exists():require(sparse.load(cfg)==config,"Pilot config changed; preserve previous run")
    else:write_json(cfg,config)
    (out/"masks").mkdir(exist_ok=True)
    rows=[];sheets=[]
    for scene in SCENES:
        with np.load(source/f"{scene}.npz",allow_pickle=False) as z:
            ids=z["view_ids"]; pixels=z["pixels_working"]
        require(ids.ndim==2 and ids.shape[1]==2 and pixels.shape==(len(ids),2,2),"Bad sparse arrays")
        tiles=[]
        for v in VIEWS:
            p=sparse.audit.checked_path(rgb[(scene,v)],receipts)
            image=cv2.imdecode(np.fromfile(str(p),np.uint8),cv2.IMREAD_COLOR)
            require(image is not None and image.shape==(1952,2368,3),"RGB shape changed")
            image=cv2.resize(image,(W,H),interpolation=cv2.INTER_AREA)
            uv=np.concatenate([pixels[ids[:,k]==v,k,:] for k in (0,1)],axis=0)
            stem=f"{scene}_{v:04d}"; mp=out/"masks"/(stem+".png"); rp=out/"masks"/(stem+".json")
            if rp.exists():
                saved=sparse.load(rp)
                require(saved["mask_sha256"]==sparse.sha(mp),"Mask changed")
                mask=load_mask(mp);box=saved["box"];status=saved["status"]
            else:
                require(not mp.exists(),"Uncheckpointed mask exists; preserve for review")
                result=select(image,uv,scene,v)
                if result is None:
                    cv2.destroyAllWindows()
                    print("Pilot interrupted. Rerun same command to resume approved views.",flush=True)
                    return
                mask,box,status=result
                save_png(mp,mask)
            keep=sample(mask,uv); relaxed=sample(dilate(mask),uv)
            row=dict(scene=scene,view=v,status=status,box=list(box),mask_sha256=sparse.sha(mp),
                     mask_fraction=float(mask.mean()),observations=len(uv),
                     in_mask=int(keep.sum()),in_dilated_mask=int(relaxed.sum()))
            if rp.exists():require(saved==row,"Saved observation statistics changed")
            else:write_json(rp,row)
            rows.append(row);print(json.dumps(row),flush=True)
            tile=cv2.resize(overlay(image,mask,uv),(296,244),interpolation=cv2.INTER_AREA)
            cv2.putText(tile,f"{scene}/{v:04d} {status}",(3,235),cv2.FONT_HERSHEY_SIMPLEX,.40,(255,255,255),1,cv2.LINE_AA)
            tiles.append(tile)
        sheets.append(np.hstack(tiles))
    cv2.destroyAllWindows()
    ok,buf=cv2.imencode(".jpg",np.vstack(sheets),[cv2.IMWRITE_JPEG_QUALITY,93]);require(ok,"Preview encode failure")
    buf.tofile(str(out/"preview.jpg"))
    accepted=sum(r["status"]=="accepted" for r in rows)
    report=dict(status="foreground_pilot_complete" if accepted==12 else "foreground_pilot_review_required",
                views_processed=len(rows),accepted_masks=accepted,review_required=12-accepted,
                observations=sum(r["observations"] for r in rows),
                in_mask=sum(r["in_mask"] for r in rows),
                in_dilated_mask=sum(r["in_dilated_mask"] for r in rows),
                reference_media_read=False,points_3d_filtered=False,depth_ranges_generated=False,
                rows=rows,preview_sha256=sparse.sha(out/"preview.jpg"),
                caveats="Manual RGB ROIs and GrabCut pilot only. Observation counts include duplicates and unresolved views; not unique 3D points. Dilated mask is diagnostic, not validated silhouette. No scanner data used.")
    write_json(out/"report.json",report)
    print(json.dumps({k:v for k,v in report.items() if k!="rows"},indent=2));print("REPORT:",out/"report.json")

if __name__=="__main__":main()
