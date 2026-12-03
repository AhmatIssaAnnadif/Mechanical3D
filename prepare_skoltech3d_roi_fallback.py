"""RGB-only conservative ROI fallback for six failed scenes and black_dewar.
--prepare: generate four 25-view contact sheets per scene; no new masks.
--review: review the proposed scene crop (A each page), or F for full frame.
--self-test: synthetic tests. Original data and all prior masks are read-only.
"""
import argparse
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
import cv2
import numpy as np

W, H = 1184, 976
FULL = [0, 0, W, H]
SCENES = ['yellow_bike_wheel', 'red_telescope', 'crane_toy', 'colanders',
          'orange_mini_vacuum', 'yellow_coffee_mill', 'black_dewar']
A_SHA = '343d00b2f1cef124158a72234fc36ab09542b6c87fb43470b015c79a8b074ebf'
V1_SHA = '9558119554701528cc4abf2a39f63bd105b5ebd5e6bf21a768cef0d810f1de6f'
F_SHA = '3a8eb986d88be0f8b926ed6c3aa956c5b69d6e9c0e962ccc5ef3996e5acbe9e2'
ANN_SHA = 'ace8eb3e9db346ce984c98c8ba77a35d5435b7aef68b804ef2d9a65df9bf9730'
G_SHA = '9099c13f671b863ffb7b6dccb79c813ff7341af5afb2ef2ee01316a63575ebbf'
MARGIN, MIN_PAD = .30, 96

def require(ok, message):
    if not ok: raise RuntimeError(message)

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def load(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))

def atomic_bytes(p, data):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.roi_', dir=p.parent)
    try:
        with os.fdopen(fd,'wb') as f:
            f.write(data); f.flush(); os.fsync(f.fileno())
        for attempt in range(12):
            try:
                os.replace(tmp,p); break
            except PermissionError as e:
                if getattr(e,'winerror',None) not in (5,32,33) or attempt==11: raise
                time.sleep(min(.25*2**attempt,3))
    finally:
        if os.path.exists(tmp): os.unlink(tmp)

def write(p, obj):
    atomic_bytes(p,(json.dumps(obj,indent=2,ensure_ascii=True)+'\n').encode())

def valid_box(b):
    return len(b)==4 and all(isinstance(i,(int,np.integer)) for i in b) and b[0]>=0 and b[1]>=0 and b[2]>0 and b[3]>0 and b[0]+b[2]<=W and b[1]+b[3]<=H

def contains(outer, inner):
    x,y,w,h=outer; a,b,c,d=inner
    return x<=a and y<=b and x+w>=a+c and y+h>=b+d

def envelope(boxes):
    require(len(boxes)>=6 and all(valid_box(b) for b in boxes),'Invalid anchor boxes')
    x=min(b[0] for b in boxes); y=min(b[1] for b in boxes)
    X=max(b[0]+b[2] for b in boxes); Y=max(b[1]+b[3] for b in boxes)
    dx=max(MIN_PAD,int(np.ceil((X-x)*MARGIN)));dy=max(MIN_PAD,int(np.ceil((Y-y)*MARGIN)))
    x,y,X,Y=max(0,x-dx),max(0,y-dy),min(W,X+dx),min(H,Y+dy)
    out=[x,y,X-x,Y-y]
    require(valid_box(out) and all(contains(out,b) for b in boxes),'ROI does not contain all anchors')
    return out

def tile(im, box, view, manual):
    require(im.shape==(H,W,3),'Working image size')
    tw,th=200,165
    a=cv2.resize(im,(tw,th),interpolation=cv2.INTER_AREA)
    x,y,w,h=box
    lo=(int(np.floor(x*tw/W)),int(np.floor(y*th/H)))
    hi=(min(tw-1,int(np.ceil((x+w)*tw/W))-1),min(th-1,int(np.ceil((y+h)*th/H))-1))
    cv2.rectangle(a,lo,hi,(0,230,255),1)
    bar=np.zeros((20,tw,3),np.uint8)
    cv2.putText(bar,f'{view:04d}'+(' manual' if manual else ''),(4,14),cv2.FONT_HERSHEY_SIMPLEX,.43,(255,255,255),1,cv2.LINE_AA)
    return np.vstack([a,bar])

def make_sheet(tiles):
    require(len(tiles)==25,'Expected 25 views')
    return np.vstack([np.hstack(tiles[i:i+5]) for i in range(0,25,5)])

def self_test():
    boxes=[[400,400,200,200]]*5+[[350,380,230,240]]
    b=envelope(boxes)
    require(b==[254,284,442,432],'Envelope padding test')
    require(envelope([[0,0,W,H]]*6)==FULL,'Border clipping test')
    require(all(contains(b,x) for x in boxes),'Anchor containment test')
    im=np.zeros((H,W,3),np.uint8)
    require(make_sheet([tile(im,b,i,False) for i in range(25)]).shape==(925,1000,3),'Sheet dimensions')
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'report.json';write(p,{'test':1});require(load(p)=={'test':1},'Write test');write(p,{'test':2});require(load(p)=={'test':2},'Replace test')
    print('ROI SELF TEST OK (union, padding, border clipping, contact sheets, file writes)',flush=True)

def context():
    import review_skoltech3d_foreground as rv
    import review_skoltech3d_anchors as ar
    pre=rv.PRE; a=ar.OUT; v1=pre/'foreground_anchor_propagation_v1'; f=pre/'foreground_fresh_holdout_v1'; g=pre/'foreground_v2_candidates_v1'; diag=pre/'foreground_combined_diagnostic_v1'
    ac,ap,c1,r1,fc,fr,ann,gc,gr,dr=[load(p) for p in [a/'config.json',a/'report.json',v1/'config.json',v1/'report.json',f/'config.json',f/'report.json',f/'annotation_report.json',g/'config.json',g/'report.json',diag/'report.json']]
    for folder,expected,report in [(a,A_SHA,ap),(v1,V1_SHA,r1),(f,F_SHA,fr),(g,G_SHA,gr)]:
        require(sha(folder/'config.json')==expected==report['config_sha256'],'Changed source config: '+str(folder))
    require(sha(f/'annotation_report.json')==ANN_SHA==fr['annotation_report_sha256'],'Fresh annotations changed')
    require(sha(a/'report.json')==c1['anchor_report_sha256']==fc['anchor_report_sha256'],'Anchor report changed')
    require(sha(v1/'report.json')==fc['v1_report_sha256'] and sha(f/'report.json')==gc['fresh_report_sha256'],'Previous report changed')
    require(ap['status']=='anchor_review_complete' and ap['mask_accepted']==114 and ann['accepted']==28 and fr['valid_comparisons']==28 and fr['scenes_gate_passed']==13,'Review status mismatch')
    require(gr['status']=='v2_candidate_generation_complete' and gr['new_candidates']==644 and gr['no_candidate']==0 and dr['status']=='combined_candidate_diagnostic_complete' and dr['unique_candidates']==1196 and dr['flagged']==545,'Candidate status mismatch')
    require(all(r['reference_media_read'] is False for r in [ac,ap,c1,r1,fc,fr,ann,gc,gr,dr]),'Reference policy mismatch')
    require(all(sha(rv.ROOT/n)==h for n,h in ac['source_sha256'].items()),'Anchor source changed')
    require(sha(rv.hy.OUT/'report.json')==ac['hybrid_report_sha256'] and sha(rv.hy.OUT/'config.json')==ac['hybrid_config_sha256'],'Hybrid source changed')
    rv.hy.verify_hashes(rv.hy.OUT,rv.load(rv.hy.OUT/'report.json'))
    require(sha(ar.FROZEN/'manifest.json')==ac['sprinkler_manifest_sha256'],'Frozen sprinkler changed')
    rgb,receipts,audit_hash=rv.sp.provenance()
    require(audit_hash==ac['camera_audit_sha256']==fc['camera_audit_sha256']==gc['camera_audit_sha256'],'Camera audit mismatch')
    require([W,H]==ac['working_size']==fc['working_size'] and (W,H)==(rv.W,rv.H),'Working resolution mismatch')
    def relative(p): return p.resolve().relative_to(rv.ROOT.resolve()).as_posix()
    plan={}
    for s in SCENES:
        hy={r['view']:r for r in load(rv.hy.OUT/'scenes'/s/'frames.json')}
        manual={}
        for v in ac['plan'][s]['views']:
            d=a/'scenes'/s/f'{v:04d}'
            rec=rv.check_receipt(d,s,v,hy[v]['mask_sha256'],A_SHA)
            h=c1['anchor_hashes'][s][str(v)]
            require(rec['status']=='mask_accepted' and rec['mask_sha256']==h['mask'] and sha(d/'receipt.json')==h['receipt'],'Anchor changed')
            manual[str(v)]=dict(origin='manual_anchor',box=rec['object_box'],mask_path=relative(d/'mask.png'),mask_sha256=h['mask'],receipt_sha256=h['receipt'])
        require(len(manual)==6,'Anchor count mismatch')
        if s in fc['plan']:
            for v in fc['plan'][s]['views']:
                d=f/'annotations'/s/f'{v:04d}'
                # RGB checked against acquisition SHA before verifying annotation.
                path=rv.sp.audit.checked_path(rgb[(s,v)],receipts)
                rec=rv.check_receipt(d,s,v,sha(path),F_SHA)
                prev=next(r for r in ann['rows'] if r['scene']==s and r['view']==v)
                rr=next(r for r in next(x for x in fr['scenes'] if x['scene']==s)['rows'] if r['view']==v)
                require(rec==prev and rec['status']=='mask_accepted' and sha(d/'receipt.json')==rr['annotation_receipt_sha256'],'Fresh annotation changed')
                manual[str(v)]=dict(origin='fresh_manual_annotation',box=rec['object_box'],mask_path=relative(d/'mask.png'),mask_sha256=rec['mask_sha256'],receipt_sha256=sha(d/'receipt.json'))
        plan[s]=dict(proposed_roi=envelope([r['box'] for r in manual.values()]),manual=manual)
    require(sum(len(p['manual']) for p in plan.values())==46,'Expected 46 reviewed masks')
    files=[a/'config.json',a/'report.json',v1/'config.json',v1/'report.json',f/'config.json',f/'report.json',f/'annotation_report.json',g/'config.json',g/'report.json',diag/'report.json',ar.FROZEN/'manifest.json']
    cfg=dict(runner_sha256=sha(__file__),source_sha256={relative(p):sha(p) for p in files},camera_audit_sha256=audit_hash,working_size=[W,H],scenes=SCENES,plan=plan,margin_per_side=MARGIN,min_margin_px=MIN_PAD,opencv=cv2.__version__,numpy=np.__version__,reference_media_read=False)
    out=pre/'foreground_roi_fallback_v1';out.mkdir(exist_ok=True)
    cp=out/'config.json'
    if cp.exists():require(load(cp)==cfg,'ROI configuration changed; preserve existing run')
    else:write(cp,cfg)
    return rv,rgb,receipts,out,cfg,sha(cp)

def prepare(ctx):
    rv,rgb,receipts,out,cfg,ch=ctx
    summaries=[]
    for s in SCENES:
        p=cfg['plan'][s]; b=p['proposed_roi'];folder=out/'sheets'/s;folder.mkdir(parents=True,exist_ok=True)
        pages=[]
        for page in range(4):
            views=list(range(25*page,25*(page+1)));jpg=folder/f'page_{page+1}.jpg';meta=jpg.with_suffix('.json')
            ident=dict(scene=s,views=views,roi=b,config_sha256=ch)
            if meta.exists():
                r=load(meta);require(all(r[k]==x for k,x in ident.items()) and sha(jpg)==r['sha256'],'Sheet checkpoint changed')
            else:
                tiles=[]
                for v in views:
                    src=rv.sp.audit.checked_path(rgb[(s,v)],receipts)
                    im=cv2.imdecode(np.fromfile(str(src),np.uint8),cv2.IMREAD_COLOR)
                    require(im is not None and im.shape==(1952,2368,3),'RGB decode failed')
                    tiles.append(tile(cv2.resize(im,(W,H),interpolation=cv2.INTER_AREA),b,v,str(v) in p['manual']))
                ok,buf=cv2.imencode('.jpg',make_sheet(tiles),[cv2.IMWRITE_JPEG_QUALITY,95]);require(ok,'JPEG encoding failed')
                atomic_bytes(jpg,buf.tobytes());r=dict(**ident,sha256=sha(jpg));write(meta,r)
            pages.append(r)
        summary=dict(scene=s,views=100,manual_masks=len(p['manual']),proposed_roi=b,roi_fraction=b[2]*b[3]/(W*H),pages=pages)
        summaries.append(summary);print(json.dumps({k:v for k,v in summary.items() if k!='pages'}),flush=True)
    rep=dict(status='roi_fallback_prepared',config_sha256=ch,scenes_processed=7,views_prepared=700,manual_masks_preserved=46,new_masks=0,sheets=28,reference_media_read=False,scenes=summaries)
    write(out/'preparation_report.json',rep);print(json.dumps({k:v for k,v in rep.items() if k!='scenes'},indent=2));print('REPORT:',out/'preparation_report.json')

def review(ctx):
    rv,rgb,receipts,out,cfg,ch=ctx
    rep=load(out/'preparation_report.json');require(rep['status']=='roi_fallback_prepared' and rep['config_sha256']==ch and rep['views_prepared']==700,'Preparation required')
    require([r['scene'] for r in rep['scenes']]==SCENES,'Scene list changed')
    ph=sha(out/'preparation_report.json'); decisions=out/'decisions';decisions.mkdir(exist_ok=True)
    title='ROI review: A page OK | F full frame for scene | Q pause'
    summaries=[]
    try:
        for srow in rep['scenes']:
            s=srow['scene']; p=cfg['plan'][s]; b=p['proposed_roi'];d=decisions/f'{s}.json';identity=dict(scene=s,config_sha256=ch,preparation_sha256=ph)
            require(srow['proposed_roi']==b and len(srow['pages'])==4,'Page plan changed')
            for i,r in enumerate(srow['pages']):
                jpg=out/'sheets'/s/f'page_{i+1}.jpg';require(r['views']==list(range(i*25,(i+1)*25)) and r['roi']==b and sha(jpg)==r['sha256'],'Sheet changed')
            if d.exists():
                rec=load(d);require(all(rec[k]==v for k,v in identity.items()) and rec['decision'] in ('roi_visual_review','full_frame_fallback') and rec['roi']==(b if rec['decision']=='roi_visual_review' else FULL),'Decision mismatch')
            else:
                decision='roi_visual_review'
                for i in range(4):
                    jpg=out/'sheets'/s/f'page_{i+1}.jpg';im=cv2.imdecode(np.fromfile(str(jpg),np.uint8),cv2.IMREAD_COLOR);require(im is not None,'Sheet decode')
                    print(f'REVIEW {s} page {i+1}/4: A all objects inside yellow rectangle; F uncertain/full frame; Q pause',flush=True)
                    cv2.namedWindow(title,cv2.WINDOW_NORMAL);cv2.resizeWindow(title,1000,820);cv2.imshow(title,im)
                    while True:
                        k=cv2.waitKey(100)&255
                        if k in (ord('q'),27) or cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)<1:return
                        if k in (ord('a'),ord('f')):break
                    if k==ord('f'):decision='full_frame_fallback';break
                rec=dict(**identity,decision=decision,roi=b if decision=='roi_visual_review' else FULL);write(d,rec)
            summaries.append(rec);print('SAVED',s,rec['decision'],rec['roi'],flush=True)
    finally:cv2.destroyAllWindows()
    require(len(summaries)==7,'Incomplete review')
    rows=[]
    for r in summaries:
        s=r['scene'];b=r['roi'];p=cfg['plan'][s]
        for v in range(100):
            rows.append(dict(scene=s,view=v,crop_box_half=b,crop_box_native=[2*x for x in b],crop_origin=r['decision'],foreground_mode='roi_only',mask_for_geometry=None,manual_mask_archive=p['manual'].get(str(v)),strict_silhouette_constraint=False,reference_media_read=False))
    require(len(rows)==700 and len({(r['scene'],r['view']) for r in rows})==700,'Manifest coverage mismatch')
    m=out/'manifest.json';write(m,dict(config_sha256=ch,preparation_sha256=ph,working_size=[W,H],native_size=[2368,1952],rows=rows))
    report=dict(status='roi_fallback_review_complete',scenes_reviewed=7,views_ready=700,roi_visual_review_scenes=sum(r['decision']=='roi_visual_review' for r in summaries),full_frame_fallback_scenes=sum(r['decision']=='full_frame_fallback' for r in summaries),manual_masks_preserved=46,strict_silhouette_constraints=0,reference_media_read=False,manifest_sha256=sha(m),config_sha256=ch,scenes=summaries,caveats='Contact sheet review only; no exact silhouettes. Full RGB retained. ROI not a depth or visibility label. Official camera poses may be scanner-refined.')
    write(out/'report.json',report);print(json.dumps(report,indent=2));print('REPORT:',out/'report.json')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);g=ap.add_mutually_exclusive_group(required=True);g.add_argument('--prepare',action='store_true');g.add_argument('--review',action='store_true');g.add_argument('--self-test',action='store_true');a=ap.parse_args();self_test()
    if not a.self_test:
        ctx=context()
        if a.prepare:prepare(ctx)
        else:review(ctx)
