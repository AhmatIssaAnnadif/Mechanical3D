"""Review conservative crops and freeze 2000 RGB preprocessing records.
No reference media, no segmentation recomputation, no edits to earlier outputs.
Run --prepare then --review; --verify rechecks the completed release.
"""
import argparse
import json
from collections import Counter
from pathlib import Path
import tempfile
import cv2
import numpy as np
from PIL import Image

W,H=1184,976
FULL=[0,0,W,H]
ROI_SHA='2acf68644fa5ab0d11eee33e08c99d5170bbec769fc52bb5224a15dd5722beaf'
ROI_CFG='284c1c03496d5bbe25bf4f8c9e894e6358ed7094450c561e6b72d64089603401'
SPR_SHA='382b6ce6569e1a4c2261f34ed40d56212b466c74dc46f22ab1d84d533bc917be'
MARGIN=.30
MIN_PAD=96

def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def padded(b):
    x,y,w,h=map(int,b)
    require(x>=0 and y>=0 and w>0 and h>0 and x+w<=W and y+h<=H,'Invalid mask box')
    dx=max(MIN_PAD,int(np.ceil(MARGIN*w)));dy=max(MIN_PAD,int(np.ceil(MARGIN*h)))
    a,b=max(0,x-dx),max(0,y-dy);c,d=min(W,x+w+dx),min(H,y+h+dy)
    return [a,b,c-a,d-b]

def inspect(p):
    with Image.open(p) as im: a=np.asarray(im)
    require(a.shape==(H,W) and np.isin(a,[0,1,255]).all(),f'Non-binary or wrong size: {p}')
    m=(a!=0).astype(np.uint8)
    require(0<int(m.sum())<W*H,f'Empty/full mask: {p}')
    b=list(cv2.boundingRect(m))
    edges=[s for s,hit in [('top',m[0].any()),('bottom',m[-1].any()),('left',m[:,0].any()),('right',m[:,-1].any())] if hit]
    return b, float(m.mean()),edges

def self_test():
    require(padded([400,400,200,100])==[304,304,392,292],'Padding test')
    require(padded(FULL)==FULL,'Border clipping test')
    require(padded([0,H-10,30,10])==[0,H-106,126,106],'Edge test')
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'m.png';m=np.zeros((H,W),np.uint8);m[-20:,40:60]=255
        Image.fromarray(m).save(p);b,f,e=inspect(p)
        require(b==[40,H-20,20,20] and e==['bottom'] and abs(f-400/(W*H))<1e-12,'Mask test')
        m[0,0]=127;Image.fromarray(m).save(p)
        try:inspect(p)
        except RuntimeError:pass
        else:raise RuntimeError('Invalid mask accepted')
    print('GLOBAL FOREGROUND SELF TEST OK (padding, borders, binary masks)',flush=True)

def context():
    import prepare_skoltech3d_roi_fallback as fb
    import review_skoltech3d_anchors as ar
    import freeze_skoltech3d_sprinkler_foreground as spr
    # Reuse the exact previously validated input/provenance checks.
    rv,rgb,receipts,ro,rc,rh=fb.context()
    sha,load=fb.sha,fb.load
    pre=rv.PRE; root=rv.ROOT.resolve()
    require(rh==ROI_CFG,'ROI config changed')
    rp=load(ro/'report.json');rm=load(ro/'manifest.json')
    require(rp['status']=='roi_fallback_review_complete' and rp['views_ready']==700 and rp['scenes_reviewed']==7 and rp['roi_visual_review_scenes']==7 and rp['manual_masks_preserved']==46 and rp['config_sha256']==rh and rp['reference_media_read'] is False and rp['manifest_sha256']==sha(ro/'manifest.json')==ROI_SHA,'ROI release mismatch')
    require(rm['config_sha256']==rh and rm['working_size']==[W,H] and rm['native_size']==[2*W,2*H],'ROI manifest size mismatch')
    require(rm['preparation_sha256']==sha(ro/'preparation_report.json'),'ROI preparation changed')
    for d in rp['scenes']:
        require(d==load(ro/'decisions'/f"{d['scene']}.json") and d['roi']==rc['plan'][d['scene']]['proposed_roi'] and d['decision']=='roi_visual_review','ROI decision mismatch')
    # Validate sprinkler release against original source; never rewrite it.
    sf=ar.FROZEN; sm=load(sf/'manifest.json');sr=load(sf/'report.json'); rebuilt,_=spr.build()
    require(sm==rebuilt and sha(sf/'manifest.json')==SPR_SHA==sr['manifest_sha256'] and sr['status']=='frozen_rgb_foreground_scene' and sr['reference_media_read'] is False,'Sprinkler release changed')
    ac=load(ar.OUT/'config.json');c1=load(pre/'foreground_anchor_propagation_v1'/'config.json');r1=load(pre/'foreground_anchor_propagation_v1'/'report.json')
    fresh=pre/'foreground_fresh_holdout_v1';fc=load(fresh/'config.json');fr=load(fresh/'report.json');ann=load(fresh/'annotation_report.json')
    gen=pre/'foreground_v2_candidates_v1';gc=load(gen/'config.json');gr=load(gen/'report.json')
    v1=pre/'foreground_anchor_propagation_v1'
    passed1={r['scene']:r for r in r1['scenes'] if r['gate_passed']}
    passed2={r['scene']:r for r in gr['scenes']}
    freshrows={r['scene']:r for r in fr['scenes']}
    annrows={(r['scene'],r['view']):r for r in ann['rows']}
    fallback=set(fb.SCENES)
    scenes=['large_sprinkler']+[s for s in ac['scenes'] if s not in fallback]
    require(len(scenes)==13 and len(set(scenes)|fallback)==20,'Unexpected scene partition')
    def rel(p):return p.resolve().relative_to(root).as_posix()
    def checked_mask(p,h):
        require(sha(p)==h,f'Mask changed: {p}'); b,area,edges=inspect(p)
        return dict(path=rel(p),sha256=h,bbox_half=b,area_fraction=area,border_edges=edges)
    def mask_row(s,v,p,h,origin,flags,review):
        m=checked_mask(p,h)
        return dict(scene=s,view=v,foreground_mode='approximate_mask',mask=m,mask_origin=origin,mask_review_status=review,flags=flags,crop_box_half=padded(m['bbox_half']),crop_origin='padded_mask_bbox_pending_visual_review',manual_mask_archive=None,strict_silhouette_constraint=False,reference_media_read=False)
    rows=[]
    for r in sm['entries']:
        rows.append(mask_row('large_sprinkler',r['view'],root/r['path'],r['sha256'],r['origin'],['image_border_contact'] if r['border_contact'] else [],r['review_status']))
    for s in scenes[1:]:
        method='v1' if s in passed1 else 'v2'
        require(freshrows[s]['gate_passed'] and freshrows[s]['method']==method,'Fresh gate mismatch')
        source=v1 if method=='v1' else gen
        candidates=passed1[s]['new'] if method=='v1' else passed2[s]['rows']
        candidates={r['view']:r for r in candidates}
        a=ac['plan'][s]['views'];h=fc['plan'][s]['views']
        hy={r['view']:r for r in load(rv.hy.OUT/'scenes'/s/'frames.json')}
        require(len(a)==6 and len(h)==2 and not set(a)&set(h),'Bad manual plan')
        require(set(candidates)==set(range(100))-set(a)-(set(h) if method=='v2' else set()),'Candidate plan mismatch')
        for v in range(100):
            if v in a:
                d=ar.OUT/'scenes'/s/f'{v:04d}';r=rv.check_receipt(d,s,v,hy[v]['mask_sha256'],fb.A_SHA);prior=c1['anchor_hashes'][s][str(v)]
                require(r['status']=='mask_accepted' and r['mask_sha256']==prior['mask'] and sha(d/'receipt.json')==prior['receipt'],'Anchor changed')
                rows.append(mask_row(s,v,d/'mask.png',r['mask_sha256'],'manual_anchor',[],'human_interactive'))
            elif v in h:
                d=fresh/'annotations'/s/f'{v:04d}';p=rv.sp.audit.checked_path(rgb[(s,v)],receipts);r=rv.check_receipt(d,s,v,sha(p),fb.F_SHA)
                pred=next(x for x in freshrows[s]['rows'] if x['view']==v)
                require(r==annrows[(s,v)] and r['status']=='mask_accepted' and sha(d/'receipt.json')==pred['annotation_receipt_sha256'],'Fresh annotation changed')
                rows.append(mask_row(s,v,d/'mask.png',r['mask_sha256'],'fresh_manual_annotation',[],'human_interactive'))
            else:
                r=candidates[v];d=source/'scenes'/s/'new_candidates'/f'{v:04d}'
                require(r==load(d/'receipt.json') and r['scene']==s and r['config_sha256']==(fb.V1_SHA if method=='v1' else fb.G_SHA) and r['mask_sha256'] is not None and sha(d/'preview.jpg')==r['preview_sha256'],'Candidate receipt changed')
                rows.append(mask_row(s,v,d/'mask.png',r['mask_sha256'],method+'_candidate',r['flags'],'automatic_candidate_not_pixel_validated'))
        print('VERIFIED',s,100,flush=True)
    for r in rm['rows']:
        s,v=r['scene'],r['view'];b=r['crop_box_half'];archive=r['manual_mask_archive']
        require(s in fallback and fb.valid_box(b) and b==rc['plan'][s]['proposed_roi'] and r['crop_box_native']==[2*x for x in b] and r['foreground_mode']=='roi_only' and r['mask_for_geometry'] is None and not r['strict_silhouette_constraint'],'ROI row mismatch')
        require(archive==rc['plan'][s]['manual'].get(str(v)),'ROI archive mismatch')
        if archive:
            m=checked_mask(root/archive['mask_path'],archive['mask_sha256']);require(m['bbox_half']==archive['box'] and fb.contains(b,archive['box']),'Archived mask mismatch')
        rows.append(dict(scene=s,view=v,foreground_mode='roi_only',mask=None,mask_origin=None,mask_review_status='not_applicable',flags=[],crop_box_half=b,crop_origin=r['crop_origin'],manual_mask_archive=archive,strict_silhouette_constraint=False,reference_media_read=False))
    require(len(rows)==2000 and {(r['scene'],r['view']) for r in rows}=={(s,v) for s in set(scenes)|fallback for v in range(100)},'Coverage mismatch')
    require(Counter(r['foreground_mode'] for r in rows)=={'approximate_mask':1300,'roi_only':700},'Mode count mismatch')
    require(sum(r['mask_origin'] in ('v1_candidate','v2_candidate') for r in rows)==1104,'Candidate count mismatch')
    require(sum(r['manual_mask_archive'] is not None for r in rows)==46,'Archive count mismatch')
    rows.sort(key=lambda r:(r['scene'],r['view']))
    out=pre/'foreground_global_release_v1';out.mkdir(exist_ok=True)
    files=[ro/'config.json',ro/'report.json',ro/'manifest.json',sf/'manifest.json',sf/'report.json',ar.OUT/'config.json',ar.OUT/'report.json',v1/'config.json',v1/'report.json',fresh/'config.json',fresh/'report.json',fresh/'annotation_report.json',gen/'config.json',gen/'report.json']
    cfg=dict(runner_sha256=sha(__file__),source_sha256={rel(p):sha(p) for p in files},camera_audit_sha256=rc['camera_audit_sha256'],working_size=[W,H],native_size=[2*W,2*H],review_scenes=scenes,margin_per_side=MARGIN,min_pad=MIN_PAD,reference_media_read=False,opencv=cv2.__version__,numpy=np.__version__)
    cp=out/'config.json'
    if cp.exists():require(load(cp)==cfg,'Release configuration changed')
    else:fb.write(cp,cfg)
    return fb,rv,rgb,receipts,out,cfg,sha(cp),rows

def prepare(ctx):
    fb,rv,rgb,receipts,out,cfg,ch,rows=ctx
    for s in cfg['review_scenes']:
        rr=[r for r in rows if r['scene']==s];folder=out/'sheets'/s;folder.mkdir(parents=True,exist_ok=True)
        for page in range(4):
            batch=rr[page*25:(page+1)*25];p=folder/f'page_{page+1}.jpg';meta=p.with_suffix('.json')
            ident=dict(scene=s,views=[r['view'] for r in batch],boxes=[r['crop_box_half'] for r in batch],config_sha256=ch)
            if meta.exists():
                m=fb.load(meta);require(all(m[k]==v for k,v in ident.items()) and fb.sha(p)==m['sha256'],'Sheet changed');continue
            tiles=[]
            for r in batch:
                v=r['view'];src=rv.sp.audit.checked_path(rgb[(s,v)],receipts)
                im=cv2.imdecode(np.fromfile(str(src),np.uint8),cv2.IMREAD_COLOR);require(im is not None and im.shape==(2*H,2*W,3),'RGB decode failed')
                tiles.append(fb.tile(cv2.resize(im,(W,H),interpolation=cv2.INTER_AREA),r['crop_box_half'],v,r['mask_review_status']=='human_interactive'))
            ok,buf=cv2.imencode('.jpg',fb.make_sheet(tiles),[cv2.IMWRITE_JPEG_QUALITY,95]);require(ok,'Sheet encoding failed');fb.atomic_bytes(p,buf.tobytes());fb.write(meta,dict(**ident,sha256=fb.sha(p)))
        print('PREPARED',s,100,flush=True)
    print('PREPARED 52 pages / 1300 views. Run --review.',flush=True)

def finish(ctx,interactive):
    fb,rv,rgb,receipts,out,cfg,ch,rows=ctx
    title='Final crop review: A all inside | F full frame scene | Q pause'
    decisions=[]
    try:
        for s in cfg['review_scenes']:
            rr=[r for r in rows if r['scene']==s];folder=out/'sheets'/s;ds=out/'decisions'/s;ds.mkdir(parents=True,exist_ok=True)
            full=False
            for page in range(4):
                batch=rr[page*25:(page+1)*25];p=folder/f'page_{page+1}.jpg';m=fb.load(p.with_suffix('.json'))
                require(m['scene']==s and m['views']==[r['view'] for r in batch] and m['boxes']==[r['crop_box_half'] for r in batch] and m['config_sha256']==ch and fb.sha(p)==m['sha256'],'Sheet identity mismatch')
                d=ds/f'page_{page+1}.json';ident=dict(scene=s,page=page+1,config_sha256=ch,sheet_sha256=m['sha256'])
                if d.exists():
                    rec=fb.load(d);require(all(rec[k]==v for k,v in ident.items()) and rec['decision'] in ('roi_visual_review','full_frame_fallback'),'Decision changed')
                else:
                    require(interactive,'Review incomplete; run --review')
                    im=cv2.imdecode(np.fromfile(str(p),np.uint8),cv2.IMREAD_COLOR);require(im is not None,'Preview decode failed')
                    cv2.namedWindow(title,cv2.WINDOW_NORMAL);cv2.resizeWindow(title,1000,820);cv2.imshow(title,im)
                    print(f'REVIEW {s} page {page+1}/4: A all objects inside; F full frame; Q pause',flush=True)
                    while True:
                        k=cv2.waitKey(100)&255
                        if k in (ord('q'),27) or cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)<1:return
                        if k in (ord('a'),ord('f')):break
                    rec=dict(**ident,decision='roi_visual_review' if k==ord('a') else 'full_frame_fallback');fb.write(d,rec)
                decisions.append(dict(rec,receipt_sha256=fb.sha(d)))
                if rec['decision']=='full_frame_fallback':full=True;break
            for r in rr:
                if full:r['crop_box_half']=FULL.copy()
                r['crop_origin']='full_frame_fallback' if full else 'roi_visual_review'
            print('REVIEWED',s,'full_frame' if full else 'padded_roi',flush=True)
    finally:
        if interactive:cv2.destroyAllWindows()
    for r in rows:
        require(fb.valid_box(r['crop_box_half']),'Invalid final crop')
        r['crop_box_native']=[2*x for x in r['crop_box_half']]
        r['mask_use']='advisory_only' if r['mask'] else 'none'
        r['rgb_zeroing_allowed']=False
        r['truncation_status']='undetermined'
    manifest=dict(config_sha256=ch,working_size=[W,H],native_size=[2*W,2*H],reference_media_read=False,rows=rows,decisions=decisions)
    mp=out/'manifest.json'
    if mp.exists():require(fb.load(mp)==manifest,'Frozen global manifest mismatch')
    else:
        require(interactive,'No release; run --review');fb.write(mp,manifest)
    report=dict(status='frozen_skoltech3d_rgb_foreground_preparation',config_sha256=ch,manifest_sha256=fb.sha(mp),scenes=20,views=2000,foreground_modes=dict(Counter(r['foreground_mode'] for r in rows)),mask_origins=dict(Counter(r['mask_origin'] or 'none' for r in rows)),crop_origins=dict(Counter(r['crop_origin'] for r in rows)),archived_manual_masks=46,strict_silhouette_constraints=0,reference_media_read=False,geometry_validated=False,training_performed=False,caveats='Crops reviewed for visible object coverage, not pixel-level silhouette accuracy. Automatic masks remain advisory candidates. ROI is not a visibility or depth label. Preserve full RGB; official poses may be scanner-refined.')
    rp=out/'report.json'
    if rp.exists():require(fb.load(rp)==report,'Frozen global report mismatch')
    else:
        require(interactive,'No report; run --review');fb.write(rp,report)
    print(json.dumps(report,indent=2));print('REPORT:',rp)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
    for mode in ['prepare','review','verify','self-test']:g.add_argument('--'+mode,action='store_true')
    a=p.parse_args();self_test()
    if not a.self_test:
        ctx=context()
        if a.prepare:prepare(ctx)
        else:finish(ctx,a.review)
