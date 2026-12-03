"""Audit frozen Skoltech3D RGB and official calibration only (no reference media).
Run at Mechanical3D root: python audit_skoltech3d_inputs.py --audit
"""
import argparse
import csv
import hashlib
import json
import re
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import download_skoltech3d_full as full

ROOT, PRE = full.ROOT, full.PRE
ACQ = full.RUN / 'core_plus_validation'
EXPECTED = {
    'config_sha256': '876bc3061ebad004b507d7684494d25620350ac0b3aadc02b43d303cc947e944',
    'selection_sha256': '1464ac2c2a218c19e160fd4d83fda381d669e8fb61ec00a87b0c37c9c81d597b',
    'plan_sha256': '933a7dbf0b5b089f26fd908f6edfe2eb13fc227285ed7ee378d347214171d3b0',
}
require, load, sha = full.require, full.load, full.sha
W, H = 2368, 1952
Q_TOL = 1e-4
ROT_TOL = 1e-10
REPROJ_TOL = 1e-8


def read_camera(path):
    lines = [l.split() for l in path.read_text(encoding='utf-8-sig').splitlines() if l.strip() and not l.lstrip().startswith('#')]
    require(len(lines) == 1, 'Expected one camera')
    a = lines[0]
    require(len(a) == 8 and a[:4] == ['0','PINHOLE',str(W),str(H)], 'Unexpected camera model, ID or resolution')
    p = np.array(a[4:], dtype=np.float64)
    require(np.isfinite(p).all() and min(p[:2]) > 0 and 0 < p[2] < W and 0 < p[3] < H, 'Invalid intrinsics')
    fx, fy, cx, cy = p
    K = np.array([[fx,0,cx],[0,fy,cy],[0,0,1]], dtype=np.float64)
    S = np.array([[1,0,-.5],[0,1,-.5],[0,0,1]], dtype=np.float64)
    return K, S @ K


def rotation(q):
    q = np.asarray(q, dtype=np.float64)
    require(q.shape == (4,) and np.isfinite(q).all(), 'Invalid quaternion')
    err = abs(float(np.linalg.norm(q))-1.)
    require(err <= Q_TOL, f'Quaternion norm error {err}')
    w,x,y,z = q / np.linalg.norm(q)
    R = np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                  [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                  [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
    orth = float(np.max(np.abs(R@R.T-np.eye(3))))
    det = float(np.linalg.det(R))
    cross = float(np.max(np.abs(R-Rotation.from_quat([x,y,z,w]).as_matrix())))
    require(max(orth,abs(det-1),cross) <= ROT_TOL, 'Invalid rotation')
    return R, err, orth, det, cross


def read_poses(path):
    # Two-line COLMAP records: the second line is intentionally empty here.
    # Do NOT strip blank lines globally or interpret image_id as view_id.
    lines = path.read_text(encoding='utf-8-sig').splitlines()
    i=0; views={}; image_ids=set()
    while i<len(lines):
        line=lines[i].strip(); i+=1
        if not line or line.startswith('#'): continue
        a=line.split()
        require(len(a)==10, 'Invalid pose line: '+line[:100])
        image_id=int(a[0]); camera_id=int(a[8]); name=a[9]
        require(image_id>0 and image_id not in image_ids and camera_id==0, 'Duplicate/invalid image or camera ID')
        require(re.fullmatch(r'\d{4}\.png',name) is not None, 'Unexpected image name '+name)
        v=int(name[:4]); require(0<=v<100 and v not in views,'Duplicate/invalid view '+name)
        # An absent terminal empty observation record is equivalent to a terminal blank line.
        require(i==len(lines) or not lines[i].strip(), 'Expected empty observation record after '+name)
        if i<len(lines): i+=1
        q=np.array(a[1:5],dtype=np.float64); t=np.array(a[5:8],dtype=np.float64)
        require(np.isfinite(t).all(),'Non-finite translation')
        R,e,o,d,cross=rotation(q); C=-R.T@t
        require(np.isfinite(C).all() and np.max(np.abs(R@C+t))<1e-10,'Camera center inversion failed')
        views[v] = dict(view=v,image_id=image_id,camera_id=camera_id,name=name,q_wxyz=q.tolist(),R=R.tolist(),t=t.tolist(),center=C.tolist(),quaternion_norm_error=e,rotation_orthogonality_error=o,rotation_det=d,scipy_rotation_difference=cross,observations=0)
        image_ids.add(image_id)
    require(set(views)==set(range(100)), 'Pose view set must be 0000..0099')
    return views


def reprojection(Kraw,K,pose):
    R=np.array(pose['R']); t=np.array(pose['t']); C=np.array(pose['center'])
    # Artificial points in front of the camera; units arbitrary.
    # Algebraic round trip, not observed correspondence / calibration accuracy.
    uv=np.array([[0.,0.],[W-1.,0.],[0.,H-1.],[W-1.,H-1.],[(W-1)/2,(H-1)/2],[125.25,612.75]])
    pixels=np.column_stack([uv,np.ones(len(uv))]); z=np.linspace(.3,2.,len(uv))
    cam=(np.linalg.solve(K,pixels.T)*z).T
    world=(R.T@(cam-t).T).T
    cam2=(R@(world-C).T).T
    require((cam2[:,2]>0).all(),'Synthetic positive depth failed')
    def project(M):
        a=(M@cam2.T).T; return a[:,:2]/a[:,2:]
    e=float(np.max(np.abs(project(K)-uv)))
    delta=float(np.max(np.abs(project(Kraw)-project(K)-.5)))
    require(max(e,delta)<=REPROJ_TOL,'Synthetic roundtrip / pixel shift failed')
    return e,delta


def verify_inputs():
    core,opt,_,_=full.verify_selection()  # verifies selection provenance & 81 pilot input bytes only
    report=load(ACQ/'report.json'); cfg=load(ACQ/'config.json')
    require(report['status']=='complete_selected_acquisition' and report['files_verified']==4131 and report['full_core_acquisition_complete'] is True and report['optional_validation_acquired'] is True,'Acquisition incomplete')
    require(all(report[k]==v for k,v in EXPECTED.items()),'Acquisition identity changed')
    require(sha(ACQ/'config.json')==EXPECTED['config_sha256'] and sha(full.SELECTION/'selection.json')==EXPECTED['selection_sha256'] and sha(full.SELECTION/'selected_members.csv')==EXPECTED['plan_sha256'],'Acquisition provenance changed')
    require(cfg['runner_sha256']==sha(Path(full.__file__)) and cfg['include_validation_scans'] is True,'Acquisition runner/config changed')
    rows=core+opt
    receipts={r['member']:r for r in report['files']}
    require(len(receipts)==len(report['files'])==len(rows)==4131 and set(receipts)=={r['path'] for r in rows},'Receipt identity mismatch')
    # Check metadata for every receipt; do not access reference paths/bytes.
    for r in rows:
        saved=receipts[r['path']]
        require(re.fullmatch('[0-9a-f]{64}',saved['sha256']) is not None,'Invalid receipt hash')
        expected_path='data/raw/skoltech3d/'+r['storage_role']+'/'+r['path']
        expected=dict(path=expected_path,member=r['path'],archive=r['archive'],scene=r['scene'],modality=r['modality'],view=r['view'],storage_role=r['storage_role'],selection=r['selection'],bytes=int(r['uncompressed_bytes']),crc32=r['crc32'],sha256=saved['sha256'])
        require(saved==expected,'Receipt metadata changed: '+r['path'])
    inputs=[r for r in rows if r['storage_role']=='inputs']
    require(Counter(r['modality'] for r in inputs)=={'rgb':2000,'poses':20,'intrinsics':1},'Input modality counts mismatch')
    return inputs,receipts


def checked_path(row,receipts):
    require(row['storage_role']=='inputs' and row['modality'] in ('rgb','poses','intrinsics'),'Reference read forbidden')
    p=full.target(row)
    require(full.pilot.inspect_local(p,row)==receipts[row['path']]['sha256'],'Acquired input hash mismatch '+row['path'])
    return p


def rgb_stats(path, width=W, height=H):
    with Image.open(path) as im:
        require(im.format=='PNG' and im.mode=='RGB' and im.size==(width,height),'Unexpected PNG mode/shape: '+str(path))
        im.load(); a=np.asarray(im)
        require(a.shape==(height,width,3) and a.dtype==np.uint8,'Invalid RGB decoded shape/dtype')
        # Descriptive global image statistics, NOT a foreground mask or acceptance criterion.
        sub=a[::8,::8]
        return dict(sampled_dark_fraction=float(np.mean(np.max(sub,axis=-1)<=5)),sampled_bright_fraction=float(np.mean(np.min(sub,axis=-1)>=250)))


def self_test():
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp); cam=p/'cameras.txt'; poses=p/'images.txt'; rgb=p/'a.png'
        cam.write_text('0 PINHOLE 2368 1952 2316.555912757072 2318.7800234761503 1178.683483311831 978.7582365226921\n')
        Kr,K=read_camera(cam); require(np.allclose(K[:2,2],Kr[:2,2]-.5),'K shift test')
        lines=['# synthetic pose file']
        for v in range(100):
            angle=.01*v; q=[np.cos(angle/2),0,np.sin(angle/2),0]
            lines += [f'{v+1} '+ ' '.join(map(str,q))+f' {v*.001} .15 .01 0 {v:04d}.png','']
        poses.write_text('\n'.join(lines)+'\n'); d=read_poses(poses)
        require(len(d)==100,'Pose parser test'); require(max(reprojection(Kr,K,d[33]))<REPROJ_TOL,'Roundtrip test')
        Image.fromarray(np.zeros((16,24,3),dtype=np.uint8)).save(rgb)
        require(rgb_stats(rgb,24,16)['sampled_dark_fraction']==1.,'RGB test')
        for bad in ([2,0,0,0],[float('nan'),0,0,0]):
            try: rotation(bad)
            except RuntimeError: pass
            else: raise RuntimeError('Invalid quaternion accepted')
        try: rgb_stats(rgb,25,16)
        except RuntimeError: pass
        else: raise RuntimeError('Wrong RGB dimensions accepted')
        poses.write_text('\n'.join(lines[:-2])+'\n')
        try: read_poses(poses)
        except RuntimeError: pass
        else: raise RuntimeError('Incomplete pose set accepted')
    print('SELF TEST OK (synthetic calibration, 100 poses, RGB, invalid inputs)')


def main():
    ap=argparse.ArgumentParser(description=__doc__); mode=ap.add_mutually_exclusive_group(required=True); mode.add_argument('--audit',action='store_true');mode.add_argument('--self-test',action='store_true');ap.add_argument('--run-name',default='input_camera_audit_v1');args=ap.parse_args()
    self_test()
    if args.self_test:return
    require(re.fullmatch(r'input_camera_audit_v[0-9]+',args.run_name) is not None,'Use a new input_camera_audit_vN name')
    out=PRE/args.run_name;require(not out.exists(),'Output exists; preserve it or choose a new --run-name')
    inputs,receipts=verify_inputs(); source_files=[ACQ/'report.json',ACQ/'config.json',full.SELECTION/'selection.json',full.SELECTION/'selected_members.csv',Path(__file__),Path(full.__file__)]
    provenance={str(p.relative_to(ROOT).as_posix()):sha(p) for p in source_files}
    camrow=next(r for r in inputs if r['modality']=='intrinsics'); Kr,K=read_camera(checked_path(camrow,receipts))
    by=defaultdict(list)
    for r in inputs:
        if r['scene']:by[r['scene']].append(r)
    out.mkdir(parents=True,exist_ok=False);(out/'cameras').mkdir()
    cfg=dict(source_sha256=provenance,expected=EXPECTED,image_size=[H,W],convention='world_to_camera; integer_pixel_centers; official supplied calibration',quaternion_norm_tolerance=Q_TOL,rotation_tolerance=ROT_TOL,synthetic_reprojection_tolerance_px=REPROJ_TOL,reference_media_read=False)
    full.atomic_json(out/'config.json',cfg)
    errors=[];frames=[];scenes=[]
    for i,s in enumerate(full.inv.SCENES,1):
        rr=by[s];start=len(frames); scene_errors=[];poses=None
        try:
            pr=[r for r in rr if r['modality']=='poses'];require(len(pr)==1,'Missing pose row');poses=read_poses(checked_path(pr[0],receipts))
        except Exception as exc:scene_errors.append(dict(scene=s,stage='poses',error=f'{type(exc).__name__}: {exc}'))
        rgb=sorted([r for r in rr if r['modality']=='rgb'],key=lambda r:int(r['view']))
        require([int(r['view']) for r in rgb]==list(range(100)),'RGB manifest incomplete')
        for r in rgb:
            v=int(r['view'])
            try:
                p=checked_path(r,receipts); stats=rgb_stats(p)
                if poses is None:continue
                pose=poses[v];require(p.name==pose['name'],'Image filename / pose mismatch')
                e,delta=reprojection(Kr,K,pose)
                frames.append(dict(scene=s,view=v,image_id=pose['image_id'],rgb_path=p.relative_to(ROOT).as_posix(),rgb_sha256=receipts[r['path']]['sha256'],width=W,height=H,quaternion_norm_error=pose['quaternion_norm_error'],rotation_orthogonality_error=pose['rotation_orthogonality_error'],rotation_det=pose['rotation_det'],synthetic_reprojection_max_px=e,pixel_shift_error_px=delta,**stats))
            except Exception as exc:scene_errors.append(dict(scene=s,view=v,stage='rgb_or_projection',error=f'{type(exc).__name__}: {exc}'))
        errors.extend(scene_errors); n=len(frames)-start; summary=dict(scene=s,views_passed=n,errors=len(scene_errors))
        if poses is not None:
            C=np.array([poses[v]['center'] for v in range(100)])
            steps=np.linalg.norm(np.diff(C,axis=0),axis=1)
            summary.update(observations=0,adjacent_center_distance_min=float(steps.min()),adjacent_center_distance_median=float(np.median(steps)),adjacent_center_distance_max=float(steps.max()),camera_center_extent=np.ptp(C,axis=0).tolist())
            if n==100 and not scene_errors:
                full.atomic_json(out/'cameras'/f'{s}.json',dict(scene=s,K_colmap=Kr.tolist(),K_cv=K.tolist(),width=W,height=H,poses=[poses[v] for v in range(100)],translation_units='as supplied; metric validation pending',source='official calibration, possibly scanner-assisted'))
        scenes.append(summary);print(f'[{i}/20] {s}: {n}/100 RGB+poses; errors {len(scene_errors)}',flush=True)
    require(all(sha(ROOT/n)==h for n,h in provenance.items()),'Input provenance changed during audit')
    fields=['scene','view','image_id','rgb_path','rgb_sha256','width','height','quaternion_norm_error','rotation_orthogonality_error','rotation_det','synthetic_reprojection_max_px','pixel_shift_error_px','sampled_dark_fraction','sampled_bright_fraction']
    with (out/'frames.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(frames)
    files=[out/'config.json',out/'frames.csv',*sorted((out/'cameras').glob('*.json'))]
    report=dict(status='complete_input_camera_audit' if len(frames)==2000 and not errors else 'review_required',scenes_expected=20,scenes_complete=sum(s['views_passed']==100 and s['errors']==0 for s in scenes),views_expected=2000,views_passed=len(frames),input_files_expected=2021,K_colmap=Kr.tolist(),K_cv=K.tolist(),quaternion_norm_error_max=max((r['quaternion_norm_error'] for r in frames),default=None),rotation_orthogonality_error_max=max((r['rotation_orthogonality_error'] for r in frames),default=None),synthetic_reprojection_max_px=max((r['synthetic_reprojection_max_px'] for r in frames),default=None),pixel_shift_error_max_px=max((r['pixel_shift_error_px'] for r in frames),default=None),scenes=scenes,errors=errors,reference_media_read=False,metric_calibration_validated=False,sparse_sfm_available=False,training_performed=False,free_disk_bytes=shutil.disk_usage(ROOT).free,output_sha256={p.relative_to(out).as_posix():sha(p) for p in files},caveats='Checks acquired input bytes, PNG decoding, pose syntax, rotation algebra and synthetic reprojection only. No measured RGB correspondences or scanner validation; official poses may be scanner-refined. Empty POINTS2D records are not a sparse reconstruction. No reference media accessed; no uCO3D changes. Dark/bright fractions are global descriptive samples only.')
    full.atomic_json(out/'report.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('scenes','output_sha256')},indent=2,allow_nan=False));print('REPORT:',out/'report.json')
    if report['status']!='complete_input_camera_audit':raise SystemExit(1)

if __name__=='__main__':main()
