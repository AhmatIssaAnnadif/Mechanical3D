"""Freeze the RGB-reviewed Skoltech3D scene selection, not the full dataset.
Run beside download_skoltech3d_pilot.py. No network or reference media access.
"""
import argparse
import csv
import hashlib
import json
import tempfile
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone
import download_skoltech3d_pilot as pilot

inv = pilot.inv
ROOT, PRE = pilot.ROOT, pilot.PRE
DEST = PRE / 'selection_v1'
GROUPS = {
    'A_regular': 'white_box round_box rubiks_cube green_funnels dumbbells'.split(),
    'B_assemblies': 'large_sprinkler christmas_tree_stand vintage_camera yellow_coffee_mill orange_mini_vacuum'.split(),
    'C_details_occlusion': 'crane_toy yellow_bike_wheel yellow_toy_truck yellow_toy_bus colanders'.split(),
    'D_optical_challenges': 'plastic_micro_cover black_dewar red_telescope steel_grater steel_samovar'.split(),
}
IDS = dict(zip(inv.SCENES, [18,23,44,46,66,29,43,47,60,89,2,8,40,58,93,7,34,42,72,84]))
NOTES = {'rubiks_cube':'Small apparent size; RGB-derived crop needed.', 'yellow_toy_truck':'Small apparent size.', 'crane_toy':'Thin arm and small apparent size.', 'vintage_camera':'Small apparent size; dark components.', 'plastic_micro_cover':'Apparent translucency and highlights.', 'black_dewar':'Very bright background in preview; inspect exposure.', 'steel_grater':'Perforations and specular highlights.', 'steel_samovar':'Specular highlights.', 'red_telescope':'Highlights; inspect potential truncation.', 'orange_mini_vacuum':'Cable; define object ROI without reference geometry.', 'dumbbells':'Multiple objects and mutual occlusion.', 'green_funnels':'Stacked objects and occlusion.', 'colanders':'Perforations and mutual occlusion.'}
require = pilot.require
load = pilot.load
sha = inv.sha


def group_lookup():
    names = [s for scenes in GROUPS.values() for s in scenes]
    require(len(names)==len(set(names))==20 and set(names)==set(inv.SCENES), 'Scene group mismatch')
    return {s:g for g,scenes in GROUPS.items() for s in scenes}


def totals(rows):
    return {'files':len(rows),'bytes':sum(int(r['uncompressed_bytes']) for r in rows)}


def validate_plan(rows):
    lookup = group_lookup()
    require(len(rows)==4131 and len({r['path'] for r in rows})==len(rows),'Candidate count or path mismatch')
    for r in rows:
        s,k,l,v,sel=inv.classify(r['archive'],r['path'])
        require((s,k,l,str(v),sel)==tuple(r[x] for x in ('scene','modality','light','view','selection')),'Path mismatch')
        require(sel in ('core','optional') and int(r['uncompressed_bytes'])>0,'Invalid selection')
    core=[r for r in rows if r['selection']=='core']; optional=[r for r in rows if r['selection']=='optional']
    require(totals(core)=={'files':4061,'bytes':11516228983},'Core totals changed')
    require(totals(optional)=={'files':70,'bytes':2573257375},'Optional totals changed')
    require(Counter(r['modality'] for r in core)=={'rgb':2000,'reference_depth':2000,'intrinsics':1,'poses':20,'mesh':20,'occluded':20},'Modality totals changed')
    for s in lookup:
        sr=[r for r in core if r['scene']==s]
        for k in ('rgb','reference_depth'):
            require(sorted(int(r['view']) for r in sr if r['modality']==k)==list(range(100)),'View set changed: '+s)
        require(all(sum(r['modality']==k for r in sr)==1 for k in ('poses','mesh','occluded')),'Scene incomplete: '+s)
    return core,optional


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--freeze',action='store_true',required=True);ap.parse_args()
    require(not DEST.exists(),'Selection already exists; preserve it')
    selected,_=pilot.verify_inputs()
    report_path=pilot.OUT/'report.json'; p=load(report_path)
    require(p['status']=='pilot_input_complete' and p['commit']==inv.COMMIT and p['light']==inv.LIGHT and p['scenes']==inv.SCENES and p['views']==[0,33,66], 'Unexpected pilot configuration')
    require(p['files_verified']==81 and p['rgb_decoded']==60 and p['pose_files']==20 and p['intrinsics_files']==1 and p['reference_files_downloaded']==0 and p['calibration_geometry_validated'] is False and p['inventory_hashes']==pilot.HASHES,'Pilot report mismatch')
    receipts={r['member']:r for r in p['files']}
    require(len(p['files'])==len(receipts)==81 and set(receipts)=={r['path'] for r in selected},'Pilot receipt identities changed')
    for r in selected:
        a=receipts[r['path']]; path=pilot.target(r)
        require(a['archive']==r['archive'] and a['path']==path.relative_to(ROOT).as_posix() and a['crc32']==r['crc32'] and a['bytes']==int(r['uncompressed_bytes']) and a['sha256']==pilot.inspect_local(path,r),'Pilot receipt mismatch: '+r['path'])
    print('PILOT: 81 files reverified against CRC and recorded SHA256',flush=True)
    previews=[pilot.OUT/n for n in ('preview_1.jpg','preview_2.jpg')]
    require(all(q.is_file() and q.stat().st_size>0 for q in previews),'Missing preview')
    rows=pilot.read_rows(inv.DEST/'candidate_members.csv');core,opt=validate_plan(rows)
    release=ROOT/'outputs/mechanical_mvs_uco3d_release_v1/release.json'; u=load(release)
    a=u['audit_summary']
    require(u['status']=='frozen_uco3d_technical_release' and u['checkpoints_verified']==325 and a['status']=='complete_tensor_audit' and a['audited_samples']==4218 and a['test_targets_loaded'] is False,'uCO3D release record mismatch')
    require(len(u['file_sha256'])==394 and len(u['media_sha256'])==1599,'Unexpected uCO3D release counts')
    lookup=group_lookup()
    inputs=[report_path,inv.DEST/'report.json',inv.DEST/'members.csv',inv.DEST/'candidate_members.csv',PRE/'remote_inventory.json',release,*previews,Path(__file__),Path(pilot.__file__),Path(inv.__file__)]
    hashes={q.relative_to(ROOT).as_posix():sha(q) for q in inputs}
    # Publication is atomic, with no overwrite of the previous selection.
    with tempfile.TemporaryDirectory(prefix='sk3d_selection_',dir=PRE) as tmp:
        stage=Path(tmp)/DEST.name;stage.mkdir()
        with (stage/'selected_members.csv').open('w',encoding='utf-8-sig',newline='') as f:
            fields=list(rows[0])+['domain_group','storage_role'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
            for r in core+opt:
                w.writerow(dict(r,domain_group=lookup.get(r['scene'],'shared'),storage_role='inputs' if r['modality'] in ('rgb','intrinsics','poses') else 'reference'))
        record=dict(status='frozen_external_scene_selection',created_utc=datetime.now(timezone.utc).isoformat(),commit=inv.COMMIT,camera='tis_right',light=inv.LIGHT,scenes=[dict(scene_id=IDS[s],scene=s,group=lookup[s],notes=NOTES.get(s,'')) for s in inv.SCENES],groups=GROUPS,pilot_files_verified=81,pilot_rgb=60,core_plan=totals(core),optional_plan=totals(opt),core_files_remaining=4061-81,core_bytes_remaining=11516228983-p['bytes_on_disk'],all_scenes_role='external_evaluation_only',training_or_hyperparameter_selection=False,reference_media_read=False,calibration_geometry_validated=False,full_acquisition_complete=False,policy={'primary_protocol':'Official supplied calibration; disclose possible scanner-assisted pose refinement.','strict_rgb_protocol':'If feasible, RGB-only SfM poses; define independent scale/alignment protocol before evaluation.','input_preparation':'RGB-derived foreground/ROI and RGB-only sparse SfM support; no reference mesh/depth/occlusion or reference-derived MVSNet/IDR inputs.','selection':'All twenty RGB-reviewed candidates retained; no selection using reference errors or future model performance.','reporting':'Per-scene metrics and failures, grouped exploratory analysis. Optional validation scans deferred.'},input_sha256=hashes,plan_sha256=sha(stage/'selected_members.csv'),caveats='Selection freeze only. No full uCO3D rehash, no reference acquisition, no camera geometry or metric validation, no training. Group labels are project-specific qualitative RGB observations.')
        (stage/'selection.json').write_text(json.dumps(record,indent=2,allow_nan=False),encoding='utf-8')
        (stage/'README.md').write_text('# Mechanical3D: Skoltech3D selection V1\n\n20 external evaluation scenes, tis_right, ambient@best, 100 candidate views per scene. All 20 retained before model training. 81 pilot inputs locally verified. The remaining acquisition and camera/reference validation are pending. See selection.json and selected_members.csv. Keep inputs separate from reference. No training or tuning on these scenes. Official camera protocol is distinct from strict RGB-only pose protocol.\n',encoding='utf-8')
        require(all(sha(ROOT/n)==h for n,h in hashes.items()),'Input changed during freeze')
        require(not DEST.exists(),'Selection destination appeared');stage.rename(DEST)
    print(json.dumps({k:record[k] for k in ('status','pilot_files_verified','pilot_rgb','core_plan','optional_plan','core_files_remaining','core_bytes_remaining','full_acquisition_complete','calibration_geometry_validated')},indent=2));print('SELECTION:',DEST)

if __name__=='__main__':main()
