"""Mechanical3D: extended PyTorch Dataset + smoke test.
Keep beside existing project scripts. No downloads, training, or media edits.
Test targets deliberately remain unopened. Start with num_workers=0 on Windows.
"""
import argparse
import csv
import gc
import hashlib
from contextlib import closing
import json
import os
import sqlite3
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, get_worker_info

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
sys.path.insert(0, str(ROOT / "uco3d"))

import build_uco3d_mvs_eval_index as ev
import estimate_uco3d_depth_ranges as base
import prepare_uco3d_mvs_triplets as dev
from prepare_uco3d_mvs_geometry import arr, warp, WIDTH, HEIGHT

FIELDS = ("sequence_id", "category", "split", "ref_frame", "src1", "src2")
EXPECTED = {"train": 2695, "val": 449, "test": 397}
HASHES = {
    "train": "c7080f316dd4581fa120c3844c8a2bf74ef18a08f6b64807e2f259e8547054f5",
    "val": "df9900fdbb588589634728523e83ecef3b5999dddfa9ff49ef84bbe8779850ae",
    "test": "f2f45f58201c9532400908e6d280c10fcd636aa3c8f9764cbd9700852bb04f0c",
}
EXPECTED_CONFIG = "6d75424445e9fd4f0f3da04956b1d0e4568254d0c092025e4d5d7b0019ed686b"
EXPECTED_SPLIT = "a93bf214c10de1e4005ebc2022d1178287ddc23f9c2d69d96b978adf9771acce"
REQUIRE = ev.require


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def identity(row):
    return tuple(str(row[k]) for k in FIELDS)


def nums(row):
    return tuple(int(row[k]) for k in ("ref_frame", "src1", "src2"))


def read_base_indices():
    groups, _, config = ev.verify(base)
    REQUIRE(ev.sha(ev.SPLIT) == EXPECTED_SPLIT, "Frozen split changed")
    cp = ev.RUN / "config.json"
    REQUIRE(ev.sha(cp) == EXPECTED_CONFIG and ev.read_json(cp) == config,
            "Evaluation configuration changed")
    paths = {"train": ev.TRAIN_INDEX,
             "val": ev.RUN / "val" / "triplets.csv",
             "test": OUT / "uco3d_mvs_eval_index_v2" / "test" / "triplets.csv"}
    ranges = read_csv(ev.TRAIN_RANGES)
    lookup = {identity(r): r for r in ranges}
    REQUIRE(len(lookup) == len(ranges) == EXPECTED["train"], "Range identity mismatch")
    data = {}
    for split, path in paths.items():
        REQUIRE(ev.sha(path) == HASHES[split], "Index changed: " + split)
        rows = read_csv(path)
        REQUIRE(len(rows) == EXPECTED[split], "Index count mismatch: " + split)
        if split != "train":
            report = ev.read_json(path.parent / "report.json")
            status = "complete" if split == "val" else "complete_with_documented_frame_exclusions"
            REQUIRE(report["status"] == status and not report["errors"]
                    and report["config_sha256"] == EXPECTED_CONFIG
                    and report["triplets_sha256"] == HASHES[split], "Evaluation report mismatch")
            if split == "test":
                REQUIRE(report["selection_unchanged"] is True, "Test selection changed")
        keys = set()
        for row in rows:
            sid = row["sequence_id"]
            n = nums(row)
            REQUIRE(row["split"] == split and sid in groups[split] and len(set(n)) == 3,
                    "Invalid membership or view identity")
            REQUIRE((sid, n[0]) not in keys, "Duplicate anchor")
            keys.add((sid, n[0]))
            REQUIRE(not (sid == "32-34309-32422" and 135 in n), "Excluded Train frame")
            REQUIRE(not (sid == "89-90898-40705" and set(n) & {90,110,115}), "Excluded Test frame")
            if split == "train":
                bounds = lookup[identity(row)]
            else:
                REQUIRE(row["status"] == "accepted", "Nonaccepted eval row")
                bounds = row
            REQUIRE(str(bounds["range_ok"]).lower() == "true", "Missing range")
            lo, hi = float(bounds["depth_min"]), float(bounds["depth_max"])
            REQUIRE(np.isfinite([lo, hi]).all() and 0 < lo < hi, "Invalid interval")
            row["depth_min"], row["depth_max"] = lo, hi
        data[split] = rows
    REQUIRE({k:len({r["sequence_id"] for r in v}) for k,v in data.items()}
            == {"train":218,"val":28,"test":28}, "Unexpected usable sequence count")
    return data


MANIFEST = OUT / 'uco3d_mvs_train_extended_v1'
VARIANTS = {'base': (2695,218), 'extended_primary': (2734,221), 'extended_all': (3372,269)}
MANIFEST_HASHES = {
    'base.csv':'9cc50d087a8e7a7b2fb696af569e7373c4d7266d65e5a72fd242fa1aea0f62a1',
    'extended_primary.csv':'297465221c69832dbeae3dd1bfaf4257e69b9468af5627b466417e4cfc891a53',
    'extended_all.csv':'eda49c8cd11597c10dc3eba9b3f971d83df390d98d2c6d16e97f24ae5a8b40ea',
    'low_coverage.csv':'95f7a5126806d499d5c8e179b093c2c7fd8706ee0d669e533cd5583bc911b9b4',
}
ROOTS = {'base':ROOT/'data/uco3d_training', 'debug':ROOT/'data/uco3d_debug'}
PRIMARY = {'156-6699-92799','20-38390-68010','4-91751-93241'}
MEDIA = ('rgb_video.mp4','mask_video.mkv','depth_maps.h5','segmented_point_cloud.ply','sparse_point_cloud.ply')


def stat_signature(p):
    s=p.stat(); return dict(size=s.st_size,mtime_ns=s.st_mtime_ns)


def read_indices(variant='extended_all'):
    REQUIRE(variant in VARIANTS,'Unknown variant')
    data=read_base_indices()  # original provenance checks; no video/target access
    report=ev.read_json(MANIFEST/'report.json')
    REQUIRE(report['status']=='complete_frozen_training_manifests' and report['output_hashes']==MANIFEST_HASHES,
            'Unexpected merge report')
    REQUIRE(report['input_hashes'].keys()==report['input_hash_modes'].keys(),'Hash policy mismatch')
    for name,h in report['input_hashes'].items():
        path=OUT/name; mode=report['input_hash_modes'][name]
        if name=='uco3d_depth_ranges_train_v1/config.json':
            REQUIRE(mode=='canonical_json','Invalid canonical hash policy')
            actual=hashlib.sha256(json.dumps(ev.read_json(path),sort_keys=True,separators=(',',':')).encode()).hexdigest()
            REQUIRE(ev.sha(path)==report['base_range_config_file_sha256'],'Base range config bytes changed')
        else:
            REQUIRE(mode=='raw_file','Unexpected hash policy');actual=ev.sha(path)
        REQUIRE(actual==h,'Frozen input changed: '+name)
    for name,h in MANIFEST_HASHES.items():
        REQUIRE(ev.sha(MANIFEST/name)==h,'Manifest changed: '+name)
    variants={k:read_csv(MANIFEST/(k+'.csv')) for k in VARIANTS}
    original=variants['base']; extended=variants['extended_all']; primary=variants['extended_primary']
    REQUIRE(extended[:len(original)]==original and primary==original+[r for r in extended if r['domain_group']=='primary_category'],
            'Variant nesting mismatch')
    REQUIRE([identity(r) for r in original]==[identity(r) for r in data['train']], 'Original train identities changed')
    split=ev.read_json(ev.SPLIT); groups=split['split']; debug=set(split['debug_ids'])
    all_ids=set(s for g in groups.values() for s in g)
    REQUIRE(not debug&all_ids,'Debug overlap with frozen split')
    cfg=ev.read_json(OUT/'uco3d_debug_extension_v1/depth_ranges_v1/config.json')
    REQUIRE(cfg['metadata']=={'full':stat_signature(ROOTS['base']/'metadata.sqlite'),'debug':stat_signature(ROOTS['debug']/'metadata.sqlite')},'Metadata changed')
    for name,h in cfg['sources'].items(): REQUIRE(ev.sha(ROOT/name)==h,'Upstream source changed: '+name)
    checked=set()
    for k,rows in variants.items():
        REQUIRE((len(rows),len({r['sequence_id'] for r in rows}))==VARIANTS[k],'Variant counts changed: '+k)
        REQUIRE(len({(r['sequence_id'],nums(r)[0]) for r in rows})==len(rows),'Duplicate training anchor')
        for r in rows:
            sid=r['sequence_id']; origin=r['origin']; n=nums(r)
            REQUIRE(origin in ROOTS and r['split']=='train' and len(set(n))==3,'Bad triplet')
            REQUIRE(sid in (groups['train'] if origin=='base' else debug),'Invalid membership')
            domain='base_mechanical' if origin=='base' else ('primary_category' if sid in PRIMARY else 'auxiliary_category')
            REQUIRE(r['domain_group']==domain and r['media_root']==ROOTS[origin].relative_to(ROOT).as_posix(),'Invalid provenance')
            p=(ROOT/r['relative_path']).resolve()
            REQUIRE(p.is_relative_to(ROOTS[origin].resolve()) and p.name==sid and p.parent.name==r['category'],'Invalid media directory')
            if sid not in checked:
                for name in MEDIA: REQUIRE((p/name).is_file() and (p/name).stat().st_size>0,'Missing media: '+str(p/name))
                if origin=='debug': REQUIRE(cfg['media'][sid]=={n:stat_signature(p/n) for n in MEDIA},'Debug media changed: '+sid)
                checked.add(sid)
            lo,hi,cov=float(r['depth_min']),float(r['depth_max']),float(r['weighted_coverage'])
            REQUIRE(np.isfinite([lo,hi,cov]).all() and 0<lo<hi and 0<cov<=1 and r['range_ok'].lower()=='true' and r['sampling']=='inverse_depth' and int(r['planes'])==32,'Invalid range')
            REQUIRE(not(sid=='32-34309-32422' and 135 in n),'Excluded frame')
    data['train']=variants[variant]
    for r in data['train']:
        r['depth_min']=float(r['depth_min']);r['depth_max']=float(r['depth_max'])
    for label in ('val','test'):
        for r in data[label]:r.update(origin='base',domain_group=label)
    return data


def make_dataset(root, subset, ids, count, depth, rectify):
    # Explicit dataset_root: do not switch a shared global between samples.
    from uco3d import UCO3DDataset,UCO3DFrameDataBuilder
    builder=UCO3DFrameDataBuilder(dataset_root=str(root),apply_alignment=True,load_images=True,
        load_masks=True,load_depths=depth,load_depth_masks=depth,load_point_clouds=False,
        load_segmented_point_clouds=False,load_sparse_point_clouds=False,load_gaussian_splats=False,
        box_crop=False,load_frames_from_videos=True,undistort_loaded_blobs=rectify)
    ds=UCO3DDataset(sqlite_metadata_file=str(ROOTS['base']/'metadata.sqlite'),subset_lists_file=str(subset),
        subsets=['range_dev'],frame_data_builder=builder,pick_sequences=tuple(ids))
    REQUIRE(len(ds)==count,'Unexpected subset length');return ds

# Pass only these keys to the future model; all supervision and provenance stay outside it.
MODEL_INPUT_KEYS=('images','intrinsics','rotations','translations','depth_values','image_support','foreground')
def model_inputs(batch): return {k:batch[k] for k in MODEL_INPUT_KEYS}


def make_subset(path, pairs):
    pairs = sorted(set(pairs))
    with closing(sqlite3.connect(path)) as con:
        con.execute("CREATE TABLE set_lists (frame_number INTEGER, sequence_name TEXT, subset TEXT)")
        con.executemany("INSERT INTO set_lists VALUES (?,?,?)",
                        [(n,s,"range_dev") for s,n in pairs]);con.commit()
    return pairs


def input_frame(frame):
    """Depth-free RGB preparation, same transform as prepare_frame."""
    g = base.geometry_only(frame)
    fg = arr(frame.fg_probability).squeeze()
    cm = np.ones_like(fg, dtype=bool) if frame.mask_crop is None else arr(frame.mask_crop).squeeze() > .5
    rgb = arr(frame.image_rgb).astype(np.float32).transpose(1,2,0)
    REQUIRE(rgb.shape == (*fg.shape,3) and np.isfinite(rgb).all(), "Invalid RGB")
    support = warp(cm.astype(np.uint8),g["A"],WIDTH,HEIGHT,cv2.INTER_NEAREST)>0
    image = warp(np.where(cm[...,None],rgb,0),g["A"],WIDTH,HEIGHT,cv2.INTER_LINEAR)
    image[~support] = 0
    REQUIRE(np.isfinite(image).all() and image.min()>=-1e-5 and image.max()<=1.00001,
            "RGB outside expected [0,1] range")
    g.update(rgb=np.ascontiguousarray(image.transpose(2,0,1)), image_support=support)
    return g


def val_target(frame, ref):
    """H2 provisional: unchanged depth on rectified canvas, nearest crop.
    Keep all valid foreground targets, including those outside search range.
    Empty target support is recorded, not a reason to drop an indexed triplet.
    """
    for k in ("depth_map", "depth_mask"):
        REQUIRE(getattr(frame,k,None) is not None, "Missing validation " + k)
    geo = base.geometry_only(frame)
    REQUIRE(all(np.allclose(geo[k],ref[k],rtol=0,atol=1e-6) for k in ("K","R","t","A"))
            and np.array_equal(geo["fg"],ref["fg"]), "Validation geometry changed with depth loading")
    d = arr(frame.depth_map).squeeze()
    mask = arr(frame.depth_mask).squeeze()
    fg = arr(frame.fg_probability).squeeze()
    cm = np.ones_like(fg,dtype=bool) if frame.mask_crop is None else arr(frame.mask_crop).squeeze()>.5
    REQUIRE(d.shape == mask.shape == fg.shape, "Validation depth shape mismatch")
    valid = np.isfinite(d)&(d>0)&np.isfinite(mask)&(mask>.5)&(fg>.5)&cm
    clean = np.where(valid,d,0).astype(np.float32)
    d = warp(clean,ref["A"],WIDTH,HEIGHT,cv2.INTER_NEAREST)
    valid = (warp(valid.astype(np.uint8),ref["A"],WIDTH,HEIGHT,cv2.INTER_NEAREST)>0)&ref["fg"]&np.isfinite(d)&(d>0)
    d[~valid] = 0
    return d,valid


def tensor(a, dtype=None):
    x = torch.from_numpy(np.array(a,copy=True,order="C"))
    return x if dtype is None else x.to(dtype)


def assemble(row, views, target=None):
    lo,hi = row["depth_min"],row["depth_max"]
    planes = 1./np.linspace(1./lo,1./hi,32,dtype=np.float64)
    K=np.stack([v["K"] for v in views])
    R=np.stack([v["R"] for v in views])
    t=np.stack([v["t"] for v in views])
    E=np.broadcast_to(np.eye(4),(3,4,4)).copy()
    E[:,:3,:3]=R; E[:,:3,3]=t
    P=K@E[:,:3,:]
    result = {"sequence_id":row["sequence_id"], "category":row["category"],
              "origin":row["origin"], "domain_group":row["domain_group"],
              "frame_numbers":tensor(nums(row),torch.int64),
              "images":tensor(np.stack([v["rgb"] for v in views]),torch.float32),
              "intrinsics":tensor(K,torch.float32), "rotations":tensor(R,torch.float32),
              "translations":tensor(t,torch.float32), "extrinsics":tensor(E,torch.float32),
              "projection_matrices":tensor(P,torch.float32),
              "foreground":tensor(np.stack([v["fg"][None] for v in views]),torch.bool),
              "image_support":tensor(np.stack([v["image_support"][None] for v in views]),torch.bool),
              "depth_values":tensor(planes,torch.float32)}
    if target is not None:
        d,valid,weight = target
        inside = valid & (d>=lo) & (d<=hi)
        result.update(depth_ref_pseudo=tensor(d[None],torch.float32),
                      valid_mask=tensor(valid[None],torch.bool),
                      in_range_mask=tensor(inside[None],torch.bool))
        if weight is not None:
            result["confidence_weight"] = tensor(weight[None],torch.float32)
            result["supervision_weight"] = tensor((weight*inside)[None],torch.float32)
    return result


class MechanicalMVSDataset(Dataset):
    """Reference first. Test is input-only. Val target only at reference."""
    def __init__(self, split, rows, val_targets=True):
        REQUIRE(split in EXPECTED and len(rows)>0,"Invalid dataset split")
        self.split, self.rows = split, list(rows)
        self.val_targets = val_targets
        self.tmp=None
        self.loaders={}

    def __len__(self):
        return len(self.rows)

    def _open(self, origin):
        if origin in self.loaders:return self.loaders[origin]
        REQUIRE(get_worker_info() is None, "V2 supports num_workers=0 only")
        if self.tmp is None:self.tmp=tempfile.TemporaryDirectory(prefix="mvs_loader_v2_",dir=OUT,ignore_cleanup_errors=True)
        selected=[r for r in self.rows if r['origin']==origin]
        p=Path(self.tmp.name)/(origin+"_views.sqlite")
        pairs=make_subset(p,[(r['sequence_id'],n) for r in selected for n in nums(r)])
        ids=sorted({s for s,n in pairs}); train=self.split=='train'
        root=ROOTS[origin]
        rect=make_dataset(root,p,ids,len(pairs),train,True)
        raw=make_dataset(root,p,ids,len(pairs),True,False) if train else None
        targets=None
        if self.split=='val' and self.val_targets:
            q=Path(self.tmp.name)/(origin+"_targets.sqlite")
            refs=make_subset(q,[(r['sequence_id'],nums(r)[0]) for r in selected])
            targets=make_dataset(root,q,ids,len(refs),True,True)
        self.loaders[origin]=(raw,rect,targets)
        return self.loaders[origin]

    def __getitem__(self, i):
        row=self.rows[i]; sid=row["sequence_id"]
        raw_ds,rect_ds,targets=self._open(row["origin"])
        views=[]
        if self.split=="train":
            for n in nums(row):
                raw=raw_ds[(sid,n)]
                with dev.capture_distortion() as calls:
                    rect=rect_ds[(sid,n)]
                REQUIRE(calls and all(d.shape==calls[0][1].shape and np.allclose(d,calls[0][1],atol=1e-10,rtol=0)
                                      for _,d in calls),"Optical capture mismatch")
                v=dev.prepare_h2(raw,rect,calls[0][1])
                independent=input_frame(rect)
                REQUIRE(all(np.allclose(v[k],independent[k],atol=1e-6,rtol=0) for k in ("rgb","K","R","t","A"))
                        and np.array_equal(v["fg"],independent["fg"])
                        and np.array_equal(v["image_support"],independent["image_support"]),"Input/target crop mismatch")
                views.append(v)
            ref,s1,s2=views
            w=dev.confidence(ref,dev.directed(ref,s1)[1],dev.directed(ref,s2)[1])
            REQUIRE(int((w>0).sum())==int(row["confidence_pixels"])
                    and int((w==1).sum())==int(row["both_sources_pixels"]),"Confidence differs from frozen manifest")
            d=ref["depth"]; inside=ref["valid"] & (d>=row["depth_min"]) & (d<=row["depth_max"])
            coverage=float(w[inside].sum(dtype=np.float64)/w.sum(dtype=np.float64))
            REQUIRE(np.isclose(coverage,float(row["weighted_coverage"]),rtol=0,atol=1e-8) and (w[inside]>0).any(),"Coverage differs or zero supervision: "+sid)
            return assemble(row,views,(ref["depth"],ref["valid"],w))
        for n in nums(row):
            views.append(input_frame(rect_ds[(sid,n)]))
        target=None
        if targets is not None:
            d,valid=val_target(targets[(sid,nums(row)[0])],views[0])
            target=d,valid,None
        return assemble(row,views,target)

    def close(self):
        self.loaders.clear()
        gc.collect()
        if self.tmp is not None:
            self.tmp.cleanup();self.tmp=None


def check_batch(batch, split, val_targets=True):
    B=len(batch["sequence_id"])
    shapes={"images":(B,3,3,HEIGHT,WIDTH),"intrinsics":(B,3,3,3),
            "rotations":(B,3,3,3),"translations":(B,3,3),
            "extrinsics":(B,3,4,4),"projection_matrices":(B,3,3,4),
            "foreground":(B,3,1,HEIGHT,WIDTH),"image_support":(B,3,1,HEIGHT,WIDTH),
            "depth_values":(B,32),"frame_numbers":(B,3)}
    if split=="train" or (split=="val" and val_targets):
        shapes.update({k:(B,1,HEIGHT,WIDTH) for k in ("depth_ref_pseudo","valid_mask","in_range_mask")})
    if split=="train":
        shapes.update({k:(B,1,HEIGHT,WIDTH) for k in ("confidence_weight","supervision_weight")})
    REQUIRE(set(batch)==set(shapes)|{"sequence_id","category","origin","domain_group"}, "Unexpected batch keys")
    for k,shape in shapes.items():
        a=batch[k]
        REQUIRE(tuple(a.shape)==shape and torch.isfinite(a).all().item(),"Invalid tensor: "+k)
    d=batch["depth_values"]
    REQUIRE((d>0).all().item() and (torch.diff(d,dim=-1)>0).all().item(),"Non-increasing planes")
    R=batch["rotations"]; E=batch["extrinsics"]; K=batch["intrinsics"]
    REQUIRE(torch.allclose(R.transpose(-2,-1)@R,torch.eye(3).expand_as(R),atol=1e-4,rtol=0)
            and torch.allclose(torch.linalg.det(R),torch.ones_like(torch.linalg.det(R)),atol=1e-4,rtol=0),"Invalid rotations")
    REQUIRE(torch.allclose(K@E[:,:,:3,:],batch["projection_matrices"],rtol=1e-5,atol=1e-3),"Projection mismatch")
    REQUIRE(not (batch["foreground"]&~batch["image_support"]).any().item(),"Foreground outside image support")
    if split=="test" or (split=="val" and not val_targets):
        return {"samples":B}
    valid=batch["valid_mask"]; inside=batch["in_range_mask"]; dep=batch["depth_ref_pseudo"]
    REQUIRE(not (inside&~valid).any().item() and not (valid&~batch["foreground"][:,0]).any().item()
            and (dep[valid]>0).all().item() and (dep[~valid]==0).all().item(),"Invalid depth masks")
    if split=="train":
        w=batch["confidence_weight"]; sw=batch["supervision_weight"]
        REQUIRE(((w==0)|(w==.5)|(w==1)).all().item() and (w[~valid]==0).all().item()
                and torch.equal(sw,w*inside) and (sw.flatten(1).sum(1)>0).all().item(),"Invalid weights or empty supervision")
    return {"samples":B,"valid_pixels":int(valid.sum()),"in_range_pixels":int(inside.sum()),
            "empty_targets":int((valid.flatten(1).sum(1)==0).sum()),
            **({"zero_supervision_samples":int((sw.flatten(1).sum(1)==0).sum())} if split=="train" else {})}


def smoke_rows(rows, limit):
    # deterministic spread across distinct sequences; not a random sample.
    first={}
    for r in rows:
        first.setdefault(r["sequence_id"],r)
    v=list(first.values())
    return [v[i] for i in np.linspace(0,len(v)-1,min(limit,len(v)),dtype=int)]


def train_smoke_rows(rows,limit):
    # Cover every available domain; include the worst coverage example in each.
    groups=[]
    for domain in ('base_mechanical','primary_category','auxiliary_category'):
        rr=[r for r in rows if r['domain_group']==domain]
        if not rr:continue
        low=min(rr,key=lambda r:float(r['weighted_coverage']))
        # Force the known mouse case as well, if present and distinct.
        picks=[low]
        mouse=[r for r in rr if r['sequence_id']=='62387-12826-25112']
        if limit>=2 and mouse and low['sequence_id']!=mouse[0]['sequence_id']:
            picks.append(min(mouse,key=lambda r:float(r['weighted_coverage'])))
        others=[r for r in rr if r['sequence_id'] not in {p['sequence_id'] for p in picks}]
        if others and limit>len(picks):picks+=smoke_rows(others,limit-len(picks))
        groups.append(picks)
    # Interleave domains deliberately to exercise mixed-root batches.
    return [g[i] for i in range(max(map(len,groups))) for g in groups if i<len(g)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke",action="store_true",required=True)
    p.add_argument("--samples-per-split",type=int,default=6)
    p.add_argument("--variant",choices=VARIANTS,default="extended_all")
    args=p.parse_args()
    REQUIRE(1<=args.samples_per_split<=28,"Use 1..28 samples per split")
    data=read_indices(args.variant)
    print("INDEX VERIFIED:",{k:len(v) for k,v in data.items()},flush=True)
    results={}
    for split,rows in data.items():
        subset=train_smoke_rows(rows,args.samples_per_split) if split=="train" else smoke_rows(rows,args.samples_per_split)
        ds=MechanicalMVSDataset(split,subset)
        try:
            loader=DataLoader(ds,batch_size=2,shuffle=False,num_workers=0)
            totals={}
            for i,batch in enumerate(loader,1):
                info=check_batch(batch,split)
                for k,v in info.items():totals[k]=totals.get(k,0)+v
                print(split,"batch",i,{k:tuple(v.shape) for k,v in batch.items() if isinstance(v,torch.Tensor)},info,flush=True)
            # Same sample twice, all tensor fields must agree.
            for origin in sorted({r["origin"] for r in subset}):
                i=next(i for i,r in enumerate(subset) if r["origin"]==origin)
                a,b=ds[i],ds[i]
                REQUIRE(all(torch.equal(a[k],b[k]) if isinstance(a[k],torch.Tensor) else a[k]==b[k] for k in a),"Repeated sample differs: "+origin)
            REQUIRE(totals["samples"]==len(subset),"Smoke count mismatch")
            results[split]=dict(totals,repeated_sample_equal=True,sequence_ids=[r["sequence_id"] for r in subset],
                                by_domain={d:sum(r["domain_group"]==d for r in subset) for d in sorted({r["domain_group"] for r in subset})})
        finally:
            ds.close()
    report=dict(status="smoke_complete",variant=args.variant,manifest_hashes=MANIFEST_HASHES,runner_sha256=ev.sha(Path(__file__)),index_counts={k:len(v) for k,v in data.items()},
                smoke=results,batch_size=2,num_workers=0,depth_planes=32,
                image_size=[HEIGHT,WIDTH],test_targets_loaded=False,
                caveats="Smoke only; not full tensor audit. H2 provisional. Val pseudo-depth reference only, no target-based selection. Test input only. No calibrated metric GT. No training or data modifications.")
    dest=OUT/f"mechanical_mvs_dataloader_smoke_v2_{args.variant}.json"
    ev.write_json(dest,report)
    print(json.dumps(report,indent=2),flush=True)
    print("REPORT:",dest)


if __name__=="__main__":
    main()
