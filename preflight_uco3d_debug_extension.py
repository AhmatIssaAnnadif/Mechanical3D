"""Read-only preflight of the Mechanical3D Debug extension (no training/audit).
Run from the project root. Creates a new JSON and CSV report only.
"""
import csv
import hashlib
import json
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
DEBUG = ROOT / "data" / "uco3d_debug"
TRAIN = ROOT / "data" / "uco3d_training"
DEST = OUT / "uco3d_debug_extension_v1"
REQUIRED = ("rgb_video.mp4", "mask_video.mkv", "depth_maps.h5",
            "segmented_point_cloud.ply", "sparse_point_cloud.ply")
EXPECTED = {
    "uco3d_mvs_split_v1.json": "a93bf214c10de1e4005ebc2022d1178287ddc23f9c2d69d96b978adf9771acce",
    "uco3d_mvs_train_index_v2/triplets_all_train.csv": "c7080f316dd4581fa120c3844c8a2bf74ef18a08f6b64807e2f259e8547054f5",
    "uco3d_depth_ranges_train_v1/ranges_all_train.csv": "c581faf5065e2a5a69d712beb23eb8ba8596b1170021a3235ffd18a9219bcd85",
    "uco3d_mvs_eval_index_v1/val/triplets.csv": "df9900fdbb588589634728523e83ecef3b5999dddfa9ff49ef84bbe8779850ae",
    "uco3d_mvs_eval_index_v2/test/triplets.csv": "f2f45f58201c9532400908e6d280c10fcd636aa3c8f9764cbd9700852bb04f0c",
}
def sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for buf in iter(lambda: f.read(1024*1024), b""):
            h.update(buf)
    return h.hexdigest()

def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def inventory(root):
    require(root.is_dir(), f"Missing data root: {root}")
    rows = {}
    for p in sorted(root.glob("*/*/*")):
        if not p.is_dir() or not re.fullmatch(r"\d+-\d+-\d+", p.name):
            continue
        require(p.name not in rows, "Duplicate ID in " + str(root) + ": " + p.name)
        sizes = {n: (p/n).stat().st_size if (p/n).is_file() else 0 for n in REQUIRED}
        rows[p.name] = dict(sequence_id=p.name, supercategory=p.parent.parent.name,
                            category=p.parent.name, relative_path=p.relative_to(ROOT).as_posix(),
                            missing_or_empty=[n for n,v in sizes.items() if v<=0],
                            sizes=sizes)
    return rows

def read_metadata(db, ids):
    require(db.is_file(), f"Missing metadata: {db}")
    result = {}
    with sqlite3.connect(db.resolve().as_uri()+"?mode=ro", uri=True) as con:
        con.execute("PRAGMA query_only=ON")
        schema = {t:[r[1] for r in con.execute(f"PRAGMA table_info({t})")]
                  for t in ("sequence_annots","frame_annots")}
        for t in schema:
            require("sequence_name" in schema[t], f"{db}: unexpected schema {t}")
        require("category" in schema["sequence_annots"] and
                "frame_number" in schema["frame_annots"], "Unexpected metadata schema")
        for sid in ids:
            cats = con.execute("SELECT category FROM sequence_annots WHERE sequence_name=?",(sid,)).fetchall()
            frames = [r[0] for r in con.execute("SELECT frame_number FROM frame_annots WHERE sequence_name=? ORDER BY frame_number",(sid,))]
            result[sid] = dict(sequence_rows=len(cats), category=cats[0][0] if len(cats)==1 else None,
                               frames=frames, unique_frames=len(frames)==len(set(frames)))
    return result,schema

def binary_matches(a,b):
    # Exact bytes imply equal length; avoid hashing large files with different sizes.
    bysize = defaultdict(list)
    for sid,r in b.items():
        if r["sizes"]["rgb_video.mp4"]>0:
            bysize[r["sizes"]["rgb_video.mp4"]].append((sid,ROOT/r["relative_path"]/"rgb_video.mp4"))
    matches=[]; compared=0; cache={}
    def digest(p):
        if p not in cache: cache[p]=sha(p)
        return cache[p]
    for sid,r in a.items():
        size=r["sizes"]["rgb_video.mp4"]
        if size<=0:continue
        p=ROOT/r["relative_path"]/"rgb_video.mp4"
        for other,q in bysize.get(size,[]):
            if p==q:continue
            compared+=1
            if digest(p)==digest(q):matches.append([sid,other])
    return compared,matches

def main():
    for rel,expected in EXPECTED.items():
        require(sha(OUT/rel)==expected,"Frozen artifact changed: "+rel)
    split=load(OUT/"uco3d_mvs_split_v1.json")["split"]
    require({k:len(split[k]) for k in ("train","val","test","review")}==
            {"train":222,"val":28,"test":28,"review":14},"Unexpected split counts")
    all_ids=[sid for k in ("train","val","test","review") for sid in split[k]]
    require(len(set(all_ids))==292,"Original split not disjoint")
    plan=load(OUT/"uco3d_sequence_download_plan_v3.json")["sequences"]
    plan_ids={r["sequence_id"] for r in plan}
    require(len(plan)==len(plan_ids)==292 and plan_ids==set(all_ids),"Plan/split mismatch")
    a,b=inventory(DEBUG),inventory(TRAIN)
    print(f"DEBUG: {len(a)}; TRAINING ON DISK: {len(b)}",flush=True)
    overlap={k:sorted(set(a)&set(split[k])) for k in ("train","val","test","review")}
    extra=sorted(set(b)-set(all_ids))
    missing=sorted(set(all_ids)-set(b))
    print("EXTRA TRAINING IDS:",extra,flush=True)
    print("ID OVERLAP:",overlap,flush=True)
    compared,matches=binary_matches(a,b)
    within_compared,within_pairs=binary_matches(a,a)
    within_pairs=[list(t) for t in sorted({tuple(sorted(pair)) for pair in within_pairs if pair[0]!=pair[1]})]
    # Identify pre-existing same-byte RGB videos across the frozen split, too.
    # Not required for the extension preflight; original split is unchanged.
    print("METADATA: checking Debug IDs in both SQLite files",flush=True)
    dm,ds=read_metadata(DEBUG/"metadata.sqlite",a)
    fm,fs=read_metadata(TRAIN/"metadata.sqlite",a)
    rows=[]
    for sid,r in a.items():
        d,f=dm[sid],fm[sid]
        reasons=[]
        if r["missing_or_empty"]:reasons.append("missing_or_empty_media")
        if any(sid in ids for ids in overlap.values()):reasons.append("frozen_split_id_overlap")
        if sid in b:reasons.append("training_directory_id_overlap")
        if any(sid==x[0] for x in matches):reasons.append("exact_rgb_duplicate_training")
        if any(sid in x for x in within_pairs):reasons.append("exact_rgb_duplicate_debug")
        full_ok=(f["sequence_rows"]==1 and f["category"]==r["category"] and
                 bool(f["frames"]) and f["unique_frames"])
        debug_ok=(d["sequence_rows"]==1 and d["category"]==r["category"] and
                 bool(d["frames"]) and d["unique_frames"])
        if not full_ok:reasons.append("full_metadata_missing_or_incompatible")
        if not debug_ok:reasons.append("debug_metadata_missing_or_incompatible")
        if d["frames"]!=f["frames"]:reasons.append("annotation_frame_ids_differ")
        rows.append(dict(sequence_id=sid,supercategory=r["supercategory"],category=r["category"],
                         relative_path=r["relative_path"],required_media_ok=not r["missing_or_empty"],
                         missing_or_empty=r["missing_or_empty"],debug_metadata_frames=len(d["frames"]),
                         full_metadata_frames=len(f["frames"]),debug_metadata_category=d["category"],
                         full_metadata_category=f["category"],frame_ids_equal=d["frames"]==f["frames"],
                         debug_metadata_ok=debug_ok,full_metadata_ok=full_ok,
                         in_primary_categories=r["category"] in {v["category"] for v in b.values() if v["sequence_id"] in plan_ids},
                         ready_for_geometry_audit=not reasons,reasons=reasons))
    # Exact-file checks cannot identify re-encoded videos or the same physical object.
    report=dict(status="preflight_only",debug_sequences=len(a),training_dirs=len(b),
                original_split_counts={k:len(split[k]) for k in ("train","val","test","review")},
                original_plan_missing_on_disk=missing,extra_training_sequences=[b[s] for s in extra],
                debug_split_overlaps=overlap,debug_training_directory_overlap=sorted(set(a)&set(b)),
                debug_required_media_complete=sum(not r["missing_or_empty"] for r in a.values()),
                rgb_same_size_cross_pairs=compared,exact_rgb_duplicates_cross=matches,
                exact_rgb_duplicates_within_debug=within_pairs,
                debug_full_metadata_compatible=sum(r["full_metadata_ok"] for r in rows),
                matching_annotation_frame_lists=sum(r["frame_ids_equal"] for r in rows),
                primary_category_matches=[r["sequence_id"] for r in rows if r["in_primary_categories"]],
                ready_for_geometry_audit=sum(r["ready_for_geometry_audit"] for r in rows),
                blocked=[r for r in rows if not r["ready_for_geometry_audit"]],
                frozen_hashes=EXPECTED,metadata_schema_debug=ds,metadata_schema_full=fs,
                caveats="Inventory and annotation frame IDs only; not camera-value equivalence, decoding, geometric audit or physical object deduplication. Category matches are not a quality classification. No targets loaded. No original files modified.")
    DEST.mkdir(parents=True,exist_ok=True)
    path=DEST/"preflight.json"
    tmp=path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8");tmp.replace(path)
    path=DEST/"inventory.csv";tmp=path.with_suffix(".csv.tmp")
    with tmp.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ["sequence_id"])
        w.writeheader()
        for row in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,list) else v for k,v in row.items()})
    tmp.replace(path)
    print(json.dumps(report,indent=2,ensure_ascii=False))
    print("Reports:",DEST)
if __name__=="__main__":
    main()
