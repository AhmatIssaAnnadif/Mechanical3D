"""Freeze RGB foreground preparation only, after visual review of 100 sprinkler views."""
import argparse
import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

PRE = Path("outputs/skoltech3d_preflight_v1")
SOURCE = PRE / "sprinkler_cleanup_v1"
PROP = PRE / "sprinkler_propagation_v1"
OUT = PRE / "sprinkler_foreground_release_v1"
EXPECTED_MANIFEST = "635e829475b360a681ccaa13eb2cca3e5490a5a1f6cf7318fec02178ea6d74c5"
EXPECTED_CONFIG = "e5b918750ffaf3e3de9e0a005408c690650f429ef00b1cd4b0a8598838835c92"
EXPECTED_PROP_REPORT = "bf8f54e3152d8997fdebbaa8aa78b4673d77fadb6bf14508f501133b2c508c73"
FIXES = {62, 76, 77}
BORDERS = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 32}
W, H = 1184, 976

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def write(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")

def inspect_mask(path, size=(W, H)):
    with Image.open(path) as im:
        a = np.asarray(im)
    require(a.shape == (size[1], size[0]), f"Unexpected mask shape: {path}")
    require(np.isin(a, [0, 1, 255]).all(), f"Non-binary mask: {path}")
    m = a != 0
    require(m.any() and not m.all(), f"Empty/full mask: {path}")
    ys, xs = np.nonzero(m)
    box = [int(xs.min()), int(ys.min()), int(xs.max()-xs.min()+1),
           int(ys.max()-ys.min()+1)]
    border = [name for name, hit in [
        ("top", m[0].any()), ("bottom", m[-1].any()),
        ("left", m[:, 0].any()), ("right", m[:, -1].any())] if hit]
    return box, float(m.mean()), border

def self_test():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "test.png"
        a = np.zeros((12, 16), np.uint8)
        a[3:12, 4:9] = 255
        Image.fromarray(a).save(p)
        b, area, edges = inspect_mask(p, (16, 12))
        require(b == [4, 3, 5, 9] and edges == ["bottom"]
                and abs(area-45/192)<1e-12, "Mask inspection test")
        a[0,0] = 127
        Image.fromarray(a).save(p)
        try:
            inspect_mask(p, (16, 12))
        except RuntimeError:
            pass
        else:
            raise RuntimeError("Non-binary rejection test")
    print("FREEZE SELF TEST OK (bbox, area, border, binary mask)")

def build():
    source = SOURCE / "manifest.json"
    require(sha(source) == EXPECTED_MANIFEST, "Cleanup manifest changed")
    require(sha(PROP / "config.json") == EXPECTED_CONFIG, "Propagation config changed")
    require(sha(PROP / "report.json") == EXPECTED_PROP_REPORT, "Propagation report changed")
    rep = load(SOURCE / "report.json")
    require(rep["status"] == "targeted_cleanup_candidates_complete"
            and rep["manifest_sha256"] == EXPECTED_MANIFEST
            and rep["source_config_sha256"] == EXPECTED_CONFIG
            and rep["source_report_sha256"] == EXPECTED_PROP_REPORT
            and rep["reference_media_read"] is False
            and rep["views"] == 100 and rep["manual_anchors"] == 20
            and rep["automatic_candidates"] == 80
            and rep["corrected_candidates"] == 3
            and set(rep["border_views"]) == BORDERS, "Unexpected cleanup report")
    require({r["view"] for r in rep["fixes"]} == FIXES
            and all(r["status"] == "lower_components_removed" for r in rep["fixes"])
            and sum(r["pixels_removed"] for r in rep["fixes"]) == 81846,
            "Unexpected cleanup fixes")
    rows = load(source)
    require(len(rows) == 100 and {r["view"] for r in rows} == set(range(100)),
            "Missing or duplicated views")
    entries = []
    for r in sorted(rows, key=lambda r:r["view"]):
        v = r["view"]
        if v % 5 == 0:
            origin = "manual_anchor"
            path = PRE / "foreground_review_v1" / "scenes" / "large_sprinkler" / f"{v:04d}" / "mask.png"
            status = "human_mask_accepted"
        elif v in FIXES:
            origin = "targeted_cleanup_candidate"
            path = SOURCE / "masks" / f"{v:04d}.png"
            status = "candidate_review_pending"
        else:
            origin = "propagated_candidate"
            path = PROP / "new_candidates" / f"{v:04d}" / "mask.png"
            status = "candidate_review_pending"
        require(r["origin"] == origin and r["status"] == status
                and Path(r["path"]).resolve() == path.resolve(),
                f"Source identity mismatch {v:04d}")
        require(sha(path) == r["sha256"], f"Mask hash mismatch {v:04d}")
        box, area, edges = inspect_mask(path)
        require(box == r["box"] and abs(area-r["area"]) < 1e-12
                and edges == r["image_border"] and bool(edges) == (v in BORDERS),
                f"Mask metadata mismatch {v:04d}")
        entries.append(dict(r, path=path.as_posix(), scene="large_sprinkler",
            review_status="human_interactive" if v%5==0 else "visual_contact_sheet",
            review_scope="RGB preprocessing only",
            border_contact=bool(edges),
            truncation_status="undetermined" if edges else "not_assessed",
            strict_silhouette_constraint=False))
    counts = Counter(r["origin"] for r in entries)
    require(counts == {"manual_anchor":20, "propagated_candidate":77,
                       "targeted_cleanup_candidate":3}, "Origin count mismatch")
    manifest = dict(scene="large_sprinkler", working_size=[W,H],
        source_manifest_sha256=EXPECTED_MANIFEST, entries=entries,
        reference_media_read=False,
        limitations="Visual review is not pixel-level ground truth. Border contact is not confirmed truncation. Masks must not erase RGB or serve as strict geometric constraints.")
    return manifest, counts

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--freeze", action="store_true")
    group.add_argument("--verify", action="store_true")
    group.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    self_test()
    if args.self_test:
        return
    manifest, counts = build()
    def report(path):
        return dict(status="frozen_rgb_foreground_scene", scene="large_sprinkler",
            masks_verified=100, origins=dict(counts), border_contact_views=sorted(BORDERS),
            reference_media_read=False, geometry_validated=False, training_performed=False,
            source_manifest_sha256=EXPECTED_MANIFEST,
            source_cleanup_report_sha256=sha(SOURCE/"report.json"),
            manifest_sha256=sha(path), runner_sha256=sha(Path(__file__)),
            caveats=manifest["limitations"])
    if args.freeze and not OUT.exists():
        with tempfile.TemporaryDirectory(dir=PRE, prefix="freeze_sprinkler_") as tmp:
            stage = Path(tmp)/"result"
            stage.mkdir()
            write(stage/"manifest.json", manifest)
            write(stage/"report.json", report(stage/"manifest.json"))
            stage.rename(OUT)
    require(OUT.is_dir(), "No frozen output; use --freeze first")
    require(load(OUT/"manifest.json") == manifest, "Frozen manifest mismatch")
    expected = report(OUT/"manifest.json")
    require(load(OUT/"report.json") == expected, "Frozen report mismatch")
    print(json.dumps(expected, indent=2))
    print("REPORT:", OUT/"report.json")

if __name__ == "__main__":
    main()
