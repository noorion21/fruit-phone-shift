"""Build data/manifest_<name>.csv from the class config.

train/val : Fruits-360 (100x100, white background, CC BY-SA 4.0). Official Training folder -> train,
            official Test folder -> val (in-distribution).
phone     : your own photos in data/<phone_dir>/<class>/*.jpg  (the shifted test set).

Removes exact duplicates (MD5) inside and across splits, and reports near-duplicates (dHash).
Usage: python src/make_manifest.py --config configs/pilot.json
"""
import argparse, csv, glob, json, os, sys, itertools
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import file_md5, dhash, IMG_EXT

ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); a = ap.parse_args()
cfg = json.load(open(a.config))
rows, seen = [], {}
F360 = cfg["fruits360_root"]

def add(path, label, group, split, source):
    h = file_md5(path)
    if h in seen:                       # exact duplicate -> keep first occurrence only
        print(f"exact duplicate dropped: {path} == {seen[h]}"); return
    seen[h] = path
    rows.append(dict(path=path, label=label, group=group, split=split, source=source, synthetic=0))

rs = np.random.default_rng(0)
CAP = {"train": cfg.get("max_train_per_class"), "val": cfg.get("max_val_per_class")}
for label, folders in cfg["classes"].items():
    for split, sub in (("train", "Training"), ("val", "Test")):
        files = [(p, fo) for fo in folders for p in sorted(glob.glob(os.path.join(F360, sub, fo, "*")))]
        if not files:
            sys.exit(f"no Fruits-360 images for {label}/{sub}: run scripts/get_fruits360.sh --config {a.config}")
        if CAP[split] and len(files) > CAP[split]:   # seeded subsample, spread over all folders of the class
            files = [files[i] for i in sorted(rs.choice(len(files), CAP[split], replace=False))]
        for p, fo in files:
            # group = physical fruit (one Fruits-360 folder = one rotating fruit video)
            add(p, label, f"f360:{fo}", split, "Fruits-360 (Oltean), CC BY-SA 4.0")
    for p in sorted(glob.glob(os.path.join(cfg["phone_dir"], label, "*"))):
        if p.lower().endswith(IMG_EXT):
            add(p, label, f"phone:{os.path.basename(p)}", "phone", "own phone photo")

# near-duplicate report for the phone set (same object / same scene shots)
ph = [r for r in rows if r["split"] == "phone"]
H = {r["path"]: dhash(r["path"]) for r in ph}
for x, y in itertools.combinations(H, 2):
    d = int((H[x] != H[y]).sum())
    if d <= 10:
        print(f"near-duplicate (dHash {d}): {os.path.basename(x)} ~ {os.path.basename(y)}")

# the final test set must not reuse pilot photos
pilot = cfg.get("pilot_dir")
if pilot and os.path.isdir(pilot) and pilot != cfg["phone_dir"]:
    for q in glob.glob(os.path.join(pilot, "*", "*.jpg")):
        hq = dhash(q)
        for x, hx in H.items():
            if int((hq != hx).sum()) <= 5:
                print(f"WARNING: test photo {os.path.basename(x)} looks like pilot photo {os.path.basename(q)}")

out = cfg["manifest"]
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for s in ("train", "val", "phone"):
    sub = [r for r in rows if r["split"] == s]
    print(s, len(sub), {c: sum(r["label"] == c for r in sub) for c in cfg["classes"]})
print("wrote", out)
