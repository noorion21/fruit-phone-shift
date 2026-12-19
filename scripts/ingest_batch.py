"""Add a batch of phone photos to data/phone_test/ with labels (used when photos are sent in chat).
python scripts/ingest_batch.py --label orange --fruit orange_A --angle top --background "dark background" \
       --light "indoor evening" photo1.jpg photo2.jpg ...
Per-photo values can be given as comma lists matching the photo order (e.g. --angle top,left,right).
Removes all metadata, skips exact duplicates and pilot look-alikes, appends to metadata.csv."""
import argparse, csv, hashlib, os, glob, sys
import numpy as np
from PIL import Image, ImageOps
ANGLES = {"top", "right", "left", "above 60 deg"}
BACKGROUNDS = {"dark background", "white background", "in palm", "other"}
LIGHTS = {"indoor evening", "flashlight", "natural daylight"}
ap = argparse.ArgumentParser()
for k in ("label", "fruit", "angle", "background", "light"): ap.add_argument(f"--{k}", required=True)
ap.add_argument("--notes", default=""); ap.add_argument("files", nargs="+"); a = ap.parse_args()
n = len(a.files)
def per(v):
    v = v.split(","); assert len(v) in (1, n), f"{v}: give 1 value or {n}"; return v * n if len(v) == 1 else v
fruit, ang, bg, li, notes = per(a.fruit), per(a.angle), per(a.background), per(a.light), per(a.notes)
for x in ang: assert x in ANGLES, x
for x in bg: assert x in BACKGROUNDS, x
for x in li: assert x in LIGHTS, x
T = "data/phone_test"; META = f"{T}/metadata.csv"; os.makedirs(f"{T}/{a.label}", exist_ok=True)
F = ["file", "label", "fruit_id", "background", "light", "angle", "cause", "notes", "pixel_md5"]
if not os.path.exists(META): csv.writer(open(META, "w", newline="")).writerow(F)
known = {r["pixel_md5"]: r["file"] for r in csv.DictReader(open(META))}
def dh(im):
    w, h = im.size; s = min(w, h)
    g = np.asarray(im.crop(((w-s)//2, (h-s)//2, (w-s)//2+s, (h-s)//2+s)).convert("L").resize((9, 8)), dtype=np.int16)
    return (g[:, 1:] > g[:, :-1]).flatten()
pilot = {p: dh(Image.open(p)) for p in glob.glob("data/pilot_phone/*/*.jpg")}
same = {p: dh(Image.open(p)) for p in glob.glob(f"{T}/{a.label}/*.jpg")}
rows = []
for i, p in enumerate(a.files):
    im = ImageOps.exif_transpose(Image.open(p)).convert("RGB"); clean = Image.frombytes("RGB", im.size, im.tobytes())
    h = hashlib.md5(clean.tobytes()).hexdigest()
    if h in known: print("SKIP duplicate", p, "==", known[h]); continue
    d = dh(clean)
    if any((x != d).sum() <= 5 for x in pilot.values()): print("SKIP looks like a pilot photo:", p); continue
    near = [os.path.basename(q) for q, x in same.items() if (x != d).sum() <= 8]
    k = len(glob.glob(f"{T}/{a.label}/*.jpg")) + 1
    out = f"{T}/{a.label}/{a.label}_{k:03d}.jpg"
    clean.save(out, quality=92); known[h] = out; same[out] = d
    rows.append([os.path.basename(out), a.label, fruit[i], bg[i], li[i], ang[i], "",
                 (notes[i] + (f" near-duplicate of {near[0]}" if near else "")).strip(), h])
    print(f"{os.path.basename(out)}  {fruit[i]} | {ang[i]} | {bg[i]} | {li[i]}" + (f"  (near-dup of {near[0]})" if near else ""))
csv.writer(open(META, "a", newline="")).writerows(rows)
print(len(rows), "added;", a.label, "now has", len(glob.glob(f"{T}/{a.label}/*.jpg")))
