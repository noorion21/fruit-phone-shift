"""Per-photo results on the phone set + failure gallery + confusion matrix.

python src/gallery.py --config configs/final.json --model resnet18_ft [--errors_only]
Uses the saved phone predictions of every seed, the temperature fitted on val (from the report),
and data/<phone_dir>/metadata.csv (background / light / angle / fruit_id) if it exists.
Writes results/figures/<name>_<model>_gallery.png, _confusion.png and results/<name>_<model>_per_photo.csv
"""
import argparse, csv, glob, json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from common import softmax_np, load_rgb, square_center_crop

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True); ap.add_argument("--model", required=True)
ap.add_argument("--errors_only", action="store_true"); ap.add_argument("--cols", type=int, default=5)
a = ap.parse_args()
cfg = json.load(open(a.config)); classes = sorted(cfg["classes"]); name = cfg["name"]
rep = json.load(open(f"results/{name}_report.json"))[a.model]["calibration_selective"]
runs = sorted(glob.glob(f"results/predictions/{name}_{a.model}_s*_phone.csv"))
meta = {}
mp = os.path.join(cfg["phone_dir"], "metadata.csv")
if os.path.exists(mp):
    meta = {r["file"]: r for r in csv.DictReader(open(mp))}

P, rows = [], None
for r, c in zip(runs, rep):
    rows = list(csv.DictReader(open(r)))
    L = np.array([[float(x[f"logit_{k}"]) for k in classes] for x in rows])
    P.append(softmax_np(L, c["T"]))
P = np.stack(P)                      # seeds x photos x classes (temperature-scaled)
thr = float(np.mean([c["threshold"] for c in rep]))
y = np.array([classes.index(x["label"]) for x in rows])
pm = P.mean(0)                       # seed-averaged probabilities, used for the picture

out = []
for i, x in enumerate(rows):
    f = os.path.basename(x["path"]); preds = [classes[p.argmax()] for p in P[:, i]]
    m = meta.get(f, {})
    out.append(dict(file=f, true=x["label"], pred_mean=classes[pm[i].argmax()], conf_mean=round(float(pm[i].max()), 3),
                    seeds_correct=f"{sum(p == x['label'] for p in preds)}/{len(preds)}",
                    preds_per_seed=" ".join(preds), abstain=bool(pm[i].max() < thr),
                    background=m.get("background", ""), light=m.get("light", ""), angle=m.get("angle", ""),
                    fruit_id=m.get("fruit_id", ""), cause=m.get("cause", "")))
with open(f"results/{name}_{a.model}_per_photo.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)

show = [i for i, o in enumerate(out) if (o["pred_mean"] != o["true"] or not a.errors_only)]
n, C = len(show), a.cols; R = int(np.ceil(n / C))
fig, axs = plt.subplots(R, C, figsize=(C * 2.6, R * 3.9 + 0.5)); axs = np.atleast_1d(axs).ravel()
for ax in axs: ax.axis("off")
for ax, i in zip(axs, show):
    o = out[i]; ok = o["pred_mean"] == o["true"]
    im = square_center_crop(load_rgb(rows[i]["path"])); im.thumbnail((300, 300)); ax.imshow(im)
    col = "#008a17" if ok else "#dc3c3d"
    for s in ax.spines.values(): s.set_visible(True); s.set_color(col); s.set_linewidth(4)
    ax.axis("on"); ax.set_xticks([]); ax.set_yticks([])
    tag = " · ".join(t for t in (o["background"], o["light"], o["angle"]) if t)
    ax.set_title(f"{'✓' if ok else '✗'} {o['file']}\ntrue: {o['true']}\npred: {o['pred_mean']} ({o['conf_mean']:.2f})"
                 f"{'  ABSTAIN' if o['abstain'] else ''}\nseeds right: {o['seeds_correct']}" + (f"\n{tag}" if tag else ""),
                 fontsize=8, color="#191919", loc="left")
acc = np.mean([o["pred_mean"] == o["true"] for o in out])
fig.suptitle(f"{a.model} on {cfg['phone_dir']}: {acc:.0%} correct (seed-averaged, temperature-scaled). "
             f"Green = correct, red = wrong.", fontsize=10, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / (R * 3.9 + 0.5)), h_pad=1.5); fig.savefig(f"results/figures/{name}_{a.model}_gallery.png", dpi=130); plt.close(fig)

# confusion matrix, summed over seeds
cm = np.zeros((len(classes), len(classes)), int)
for p in P:
    for t, q in zip(y, p.argmax(1)): cm[t, q] += 1
fig, ax = plt.subplots(figsize=(1 + 0.6 * len(classes), 0.8 + 0.6 * len(classes)))
ax.imshow(cm, cmap="Blues")
for i in range(len(classes)):
    for j in range(len(classes)):
        ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "#191919", fontsize=9)
ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right"); ax.set_yticks(range(len(classes)), classes)
ax.set(xlabel="predicted", ylabel="true", title=f"{a.model}: phone confusion (all seeds)")
fig.tight_layout(); fig.savefig(f"results/figures/{name}_{a.model}_confusion.png", dpi=150); plt.close(fig)
print(json.dumps(out, indent=1)); print("accuracy (seed-averaged):", round(float(acc), 3), "threshold:", round(thr, 4))
