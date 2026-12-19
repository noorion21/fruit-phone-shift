"""Failure gallery grouped by cause.

python src/failure_gallery.py --config configs/final.json --model resnet18_ft
Reads results/failure_causes.csv (file, group, note). The groups were assigned by eye from
photos the model got wrong in every seed; each group is a hypothesis, supported by the
per-condition accuracy table, not proven by single photos.
Writes results/figures/<name>_<model>_failures_by_cause.png
"""
import argparse, csv, json, os, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from common import load_rgb, square_center_crop

ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--model", required=True)
a = ap.parse_args()
cfg = json.load(open(a.config)); name = cfg["name"]
per = {r["file"]: r for r in csv.DictReader(open(f"results/{name}_{a.model}_per_photo.csv"))}
causes = list(csv.DictReader(open("results/failure_causes.csv")))
groups = ["Light", "Angle", "Background", "Look-alike class", "Label error"]
counts = {g: sum(c["group"] == g for c in causes) for g in groups}
C = max(counts.values()); R = len(groups)
fig, axs = plt.subplots(R, C + 1, figsize=(2.5 * (C + 1), 3.0 * R), gridspec_kw=dict(width_ratios=[0.8] + [1] * C))
for r, g in enumerate(groups):
    row = [c for c in causes if c["group"] == g]
    axs[r, 0].axis("off"); axs[r, 0].text(0, 0.5, f"{g}\n({len(row)})", fontsize=12, weight="bold", va="center")
    for j in range(C):
        ax = axs[r, j + 1]; ax.axis("off")
        if j >= len(row):
            if j == 0 and not row:
                ax.text(0, 0.5, "none found among the 22 errors inspected\n(the most confident error per class and\nbackground); every label was also checked\non contact sheets when it was added",
                        fontsize=8, va="center", color="#666666")
            continue
        c = row[j]; p = per[c["file"]]
        im = square_center_crop(load_rgb(os.path.join(cfg["phone_dir"], p["true"], c["file"]))); im.thumbnail((300, 300))
        ax.imshow(im); ax.axis("on"); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_color("#dc3c3d"); s.set_linewidth(3)
        ax.set_title(f"true: {p['true']}\npred: {p['pred_mean']} ({float(p['conf_mean']):.2f})", fontsize=8, loc="left")
        ax.set_xlabel(c["note"], fontsize=6.5, wrap=True)
fig.suptitle(f"{a.model}: phone photos wrong in all 3 seeds, grouped by most likely cause", x=0.01, ha="left", fontsize=11)
fig.tight_layout(); out = f"results/figures/{name}_{a.model}_failures_by_cause.png"; fig.savefig(out, dpi=130); print("wrote", out)
