"""Evaluate saved predictions. Never trains anything; reads results/predictions/*.csv.

For each model (all seeds):
  * macro-F1 on val and phone, mean +- std over seeds
  * domain drop (val - phone macro-F1) with 95% CI: val and phone resampled INDEPENDENTLY
  * ECE + reliability diagram before / after temperature scaling (T fitted on val only)
  * selective prediction: threshold chosen on val, coverage-accuracy curve on phone
If two models are given: paired bootstrap 95% CI of (model_b - model_a) phone macro-F1,
resampling the SAME phone photos for both models.
Robustness check (*_cluster fields): photos of the same physical fruit are not independent, so the
phone side is also resampled by fruit_id (whole fruits drawn with replacement, within each class).
A class photographed from one fruit only always keeps that fruit, so its fruit-to-fruit variance is
NOT captured; the README lists those classes.

Usage: python src/evaluate.py --config configs/final.json --models scratch_cnn resnet18_ft
"""
import argparse, csv, glob, json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from common import macro_f1, ece_score, fit_temperature, softmax_np, coverage_curve

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True); ap.add_argument("--models", nargs="+", required=True)
ap.add_argument("--B", type=int, default=10000); ap.add_argument("--target_coverage", type=float, default=0.90)
a = ap.parse_args()
cfg = json.load(open(a.config)); classes = sorted(cfg["classes"]); K = len(classes)
rng = np.random.default_rng(12345)
COL = {"blue": "#257de0", "orange": "#f47230", "ink": "#191919", "ink2": "#666666"}
os.makedirs("results/figures", exist_ok=True)


def load(model, split):
    runs = sorted(glob.glob(f"results/predictions/{cfg['name']}_{model}_s*_{split}.csv"))
    L, y, paths = [], None, None
    for r in runs:
        rows = list(csv.DictReader(open(r)))
        L.append(np.array([[float(x[f"logit_{c}"]) for c in classes] for x in rows]))
        y = np.array([classes.index(x["label"]) for x in rows]); paths = [x["path"] for x in rows]
    return np.stack(L), y, paths, [os.path.basename(r).split("_")[-2] for r in runs]


def mf1_seeds(L, y, idx=None):  # mean macro-F1 over seeds (optionally on a resample idx)
    if idx is None: idx = np.arange(len(y))
    return np.mean([macro_f1(y[idx], l[idx].argmax(1), K) for l in L])


def fruit_clusters(paths, y):
    """Per class, a list of index arrays, one per fruit_id (from <phone_dir>/metadata.csv)."""
    meta = os.path.join(cfg.get("phone_dir", "data/phone_test"), "metadata.csv")
    if not os.path.exists(meta): return None
    fid = {r["file"]: r.get("fruit_id", "") for r in csv.DictReader(open(meta))}
    ids = [fid.get(os.path.basename(p), "") for p in paths]
    if not all(ids): return None
    out = []
    for k in range(K):
        groups = {}
        for i in np.where(y == k)[0]: groups.setdefault(ids[i], []).append(i)
        out.append([np.array(g) for g in groups.values()])
    return out


def cluster_idx(cl):  # stratified cluster resample: within each class, draw fruits with replacement
    parts = []
    for groups in cl:
        if groups:
            parts += [groups[j] for j in rng.integers(0, len(groups), len(groups))]
    return np.concatenate(parts)


def ci(x): return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


report, phone_cache = {}, {}
for m in a.models:
    Lv, yv, _, seeds = load(m, "val"); Lp, yp, pp, _ = load(m, "phone")
    phone_cache[m] = (Lp, yp, pp)
    fv = [macro_f1(yv, l.argmax(1), K) for l in Lv]; fp = [macro_f1(yp, l.argmax(1), K) for l in Lp]
    # domain drop CI: independent resampling of val and phone
    nv, nph = len(yv), len(yp); drops = np.empty(a.B)
    for b in range(a.B):
        drops[b] = mf1_seeds(Lv, yv, rng.integers(0, nv, nv)) - mf1_seeds(Lp, yp, rng.integers(0, nph, nph))
    cl = fruit_clusters(pp, yp); dropc = None
    if cl is not None:
        dropc = np.empty(a.B)
        for b in range(a.B):
            dropc[b] = mf1_seeds(Lv, yv, rng.integers(0, nv, nv)) - mf1_seeds(Lp, yp, cluster_idx(cl))
    vb = []
    if glob.glob(f"results/predictions/{cfg['name']}_{m}_s*_val_bg.csv"):   # synthetic-background val (judges --bg_aug)
        Lb, yb, _, _ = load(m, "val_bg"); vb = [macro_f1(yb, l.argmax(1), K) for l in Lb]
    r = dict(seeds=seeds, val_macro_f1_per_seed=fv, phone_macro_f1_per_seed=fp,
             val_bg_macro_f1_per_seed=vb, val_bg_macro_f1_mean=float(np.mean(vb)) if vb else None,
             val_macro_f1_mean=float(np.mean(fv)), val_macro_f1_std=float(np.std(fv, ddof=1)) if len(fv) > 1 else 0.0,
             phone_macro_f1_mean=float(np.mean(fp)), phone_macro_f1_std=float(np.std(fp, ddof=1)) if len(fp) > 1 else 0.0,
             domain_drop=float(np.mean(fv) - np.mean(fp)), domain_drop_ci95=ci(drops),
             domain_drop_ci95_cluster=ci(dropc) if dropc is not None else None,
             phone_fruits_per_class={classes[k]: len(g) for k, g in enumerate(cl)} if cl is not None else None)

    # calibration + selective prediction per seed (T fitted on val only)
    cal, fig, ax = [], *plt.subplots(1, 2, figsize=(9, 4))
    for s, (lv, lp) in enumerate(zip(Lv, Lp)):
        T = fit_temperature(lv, yv)
        e = {k: ece_score(softmax_np(l, t), yy)[0] for k, (l, t, yy) in {
            "val_before": (lv, 1, yv), "val_after": (lv, T, yv), "phone_before": (lp, 1, yp), "phone_after": (lp, T, yp)}.items()}
        pv, pph = softmax_np(lv, T), softmax_np(lp, T)
        # threshold = confidence at which the VAL set keeps target_coverage of its images
        thr = float(np.quantile(pv.max(1), 1 - a.target_coverage))
        keep = pph.max(1) >= thr
        sel_acc = float((pph.argmax(1)[keep] == yp[keep]).mean()) if keep.any() else float("nan")
        cal.append(dict(seed=seeds[s], T=T, **{f"ece_{k}": v for k, v in e.items()}, threshold=thr,
                        phone_coverage=float(keep.mean()), phone_selective_acc=sel_acc,
                        phone_full_acc=float((pph.argmax(1) == yp).mean())))
        if s == 0:  # figures from the first seed
            for j, (t, col, lab) in enumerate(((1, COL["blue"], "before (T=1)"), (T, COL["orange"], f"after (T={T:.2f})"))):
                _, bins = ece_score(softmax_np(lp, t), yp, n_bins=10)
                xs = [(b[0] + b[1]) / 2 for b in bins if b[2] > 0]; acc = [b[3] for b in bins if b[2] > 0]
                ax[0].bar(np.array(xs) + (j - 0.5) * 0.04, acc, width=0.04, color=col, label=lab)
            ax[0].plot([0, 1], [0, 1], "--", color=COL["ink2"], lw=1)
            ax[0].set(xlabel="confidence", ylabel="accuracy", title=f"{m}: reliability on phone photos", xlim=(0, 1), ylim=(0, 1))
            ax[0].legend(frameon=False)
            for t, col, lab, lw in ((1, COL["blue"], "before", 5), (T, COL["orange"], "after temp. scaling", 2)):
                cov, acc, _ = coverage_curve(softmax_np(lp, t), yp)
                ax[1].plot(cov, acc, color=col, lw=lw, label=lab)
            ax[1].text(0.02, 0.14, "T > 0 keeps the confidence ranking,\nso both curves coincide", color=COL["ink2"], fontsize=8)
            ax[1].axvline(keep.mean(), color=COL["ink2"], lw=1, ls=":")
            ax[1].text(keep.mean(), 0.05, f" val-chosen\n threshold {thr:.2f}", color=COL["ink2"], fontsize=8)
            ax[1].set(xlabel="coverage (fraction answered)", ylabel="accuracy on answered",
                      title="selective prediction (phone)", xlim=(0, 1.02), ylim=(0, 1.02)); ax[1].legend(frameon=False)
            for x in ax: x.spines[["top", "right"]].set_visible(False)
            fig.tight_layout(); fig.savefig(f"results/figures/{cfg['name']}_{m}_calibration.png", dpi=150); plt.close(fig)
    r["calibration_selective"] = cal
    # error list (first seed) for the failure gallery
    p0 = softmax_np(Lp[0], cal[0]["T"])
    r["phone_errors_seed0"] = [dict(file=os.path.basename(pp[i]), true=classes[yp[i]], pred=classes[p0[i].argmax()],
                                    conf=round(float(p0[i].max()), 3)) for i in range(len(yp)) if p0[i].argmax() != yp[i]]
    report[m] = r

if len(a.models) == 2:   # main comparison: paired bootstrap over the same phone photos
    A, Bm = a.models; (La, y, _), (Lb, _, _) = phone_cache[A], phone_cache[Bm]; n = len(y); d = np.empty(a.B)
    for b in range(a.B):
        idx = rng.integers(0, n, n); d[b] = mf1_seeds(Lb, y, idx) - mf1_seeds(La, y, idx)
    cl = fruit_clusters(phone_cache[A][2], y); dc = None
    if cl is not None:
        dc = np.empty(a.B)
        for b in range(a.B):
            idx = cluster_idx(cl); dc[b] = mf1_seeds(Lb, y, idx) - mf1_seeds(La, y, idx)
    report["main_comparison"] = dict(diff=f"{Bm} - {A} (phone macro-F1, mean over seeds)",
                                     point=float(mf1_seeds(Lb, y) - mf1_seeds(La, y)), ci95=ci(d), B=a.B,
                                     ci95_cluster=ci(dc) if dc is not None else None)

out = f"results/{cfg['name']}_report.json"; json.dump(report, open(out, "w"), indent=1)
print(json.dumps(report, indent=1)); print("wrote", out)
