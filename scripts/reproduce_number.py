"""Recompute reported numbers from the SAVED predictions only (no GPU, no torch, a few seconds).

python scripts/reproduce_number.py                       # ResNet18 fine-tuned
python scripts/reproduce_number.py --model scratch_cnn
python scripts/reproduce_number.py --model resnet18_ft --seed 1

Reads results/predictions/final_<model>_s<seed>_{val,phone}.csv (logits saved by train.py),
recomputes macro-F1, the domain drop, temperature T, ECE before/after and the abstention
threshold, and checks each against results/final_report_*.json.
"""
import argparse, csv, json, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="resnet18_ft"); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
P = "results/predictions/final_{}_s{}_{}.csv"


def load(m, s, split):
    with open(P.format(m, s, split)) as f:
        r = list(csv.reader(f))
    head, rows = r[0], r[1:]
    classes = [h[len("logit_"):] for h in head if h.startswith("logit_")]
    L = np.array([[float(v) for v in row[3:]] for row in rows])
    y = np.array([classes.index(row[1]) for row in rows])
    return L, y, classes


def macro_f1(y, p, K):  # same definition as src/common.py
    f = []
    for c in range(K):
        tp = np.sum((p == c) & (y == c)); fp = np.sum((p == c) & (y != c)); fn = np.sum((p != c) & (y == c))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def softmax(L, T=1.0):
    z = L / T; z -= z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


def ece(p, y, bins=15):
    conf, pred, e = p.max(1), p.argmax(1), 0.0
    for lo, hi in zip(np.linspace(0, 1, bins + 1)[:-1], np.linspace(0, 1, bins + 1)[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return e


def nll(L, y, T): return -np.log(softmax(L, T)[np.arange(len(y)), y] + 1e-300).mean()


def fit_T(L, y):  # minimise validation NLL over log T (golden-section search; same objective as LBFGS)
    lo, hi, g = np.log(0.01), np.log(100.0), (np.sqrt(5) - 1) / 2
    for _ in range(200):
        a1, a2 = hi - g * (hi - lo), lo + g * (hi - lo)
        if nll(L, y, np.exp(a1)) < nll(L, y, np.exp(a2)): hi = a2
        else: lo = a1
    return float(np.exp((lo + hi) / 2))


rep_file = "results/final_report_bgaug.json" if a.model.endswith("bgaug") else "results/final_report_main.json"
rep = json.load(open(rep_file))[a.model]
K = None; fv, fp = [], []
for s in (0, 1, 2):
    Lv, yv, cl = load(a.model, s, "val"); Lp, yp, _ = load(a.model, s, "phone"); K = len(cl)
    fv.append(macro_f1(yv, Lv.argmax(1), K)); fp.append(macro_f1(yp, Lp.argmax(1), K))


def show(name, mine, reported):
    ok = "matches report" if abs(mine - reported) < 1e-3 else f"DIFFERS (report {reported:.4f})"
    print(f"  {name:<34} {mine:.4f}   {ok}")


print(f"{a.model}: recomputed from saved logits ({len(yv)} val, {len(yp)} phone images)")
for s in (0, 1, 2):
    show(f"val macro-F1, seed {s}", fv[s], rep["val_macro_f1_per_seed"][s])
    show(f"phone macro-F1, seed {s}", fp[s], rep["phone_macro_f1_per_seed"][s])
show("phone macro-F1, mean of 3 seeds", float(np.mean(fp)), rep["phone_macro_f1_mean"])
show("domain drop (val mean - phone mean)", float(np.mean(fv) - np.mean(fp)), rep["domain_drop"])

Lv, yv, _ = load(a.model, a.seed, "val"); Lp, yp, cl = load(a.model, a.seed, "phone")
c = rep["calibration_selective"][a.seed]; T = fit_T(Lv, yv)
print(f"seed {a.seed}: calibration and abstention (T fitted on validation only)")
show("temperature T", T, c["T"])
show("phone ECE before scaling", ece(softmax(Lp), yp), c["ece_phone_before"])
show("phone ECE after scaling", ece(softmax(Lp, T), yp), c["ece_phone_after"])
thr = float(np.quantile(softmax(Lv, T).max(1), 0.10)); keep = softmax(Lp, T).max(1) >= thr
show("threshold (keeps 90% of val)", thr, c["threshold"])
show("phone coverage", keep.mean(), c["phone_coverage"])
show("phone accuracy on answered", (softmax(Lp, T).argmax(1)[keep] == yp[keep]).mean(), c["phone_selective_acc"])
pred = Lp.argmax(1)
print(f"seed {a.seed}: phone predictions per class:", {cl[k]: int((pred == k).sum()) for k in range(len(cl))})
