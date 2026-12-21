"""Training curves for all final runs: train loss and validation macro-F1 per epoch.

python src/plot_training.py   -> results/figures/final_training_curves.png
Reads results/predictions/final_<variant>_s<seed>_history.json, written by train.py.
"""
import json, glob, os
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

V = [("scratch_cnn", "Scratch CNN", "#2F6FDB"), ("resnet18_ft", "ResNet18 fine-tuned", "#E8692E"),
     ("resnet18_ft_bgaug", "ResNet18 + synthetic bg", "#2A9D8F")]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for key, name, c in V:
    for s in (0, 1, 2):
        f = f"results/predictions/final_{key}_s{s}_history.json"
        if not os.path.exists(f): continue
        h = json.load(open(f)); e = [r["epoch"] for r in h]
        lab = name if s == 0 else None
        ax[0].plot(e, [r["train_loss"] for r in h], color=c, lw=1.6, alpha=.85, label=lab)
        ax[1].plot(e, [r["val_macro_f1"] for r in h], color=c, lw=1.6, alpha=.85, label=lab)
ax[0].set(title="Training loss (cross-entropy) per epoch", xlabel="epoch", ylabel="train loss")
ax[1].set(title="Validation macro-F1 per epoch (last epoch kept)", xlabel="epoch", ylabel="val macro-F1", ylim=(0, 1.02))
for a in ax: a.spines[["top", "right"]].set_visible(False); a.grid(alpha=.25)
ax[1].legend(frameon=False, loc="lower right"); fig.suptitle("All 9 final runs (3 seeds each; one line per seed)", x=0.01, ha="left")
fig.tight_layout(); out = "results/figures/final_training_curves.png"; fig.savefig(out, dpi=150); print("wrote", out)
