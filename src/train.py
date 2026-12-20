"""Train one model with one seed, save val + phone logits, append a row to the experiment log.

Usage: python src/train.py --config configs/final.json --model scratch_cnn --seed 0
Models: scratch_cnn (from-scratch baseline) | resnet18_ft (ImageNet-pretrained, fine-tuned)
The phone set is only passed through the final model to SAVE logits; nothing is selected on it.
"""
import argparse, csv, json, os, sys, time, platform
import numpy as np, torch, torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms as T
sys.path.insert(0, os.path.dirname(__file__))
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True); ap.add_argument("--model", required=True)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--no_aug", action="store_true")
ap.add_argument("--bg_aug", action="store_true", help="random synthetic backgrounds on training images")
ap.add_argument("--pretrained_path", default=None); ap.add_argument("--note", default="")
a = ap.parse_args()
cfg = json.load(open(a.config)); hp = cfg[a.model]; S = cfg["img_size"]
set_seed(a.seed); torch.set_num_threads(max(1, os.cpu_count() or 1))
dev = "cuda" if torch.cuda.is_available() else "cpu"
classes = sorted(cfg["classes"]); rows = read_manifest(cfg["manifest"])
split = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "phone")}

norm = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
aug = T.Compose([T.RandomResizedCrop(S, scale=(0.5, 1.0)), T.RandomHorizontalFlip(), T.RandomRotation(30),
                 T.ColorJitter(0.4, 0.4, 0.3, 0.03), T.ToTensor(), norm])
plain = T.Compose([T.Resize((S, S)), T.ToTensor(), norm])
DS = BgDataset if a.bg_aug else ImageListDataset
train_ds = DS(split["train"], classes, plain if a.no_aug else aug)

# class-balanced sampling (orange has ~4x more training images than mandarin)
lab = np.array([classes.index(r["label"]) for r in split["train"]])
w = 1.0 / np.bincount(lab)[lab]
g = torch.Generator().manual_seed(a.seed)
sampler = WeightedRandomSampler(torch.tensor(w), len(w), replacement=True, generator=g)
tl = DataLoader(train_ds, batch_size=cfg["batch_size"], sampler=sampler, num_workers=2,
                worker_init_fn=lambda i: np.random.seed(a.seed * 100 + i))

model = build_model(a.model, len(classes), a.pretrained_path).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
sched = torch.optim.lr_scheduler.OneCycleLR(opt, hp["lr"], total_steps=hp["epochs"] * len(tl))
lossf = nn.CrossEntropyLoss()


@torch.no_grad()
def logits_of(rs, bg=False):
    model.eval(); out = []
    ds = BgDataset(rs, classes, plain, fixed=True, seed=777) if bg else ImageListDataset(rs, classes, plain)
    for x, _, _ in DataLoader(ds, batch_size=64, num_workers=2):
        out.append(model(x.to(dev)).cpu())
    return torch.cat(out).numpy()


variant = a.model + ("_noaug" if a.no_aug else "") + ("_bgaug" if a.bg_aug else "")
run_id = f"{cfg['name']}_{variant}_s{a.seed}"
t0, hist = time.time(), []
for ep in range(hp["epochs"]):
    model.train(); tot = 0
    for x, y, _ in tl:
        x, y = x.to(dev), y.to(dev)
        loss = lossf(model(x), y); opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item()
    vl = logits_of(split["val"]); yv = np.array([classes.index(r["label"]) for r in split["val"]])
    vf1 = macro_f1(yv, vl.argmax(1), len(classes))
    hist.append(dict(epoch=ep + 1, train_loss=tot / len(tl), val_macro_f1=vf1)); print(hist[-1], flush=True)

os.makedirs("results/predictions", exist_ok=True); os.makedirs("results/checkpoints", exist_ok=True)
torch.save(model.state_dict(), f"results/checkpoints/{run_id}.pt")
for s in ("val", "val_bg", "phone"):
    # val_bg = val images with fixed synthetic backgrounds (synthetic; used only to judge --bg_aug)
    rs = split["val" if s == "val_bg" else s]
    lg = logits_of(rs, bg=(s == "val_bg"))
    with open(f"results/predictions/{run_id}_{s}.csv", "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["path", "label", "group"] + [f"logit_{c}" for c in classes])
        for r, l in zip(rs, lg):
            wr.writerow([r["path"], r["label"], r["group"]] + [f"{v:.6f}" for v in l])

log = "results/experiment_log.csv"; new = not os.path.exists(log)
with open(log, "a", newline="") as f:
    wr = csv.writer(f)
    if new:
        wr.writerow(["run_id", "date", "model", "variant", "seed", "augment", "epochs", "lr", "weight_decay", "img_size",
                     "final_val_macro_f1", "train_seconds", "device", "torch", "status", "note", "command"])
    wr.writerow([run_id, time.strftime("%Y-%m-%d %H:%M"), a.model, variant, a.seed, not a.no_aug, hp["epochs"], hp["lr"],
                 hp["weight_decay"], S, f"{hist[-1]['val_macro_f1']:.4f}", int(time.time() - t0),
                 f"{dev} ({platform.processor() or platform.machine()})", torch.__version__, "ok", a.note,
                 "python " + " ".join(sys.argv)])
json.dump(hist, open(f"results/predictions/{run_id}_history.json", "w"), indent=1)
print("done", run_id, f"{time.time() - t0:.0f}s")
