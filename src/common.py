"""Shared code: data loading, transforms, models, metrics.

Everything here is deterministic given a seed.
"""
import csv, hashlib, json, os, random, glob
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image, ImageOps
from torch.utils.data import Dataset

IMG_EXT = (".jpg", ".jpeg", ".png")
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


# ----------------------------------------------------------------------------- data
def read_manifest(path):
    """CSV with columns: path,label,group,split,source,synthetic"""
    with open(path) as f:
        return list(csv.DictReader(f))


def load_rgb(path):
    """Open an image, apply the EXIF rotation, drop all metadata."""
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return im


def square_center_crop(im):
    """Fixed rule for every image (train, val, phone): center square crop of the short side.
    Chosen before looking at any phone-set result; never tuned on the test set."""
    w, h = im.size; s = min(w, h)
    return im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))


class ImageListDataset(Dataset):
    def __init__(self, rows, classes, transform):
        self.rows, self.transform = rows, transform
        self.cls2idx = {c: i for i, c in enumerate(classes)}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        im = square_center_crop(load_rgb(r["path"]))
        return self.transform(im), self.cls2idx[r["label"]], i


def file_md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def dhash(path, size=8):
    g = np.asarray(square_center_crop(load_rgb(path)).convert("L").resize((size + 1, size)), dtype=np.int16)
    return (g[:, 1:] > g[:, :-1]).flatten()


# ----------------------------------------------------------------------------- models
class SmallCNN(nn.Module):
    """From-scratch baseline: 4 conv blocks (Conv-BN-ReLU x2 + MaxPool), global avg pool, dropout, linear."""

    def __init__(self, num_classes, width=32, p_drop=0.3):
        super().__init__()
        chans, layers, c_in = [width, width * 2, width * 4, width * 8], [], 3
        for c in chans:
            layers += [nn.Conv2d(c_in, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
                       nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
                       nn.MaxPool2d(2)]
            c_in = c
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(p_drop), nn.Linear(c_in, num_classes))

    def forward(self, x):
        return self.head(self.features(x))


def build_model(name, num_classes, pretrained_path=None):
    if name == "scratch_cnn":
        return SmallCNN(num_classes)
    if name == "resnet18_ft":
        import torchvision
        if pretrained_path == "none":   # architecture only (weights loaded afterwards, e.g. in predict.py)
            m = torchvision.models.resnet18()
        elif pretrained_path:  # local, safe (zip-format) state dict
            m = torchvision.models.resnet18()
            m.load_state_dict(torch.load(pretrained_path, map_location="cpu", weights_only=True))
        else:                # downloads ImageNet-1k weights (works on Colab / Kaggle)
            m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    raise ValueError(name)


# ----------------------------------------------------------------------------- metrics
def macro_f1(y, p, n_classes):
    f1s = []
    for c in range(n_classes):
        tp = np.sum((p == c) & (y == c)); fp = np.sum((p == c) & (y != c)); fn = np.sum((p != c) & (y == c))
        f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s))


def ece_score(probs, y, n_bins=15):
    conf, pred = probs.max(1), probs.argmax(1)
    edges, ece, rows = np.linspace(0, 1, n_bins + 1), 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() == 0:
            rows.append((lo, hi, 0, np.nan, np.nan)); continue
        acc, c = (pred[m] == y[m]).mean(), conf[m].mean()
        ece += m.mean() * abs(acc - c); rows.append((lo, hi, int(m.sum()), acc, c))
    return float(ece), rows


def fit_temperature(logits, y):
    """Temperature scaling (Guo et al., 2017). Fit ONLY on validation logits."""
    lg, yt = torch.tensor(logits, dtype=torch.float64), torch.tensor(y)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad(); loss = F.cross_entropy(lg / log_t.exp(), yt); loss.backward(); return loss
    opt.step(closure)
    return float(log_t.detach().exp())


def softmax_np(logits, T=1.0):
    z = logits / T; z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


def coverage_curve(probs, y):
    conf = probs.max(1); correct = probs.argmax(1) == y
    order = np.argsort(-conf); cs = np.cumsum(correct[order])
    n = np.arange(1, len(y) + 1)
    return n / len(y), cs / n, conf[order]   # coverage, selective accuracy, threshold at that coverage


# ----------------------------------------------------------------------------- background replacement
def replace_background(im, rng, thr=230):
    """Fruits-360 photos have a near-white background. Replace those pixels with a random
    synthetic background (solid colour + gradient + noise) so the model cannot rely on 'white = context'.
    Used (1) as an optional TRAINING augmentation (--bg_aug) and (2) to build the 'val_bg' split
    (seeded, marked synthetic) on which that option is judged. Never applied to phone photos."""
    a = np.asarray(im).astype(np.int16)
    mask = (a.min(2) > thr)[..., None]
    h, w = a.shape[:2]
    base = rng.integers(0, 256, 3)
    gx = np.linspace(-1, 1, w)[None, :, None] * rng.integers(-60, 61, 3)
    gy = np.linspace(-1, 1, h)[:, None, None] * rng.integers(-60, 61, 3)
    bg = base + gx + gy + rng.normal(0, rng.uniform(2, 25), (h, w, 3))
    out = np.where(mask, np.clip(bg, 0, 255), a).astype(np.uint8)
    return Image.fromarray(out)


class BgDataset(ImageListDataset):
    """Same as ImageListDataset but replaces white backgrounds. fixed=True -> same background per index (val_bg)."""

    def __init__(self, rows, classes, transform, fixed=False, seed=0):
        super().__init__(rows, classes, transform); self.fixed, self.seed = fixed, seed

    def __getitem__(self, i):
        r = self.rows[i]
        rng = np.random.default_rng(self.seed * 1_000_003 + i) if self.fixed else np.random.default_rng()
        im = replace_background(square_center_crop(load_rgb(r["path"])), rng)
        return self.transform(im), self.cls2idx[r["label"]], i
