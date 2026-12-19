"""One-command demo: classify a new photo, with abstention.

python src/predict.py --config configs/pilot.json --model scratch_cnn \
    --weights results/checkpoints/pilot_orange_mandarin_scratch_cnn_s0.pt --image my_photo.jpg
Temperature and threshold are read from the evaluation report (both chosen on validation data).
"""
import argparse, json, os, sys
import torch
from torchvision import transforms as T
sys.path.insert(0, os.path.dirname(__file__))
from common import build_model, load_rgb, square_center_crop, IMAGENET_MEAN, IMAGENET_STD

ap = argparse.ArgumentParser()
for k in ("config", "model", "weights", "image"): ap.add_argument(f"--{k}", required=True)
a = ap.parse_args()
cfg = json.load(open(a.config)); classes = sorted(cfg["classes"]); S = cfg["img_size"]
rep = json.load(open(f"results/{cfg['name']}_report.json"))[a.model]["calibration_selective"][0]
base = "scratch_cnn" if a.model.startswith("scratch_cnn") else "resnet18_ft"   # variant -> architecture
m = build_model(base, len(classes), "none") if base == "resnet18_ft" else build_model(base, len(classes))
m.load_state_dict(torch.load(a.weights, map_location="cpu", weights_only=True)); m.eval()
x = T.Compose([T.Resize((S, S)), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])(square_center_crop(load_rgb(a.image)))
with torch.no_grad():
    p = torch.softmax(m(x[None]) / rep["T"], 1)[0]
conf, k = float(p.max()), int(p.argmax())
print({c: round(float(v), 3) for c, v in zip(classes, p)})
print(f"prediction: {classes[k]} ({conf:.2f})" if conf >= rep["threshold"]
      else f"ABSTAIN: confidence {conf:.2f} < threshold {rep['threshold']:.2f} (best guess {classes[k]})")
