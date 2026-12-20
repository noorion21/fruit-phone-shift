# Can you trust your model outside the lab?

**Research question.** How much macro-F1 does a fruit and vegetable classifier trained on web images lose on real phone photos, and can it tell when it is unsure?

**Hypothesis (written before any experiment).** A fine-tuned ImageNet-pretrained ResNet18 will reach a higher phone-photo macro-F1 than a from-scratch CNN. However, both models will drop a lot from validation to phone photos, and the from-scratch model will drop more. Temperature scaling will lower ECE, and abstaining on low-confidence images will raise accuracy on the images the model does answer.

> **Status.** Done. The study uses **8 classes** with 29–43 phone photos each (284 in total), 3 seeds per model; results are in section 4.

## 0. Workflow

| Step | Where | What |
|---|---|---|
| 1 | `notebooks/01_build_test_set.ipynb` (Colab) | Upload phone photos batch by batch, with class, fruit ID, background, light and angle. The notebook removes metadata, skips duplicates, and writes `data/phone_test/metadata.csv`. |
| 2 | same notebook, *Freeze & push* | Write `data/phone_test/SHA256SUMS` and commit the test set **before any final training** (the commit time is the proof). |
| 3 | `notebooks/02_train_evaluate.ipynb` (Colab, T4 GPU) | Check the test set against `SHA256SUMS`, train 3 seeds × 2 models (plus the background-augmentation experiment), evaluate once, draw the failure gallery, run the demo, push the results. |

**Classes (8):** apple_green, apple_red, lemon, mandarin, orange, persimmon, pomegranate, tomato. Beet, onion and potato were planned but dropped before any test photos were taken, to keep the scope to fruit that could be photographed in time; this decision was made before training. The Fruits-360 folders for each class are listed in `configs/final.json`. Training is capped at 1,000 images per class and validation at 300 per class (seeded subsample), with class-balanced sampling.

---

## 1. Data

| Split | Source | Images | Licence |
|---|---|---|---|
| train | Fruits-360, 100×100, official `Training/` folders (≤ 1,000 per class) | 6,436 | CC BY-SA 4.0 |
| val (in-distribution) | Fruits-360, official `Test/` folders (≤ 300 per class) | 1,994 | CC BY-SA 4.0 |
| val_bg (synthetic) | the val images with fixed synthetic backgrounds; only to judge `--bg_aug` | 1,994 | derived, marked synthetic |
| phone test set (shifted) | own phone photos, Dec 2026, 18 physical fruits | 284 (29–43 per class) | own work |

*Source:* M. Oltean, Fruits-360, https://github.com/fruits-360/fruits-360-100x100 (commit `4a3e027`, Dec 14, 2026). Folders: listed per class in `configs/final.json`. The dataset is downloaded by `scripts/get_fruits360.sh` and is **not** re-hosted here. All images in the manifest are real (`synthetic` = 0); the only synthetic images are the backgrounds pasted on the fly by `--bg_aug` and the `val_bg` split, both marked synthetic.

**Duplicates.**
- `src/make_manifest.py` drops exact duplicates (MD5 hash) within and across splits; none were found.
- It also reports near-duplicates with a perceptual hash (dHash, Hamming distance ≤ 10). In the phone set it flagged 20 pairs, none of which leak, because every phone photo is in the test set and none is used for training or for any choice:
  - **Same class, same fruit** (`apple_red_001`~`002`, `apple_red_023`~`024`, `lemon_017`~`020`, `mandarin_024`~`026`): the same fruit shot twice from almost the same angle. They are kept. Their dependence is handled by the fruit-level (cluster) bootstrap in section 3.
  - **Different classes** (e.g. `apple_green_015`~`mandarin_016`, `orange_021`~`tomato_033`): false alarms. dHash compares coarse brightness patterns, so a round fruit centred on the same dark counter looks alike whatever the fruit is. The labels differ and each photo was checked by eye.

**Known limitation.** Each Fruits-360 folder is one fruit filmed while it rotates. As a result, the official train and test folders contain *the same physical fruit*, so the in-distribution validation score is optimistic. Several classes (green apple, persimmon, pomegranate) have only one Fruits-360 folder, so they cannot be split by object. This limitation is reported rather than hidden.

**Background-augmentation experiment (`--bg_aug`).** During training only, the near-white Fruits-360 background is replaced by a random synthetic one (colour, gradient and noise). This is a synthetic modification and is marked as such: the run variant is called `*_bgaug`, and the synthetic validation split `val_bg` contains the same val images with fixed synthetic backgrounds. Whether `--bg_aug` helps is judged on `val_bg`, never on the phone set.

**Preprocessing (one fixed rule for every split, never tuned on phone photos):**
1. Apply the EXIF rotation.
2. Take the centre square crop of the short side.
3. Resize to 96×96.
4. Normalise with ImageNet mean and std.

### Labelling rules

The ground truth is **what the item was sold as** (the shop label at purchase). Visual cues are used to check it.

| Class | Include | Exclude | Look-alike to watch | Examples |
|---|---|---|---|---|
| **apple_red** | whole apple, skin mostly (> 50%) red | cut or bitten apples | pomegranate, tomato | |
| **apple_green** | whole apple, skin mostly green or yellow-green | mostly yellow (Golden) apples | lemon | |
| **lemon** | whole yellow lemon, oval with pointed ends | lime, cut lemon | apple_green, orange | |
| **mandarin** | flattened shape, loose bumpy glossy peel, creases from the stem, red-orange; **clementines and tangerines count as mandarin** | peeled segments | orange, persimmon | `mandarin_001.jpg` |
| **orange** | round or slightly tall shape, firm fine-pored peel, small round stem scar, yellow-orange | blood-orange slices | mandarin, persimmon | `orange_001.jpg` |
| **persimmon** | smooth glossy orange-red skin, flat-round, with a 4-lobed calyx on top | dried persimmon | tomato, orange | |
| **pomegranate** | leathery red-pink rind with a crown-shaped calyx | opened pomegranate, loose seeds | apple_red, tomato | |
| **tomato** | regular-size red or maroon tomato, with or without stem | cherry tomatoes, yellow tomatoes, cut tomato | persimmon, apple_red | |

**Ambiguous cases (all classes):**
- If the purchase label is unknown and the visual cues disagree, the photo is **excluded** and listed in `data/excluded.csv` with the reason. The label is never guessed.
- If a person can still recognise the item (partly blurred, dark, partly hidden), the photo is **kept**, because that is a fair test. If even a person cannot tell what it is, it is excluded.
- Several items in one photo: kept only if they are all the same class; otherwise excluded.
- Stickers or brand labels on the fruit are kept and noted in `metadata.csv`, because they are a possible shortcut feature.

**Privacy.**
- Every photo is re-saved without metadata, which removes GPS location and the device model.
- No faces, names, receipts, addresses or order numbers appear in the photos. A hand holding the fruit is allowed; a face is not.
- Brand stickers on fruit are allowed, and are noted as a possible shortcut feature.

**Phone photo conditions** (`data/phone_test/metadata.csv`). Light: flash 99, kitchen evening 99, natural daylight 86. Background: dark granite counter 119, white board 108, held in the palm 57. Angle: top view 127, side view at about 60° 157. Fruits per class: green apple 4, red apple 3, tomato 3, lemon 2, mandarin 2, persimmon 2, orange 1, pomegranate 1.

---

## 2. Models and training

| | from-scratch baseline (`scratch_cnn`) | fine-tuned (`resnet18_ft`) |
|---|---|---|
| Architecture | 4 blocks of [Conv3×3-BN-ReLU]×2 + MaxPool (32→256 channels), global average pool, dropout 0.3, linear; 1.2 M parameters | torchvision ResNet18, ImageNet-1k weights, new linear head, all layers trained |
| Loss | cross-entropy | cross-entropy |
| Optimiser | AdamW, one-cycle LR, max 3e-3, wd 5e-4, 15 epochs | AdamW, one-cycle LR, max 5e-4, wd 1e-4, 6 epochs |
| Imbalance | class-balanced sampling (small classes have ~490 images, large ones 1,000) | same |
| Augmentation | random resized crop (0.5–1), flip, ±30° rotation, colour jitter | same |

Hyperparameters live in `configs/final.json`; batch size 128, input 96×96. All choices (epochs, temperature, abstention threshold) are made on **validation** data only. The phone set is passed through the final model once, only to save its predictions.

## 3. Evaluation protocol

- **Main metric:** macro-F1, reported as mean ± std over 3 seeds.
- **Main comparison:** `resnet18_ft − scratch_cnn` on phone photos, with a 95% paired bootstrap CI (10,000 resamples of the *same* phone photos; each resample averages over seeds).
- **Domain drop:** val macro-F1 − phone macro-F1, with a 95% CI. In each of 10,000 iterations, the val set and the phone set are resampled *independently*; the CI is the 2.5–97.5 percentiles of the differences.
- **Fruit-level robustness check (`*_cluster` fields in the report):** photos of the same physical fruit are not independent. Both CIs above are therefore recomputed with a stratified cluster bootstrap: within each class, whole fruits (`fruit_id` in `metadata.csv`) are drawn with replacement. Fruits per class in the phone set: apple_green 4, apple_red 3, tomato 3, lemon 2, mandarin 2, persimmon 2, orange 1, pomegranate 1. For orange and pomegranate the single fruit is always kept, so fruit-to-fruit variation in those classes is **not** captured; results for them describe one fruit, not the class. This check was added before the final training runs.
- **Calibration:** ECE (15 bins) and a reliability diagram, before and after temperature scaling. *T* is fitted by LBFGS on **val** logits only.
- **Selective prediction:** the threshold is the confidence at which the model answers 90% of the **val** images. It is then applied unchanged to phone photos, and the coverage-accuracy curve is plotted.

## 4. Final results (8 classes, 3 seeds per model)

Phone test set evaluated once, after all choices were fixed on validation. Commit order on GitHub: test set `37ce5e7` (19 Dec, 16:13 +05) → first training run 18:34 +05 (`results/experiment_log.csv`, UTC). Reports: `results/final_report_main.json`, `results/final_report_bgaug.json`. *Process note:* in Colab, an older copy of `evaluate.py` (without the fruit-level bootstrap) was used by mistake. The reports were then regenerated from the same saved predictions with the current script. No model was retrained. All point estimates, ECE and coverage values are identical; the photo-level bootstrap CIs moved by at most 0.001, because both bootstraps share one random-number stream.

**Headline: both models are near-perfect on web images and near chance on phone photos.**

| Model | Val macro-F1 | Phone macro-F1 | Domain drop, 95% CI (photo / fruit bootstrap) |
|---|---|---|---|
| Scratch CNN | 0.983 ± 0.008 | **0.141 ± 0.013** (0.129, 0.154, 0.140) | 0.842 [0.816, 0.870] / [0.801, 0.899] |
| ResNet18 fine-tuned | 0.987 ± 0.022 | **0.150 ± 0.028** (0.152, 0.177, 0.120) | 0.837 [0.807, 0.868] / [0.795, 0.890] |
| ResNet18 + synthetic backgrounds | 0.991 ± 0.008 | **0.132 ± 0.014** (0.137, 0.142, 0.116) | 0.860 [0.833, 0.888] / [0.818, 0.915] |

Chance-level macro-F1 for 8 classes is about 0.125. Mean ± std over 3 seeds; per-seed values in brackets.

**Main comparison (pre-registered): fine-tuned − scratch on phone macro-F1 = +0.009**, 95% paired bootstrap CI [−0.018, +0.036]; fruit-level CI [−0.018, +0.040]. The CI includes 0, so **the hypothesis that fine-tuning helps is not supported** on this test set.

**Calibration and selective prediction** (mean over 3 seeds; *T* fitted on val only):

| Model | *T* | ECE val, before → after | ECE phone, before → after | Threshold (90% val coverage) | Phone coverage | Phone acc. on answered / on all |
|---|---|---|---|---|---|---|
| Scratch CNN | 0.68 | 0.015 → 0.008 | 0.559 → **0.636** | 0.970 | 29% | 22% / 19% |
| ResNet18 fine-tuned | 0.65 | 0.011 → 0.006 | 0.549 → **0.637** | 0.983 | 14% | 33% / 21% |
| ResNet18 + synthetic bg | 0.39 | 0.014 → 0.003 | 0.612 → **0.732** | 0.997 | 43% | 21% / 19% |

**Negative result 1: temperature scaling made phone calibration worse for every model.** Validation is almost perfectly separable, so *T* < 1 and scaling sharpens every prediction. That helps in-distribution but adds over-confidence under the shift.

**Negative result 2: synthetic backgrounds did not help.** On the synthetic-background validation split (`val_bg`), the extra experiment looks like a success: scratch 0.54, ResNet18 0.968, ResNet18 + bg_aug **0.985**. On real phone photos it is slightly worse than plain fine-tuning: −0.018, photo CI [−0.039, +0.003], fruit-level CI [−0.038, −0.002]. Pasting fruit onto random backgrounds does not model the real shift; a synthetic check gave the wrong answer.

**Negative result 3: abstention barely helps.** The threshold chosen on validation is very high (0.97–0.997). ResNet18 then answers 14% of phone photos and is right on 33% of them, compared with 21% on all photos. Confidence does not separate right from wrong under this shift.

**Where it fails** (ResNet18, seed-averaged predictions; `results/final_resnet18_ft_per_photo.csv`, `results/figures/final_resnet18_ft_confusion.png`):
- **It collapses onto a few classes.** 114 of 284 photos are called *tomato* and 83 *red apple*. Accuracy per class: tomato 57%, red apple 45%, persimmon 26%, lemon 14%, green apple 11%, **mandarin, orange and pomegranate 0%**.
- **Accuracy by condition** (correct / photos): white background 28/108 (26%), dark counter 21/119 (18%), in palm 8/57 (14%); side views ("above 60°") 38/157 (24%), top views 19/127 (15%); indoor evening 24/99 (24%), flash 20/99 (20%), daylight 13/86 (15%). No single condition explains the drop: even on a white background, the condition closest to Fruits-360, accuracy is only 26%.
- **Failure gallery** (`results/figures/final_resnet18_ft_failures_by_cause.png`, causes in `results/failure_causes.csv`): 13 photos wrong in all 3 seeds, grouped by most likely cause: light 3, angle 3, background 3, look-alike class 4, label error 0. Groups were assigned by eye and are hypotheses, supported by the condition table above.

**Interpretation.** Fruits-360 shows each fruit centred, filling a 100×100 frame, on pure white, from the side. The models learned colour and that framing well enough for 0.98 on validation, but not what makes a mandarin a mandarin. Under real photos they fall back on colour ("red-orange round → tomato"). A validation set from the same source as training could not warn us: it chose a temperature and a threshold that both made things worse.

**Limitations.** One photographer, one kitchen, one phone. Orange and pomegranate come from a single fruit each, so their results describe one fruit, not the class (the fruit-level bootstrap cannot capture this). 284 photos give wide CIs for small differences. Fruits-360 validation contains the same physical fruit as training.

## 5. Reproduce

```bash
pip install -r requirements.txt
bash scripts/get_fruits360.sh configs/final.json
python src/make_manifest.py --config configs/final.json
for s in 0 1 2; do
  python src/train.py --config configs/final.json --model scratch_cnn --seed $s
  python src/train.py --config configs/final.json --model resnet18_ft --seed $s
  python src/train.py --config configs/final.json --model resnet18_ft --seed $s --bg_aug
done   # GPU (Colab T4)
python src/evaluate.py --config configs/final.json --models resnet18_ft resnet18_ft_bgaug && cp results/final_report.json results/final_report_bgaug.json
python src/evaluate.py --config configs/final.json --models scratch_cnn resnet18_ft && cp results/final_report.json results/final_report_main.json
python src/gallery.py  --config configs/final.json --model resnet18_ft
```

The same steps are in `notebooks/02_train_evaluate.ipynb`. Every run, including failed ones, is appended to `results/experiment_log.csv` together with its exact command. The saved val and phone logits for every run are in `results/predictions/`.

**Demo on a new photo:**
```bash
python src/predict.py --config configs/final.json --model resnet18_ft \
  --weights results/checkpoints/final_resnet18_ft_s0.pt --image path/to/photo.jpg
```
Trained weights (all 9 final runs, 251 MB): **https://github.com/noorion21/fruit-phone-shift/releases/tag/v1.0** (`weights_final.zip`; unzip into `results/`). Checkpoints are not committed to the repo.

Final runs: Google Colab, NVIDIA Tesla T4; torch 2.14.1+cu130, torchvision 0.29.1+cu130 (`results/environment_final.txt`). About 4.5 min per scratch run, 2 min per ResNet18 run. The failure gallery: `python src/failure_gallery.py --config configs/final.json --model resnet18_ft`.

**Reproduce a reported number from the saved predictions** (NumPy only, under a second, no GPU or weights): `python scripts/reproduce_number.py` (ResNet18 fine-tuned; add `--model scratch_cnn` or `--seed 1`). It recomputes macro-F1 per seed, the domain drop, *T*, ECE before and after scaling, the threshold and phone coverage from `results/predictions/*.csv`, and checks each against the report.

## 6. References

- He, K. et al. (2016). Deep residual learning for image recognition. *CVPR*.
- Guo, C. et al. (2017). On calibration of modern neural networks. *ICML*. (Temperature scaling, ECE.)
- Naeini, M. P. et al. (2015). Obtaining well calibrated probabilities using Bayesian binning. *AAAI*. (ECE.)
- Hendrycks, D. & Gimpel, K. (2017). A baseline for detecting misclassified and out-of-distribution examples in neural networks. *ICLR*.
- Geifman, Y. & El-Yaniv, R. (2017). Selective classification for deep neural networks. *NeurIPS*.
- Recht, B. et al. (2019). Do ImageNet classifiers generalize to ImageNet? *ICML*.
- Koh, P. W. et al. (2021). WILDS: A benchmark of in-the-wild distribution shifts. *ICML*.
- Efron, B. & Tibshirani, R. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
- Mureșan, H. & Oltean, M. (2018). Fruit recognition from images using deep learning. *Acta Univ. Sapientiae, Informatica*. (Fruits-360.)
- Ioffe, S. & Szegedy, C. (2015). Batch normalization. *ICML*.
- Loshchilov, I. & Hutter, F. (2019). Decoupled weight decay regularization (AdamW). *ICLR*.
