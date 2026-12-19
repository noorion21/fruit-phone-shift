# Can you trust your model outside the lab?

**Research question.** How much macro-F1 does a fruit and vegetable classifier trained on web images lose on real phone photos, and can it tell when it is unsure?

**Hypothesis (written before any experiment).** A fine-tuned ImageNet-pretrained ResNet18 will reach a higher phone-photo macro-F1 than a from-scratch CNN. However, both models will drop a lot from validation to phone photos, and the from-scratch model will drop more. Temperature scaling will lower ECE, and abstaining on low-confidence images will raise accuracy on the images the model does answer.

> **Status.** The pilot (2 classes, 13 photos) is done; its results are in section 4. The final study uses **8 classes** with 29–43 phone photos each (284 in total). The 13 pilot photos in `data/pilot_phone/` were used to test the pipeline, so they will **never** be part of the final test set. The tools enforce this: both the upload notebook and `make_manifest.py` reject any photo that looks like a pilot photo.

## 0. Workflow

| Step | Where | What |
|---|---|---|
| 1 | `notebooks/01_build_test_set.ipynb` (Colab) | Upload phone photos batch by batch, with class, fruit ID, background, light and angle. The notebook removes metadata, skips duplicates and pilot photos, and writes `data/phone_test/metadata.csv`. |
| 2 | same notebook, *Freeze & push* | Write `data/phone_test/SHA256SUMS` and commit the test set **before any final training** (the commit time is the proof). |
| 3 | `notebooks/02_train_evaluate.ipynb` (Colab, T4 GPU) | Check the test set against `SHA256SUMS`, train 3 seeds × 2 models (plus the background-augmentation experiment), evaluate once, draw the failure gallery, run the demo, push the results. |

**Classes (8):** apple_green, apple_red, lemon, mandarin, orange, persimmon, pomegranate, tomato. Beet, onion and potato were planned but dropped before any test photos were taken, to keep the scope to fruit that could be photographed in time; this decision was made before training. The Fruits-360 folders for each class are listed in `configs/final.json`. Training is capped at 1,000 images per class and validation at 300 per class (seeded subsample), with class-balanced sampling.

---

## 1. Data

| Split | Source | Images | Licence |
|---|---|---|---|
| train | Fruits-360, 100×100, official `Training/` folders | 2,387 (mandarin 490, orange 1,897) | CC BY-SA 4.0 |
| val (in-distribution) | Fruits-360, official `Test/` folders | 794 (mandarin 166, orange 628) | CC BY-SA 4.0 |
| pilot phone set (shifted) | own iPhone photos, Dec 2026 | 13 (mandarin 6, orange 7) | own work |

*Source:* M. Oltean, Fruits-360, https://github.com/fruits-360/fruits-360-100x100 (commit `4a3e027`, Dec 14, 2026). Folders: listed per class in `configs/final.json` (the pilot used `Orange 1–3` and `Mandarine 1`). The dataset is downloaded by `scripts/get_fruits360.sh` and is **not** re-hosted here. No synthetic images are used; the `synthetic` column in the manifest is 0 for every row.

**Duplicates.**
- `src/make_manifest.py` drops exact duplicates (MD5 hash) within and across splits; none were found.
- It also reports near-duplicates with a perceptual hash (dHash, Hamming distance ≤ 10). In the pilot it flagged `mandarin_5191` ~ `mandarin_5192`: the same fruit, same table, almost the same framing.
- In the final phone set it flagged 20 pairs, none of which leak, because every phone photo is in the test set and none is used for training or for any choice:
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

The ground truth is **what the item was sold as** (the shop label at purchase). Visual cues are used to check it. The examples column will be filled with test-set file names once the photos are collected.

| Class | Include | Exclude | Look-alike to watch | Examples |
|---|---|---|---|---|
| **apple_red** | whole apple, skin mostly (> 50%) red | cut or bitten apples | pomegranate, tomato | |
| **apple_green** | whole apple, skin mostly green or yellow-green | mostly yellow (Golden) apples | lemon | |
| **lemon** | whole yellow lemon, oval with pointed ends | lime, cut lemon | apple_green, orange | |
| **mandarin** | flattened shape, loose bumpy glossy peel, creases from the stem, red-orange; **clementines and tangerines count as mandarin** | peeled segments | orange, persimmon | `mandarin_5200.jpg`, `mandarin_5186.jpg` (pilot) |
| **orange** | round or slightly tall shape, firm fine-pored peel, small round stem scar, yellow-orange | blood-orange slices | mandarin, persimmon | `orange_5187.jpg`, `orange_5196.jpg` (pilot) |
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

**Pilot photo conditions.** Three backgrounds (dark wood table, dark stone counter, light speckled counter, plus white napkins), indoor artificial light with hard shadows, top-down and 45° angles, and one hand-held shot. Both classes appear on every background, so background alone cannot give the answer.

---

## 2. Models and training

| | from-scratch baseline (`scratch_cnn`) | fine-tuned (`resnet18_ft`) |
|---|---|---|
| Architecture | 4 blocks of [Conv3×3-BN-ReLU]×2 + MaxPool (32→256 channels), global average pool, dropout 0.3, linear; 1.2 M parameters | torchvision ResNet18, ImageNet-1k weights, new linear head, all layers trained |
| Loss | cross-entropy | cross-entropy |
| Optimiser | AdamW, one-cycle LR, max 3e-3, wd 5e-4, 8 epochs | AdamW, one-cycle LR, max 5e-4, wd 1e-4, 5 epochs |
| Imbalance | class-balanced sampling (orange has ~4× more images) | same |
| Augmentation | random resized crop (0.5–1), flip, ±30° rotation, colour jitter | same |

Hyperparameters live in `configs/pilot.json`. All choices (epochs, temperature, abstention threshold) are made on **validation** data only. The phone set is passed through the final model once, only to save its predictions.

## 3. Evaluation protocol

- **Main metric:** macro-F1, reported as mean ± std over 3 seeds.
- **Main comparison:** `resnet18_ft − scratch_cnn` on phone photos, with a 95% paired bootstrap CI (10,000 resamples of the *same* phone photos; each resample averages over seeds).
- **Domain drop:** val macro-F1 − phone macro-F1, with a 95% CI. In each of 10,000 iterations, the val set and the phone set are resampled *independently*; the CI is the 2.5–97.5 percentiles of the differences.
- **Fruit-level robustness check (`*_cluster` fields in the report):** photos of the same physical fruit are not independent. Both CIs above are therefore recomputed with a stratified cluster bootstrap: within each class, whole fruits (`fruit_id` in `metadata.csv`) are drawn with replacement. Fruits per class in the phone set: apple_green 4, apple_red 3, tomato 3, lemon 2, mandarin 2, persimmon 2, orange 1, pomegranate 1. For orange and pomegranate the single fruit is always kept, so fruit-to-fruit variation in those classes is **not** captured; results for them describe one fruit, not the class. This check was added before the final training runs.
- **Calibration:** ECE (15 bins) and a reliability diagram, before and after temperature scaling. *T* is fitted by LBFGS on **val** logits only.
- **Selective prediction:** the threshold is the confidence at which the model answers 90% of the **val** images. It is then applied unchanged to phone photos, and the coverage-accuracy curve is plotted.

## 4. Pilot results (from-scratch baseline, 3 seeds)

| Metric | Value |
|---|---|
| Val macro-F1 | **0.995 ± 0.008** (0.986, 1.000, 1.000) |
| Phone macro-F1 (13 photos) | **0.507 ± 0.050** (0.536, 0.448, 0.536) |
| Domain drop | **0.489**, 95% CI [0.249, 0.769] |
| ECE val, before → after *T* | 0.011 → 0.001 (mean over seeds) |
| ECE phone, before → after *T* | 0.464 → 0.487 (mean over seeds) |
| Fitted temperature *T* | 0.28, 0.15, 0.30 (below 1, so scaling makes the model *more* confident) |

Two-class chance-level macro-F1 is about 0.5, so on phone photos the baseline is at chance even though it is almost perfect on validation.

**Negative result: temperature scaling made phone calibration worse.** The validation set is almost perfectly separable, so the fitted *T* is below 1 and sharpens every prediction. That fixes calibration in-distribution; under the shift, however, the model is already over-confident, so phone ECE rises. In addition, the val-chosen abstention threshold is about 0.999. Despite that high threshold, the model still answers 31–85% of phone photos with only 55–75% accuracy. In short, a too-easy validation set cannot tell us how much to trust the model outside the lab.

**Per-photo results** (seed-averaged and temperature-scaled; `results/pilot_orange_mandarin_scratch_cnn_per_photo.csv`, figure `results/figures/pilot_orange_mandarin_scratch_cnn_gallery.png`):
- 7 of 13 photos are correct (54%). Every one of the 6 errors is wrong in **all 3 seeds** with confidence ≥ 0.998, so the errors are systematic rather than random noise.
- **Background pattern.** The prediction follows the background more than the fruit:

| Background | orange photos | mandarin photos |
|---|---|---|
| wood table / in hand (warm brown) | 2/2 correct (→ "orange") | 0/2 correct (→ "orange") |
| dark stone counter | 0/3 correct (→ "mandarin") | 1/1 correct |
| light counter | 0/1 correct (→ "mandarin") | 2/2 correct |
| white napkin | 1/1 correct (low confidence, 0.66) | 1/1 correct |

  The training images all have a white background, so the model never learned to ignore the background. This is a **shortcut** (background and global colour), which motivates the `--bg_aug` experiment.
- **Abstention helped a little.** With the val-chosen threshold, 4 photos are abstained on (3 of them errors). Accuracy on the 9 answered photos is 67% (6/9), compared with 54% on all 13.

The figure is in `results/figures/pilot_orange_mandarin_scratch_cnn_calibration.png`.

**Caveat:** 13 photos give very wide confidence intervals, and the pilot photos are not independent (several show the same fruit). These numbers only show that the pipeline works and what the final study needs: more photos, more distinct fruits, and a harder validation set.

## 5. Reproduce

Hardware for the pilot: 2-core CPU, no GPU, about 9 minutes per scratch run. Software: Python 3.13, torch 2.16.0, torchvision 0.29.2 (`requirements.txt`).

```bash
pip install -r requirements.txt
bash scripts/get_fruits360.sh
python src/make_manifest.py --config configs/pilot.json
for s in 0 1 2; do python src/train.py --config configs/pilot.json --model scratch_cnn --seed $s; done
for s in 0 1 2; do python src/train.py --config configs/pilot.json --model resnet18_ft --seed $s; done   # GPU / Colab
python src/evaluate.py --config configs/pilot.json --models scratch_cnn resnet18_ft
python src/gallery.py  --config configs/pilot.json --model scratch_cnn --cols 7      # per-photo results
```

For the final study, use `configs/final.json` (run `bash scripts/get_fruits360.sh configs/final.json` first). The same steps are in `notebooks/02_train_evaluate.ipynb`. Every run, including failed ones, is appended to `results/experiment_log.csv` together with its exact command. The saved val and phone logits for every run are in `results/predictions/`.

**Demo on a new photo:**
```bash
python src/predict.py --config configs/pilot.json --model scratch_cnn \
  --weights results/checkpoints/pilot_orange_mandarin_scratch_cnn_s0.pt --image path/to/photo.jpg
```
Trained weights: *link to the GitHub Release goes here* (checkpoints are not committed).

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
