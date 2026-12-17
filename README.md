# Segmentation of abnormal regions in iris images

Segmenting abnormal regions (Obstruction / Tissue / Geometry) inside near-infrared (NIR) iris images
(Warsaw-BioBase-Disease-Iris, IrisGuard AD100, 640×480).

## Layout

```
src/iris_abnseg/   # library code (models, data, metrics)
scripts/           # entry points (convert / train / evaluate)
configs/           # experiment configs
notebooks/         # exploration
docs/              # notes
data/              # datasets (git-ignored)
weights/           # pretrained & trained weights (git-ignored)
outputs/           # predictions, logs (git-ignored)
```

## Plan

1. IrisParseNet: convert official Caffe weights to PyTorch, check against the reference sample, run inference on local images.
2. Baselines: nnU-Net v2 (2D), Dino U-Net; subject-wise CV; custom evaluator that keeps empty-mask cases.

## IrisParseNet (PyTorch port of the official Caffe weights)

The Caffe graph (`deploy_bottom_up.pt`) is executed layer by layer in PyTorch
(`src/iris_abnseg/models/caffe_net.py`), and weights are read from `.caffemodel`
without installing Caffe (`src/iris_abnseg/caffe_io.py`).

```bash
# 1. official files (GPL-3.0, not committed) -> weights/irisparsenet/
B=https://raw.githubusercontent.com/xiamenwcy/IrisParseNet/master
curl -L $B/Codes/IrisParseNet/model/casia/deploy_bottom_up.pt -o weights/irisparsenet/deploy_casia.prototxt
# caffemodels: Google Drive links in the official README (casia / miche / nice)

# 2. convert
python scripts/irisparsenet_convert.py --prototxt weights/irisparsenet/deploy_casia.prototxt \
  --caffemodel weights/irisparsenet/dl_casia/casia_iris_iter_30000.caffemodel \
  --out weights/irisparsenet/irisparsenet_casia.pth

# 3. check against the official MICHE sample (Codes/Post-processing/data)
python scripts/irisparsenet_verify.py --prototxt weights/irisparsenet/deploy_miche.prototxt \
  --weights weights/irisparsenet/irisparsenet_miche.pth --ref-dir weights/irisparsenet/ref

# 4. inference on a folder
python scripts/irisparsenet_infer.py --prototxt weights/irisparsenet/deploy_casia.prototxt \
  --weights weights/irisparsenet/irisparsenet_casia.pth --images data/iris_tissue/images \
  --out outputs/irisparsenet_casia --scales 1.0
```

Verification: on the official sample the `iris` and `pupil` maps match the reference
exactly (max |diff| = 0 on the 0–255 scale) and the binary `mask` has IoU = 1.0.

## Iris ROI, 512x512 crops and nnU-Net dataset

```bash
# iris ROI (limbus circle minus pupil; lesions and eyelid-covered parts kept) + limbus.csv
python scripts/make_iris_roi.py --pred outputs/irisparsenet_casia/scale_1 \
  --images data/iris_tissue/images --gt data/iris_tissue/masks --out outputs/iris_roi

# 512x512 crops (fixed +-160 px around the limbus centre), zero padded; crop_params.csv maps back
python scripts/crop_iris.py --limbus outputs/iris_roi/limbus.csv --half 160 \
  --src image=data/iris_tissue/images --src mask=data/iris_tissue/masks \
  --src roi=outputs/iris_roi/roi --out outputs/crop512_tissue
# healthy eyes: same pipeline, no mask/ -> empty labels
python scripts/crop_iris.py --limbus outputs/iris_roi_healthy/limbus.csv --half 160 \
  --src image=data/healthy --src roi=outputs/iris_roi_healthy/roi --out outputs/crop512_healthy

# nnU-Net v2 raw dataset + subject-wise splits_final.json
export nnUNet_raw=$PWD/nnunet/raw nnUNet_preprocessed=$PWD/nnunet/preprocessed nnUNet_results=$PWD/nnunet/results
# subject-wise folds, lesion subjects spread first
python scripts/to_nnunet.py --crops outputs/crop512_tissue --crops outputs/crop512_healthy \
  --id 2 --name IrisTissueHealthy --raw $nnUNet_raw --preprocessed $nnUNet_preprocessed --folds 5
nnUNetv2_plan_and_preprocess -d 2 -c 2d --verify_dataset_integrity
nnUNetv2_train 2 2d 0 -tr nnUNetTrainer_100epochs -device mps   # fold 0 (cuda on a GPU box)
```

`nnunet/` (data) is git-ignored.

### Colab

Zip `nnunet/raw/Dataset002_IrisTissueHealthy` (with `splits_final.json` copied in) and put it
in Drive at `MyDrive/iris_abnseg/nnunet_Dataset002_colab.zip`, then open
[notebooks/nnunet_colab.ipynb](https://colab.research.google.com/github/AsahiKomata/segmentation-of-abnormal-regions-in-iris-images/blob/main/notebooks/nnunet_colab.ipynb)
with a GPU runtime. Results go to Drive; re-running resumes unfinished folds.

### GPU server

Same steps as the notebook, from a shell (`nnUNet_raw`, `nnUNet_preprocessed`, `nnUNet_results`
set; copy `src/iris_abnseg/nnunet_trainers/nnUNetTrainerWandbImages.py` into
`nnunetv2/training/nnUNetTrainer/variants/`). On an NVIDIA driver older than CUDA 13, install
torch and torchvision from a CUDA 12 index (e.g. `--index-url https://download.pytorch.org/whl/cu128`).

```bash
CUDA_VISIBLE_DEVICES=1 nnUNetv2_train 2 2d 0 -tr nnUNetTrainerWandbImages_100epochs --npz
python scripts/nnunet_eval.py --folds 0 1    # evaluation + threshold sweep (W&B; --no-wandb to print only)
```

Variants against under-segmentation (values fixed in advance; `_100epochs` or full 1000 epochs):
`nnUNetTrainerWandbImagesTversky` (Tversky alpha 0.3 / beta 0.7 in place of Dice),
`nnUNetTrainerWandbImagesFG66` (66 % lesion-centred patches instead of 33 %) and
`nnUNetTrainerWandbImagesTverskyFG66` (both). W&B runs are named by setting
(`tversky-100ep-fold0-...`). Pass several `--trainer` names to `nnunet_eval.py` to get a comparison
table (also logged to W&B as `compare-...`).

Against missed small lesions: `nnUNetTrainerWandbImagesTverskyCC_100epochs` (and `...CC_100epochs`
without Tversky) adds the instance-wise CC-DiceCE term (Bouteille et al. 2025, arXiv 2511.17146)
1:1 to the loss. Every ground-truth lesion gets its Voronoi region and Dice + CE is averaged per
lesion, so a missed 100 px lesion costs as much as a missed 3000 px one. Motivation: on
Dataset002 (Tversky, 100 epochs) lesion regions over 1000 px were found 27/28, 300-1000 px 8/40,
under 300 px 0/65; within a size band contrast and position made no clear difference, and the
three subjects with zero recall have no region over 1000 px. Uses OpenCV if installed (about
40 ms per batch of 12 on the CPU), else scipy (about 120 ms). Run it like the other variants and
compare with `--trainer nnUNetTrainerWandbImagesTversky_100epochs nnUNetTrainerWandbImagesTverskyCC_100epochs`.

Why some folds fail: `scripts/subject_profile.py` puts each lesion subject next to all the others
(= the training side of its fold): region size, position, contrast, texture, edge strength, image
brightness and sharpness, as percentiles, plus found / missed regions per trainer and one contact
sheet per subject. No training needed. The sheets show iris images: keep them local.

```bash
R=$nnUNet_results/Dataset002_IrisTissueHealthy
python scripts/subject_profile.py --out ~/iris_abnseg/subject_profile \
  --results $R/nnUNetTrainerWandbImagesTversky_100epochs__nnUNetPlans__2d $R/nnUNetTrainerWandbImages_100epochs__nnUNetPlans__2d
```

### Anomaly detection trained on healthy eyes (PatchCore)

`scripts/patchcore.py`: ImageNet WideResNet-50 features (frozen), memory bank of patch features of
healthy eyes from the training folds (subjects without any lesion), coreset subsampling, nearest
neighbour distance as anomaly score. Same subject-wise folds as nnU-Net; predictions kept inside
the iris circle; threshold = percentile of healthy-eye pixel scores, chosen leave-one-fold-out.
Reports pixel / image AUROC, the nnU-Net metrics and a per-subject table.

```bash
CUDA_VISIBLE_DEVICES=1 python scripts/patchcore.py --out ~/iris_abnseg/patchcore --wandb
# position-aware variant: each patch is compared only with normal patches within 32 px of its position
CUDA_VISIBLE_DEVICES=1 python scripts/patchcore.py --mode local --out ~/iris_abnseg/patchcore_local --wandb
```

### nnU-Net with the PatchCore anomaly map as a 2nd input channel

`scripts/patchcore_channel.py` writes one nnU-Net dataset per outer fold k
(`Dataset01k_IrisAnomalyFoldk`, channels: NIR image + anomaly map). No image's map comes from a
memory bank that holds its own subject or a subject of fold k: training images of fold j use a bank
of the folds other than j and k, validation images one of the folds other than k and k+1 (10 banks
in all). The map channel is scaled by one number per outer fold and named `rgb_to_0_1`, so nnU-Net
does not normalise it per image. Train only fold k on dataset 01k.

```bash
CUDA_VISIBLE_DEVICES=1 python scripts/patchcore_channel.py --work ~/iris_abnseg/patchcore_nested
for k in 0 1 2 3 4; do nnUNetv2_plan_and_preprocess -d 01$k -c 2d --verify_dataset_integrity; done
for k in 0 1 2 3 4; do CUDA_VISIBLE_DEVICES=1 nnUNetv2_train 01$k 2d $k -tr nnUNetTrainerWandbImages_100epochs --npz; done
python scripts/nnunet_eval.py --dataset 'Dataset01{fold}_IrisAnomalyFold{fold}'
```

### Lesion copy-paste augmentation (leak-free, one dataset per outer fold)

`scripts/lesion_paste.py` pastes the lesions of the training subjects of outer fold k into their
healthy eyes and writes `Dataset03k_IrisPasteFoldk`: all real images unchanged plus about 180
synthetic ones, added to the training split of fold k only (validation = real images only). Train
only fold k on dataset 03k. Each lesion is moved around the limbus centre (same normalised radius
+- 0.08, rotated with its position so radial lesions stay radial), scaled 0.5-1.6x, made 0.5-1.3x
as strong, and blended as a ratio to the inpainted background of its source through a feathered
edge (it takes the new eye's brightness and texture, no hard paste edge). It must fall at least
85 % inside the iris mask (`iris_mask`, made with `add_iris_mask.py`), not overlap another pasted
lesion, and change the image by at least 5 grey levels on average (else re-drawn), so no label
lies on an invisible lesion. Half of the synthetic images get the whole lesion set of one source
image (e.g. many small ones together), the others 1-6 single lesions. All values were fixed by
looking at the synthetic images only, not at any validation result. `--preview` writes contact
sheets: they show irises, keep them local.

```bash
python scripts/lesion_paste.py --raw $nnUNet_raw/Dataset002_IrisTissueHealthy --out-raw $nnUNet_raw \
  --preprocessed $nnUNet_preprocessed --first-id 30 --n-syn 200
for k in 0 1 2 3 4; do nnUNetv2_plan_and_preprocess -d 03$k -c 2d --verify_dataset_integrity; done
for k in 0 1 2 3 4; do CUDA_VISIBLE_DEVICES=1 nnUNetv2_train 03$k 2d $k -tr nnUNetTrainerWandbImagesTversky_100epochs --npz; done
python scripts/nnunet_eval.py --dataset 'Dataset03{fold}_IrisPasteFold{fold}' --trainer nnUNetTrainerWandbImagesTversky_100epochs
```

Repeat with another random draw of the synthetic images (same settings, `--seed 100`) to check that
the gain is not luck of one draw; the `Seed<N>` in the name tags the W&B runs `paste-seed100-...`:

```bash
python scripts/lesion_paste.py --raw $nnUNet_raw/Dataset002_IrisTissueHealthy --out-raw $nnUNet_raw \
  --preprocessed $nnUNet_preprocessed --first-id 40 --name IrisPasteSeed100Fold --n-syn 200 --seed 100
```

Harder synthetic images (`IrisPasteHardFold`, runs tagged `pastehard-`): half of them are made
from lesion images of other training subjects (their own lesions and labels kept, pasted ones not
over them), since an upstream classifier will pass only eyes with a lesion; half of the single
pasted lesions go near the outer iris edge (limbus, eyelid margins and their shadows) or next to a
specular reflection, where fold 4 misses most. Default options reproduce the earlier datasets.

```bash
python scripts/lesion_paste.py --raw $nnUNet_raw/Dataset002_IrisTissueHealthy --out-raw $nnUNet_raw \
  --preprocessed $nnUNet_preprocessed --first-id 50 --name IrisPasteHardFold --n-syn 200 \
  --lesion-targets 0.5 --hard-place 0.5
```

Errors as images: `scripts/nnunet_inspect.py` writes plain | outlined zooms of every false-positive,
missed and hit region (texture visible under the outline) and `regions.csv`; keep its output local.
`scripts/region_stats.py <inspect folder>` summarises its `regions.csv`: GT regions found by NIR
visibility (|contrast| >= 5 grey levels) and size, and k-means groups of the false-positive regions.
`nnunet_eval.py --min-gt-px 3` leaves GT regions under 3 px (label fragments) out of the
lesion-region counts; use the same value for every method compared.

Ensemble of the two paste draws (mean of the saved validation probabilities, threshold 0.5; logged
as `...-ens2`), with no extra training:

```bash
python scripts/nnunet_eval.py --dataset 'Dataset03{fold}_IrisPasteFold{fold}' \
  --trainer nnUNetTrainerWandbImagesTversky_100epochs \
  --ensemble 'Dataset04{fold}_IrisPasteSeed100Fold{fold}:nnUNetTrainerWandbImagesTversky_100epochs'
```

Every evaluation also prints the normalized surface Dice (`NSD`, Nikolov et al. 2021): the share of
predicted and GT contour pixels within `--tolerance` px (default 5) of the other contour. The
annotations were drawn with a pen about 10 px wide, so 5 px is half a stroke; NSD is reported next
to the pixel Dice, not instead of it.

Post-processing inside the iris: `--restrict-mask` sets predictions to 0 outside the iris mask
(iris without lids and pupil), with no extra training; GT outside the mask still counts as missed
(1.7 % of the Tissue lesion pixels, 3 of 133 regions lie entirely outside). Runs get `-inmask`.
This is chosen after seeing the false positives on lids and sclera, so report it as exploratory.

```bash
python scripts/nnunet_eval.py --dataset 'Dataset03{fold}_IrisPasteFold{fold}' \
  --trainer nnUNetTrainerWandbImagesTversky_100epochs \
  --restrict-mask $nnUNet_raw/Dataset002_IrisTissueHealthy/iris_mask
```

### Obstruction category (separate dataset, not mixed with Tissue)

Same pipeline on `Obstruction_GT` (223 images, 31 subjects; lesions about 5x larger than Tissue,
often over the pupil or reaching the sclera, so no `iris_mask` restriction or lesion paste here).
Healthy eyes as in Dataset002; subject-wise folds keep both eyes of a subject together (17
obstruction subjects have their other eye among the healthy ones). W&B runs are tagged `obs-`.

```bash
python scripts/irisparsenet_infer.py --prototxt weights/irisparsenet/deploy_casia.prototxt \
  --weights weights/irisparsenet/irisparsenet_casia.pth --images <Obstruction_GT>/Obstructions \
  --out outputs/irisparsenet_casia_obstruction --scales 1.0
python scripts/make_iris_roi.py --pred outputs/irisparsenet_casia_obstruction/scale_1 \
  --images <Obstruction_GT>/Obstructions --gt <Obstruction_GT>/Mask --out outputs/iris_roi_obstruction
python scripts/crop_iris.py --limbus outputs/iris_roi_obstruction/limbus.csv --half 160 \
  --src image=<Obstruction_GT>/Obstructions --src mask=<Obstruction_GT>/Mask \
  --src roi=outputs/iris_roi_obstruction/roi --out outputs/crop512_obstruction
python scripts/to_nnunet.py --crops outputs/crop512_obstruction --crops outputs/crop512_healthy \
  --id 5 --name IrisObstructionHealthy --raw $nnUNet_raw --preprocessed $nnUNet_preprocessed --folds 5
```

Zero pixels: nnU-Net takes 0 as padding, and in 2D its hole filling does not reach zeros inside the
image, so the zero-valued noise pixels in the pupil (median about 1,600 per crop) were left out of
the normalisation and showed as grey dots in the black pupil. `crop_iris.py` now raises in-image
zeros to 1 (`--keep-zeros` reproduces the earlier crops). Dataset006 is Dataset005 rebuilt this
way: same cases, labels and folds; W&B runs are tagged `obs-zfix-`.

```bash
python scripts/crop_iris.py --limbus outputs/iris_roi_obstruction/limbus.csv --half 160 \
  --src image=<Obstruction_GT>/Obstructions --src mask=<Obstruction_GT>/Mask \
  --out outputs/crop512_obstruction_zerofix
python scripts/crop_iris.py --limbus outputs/iris_roi_healthy/limbus.csv --half 160 \
  --src image=<Healthy> --out outputs/crop512_healthy_zerofix
python scripts/to_nnunet.py --crops outputs/crop512_obstruction_zerofix --crops outputs/crop512_healthy_zerofix \
  --id 6 --name IrisObstructionHealthyZeroFix --raw $nnUNet_raw --preprocessed $nnUNet_preprocessed --folds 5
```

### Classical baselines (no learning)

`scripts/classical_baseline.py` thresholds dark pixels inside `iris_mask` and scores them like
`nnunet_eval.py` (pooled over lesion images; healthy images only in the false-positive rate):
Otsu per image, and a robust z-score against the whole iris (`zg`) or the local background (`zl`)
with a minimum blob size; `(k, min_area)` is picked leave-one-fold-out. Tissue, 5 folds:

| method | Dice | recall | precision | NSD | regions found | healthy FP |
|---|---|---|---|---|---|---|
| Otsu | 0.119 | 0.978 | 0.063 | 0.053 | 127/133 | 100 % |
| `zg`, leave-one-fold-out (k 2, area >= 10) | 0.570 | 0.445 | 0.793 | 0.550 | 84/133 | 45.5 % |
| `zg`, k 2, area >= 150 (exploratory) | 0.556 | 0.418 | 0.830 | 0.495 | 50/133 | 18.4 % |
| `zl`, leave-one-fold-out | 0.086 | 0.046 | 0.681 | 0.258 | 54/133 | 26.3 % |

The earlier figure 0.480 for `zg` area >= 150 also counted the false-positive pixels on healthy
images in the Dice; the table uses the same definition as `nnunet_eval.py`.

```bash
python scripts/classical_baseline.py --raw nnunet/raw/Dataset002_IrisTissueHealthy --fixed 2 150 \
  --hist outputs/classical/hist_D.png
```

#### Unwrapped iris and the "valley" score

`scripts/polar_iris.py` unwraps the iris between the fitted pupil ellipse and the limbus circle
into a 720 (angle) x 96 (radius) rectangle (Daugman rubber sheet; needs `iris_mask` and
`open_mask` from `add_iris_mask.py`, made from `iris_open` and `open`). 99.7 % of the Tissue GT
lies in that band. Along a ring, large lesions are wide flat troughs and the thin ones of 0074
narrow dips, while healthy texture only wiggles by about +-10-15 grey levels.
`polar_iris.valley_score` measures how far a pixel sinks below *both* sides of it (flank widths
4-64 deg, in ring MADs). Inside the mask it separates lesion from normal pixels slightly better
than the global z (pixel AUC 0.927 vs 0.909). Used alone it paints lesions poorly, because the
middle of a wide lesion scores lower than its rim, so it serves as a seed below.

```bash
python scripts/polar_iris.py --sheets --export   # outputs/polar/: polar.npz, geometry.csv, PNGs, sheets (local only)
```

#### Adding classical detections to nnU-Net

`scripts/classical_union.py` ORs a classical detector into an nnU-Net trainer's validation
predictions. The detector is either the dark z (`dark (k, amin)`) or blobs of the dark z that
contain a valley seed (`valley (kh, kl, amin)`). The script picks the setting per outer fold on
the other folds: best pooled Dice among the settings whose healthy-image FP rate is within
`--fp-budget`, with "nnU-Net alone" always allowed. Tissue, metrics as above:

| | Dice | NSD | regions found | healthy FP |
|---|---|---|---|---|
| Tversky alone | 0.562 | 0.443 | 35/133 | 2.7 % |
| Tversky + classical, budget 5 % | 0.606 | 0.511 | 40/133 | 5.5 % |
| Tversky + classical, budget 10 % | 0.613 | 0.518 | 43/133 | 12.9 % |
| TverskyCC alone (folds 1-4) | 0.650 | 0.477 | 31/123 | 2.5 % |
| TverskyCC + classical, budget 5 % | 0.675 | 0.515 | 36/123 | 8.5 % |
| TverskyCC + classical, budget 10 % | 0.694 | 0.541 | 39/123 | 11.1 % |

The gain comes from 300-1000 px lesions (Tversky 8/40 -> 13-16/40) and from 0098 (0/14 -> 5-6/14).
Lesions under 300 px and subjects 0069 and 0074 stay missed at these budgets. On held-out folds
the healthy FP rate overshoots the budget chosen on the other folds.

The same idea does not carry over to Obstruction (Dataset006). Neither grey level nor local
texture separates those regions from the iris: pixel AUC 0.55, and texture is *higher* inside
them. They are a mix of lens-edge arcs, fluid levels, corneal haze and torn iris. The fitted
pupil and limbus also fail on several of those eyes.

```bash
python scripts/classical_union.py --fp-budget 0.05 \
  --preds outputs/server_preds/Dataset002_IrisTissueHealthy/nnUNetTrainerWandbImagesTversky_100epochs__nnUNetPlans__2d
```

### Analysis region: iris without eyelids, pupil removed as a fitted ellipse

`make_iris_roi.py` also writes `iris_open/`: the limbus circle minus the eyelid caps (convex-hull
chord of the visible iris) minus a RANSAC-fitted pupil ellipse, so lesions attached to the pupil stay
in. It keeps 98.3 % of the lesion pixels (the rest: lesions on the eyelid margin of 0059 / 0069 and
lesion tips at the pupil border). On the saved global PatchCore maps it gives Dice 0.435 (vs 0.380),
70/133 regions and a healthy false-positive rate of 62.7 % (vs 89.8 %); this region was chosen
after comparing six variants on the same data (exploratory).

```bash
# masks in the 512 crop space -> <raw>/iris_mask/ (copy that folder to the server's raw dataset)
python scripts/add_iris_mask.py --raw nnunet/raw/Dataset002_IrisTissueHealthy \
  --set outputs/iris_roi_tissue_v4/iris_open outputs/crop512_tissue/crop_params.csv \
  --set outputs/iris_roi_healthy_v4/iris_open outputs/crop512_healthy/crop_params.csv
# PatchCore evaluated inside it (existing maps; results in <out>/eval_iris_mask/)
python scripts/patchcore.py --out ~/iris_abnseg/patchcore --eval-only --roi-mask iris_mask
# anomaly-map channel zeroed outside it: separate datasets 020-024
python scripts/patchcore_channel.py --roi-mask iris_mask --first-id 20 --name IrisAnomalyMaskFold \
  --work ~/iris_abnseg/patchcore_nested_mask
```

## Setup

Use a native arm64 Python on Apple Silicon (an x86 Python under Rosetta gets an old
torch without MPS). Example with uv:

```bash
pip install uv && uv python install cpython-3.12-macos-aarch64-none
$(uv python find cpython-3.12-macos-aarch64-none) -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt nnunetv2
python -c "import torch; print(torch.backends.mps.is_available())"   # True on Apple Silicon
```

Train on Apple Silicon with `-device mps`.

## Notes

- Data and weights are never committed (see `.gitignore`).
- Split by **subject**, not by image, to avoid leakage.
