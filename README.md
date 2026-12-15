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

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Notes

- Data and weights are never committed (see `.gitignore`).
- Split by **subject**, not by image, to avoid leakage.
