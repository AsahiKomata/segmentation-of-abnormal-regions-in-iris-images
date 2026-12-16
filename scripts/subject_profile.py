"""Profile the lesion subjects of the nnU-Net dataset, to see why some folds fail.

With only a few lesion subjects, each fold validates on 1-2 subjects that the model never saw.
This script puts every lesion subject next to the others (= the lesions the model trained on in
that fold) and asks: are its lesions smaller, fainter, placed elsewhere, or is the whole image
different (brightness, sharpness)? No training needed; it only reads the nnU-Net raw dataset and,
optionally, the validation predictions of one or more trainers.

Measured per lesion region (8-connected component of the label):
  area_px, r_norm (centroid distance from the limbus centre / limbus radius),
  y_norm (vertical centroid position / limbus radius, + = upper part of the eye),
  lesion_mean, ring_mean (7 px ring around the region, other lesions and zero padding excluded),
  contrast = lesion_mean - ring_mean, texture_std (std of grey values inside),
  edge (mean gradient magnitude on the region border),
  and, per trainer, found (any predicted pixel on the region) and coverage (share predicted).
Measured per image: iris_mean / iris_std (grey values inside the limbus circle), sharpness
(variance of the Laplacian inside the limbus circle).

For every lesion subject, each feature's median is placed as a percentile among the regions
(or images) of all *other* subjects = the training side of its fold. Below 10 or above 90 is
flagged (fixed in advance). Outputs (images included -> keep them local, they show irises):
  regions.csv, images.csv, subjects.csv, summary.md,
  sheet_<subject>.jpg (all images of a subject; red = GT outline, or red/green/blue = missed / hit /
  false positive of the first --results trainer), features.png (box plots), area_contrast.png.

Example (server):
  python scripts/subject_profile.py --out ~/iris_abnseg/subject_profile \\
    --results $nnUNet_results/Dataset002_IrisTissueHealthy/nnUNetTrainerWandbImagesTversky_100epochs__nnUNetPlans__2d \\
              $nnUNet_results/Dataset002_IrisTissueHealthy/nnUNetTrainerWandbImages_100epochs__nnUNetPlans__2d
Optional: --crop-params outputs/crop512_tissue/crop_params.csv (exact limbus radius per image),
--meta subjects.csv with columns subject,<anything> (e.g. diagnosis) to add to the tables.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

FLAG_LO, FLAG_HI = 10, 90  # percentile flags, fixed in advance
TINY_PX = 20  # regions this small are counted separately (possible annotation fragments)
RING_PX = 7
VIEW = 320  # crop_iris.py --half 160 -> the real image is the central 320x320
REGION_FEATS = ["area_px", "r_norm", "y_norm", "lesion_mean", "ring_mean", "contrast", "texture_std", "edge"]
IMAGE_FEATS = ["iris_mean", "iris_std", "sharpness"]


def safe_case(stem: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", stem).strip("_")


def short(trainer_dir: str) -> str:
    name = Path(trainer_dir.rstrip("/")).name.split("__")[0]
    name = name.replace("nnUNetTrainerWandbImages", "") or "baseline"
    return name.lstrip("_") or "baseline"


def load_splits(raw: Path) -> dict[str, int]:
    cands = [raw / "splits_final.json"]
    if os.environ.get("nnUNet_preprocessed"):
        cands.append(Path(os.environ["nnUNet_preprocessed"]) / raw.name / "splits_final.json")
    for p in cands:
        if p.exists():
            return {c: k for k, f in enumerate(json.load(open(p))) for c in f["val"]}
    return {}


def load_radius(paths: list[str]) -> dict[str, float]:
    r = {}
    for p in paths:
        for row in csv.DictReader(open(p)):
            r[safe_case(row["stem"])] = float(row["limbus_r"]) * float(row.get("scale") or 1.0)
    return r


def load_preds(dirs: list[str]) -> dict[str, dict[str, np.ndarray]]:
    out = {}
    for d in dirs:
        out[short(d)] = {Path(p).stem: cv2.imread(p, cv2.IMREAD_GRAYSCALE) > 0
                         for p in glob.glob(f"{d}/fold_*/validation/*.png")}
    return out


def percentile(value: float, ref: list[float]) -> float:
    ref = np.asarray([x for x in ref if np.isfinite(x)])
    if not len(ref) or not np.isfinite(value):
        return float("nan")
    return 100.0 * (np.mean(ref < value) + 0.5 * np.mean(ref == value))


def profile_case(case, img, gt, radius, preds):
    h, w = gt.shape
    cy, cx = (h - 1) / 2, (w - 1) / 2
    yy, xx = np.mgrid[:h, :w]
    iris = ((yy - cy) ** 2 + (xx - cx) ** 2 <= radius ** 2) & (img > 0)
    lap = cv2.Laplacian(img.astype(np.float32), cv2.CV_32F)
    image_row = dict(iris_mean=float(img[iris].mean()), iris_std=float(img[iris].std()),
                     sharpness=float(lap[iris].var()), lesion_px=int(gt.sum()))
    gx, gy = cv2.Sobel(img.astype(np.float32), cv2.CV_32F, 1, 0), cv2.Sobel(img.astype(np.float32), cv2.CV_32F, 0, 1)
    grad = np.hypot(gx, gy)
    n, lab, stats, cents = cv2.connectedComponentsWithStats(gt.astype(np.uint8), connectivity=8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * RING_PX + 1, 2 * RING_PX + 1))
    regions = []
    for i in range(1, n):
        reg = lab == i
        ring = cv2.dilate(reg.astype(np.uint8), kernel).astype(bool) & ~gt & (img > 0)
        border = reg & ~cv2.erode(reg.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        x, y = cents[i]
        lm = float(img[reg].mean())
        rm = float(img[ring].mean()) if ring.any() else float("nan")
        r = dict(region=i, area_px=int(stats[i, cv2.CC_STAT_AREA]),
                 r_norm=float(np.hypot(x - cx, y - cy) / radius), y_norm=float((cy - y) / radius),
                 lesion_mean=lm, ring_mean=rm, contrast=lm - rm, texture_std=float(img[reg].std()),
                 edge=float(grad[border].mean()))
        for t, p in preds.items():
            if case in p:
                r[f"found_{t}"] = int(p[case][reg].any())
                r[f"coverage_{t}"] = float(p[case][reg].mean())
        regions.append(r)
    return image_row, regions


def overlay(img, gt, pred=None, alpha=0.5):
    rgb = np.repeat(img[..., None], 3, axis=2).astype(np.float32)
    if pred is None:
        cnts, _ = cv2.findContours(gt.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        out = rgb.astype(np.uint8).copy()
        cv2.drawContours(out, cnts, -1, (255, 0, 0), 1)
        return out
    for m, col in ((gt & ~pred, (255, 0, 0)), (pred & ~gt, (0, 0, 255)), (gt & pred, (0, 255, 0))):
        rgb[m] = (1 - alpha) * rgb[m] + alpha * np.array(col, np.float32)
    return rgb.clip(0, 255).astype(np.uint8)


def sheet(tiles, labels, path, cols=6, size=240):
    rows = (len(tiles) + cols - 1) // cols
    canvas = np.full((rows * (size + 22), cols * size, 3), 255, np.uint8)
    for k, (t, lab) in enumerate(zip(tiles, labels)):
        r, c = divmod(k, cols)
        y0 = r * (size + 22)
        canvas[y0 + 22:y0 + 22 + size, c * size:(c + 1) * size] = cv2.resize(t, (size, size), interpolation=cv2.INTER_AREA)
        cv2.putText(canvas, lab, (c * size + 4, y0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


def fmt(v, nd=2):
    if isinstance(v, float):
        return "–" if not np.isfinite(v) else f"{v:.{nd}f}"
    return str(v)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    default_raw = os.path.join(os.environ.get("nnUNet_raw", "nnunet/raw"), "Dataset002_IrisTissueHealthy")
    ap.add_argument("--raw", default=default_raw, help="nnU-Net raw dataset folder")
    ap.add_argument("--results", nargs="*", default=[], help="trainer result folders (…__nnUNetPlans__2d)")
    ap.add_argument("--crop-params", nargs="*", default=[], help="crop_params.csv of crop_iris.py")
    ap.add_argument("--limbus-r", type=float, default=130.0, help="limbus radius in px if no crop_params")
    ap.add_argument("--meta", help="CSV with a 'subject' column (e.g. diagnosis) to add to the tables")
    ap.add_argument("--out", default="outputs/subject_profile")
    args = ap.parse_args()

    raw, out = Path(args.raw), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    subjects = json.load(open(raw / "case_subjects.json"))
    fold_of = load_splits(raw)
    radius = load_radius(args.crop_params)
    preds = load_preds(args.results)
    trainers = list(preds)
    meta = {r["subject"].zfill(4): r for r in csv.DictReader(open(args.meta))} if args.meta else {}

    image_rows, region_rows, cache = [], [], defaultdict(list)
    for lp in sorted(glob.glob(str(raw / "labelsTr" / "*.png"))):
        case = Path(lp).stem
        gt = cv2.imread(lp, cv2.IMREAD_GRAYSCALE) > 0
        img = cv2.imread(str(raw / "imagesTr" / f"{case}_0000.png"), cv2.IMREAD_GRAYSCALE)
        subj = subjects.get(case, case[:4])
        base = dict(subject=subj, fold=fold_of.get(case, -1), case=case, lesion=int(gt.any()))
        im, regs = profile_case(case, img, gt, radius.get(case, args.limbus_r), preds)
        image_rows.append({**base, **im})
        region_rows += [{**base, **r} for r in regs]
        if gt.any():
            cache[subj].append((case, img, gt))

    lesion_subjects = sorted(cache)
    subj_rows = []
    for s in lesion_subjects:
        regs = [r for r in region_rows if r["subject"] == s]
        others = [r for r in region_rows if r["subject"] != s]
        imgs = [r for r in image_rows if r["subject"] == s]
        other_imgs = [r for r in image_rows if r["subject"] != s]  # healthy eyes included
        row = dict(subject=s, fold=imgs[0]["fold"], images=len(imgs),
                   lesion_images=sum(r["lesion"] for r in imgs), regions=len(regs),
                   tiny_regions=sum(r["area_px"] < TINY_PX for r in regs))
        row.update({k: v for k, v in meta.get(s, {}).items() if k != "subject"})
        for f in REGION_FEATS:
            med = float(np.nanmedian([r[f] for r in regs]))
            row[f] = med
            row[f"{f}_pct"] = percentile(med, [r[f] for r in others])
        for f in IMAGE_FEATS:
            med = float(np.median([r[f] for r in imgs]))
            row[f] = med
            row[f"{f}_pct"] = percentile(med, [r[f] for r in other_imgs])
        for t in trainers:
            found = [r[f"found_{t}"] for r in regs if f"found_{t}" in r]
            cov = [r[f"coverage_{t}"] * r["area_px"] for r in regs if f"coverage_{t}" in r]
            area = [r["area_px"] for r in regs if f"coverage_{t}" in r]
            row[f"regions_found_{t}"] = f"{sum(found)}/{len(found)}" if found else "–"
            row[f"pixel_recall_{t}"] = sum(cov) / sum(area) if area else float("nan")
        subj_rows.append(row)

    write_csv(out / "regions.csv", region_rows)
    write_csv(out / "images.csv", image_rows)
    write_csv(out / "subjects.csv", subj_rows)

    # ---- summary.md
    feats = REGION_FEATS + IMAGE_FEATS
    lines = ["# Lesion subjects compared with the rest (= the training side of their fold)", "",
             f"Cell = subject median (percentile among all other subjects' regions / images). "
             f"**Bold** = below {FLAG_LO} or above {FLAG_HI}.", "",
             f"tiny = regions under {TINY_PX} px (possible annotation fragments).", "",
             "| subject | fold | images | regions | tiny | " + " | ".join(feats) + " |",
             "|" + "---|" * (5 + len(feats))]
    for r in subj_rows:
        cells = []
        for f in feats:
            p = r[f"{f}_pct"]
            c = f"{fmt(r[f], 0 if f == 'area_px' else 2)} ({fmt(p, 0)})"
            cells.append(f"**{c}**" if np.isfinite(p) and (p < FLAG_LO or p > FLAG_HI) else c)
        lines.append(f"| {r['subject']} | {r['fold']} | {r['images']} | {r['regions']} | {r['tiny_regions']} | "
                     + " | ".join(cells) + " |")
    if trainers:
        lines += ["", "## Detection per subject", "",
                  "| subject | fold | " + " | ".join(f"found {t} | pixel recall {t}" for t in trainers) + " |",
                  "|" + "---|" * (2 + 2 * len(trainers))]
        for r in subj_rows:
            lines.append(f"| {r['subject']} | {r['fold']} | " + " | ".join(
                f"{r[f'regions_found_{t}']} | {fmt(r[f'pixel_recall_{t}'])}" for t in trainers) + " |")
        t = trainers[0]
        lines += ["", f"## Found vs missed regions ({t}, all folds)", "",
                  "| | regions | " + " | ".join(REGION_FEATS) + " |", "|" + "---|" * (2 + len(REGION_FEATS))]
        for flag, name in ((1, "found"), (0, "missed")):
            rs = [r for r in region_rows if r.get(f"found_{t}") == flag]
            lines.append(f"| {name} | {len(rs)} | " + " | ".join(
                fmt(float(np.nanmedian([r[f] for r in rs])) if rs else float("nan"), 0 if f == "area_px" else 2)
                for f in REGION_FEATS) + " |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # ---- contact sheets (iris images: keep local)
    first = trainers[0] if trainers else None
    for s in lesion_subjects:
        tiles, labels = [], []
        for case, img, gt in cache[s]:
            pred = preds[first].get(case) if first else None
            o = overlay(img, gt, pred)
            y0 = (o.shape[0] - VIEW) // 2
            tiles.append(o[y0:y0 + VIEW, y0:y0 + VIEW])
            m = re.search(r"_([LR])_IG_(\d+)_(\d+)$", case)
            tag = f"{s} {m.group(1)} {m.group(2)}-{m.group(3)}" if m else case[:20]
            if pred is not None:
                a, b = int((gt & pred).sum()), int(gt.sum() + pred.sum())
                tag += f" Dice {2 * a / b:.2f}" if b else ""
            labels.append(tag[:34])
        sheet(tiles, labels, out / f"sheet_{s}.jpg")

    # ---- plots
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show = ["area_px", "contrast", "r_norm", "y_norm", "texture_std", "edge"]
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for ax, f in zip(axes.flat, show + ["iris_mean", "sharpness"]):
        if f in REGION_FEATS:
            data = [[r[f] for r in region_rows if r["subject"] == s and np.isfinite(r[f])] for s in lesion_subjects]
        else:
            data = [[r[f] for r in image_rows if r["subject"] == s] for s in lesion_subjects]
            data.append([r[f] for r in image_rows if not r["lesion"]])
        names = [f"{s}\nf{fold_of.get(cache[s][0][0], '?')}" for s in lesion_subjects] + (["healthy"] if f in IMAGE_FEATS else [])
        ax.boxplot(data, showfliers=True)
        ax.set_xticks(range(1, len(names) + 1), names)
        ax.set_title(f)
        if f == "area_px":
            ax.set_yscale("log")
    fig.tight_layout()
    fig.savefig(out / "features.png", dpi=120)

    fig, ax = plt.subplots(figsize=(8, 6))
    for s in lesion_subjects:
        rs = [r for r in region_rows if r["subject"] == s]
        found = [r.get(f"found_{first}", 1) if first else 1 for r in rs]
        x, y = [r["area_px"] for r in rs], [r["contrast"] for r in rs]
        sc = ax.scatter([a for a, k in zip(x, found) if k], [c for c, k in zip(y, found) if k], label=f"{s} (fold {fold_of.get(cache[s][0][0], '?')})")
        ax.scatter([a for a, k in zip(x, found) if not k], [c for c, k in zip(y, found) if not k],
                   facecolors="none", edgecolors=sc.get_facecolor())
    ax.set_xscale("log")
    ax.axhline(0, color="grey", lw=0.5)
    ax.set_xlabel("region area (px)")
    ax.set_ylabel("contrast (lesion mean - surrounding ring)")
    ax.set_title("lesion regions" + (f" (filled = found by {first}, open = missed)" if first else ""))
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "area_contrast.png", dpi=120)
    print(f"\nwritten to {out}/ (sheet_*.jpg show iris images: keep them local)")


if __name__ == "__main__":
    main()
