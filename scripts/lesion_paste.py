"""Lesion copy-paste augmentation, written as one leak-free nnU-Net dataset per outer fold.

Why: on Dataset002 the lesions a fold misses are mostly those of an unseen subject whose lesions are
smaller (or shaped / placed differently) than the training subjects' ones. Pasting the training
subjects' lesions into healthy eyes, at other sizes, places and strengths, shows the network many
more lesion variants than the 6 lesion subjects of a training split (CarveMix / TumorCP / LesionMix
do this for brain and kidney lesions on top of nnU-Net).

Leak-free: dataset ``Dataset{first_id+k}_{name}{k}`` is for outer fold k only (train only fold k on
it). Its lesion bank holds only the lesions of the training subjects of fold k, and the pasted-into
eyes are healthy training images of fold k. The validation images of fold k are copied unchanged,
so the evaluation is on real images only. All real images are kept; the synthetic ones are added to
``splits_final.json[k]["train"]`` only.

How one lesion is pasted (values fixed in advance, not tuned on validation):
- Bank: every 8-connected label component of >= ``--min-area`` px of a training lesion image. Its
  appearance is kept as a ratio to the local background: background = the source image with the
  lesion (dilated by 2 px) inpainted, ratio = (image + 1) / (background + 1). This carries the
  lesion's own texture and makes it darker / brighter *relative to* the new eye, so it adapts to the
  target's brightness.
- Place: the source position in polar form around the limbus centre (crop centre); rotate it by a
  random angle, keep the normalised radius (source radius / source iris radius) with +-0.08 jitter
  and scale it to the target iris radius. The patch is rotated by the same angle (radial lesions
  stay radial) and mirrored with p = 0.5.
- Size: scale log-uniform in [0.5, 1.6] (more small lesions *and* larger ones than seen).
- Strength: the ratio's deviation from 1 is multiplied by a gain uniform in [0.5, 1.3] (fainter
  lesions than the training ones as well).
- Blend: the ratio is applied through a feathered alpha (Gaussian, sigma 1.5 px) of the lesion mask,
  so there is no hard paste edge. Label = rotated/scaled mask >= 0.5, cut to the target's iris mask
  (``--iris-mask``, the iris without eyelids and pupil); a lesion that would lose more than 15 % to
  the mask or overlap an already pasted one is re-drawn (up to 20 tries).
- Per synthetic image, with p = 0.5 the *whole lesion set* of one source image (keeps patterns
  such as many small lesions together, one shared angle / scale / gain), else 1-6 single lesions
  from any training subjects (each its own transform).

Outputs (images included -> keep local, they show irises): the datasets, ``paste_info.json`` (per
synthetic image: target, sources, transforms), and with ``--preview`` a contact sheet per fold
(red = pasted label outline).

Example (server):
  python scripts/lesion_paste.py --raw $nnUNet_raw/Dataset002_IrisTissueHealthy \\
    --out-raw $nnUNet_raw --preprocessed $nnUNet_preprocessed --first-id 30 --n-syn 200
  then for k in 0..4: nnUNetv2_plan_and_preprocess -d 3k ...; nnUNetv2_train 3k 2d k -tr ...
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

SCALE_MIN, SCALE_MAX = 0.5, 1.6  # log-uniform lesion scale
MIN_VISIBLE = 5.0  # mean grey-level change inside a pasted lesion, else re-drawn (~ faintest real lesions)
MIN_INSIDE = 0.85  # share of a pasted lesion that must fall inside the iris mask (else re-drawn)


def load(raw: Path, mask_name: str):
    subjects = json.load(open(raw / "case_subjects.json"))
    splits = json.load(open(raw / "splits_final.json"))
    data = {}
    for lp in sorted((raw / "labelsTr").glob("*.png")):
        c = lp.stem
        img = cv2.imread(str(raw / "imagesTr" / f"{c}_0000.png"), cv2.IMREAD_GRAYSCALE)
        gt = cv2.imread(str(lp), cv2.IMREAD_GRAYSCALE) > 0
        mp = raw / mask_name / f"{c}.png"
        if not mp.exists():
            raise SystemExit(f"missing {mp} (make it with scripts/add_iris_mask.py)")
        iris = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE) > 0
        data[c] = dict(img=img, gt=gt, iris=iris, subject=subjects[c])
    return data, splits, subjects


def iris_radius(iris: np.ndarray, centre: tuple[float, float]) -> float:
    yy, xx = np.nonzero(iris)
    return float(np.percentile(np.hypot(yy - centre[1], xx - centre[0]), 99))


def build_bank(data, cases, centre, min_area, margin=10):
    """One entry per lesion component: ratio patch, mask patch, offset of the component centroid in
    the patch, normalised radius and angle of the centroid, source case."""
    bank, by_image = [], {}
    for c in cases:
        d = data[c]
        if not d["gt"].any():
            continue
        img = d["img"]
        hole = cv2.dilate(d["gt"].astype(np.uint8), np.ones((5, 5), np.uint8))
        bg = cv2.inpaint(img, hole, 5, cv2.INPAINT_TELEA).astype(np.float32)
        ratio_full = (img.astype(np.float32) + 1) / (bg + 1)
        r_iris = iris_radius(d["iris"], centre)
        n, cc, stats, cent = cv2.connectedComponentsWithStats(d["gt"].astype(np.uint8), connectivity=8)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < min_area:
                continue
            x, y, w, h = stats[i, :4]
            x0, y0 = max(x - margin, 0), max(y - margin, 0)
            x1, y1 = min(x + w + margin, img.shape[1]), min(y + h + margin, img.shape[0])
            m = (cc[y0:y1, x0:x1] == i).astype(np.float32)
            ratio = ratio_full[y0:y1, x0:x1].copy()
            others = (cc[y0:y1, x0:x1] > 0) & (m == 0)
            ratio[others] = 1.0  # other lesions in the box are not part of this one
            cx, cy = cent[i]
            dx, dy = cx - centre[0], cy - centre[1]
            bank.append(dict(case=c, subject=d["subject"], area=int(stats[i, cv2.CC_STAT_AREA]),
                             ratio=ratio, mask=m, off=(cx - x0, cy - y0),
                             r_norm=float(np.hypot(dx, dy) / r_iris), angle=float(np.arctan2(dy, dx))))
            by_image.setdefault(c, []).append(len(bank) - 1)
    return bank, by_image


def warp(patch, off, angle_deg, scale, flip, dst_xy, shape, border):
    """Rotate/scale ``patch`` about its point ``off`` and place that point at ``dst_xy``."""
    if flip:
        patch = patch[:, ::-1]
        off = (patch.shape[1] - 1 - off[0], off[1])
    M = cv2.getRotationMatrix2D((float(off[0]), float(off[1])), angle_deg, scale)
    M[:, 2] += np.array(dst_xy) - np.array(off)
    return cv2.warpAffine(np.ascontiguousarray(patch), M, (shape[1], shape[0]), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def paste_one(out, label, iris, r_iris, centre, les, rng, rot, scale, gain, flip, max_tries=20):
    for _ in range(max_tries):
        theta = les["angle"] + rot
        r = max(0.05, les["r_norm"] + rng.uniform(-0.08, 0.08)) * r_iris
        dst = (centre[0] + r * np.cos(theta), centre[1] + r * np.sin(theta))
        m = warp(les["mask"], les["off"], -np.degrees(rot), scale, flip, dst, out.shape, 0.0)
        lab = m >= 0.5
        if lab.sum() < 4:
            rot = rng.uniform(0, 2 * np.pi)
            continue
        kept = lab & iris
        if kept.sum() < MIN_INSIDE * lab.sum() or (kept & label).any():
            rot = rng.uniform(0, 2 * np.pi)  # re-draw the place, keep size and strength
            continue
        ratio = warp(les["ratio"], les["off"], -np.degrees(rot), scale, flip, dst, out.shape, 1.0)
        alpha = cv2.GaussianBlur(m, (0, 0), 1.5) * iris
        new = out * (1 + gain * (ratio - 1) * alpha)
        if np.abs(new[kept] - out[kept]).mean() < MIN_VISIBLE:
            rot = rng.uniform(0, 2 * np.pi)  # too faint to see in this eye: a label without a lesion
            gain = min(gain * 1.25, 1.3)
            continue
        out[...] = new
        label |= kept
        return dict(case=les["case"], area=les["area"], rot_deg=round(float(np.degrees(rot)), 1),
                    scale=round(float(scale), 3), gain=round(float(gain), 3), flip=bool(flip),
                    pasted_px=int(kept.sum()))
    return None


def synth(target, bank, by_image, rng, centre, args):
    out = target["img"].astype(np.float32)
    label = np.zeros(out.shape, bool)
    iris, r_iris = target["iris"], iris_radius(target["iris"], centre)
    placed = []
    if rng.random() < 0.5:  # the whole lesion set of one source image, one shared transform
        src = list(by_image)[rng.integers(len(by_image))]
        rot, scale = rng.uniform(0, 2 * np.pi), float(np.exp(rng.uniform(np.log(SCALE_MIN), np.log(SCALE_MAX))))
        gain, flip = rng.uniform(0.5, 1.3), rng.random() < 0.5
        for i in by_image[src]:
            p = paste_one(out, label, iris, r_iris, centre, bank[i], rng, rot, scale, gain, flip, max_tries=1)
            if p:
                placed.append(p)
        mode = "set"
    else:
        for _ in range(int(rng.integers(1, 7))):
            les = bank[rng.integers(len(bank))]
            p = paste_one(out, label, iris, r_iris, centre, les, rng, rng.uniform(0, 2 * np.pi),
                          float(np.exp(rng.uniform(np.log(SCALE_MIN), np.log(SCALE_MAX)))), rng.uniform(0.5, 1.3),
                          rng.random() < 0.5)
            if p:
                placed.append(p)
        mode = "single"
    return np.clip(np.round(out), 0, 255).astype(np.uint8), label, mode, placed


def contact_sheet(items, path, n=24, cols=6, view=330):
    tiles = []
    for img, lab in items[:n]:
        o = (512 - view) // 2
        rgb = cv2.cvtColor(img[o:o + view, o:o + view], cv2.COLOR_GRAY2BGR)
        cs, _ = cv2.findContours(lab[o:o + view, o:o + view].astype(np.uint8), cv2.RETR_EXTERNAL,
                                 cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(rgb, cs, -1, (0, 0, 255), 1)
        tiles.append(rgb)
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True, help="source nnU-Net raw dataset (Dataset002 layout + iris mask folder)")
    ap.add_argument("--out-raw", required=True, help="nnU-Net raw folder to write the datasets into")
    ap.add_argument("--preprocessed", help="splits_final.json is also copied to <preprocessed>/<dataset>/")
    ap.add_argument("--first-id", type=int, default=30)
    ap.add_argument("--name", default="IrisPasteFold")
    ap.add_argument("--folds", type=int, nargs="*", help="outer folds to write (default: all)")
    ap.add_argument("--n-syn", type=int, default=200, help="synthetic images per fold")
    ap.add_argument("--min-area", type=int, default=10, help="smallest label component used as a source lesion")
    ap.add_argument("--iris-mask", default="iris_mask", help="mask folder in --raw (iris without lids and pupil)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--preview", help="folder for contact sheets of synthetic images (local only)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    raw = Path(args.raw)
    data, splits, subjects = load(raw, args.iris_mask)
    centre = (data[next(iter(data))]["img"].shape[1] / 2, data[next(iter(data))]["img"].shape[0] / 2)
    src_json = json.load(open(raw / "dataset.json"))
    folds = args.folds if args.folds is not None else list(range(len(splits)))
    names = {k: f"Dataset{args.first_id + k:03d}_{args.name}{k}" for k in folds}
    for k in folds:
        if (Path(args.out_raw) / names[k]).exists() and not args.overwrite:
            raise SystemExit(f"{names[k]} exists (use --overwrite)")
    info = {"args": vars(args), "datasets": {}}
    for k in folds:
        rng = np.random.default_rng(args.seed + k)
        val = set(splits[k]["val"])
        train = [c for c in splits[k]["train"] if c in data]
        val_subjects = {data[c]["subject"] for c in val if c in data}
        bank, by_image = build_bank(data, train, centre, args.min_area)
        assert not {b["subject"] for b in bank} & val_subjects, "leak: a validation subject in the lesion bank"
        targets = [c for c in train if not data[c]["gt"].any()]
        assert not {data[c]["subject"] for c in targets} & val_subjects, "leak: a validation subject as target"
        dst = Path(args.out_raw) / names[k]
        if dst.exists():
            shutil.rmtree(dst)
        (dst / "imagesTr").mkdir(parents=True)
        (dst / "labelsTr").mkdir()
        for c in data:
            shutil.copy(raw / "imagesTr" / f"{c}_0000.png", dst / "imagesTr" / f"{c}_0000.png")
            shutil.copy(raw / "labelsTr" / f"{c}.png", dst / "labelsTr" / f"{c}.png")
        subj, split_k, records, preview = dict(subjects), dict(splits[k]), {}, []
        split_k["train"] = list(split_k["train"])
        for i in range(args.n_syn):
            t = targets[rng.integers(len(targets))]
            img, lab, mode, placed = synth(data[t], bank, by_image, rng, centre, args)
            if not placed:
                continue
            c = f"syn{k}_{i:04d}_{t}"
            cv2.imwrite(str(dst / "imagesTr" / f"{c}_0000.png"), img)
            cv2.imwrite(str(dst / "labelsTr" / f"{c}.png"), lab.astype(np.uint8))
            subj[c] = data[t]["subject"]
            split_k["train"].append(c)
            records[c] = dict(target=t, mode=mode, lesions=placed)
            if len(preview) < 24:
                preview.append((img, lab))
        new_splits = [dict(s) for s in splits]
        new_splits[k] = split_k
        json.dump(new_splits, open(dst / "splits_final.json", "w"), indent=1)
        json.dump(subj, open(dst / "case_subjects.json", "w"), indent=1)
        dj = dict(src_json)
        dj.update(name=f"{args.name}{k}", numTraining=len(data) + len(records),
                  description=f"NIR iris crops + {len(records)} lesion copy-paste images (leak-free for outer "
                              f"fold {k}: lesions and target eyes from its training subjects only); train fold {k} only")
        json.dump(dj, open(dst / "dataset.json", "w"), indent=2)
        if args.preprocessed:
            pre = Path(args.preprocessed) / names[k]
            pre.mkdir(parents=True, exist_ok=True)
            shutil.copy(dst / "splits_final.json", pre / "splits_final.json")
        if args.preview:
            Path(args.preview).mkdir(parents=True, exist_ok=True)
            contact_sheet(preview, Path(args.preview) / f"paste_fold{k}.jpg")
        n_les = [len(r["lesions"]) for r in records.values()]
        areas = [l["pasted_px"] for r in records.values() for l in r["lesions"]]
        info["datasets"][names[k]] = dict(outer_fold=k, bank_lesions=len(bank),
                                          bank_subjects=sorted({b["subject"] for b in bank}),
                                          val_subjects=sorted(val_subjects), targets=len(targets),
                                          synthetic=len(records), records=records)
        print(f"{names[k]}: bank {len(bank)} lesions from {sorted({b['subject'] for b in bank})} "
              f"(val {sorted(val_subjects)}), {len(records)} synthetic on {len(targets)} healthy eyes, "
              f"lesions/image median {np.median(n_les):.0f}, pasted area px p10/50/90 "
              f"{np.percentile(areas, 10):.0f}/{np.median(areas):.0f}/{np.percentile(areas, 90):.0f}", flush=True)
    json.dump(info, open(Path(args.out_raw) / f"{args.name}_paste_info.json", "w"), indent=1)


if __name__ == "__main__":
    main()
