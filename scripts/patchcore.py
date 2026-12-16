"""PatchCore anomaly detection on the iris crops, trained on healthy eyes only.

PatchCore (Roth et al., CVPR 2022, "Towards Total Recall in Industrial Anomaly Detection"):
  1. features of an ImageNet-pretrained CNN, frozen (layer2 + layer3 of WideResNet-50),
     each averaged over its 3x3 neighbourhood, layer3 upsampled to layer2 and concatenated,
     then reduced to --dim channels -> one feature vector per patch (stride 8 px of the input);
  2. memory bank = patch features of all *normal* training images;
  3. greedy coreset (k-centre on a random projection) keeps --coreset of the bank;
  4. anomaly score of a test patch = distance to its nearest neighbour in the bank,
     upsampled to the image and smoothed with a Gaussian (sigma 4 px).
No network is trained.

Here, per fold of the nnU-Net subject-wise split (splits_final.json):
  * bank: images without lesion from the training folds, only of subjects that have no lesion at all;
  * test: every image of the validation fold; predictions are kept inside the iris
    (circle of --roi-scale x limbus radius around the crop centre). Ground truth is not cut:
    lesion parts outside the circle count as missed, as in scripts/nnunet_eval.py;
    with --roi-mask NAME the region is further cut to <raw>/NAME/<case>.png (scripts/add_iris_mask.py:
    limbus minus eyelid caps minus fitted pupil). It only changes the evaluation (thresholds and
    predictions are taken inside it), so existing maps can be re-evaluated with --eval-only; the
    results then go to <out>/eval_<NAME>/;
  * maps are saved, so folds can run separately (e.g. on two GPUs) and be evaluated together.

--mode local (position-aware variant, not in the paper): the crops are centred on the limbus, so a
grid cell is roughly the same place of the eye in every image. Each test patch is compared only with
the normal patches whose cell is within --pos-radius px (default 32 px, about a quarter of the limbus
radius; fixed in advance) of its own, in every normal image. The upper rim is then judged against
upper rims (eyelids, eyelashes), the pupil margin against pupil margins. The full bank is kept
(no coreset); one window of ~200 images x 13 x 13 cells is searched per cell.

Evaluation (after the folds; --eval-only to redo it):
  threshold-free: pixel AUROC inside the iris on lesion images (pooled and per subject),
                  image AUROC lesion vs healthy (max score of the map);
  thresholded:    the threshold is a percentile p of healthy-eye pixel scores; for each fold both the
                  percentile value and the choice of p use the *other* folds only (leave-one-fold-out),
                  then the same metrics as scripts/nnunet_eval.py (lesion Dice / recall / precision,
                  regions found, healthy FP) plus the per-subject table.

Example (server, one GPU):
  python scripts/patchcore.py --out ~/iris_abnseg/patchcore --folds 0 1 2 3 4
  # or split:  CUDA_VISIBLE_DEVICES=1 ... --folds 0 1 2 --no-eval ; CUDA_VISIBLE_DEVICES=0 ... --folds 3 4
  #            then  python scripts/patchcore.py --out ~/iris_abnseg/patchcore --eval-only
Sheets of lesion images and of the healthy images with most false positives (image | anomaly map |
thresholded prediction) are written for viewing: they show irises, keep them local. fp_frequency.png
and the zone table in summary.md show where the false positives on healthy eyes are.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import re
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

VIEW = 320  # crop_iris.py --half 160 -> the real image is the central 320x320 of the 512 crop
PERCENTILES = [90, 95, 98, 99, 99.5, 99.8, 99.9, 99.95, 99.99]  # fixed in advance
SIGMA = 4.0


# ---------------------------------------------------------------- data
def safe_case(stem):
    return re.sub(r"[^A-Za-z0-9]+", "_", stem).strip("_")


def centre(a):
    y0 = (a.shape[0] - VIEW) // 2
    x0 = (a.shape[1] - VIEW) // 2
    return a[y0:y0 + VIEW, x0:x0 + VIEW]


def load_dataset(raw: Path, crop_params, limbus_r, roi_scale, roi_mask=None):
    subjects = json.load(open(raw / "case_subjects.json"))
    splits = None
    for p in [raw / "splits_final.json",
              Path(os.environ.get("nnUNet_preprocessed", "/nonexistent")) / raw.name / "splits_final.json"]:
        if p.exists():
            splits = json.load(open(p))
            break
    if splits is None:
        raise SystemExit("splits_final.json not found (raw folder or $nnUNet_preprocessed)")
    radius = {}
    for p in crop_params:
        for row in csv.DictReader(open(p)):
            radius[safe_case(row["stem"])] = float(row["limbus_r"]) * float(row.get("scale") or 1.0)
    yy, xx = np.mgrid[:VIEW, :VIEW]
    c = (VIEW - 1) / 2
    dist = np.hypot(yy - c, xx - c)
    data = {}
    for lp in sorted(glob.glob(str(raw / "labelsTr" / "*.png"))):
        case = Path(lp).stem
        img = centre(cv2.imread(str(raw / "imagesTr" / f"{case}_0000.png"), cv2.IMREAD_GRAYSCALE))
        gt = centre(cv2.imread(lp, cv2.IMREAD_GRAYSCALE)) > 0
        roi = dist <= roi_scale * radius.get(case, limbus_r)  # predictions are kept inside it only
        if roi_mask:
            m = cv2.imread(str(raw / roi_mask / f"{case}.png"), cv2.IMREAD_GRAYSCALE)
            if m is None:
                raise SystemExit(f"no mask {raw / roi_mask / case}.png (scripts/add_iris_mask.py)")
            roi &= centre(m) > 0
        data[case] = dict(img=img, gt=gt, gt_outside=int((gt & ~roi).sum()), roi=roi,
                          radius=radius.get(case, limbus_r), subject=subjects.get(case, case[:4]))
    fold_of = {c: k for k, f in enumerate(splits) for c in f["val"]}
    lesion_subjects = {d["subject"] for d in data.values() if d["gt"].any()}
    return data, splits, fold_of, lesion_subjects


# ---------------------------------------------------------------- features
BACKBONES = {  # name -> (torchvision constructor, channels of layer2, layer3)
    "wide_resnet50_2": ("wide_resnet50_2", 512, 1024),
    "resnet50": ("resnet50", 512, 1024),
    "resnet34": ("resnet34", 128, 256),
    "resnet18": ("resnet18", 128, 256),
}


class Extractor(torch.nn.Module):
    def __init__(self, name, dim):
        super().__init__()
        import torchvision
        ctor, _, _ = BACKBONES[name]
        net = getattr(torchvision.models, ctor)(weights="IMAGENET1K_V1")
        self.stem = torch.nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1)
        self.layer2, self.layer3 = net.layer2, net.layer3
        self.dim = dim
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    @torch.no_grad()
    def forward(self, x):  # x: B x 1 x H x W in [0, 1]
        x = (x.repeat(1, 3, 1, 1) - self.mean) / self.std  # NIR grey -> 3 identical channels
        f2 = self.layer2(self.stem(x))
        f3 = self.layer3(f2)
        f2 = F.avg_pool2d(f2, 3, 1, 1)  # locally aware patch features (3x3 neighbourhood)
        f3 = F.avg_pool2d(f3, 3, 1, 1)
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        f = torch.cat([f2, f3], 1)  # B x C x h x w
        b, c, h, w = f.shape
        f = f.permute(0, 2, 3, 1).reshape(-1, 1, c)
        f = F.adaptive_avg_pool1d(f, self.dim).reshape(b, h, w, self.dim)  # channel reduction
        return f


def extract(model, data, cases, size, device, batch=16):
    feats = {}
    for i in range(0, len(cases), batch):
        cs = cases[i:i + batch]
        x = np.stack([cv2.resize(data[c]["img"], (size, size), interpolation=cv2.INTER_LINEAR) for c in cs])
        x = torch.from_numpy(x).float().div(255).unsqueeze(1).to(device)
        f = model(x).half().cpu()
        for c, fc in zip(cs, f):
            feats[c] = fc
    return feats


# ---------------------------------------------------------------- PatchCore
def coreset(bank, ratio, device, proj_dim=128, seed=0):
    """greedy k-centre selection on a random projection (as in the paper)"""
    n = max(1, int(len(bank) * ratio))
    if n >= len(bank):
        return bank
    g = torch.Generator().manual_seed(seed)
    proj = torch.randn(bank.shape[1], proj_dim, generator=g) / math.sqrt(proj_dim)
    z = torch.cat([bank[i:i + 65536].float().to(device) @ proj.to(device) for i in range(0, len(bank), 65536)])
    sel = [int(torch.randint(len(z), (1,), generator=g))]
    mind = ((z - z[sel[0]]) ** 2).sum(1)
    for _ in range(n - 1):
        j = int(torch.argmax(mind))
        sel.append(j)
        mind = torch.minimum(mind, ((z - z[j]) ** 2).sum(1))
    return bank[torch.tensor(sel)]


def nn_distance(q, bank, chunk=4096):
    """distance of each query to its nearest bank vector (q, bank on the same device, float32)"""
    bb = (bank ** 2).sum(1)
    out = []
    for i in range(0, len(q), chunk):
        x = q[i:i + chunk]
        d2 = (x ** 2).sum(1, keepdim=True) + bb[None] - 2 * x @ bank.T
        out.append(d2.min(1).values.clamp_min(0).sqrt())
    return torch.cat(out)


def to_map(grid):
    """patch score grid (h x w tensor) -> VIEW x VIEW anomaly map, upsampled and Gaussian-smoothed"""
    s = F.interpolate(grid[None, None].float(), size=(VIEW, VIEW), mode="bilinear", align_corners=False)
    k = int(2 * round(4 * SIGMA) + 1)
    return cv2.GaussianBlur(s[0, 0].cpu().numpy(), (k, k), SIGMA)


def score_map(feat, bank, device):
    h, w, d = feat.shape
    return to_map(nn_distance(feat.reshape(-1, d).float().to(device), bank).reshape(h, w))


def local_score_grids(queries, bank, r):
    """position-aware PatchCore: each test patch at grid cell (i, j) is compared only with the normal
    patches whose cell lies within r cells (Chebyshev) of (i, j), in every normal image.
    queries: M x h x w x d, bank: N x h x w x d (same device). Returns M x h x w distances."""
    m, h, w, d = queries.shape
    out = torch.empty(m, h, w, device=queries.device)
    for i in range(h):
        i0, i1 = max(0, i - r), min(h, i + r + 1)
        for j in range(w):
            j0, j1 = max(0, j - r), min(w, j + r + 1)
            cand = bank[:, i0:i1, j0:j1].reshape(-1, d).float()
            out[:, i, j] = nn_distance(queries[:, i, j].float(), cand, chunk=m)
    return out


def run_fold(k, args, data, splits, lesion_subjects, feats, device):
    train, val = splits[k]["train"], splits[k]["val"]
    normal = [c for c in train if c in data and not data[c]["gt"].any() and data[c]["subject"] not in lesion_subjects]
    val = [c for c in val if c in data]
    t0 = time.time()
    if args.mode == "local":  # full bank kept per position, no coreset
        bank = torch.stack([feats[c] for c in normal]).to(device)  # N x h x w x d (float16)
        full = bank.shape[0] * bank.shape[1] * bank.shape[2]
        r = round(args.pos_radius / (VIEW / bank.shape[1]))
        t1 = time.time()
        maps = {}
        for i in range(0, len(val), 32):
            cs = val[i:i + 32]
            grids = local_score_grids(torch.stack([feats[c] for c in cs]).to(device), bank, r)
            maps.update({c: to_map(g) for c, g in zip(cs, grids)})
        kept = full
        print(f"fold {k}: position window +-{r} cells (+-{r * VIEW / bank.shape[1]:.0f} px of the iris crop)")
    else:
        bank = torch.cat([feats[c].reshape(-1, feats[c].shape[-1]) for c in normal])
        full = len(bank)
        bank = coreset(bank, args.coreset, device).float().to(device)
        kept = len(bank)
        t1 = time.time()
        maps = {c: score_map(feats[c], bank, device) for c in val}
    t2 = time.time()
    fold_dir = Path(args.out) / f"fold_{k}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(fold_dir / "maps.npz", **{c: m.astype(np.float16) for c, m in maps.items()})
    info = dict(fold=k, mode=args.mode, normal_images=len(normal), bank_full=full, bank=kept,
                coreset_s=round(t1 - t0, 1), scoring_s=round(t2 - t1, 1), val=len(maps))
    json.dump(info, open(fold_dir / "info.json", "w"), indent=1)
    print(f"fold {k}: bank {full} -> {kept} patches from {len(normal)} healthy images "
          f"({info['coreset_s']} s), scored {len(maps)} images ({info['scoring_s']} s)")


# ---------------------------------------------------------------- evaluation
def auroc(pos, neg):
    """Mann-Whitney AUROC; ties count half"""
    pos, neg = np.asarray(pos, np.float64), np.asarray(neg, np.float64)
    if not len(pos) or not len(neg):
        return float("nan")
    uniq, inv, counts = np.unique(np.concatenate([pos, neg]), return_inverse=True, return_counts=True)
    avg_rank = np.cumsum(counts) - (counts - 1) / 2  # average 1-based rank of each distinct value (ties)
    r_pos = avg_rank[inv[:len(pos)]].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def ratio(a, b):
    return a / b if b else float("nan")


def object_counts(gt, pred):
    gn, gl = cv2.connectedComponents(gt.astype(np.uint8), connectivity=8)
    pn, pl = cv2.connectedComponents(pred.astype(np.uint8), connectivity=8)
    hit = len(set(np.unique(gl[pred])) - {0})
    fp = len(set(range(1, pn)) - set(np.unique(pl[gt])))
    return gn - 1, hit, fp


def predict(m, roi, thr):
    return (m > thr) & roi


def metrics(cases, data, maps, thr_of):
    tp = fp = fn = 0
    obj = defaultdict(int)
    healthy_fp = healthy = 0
    rows = []
    for c in cases:
        d, m = data[c], maps[c]
        pred = predict(m, d["roi"], thr_of[c])
        gt = d["gt"]
        a, b, e = int((pred & gt).sum()), int((pred & ~gt).sum()), int((~pred & gt).sum())
        n_gt, n_hit, n_fp = object_counts(gt, pred)
        lesion = bool(gt.any())
        if lesion:
            tp, fp, fn = tp + a, fp + b, fn + e
        else:
            healthy += 1
            healthy_fp += int(pred.any())
        obj["gt_regions"] += n_gt
        obj["found_regions"] += n_hit
        obj["fp_regions"] += n_fp
        rows.append(dict(case=c, subject=d["subject"], lesion=int(lesion), dice=ratio(2 * a, 2 * a + b + e),
                         tp=a, fp=b, fn=e, gt_regions=n_gt, found_regions=n_hit, fp_regions=n_fp,
                         pred_px=int(pred.sum()), max_score=float(m[d["roi"]].max())))
    res = dict(lesion_dice_pooled=ratio(2 * tp, 2 * tp + fp + fn), lesion_recall_pooled=ratio(tp, tp + fn),
               lesion_precision_pooled=ratio(tp, tp + fp), healthy_fp_rate=ratio(healthy_fp, healthy),
               region_detect_rate=ratio(obj["found_regions"], obj["gt_regions"]),
               fp_regions_per_image=ratio(obj["fp_regions"], len(cases)), **obj)
    return res, rows


def healthy_pixels(cases, data, maps):
    return np.concatenate([maps[c][data[c]["roi"]] for c in cases if not data[c]["gt"].any()]).astype(np.float32)


def evaluate(args, data, splits, fold_of, wandb_mod):
    out = Path(args.out)
    maps, folds = {}, []
    for p in sorted(out.glob("fold_*/maps.npz")):
        k = int(p.parent.name.split("_")[1])
        z = np.load(p)
        maps.update({c: z[c].astype(np.float32) for c in z.files})
        folds.append(k)
    if not folds:
        raise SystemExit(f"no maps in {out}/fold_*/")
    if getattr(args, "roi_mask", None):  # same maps, other evaluation region: keep results apart
        out = out / f"eval_{args.roi_mask}"
        out.mkdir(exist_ok=True)
    log = lambda m: print(f"[eval {time.strftime('%H:%M:%S')}] {m}", flush=True)
    log(f"loaded {len(maps)} maps of folds {folds}")
    cases = [c for c in maps if c in data]
    by_fold = defaultdict(list)
    for c in cases:
        by_fold[fold_of[c]].append(c)
    setting = (f"position-aware, window +-{args.pos_radius:g} px" if args.mode == "local" else f"coreset {args.coreset}")
    if getattr(args, "roi_mask", None):
        setting += f", region = iris circle & {args.roi_mask}"
    lines = [f"# PatchCore ({args.backbone}, input {args.size}, {setting}) — folds {folds}", ""]

    # threshold-free
    lesion_cases = [c for c in cases if data[c]["gt"].any()]
    healthy_cases = [c for c in cases if not data[c]["gt"].any()]
    pos = np.concatenate([maps[c][data[c]["gt"]] for c in lesion_cases]) if lesion_cases else []
    neg = np.concatenate([maps[c][data[c]["roi"] & ~data[c]["gt"]] for c in lesion_cases]) if lesion_cases else []
    pix_auc = auroc(pos, neg)
    img_auc = auroc([maps[c][data[c]["roi"]].max() for c in lesion_cases],
                    [maps[c][data[c]["roi"]].max() for c in healthy_cases])
    log(f"AUROC done (pixel {pix_auc:.3f}, image {img_auc:.3f})")
    lines += ["## Threshold-free", "",
              f"- pixel AUROC on lesion images (lesion pixels vs non-lesion pixels inside the iris): **{pix_auc:.3f}**",
              f"- image AUROC (max score, lesion vs healthy images): **{img_auc:.3f}**",
              "- note: scores of different folds come from different memory banks; pooled AUROC mixes them", ""]

    # thresholded, leave-one-fold-out
    hp = {k: healthy_pixels(by_fold[k], data, maps) for k in folds}
    thr_cache = {}
    def thr_from(ref_folds, p):  # percentile p of the healthy pixels of ref_folds (cached: few distinct sets)
        key = tuple(sorted(ref_folds))
        if key not in thr_cache:
            thr_cache[key] = np.concatenate([hp[j] for j in key])
            thr_cache[key, "pct"] = dict(zip(PERCENTILES, np.percentile(thr_cache[key], PERCENTILES)))
        return float(thr_cache[key, "pct"][p])
    sweep = []
    for p in PERCENTILES:  # each fold's threshold = percentile p of the other folds' healthy pixels
        thr_of = {c: thr_from([j for j in folds if j != fold_of[c]] or folds, p) for c in cases}
        res, _ = metrics(cases, data, maps, thr_of)
        sweep.append((p, res))
        log(f"sweep p={p}: Dice {res['lesion_dice_pooled']:.3f}")
    chosen, thr_of = {}, {}
    for k in folds:
        ref = [j for j in folds if j != k]
        if not ref:
            chosen[k] = None
            continue
        ref_cases = [c for j in ref for c in by_fold[j]]
        best = None
        for p in PERCENTILES:  # choose p on the other folds, thresholds also from their other folds
            t = {c: thr_from([j for j in folds if j != fold_of[c] and j != k] or ref, p) for c in ref_cases}
            d = metrics(ref_cases, data, maps, t)[0]["lesion_dice_pooled"]
            if best is None or (np.isfinite(d) and d > best[1]):
                best = (p, d)
        chosen[k] = best[0]
        log(f"fold {k}: percentile chosen on the other folds = {best[0]}")
        for c in by_fold[k]:
            thr_of[c] = thr_from(ref, best[0])
    lines += ["## Threshold sweep (threshold = percentile p of healthy-eye pixel scores of the other folds)", "",
              "| p | Dice | recall | precision | regions found | healthy FP | false regions / image |",
              "|---|---|---|---|---|---|---|"]
    for p, r in sweep:
        lines.append(f"| {p} | {r['lesion_dice_pooled']:.3f} | {r['lesion_recall_pooled']:.3f} | "
                     f"{r['lesion_precision_pooled']:.3f} | {r['found_regions']}/{r['gt_regions']} | "
                     f"{r['healthy_fp_rate']:.3f} | {r['fp_regions_per_image']:.2f} |")
    if None in chosen.values():
        lines += ["", "Only one fold: no leave-one-fold-out threshold."]
        res = rows = None
    else:
        res, rows = metrics(cases, data, maps, thr_of)
        lines += ["", f"## Leave-one-fold-out threshold (p chosen per fold: {chosen})", "",
                  "| fold | lesion subject(s) | Dice | recall | precision | regions found | healthy FP |",
                  "|---|---|---|---|---|---|---|"]
        for k in folds:
            r, _ = metrics(by_fold[k], data, maps, thr_of)
            subj = sorted({data[c]["subject"] for c in by_fold[k] if data[c]["gt"].any()})
            lines.append(f"| {k} | {', '.join(subj)} | {r['lesion_dice_pooled']:.3f} | {r['lesion_recall_pooled']:.3f} | "
                         f"{r['lesion_precision_pooled']:.3f} | {r['found_regions']}/{r['gt_regions']} | "
                         f"{r['healthy_fp_rate']:.3f} |")
        lines.append(f"| **all** | | **{res['lesion_dice_pooled']:.3f}** | {res['lesion_recall_pooled']:.3f} | "
                     f"{res['lesion_precision_pooled']:.3f} | {res['found_regions']}/{res['gt_regions']} | "
                     f"{res['healthy_fp_rate']:.3f} |")
        with open(out / "per_image.csv", "w", newline="") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    # per subject
    lines += ["", "## Per lesion subject", "",
              "| subject | fold | pixel AUROC | regions found | lesion pixel recall | Dice |", "|---|---|---|---|---|---|"]
    subj_rows = []
    for s in sorted({data[c]["subject"] for c in lesion_cases}):
        cs = [c for c in lesion_cases if data[c]["subject"] == s]
        a = auroc(np.concatenate([maps[c][data[c]["gt"]] for c in cs]),
                  np.concatenate([maps[c][data[c]["roi"] & ~data[c]["gt"]] for c in cs]))
        row = dict(subject=s, fold=fold_of[cs[0]], pixel_auroc=a)
        if rows:
            rr = [r for r in rows if r["case"] in cs]
            tp, fp, fn = (sum(r[x] for r in rr) for x in ("tp", "fp", "fn"))
            row.update(found=f"{sum(r['found_regions'] for r in rr)}/{sum(r['gt_regions'] for r in rr)}",
                       recall=ratio(tp, tp + fn), dice=ratio(2 * tp, 2 * tp + fp + fn))
        subj_rows.append(row)
        lines.append(f"| {s} | {row['fold']} | {a:.3f} | {row.get('found', '–')} | "
                     f"{row.get('recall', float('nan')):.3f} | {row.get('dice', float('nan')):.3f} |")
    gt_out = sum(data[c]["gt_outside"] for c in lesion_cases)
    n_gt = sum(int(data[c]["gt"].sum()) for c in lesion_cases)
    lines += ["", f"Lesion pixels outside the evaluation region (predictions are cut there, so they count as missed): "
                  f"{gt_out} of {n_gt} ({100 * ratio(gt_out, n_gt):.1f} %)"]
    text = "\n".join(lines) + "\n"
    (out / "summary.md").write_text(text)
    print(text)

    if rows:
        loc_lines = fp_locations(out, data, maps, healthy_cases, thr_of)
        text += "\n" + "\n".join(loc_lines) + "\n"
        (out / "summary.md").write_text(text)
        print("\n".join(loc_lines))
    if args.sheets:
        log("writing sheets")
        write_sheets(out, data, maps, lesion_cases, thr_of if rows else None)
        if rows:
            write_healthy_sheet(out, data, maps, healthy_cases, thr_of)

    if wandb_mod:
        run = wandb_mod.init(project=args.project, entity=args.entity or None, group="patchcore",
                             name=f"patchcore-{'local' + format(args.pos_radius, 'g') + 'px-' if args.mode == 'local' else ''}"
                                  f"{args.backbone}-{args.size}-cv-folds{''.join(map(str, folds))}"
                                  f"{'-' + args.roi_mask if getattr(args, 'roi_mask', None) else ''}",
                             job_type="eval", config=dict(method="PatchCore", mode=args.mode, pos_radius=args.pos_radius,
                                                          backbone=args.backbone, size=args.size,
                                                          dim=args.dim, coreset=args.coreset, roi_scale=args.roi_scale,
                                                          roi_mask=getattr(args, "roi_mask", None),
                                                          folds=folds, chosen_percentile=chosen))
        log = {"cv/pixel_auroc": pix_auc, "cv/image_auroc": img_auc}
        if res:
            log.update({f"cv/{k}": v for k, v in res.items()})
        cols = ["subject", "fold", "pixel_auroc", "found", "recall", "dice"]
        log["per_subject"] = wandb_mod.Table(columns=cols, data=[[r.get(c) for c in cols] for r in subj_rows])
        log["threshold_sweep"] = wandb_mod.Table(
            columns=["percentile", "dice", "recall", "precision", "regions_found", "healthy_fp_rate"],
            data=[[p, r["lesion_dice_pooled"], r["lesion_recall_pooled"], r["lesion_precision_pooled"],
                   r["found_regions"], r["healthy_fp_rate"]] for p, r in sweep])
        run.log(log)
        run.finish()
        print(f"W&B -> {run.url}")


REFLECTION_GREY, REFLECTION_PX = 230, 5  # fixed: pixels within 5 px of a grey level >= 230 = reflection


def fp_locations(out, data, maps, healthy_cases, thr_of):
    """where the false positives on healthy eyes are: share of FP pixels per zone vs share of iris area,
    and fp_frequency.png (how often each pixel is predicted over the healthy eyes; no iris image in it)"""
    zones = ["reflection (<=5 px from grey >= 230)", "upper band (> 0.5 r above centre)",
             "lower band (> 0.5 r below centre)", "outer ring (r > 0.9 limbus r)", "inner disc (r < 0.45 limbus r)"]
    fp_px, area_px = np.zeros(len(zones)), np.zeros(len(zones))
    tot_fp = tot_area = 0
    freq = np.zeros((VIEW, VIEW), np.float64)
    yy, xx = np.mgrid[:VIEW, :VIEW]
    c0 = (VIEW - 1) / 2
    dist = np.hypot(yy - c0, xx - c0)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * REFLECTION_PX + 1,) * 2)
    for c in healthy_cases:
        d, m = data[c], maps[c]
        pred = predict(m, d["roi"], thr_of[c])
        freq += pred
        r = d["radius"]
        refl = cv2.dilate((d["img"] >= REFLECTION_GREY).astype(np.uint8), kernel).astype(bool)
        masks = [refl, yy < c0 - 0.5 * r, yy > c0 + 0.5 * r, dist > 0.9 * r, dist < 0.45 * r]
        for i, z in enumerate(masks):
            fp_px[i] += (pred & z).sum()
            area_px[i] += (d["roi"] & z).sum()
        tot_fp += pred.sum()
        tot_area += d["roi"].sum()
    lines = ["## Where the false positives on healthy eyes are", "",
             f"{len(healthy_cases)} healthy images, {int(tot_fp)} false-positive pixels. A zone holding much more of the "
             "false positives than of the iris area attracts them (zones overlap).", "",
             "| zone | share of FP pixels | share of iris area | ratio |", "|---|---|---|---|"]
    for z, f, a in zip(zones, fp_px, area_px):
        sf, sa = ratio(f, tot_fp), ratio(a, tot_area)
        lines.append(f"| {z} | {sf:.3f} | {sa:.3f} | {ratio(sf, sa):.2f} |")
    freq /= max(len(healthy_cases), 1)
    img = cv2.applyColorMap((np.clip(freq / max(freq.max(), 1e-8), 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    r = int(round(np.median([data[c]["radius"] for c in healthy_cases])))
    cv2.circle(img, (VIEW // 2, VIEW // 2), r, (255, 255, 255), 1)
    img = cv2.resize(img, (640, 640), interpolation=cv2.INTER_NEAREST)
    cv2.putText(img, f"FP frequency on healthy eyes (max {freq.max():.2f}); circle = median limbus", (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(out / "fp_frequency.png"), img)
    lines += ["", "fp_frequency.png: share of healthy images predicted at each pixel (no iris image in it)."]
    return lines


def tile_row(d, m, lo, hi, pred=None, size=200):
    rgb = np.repeat(d["img"][..., None], 3, 2)
    a = rgb.copy()
    cnts, _ = cv2.findContours(d["gt"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(a, cnts, -1, (255, 0, 0), 1)
    heat = np.clip((m - lo) / (hi - lo + 1e-8), 0, 1)
    heat = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1].copy()
    heat[~d["roi"]] //= 3
    cv2.drawContours(heat, cnts, -1, (255, 255, 255), 1)
    row = [a, heat]
    if pred is not None:
        o = rgb.astype(np.float32)
        for msk, col in ((d["gt"] & ~pred, (255, 0, 0)), (pred & ~d["gt"], (0, 0, 255)), (d["gt"] & pred, (0, 255, 0))):
            o[msk] = 0.5 * o[msk] + 0.5 * np.array(col, np.float32)
        row.append(o.clip(0, 255).astype(np.uint8))
    return np.concatenate([cv2.resize(t, (size, size), interpolation=cv2.INTER_AREA) for t in row], 1)


def write_healthy_sheet(out, data, maps, healthy_cases, thr_of, n=30):
    """healthy images with the largest false-positive area: [image | anomaly map | FP in blue]"""
    preds = {c: predict(maps[c], data[c]["roi"], thr_of[c]) for c in healthy_cases}
    worst = sorted((c for c in healthy_cases if preds[c].any()), key=lambda c: -preds[c].sum())[:n]
    if not worst:
        return
    lo = min(float(np.percentile(maps[c][data[c]["roi"]], 1)) for c in worst)
    hi = max(float(maps[c][data[c]["roi"]].max()) for c in worst)
    tiles = [tile_row(data[c], maps[c], lo, hi, preds[c]) for c in worst]
    cols = 2  # two image triplets per row
    rows = [np.concatenate(tiles[i:i + cols] + [np.full_like(tiles[0], 255)] * (cols - len(tiles[i:i + cols])), 1)
            for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(out / "sheet_healthy_fp.jpg"), cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 88])


def write_sheets(out, data, maps, lesion_cases, thr_of, size=200):
    """per lesion subject: rows of [image + GT outline | anomaly map | prediction overlay]"""
    by_subj = defaultdict(list)
    for c in lesion_cases:
        by_subj[data[c]["subject"]].append(c)
    for s, cs in by_subj.items():
        lo = min(float(np.percentile(maps[c][data[c]["roi"]], 1)) for c in cs)
        hi = max(float(maps[c][data[c]["roi"]].max()) for c in cs)
        tiles = [tile_row(data[c], maps[c], lo, hi, predict(maps[c], data[c]["roi"], thr_of[c]) if thr_of else None, size)
                 for c in cs]
        sheet = np.concatenate(tiles, 0)
        cv2.imwrite(str(out / f"sheet_{s}.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default=os.path.join(os.environ.get("nnUNet_raw", "nnunet/raw"), "Dataset002_IrisTissueHealthy"))
    ap.add_argument("--out", default="outputs/patchcore")
    ap.add_argument("--folds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    ap.add_argument("--backbone", default="wide_resnet50_2", choices=list(BACKBONES))
    ap.add_argument("--size", type=int, default=448, help="input size the 320x320 iris crop is resized to")
    ap.add_argument("--dim", type=int, default=1024, help="feature channels after reduction")
    ap.add_argument("--coreset", type=float, default=0.1, help="share of the memory bank kept (global mode)")
    ap.add_argument("--mode", choices=["global", "local"], default="global",
                    help="global = original PatchCore; local = compare each patch only with normal patches "
                         "at nearby positions (no coreset)")
    ap.add_argument("--pos-radius", type=float, default=32.0,
                    help="local mode: half-width of the position window in px of the 320x320 iris crop")
    ap.add_argument("--roi-scale", type=float, default=1.1, help="iris circle radius / limbus radius")
    ap.add_argument("--roi-mask", default=None,
                    help="also cut the region to <raw>/NAME/<case>.png, e.g. iris_mask (scripts/add_iris_mask.py)")
    ap.add_argument("--limbus-r", type=float, default=130.0, help="limbus radius (px) without --crop-params")
    ap.add_argument("--crop-params", nargs="*", default=[], help="crop_params.csv of crop_iris.py")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--no-sheets", dest="sheets", action="store_false")
    ap.add_argument("--wandb", action="store_true", help="log the evaluation to W&B (no images)")
    ap.add_argument("--project", default=os.environ.get("nnUNet_wandb_project", "iris-abnseg"))
    ap.add_argument("--entity", default=os.environ.get("WANDB_ENTITY", ""))
    ap.add_argument("--device", default="")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg_p = out / "config.json"
    if args.eval_only and cfg_p.exists():  # keep the settings the maps were made with
        for k, v in json.load(open(cfg_p)).items():
            if k in ("backbone", "size", "dim", "coreset", "roi_scale", "limbus_r", "crop_params", "mode", "pos_radius"):
                setattr(args, k, v)
    print(f"loading dataset {args.raw}", flush=True)
    data, splits, fold_of, lesion_subjects = load_dataset(Path(args.raw), args.crop_params, args.limbus_r,
                                                          args.roi_scale, args.roi_mask)

    if not args.eval_only:
        device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else
                                              "mps" if torch.backends.mps.is_available() else "cpu"))
        json.dump({k: v for k, v in vars(args).items() if k not in ("eval_only", "no_eval", "folds")},
                  open(cfg_p, "w"), indent=1)
        print(f"device {device}; lesion subjects {sorted(lesion_subjects)}")
        model = Extractor(args.backbone, args.dim).to(device).eval()
        need = sorted({c for k in args.folds for c in splits[k]["train"] + splits[k]["val"] if c in data})
        t0 = time.time()
        feats = extract(model, data, need, args.size, device)
        print(f"features of {len(feats)} images {tuple(next(iter(feats.values())).shape)} in {time.time() - t0:.0f} s")
        for k in args.folds:
            run_fold(k, args, data, splits, lesion_subjects, feats, device)

    if not args.no_eval:
        wandb_mod = None
        if args.wandb:
            import wandb as wandb_mod
        evaluate(args, data, splits, fold_of, wandb_mod)
    print(f"written to {out}/ (sheet_*.jpg show iris images: keep them local)")


if __name__ == "__main__":
    main()
