"""Evaluate nnU-Net out-of-fold validation predictions and sweep the probability threshold.

Command-line version of the evaluation and threshold-sweep cells of notebooks/nnunet_colab.ipynb,
for running on a server. Paths come from the nnUNet_raw / nnUNet_results environment variables.

    python scripts/nnunet_eval.py --folds 0 1            # evaluation + threshold sweep, logged to W&B
    python scripts/nnunet_eval.py --folds 0 1 --no-wandb # print only
    python scripts/nnunet_eval.py --trainer nnUNetTrainerWandbImages_100epochs \
        nnUNetTrainerWandbImagesTversky_100epochs          # several settings + comparison table
    python scripts/nnunet_eval.py --dataset 'Dataset01{fold}_IrisAnomalyFold{fold}'  # one dataset per fold

Evaluation (per fold and pooled over folds): lesion Dice / recall / precision pooled over lesion
pixels, healthy false-positive rate, and lesion-level detection: each connected GT region counts
as found if any predicted pixel touches it (small lesions weigh as much as large ones here;
``--min-gt-px 3`` leaves out GT regions under 3 px, i.e. label fragments, from these counts). With W&B, each fold's images and metrics go into that fold's
training run (wandb_run.json written by nnUNetTrainerWandbImages).

Threshold sweep: reads validation/*.npz (needs training with --npz). The leave-one-fold-out line
picks each fold's threshold on the other folds only, so it is the honest estimate.

Boundary tolerance: ``nsd`` is the normalized surface Dice (Nikolov et al. 2021) with tolerance
``--tolerance`` px (default 5, half the ~10 px pen stroke of the annotations): the share of the
predicted and GT contours that lie within the tolerance of the other contour, over lesion images
(pooled over contour pixels, and as a mean over images). It is reported next to the pixel Dice,
not instead of it.

Ensemble: ``--ensemble 'Dataset04{fold}_IrisPasteSeed100Fold{fold}:nnUNetTrainerWandbImagesTversky_100epochs'``
averages the validation probabilities (*.npz) of the main model and the listed models (same
validation cases) and thresholds the mean at 0.5; the sweep uses the mean too. Ensemble runs are
logged as separate W&B eval runs (``<setting>-ens<n>``), not into a training run.

Restriction to a region: ``--restrict-mask DIR`` (or a folder name inside the raw dataset) sets
predictions and probabilities to 0 outside ``DIR/<case>.png``, e.g. the iris without lids and pupil
(``$nnUNet_raw/Dataset002_IrisTissueHealthy/iris_mask``, scripts/add_iris_mask.py). Only the
prediction is cut; GT outside the region still counts (as missed). Runs get ``-inmask``.

With several --trainer values, a comparison of the settings (per-fold Dice, mean over folds,
pooled metrics, lesion regions found) is printed and logged to W&B as ``compare-<settings>``.
Runs are named by setting (``tversky-100ep-fold0-...``, ``baseline-100ep-cv-summary``); training
runs named by older versions get the setting prefix when evaluated.
"""
import argparse
import glob
import json
import re
import os

import cv2
import numpy as np

THRESHOLDS = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7]
MAX_IMAGES = 32  # healthy false-positive images shown per fold (worst first)
VIEW = 320  # centre crop shown in W&B (crop_iris.py --half 160 -> 320x320 of real image)
MIN_GT_PX = 0  # --min-gt-px: GT regions smaller than this are not counted as lesion regions
TOL = 5.0  # --tolerance: boundary tolerance (px) of the normalized surface Dice
RESTRICT = None  # --restrict-mask: folder of region masks; predictions outside are set to 0


def region(raw, case):
    """region mask of --restrict-mask for this case (None: no restriction)"""
    if not RESTRICT:
        return None
    folder = RESTRICT if os.path.isdir(RESTRICT) else os.path.join(raw, RESTRICT)
    m = cv2.imread(os.path.join(folder, f"{case}.png"), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise SystemExit(f"--restrict-mask: no {folder}/{case}.png")
    return m > 0


def setting_label(trainer_name, dataset_name=""):
    """same as in nnUNetTrainerWandbImages.py: baseline-100ep, tversky-100ep, tversky-fg66-1000ep, ...;
    ``anom-`` in front for the datasets with the PatchCore anomaly-map channel"""
    prefix = "nnUNetTrainerWandbImages"
    tag = ("anommask-" if "AnomalyMask" in dataset_name else "anom-" if "Anomaly" in dataset_name
           else "pastehard-" if "PasteHard" in dataset_name else "paste-" if "Paste" in dataset_name else "obs-" if "Obstruction" in dataset_name else "")
    seed = re.search(r"Seed(\d+)", dataset_name)  # lesion_paste.py --name IrisPasteSeed<N>Fold
    if seed:
        tag = tag[:-1] + f"-seed{seed.group(1)}-"
    if "ZeroFix" in dataset_name:  # crop_iris.py without --keep-zeros: no zero pixels inside the image
        tag += "zfix-"
    if not trainer_name.startswith(prefix):
        return tag + trainer_name
    rest, epochs = trainer_name[len(prefix):], "1000"
    if rest.endswith("epochs") and "_" in rest:
        rest, ep = rest.rsplit("_", 1)
        epochs = ep[:-len("epochs")]
    parts = [p for p in ("Tversky", "FG66", "CC") if p in rest]
    return tag + "-".join([p.lower() for p in parts] or ["baseline"]) + f"-{epochs}ep"


def overlay_rgb(gray, gt, pred, alpha=0.5):
    """red = GT only (missed), blue = prediction only (false positive), green = overlap (hit)"""
    rgb = np.repeat(gray[..., None], 3, axis=2).astype(np.float32)
    gt, pred = gt.astype(bool), pred.astype(bool)
    for m, col in ((gt & ~pred, (255, 0, 0)), (pred & ~gt, (0, 0, 255)), (gt & pred, (0, 255, 0))):
        rgb[m] = (1 - alpha) * rgb[m] + alpha * np.array(col, np.float32)
    return rgb.clip(0, 255).astype(np.uint8)


def ratio(a, b):
    return a / b if b else float("nan")


def centre(img, *ms):
    h, w = img.shape
    y0, x0 = max((h - VIEW) // 2, 0), max((w - VIEW) // 2, 0)
    sl = (slice(y0, y0 + VIEW), slice(x0, x0 + VIEW))
    return (img[sl], *[x[sl] for x in ms])


def components(mask):
    """connected regions (8-connectivity) as a label image and their count"""
    n, lab = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    return lab, n - 1


def object_counts(gt, pred):
    """GT regions, GT regions touched by the prediction, predicted regions touching no GT"""
    gl, gn = components(gt)
    pl, pn = components(pred)
    ids = set(range(1, gn + 1))
    if MIN_GT_PX > 0:  # tiny label fragments: not counted (a prediction touching one is no false region)
        ids = {i for i, a in enumerate(np.bincount(gl.ravel(), minlength=gn + 1)) if i and a >= MIN_GT_PX}
        gn = len(ids)
    hit = len((set(np.unique(gl[pred])) - {0}) & ids)
    fp = len(set(range(1, pn + 1)) - set(np.unique(pl[gt])))
    return gn, hit, fp


def contour(mask):
    """boundary pixels of a mask: mask minus its 3x3 erosion (pixels on the image edge count too)"""
    m = mask.astype(np.uint8)
    er = cv2.erode(np.pad(m, 1), np.ones((3, 3), np.uint8))[1:-1, 1:-1]
    return mask & (er == 0)


def surface_counts(gt, pred, tol):
    """(GT contour px within tol of the predicted contour, predicted contour px within tol of the GT
    contour, GT contour px, predicted contour px): the parts of the normalized surface Dice"""
    bg, bp = contour(gt), contour(pred)
    ng, npx = int(bg.sum()), int(bp.sum())
    if not ng or not npx:
        return 0, 0, ng, npx

    def dist_to(b):  # distance of every pixel to the nearest pixel of contour b
        return cv2.distanceTransform((~b).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return int((dist_to(bp)[bg] <= tol).sum()), int((dist_to(bg)[bp] <= tol).sum()), ng, npx


def case_names(base, fold, ext):
    return [os.path.basename(p)[:-len(ext)] for p in sorted(glob.glob(f"{base}/fold_{fold}/validation/*{ext}"))]


def predictions(bases, fold):
    """(case, binary prediction) over the validation cases. One model: nnU-Net's own PNG.
    Several (ensemble): mean of the saved probabilities, thresholded at 0.5."""
    if len(bases) == 1:
        for case in case_names(bases[0], fold, ".png"):
            yield case, cv2.imread(f"{bases[0]}/fold_{fold}/validation/{case}.png", cv2.IMREAD_GRAYSCALE) > 0
        return
    for case, prob in probabilities(bases, fold):
        yield case, prob >= 0.5


def probabilities(bases, fold):
    """(case, foreground probability), averaged over the models in bases (same validation cases)"""
    cases = case_names(bases[0], fold, ".npz")
    for b in bases[1:]:
        other = case_names(b, fold, ".npz")
        if other != cases:
            raise SystemExit(f"fold {fold}: validation cases differ between {bases[0]} and {b} "
                             f"({len(cases)} vs {len(other)})")
    for case in cases:
        yield case, np.mean([np.load(f"{b}/fold_{fold}/validation/{case}.npz")["probabilities"][1].squeeze()
                             for b in bases], axis=0)


def evaluate(bases, raw, subjects, fold):
    rows, tp, fp, fn = [], 0, 0, 0
    surf = np.zeros(4, np.int64)
    for case, pred in predictions(bases, fold):
        gt = cv2.imread(f"{raw}/labelsTr/{case}.png", cv2.IMREAD_GRAYSCALE) > 0
        keep = region(raw, case)
        if keep is not None:
            pred = pred & keep
        img = cv2.imread(f"{raw}/imagesTr/{case}_0000.png", cv2.IMREAD_GRAYSCALE)
        a, b, c = int((pred & gt).sum()), int((pred & ~gt).sum()), int((~pred & gt).sum())
        lesion = bool(gt.any())
        nsd = float("nan")
        if lesion:
            tp, fp, fn = tp + a, fp + b, fn + c
            s = surface_counts(gt, pred, TOL)
            surf += s
            nsd = ratio(s[0] + s[1], s[2] + s[3])
        dice = 2 * a / (2 * a + b + c) if (a + b + c) else 1.0
        n_gt, n_hit, n_fp = object_counts(gt, pred)
        rows.append(dict(case=case, subject=subjects.get(case, "?"), lesion=lesion, dice=dice,
                         recall=ratio(a, a + c), precision=ratio(a, a + b), nsd=nsd, tp=a, fp=b, fn=c,
                         gt_regions=n_gt, found_regions=n_hit, fp_regions=n_fp,
                         pred_px=int(pred.sum()), gt_px=int(gt.sum()), img=img, gt=gt, pred=pred))
    healthy = [r for r in rows if not r["lesion"]]
    n_lesion = len(rows) - len(healthy)
    obj = {k: sum(r[k] for r in rows) for k in ("gt_regions", "found_regions", "fp_regions")}
    m = dict(fold=fold, n=len(rows), n_lesion=n_lesion, n_healthy=len(healthy),
             lesion_dice_pooled=ratio(2 * tp, 2 * tp + fp + fn),
             lesion_recall_pooled=ratio(tp, tp + fn),  # share of lesion pixels found
             lesion_precision_pooled=ratio(tp, tp + fp),  # share of predicted pixels that are lesion
             lesion_dice_mean=float(np.mean([r["dice"] for r in rows if r["lesion"]])) if n_lesion else float("nan"),
             # boundary tolerance TOL px: pooled over contour pixels and mean over lesion images
             nsd_pooled=ratio(int(surf[0] + surf[1]), int(surf[2] + surf[3])),
             nsd_mean=float(np.mean([r["nsd"] for r in rows if r["lesion"]])) if n_lesion else float("nan"),
             healthy_fp_rate=float(np.mean([r["pred_px"] > 0 for r in healthy])) if healthy else float("nan"),
             healthy_fp_px_mean=float(np.mean([r["pred_px"] for r in healthy])) if healthy else float("nan"),
             # lesion level: share of GT regions touched by the prediction; false regions per image
             region_detect_rate=ratio(obj["found_regions"], obj["gt_regions"]),
             fp_regions_per_image=ratio(obj["fp_regions"], len(rows)), **obj)
    return m, rows, (tp, fp, fn), surf


def log_fold(wandb, args, base, fold, m, rows):
    """base None (ensemble): a separate eval run instead of the fold's training run"""
    info_p = f"{base}/fold_{fold}/wandb_run.json"  # written by nnUNetTrainerWandbImages
    if base and os.path.exists(info_p):  # log into the training run of this fold
        info = json.load(open(info_p))
        run = wandb.init(project=info["project"], entity=info["entity"] or None, id=info["id"], resume="must",
                         reinit="finish_previous")
        if not run.name.startswith(f"{args.label}-"):  # runs named by older trainer versions
            run.name = f"{args.label}-{run.name}"
        run.config.update({"setting": args.label}, allow_val_change=True)
    else:
        run = wandb.init(project=args.project, entity=args.entity or None, group=args.group,
                         name=f"{args.label}-fold{fold}-eval", job_type="eval", reinit="finish_previous",
                         config={"setting": args.label, "trainer": args.trainer})
    labels = {0: "background", 1: "abnormal"}

    def wimg(r, overlay=False):
        img, gt, pred = centre(r["img"], r["gt"].astype(np.uint8), r["pred"].astype(np.uint8))
        cap = f'{r["case"]} | dice {r["dice"]:.3f} | TP {r["tp"]} FP {r["fp"]} FN {r["fn"]} px'
        if overlay:
            return wandb.Image(overlay_rgb(img, gt, pred), caption=cap)
        return wandb.Image(img, caption=cap,
                           masks={"ground_truth": {"mask_data": gt, "class_labels": labels},
                                  "prediction": {"mask_data": pred, "class_labels": labels}})

    lesion = [r for r in rows if r["lesion"]]
    healthy_fp = sorted([r for r in rows if not r["lesion"] and r["pred_px"] > 0], key=lambda r: -r["pred_px"])
    healthy_ok = [r for r in rows if not r["lesion"] and r["pred_px"] == 0]
    media = {"val/lesion": [wimg(r) for r in lesion],
             "val/healthy_false_positive": [wimg(r) for r in healthy_fp[:MAX_IMAGES]],
             "val/healthy_clean": [wimg(r) for r in healthy_ok[:8]],
             # fixed colours: red = missed, blue = false positive, green = hit
             "val/lesion_overlay": [wimg(r, True) for r in lesion],
             "val/healthy_false_positive_overlay": [wimg(r, True) for r in healthy_fp[:MAX_IMAGES]]}
    media = {k: v for k, v in media.items() if v}
    cols = ["case", "subject", "lesion", "dice", "recall", "precision", "nsd", "tp", "fp", "fn", "pred_px", "gt_px",
            "gt_regions", "found_regions", "fp_regions"]
    table = wandb.Table(columns=cols, data=[[r[k] for k in cols] for r in rows])
    run.log({**media, "val/per_image": table, **{f"eval/{k}": v for k, v in m.items() if k != "fold"}})
    print(f"  fold {fold} -> {run.url}")
    run.finish()


def has_preds(bases, fold):
    ext = ".png" if len(bases) == 1 else ".npz"
    return all(glob.glob(f"{b}/fold_{fold}/validation/*{ext}") for b in bases)


def run_eval(args, paths, wandb):
    """paths(fold) -> (list of results folders: the model, or the ensemble members; raw dataset folder)"""
    subjects = json.load(open(f"{paths(args.folds[0])[1]}/case_subjects.json"))
    all_tp = all_fp = all_fn = 0
    all_surf = np.zeros(4, np.int64)
    summary = []
    src = "nnU-Net's own predictions" if len(paths(args.folds[0])[0]) == 1 else \
        f"mean probability of {len(paths(args.folds[0])[0])} models"
    print(f"== evaluation of {args.label} (threshold 0.5, {src}; NSD tolerance {TOL:g} px"
          + (f"; predictions cut to {RESTRICT}" if RESTRICT else "") + ")")
    for fold in args.folds:
        bases, raw = paths(fold)
        if not has_preds(bases, fold):
            print("fold", fold, "has no validation predictions yet" + (" (*.npz)" if len(bases) > 1 else ""))
            continue
        m, rows, (tp, fp, fn), surf = evaluate(bases, raw, subjects, fold)
        all_tp, all_fp, all_fn = all_tp + tp, all_fp + fp, all_fn + fn
        all_surf += surf
        summary.append(m)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()})
        if wandb:
            # ensemble / restricted predictions: own eval run, not the training run's eval/ metrics
            log_fold(wandb, args, bases[0] if len(bases) == 1 and not RESTRICT else None, fold, m, rows)
    if not summary:
        return None
    pooled = ratio(2 * all_tp, 2 * all_tp + all_fp + all_fn)
    fp_rate = float(np.average([m["healthy_fp_rate"] for m in summary], weights=[m["n_healthy"] for m in summary]))
    recall, precision = ratio(all_tp, all_tp + all_fn), ratio(all_tp, all_tp + all_fp)
    nsd = ratio(int(all_surf[0] + all_surf[1]), int(all_surf[2] + all_surf[3]))
    obj = {k: sum(m[k] for m in summary) for k in ("gt_regions", "found_regions", "fp_regions")}
    detect = ratio(obj["found_regions"], obj["gt_regions"])
    fp_reg = ratio(obj["fp_regions"], sum(m["n"] for m in summary))
    folds = "".join(str(m["fold"]) for m in summary)
    print(f"ALL FOLDS {folds}: lesion Dice pooled {pooled:.4f} | recall {recall:.4f} | precision {precision:.4f} "
          f"| healthy FP rate {fp_rate:.3f}")
    print(f"  surface Dice (NSD, tolerance {TOL:g} px) pooled {nsd:.4f}")
    print(f"  lesion regions found {obj['found_regions']}/{obj['gt_regions']} ({detect:.3f}) "
          f"| false regions {obj['fp_regions']} ({fp_reg:.3f} per image)")
    if wandb:
        import pandas as pd
        run = wandb.init(project=args.project, entity=args.entity or None, group=args.group,
                         name=f"{args.label}-cv-summary-folds{folds}", job_type="eval", reinit="finish_previous",
                         config={"setting": args.label, "trainer": args.trainer, "folds": folds})
        run.log({"cv/lesion_dice_pooled": pooled, "cv/lesion_recall_pooled": recall,
                 "cv/lesion_precision_pooled": precision, "cv/healthy_fp_rate": fp_rate,
                 "cv/region_detect_rate": detect, "cv/nsd_pooled": nsd, "cv/fp_regions_per_image": fp_reg,
                 "cv/per_fold": wandb.Table(dataframe=pd.DataFrame(summary))})
        print(f"  cv summary -> {run.url}")
        run.finish()
    return dict(setting=args.label, folds=folds, per_fold=summary, dice_pooled=pooled,
                dice_fold_mean=float(np.mean([m["lesion_dice_pooled"] for m in summary])),
                recall=recall, precision=precision, nsd=nsd, region_detect_rate=detect,
                regions=f"{obj['found_regions']}/{obj['gt_regions']}", fp_regions_per_image=fp_reg,
                healthy_fp_rate=fp_rate)


def fold_counts(bases, raw, fold):
    """per threshold: pooled TP/FP/FN over lesion images, #healthy with any FP, #healthy, FP px"""
    out = {t: dict(tp=0, fp=0, fn=0, h_any=0, h_n=0, h_px=0) for t in THRESHOLDS}
    for case, prob in probabilities(bases, fold):
        keep = region(raw, case)
        if keep is not None:
            prob = prob * keep
        gt = cv2.imread(f"{raw}/labelsTr/{case}.png", cv2.IMREAD_GRAYSCALE) > 0
        for t in THRESHOLDS:
            pred, c = prob >= t, out[t]
            if gt.any():
                c["tp"] += int((pred & gt).sum())
                c["fp"] += int((pred & ~gt).sum())
                c["fn"] += int((~pred & gt).sum())
            else:
                c["h_n"] += 1
                c["h_any"] += int(pred.any())
                c["h_px"] += int(pred.sum())
    return out


def metrics(c):
    tp, fp, fn = c["tp"], c["fp"], c["fn"]
    return dict(dice=ratio(2 * tp, 2 * tp + fp + fn), recall=ratio(tp, tp + fn), precision=ratio(tp, tp + fp),
                healthy_fp_rate=ratio(c["h_any"], c["h_n"]), healthy_fp_px_mean=ratio(c["h_px"], c["h_n"]))


def add(cs):
    return {k: sum(c[k] for c in cs) for k in cs[0]}


def run_sweep(args, paths, wandb):
    per_fold = {f: fold_counts(*paths(f), f) for f in args.folds
                if all(glob.glob(f"{b}/fold_{f}/validation/*.npz") for b in paths(f)[0])}
    print(f"\n== threshold sweep of {args.label}")
    if not per_fold:
        print("no validation probabilities (*.npz) yet: train with --npz")
        return
    rows = []
    print(f"folds {list(per_fold)}  (pooled over their validation images)")
    print(" thr   dice  recall  prec  healthyFP  FPpx")
    for t in THRESHOLDS:
        m = metrics(add([per_fold[f][t] for f in per_fold]))
        rows.append(dict(threshold=t, **m))
        print(f"{t:4.2f} {m['dice']:6.3f} {m['recall']:7.3f} {m['precision']:5.3f} "
              f"{m['healthy_fp_rate']:10.3f} {m['healthy_fp_px_mean']:6.1f}")
    best = max(rows, key=lambda r: r["dice"])
    print(f"best by pooled Dice (optimistic): threshold {best['threshold']} -> Dice {best['dice']:.3f}")

    lofo = None
    if len(per_fold) >= 2:  # honest: choose each fold's threshold on the other folds
        picks, counts = {}, []
        for f in per_fold:
            others = [g for g in per_fold if g != f]
            t_f = max(THRESHOLDS, key=lambda t: metrics(add([per_fold[g][t] for g in others]))["dice"])
            picks[f] = t_f
            counts.append(per_fold[f][t_f])
        lofo = metrics(add(counts))
        print(f"leave-one-fold-out thresholds {picks} -> Dice {lofo['dice']:.3f} | recall {lofo['recall']:.3f} "
              f"| precision {lofo['precision']:.3f} | healthy FP rate {lofo['healthy_fp_rate']:.3f}")

    if wandb:
        run = wandb.init(project=args.project, entity=args.entity or None, group=args.group,
                         name=f"{args.label}-threshold-sweep-folds{''.join(map(str, per_fold))}",
                         job_type="eval", reinit="finish_previous",
                         config={"setting": args.label, "trainer": args.trainer})
        cols = ["threshold", "dice", "recall", "precision", "healthy_fp_rate", "healthy_fp_px_mean"]
        table = wandb.Table(columns=cols, data=[[r[k] for k in cols] for r in rows])
        log = {"sweep/table": table,
               "sweep/curves": wandb.plot.line_series(
                   xs=THRESHOLDS, ys=[[r[k] for r in rows] for k in ["dice", "recall", "precision", "healthy_fp_rate"]],
                   keys=["dice", "recall", "precision", "healthy FP rate"], title="threshold sweep",
                   xname="threshold"),
               "sweep/best_threshold_optimistic": best["threshold"], "sweep/best_dice_optimistic": best["dice"]}
        if lofo:
            log.update({f"sweep/lofo_{k}": v for k, v in lofo.items()})
        run.log(log)
        print(f"  sweep -> {run.url}")
        run.finish()


def compare(results, args, wandb):
    """print and log a side-by-side table of the evaluated settings"""
    folds = sorted({m["fold"] for r in results for m in r["per_fold"]})
    head = f"{'setting':22s}" + "".join(f" f{f:<5d}" for f in folds)
    print("\n== comparison (lesion Dice per fold at threshold 0.5)")
    print(head + "   mean  pooled  recall  prec    NSD  regions found     healthyFP")
    for r in results:
        by = {m["fold"]: m["lesion_dice_pooled"] for m in r["per_fold"]}
        cells = "".join(f" {by[f]:6.3f}" if f in by else "      -" for f in folds)
        print(f"{r['setting']:22s}{cells} {r['dice_fold_mean']:6.3f} {r['dice_pooled']:7.3f} {r['recall']:7.3f}"
              f" {r['precision']:5.3f} {r['nsd']:6.3f} {r['regions']:>8s} ({r['region_detect_rate']:.3f}) {r['healthy_fp_rate']:9.3f}")
    if any(r["folds"] != results[0]["folds"] for r in results):
        print("note: settings were evaluated on different folds; compare only matching folds")
    if not wandb:
        return
    cols = ["setting", "folds", "dice_fold_mean", "dice_pooled", "recall", "precision", "nsd", "region_detect_rate",
            "regions", "fp_regions_per_image", "healthy_fp_rate"] + [f"dice_fold{f}" for f in folds]
    data = []
    for r in results:
        by = {m["fold"]: m["lesion_dice_pooled"] for m in r["per_fold"]}
        data.append([r[c] for c in cols[:11]] + [by.get(f, float("nan")) for f in folds])
    labels = [r["setting"] for r in results]
    run = wandb.init(project=args.project, entity=args.entity or None, group="compare",
                     name="compare-" + "-vs-".join(labels), job_type="compare", reinit="finish_previous",
                     config={"settings": labels})
    table = wandb.Table(columns=cols, data=data)
    log = {"compare/table": table}
    for key, title in (("dice_fold_mean", "lesion Dice, mean over folds"), ("dice_pooled", "lesion Dice, pooled"),
                       ("recall", "lesion recall, pooled"), ("nsd", f"surface Dice, tolerance {TOL:g} px"), ("region_detect_rate", "lesion regions found"),
                       ("healthy_fp_rate", "healthy images with false positives")):
        log[f"compare/{key}"] = wandb.plot.bar(table, "setting", key, title=title)
    run.log(log)
    print(f"  comparison -> {run.url}")
    run.finish()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="Dataset002_IrisTissueHealthy",
                    help="dataset name; may contain {fold} for one dataset per fold, e.g. "
                         "'Dataset01{fold}_IrisAnomalyFold{fold}' (scripts/patchcore_channel.py)")
    ap.add_argument("--trainer", nargs="+", default=["nnUNetTrainerWandbImages_100epochs"],
                    help="one or more trainers; with several, a comparison table is added")
    ap.add_argument("--plans", default="nnUNetPlans")
    ap.add_argument("--configuration", default="2d")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--no-wandb", action="store_true", help="print only")
    ap.add_argument("--no-sweep", action="store_true", help="skip the threshold sweep")
    ap.add_argument("--project", default=os.environ.get("nnUNet_wandb_project", "iris-abnseg"))
    ap.add_argument("--entity", default=os.environ.get("WANDB_ENTITY", ""))
    ap.add_argument("--group", default=None, help="W&B group for eval runs (default nnunet-2d-<trainer>)")
    ap.add_argument("--min-gt-px", type=int, default=0,
                    help="lesion-region counts ignore GT regions smaller than this (e.g. 3: 1-2 px label "
                         "fragments); pixel metrics unchanged. Apply the same value to every method compared")
    ap.add_argument("--tolerance", type=float, default=5.0,
                    help="boundary tolerance (px) of the normalized surface Dice (default 5: half the pen stroke)")
    ap.add_argument("--ensemble", nargs="+", default=[], metavar="DATASET:TRAINER",
                    help="average the validation probabilities with these models (dataset may hold {fold}); "
                         "needs --npz predictions of every model")
    ap.add_argument("--restrict-mask", default=None, metavar="DIR",
                    help="set predictions to 0 outside DIR/<case>.png (or <raw>/DIR), e.g. "
                         "$nnUNet_raw/Dataset002_IrisTissueHealthy/iris_mask; GT outside still counts")
    args = ap.parse_args()
    global MIN_GT_PX, TOL, RESTRICT
    MIN_GT_PX, TOL, RESTRICT = args.min_gt_px, args.tolerance, args.restrict_mask
    trainers, group = args.trainer, args.group

    def ds(fold):  # --dataset may hold {fold}: one dataset per outer fold (patchcore_channel.py)
        return args.dataset.format(fold=fold)

    def result_dir(dataset, trainer, fold):
        return os.path.join(os.environ["nnUNet_results"], dataset.format(fold=fold),
                            f"{trainer}__{args.plans}__{args.configuration}")
    extra = []
    for e in args.ensemble:
        if ":" not in e:
            raise SystemExit(f"--ensemble wants DATASET:TRAINER, got {e}")
        extra.append(e.split(":", 1))
    if extra and len(trainers) > 1:
        raise SystemExit("--ensemble works with one --trainer")

    def make_paths(t):
        return lambda fold: ([result_dir(args.dataset, t, fold)] + [result_dir(d, tr, fold) for d, tr in extra],
                             os.path.join(os.environ["nnUNet_raw"], ds(fold)))
    missing = sorted({b for t in trainers for f in args.folds for b in make_paths(t)(f)[0] if not os.path.isdir(b)})
    if missing and "{fold}" not in args.dataset:
        raise SystemExit("no results folder: " + ", ".join(missing))
    for m in missing:
        print("missing (fold not trained yet?):", m)
    wandb = None
    if not args.no_wandb:
        import wandb
    results = []
    for t in trainers:
        args.trainer, args.label = t, setting_label(t, args.dataset) + (f"-gt{MIN_GT_PX}px" if MIN_GT_PX else "")
        if extra:
            args.label += f"-ens{1 + len(extra)}"
        if RESTRICT:
            args.label += "-inmask"
        args.group = group or f"nnunet-{args.configuration}-{setting_label('', args.dataset)}{t}"
        r = run_eval(args, make_paths(t), wandb)
        if r:
            results.append(r)
        if not args.no_sweep:
            run_sweep(args, make_paths(t), wandb)
    if len(results) > 1:
        compare(results, args, wandb)


if __name__ == "__main__":
    main()
