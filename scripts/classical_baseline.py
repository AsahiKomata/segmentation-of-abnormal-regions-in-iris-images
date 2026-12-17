"""Classical (no learning) baselines for the Tissue lesions, scored like nnunet_eval.py.

All methods work inside the iris mask (``<raw>/iris_mask``: iris without lids and pupil,
scripts/add_iris_mask.py) and look for pixels darker than the iris around them:

- ``otsu``: Otsu's threshold on the iris grey levels of each image; the dark class is the lesion.
- ``zg``: dark by a robust z-score against the whole iris: (median - I) / (1.4826 MAD) >= k.
- ``zl``: the same against the local iris background (median filter, 41 px window).

For ``zg`` / ``zl`` a 3x3 opening follows and blobs smaller than ``min_area`` px are dropped.
``(k, min_area)`` is chosen per outer fold on the other folds only (leave-one-fold-out, pooled
Dice), so the scores are honest; ``--fixed K AMIN`` scores one setting on every fold instead
(it was not chosen that way, so report it as exploratory).

Metrics, pooled over the validation images of all folds as in nnunet_eval.py: lesion Dice /
recall / precision over lesion images, surface Dice (NSD, ``--tolerance`` px), lesion regions
found (a GT region counts when any predicted pixel touches it), and the share of healthy images
with any predicted pixel.

    python scripts/classical_baseline.py --raw nnunet/raw/Dataset002_IrisTissueHealthy
    python scripts/classical_baseline.py --raw nnunet/raw/Dataset002_IrisTissueHealthy --fixed 2 150
    python scripts/classical_baseline.py --raw ... --hist outputs/classical/hist_D.png   # grey-level histograms
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nnunet_eval import surface_counts  # noqa: E402

KS = [2, 2.5, 3, 3.5, 4, 5]
AREAS = [10, 30, 60, 150]


def load(raw, mask_dir):
    splits = json.load(open(f"{raw}/splits_final.json"))
    fold = {c: k for k, s in enumerate(splits) for c in s["val"]}
    data = {}
    for p in sorted(glob.glob(f"{raw}/labelsTr/*.png")):
        c = os.path.basename(p)[:-4]
        im = cv2.imread(f"{raw}/imagesTr/{c}_0000.png", cv2.IMREAD_GRAYSCALE)
        m = cv2.imread(f"{raw}/{mask_dir}/{c}.png", cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise SystemExit(f"no {raw}/{mask_dir}/{c}.png (scripts/add_iris_mask.py)")
        m = m > 0
        f = im.astype(np.float32)
        v = f[m]
        med = float(np.median(v))
        mad = 1.4826 * float(np.median(np.abs(v - med))) + 1e-6
        fill = f.copy()
        fill[~m] = med
        local = cv2.medianBlur(np.clip(fill, 0, 255).astype(np.uint8), 41).astype(np.float32)
        t, _ = cv2.threshold(im[m].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        data[c] = dict(im=im, gt=cv2.imread(p, cv2.IMREAD_GRAYSCALE) > 0, m=m, fold=fold.get(c),
                       zg=(med - f) / mad, zl=(local - f) / mad, otsu=(im <= t) & m)
    return data


def predict(d, method, k=None, amin=None):
    if method == "otsu":
        return d["otsu"]
    p = ((d[method] >= k) & d["m"]).astype(np.uint8)
    p = cv2.morphologyEx(p, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, cc, st, _ = cv2.connectedComponentsWithStats(p, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= amin
    return keep[cc]


def counts(data, cases, method, k=None, amin=None, tol=5.0):
    c = dict(tp=0, fp=0, fn=0, s=np.zeros(4, np.int64), found=0, nreg=0, h_any=0, h_n=0)
    for case in cases:
        d = data[case]
        p, g = predict(d, method, k, amin), d["gt"]
        if g.any():
            c["tp"] += int((p & g).sum())
            c["fp"] += int((p & ~g).sum())
            c["fn"] += int((~p & g).sum())
            c["s"] += surface_counts(g, p, tol)
            n, lab = cv2.connectedComponents(g.astype(np.uint8), connectivity=8)
            c["nreg"] += n - 1
            c["found"] += len(set(np.unique(lab[p])) - {0})
        else:
            c["h_n"] += 1
            c["h_any"] += int(p.any())
    return c


def add(cs):
    return {k: sum(c[k] for c in cs) for k in cs[0]}


def summary(c):
    tp, fp, fn, s = c["tp"], c["fp"], c["fn"], c["s"]
    r = lambda a, b: a / b if b else float("nan")
    return dict(dice=r(2 * tp, 2 * tp + fp + fn), recall=r(tp, tp + fn), precision=r(tp, tp + fp),
                nsd=r(int(s[0] + s[1]), int(s[2] + s[3])), regions=f"{c['found']}/{c['nreg']}",
                healthy_fp=r(c["h_any"], c["h_n"]))


def line(name, m, extra=""):
    print(f"{name:28s} Dice {m['dice']:.3f} | recall {m['recall']:.3f} | precision {m['precision']:.3f} | "
          f"NSD {m['nsd']:.3f} | regions {m['regions']:>7s} | healthy FP {m['healthy_fp']:.1%}{extra}")


def histograms(data, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    subj = lambda c: c[:4]
    lesion = [c for c in data if data[c]["gt"].any()]
    healthy = [c for c in data if not data[c]["gt"].any()]
    picks, seen = [], set()
    for c in lesion:
        if subj(c) not in seen:
            seen.add(subj(c))
            picks.append(c)
    picks += [healthy[0], healthy[min(40, len(healthy) - 1)]]
    rows = (len(picks) + 2) // 3
    fig, axes = plt.subplots(rows, 3, figsize=(12, 3 * rows))
    bins = np.arange(0, 130, 2)
    for a, c in zip(axes.ravel(), picks):
        d = data[c]
        im, g, m = d["im"], d["gt"], d["m"]
        a.hist(im[m & ~g], bins=bins, color="gray", alpha=.7, label="normal iris", density=True)
        if g.any():
            a.hist(im[m & g], bins=bins, color="red", alpha=.6, label="lesion", density=True)
        a.hist(im[m], bins=bins, histtype="step", color="k", label="all of the mask", density=True)
        a.set_title(f"{subj(c)} {'lesion' if g.any() else 'healthy'}  lesion share {(g & m).sum() / m.sum():.1%}",
                    fontsize=9)
        a.legend(fontsize=7)
    for a in axes.ravel()[len(picks):]:
        a.axis("off")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    plt.savefig(out, dpi=110)
    print("histograms ->", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="nnunet/raw/Dataset002_IrisTissueHealthy")
    ap.add_argument("--mask", default="iris_mask", help="region mask folder inside --raw")
    ap.add_argument("--tolerance", type=float, default=5.0, help="NSD boundary tolerance (px)")
    ap.add_argument("--fixed", nargs=2, type=float, metavar=("K", "AMIN"),
                    help="also score one (k, min_area) on every fold for zg and zl (exploratory)")
    ap.add_argument("--hist", default=None, help="write grey-level histograms (one lesion image per subject)")
    args = ap.parse_args()

    data = load(args.raw, args.mask)
    folds = sorted({d["fold"] for d in data.values() if d["fold"] is not None})
    by_fold = {f: [c for c in data if data[c]["fold"] == f] for f in folds}
    print(f"{len(data)} images, folds {folds}; inside {args.mask}; NSD tolerance {args.tolerance:g} px\n")

    line("otsu", summary(counts(data, list(data), "otsu", tol=args.tolerance)))
    for method in ("zg", "zl"):
        grid = list(itertools.product(KS, AREAS))
        per = {f: {g: counts(data, by_fold[f], method, *g, tol=args.tolerance) for g in grid} for f in folds}
        picks, held = {}, []
        for f in folds:
            others = [o for o in folds if o != f]
            picks[f] = max(grid, key=lambda g: summary(add([per[o][g] for o in others]))["dice"])
            held.append(per[f][picks[f]])
        line(f"{method} (leave-one-fold-out)", summary(add(held)), f"  | (k, min_area) {picks}")
        if args.fixed:
            k, a = args.fixed[0], int(args.fixed[1])
            c = add([counts(data, by_fold[f], method, k, a, tol=args.tolerance) for f in folds])
            line(f"{method} fixed k={k:g} area>={a}", summary(c), "  (exploratory)")
    if args.hist:
        histograms(data, args.hist)


if __name__ == "__main__":
    main()
