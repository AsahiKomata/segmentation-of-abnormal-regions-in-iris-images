"""Add classical (no learning) lesion detections to nnU-Net predictions and score the union.

nnU-Net misses lesions of some held-out subjects entirely (0069, 0074, 0098 for Tversky) and
nearly all lesions under 300 px; a classical detector that only looks for "darker than its iris"
finds a different set. This script ORs the two and picks the classical setting honestly.

Classical candidates (all inside ``<raw>/iris_mask``, see classical_baseline.py):

- ``dark (k, amin)``: robust z against the whole iris, (median - I) / (1.4826 MAD) >= k, 3x3
  opening, blobs >= amin px (= ``zg`` of classical_baseline.py).
- ``valley (kh, kl, amin)``: blobs of the dark z >= kl that contain a seed where the iris sinks at
  least kh ring-MADs below *both sides* of it along the angle (polar_iris.valley_score over flank
  widths 4-64 deg on the unwrapped iris). The valley tells a lesion from a dark ring or texture;
  the dark z then paints its extent. Needs ``--polar`` (outputs of polar_iris.py).

The setting is chosen per outer fold on the other folds only: the one with the best pooled Dice of
the union among those whose healthy-image false-positive rate stays <= ``--fp-budget`` (no budget:
best Dice). "nnU-Net alone" is always a candidate, so a fold may keep it. Metrics as in
classical_baseline.py (Dice etc. pooled over lesion images, regions found, healthy FP rate), plus
regions found by lesion size band and by subject.

    python scripts/polar_iris.py                     # once: outputs/polar/{polar.npz,geometry.csv}
    python scripts/classical_union.py --preds outputs/server_preds/Dataset002_IrisTissueHealthy/nnUNetTrainerWandbImagesTversky_100epochs__nnUNetPlans__2d --fp-budget 0.05
    python scripts/classical_union.py --preds ... --fp-budget 0.05 --save outputs/classical_union/tversky   # union masks

``--preds`` is an nnU-Net trainer result folder (``fold_*/validation/*.png``); only cases with a
prediction are scored. Without ``--preds`` the classical detector is scored alone.
"""
from __future__ import annotations

import argparse
import csv
import glob
import itertools
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from classical_baseline import add, line, load, summary  # noqa: E402
from nnunet_eval import surface_counts  # noqa: E402
from polar_iris import polar_to_crop, valley_score  # noqa: E402

DARK = [("dark", p) for p in itertools.product([2, 2.5, 3, 3.5], [30, 60, 100, 150])]
VALLEY = [("valley", p) for p in itertools.product([3, 3.5, 4, 5], [1.5, 2], [30, 60, 150])]
BANDS = [(0, 300, "<300"), (300, 1000, "300-1000"), (1000, 10 ** 9, ">1000")]
OPEN = np.ones((3, 3), np.uint8)


def add_valley(data, polar_dir):
    z = np.load(f"{polar_dir}/polar.npz")
    geo = {r["case"]: r for r in csv.DictReader(open(f"{polar_dir}/geometry.csv"))}
    for c, d in data.items():
        if c not in geo:
            d["valley"] = np.zeros(d["gt"].shape, np.float32)
            continue
        r = geo[c]
        ell = ((float(r["pupil_cx"]), float(r["pupil_cy"])), (float(r["pupil_w"]), float(r["pupil_h"])),
               float(r["pupil_angle"]))
        h, w = d["gt"].shape
        s = valley_score(z[f"{c}__img"], z[f"{c}__valid"])
        d["valley"] = polar_to_crop(s, ell, (w / 2, h / 2), float(r["limbus_r"]), (h, w))


def classical(d, kind, p):
    if kind == "none":
        return np.zeros_like(d["gt"])
    if kind == "dark":
        k, amin = p
        seed = None
    else:
        kh, k, amin = p
        seed = (d["valley"] >= kh) & d["m"]
    b = cv2.morphologyEx(((d["zg"] >= k) & d["m"]).astype(np.uint8), cv2.MORPH_OPEN, OPEN)
    n, cc, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= amin
    if seed is not None:
        hit = np.zeros(n, bool)
        hit[np.unique(cc[seed & (cc > 0)])] = True
        keep &= hit
    return keep[cc]


def counts(data, cases, pred, kind, p, tol, regions_out=None):
    c = dict(tp=0, fp=0, fn=0, s=np.zeros(4, np.int64), found=0, nreg=0, h_any=0, h_n=0)
    for case in cases:
        d = data[case]
        q = classical(d, kind, p) | (pred[case] if pred else False)
        g = d["gt"]
        if g.any():
            c["tp"] += int((q & g).sum())
            c["fp"] += int((q & ~g).sum())
            c["fn"] += int((~q & g).sum())
            c["s"] += surface_counts(g, q, tol)
            n, lab, st, _ = cv2.connectedComponentsWithStats(g.astype(np.uint8), connectivity=8)
            c["nreg"] += n - 1
            hit = set(np.unique(lab[q])) - {0}
            c["found"] += len(hit)
            if regions_out is not None:
                for i in range(1, n):
                    regions_out.append(dict(case=case, region=i, area=int(st[i, cv2.CC_STAT_AREA]), found=i in hit,
                                            nnunet=bool(pred and (pred[case] & (lab == i)).any())))
        else:
            c["h_n"] += 1
            c["h_any"] += int(q.any())
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="nnunet/raw/Dataset002_IrisTissueHealthy")
    ap.add_argument("--mask", default="iris_mask")
    ap.add_argument("--preds", help="nnU-Net trainer result folder (fold_*/validation/*.png)")
    ap.add_argument("--polar", default="outputs/polar", help="polar_iris.py output; '' to use only 'dark'")
    ap.add_argument("--fp-budget", type=float, default=None,
                    help="max healthy-image FP rate (0-1) a setting may have on the training folds")
    ap.add_argument("--tolerance", type=float, default=5.0)
    ap.add_argument("--save", help="write the union masks (0/255 PNG) here")
    args = ap.parse_args()

    data = load(args.raw, args.mask)
    subjects = json.load(open(f"{args.raw}/case_subjects.json"))
    pred = None
    if args.preds:
        pred = {os.path.basename(p)[:-4]: cv2.imread(p, cv2.IMREAD_GRAYSCALE) > 0
                for p in glob.glob(f"{args.preds}/fold_*/validation/*.png")}
        if not pred:
            raise SystemExit(f"no predictions under {args.preds}/fold_*/validation")
        data = {c: d for c, d in data.items() if c in pred}
    grid = DARK[:]
    if args.polar:
        add_valley(data, args.polar)
        grid += VALLEY
    if pred:
        grid = [("none", ())] + grid
    folds = sorted({d["fold"] for d in data.values() if d["fold"] is not None})
    by_fold = {f: [c for c in data if data[c]["fold"] == f] for f in folds}
    print(f"{len(data)} images, folds {folds}; {len(grid)} candidate settings; "
          f"healthy FP budget {'none' if args.fp_budget is None else f'{args.fp_budget:.0%}'}\n")

    per = {f: {g: counts(data, by_fold[f], pred, *g, args.tolerance) for g in grid} for f in folds}
    picks = {}
    for f in folds:
        others = [o for o in folds if o != f]
        s = {g: summary(add([per[o][g] for o in others])) for g in grid}
        ok = [g for g in grid if args.fp_budget is None or s[g]["healthy_fp"] <= args.fp_budget]
        picks[f] = max(ok, key=lambda g: s[g]["dice"]) if ok else min(grid, key=lambda g: s[g]["healthy_fp"])

    if pred:
        line("nnU-Net alone", summary(add([per[f][("none", ())] for f in folds])))
    regions = []
    final = add([counts(data, by_fold[f], pred, *picks[f], args.tolerance, regions) for f in folds])
    line("union (leave-one-fold-out)" if pred else "classical (leave-one-fold-out)", summary(final))
    print("  chosen per fold:", {f: f"{k} {p}" for f, (k, p) in picks.items()})

    def tally(rows, key):
        return " ".join(f"{name}: {sum(r['found'] for r in rows if key(r) == name)}/"
                        f"{sum(1 for r in rows if key(r) == name)}" for name in sorted({key(r) for r in rows}))
    band = lambda r: next(n for lo, hi, n in BANDS if lo <= r["area"] < hi)
    print("  regions by size   ", tally(regions, band))
    print("  regions by subject", tally(regions, lambda r: subjects[r["case"]]))
    if pred:
        nn_rows = [dict(r, found=r["nnunet"]) for r in regions]
        print("  nnU-Net alone, by size   ", tally(nn_rows, band))
        print("  nnU-Net alone, by subject", tally(nn_rows, lambda r: subjects[r["case"]]))

    if args.save:
        os.makedirs(args.save, exist_ok=True)
        for f in folds:
            for c in by_fold[f]:
                q = classical(data[c], *picks[f]) | (pred[c] if pred else False)
                cv2.imwrite(f"{args.save}/{c}.png", q.astype(np.uint8) * 255)
        print(f"union masks -> {args.save}")


if __name__ == "__main__":
    main()
