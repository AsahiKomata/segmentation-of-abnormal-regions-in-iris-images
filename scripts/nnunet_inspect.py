"""Side-by-side sheets of nnU-Net validation errors, to see the iris texture under each one.

The W&B overlays tint the region, which hides the texture beneath it. Here every region is shown
twice next to each other: the plain image and the same view with thin outlines only
(red = ground truth, cyan = prediction). Regions are 8-connected components and fall into:

- ``fp_healthy``: a predicted region in a healthy eye
- ``fp_lesion``:  a predicted region touching no GT region, in an eye with lesions
- ``missed``:     a GT region the prediction does not touch
- ``hit``:        a GT region the prediction touches (reference: what real lesions look like)

Outputs per fold in ``--out`` (they show irises: keep them local, do not upload or share):
- ``fold{k}_{kind}_{page}.jpg``: zoomed tiles, plain | outlined, largest regions first, with
  case, area (px), max probability (if validation/*.npz exists) and contrast (mean grey level
  inside minus the 3-8 px ring around it; negative = darker than the surroundings)
- ``fold{k}_full/{case}.jpg`` (with ``--full``): the whole 320 x 320 view, plain | outlined
- ``regions.csv``: one row per region (all folds), for counting

    python scripts/nnunet_inspect.py --dataset 'Dataset03{fold}_IrisPasteFold{fold}' \\
        --trainer nnUNetTrainerWandbImagesTversky_100epochs --out ~/iris_abnseg/inspect/paste --full
"""
import argparse
import csv
import glob
import json
import os

import cv2
import numpy as np

VIEW = 320  # real image = centre 320 x 320 of the 512 canvas
KINDS = ("fp_healthy", "fp_lesion", "missed", "hit")
GT_COL, PRED_COL = (0, 0, 255), (255, 255, 0)  # BGR: red, cyan


def centre_slice(shape):
    h, w = shape
    y0, x0 = max((h - VIEW) // 2, 0), max((w - VIEW) // 2, 0)
    return slice(y0, y0 + VIEW), slice(x0, x0 + VIEW)


def outlined(gray, gt, pred, scale):
    """gray image upscaled by `scale` with 1 px outlines of gt and pred drawn at that scale"""
    big = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    plain = cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)
    lined = plain.copy()
    for m, col in ((gt, GT_COL), (pred, PRED_COL)):
        mb = cv2.resize(m.astype(np.uint8), None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        cs, _ = cv2.findContours(mb, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(lined, cs, -1, col, 1)
    return plain, lined


def contrast(img, m):
    ring = cv2.dilate(m.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0
    ring &= ~(cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
    if not ring.any():
        return float("nan")
    return float(img[m].mean() - img[ring].mean())


def regions(img, gt, pred, prob):
    """(kind, mask) for every region of this image"""
    out = []
    healthy = not gt.any()
    n, lab = cv2.connectedComponents(pred.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        m = lab == i
        if healthy:
            out.append(("fp_healthy", m))
        elif not (m & gt).any():
            out.append(("fp_lesion", m))
    n, lab = cv2.connectedComponents(gt.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        m = lab == i
        out.append(("hit" if (m & pred).any() else "missed", m))
    rows = []
    for kind, m in out:
        ys, xs = np.nonzero(m)
        rows.append(dict(kind=kind, mask=m, area=int(m.sum()), cy=float(ys.mean()), cx=float(xs.mean()),
                         bbox=(ys.min(), ys.max(), xs.min(), xs.max()),
                         max_prob=float(prob[m].max()) if prob is not None else float("nan"),
                         contrast=contrast(img, m)))
    return rows


def tile(img, gt, pred, r, win, scale):
    """plain | outlined zoom on region r (window >= win px, grows with the region)"""
    y0, y1, x0, x1 = r["bbox"]
    half = max(win // 2, (y1 - y0) // 2 + 8, (x1 - x0) // 2 + 8)
    cy, cx = int(round(r["cy"])), int(round(r["cx"]))
    pad = half + 1
    P = [np.pad(a, pad) for a in (img, gt.astype(np.uint8), pred.astype(np.uint8))]
    sl = (slice(cy + pad - half, cy + pad + half), slice(cx + pad - half, cx + pad + half))
    g, t, p = (a[sl] for a in P)
    s = scale * win / (2 * half)  # every tile ends up the same size
    plain, lined = outlined(g, t > 0, p > 0, s)
    size = int(round(win * scale))
    plain, lined = (cv2.resize(a, (size, size), interpolation=cv2.INTER_NEAREST) for a in (plain, lined))
    return np.hstack([plain, np.full((size, 4, 3), 255, np.uint8), lined])


def label(t, text):
    bar = np.full((18, t.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, text, (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([bar, t])


def sheets(tiles, cols, path_fmt, per_page):
    for page in range(0, len(tiles), per_page):
        ts = tiles[page:page + per_page]
        h, w = ts[0].shape[:2]
        rows = []
        for i in range(0, len(ts), cols):
            row = ts[i:i + cols] + [np.full((h, w, 3), 255, np.uint8)] * (cols - len(ts[i:i + cols]))
            rows.append(np.hstack([np.pad(x, ((4, 4), (4, 4), (0, 0)), constant_values=200) for x in row]))
        cv2.imwrite(path_fmt.format(page // per_page), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="Dataset002_IrisTissueHealthy", help="may contain {fold}")
    ap.add_argument("--trainer", default="nnUNetTrainerWandbImages_100epochs")
    ap.add_argument("--plans", default="nnUNetPlans")
    ap.add_argument("--configuration", default="2d")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", required=True, help="output folder (images of irises: keep local)")
    ap.add_argument("--win", type=int, default=48, help="smallest zoom window (px of the original)")
    ap.add_argument("--scale", type=int, default=4, help="zoom factor of the tiles")
    ap.add_argument("--cols", type=int, default=4, help="tile pairs per sheet row")
    ap.add_argument("--per-page", type=int, default=40, help="tile pairs per sheet")
    ap.add_argument("--full", action="store_true", help="also the whole view of every image with a region of "
                                                        "kind fp_healthy / fp_lesion / missed")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    table = []
    for fold in args.folds:
        ds = args.dataset.format(fold=fold)
        base = os.path.join(os.environ["nnUNet_results"], ds, f"{args.trainer}__{args.plans}__{args.configuration}",
                            f"fold_{fold}", "validation")
        raw = os.path.join(os.environ["nnUNet_raw"], ds)
        preds = sorted(glob.glob(f"{base}/*.png"))
        if not preds:
            print(f"fold {fold}: no predictions in {base}")
            continue
        subjects = json.load(open(f"{raw}/case_subjects.json"))
        tiles = {k: [] for k in KINDS}
        for p in preds:
            case = os.path.basename(p)[:-4]
            pred = cv2.imread(p, cv2.IMREAD_GRAYSCALE) > 0
            gt = cv2.imread(f"{raw}/labelsTr/{case}.png", cv2.IMREAD_GRAYSCALE) > 0
            img = cv2.imread(f"{raw}/imagesTr/{case}_0000.png", cv2.IMREAD_GRAYSCALE)
            npz = p[:-4] + ".npz"
            prob = np.load(npz)["probabilities"][1].squeeze() if os.path.exists(npz) else None
            sl = centre_slice(img.shape)
            img, gt, pred = img[sl], gt[sl], pred[sl]
            prob = prob[sl] if prob is not None else None
            rs = regions(img, gt, pred, prob)
            for r in rs:
                txt = f"{case} {r['area']}px c{r['contrast']:+.0f}" + (
                    f" p{r['max_prob']:.2f}" if prob is not None else "")
                tiles[r["kind"]].append((r["area"], label(tile(img, gt, pred, r, args.win, args.scale), txt)))
                table.append(dict(fold=fold, case=case, subject=subjects.get(case, "?"), kind=r["kind"],
                                  area=r["area"], max_prob=round(r["max_prob"], 3),
                                  contrast=round(r["contrast"], 1), cy=round(r["cy"]), cx=round(r["cx"]),
                                  dist_from_centre=round(float(np.hypot(r["cy"] - VIEW / 2, r["cx"] - VIEW / 2)))))
            if args.full and any(r["kind"] != "hit" for r in rs):
                d = os.path.join(args.out, f"fold{fold}_full")
                os.makedirs(d, exist_ok=True)
                plain, lined = outlined(img, gt, pred, 2)
                cv2.imwrite(f"{d}/{case}.jpg", np.hstack([plain, np.full((plain.shape[0], 6, 3), 255, np.uint8), lined]),
                            [cv2.IMWRITE_JPEG_QUALITY, 92])
        counts = []
        for k in KINDS:
            ts = [t for _, t in sorted(tiles[k], key=lambda x: -x[0])]
            counts.append(f"{k} {len(ts)}")
            if ts:
                sheets(ts, args.cols, os.path.join(args.out, f"fold{fold}_{k}_{{}}.jpg"), args.per_page)
        print(f"fold {fold} ({ds}): " + " | ".join(counts), flush=True)
    with open(os.path.join(args.out, "regions.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]) if table else ["fold"])
        w.writeheader()
        w.writerows(table)
    if table:
        print("\nper kind: median area px | median contrast (inside - ring) | median max prob")
        for k in KINDS:
            rs = [r for r in table if r["kind"] == k]
            if rs:
                med = lambda key: float(np.nanmedian([r[key] for r in rs]))
                print(f"  {k:10s} n={len(rs):4d}  area {med('area'):7.0f}  contrast {med('contrast'):+6.1f}  "
                      f"max prob {med('max_prob'):.2f}")
    print(f"\nwritten to {args.out} (iris images: keep local, do not upload)")


if __name__ == "__main__":
    main()
