"""Make iris ROI masks from IrisParseNet outputs (see ``irisparsenet_infer.py``).

Example:
    python scripts/make_iris_roi.py \
        --pred outputs/irisparsenet_casia_tissue/scale_1 \
        --images data/iris_tissue/images \
        --out outputs/iris_roi_tissue \
        --gt data/iris_tissue/masks          # optional: report lesion coverage
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from iris_abnseg.roi import RoiParams, build_iris_roi  # noqa: E402


def visualize(img: np.ndarray, r: dict, gt: np.ndarray | None) -> np.ndarray:
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
    roi = r["roi"]
    vis[roi] = (0.65 * vis[roi] + 0.35 * np.array([255, 120, 0])).astype(np.uint8)  # ROI: blue
    occ = r["eyelid"]
    vis[occ] = (0.6 * vis[occ] + 0.4 * np.array([0, 200, 255])).astype(np.uint8)  # removed eyelid: yellow
    if r["ellipse"] is not None:
        cv2.ellipse(vis, r["ellipse"], (0, 255, 0), 1)
    cnts, _ = cv2.findContours(r["pupil"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(vis, cnts, -1, (0, 255, 0), 1)
    if gt is not None:
        cnts, _ = cv2.findContours(gt.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(vis, cnts, -1, (0, 0, 255), 1)  # lesion GT: red outline
    return vis


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True, help="folder with mask/ and pupil/ from irisparsenet_infer.py")
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gt", help="optional lesion masks to report coverage")
    ap.add_argument("--remove-eyelid", action="store_true",
                    help="also remove bright border-connected regions in the upper/lower sectors (conservative)")
    args = ap.parse_args()

    params = RoiParams(remove_eyelid=args.remove_eyelid)
    pred, out = Path(args.pred), Path(args.out)
    for sub in ("roi", "annulus", "visible", "visible_fit", "open", "open_fit", "iris_open", "overlay", "overlay_visible", "overlay_fit"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    rows = []
    methods: dict = {}
    limbus_rows = []
    lid_n = {"upper": 0, "lower": 0}
    for mp in sorted((pred / "mask").glob("*.png")):
        stem = mp.stem
        mask = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE).astype(np.float32)
        pupil = cv2.imread(str(pred / "pupil" / f"{stem}.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32)
        img = cv2.imread(str(Path(args.images) / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
        edge_p = pred / "iris" / f"{stem}.png"
        edge = cv2.imread(str(edge_p), cv2.IMREAD_GRAYSCALE).astype(np.float32) if edge_p.exists() else None
        r = build_iris_roi(mask, pupil, img, params, edge=edge)
        methods[r.get("method")] = methods.get(r.get("method"), 0) + 1
        if r["ellipse"] is not None:
            (ecx, ecy), (ew, eh), eang = r["ellipse"]
            limbus_rows.append(f"{stem},{ecx:.2f},{ecy:.2f},{ew / 2:.2f},{eh / 2:.2f},{eang:.2f},{r['method']}")
        cv2.imwrite(str(out / "roi" / f"{stem}.png"), r["roi"].astype(np.uint8) * 255)
        cv2.imwrite(str(out / "annulus" / f"{stem}.png"), r["annulus"].astype(np.uint8) * 255)
        cv2.imwrite(str(out / "visible" / f"{stem}.png"), r["visible"].astype(np.uint8) * 255)
        for k in ("visible_fit", "open", "open_fit", "iris_open"):
            cv2.imwrite(str(out / k / f"{stem}.png"), r[k].astype(np.uint8) * 255)
        lid_n["upper"] += r["lids"].get("upper") is not None
        lid_n["lower"] += r["lids"].get("lower") is not None
        gt = None
        if args.gt:
            g = cv2.imread(str(Path(args.gt) / f"{stem}.png"), cv2.IMREAD_UNCHANGED)
            gt = (g[..., :3].max(2) if g.ndim == 3 else g) > 0
            n = max(gt.sum(), 1)
            rows.append((stem, (gt & r["annulus"]).sum() / n, (gt & r["roi"]).sum() / n,
                         (gt & r["pupil"]).sum() / n, r["roi"].sum(),
                         (gt & r["visible"]).sum() / n, r["visible"].sum(),
                         (gt & r["visible_fit"]).sum() / n, r["visible_fit"].sum(),
                         (gt & r["open"]).sum() / n, r["open"].sum(),
                         (gt & r["open_fit"]).sum() / n, r["open_fit"].sum()))
        cv2.imwrite(str(out / "overlay" / f"{stem}.png"), visualize(img, r, gt))
        cv2.imwrite(str(out / "overlay_visible" / f"{stem}.png"), visualize(img, {**r, "roi": r["visible"]}, gt))
        cv2.imwrite(str(out / "overlay_fit" / f"{stem}.png"),
                    visualize(img, {**r, "roi": r["visible_fit"], "pupil": r["pupil_fit"]}, gt))

    print("limbus fit:", methods, "| eyelid parabola found:", lid_n, "of", sum(methods.values()))
    with open(out / "limbus.csv", "w") as f:  # used by crop_iris.py
        f.write("stem,cx,cy,rx,ry,angle,method\n" + "\n".join(limbus_rows) + "\n")
    if rows:
        a = np.array([x[1:] for x in rows], float)
        print(f"{len(rows)} images | lesion px inside annulus: mean {a[:, 0].mean():.3f} min {a[:, 0].min():.3f}"
              f" | inside ROI: mean {a[:, 1].mean():.3f} min {a[:, 1].min():.3f}"
              f" | lost to pupil: mean {a[:, 2].mean():.3f} | ROI area median {int(np.median(a[:, 3]))} px")
        print(f"visible ROI: lesion px inside mean {a[:, 4].mean():.3f} min {a[:, 4].min():.3f}"
              f" | area median {int(np.median(a[:, 5]))} px ({np.median(a[:, 5] / a[:, 3]):.0%} of ROI)")
        worst = sorted(rows, key=lambda x: x[2])[:5]
        print("lowest ROI coverage:", ", ".join(f"{x[0]} {x[2]:.2f}" for x in worst))
        worst = sorted(rows, key=lambda x: x[5])[:5]
        print("lowest visible coverage:", ", ".join(f"{x[0]} {x[5]:.2f}" for x in worst))
        print(f"visible_fit ROI: lesion px inside mean {a[:, 6].mean():.3f} min {a[:, 6].min():.3f}"
              f" | area median {int(np.median(a[:, 7]))} px ({np.median(a[:, 7] / a[:, 3]):.0%} of ROI)")
        with open(out / "coverage.csv", "w") as f:
            f.write("stem,annulus_cov,roi_cov,pupil_loss,roi_area,visible_cov,visible_area,visible_fit_cov,"
                    "visible_fit_area,open_cov,open_area,open_fit_cov,open_fit_area\n")
            for s, *v in rows:
                f.write(s + "," + ",".join(f"{x:.4f}" for x in v) + "\n")


if __name__ == "__main__":
    main()
