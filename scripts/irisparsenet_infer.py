"""Run IrisParseNet on a folder of images and save the maps and overlays.

Example (CASIA.v4-distance weights on local NIR images):
    python scripts/irisparsenet_infer.py \
        --prototxt weights/irisparsenet/deploy_casia.prototxt \
        --weights weights/irisparsenet/irisparsenet_casia.pth \
        --images data/iris_tissue/images --out outputs/irisparsenet_casia \
        --scales 1.0 0.5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from iris_abnseg.models.irisparsenet import IrisParseNet  # noqa: E402

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def overlay(img: np.ndarray, out: dict[str, np.ndarray]) -> np.ndarray:
    vis = img.copy() if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    mask = out["mask"] > 0.5
    vis[mask] = (0.6 * vis[mask] + 0.4 * np.array([255, 0, 0])).astype(np.uint8)  # iris mask: blue
    vis[out["iris"] > 0.5] = (0, 0, 255)  # boundaries: red
    vis[out["pupil"] > 0.5] = (0, 255, 0)  # pupil map: green
    return vis


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prototxt", required=True)
    ap.add_argument("--weights", required=True, help=".caffemodel or converted .pth")
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scales", type=float, nargs="+", default=[1.0],
                    help="resize factors applied before inference (maps are resized back)")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    if args.weights.endswith(".caffemodel"):
        model = IrisParseNet(args.prototxt, args.weights)
    else:
        model = IrisParseNet(args.prototxt)
        model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    model.eval().to(args.device)

    paths = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in EXTS)
    out_root = Path(args.out)
    for s in args.scales:
        d = out_root / f"scale_{s:g}"
        for sub in ("mask", "iris", "pupil", "overlay"):
            (d / sub).mkdir(parents=True, exist_ok=True)
        for p in paths:
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            h, w = img.shape[:2]
            x = img if s == 1.0 else cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
            res = model.predict(x, device=args.device)
            res = {k: cv2.resize(v, (w, h), interpolation=cv2.INTER_LINEAR) for k, v in res.items()}
            for k, v in res.items():
                cv2.imwrite(str(d / k / f"{p.stem}.png"), np.clip(v * 255, 0, 255).astype(np.uint8))
            cv2.imwrite(str(d / "overlay" / f"{p.stem}.png"), overlay(img, res))
        print(f"scale {s:g}: {len(paths)} images -> {d}")


if __name__ == "__main__":
    main()
