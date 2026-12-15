"""Check the PyTorch port against the official reference outputs.

The official repo ships one MICHE-I sample (``Codes/Post-processing/data``) with the
network outputs saved by ``scipy.misc.imsave`` (min-max scaled to 0-255). We run the
converted MICHE model on the same image and compare after the same scaling.

Example:
    python scripts/irisparsenet_verify.py \
        --prototxt weights/irisparsenet/deploy_miche.prototxt \
        --weights weights/irisparsenet/dl_miche/miche_iris_iter_30000.caffemodel \
        --ref-dir weights/irisparsenet/ref --stem 001_IP5_IN_R_RI_01_2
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


def bytescale(a: np.ndarray) -> np.ndarray:
    """What scipy.misc.imsave did to float arrays."""
    a = a.astype(np.float64)
    return np.round((a - a.min()) / max(a.max() - a.min(), 1e-12) * 255)


def load_model(prototxt: str, weights: str) -> IrisParseNet:
    if weights.endswith(".caffemodel"):
        return IrisParseNet(prototxt, weights).eval()
    m = IrisParseNet(prototxt)
    m.load_state_dict(torch.load(weights, map_location="cpu"))
    return m.eval()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prototxt", required=True)
    ap.add_argument("--weights", required=True, help=".caffemodel or converted .pth")
    ap.add_argument("--ref-dir", required=True)
    ap.add_argument("--stem", default="001_IP5_IN_R_RI_01_2")
    ap.add_argument("--tol", type=float, default=1.0, help="max allowed 0-255 difference")
    args = ap.parse_args()

    ref_dir = Path(args.ref_dir)
    img = cv2.imread(str(ref_dir / f"img_{args.stem}.JPEG"))
    out = load_model(args.prototxt, args.weights).predict(img)

    ok = True
    for key in ("iris", "pupil", "mask"):
        ref = cv2.imread(str(ref_dir / f"{key}_{args.stem}.png"), cv2.IMREAD_GRAYSCALE).astype(np.float64)
        ours = bytescale(out[key])
        diff = np.abs(ours - ref)
        binary_ref = np.unique(ref).size <= 2
        if binary_ref:  # reference was saved thresholded
            a, b = out[key] > 0.5, ref > 127
            iou = (a & b).sum() / max((a | b).sum(), 1)
            passed = iou > 0.999
            print(f"{key:5s}  reference is binary -> IoU(ours>0.5, ref) = {iou:.4f}  {'OK' if passed else 'NG'}")
        else:
            passed = diff.max() <= args.tol
            print(f"{key:5s}  |diff| mean {diff.mean():.3f}  max {diff.max():.0f} (0-255)  {'OK' if passed else 'NG'}")
        ok &= bool(passed)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
