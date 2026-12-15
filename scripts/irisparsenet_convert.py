"""Convert official IrisParseNet Caffe weights to a PyTorch state dict.

Example:
    python scripts/irisparsenet_convert.py \
        --prototxt weights/irisparsenet/deploy_casia.prototxt \
        --caffemodel weights/irisparsenet/dl_casia/casia_iris_iter_30000.caffemodel \
        --out weights/irisparsenet/irisparsenet_casia.pth
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from iris_abnseg.models.irisparsenet import IrisParseNet  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prototxt", required=True)
    ap.add_argument("--caffemodel", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    model = IrisParseNet(args.prototxt)
    loaded = model.net.load_caffemodel(args.caffemodel, strict=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out)
    n = sum(t.numel() for t in model.state_dict().values())
    print(f"loaded {len(loaded)} layers, {n / 1e6:.2f}M values -> {args.out}")


if __name__ == "__main__":
    main()
