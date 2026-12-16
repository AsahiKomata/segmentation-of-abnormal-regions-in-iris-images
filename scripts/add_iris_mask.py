"""Write the analysis iris mask (``iris_open`` of make_iris_roi.py: limbus minus the eyelid caps
minus the fitted pupil) into an nnU-Net raw dataset as ``<raw>/iris_mask/<case>.png`` (0/255),
cropped exactly like the images (crop_params.csv of crop_iris.py). patchcore.py and
patchcore_channel.py read it with ``--roi-mask iris_mask``.

Example:
    python scripts/add_iris_mask.py --raw nnunet/raw/Dataset002_IrisTissueHealthy \\
        --set outputs/iris_roi_tissue_v4/iris_open outputs/crop512_tissue/crop_params.csv \\
        --set outputs/iris_roi_healthy_v4/iris_open outputs/crop512_healthy/crop_params.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crop_iris import crop_one  # noqa: E402
from to_nnunet import safe_case  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True, help="nnU-Net raw dataset folder (imagesTr/, labelsTr/)")
    ap.add_argument("--set", nargs=2, action="append", required=True, metavar=("MASK_DIR", "CROP_PARAMS"),
                    help="full-resolution masks and the crop_params.csv of the same images; repeat per set")
    ap.add_argument("--name", default="iris_mask")
    args = ap.parse_args()

    raw = Path(args.raw)
    cases = {p.stem for p in (raw / "labelsTr").glob("*.png")}
    out = raw / args.name
    out.mkdir(exist_ok=True)
    done, area = set(), []
    for mask_dir, params in args.set:
        for row in csv.DictReader(open(params)):
            case = safe_case(row["stem"])
            if case not in cases:
                continue
            m = cv2.imread(str(Path(mask_dir) / f"{row['stem']}.png"), cv2.IMREAD_GRAYSCALE)
            if m is None:
                raise SystemExit(f"missing mask {mask_dir}/{row['stem']}.png")
            half, scale = int(row["half"]), float(row["scale"])
            cx, cy = int(row["x0"]) + half, int(row["y0"]) + half
            size = cv2.imread(str(raw / "imagesTr" / f"{case}_0000.png"), cv2.IMREAD_GRAYSCALE).shape[0]
            c = crop_one((m > 0).astype(np.uint8), cx, cy, half, size, scale, True).astype(np.uint8)
            cv2.imwrite(str(out / f"{case}.png"), (c > 0).astype(np.uint8) * 255)
            done.add(case)
            area.append(int((c > 0).sum()))
    missing = sorted(cases - done)
    if missing:
        raise SystemExit(f"{len(missing)} cases without a mask, e.g. {missing[:3]}")
    print(f"{len(done)} masks -> {out} (median area {int(np.median(area))} px)")


if __name__ == "__main__":
    main()
