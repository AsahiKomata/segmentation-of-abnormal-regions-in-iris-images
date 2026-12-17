"""Crop the iris to a fixed-size canvas (default 512x512), zero-padding the rest.

The limbus circle from ``make_iris_roi.py`` (``limbus.csv``) gives the centre and radius.
By default only the iris square (radius + margin) is copied at the original resolution and
placed in the centre of a zero canvas; ``--full-context`` instead fills the whole canvas
from the image around the iris centre. Pixels outside the original image are always 0.
If the iris square is larger than the canvas it is shrunk to fit (recorded as ``scale``).

Zero pixels inside the image (e.g. sensor noise in the pupil) are raised to 1 in the ``image``
crop, so 0 marks only pixels outside the original image. nnU-Net treats 0 as padding: in 2D its
hole filling does not reach inner zeros (the data are (1, H, W) arrays), so they would be left out
of the z-score normalisation (kept at 0 = mean grey inside the black pupil) and of the labels.
``--keep-zeros`` reproduces the crops made before this fix (Dataset002 / Dataset005).

All given folders (image, lesion mask, ROI, ...) are cropped with the same geometry, and
``crop_params.csv`` stores how to map back:  x_orig = (x_crop - pad_x) / scale + x0,
y_orig = (y_crop - pad_y) / scale + y0.

Example:
    python scripts/crop_iris.py --limbus outputs/iris_roi_tissue_v3/limbus.csv \
        --src image=data/iris_tissue/images --src mask=data/iris_tissue/masks \
        --src roi=outputs/iris_roi_tissue_v3/roi --src visible=outputs/iris_roi_tissue_v3/visible \
        --out outputs/crop512_tissue
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


def read_gray_or_binary(path: Path, binary: bool) -> np.ndarray:
    a = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if a is None:
        raise FileNotFoundError(path)
    if a.ndim == 3:
        a = a[..., :3].max(2) if binary else cv2.cvtColor(a[..., :3], cv2.COLOR_BGR2GRAY)
    if binary:
        a = (a > 0).astype(np.uint8) * 255
    return a


def crop_one(a: np.ndarray, cx: int, cy: int, half: int, size: int, scale: float, binary: bool,
             lift_zeros: bool = False) -> np.ndarray:
    """Copy the square [cx-half, cx+half) x [cy-half, cy+half) (zeros outside the image),
    resize by ``scale`` if needed and paste it in the centre of a zero canvas.
    ``lift_zeros``: zero pixels copied from the image become 1, so 0 means outside the image only."""
    side = 2 * half
    sq = np.zeros((side, side), a.dtype)
    x0, y0 = cx - half, cy - half
    sx0, sy0 = max(x0, 0), max(y0, 0)
    sx1, sy1 = min(x0 + side, a.shape[1]), min(y0 + side, a.shape[0])
    if sx1 > sx0 and sy1 > sy0:
        part = a[sy0:sy1, sx0:sx1]
        sq[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = np.maximum(part, 1) if lift_zeros else part
    if scale != 1.0:
        n = max(int(round(side * scale)), 1)
        sq = cv2.resize(sq, (n, n), interpolation=cv2.INTER_NEAREST if binary else cv2.INTER_AREA)
    canvas = np.zeros((size, size), a.dtype)
    p = (size - sq.shape[0]) // 2
    canvas[p:p + sq.shape[0], p:p + sq.shape[1]] = sq
    return canvas


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limbus", required=True, help="limbus.csv from make_iris_roi.py")
    ap.add_argument("--src", action="append", required=True,
                    help="name=folder; 'image' is read as grayscale, everything else as a binary mask")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--margin", type=int, default=10, help="pixels kept around the limbus circle")
    ap.add_argument("--half", type=int, default=0,
                    help="fixed half-size of the copied square for every image (0 = radius + margin); "
                         "a fixed value keeps crops independent of limbus-fit errors")
    ap.add_argument("--full-context", action="store_true", help="fill the whole canvas from the image")
    ap.add_argument("--keep-zeros", action="store_true",
                    help="keep zero pixels inside the image (crops made before the zero fix)")
    args = ap.parse_args()

    srcs = dict(s.split("=", 1) for s in args.src)
    out = Path(args.out)
    for name in srcs:
        (out / name).mkdir(parents=True, exist_ok=True)

    rows = []
    with open(args.limbus) as f:
        for row in csv.DictReader(f):
            stem = row["stem"]
            cx, cy = int(round(float(row["cx"]))), int(round(float(row["cy"])))
            r = max(float(row["rx"]), float(row["ry"]))
            if args.full_context:
                half = args.size // 2
            elif args.half > 0:
                half = args.half
            else:
                half = int(np.ceil(r + args.margin))
            scale = min(1.0, args.size / (2 * half))
            for name, folder in srcs.items():
                path = next((p for p in Path(folder).glob(stem + ".*")), None)
                if path is None:
                    continue
                binary = name != "image"
                a = read_gray_or_binary(path, binary)
                cv2.imwrite(str(out / name / f"{stem}.png"), crop_one(a, cx, cy, half, args.size, scale, binary,
                                                                 lift_zeros=not binary and not args.keep_zeros))
            pad = (args.size - int(round(2 * half * scale))) // 2
            rows.append((stem, cx - half, cy - half, scale, pad, pad, half, f"{r:.2f}"))

    with open(out / "crop_params.csv", "w") as f:
        f.write("stem,x0,y0,scale,pad_x,pad_y,half,limbus_r\n")
        for row in rows:
            f.write(",".join(map(str, row)) + "\n")
    shrunk = sum(1 for r in rows if r[3] < 1.0)
    print(f"{len(rows)} images -> {out} ({args.size}x{args.size}; shrunk to fit: {shrunk})")


if __name__ == "__main__":
    main()
