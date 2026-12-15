"""Convert 512x512 iris crops (``crop_iris.py``) into an nnU-Net v2 raw dataset.

Layout written to ``$nnUNet_raw/DatasetXXX_Name``::

    imagesTr/<case>_0000.png   NIR image (z-score normalised by nnU-Net)
    imagesTr/<case>_0001.png   iris ROI 0/1 (optional, --roi-channel; not normalised)
    labelsTr/<case>.png        0 = background, 1 = abnormal region
    dataset.json               NaturalImage2DIO (2D PNG)

and, if ``--preprocessed`` is given, ``splits_final.json`` with subject-wise folds
(GroupKFold on the subject ID, so both eyes of one person stay in the same fold).
nnU-Net only reads splits_final.json from the *preprocessed* dataset folder.

Case names: subject ID is the leading digits of the file stem (``0045left__...`` -> ``0045``).

Example:
    export nnUNet_raw=$PWD/nnunet/raw nnUNet_preprocessed=$PWD/nnunet/preprocessed
    python scripts/to_nnunet.py --crops outputs/crop512_tissue --crops outputs/crop512_healthy \
        --id 2 --name IrisTissueHealthy \
        --raw $nnUNet_raw --preprocessed $nnUNet_preprocessed --folds 5
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


def subject_of(stem: str) -> str:
    m = re.match(r"(\d+)", stem)
    return m.group(1) if m else stem.split("_")[0]


def safe_case(stem: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", stem).strip("_")


def group_kfold(cases: list[str], groups: dict[str, str], k: int, positive: set[str] | None = None) -> list[dict]:
    """Deterministic stratified GroupKFold on subjects.

    Subjects with any lesion case are spread first (each to the fold with the fewest lesion
    cases), then lesion-free subjects fill the folds with the fewest cases. All cases of one
    subject (both eyes, healthy or not) always stay in the same fold."""
    positive = positive or set()
    by_subj: dict[str, list[str]] = defaultdict(list)
    for c in cases:
        by_subj[groups[c]].append(c)
    k = min(k, len(by_subj))
    folds: list[list[str]] = [[] for _ in range(k)]
    n_pos = lambda f: sum(c in positive for c in f)
    has_pos = lambda s: any(c in positive for c in by_subj[s])
    for subj in sorted(by_subj, key=lambda s: (not has_pos(s), -len(by_subj[s]), s)):
        key = (lambda i: (n_pos(folds[i]), len(folds[i]))) if has_pos(subj) else (lambda i: len(folds[i]))
        folds[min(range(k), key=key)].extend(sorted(by_subj[subj]))
    splits = []
    for i in range(k):
        val = sorted(folds[i])
        train = sorted(c for j, f in enumerate(folds) if j != i for c in f)
        splits.append({"train": train, "val": val})
    return splits


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--crops", required=True, action="append",
                    help="output folder of crop_iris.py (image/, mask/, roi/); repeat to merge sets. "
                         "A set without mask/ (e.g. healthy eyes) gets empty labels")
    ap.add_argument("--raw", required=True, help="nnUNet_raw folder")
    ap.add_argument("--preprocessed", help="nnUNet_preprocessed folder (to write splits_final.json)")
    ap.add_argument("--id", type=int, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--roi-channel", action="store_true", help="add the iris ROI as input channel _0001")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    ds = f"Dataset{args.id:03d}_{args.name}"
    out = Path(args.raw) / ds
    (out / "imagesTr").mkdir(parents=True, exist_ok=True)
    (out / "labelsTr").mkdir(parents=True, exist_ok=True)

    cases, groups, positive = [], {}, set()
    img_paths = [(Path(c), p) for c in args.crops for p in sorted((Path(c) / "image").glob("*.png"))]
    for crops, img_p in img_paths:
        stem = img_p.stem
        case = safe_case(stem)
        if case in groups:
            raise SystemExit(f"duplicate case {case} (in {crops})")
        img = cv2.imread(str(img_p), cv2.IMREAD_GRAYSCALE)
        mask_p = crops / "mask" / f"{stem}.png"
        lab = (cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8) if mask_p.exists() \
            else np.zeros_like(img, np.uint8)  # e.g. healthy eyes: empty mask
        cv2.imwrite(str(out / "imagesTr" / f"{case}_0000.png"), img)
        if args.roi_channel:
            roi = (cv2.imread(str(crops / "roi" / f"{stem}.png"), cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8)
            cv2.imwrite(str(out / "imagesTr" / f"{case}_0001.png"), roi)
        cv2.imwrite(str(out / "labelsTr" / f"{case}.png"), lab)
        cases.append(case)
        groups[case] = subject_of(stem)
        if lab.any():
            positive.add(case)

    channels = {"0": "NIR"}
    if args.roi_channel:
        channels["1"] = "noNorm"  # binary ROI: keep 0/1
    dataset_json = {
        "channel_names": channels,
        "labels": {"background": 0, "abnormal": 1},
        "numTraining": len(cases),
        "file_ending": ".png",
        "overwrite_image_reader_writer": "NaturalImage2DIO",
        "name": args.name,
        "description": "NIR iris crops (512x512, zero padded) for abnormal-region segmentation",
    }
    (out / "dataset.json").write_text(json.dumps(dataset_json, indent=2))
    (out / "case_subjects.json").write_text(json.dumps(groups, indent=2))

    splits = group_kfold(cases, groups, args.folds, positive)
    if args.preprocessed:
        pre = Path(args.preprocessed) / ds
        pre.mkdir(parents=True, exist_ok=True)
        (pre / "splits_final.json").write_text(json.dumps(splits, indent=2))
    subjects = sorted(set(groups.values()))
    print(f"{ds}: {len(cases)} cases ({len(positive)} with lesions), {len(subjects)} subjects -> {out}")
    for i, s in enumerate(splits):
        vs = sorted({groups[c] for c in s["val"]})
        vp = sorted({groups[c] for c in s["val"] if c in positive})
        npos = sum(c in positive for c in s["val"])
        print(f"  fold {i}: val {len(s['val']):3d} cases ({npos} lesion), {len(vs)} subjects, lesion subjects {vp}")


if __name__ == "__main__":
    main()
