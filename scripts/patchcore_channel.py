"""Build nnU-Net datasets whose 2nd input channel is a PatchCore anomaly map, without leakage.

Goal: nnU-Net gets (NIR image, PatchCore anomaly map). The anomaly map gives a lesion-type-agnostic
"this deviates from healthy irises" cue; the supervised network can learn which high-anomaly
places are normal (eyelids, eyelashes, reflections).

Leakage rule: no image's anomaly map may come from a memory bank that holds its own subject, and
for outer fold k (the nnU-Net validation fold) no bank used for any of its images may hold a subject
of fold k. Therefore, for outer fold k:
  * training image in fold j (j != k): bank = healthy subjects of the folds other than j and k;
  * validation image (fold k):        bank = healthy subjects of the folds other than k and v(k),
                                       v(k) = (k + 1) mod n, so that it has the same size as the
                                       training banks (3 of 5 folds) and scores are comparable.
The bank of a fold pair {a, b} is the same for both outer folds that need it, so 10 banks serve all.
As the training maps differ per outer fold, one nnU-Net dataset is written per outer fold
(Dataset<first-id + k>_<name><k>); train only fold k on it.

Banks: healthy images (no lesion mask) of subjects without any lesion, PatchCore as in
scripts/patchcore.py (WideResNet-50 layer2+3, coreset 10 %, nearest-neighbour distance).

Channel 1 (_0001.png): anomaly map of the central 320x320 iris crop, placed in the 512x512 canvas
(zeros outside, like the zero padding of the image), scaled per outer fold by one fixed number:
S_k = the --scale-pct (99.9) percentile of the map values of the *training* healthy images of
outer fold k; value -> round(255 * min(map / S_k, 1)). The channel is named "rgb_to_0_1", so nnU-Net
only divides by 255 (its default z-score works per image and would stretch a calm healthy map).

--roi-mask NAME (e.g. iris_mask from scripts/add_iris_mask.py): the map is set to 0 outside the
analysis region (limbus minus eyelid caps minus fitted pupil) and S_k is taken inside it; use another
--first-id / --name for these datasets (existing datasets are not overwritten without --overwrite).

Example (server):
  python scripts/patchcore_channel.py --work ~/iris_abnseg/patchcore_nested
  for k in 0 1 2 3 4; do nnUNetv2_plan_and_preprocess -d $((10+k)) -c 2d --verify_dataset_integrity; done
  CUDA_VISIBLE_DEVICES=1 nnUNetv2_train 10 2d 0 -tr nnUNetTrainerWandbImages_100epochs --npz   # fold 0 on dataset 10
  ... nnUNetv2_train 11 2d 1 ..., 12 2d 2, 13 2d 3, 14 2d 4
  python scripts/nnunet_eval.py --dataset 'Dataset01{fold}_IrisAnomalyFold{fold}'
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import patchcore as pc  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default=os.path.join(os.environ.get("nnUNet_raw", "nnunet/raw"), "Dataset002_IrisTissueHealthy"),
                    help="source nnU-Net raw dataset (images, labels, case_subjects.json, splits_final.json)")
    ap.add_argument("--out-raw", default=os.environ.get("nnUNet_raw", "nnunet/raw"))
    ap.add_argument("--preprocessed", default=os.environ.get("nnUNet_preprocessed", "nnunet/preprocessed"),
                    help="splits_final.json is copied to <preprocessed>/<dataset>/ (nnU-Net reads it there)")
    ap.add_argument("--first-id", type=int, default=10)
    ap.add_argument("--name", default="IrisAnomalyFold")
    ap.add_argument("--work", default="outputs/patchcore_nested", help="anomaly maps and info.json")
    ap.add_argument("--folds", type=int, nargs="*", default=None, help="outer folds to build (default all)")
    ap.add_argument("--backbone", default="wide_resnet50_2", choices=list(pc.BACKBONES))
    ap.add_argument("--size", type=int, default=448)
    ap.add_argument("--dim", type=int, default=1024)
    ap.add_argument("--coreset", type=float, default=0.1)
    ap.add_argument("--scale-pct", type=float, default=99.9)
    ap.add_argument("--roi-mask", default=None, help="zero the map outside <raw>/NAME/<case>.png (and the "
                                                    "1.1 x limbus circle); e.g. iris_mask")
    ap.add_argument("--overwrite", action="store_true", help="replace existing output datasets")
    ap.add_argument("--device", default="")
    args = ap.parse_args()

    raw = Path(args.raw)
    data, splits, fold_of, lesion_subjects = pc.load_dataset(raw, [], 130.0, 1.1, args.roi_mask)
    n = len(splits)
    outer = args.folds if args.folds is not None else list(range(n))
    normal_in = {j: [c for c in splits[j]["val"] if c in data and not data[c]["gt"].any()
                     and data[c]["subject"] not in lesion_subjects] for j in range(n)}
    v = {k: (k + 1) % n for k in range(n)}
    names = {k: f"Dataset{args.first_id + k:03d}_{args.name}{k}" for k in outer}
    exist = [nm for nm in names.values() if (Path(args.out_raw) / nm).exists()]
    if exist and not args.overwrite:
        raise SystemExit(f"already there (pass --overwrite, or another --first-id / --name): {', '.join(exist)}")

    # which images each fold-pair bank has to score, per outer fold
    tasks = defaultdict(list)  # frozenset({a, b}) -> [(k, case)]
    for k in outer:
        for j in range(n):
            pair = frozenset({j, k}) if j != k else frozenset({k, v[k]})
            tasks[pair] += [(k, c) for c in splits[j]["val"] if c in data]

    # leak check: the bank of every scored image excludes its own fold and the outer fold
    for pair, items in tasks.items():
        bank_subjects = {data[c]["subject"] for m in range(n) if m not in pair for c in normal_in[m]}
        for k, c in items:
            assert k in pair and fold_of[c] in pair, (pair, k, c)
            assert data[c]["subject"] not in bank_subjects, (pair, c)
            assert not bank_subjects & {data[x]["subject"] for x in splits[k]["val"]}, (pair, k)
    print(f"leak check passed: {sum(len(t) for t in tasks.values())} maps from {len(tasks)} banks; "
          f"no map uses its own subject or a subject of its outer validation fold")

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else
                                          "mps" if torch.backends.mps.is_available() else "cpu"))
    model = pc.Extractor(args.backbone, args.dim).to(device).eval()
    t0 = time.time()
    feats = pc.extract(model, data, sorted(data), args.size, device)
    print(f"device {device}; features of {len(feats)} images in {time.time() - t0:.0f} s")

    maps = defaultdict(dict)  # k -> case -> 320x320 float32
    info = dict(config={k: v_ for k, v_ in vars(args).items()}, banks={})
    for pair in sorted(tasks, key=sorted):
        cs = [c for m in range(n) if m not in pair for c in normal_in[m]]
        t1 = time.time()
        bank = torch.cat([feats[c].reshape(-1, feats[c].shape[-1]) for c in cs])
        full = len(bank)
        bank = pc.coreset(bank, args.coreset, device).float().to(device)
        for k, c in tasks[pair]:
            mp = pc.score_map(feats[c], bank, device).astype(np.float32)
            maps[k][c] = np.where(data[c]["roi"], mp, 0.0) if args.roi_mask else mp
        key = "-".join(map(str, sorted(pair)))
        info["banks"][key] = dict(healthy_images=len(cs), patches=full, kept=len(bank), scored=len(tasks[pair]))
        print(f"bank folds without {sorted(pair)}: {len(cs)} healthy images, {full} -> {len(bank)} patches, "
              f"scored {len(tasks[pair])} maps ({time.time() - t1:.0f} s)", flush=True)
        del bank

    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    src_json = json.load(open(raw / "dataset.json"))
    info["datasets"] = {}
    for k in outer:
        train = [c for c in maps[k] if fold_of[c] != k]
        healthy_px = np.concatenate([(maps[k][c][data[c]["roi"]] if args.roi_mask else maps[k][c].ravel())
                                     for c in train if not data[c]["gt"].any()])
        s_k = float(np.percentile(healthy_px, args.scale_pct))
        name = names[k]
        dst = Path(args.out_raw) / name
        if dst.exists():
            shutil.rmtree(dst)
        (dst / "imagesTr").mkdir(parents=True)
        (dst / "labelsTr").mkdir()
        for c in sorted(maps[k]):
            img512 = cv2.imread(str(raw / "imagesTr" / f"{c}_0000.png"), cv2.IMREAD_GRAYSCALE)
            canvas = np.zeros_like(img512)
            y0, x0 = (img512.shape[0] - pc.VIEW) // 2, (img512.shape[1] - pc.VIEW) // 2
            canvas[y0:y0 + pc.VIEW, x0:x0 + pc.VIEW] = np.round(255 * np.clip(maps[k][c] / s_k, 0, 1)).astype(np.uint8)
            shutil.copy(raw / "imagesTr" / f"{c}_0000.png", dst / "imagesTr" / f"{c}_0000.png")
            cv2.imwrite(str(dst / "imagesTr" / f"{c}_0001.png"), canvas)
            shutil.copy(raw / "labelsTr" / f"{c}.png", dst / "labelsTr" / f"{c}.png")
        dj = dict(src_json)
        dj.update(channel_names={"0": "NIR", "1": "rgb_to_0_1"}, name=f"{args.name}{k}", numTraining=len(maps[k]),
                  description=f"NIR iris crop + PatchCore anomaly map (nested, leak-free for outer fold {k}); "
                              f"train fold {k} only" + (f"; map zeroed outside {args.roi_mask}" if args.roi_mask else ""))
        json.dump(dj, open(dst / "dataset.json", "w"), indent=2)
        for f in ("case_subjects.json", "splits_final.json"):
            shutil.copy(raw / f, dst / f)
        pre = Path(args.preprocessed) / name
        pre.mkdir(parents=True, exist_ok=True)
        shutil.copy(raw / "splits_final.json", pre / "splits_final.json")
        np.savez_compressed(work / f"maps_outer{k}.npz", **{c: m.astype(np.float16) for c, m in maps[k].items()})
        val = [c for c in maps[k] if fold_of[c] == k]
        info["datasets"][name] = dict(outer_fold=k, scale_S=s_k, train_images=len(train), val_images=len(val),
                                      val_bank_without_folds=[k, v[k]])
        print(f"{name}: {len(maps[k])} cases (train {len(train)}, val {len(val)}), scale S = {s_k:.4f} -> {dst}")
    json.dump(info, open(work / "info.json", "w"), indent=1, default=str)
    print(f"maps and info.json in {work}/")


if __name__ == "__main__":
    main()
