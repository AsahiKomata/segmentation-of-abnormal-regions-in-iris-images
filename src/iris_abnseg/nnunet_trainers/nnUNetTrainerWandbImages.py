"""nnU-Net v2 trainer that logs validation predictions to W&B during training.

Every ``log_images_every`` epochs (and after the first and last epoch) a fixed set of
validation cases is predicted with the current weights and logged to the run of nnU-Net's
built-in W&B logger (``nnUNet_wandb_enabled=1``) as ``progress/images``: the input with
toggleable ground-truth / prediction masks, the per-image Dice in the caption, and as
``progress/overlay`` with fixed colours (red = GT only / missed, blue = prediction only / false
positive, green = overlap / hit). The same
cases are used every time, so the panel's step slider shows how predictions evolve.

nnU-Net only finds trainers inside its own package, so copy this file into
``nnunetv2/training/nnUNetTrainer/variants/`` (the Colab notebook does this) and train with
e.g. ``-tr nnUNetTrainerWandbImages_100epochs``.

It also saves ``checkpoint_latest.pth`` every ``save_every_epochs`` (10) epochs instead of 50,
so a dropped Colab session loses at most 10 epochs, and makes W&B resume work on Google Drive
(which cannot hold the ``wandb/latest-run`` symlink nnU-Net reads the run id from).

Variants against under-segmentation (lesions found but drawn too small), with values fixed in
advance rather than tuned on validation:

- ``...Tversky...``: the soft Dice term of nnU-Net's Dice + CE loss is replaced by the Tversky
  index with alpha = 0.3 (false positives) and beta = 0.7 (false negatives), so missed lesion
  pixels cost more than extra ones (alpha = beta = 0.5 is Dice).
- ``...FG66...``: 66 % of each batch is sampled around a lesion instead of nnU-Net's 33 %.
- ``...CC...``: adds the instance-wise CC-DiceCE term (Bouteille et al. 2025, arXiv 2511.17146)
  to the loss, 1:1 with the global term. Each ground-truth lesion (8-connected component) gets its
  Voronoi region (pixels closer to it than to any other lesion), Dice + CE is computed inside each
  region, and the regions are averaged, so every lesion weighs the same whatever its size and a
  missed small lesion costs as much as a missed large one. Images without lesions add nothing to
  this term (the global term still penalises their false positives). Computed on the
  full-resolution output only (deep-supervision outputs keep the global term), to keep the
  per-batch CPU work (connected components + distance transform) small.
"""

from __future__ import annotations

import json
import re
import os

import numpy as np
import torch

from torch import nn

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

try:  # nnU-Net's W&B logger re-sends its config on every start; on a resumed run (--c) W&B refuses
    # to change a key that is already stored (e.g. "dataset", which an earlier version of this
    # trainer overwrote with the dataset name), so allow the update.
    from nnunetv2.training.logging import nnunet_logger as _nl

    if hasattr(_nl, "WandbLogger"):
        def _update_config(self, config: dict):
            self.run.config.update(config, allow_val_change=True)

        _nl.WandbLogger.update_config = _update_config
except ImportError:
    pass
from nnunetv2.utilities.ddp_allgather import AllGatherGrad


# overlay colours (RGB): ground truth only = missed (red), prediction only = false positive
# (blue), both = hit (green)
OVERLAY_COLORS = {"fn": (255, 0, 0), "fp": (0, 0, 255), "tp": (0, 255, 0)}


def overlay_rgb(gray: np.ndarray, gt: np.ndarray, pred: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Alpha-blend GT/prediction on a grayscale image: red = GT only (FN), blue = prediction
    only (FP), green = both (TP). Returns HxWx3 uint8 RGB."""
    rgb = np.repeat(gray[..., None], 3, axis=2).astype(np.float32)
    gt, pred = gt.astype(bool), pred.astype(bool)
    for key, m in (("fn", gt & ~pred), ("fp", pred & ~gt), ("tp", gt & pred)):
        rgb[m] = (1 - alpha) * rgb[m] + alpha * np.array(OVERLAY_COLORS[key], np.float32)
    return rgb.clip(0, 255).astype(np.uint8)


def setting_label(trainer_name: str, dataset_name: str = "") -> str:
    """Short name of a trainer's setting for W&B run names: ``baseline-100ep``, ``tversky-100ep``,
    ``fg66-1000ep``, ``tversky-fg66-100ep``; other trainers keep their class name. ``anom-`` in front
    for the datasets with the PatchCore anomaly-map channel (scripts/patchcore_channel.py)."""
    prefix = "nnUNetTrainerWandbImages"
    tag = ("anommask-" if "AnomalyMask" in dataset_name else "anom-" if "Anomaly" in dataset_name
           else "pastehard-" if "PasteHard" in dataset_name else "paste-" if "Paste" in dataset_name else "obs-" if "Obstruction" in dataset_name else "")
    seed = re.search(r"Seed(\d+)", dataset_name)  # lesion_paste.py --name IrisPasteSeed<N>Fold
    if seed:
        tag = tag[:-1] + f"-seed{seed.group(1)}-"
    if "ZeroFix" in dataset_name:  # crop_iris.py without --keep-zeros: no zero pixels inside the image
        tag += "zfix-"
    if not trainer_name.startswith(prefix):
        return tag + trainer_name
    rest = trainer_name[len(prefix):]
    epochs = "1000"
    if rest.endswith("epochs") and "_" in rest:
        rest, ep = rest.rsplit("_", 1)
        epochs = ep[:-len("epochs")]
    parts = [p for p in ("Tversky", "FG66", "CC") if p in rest]
    return tag + "-".join([p.lower() for p in parts] or ["baseline"]) + f"-{epochs}ep"


def voronoi_lesion_regions(label: np.ndarray) -> tuple[np.ndarray, int]:
    """Split the image into one region per lesion: every pixel gets the id (1..n) of the nearest
    8-connected lesion component (its Voronoi region, approximate L2 distance). Returns (ids, n);
    ids is all 0 when there is no lesion."""
    fg = (label > 0).astype(np.uint8)
    try:
        import cv2
    except ImportError:  # nnU-Net does not require OpenCV; scipy is slower but always there
        cv2 = None
    if cv2 is None:
        from scipy import ndimage
        cc, n = ndimage.label(fg, structure=np.ones((3, 3), int))
        if n == 0:
            return np.zeros(label.shape, np.int64), 0
        idx = ndimage.distance_transform_edt(fg == 0, return_distances=False, return_indices=True)
        return cc[idx[0], idx[1]].astype(np.int64), n
    n, cc = cv2.connectedComponents(fg, connectivity=8)
    n -= 1
    if n <= 0:
        return np.zeros(label.shape, np.int64), 0
    # DIST_LABEL_PIXEL numbers the zero pixels of src (= the lesion pixels) 1, 2, ... in raster
    # order and labels every pixel with its nearest one; map those numbers to component ids
    _, nearest = cv2.distanceTransformWithLabels(1 - fg, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    lut = np.concatenate([[0], cc.ravel()[np.flatnonzero(fg.ravel())]]).astype(np.int64)
    return lut[nearest], n


class CCDiceCELoss(nn.Module):
    """CC-DiceCE (arXiv 2511.17146): mean over lesions of (1 - Dice + CE) inside each lesion's
    Voronoi region, per image, then averaged over the images that contain a lesion. Takes the raw
    logits (B, 2, H, W) and the label (B, 1, H, W) of the full-resolution output. Dice without
    smoothing, as in the paper."""

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        b = logits.shape[0]
        lab = target.reshape(b, *logits.shape[2:]).detach().to("cpu", torch.uint8).numpy()
        ids, offset, owner = np.zeros(lab.shape, np.int64), 0, []
        for i in range(b):
            r, n = voronoi_lesion_regions(lab[i])
            if n:
                ids[i] = np.where(r > 0, r + offset, 0)
                owner += [i] * n
                offset += n
        if offset == 0:
            return logits.sum() * 0.0  # no lesion in the batch: keep the graph, add nothing
        dev = logits.device
        rid = torch.from_numpy(ids).to(dev).reshape(-1)  # 0 = unused (only when an image has no lesion)
        y = target.reshape(-1).long()
        logp = torch.log_softmax(logits.float(), 1)
        p = logp[:, 1].exp().reshape(-1)
        ce = -logp.permute(0, 2, 3, 1).reshape(-1, logp.shape[1]).gather(1, y[:, None])[:, 0]
        g = (y == 1).float()

        def per_region(v):
            return torch.zeros(offset + 1, device=dev).index_add_(0, rid, v)[1:]

        npix, sp, sg, spg = per_region(torch.ones_like(p)), per_region(p), per_region(g), per_region(p * g)
        dice = 2 * spg / (sp + sg).clamp_min(1e-8)
        per_lesion = 1 - dice + per_region(ce) / npix.clamp_min(1)
        owner_t = torch.tensor(owner, device=dev)
        per_image = torch.zeros(b, device=dev).index_add_(0, owner_t, per_lesion)
        count = torch.bincount(owner_t, minlength=b).float()
        has = count > 0
        return (per_image[has] / count[has]).mean()


class WithCCDiceCE(nn.Module):
    """Global loss (nnU-Net's, possibly with deep supervision) + weight * CC-DiceCE on the
    full-resolution output."""

    def __init__(self, base: nn.Module, weight: float = 1.0):
        super().__init__()
        self.base, self.cc, self.weight = base, CCDiceCELoss(), weight

    def forward(self, output, target):
        full_out = output[0] if isinstance(output, (list, tuple)) else output
        full_tgt = target[0] if isinstance(target, (list, tuple)) else target
        return self.base(output, target) + self.weight * self.cc(full_out, full_tgt)


class TverskyLoss(nn.Module):
    """Soft Tversky loss with the interface of nnU-Net's MemoryEfficientSoftDiceLoss (returns the
    negative index). T = TP / (TP + alpha FP + beta FN); alpha = beta = 0.5 gives soft Dice."""

    def __init__(self, apply_nonlin=None, batch_dice: bool = False, do_bg: bool = True, smooth: float = 1.,
                 ddp: bool = True, alpha: float = 0.3, beta: float = 0.7):
        super().__init__()
        self.apply_nonlin, self.batch_dice, self.do_bg = apply_nonlin, batch_dice, do_bg
        self.smooth, self.ddp, self.alpha, self.beta = smooth, ddp, alpha, beta

    def forward(self, x, y, loss_mask=None):
        if self.apply_nonlin is not None:
            x = self.apply_nonlin(x)
        axes = tuple(range(2, x.ndim))
        with torch.no_grad():
            if x.ndim != y.ndim:
                y = y.view((y.shape[0], 1, *y.shape[1:]))
            if x.shape == y.shape:
                y_onehot = y.to(torch.float32)
            else:
                y_onehot = torch.zeros(x.shape, device=x.device, dtype=torch.float32)
                y_onehot.scatter_(1, y.long(), 1)
            if not self.do_bg:
                y_onehot = y_onehot[:, 1:]
            if loss_mask is not None:
                y_onehot = y_onehot * loss_mask
            sum_gt = y_onehot.sum(axes, dtype=torch.float32)
        if not self.do_bg:
            x = x[:, 1:]
        if loss_mask is not None:
            x = x * loss_mask
        tp = (x * y_onehot).sum(axes, dtype=torch.float32)
        sum_pred = x.sum(axes, dtype=torch.float32)
        if self.batch_dice:
            if self.ddp:
                tp = AllGatherGrad.apply(tp).sum(0, dtype=torch.float32)
                sum_pred = AllGatherGrad.apply(sum_pred).sum(0, dtype=torch.float32)
                sum_gt = AllGatherGrad.apply(sum_gt).sum(0, dtype=torch.float32)
            tp, sum_pred, sum_gt = (t.sum(0, dtype=torch.float32) for t in (tp, sum_pred, sum_gt))
        fp, fn = sum_pred - tp, sum_gt - tp
        ti = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth).clamp_min(1e-8)
        return -ti.mean()


class nnUNetTrainerWandbImages(nnUNetTrainer):
    log_images_every = 10
    n_lesion_cases = 6
    n_healthy_cases = 2
    save_every_epochs = 10
    tversky_alpha_beta: tuple[float, float] | None = None  # None: nnU-Net's soft Dice
    oversample_fg: float | None = None  # None: nnU-Net's 0.33
    cc_weight: float = 0.0  # > 0: add weight x CC-DiceCE (instance-wise) to the loss

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        if plans.get("continue_training", False):
            self._prepare_wandb_resume(plans, configuration, fold)
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.save_every = self.save_every_epochs
        if self.oversample_fg is not None:
            self.oversample_foreground_percent = self.oversample_fg
        self._vis_cases = None  # list of (case, image CHW float32, label HW uint8)
        self._name_wandb_run()

    def _prepare_wandb_resume(self, plans: dict, configuration: str, fold: int):
        """nnU-Net finds the run to resume via ``wandb/latest-run/run-<id>.wandb``. Google Drive
        cannot store symlinks, so recreate that entry (an empty marker file) from the id saved in
        ``wandb_run.json`` (or, for runs started before that file existed, from the newest
        ``wandb/run-<time>-<id>`` folder). Does nothing if latest-run is already there."""
        results = os.environ.get("nnUNet_results")
        if not results:
            return
        out = os.path.join(results, plans["dataset_name"],  # same as nnUNetTrainer.output_folder
                           f"{self.__class__.__name__}__{plans['plans_name']}__{configuration}",
                           f"fold_{fold}")
        info_p = os.path.join(out, "wandb_run.json")
        wdir = os.path.join(out, "wandb")
        latest = os.path.join(wdir, "latest-run")
        if not os.path.isdir(wdir) or os.path.exists(latest):
            return
        if os.path.isfile(info_p):
            with open(info_p) as f:
                run_id = json.load(f)["id"]
        else:  # runs started by an older version: take the id of the newest run-<time>-<id> folder
            runs = sorted(d for d in os.listdir(wdir)
                          if d.startswith(("run-", "offline-run-")) and os.path.isdir(os.path.join(wdir, d)))
            if not runs:
                return
            run_id = runs[-1].rsplit("-", 1)[-1]
        if os.path.islink(latest):  # dangling symlink
            os.remove(latest)
        os.makedirs(latest, exist_ok=True)
        open(os.path.join(latest, f"run-{run_id}.wandb"), "a").close()

    # ------------------------------------------------------------------ helpers
    def _name_wandb_run(self):
        """Prefix W&B's auto-generated run name with the setting and fold
        (``tversky-100ep-fold0-twilight-night-16``), tag it, and save its id/name/url to
        ``wandb_run.json`` in the fold folder so that later evaluation can log into the same run.
        Runs named by older versions (``fold0-...``) get the setting prefix when resumed."""
        lg = self._wandb_logger()
        if lg is None or self.local_rank != 0:
            return
        run = lg.run
        label = setting_label(self.__class__.__name__, self.plans_manager.dataset_name)
        name = run.name or run.id
        if not name.startswith(f"fold{self.fold}"):
            name = f"fold{self.fold}-{name}"
        if not name.startswith(f"{label}-"):
            name = f"{label}-{name}"
        run.name = name
        run.tags = tuple(sorted(set(run.tags or ()) | {f"fold{self.fold}", self.__class__.__name__, label}))
        run.config.update({"fold": self.fold, "trainer": self.__class__.__name__, "setting": label,
                           "dataset_name": self.plans_manager.dataset_name,
                           "loss": "tversky+ce" if self.tversky_alpha_beta else "dice+ce",
                           "tversky_alpha_beta": list(self.tversky_alpha_beta or ()),
                           "cc_dice_ce_weight": self.cc_weight,
                           "oversample_foreground_percent": self.oversample_foreground_percent},
                          allow_val_change=True)
        info = {"id": run.id, "name": run.name, "project": run.project, "entity": run.entity,
                "url": getattr(run, "url", None)}
        with open(f"{self.output_folder}/wandb_run.json", "w") as f:
            json.dump(info, f, indent=2)
        self.print_to_log_file(f"W&B run: {run.name} ({info['url']})")

    def _build_loss(self):
        loss = self._build_global_loss()
        if self.cc_weight:
            self.print_to_log_file(f"loss: + {self.cc_weight} x CC-DiceCE (full resolution)")
            return WithCCDiceCE(loss, self.cc_weight)
        return loss

    def _build_global_loss(self):
        loss = super()._build_loss()
        if self.tversky_alpha_beta is None:
            return loss
        inner = loss.loss if hasattr(loss, "weight_factors") else loss  # unwrap deep supervision
        old = inner.dc
        old = getattr(old, "_orig_mod", old)  # torch.compile wrapper
        alpha, beta = self.tversky_alpha_beta
        inner.dc = TverskyLoss(apply_nonlin=old.apply_nonlin, batch_dice=old.batch_dice, do_bg=old.do_bg,
                               smooth=old.smooth, ddp=old.ddp, alpha=alpha, beta=beta)
        if self._do_i_compile():
            inner.dc = torch.compile(inner.dc)
        self.print_to_log_file(f"loss: Tversky (alpha={alpha}, beta={beta}) + CE")
        return loss

    def _wandb_logger(self):
        for lg in getattr(self.logger, "loggers", []):
            if hasattr(lg, "run"):
                return lg
        return None

    def _pick_vis_cases(self):
        _, val_keys = self.do_split()
        ds = self.dataset_class(self.preprocessed_dataset_folder, sorted(val_keys))
        lesion, healthy = [], []
        for key in sorted(val_keys):
            data, seg, _, _ = ds.load_case(key)
            img = np.asarray(data[:, 0], dtype=np.float32)        # (C, H, W); 2D cases have z=1
            lab = (np.asarray(seg[0, 0]) > 0).astype(np.uint8)    # -1 (outside nonzero) -> 0
            (lesion if lab.any() else healthy).append((key, img, lab))

        def spread(items, n):  # evenly spaced picks, deterministic
            if len(items) <= n:
                return items
            idx = np.linspace(0, len(items) - 1, n).round().astype(int)
            return [items[i] for i in idx]

        return spread(lesion, self.n_lesion_cases) + spread(healthy, self.n_healthy_cases)

    def _divisor(self) -> int:
        try:
            strides = self.configuration_manager.network_arch_init_kwargs["strides"]
            return int(np.prod([s[-1] if isinstance(s, (list, tuple)) else s for s in strides]))
        except Exception:
            return 64

    @torch.no_grad()
    def _predict(self, img: np.ndarray) -> np.ndarray:
        _, h, w = img.shape
        d = self._divisor()
        ph, pw = (-h) % d, (-w) % d
        x = torch.from_numpy(img)[None].to(self.device)
        x = torch.nn.functional.pad(x, (0, pw, 0, ph))
        net = self.network
        was_training = net.training
        net.eval()
        try:
            with torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
                out = net(x)
        finally:
            net.train(was_training)
        if isinstance(out, (list, tuple)):  # deep supervision: full resolution first
            out = out[0]
        return out[0, :, :h, :w].float().argmax(0).cpu().numpy().astype(np.uint8)

    def _log_images(self):
        lg = self._wandb_logger()
        if lg is None or self.local_rank != 0:
            return
        step = self.current_epoch
        if getattr(lg, "resume", False) and step < getattr(lg, "wandb_init_step", 0):
            return
        import wandb

        if self._vis_cases is None:
            self._vis_cases = self._pick_vis_cases()
        labels = {0: "background", 1: "abnormal"}
        images, overlays, dices, recalls, precisions = [], [], [], [], []
        for case, img, lab in self._vis_cases:
            pred = self._predict(img)
            tp, fp, fn = int((pred & lab).sum()), int((pred & ~lab.astype(bool)).sum()), int((~pred.astype(bool) & lab).sum())
            dice = 2 * tp / (2 * tp + fp + fn) if (tp + fp + fn) else 1.0
            if lab.any():
                dices.append(dice)
                recalls.append(tp / (tp + fn))
                if tp + fp:
                    precisions.append(tp / (tp + fp))
            v = img[0]
            lo, hi = np.percentile(v, 1), np.percentile(v, 99)
            disp = (np.clip((v - lo) / (hi - lo + 1e-8), 0, 1) * 255).astype(np.uint8)
            kind = "lesion" if lab.any() else "healthy"
            cap = f"{case} | {kind} | dice {dice:.3f} | TP {tp} FP {fp} FN {fn} px"
            images.append(wandb.Image(
                disp, caption=cap,
                masks={"ground_truth": {"mask_data": lab, "class_labels": labels},
                       "prediction": {"mask_data": pred, "class_labels": labels}}))
            overlays.append(wandb.Image(overlay_rgb(disp, lab, pred), caption=cap))
        log = {"progress/images": images, "progress/overlay": overlays}
        if dices:
            log["progress/vis_lesion_dice_mean"] = float(np.mean(dices))
            log["progress/vis_lesion_recall_mean"] = float(np.mean(recalls))
        if precisions:
            log["progress/vis_lesion_precision_mean"] = float(np.mean(precisions))
        lg.run.log(log, step=step)

    # -------------------------------------------------------------------- hooks
    def on_epoch_end(self):
        e = self.current_epoch
        if e == 0 or (e + 1) % self.log_images_every == 0 or e == self.num_epochs - 1:
            try:
                self._log_images()
            except Exception as ex:  # never let visualisation break training
                self.print_to_log_file(f"W&B image logging failed: {ex!r}")
        super().on_epoch_end()


class nnUNetTrainerWandbImages_100epochs(nnUNetTrainerWandbImages):
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 100


class nnUNetTrainerWandbImages_50epochs(nnUNetTrainerWandbImages):
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 50


# --- variants against under-segmentation (fixed values, see module docstring) ---------------

class nnUNetTrainerWandbImagesTversky(nnUNetTrainerWandbImages):
    tversky_alpha_beta = (0.3, 0.7)


class nnUNetTrainerWandbImagesFG66(nnUNetTrainerWandbImages):
    oversample_fg = 0.66


class nnUNetTrainerWandbImagesTverskyFG66(nnUNetTrainerWandbImages):
    tversky_alpha_beta = (0.3, 0.7)
    oversample_fg = 0.66


class nnUNetTrainerWandbImagesTversky_100epochs(nnUNetTrainerWandbImages_100epochs):
    tversky_alpha_beta = (0.3, 0.7)


class nnUNetTrainerWandbImagesFG66_100epochs(nnUNetTrainerWandbImages_100epochs):
    oversample_fg = 0.66


class nnUNetTrainerWandbImagesTverskyFG66_100epochs(nnUNetTrainerWandbImages_100epochs):
    tversky_alpha_beta = (0.3, 0.7)
    oversample_fg = 0.66


class nnUNetTrainerWandbImagesCC_100epochs(nnUNetTrainerWandbImages_100epochs):
    cc_weight = 1.0


class nnUNetTrainerWandbImagesTverskyCC_100epochs(nnUNetTrainerWandbImages_100epochs):
    tversky_alpha_beta = (0.3, 0.7)
    cc_weight = 1.0
