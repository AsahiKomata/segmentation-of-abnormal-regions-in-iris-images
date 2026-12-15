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
"""

from __future__ import annotations

import json
import os

import numpy as np
import torch

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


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


class nnUNetTrainerWandbImages(nnUNetTrainer):
    log_images_every = 10
    n_lesion_cases = 6
    n_healthy_cases = 2
    save_every_epochs = 10

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        if plans.get("continue_training", False):
            self._prepare_wandb_resume(plans, configuration, fold)
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.save_every = self.save_every_epochs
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
        """Prefix W&B's auto-generated run name with the fold (``fold0-twilight-night-16``),
        tag it, and save its id/name/url to ``wandb_run.json`` in the fold folder so that
        later evaluation can log into the same run. Resumed runs keep their name."""
        lg = self._wandb_logger()
        if lg is None or self.local_rank != 0:
            return
        run = lg.run
        prefix = f"fold{self.fold}-"
        auto = run.name or run.id
        if not (auto.startswith(prefix) or auto == f"fold{self.fold}"):  # keep older fixed names
            run.name = prefix + auto
        run.tags = tuple(sorted(set(run.tags or ()) | {f"fold{self.fold}", self.__class__.__name__}))
        run.config.update({"fold": self.fold, "trainer": self.__class__.__name__}, allow_val_change=True)
        info = {"id": run.id, "name": run.name, "project": run.project, "entity": run.entity,
                "url": getattr(run, "url", None)}
        with open(f"{self.output_folder}/wandb_run.json", "w") as f:
            json.dump(info, f, indent=2)
        self.print_to_log_file(f"W&B run: {run.name} ({info['url']})")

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
