"""IrisParseNet (Wang et al., IEEE TIFS 2020) in PyTorch, using the official Caffe weights.

Official code (Caffe, GPL-3.0): https://github.com/xiamenwcy/IrisParseNet
Preprocessing follows ``test_all_single_scale_*.py`` of the official repo:
BGR float image, reflect-pad bottom/right to 32k-31, subtract the ImageNet BGR mean.

Outputs (sigmoid maps, same size as the input image):
- ``mask``  : iris segmentation mask       (``Sigmoid_fuse_mask``)
- ``iris``  : iris inner/outer boundary    (``Sigmoid_fuse_iris``)
- ``pupil`` : pupil (center) map           (``Sigmoid_fuse_pupil``)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .caffe_net import CaffeNet

BGR_MEAN = np.array((104.00698793, 116.66876762, 122.67891434), dtype=np.float32)
OUTPUTS = {"mask": "Sigmoid_fuse_mask", "iris": "Sigmoid_fuse_iris", "pupil": "Sigmoid_fuse_pupil"}


def pad_to_32k_minus_31(img: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
    import cv2

    h, w = img.shape[:2]
    H = 32 * int(np.ceil((h + 31) / 32.0)) - 31
    W = 32 * int(np.ceil((w + 31) / 32.0)) - 31
    ph, pw = max(H - h, 0), max(W - w, 0)
    return cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REFLECT_101), (ph, pw)


def preprocess(img_bgr: np.ndarray) -> tuple[torch.Tensor, tuple[int, int]]:
    """uint8 BGR (or gray) image -> padded, mean-subtracted ``1x3xHxW`` tensor."""
    img = img_bgr.astype(np.float32)
    if img.ndim == 2:
        img = np.repeat(img[:, :, None], 3, axis=2)
    img, pads = pad_to_32k_minus_31(img)
    img = img - BGR_MEAN
    return torch.from_numpy(img.transpose(2, 0, 1).copy())[None], pads


class IrisParseNet(torch.nn.Module):
    def __init__(self, prototxt: str | Path, caffemodel: str | Path | None = None):
        super().__init__()
        self.net = CaffeNet(prototxt)
        if caffemodel is not None:
            self.net.load_caffemodel(caffemodel)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        blobs = self.net(x)
        return {k: blobs[v] for k, v in OUTPUTS.items()}

    @torch.no_grad()
    def predict(self, img_bgr: np.ndarray, device: str = "cpu") -> dict[str, np.ndarray]:
        """Run on one image; returns float maps in [0, 1] cropped to the original size."""
        x, (ph, pw) = preprocess(img_bgr)
        out = self(x.to(device))
        res = {}
        for k, v in out.items():
            m = v[0, 0].float().cpu().numpy()
            res[k] = m[: m.shape[0] - ph, : m.shape[1] - pw]
        return res
