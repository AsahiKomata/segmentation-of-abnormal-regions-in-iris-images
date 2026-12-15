"""Run a Caffe network (prototxt + caffemodel) in PyTorch.

The graph is executed layer by layer exactly as written in the prototxt, so the
PyTorch model matches the original without hand-writing the architecture.

Supported layer types (enough for IrisParseNet / DeepLab / PSPNet-style nets):
Input, Convolution, BN (yjxiong/PSPNet fork), BatchNorm+Scale (BVLC), ReLU,
Pooling (MAX/AVE, Caffe ceil rounding, PSPNet ``bin_size``), Interp (PSPNet fork),
Concat, Eltwise, Sigmoid, Slice, Silence, Dropout.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..caffe_io import first, parse_prototxt, read_caffemodel


def _hw(param: dict, key: str, default: int) -> tuple[int, int]:
    """Read a Caffe spatial param that may be given as ``key`` or ``key_h``/``key_w``."""
    if key + "_h" in param or key + "_w" in param:
        return int(first(param, key + "_h", default)), int(first(param, key + "_w", default))
    v = param.get(key)
    if not v:
        return default, default
    if len(v) == 1:
        return int(v[0]), int(v[0])
    return int(v[0]), int(v[1])


class CaffeBN(nn.Module):
    """Inference-mode BN of the yjxiong/PSPNet Caffe fork.

    Blobs: scale, shift, running mean, running variance (each ``1xCx1x1``).
    y = scale * (x - mean) / sqrt(var + eps) + shift
    """

    def __init__(self, channels: int, eps: float):
        super().__init__()
        self.eps = eps
        self.register_buffer("scale", torch.ones(channels))
        self.register_buffer("shift", torch.zeros(channels))
        self.register_buffer("mean", torch.zeros(channels))
        self.register_buffer("var", torch.ones(channels))

    def forward(self, x):
        inv = self.scale / torch.sqrt(self.var + self.eps)
        return x * inv.view(1, -1, 1, 1) + (self.shift - self.mean * inv).view(1, -1, 1, 1)


def _caffe_pool_out(size: int, k: int, s: int, p: int) -> int:
    out = int(math.ceil((size + 2 * p - k) / s)) + 1
    if p > 0 and (out - 1) * s >= size + p:  # Caffe clips the last window
        out -= 1
    return out


def _interp(x: torch.Tensor, h: int, w: int) -> torch.Tensor:
    # PSPNet's caffe_cpu_interp2 uses (in-1)/(out-1) ratios == align_corners=True
    if (h, w) == tuple(x.shape[-2:]):
        return x
    return F.interpolate(x, size=(h, w), mode="bilinear", align_corners=True)


class CaffeNet(nn.Module):
    def __init__(self, prototxt: str | Path, bn_eps: float = 1e-5):
        super().__init__()
        net = parse_prototxt(prototxt)
        self.layers = [l for l in net.get("layer", []) if first(l, "type") != "Input"]
        self.inputs = [first(l, "top") for l in net.get("layer", []) if first(l, "type") == "Input"]
        self.inputs += net.get("input", [])
        self.mods = nn.ModuleDict()
        # infer channel counts while building
        channels: dict[str, int] = {}
        for name in self.inputs:
            channels[name] = 3
        for l in net.get("layer", []):
            if first(l, "type") == "Input":
                shape = first(first(l, "input_param"), "shape")
                channels[first(l, "top")] = int(shape["dim"][1])
        self.bn_eps = bn_eps
        for l in self.layers:
            t, name = first(l, "type"), first(l, "name")
            bottoms, tops = l.get("bottom", []), l.get("top", [])
            key = self._key(name)
            if t == "Convolution":
                p = first(l, "convolution_param")
                cin = channels[bottoms[0]]
                cout = int(first(p, "num_output"))
                kh, kw = _hw(p, "kernel_size", 1)
                sh, sw = _hw(p, "stride", 1)
                ph, pw = _hw(p, "pad", 0)
                dil = int(first(p, "dilation", 1))
                groups = int(first(p, "group", 1))
                bias = bool(first(p, "bias_term", True))
                self.mods[key] = nn.Conv2d(cin, cout, (kh, kw), (sh, sw), (ph, pw), dil, groups, bias)
                channels[tops[0]] = cout
            elif t == "BN":
                self.mods[key] = CaffeBN(channels[bottoms[0]], bn_eps)
                channels[tops[0]] = channels[bottoms[0]]
            elif t == "BatchNorm":
                p = first(l, "batch_norm_param", {})
                self.mods[key] = nn.BatchNorm2d(channels[bottoms[0]], eps=float(first(p, "eps", 1e-5)), affine=False)
                channels[tops[0]] = channels[bottoms[0]]
            elif t == "Scale":
                c = channels[bottoms[0]]
                self.mods[key] = _Affine(c, bool(first(first(l, "scale_param", {}), "bias_term", False)))
                channels[tops[0]] = c
            elif t == "Concat":
                axis = int(first(first(l, "concat_param", {}), "axis", 1))
                assert axis == 1, "only channel concat is supported"
                channels[tops[0]] = sum(channels[b] for b in bottoms)
            elif t == "Slice":
                p = first(l, "slice_param")
                pts = [int(v) for v in p.get("slice_point", [])]
                edges = [0, *pts, channels[bottoms[0]]]
                for top, a, b in zip(tops, edges[:-1], edges[1:]):
                    channels[top] = b - a
            elif t == "Silence":
                pass
            else:  # shape-preserving layers
                for top in tops:
                    channels[top] = channels[bottoms[0]]

    @staticmethod
    def _key(name: str) -> str:
        return name.replace("/", "__").replace(".", "_")

    # ------------------------------------------------------------------
    def load_caffemodel(self, path: str | Path, strict: bool = True) -> list[str]:
        """Copy weights from a ``.caffemodel``; returns names of layers that got weights."""
        blobs = read_caffemodel(path)
        loaded = []
        for l in self.layers:
            t, name = first(l, "type"), first(l, "name")
            key = self._key(name)
            if key not in self.mods:
                continue
            b = blobs.get(name)
            if b is None:
                if strict:
                    raise KeyError(f"no weights for layer {name}")
                continue
            m = self.mods[key]
            with torch.no_grad():
                if t == "Convolution":
                    m.weight.copy_(torch.from_numpy(b[0]).reshape(m.weight.shape))
                    if m.bias is not None:
                        m.bias.copy_(torch.from_numpy(b[1]).reshape(-1))
                elif t == "BN":
                    m.scale.copy_(torch.from_numpy(b[0]).reshape(-1))
                    m.shift.copy_(torch.from_numpy(b[1]).reshape(-1))
                    m.mean.copy_(torch.from_numpy(b[2]).reshape(-1))
                    m.var.copy_(torch.from_numpy(b[3]).reshape(-1))
                elif t == "BatchNorm":
                    factor = float(b[2].reshape(-1)[0]) if len(b) > 2 else 1.0
                    factor = 1.0 / factor if factor != 0 else 0.0
                    m.running_mean.copy_(torch.from_numpy(b[0]).reshape(-1) * factor)
                    m.running_var.copy_(torch.from_numpy(b[1]).reshape(-1) * factor)
                elif t == "Scale":
                    m.weight.copy_(torch.from_numpy(b[0]).reshape(-1))
                    if m.bias is not None and len(b) > 1:
                        m.bias.copy_(torch.from_numpy(b[1]).reshape(-1))
            loaded.append(name)
        return loaded

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        blobs: dict[str, torch.Tensor] = {self.inputs[0]: x}
        for l in self.layers:
            t, name = first(l, "type"), first(l, "name")
            bottoms, tops = l.get("bottom", []), l.get("top", [])
            ins = [blobs[b] for b in bottoms]
            key = self._key(name)
            if t in ("Convolution", "BN", "BatchNorm", "Scale"):
                out = [self.mods[key](ins[0])]
            elif t == "ReLU":
                slope = float(first(first(l, "relu_param", {}), "negative_slope", 0.0))
                out = [F.leaky_relu(ins[0], slope) if slope else F.relu(ins[0])]
            elif t == "Sigmoid":
                out = [torch.sigmoid(ins[0])]
            elif t == "Pooling":
                out = [self._pool(ins[0], first(l, "pooling_param", {}))]
            elif t == "Interp":
                out = [self._interp_layer(ins, first(l, "interp_param", {}))]
            elif t == "Concat":
                out = [torch.cat(ins, dim=1)]
            elif t == "Eltwise":
                op = first(first(l, "eltwise_param", {}), "operation", "SUM")
                if op == "PROD":
                    y = ins[0]
                    for z in ins[1:]:
                        y = y * z
                elif op == "MAX":
                    y = torch.stack(ins).amax(0)
                else:
                    coeffs = first(l, "eltwise_param", {}).get("coeff", [1.0] * len(ins))
                    y = sum(c * z for c, z in zip(coeffs, ins))
                out = [y]
            elif t == "Slice":
                p = first(l, "slice_param")
                pts = [int(v) for v in p.get("slice_point", [])]
                edges = [0, *pts, ins[0].shape[1]]
                out = [ins[0][:, a:b] for a, b in zip(edges[:-1], edges[1:])]
            elif t in ("Silence",):
                out = []
            elif t == "Dropout":
                out = [ins[0]]
            else:
                raise NotImplementedError(f"layer type {t} ({name})")
            for top, y in zip(tops, out):
                blobs[top] = y
        return blobs

    # ------------------------------------------------------------------
    @staticmethod
    def _pool(x: torch.Tensor, p: dict) -> torch.Tensor:
        mode = first(p, "pool", "MAX")
        if "bin_size" in p:  # PSPNet fork: adaptive pooling to bin_size x bin_size
            n = int(first(p, "bin_size"))
            return F.adaptive_avg_pool2d(x, n) if mode == "AVE" else F.adaptive_max_pool2d(x, n)
        if first(p, "global_pooling", False):
            return x.mean((2, 3), keepdim=True) if mode == "AVE" else x.amax((2, 3), keepdim=True)
        kh, kw = _hw(p, "kernel_size", 1)
        sh, sw = _hw(p, "stride", 1)
        ph, pw = _hw(p, "pad", 0)
        H, W = x.shape[-2:]
        oh, ow = _caffe_pool_out(H, kh, sh, ph), _caffe_pool_out(W, kw, sw, pw)
        # pad bottom/right so that floor-mode pooling yields Caffe's ceil-mode size
        need_h = max((oh - 1) * sh + kh - (H + 2 * ph), 0)
        need_w = max((ow - 1) * sw + kw - (W + 2 * pw), 0)
        if mode == "MAX":
            x = F.pad(x, (pw, pw + need_w, ph, ph + need_h), value=float("-inf"))
            return F.max_pool2d(x, (kh, kw), (sh, sw))
        # AVE: Caffe divides by the window clipped to (H + pad), not by k*k at the border
        ones = torch.ones(1, 1, H, W, dtype=x.dtype, device=x.device)
        xs = F.pad(x, (pw, pw + need_w, ph, ph + need_h))
        cnt = F.pad(F.pad(ones, (pw, pw, ph, ph), value=1.0), (0, need_w, 0, need_h))
        s = F.avg_pool2d(xs, (kh, kw), (sh, sw), divisor_override=1)
        c = F.avg_pool2d(cnt, (kh, kw), (sh, sw), divisor_override=1)
        return s / c

    @staticmethod
    def _interp_layer(ins: list[torch.Tensor], p: dict) -> torch.Tensor:
        x = ins[0]
        H, W = x.shape[-2:]
        if len(ins) > 1:  # match the spatial size of the second bottom
            h, w = ins[1].shape[-2:]
        elif "zoom_factor" in p:
            z = int(first(p, "zoom_factor"))
            h, w = H + (H - 1) * (z - 1), W + (W - 1) * (z - 1)
        elif "shrink_factor" in p:
            s = int(first(p, "shrink_factor"))
            h, w = (H - 1) // s + 1, (W - 1) // s + 1
        else:
            h, w = int(first(p, "height")), int(first(p, "width"))
        return _interp(x, int(h), int(w))


class _Affine(nn.Module):
    def __init__(self, c: int, bias: bool):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c))
        self.bias = nn.Parameter(torch.zeros(c)) if bias else None

    def forward(self, x):
        y = x * self.weight.view(1, -1, 1, 1)
        return y + self.bias.view(1, -1, 1, 1) if self.bias is not None else y
