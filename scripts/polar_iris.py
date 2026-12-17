"""Unwrap the iris into a rectangle (Daugman rubber sheet) and compare its grey values with the GT.

For every case of the nnU-Net raw dataset (512 crops, limbus centred), the iris between the pupil
boundary and the limbus is resampled to ``--n-theta`` angles x ``--n-rho`` radial steps:
point(theta, rho) = (1 - rho) * pupil boundary + rho * limbus boundary, on the ray from the pupil
centre at angle theta (0 = right, counter-clockwise as seen on screen, i.e. upwards first).

Geometry, all in the crop space:
- limbus: circle at the crop centre with ``limbus_r`` of crop_params.csv (crop_iris.py);
- pupil: ellipse fitted to the pupil region = ``open_mask`` (limbus minus eyelid caps, pupil kept)
  minus ``iris_mask`` (the same minus the fitted pupil ellipse), using only its boundary points
  away from the eyelid cut (a pupil half under the lid would bias the fit otherwise).
Make both masks with scripts/add_iris_mask.py (``iris_open`` -> iris_mask, ``open`` -> open_mask).

Outputs per case (``<out>/polar.npz``): image, GT and valid (= inside iris_mask, i.e. not eyelid
and not pupil) in polar form, plus the fitted geometry (``geometry.csv``). Sheets (``--sheets``)
show the unwrapped lesion images with the GT outline: they show irises, keep them local.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from to_nnunet import safe_case  # noqa: E402


def limbus_radii(params: list[str]) -> dict[str, float]:
    r = {}
    for p in params:
        for row in csv.DictReader(open(p)):
            r[safe_case(row["stem"])] = float(row["limbus_r"]) * float(row["scale"])
    return r


def fit_pupil(open_m: np.ndarray, iris_m: np.ndarray, centre, r_limbus):
    """Ellipse ((cx, cy), (w, h), angle) of the pupil region open & ~iris near the centre, fitted on
    the boundary points that are not next to the eyelid cut. None if it cannot be fitted."""
    pupil = (open_m & ~iris_m).astype(np.uint8)
    n, cc, st, ce = cv2.connectedComponentsWithStats(pupil, connectivity=8)
    if n <= 1:
        return None
    d = [np.hypot(*(ce[i] - np.array(centre))) if st[i, 4] > 50 else 1e9 for i in range(1, n)]
    i = 1 + int(np.argmin(d))
    if d[i - 1] > 0.6 * r_limbus:
        return None
    reg = (cc == i).astype(np.uint8)
    cs, _ = cv2.findContours(reg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pts = max(cs, key=len)[:, 0]
    # keep boundary points that touch the iris (not the eyelid cap / outside of open_mask)
    outside = cv2.dilate((~open_m).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    keep = pts[~outside[pts[:, 1], pts[:, 0]]]
    if len(keep) < 20:
        keep = pts
    if len(keep) < 5:
        return None
    return cv2.fitEllipse(keep.astype(np.float32))


def ellipse_radius(ell, theta):
    """Distance from the ellipse centre to its boundary along direction theta (image coordinates)."""
    (_, _), (w, h), ang = ell
    a, b = w / 2, h / 2
    t = theta - np.radians(ang)
    return a * b / np.sqrt((b * np.cos(t)) ** 2 + (a * np.sin(t)) ** 2)


def unwrap_maps(pupil_ell, limbus_c, r_l, n_theta, n_rho):
    (pcx, pcy), _, _ = pupil_ell
    theta = 2 * np.pi * np.arange(n_theta) / n_theta
    ux, uy = np.cos(theta), -np.sin(theta)  # counter-clockwise on screen (y points down)
    rp = ellipse_radius(pupil_ell, np.arctan2(uy, ux))
    # ray from the pupil centre to the limbus circle: |p + t u - c| = r_l
    dx, dy = pcx - limbus_c[0], pcy - limbus_c[1]
    bq = dx * ux + dy * uy
    tl = -bq + np.sqrt(np.maximum(bq ** 2 - (dx ** 2 + dy ** 2 - r_l ** 2), 0))
    rho = (np.arange(n_rho) + 0.5) / n_rho
    r = (1 - rho)[:, None] * rp[None, :] + rho[:, None] * tl[None, :]
    mx = (pcx + r * ux[None, :]).astype(np.float32)
    my = (pcy + r * uy[None, :]).astype(np.float32)
    return mx, my  # rows = rho (pupil -> limbus), columns = theta


def _masked_box(a, v, w, h):
    """Mean of ``a`` over valid pixels in a box of w angle columns (circular) x h radial rows."""
    k = np.ones((h, 1), np.float32) / h
    num = cv2.filter2D(a * v, -1, k, borderType=cv2.BORDER_CONSTANT)
    den = cv2.filter2D(v, -1, k, borderType=cv2.BORDER_CONSTANT)
    num, den = np.pad(num, ((0, 0), (w, w)), mode="wrap"), np.pad(den, ((0, 0), (w, w)), mode="wrap")
    kw = np.ones((1, w), np.float32) / w
    num = cv2.filter2D(num, -1, kw, borderType=cv2.BORDER_CONSTANT)[:, w:-w]
    den = cv2.filter2D(den, -1, kw, borderType=cv2.BORDER_CONSTANT)[:, w:-w]
    return num / np.maximum(den, 1e-6), den


def valley_score(img: np.ndarray, valid: np.ndarray, widths=(8, 16, 32, 64, 128), rows: int = 5) -> np.ndarray:
    """How far each pixel of an unwrapped iris sinks below both sides of it, in ring MADs.

    For every flank width w (angle columns): the background is the mean of the valid pixels in the
    w-wide boxes just left and right of the pixel (``rows`` radial rows tall), taking the lower of
    the two flank means, so a step edge does not count; if one flank lies under the eyelid
    or pupil the other one is used alone. depth = (background - lightly smoothed pixel) / MAD of
    the pixel's ring; the score is the maximum over the widths (narrow dips and wide plateaus alike).
    """
    v = valid.astype(np.float32)
    a = img.astype(np.float32)
    sm = cv2.GaussianBlur(a * v, (0, 0), sigmaX=1.5, sigmaY=2) / np.maximum(
        cv2.GaussianBlur(v, (0, 0), sigmaX=1.5, sigmaY=2), 1e-6)
    vals = a[valid]
    m0 = np.median(vals)
    d0 = 1.4826 * np.median(np.abs(vals - m0))
    sig = np.full(a.shape[0], d0, np.float32)
    for r in range(a.shape[0]):
        x = a[r][valid[r]]
        if len(x) >= 50:
            sig[r] = max(1.4826 * np.median(np.abs(x - np.median(x))), 0.5 * d0)
    best = np.full(a.shape, -np.inf, np.float32)
    for w in widths:
        m, f = _masked_box(a, v, w, rows)
        left, fl, right, fr = np.roll(m, w, 1), np.roll(f, w, 1), np.roll(m, -w, 1), np.roll(f, -w, 1)
        ok_l, ok_r = fl > 0.3, fr > 0.3
        bg = np.where(ok_l & ok_r, np.minimum(left, right), np.where(ok_l, left, np.where(ok_r, right, np.nan)))
        s = np.nan_to_num((bg - sm) / sig[:, None], nan=-np.inf)
        best = np.maximum(best, s)
    best[~valid | np.isinf(best)] = 0
    return best


def polar_to_crop(polar: np.ndarray, pupil_ell, limbus_c, r_l, shape=(512, 512), interp=cv2.INTER_LINEAR):
    """Inverse of unwrap_maps: sample a (rho, theta) map back onto the crop grid (0 outside the band)."""
    (pcx, pcy), _, _ = pupil_ell
    nr, nt = polar.shape
    yy, xx = np.mgrid[:shape[0], :shape[1]].astype(np.float32)
    dx, dy = xx - pcx, yy - pcy
    phi = np.arctan2(dy, dx)
    ux, uy = np.cos(phi), np.sin(phi)
    rp = ellipse_radius(pupil_ell, phi)
    cx, cy = pcx - limbus_c[0], pcy - limbus_c[1]
    bq = cx * ux + cy * uy
    tl = -bq + np.sqrt(np.maximum(bq ** 2 - (cx ** 2 + cy ** 2 - r_l ** 2), 0))
    rho = (np.hypot(dx, dy) - rp) / np.maximum(tl - rp, 1e-3)
    mx = (np.mod(-phi, 2 * np.pi) / (2 * np.pi) * nt).astype(np.float32)
    my = (rho * nr - 0.5).astype(np.float32)
    wrapped = np.hstack([polar, polar[:, :1]]).astype(np.float32)
    return cv2.remap(wrapped, mx, my, interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="nnunet/raw/Dataset002_IrisTissueHealthy")
    ap.add_argument("--crop-params", nargs="+",
                    default=["outputs/crop512_tissue/crop_params.csv", "outputs/crop512_healthy/crop_params.csv"])
    ap.add_argument("--out", default="outputs/polar")
    ap.add_argument("--n-theta", type=int, default=720)
    ap.add_argument("--n-rho", type=int, default=96)
    ap.add_argument("--sheets", action="store_true", help="write contact sheets of the unwrapped lesion images")
    ap.add_argument("--export", action="store_true",
                    help="also write viewable PNGs: <out>/iris_only/ (crop with everything outside iris_mask set to 0) "
                         "and <out>/polar/ (unwrapped image); each with labels (0/255) and valid masks (0/255)")
    args = ap.parse_args()

    raw, out = Path(args.raw), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    r_lim = limbus_radii(args.crop_params)
    subjects = json.load(open(raw / "case_subjects.json"))
    store, geo, sheet = {}, [], []
    for lp in sorted((raw / "labelsTr").glob("*.png")):
        c = lp.stem
        img = cv2.imread(str(raw / "imagesTr" / f"{c}_0000.png"), cv2.IMREAD_GRAYSCALE)
        gt = cv2.imread(str(lp), cv2.IMREAD_GRAYSCALE) > 0
        iris_m = cv2.imread(str(raw / "iris_mask" / f"{c}.png"), cv2.IMREAD_GRAYSCALE) > 0
        open_m = cv2.imread(str(raw / "open_mask" / f"{c}.png"), cv2.IMREAD_GRAYSCALE) > 0
        centre = (img.shape[1] / 2, img.shape[0] / 2)
        ell = fit_pupil(open_m, iris_m, centre, r_lim[c])
        if ell is None:
            print(f"skip {c}: no pupil fit")
            continue
        mx, my = unwrap_maps(ell, centre, r_lim[c], args.n_theta, args.n_rho)
        pim = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderValue=0)
        pgt = cv2.remap(gt.astype(np.uint8), mx, my, cv2.INTER_NEAREST, borderValue=0) > 0
        pval = cv2.remap(iris_m.astype(np.uint8), mx, my, cv2.INTER_NEAREST, borderValue=0) > 0
        store[c] = (pim, pgt, pval)
        if args.export:
            for sub, files in (("iris_only", (np.where(iris_m, img, 0), gt, iris_m)), ("polar", (pim, pgt, pval))):
                for kind, a in zip(("images", "labels", "valid"), files):
                    (out / sub / kind).mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(out / sub / kind / f"{c}.png"), a if kind == "images" else a.astype(np.uint8) * 255)
        yy, xx = np.mgrid[:img.shape[0], :img.shape[1]]
        band = np.hypot(xx - centre[0], yy - centre[1]) <= r_lim[c]
        cv2.ellipse(u8 := band.astype(np.uint8), ell, 0, -1)
        band = u8 > 0
        (pcx, pcy), (w, h), ang = ell
        geo.append(dict(case=c, subject=subjects[c], pupil_cx=round(pcx, 1), pupil_cy=round(pcy, 1),
                        pupil_w=round(w, 1), pupil_h=round(h, 1), pupil_angle=round(ang, 1),
                        limbus_r=round(r_lim[c], 1), gt_px=int(gt.sum()), gt_in_band=int((gt & band).sum()),
                        gt_in_band_valid=int((gt & band & iris_m).sum())))
        if args.sheets and gt.any():
            rgb = cv2.cvtColor(pim, cv2.COLOR_GRAY2BGR)
            rgb[~pval] = (0.5 * rgb[~pval] + 0.5 * np.array([0, 80, 80])).astype(np.uint8)  # eyelid / pupil: shaded
            cs, _ = cv2.findContours(pgt.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(rgb, cs, -1, (0, 0, 255), 1)
            big = cv2.resize(rgb, (args.n_theta, args.n_rho * 2), interpolation=cv2.INTER_NEAREST)
            cv2.putText(big, c, (4, 14), 0, 0.45, (0, 255, 255), 1)
            sheet.append(big)
    np.savez_compressed(out / "polar.npz", **{f"{c}__{k}": v for c, t in store.items()
                                               for k, v in zip(("img", "gt", "valid"), t)})
    with open(out / "geometry.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(geo[0]))
        w.writeheader()
        w.writerows(geo)
    tot = sum(g["gt_px"] for g in geo)
    print(f"{len(store)} cases unwrapped -> {out}; GT px inside the pupil-limbus band "
          f"{sum(g['gt_in_band'] for g in geo)}/{tot}, of them not under an eyelid "
          f"{sum(g['gt_in_band_valid'] for g in geo)}/{tot}")
    for j in range(0, len(sheet), 8):
        part = sheet[j:j + 8]
        sep = np.full((4, args.n_theta, 3), 255, np.uint8)
        cv2.imwrite(str(out / f"sheet_lesion_{j // 8}.jpg"),
                    np.vstack([x for p in part for x in (p, sep)]), [cv2.IMWRITE_JPEG_QUALITY, 90])


if __name__ == "__main__":
    main()
