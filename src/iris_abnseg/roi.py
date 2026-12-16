"""Build an iris ROI for the downstream abnormal-region model from IrisParseNet maps.

IrisParseNet's iris mask treats lesions as "not iris" (they become holes) and its pupil
map also fires on dark lesions, so neither can be used as the ROI directly. We only use
them to find the *geometry* and then rebuild the region with morphology:

1. limbus : opening (cut thin bridges to sclera blobs) -> largest component -> closing ->
            hole filling -> RANSAC circle on the outer-contour points that lie on the
            network's boundary map (eyelid chords are ignored, so the circle extends under
            the lids); hull ellipse as a fallback
2. pupil  : among pupil-map components inside the limbus, pick the darkest / most central
            one as a seed, then grow it on the *image* with an intensity threshold halfway
            between the seed and the iris. Grey lesions stay outside the pupil; irregular
            pupils keep their shape. Specular reflections are filled.
3. annulus: limbus minus pupil  (lesions are *inside*, which is what the downstream model needs)
4. eyelid (optional, conservative): border-connected non-iris regions in the upper/lower
            sectors that are brighter than the iris (skin). Off by default.

ROI     = annulus [- eyelid]       (full limbus circle, extends under the lids)
visible = annulus & convex hull of the visible iris region (eyelid-covered part removed)
open    = limbus minus the hull eyelid caps (pupil kept: everything inside the iris boundary
          that the eyelids do not cover)
open_fit = limbus minus the parabola eyelid caps (pupil kept)
iris_open = limbus minus the hull eyelid caps minus the fitted pupil ellipse: the analysis region
          used downstream (keeps 98.3 % of the lesion pixels; lesions attached to the pupil stay)
visible_fit = limbus - fitted pupil ellipse - areas beyond fitted eyelid parabolas:
            * pupil: RANSAC circle on the pupil contour, then an ellipse on its inliers, so dark
              lesions or reflections attached to the pupil (bulges) stay in the iris
            * eyelids: per column, the top (bottom) of the visible iris region when it lies
              clearly inside the limbus circle is an eyelid point; RANSAC parabola through them,
              so lesion notches at the lid are outliers and the curved lid replaces the hull chord
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class RoiParams:
    thr: float = 0.5               # threshold for the sigmoid maps
    open_px: int = 7               # opening radius to detach sclera / skin blobs
    close_px: int = 15             # closing radius for the iris region
    limbus_dilate_px: int = 3      # grow the limbus circle a little (boundary uncertainty)
    edge_thr: float = 0.3          # threshold for the boundary map when picking limbus points
    edge_near_px: int = 6          # boundary pixels must be this close to the outer contour
    ransac_iters: int = 500
    ransac_tol_px: float = 2.5
    min_arc_deg: float = 90        # need this much visible limbus arc, else fall back to the hull
    pupil_close_px: int = 3
    pupil_dilate_px: int = 1       # thin margin around the pupil kept out of the ROI
    remove_eyelid: bool = False
    eyelid_sector_deg: float = 60  # half-width of the upper/lower sectors (from vertical)
    eyelid_min_area: int = 300
    eyelid_brighter: float = 10    # mean intensity must exceed the iris median by this
    visible_sector_deg: float = 60 # parts of the limbus missing from the visible hull count as
                                   # eyelid only if their centroid is within this angle of vertical
    lid_inside_px: float = 4       # a column's region edge this far inside the limbus = eyelid point
    lid_span: float = 0.9          # use columns within this fraction of the limbus radius
    lid_min_frac: float = 0.25     # need eyelid points in this fraction of the columns
    lid_tol_px: float = 3.0        # RANSAC inlier distance for the eyelid parabola
    pupil_tol_px: float = 2.0      # RANSAC inlier distance for the pupil circle
    pupil_min_inliers: float = 0.3 # share of the pupil contour that must lie on the circle
    lid_brighter: float = 5        # eyelid point only if the strip between it and the limbus is
                                   # brighter than the iris median by this (skin); lesions are darker
    lid_max_slope: float = 0.35    # |dy/dx| of the parabola at the limbus centre
    lid_min_xspan: float = 0.8     # inliers must span this many limbus radii horizontally
    lid_max_extra: float = 0.03    # reject a parabola that removes more than this share of the
                                   # limbus from the hull-visible region (then the hull chord is used)


def _disk(r: int) -> np.ndarray:
    r = max(int(r), 1)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _fill_holes(b: np.ndarray) -> np.ndarray:
    b = b.astype(np.uint8)
    h, w = b.shape
    inv = b.copy()
    cv2.floodFill(inv, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 1)
    return (b | (1 - inv)).astype(bool)


def _largest(b: np.ndarray) -> np.ndarray:
    n, lab, st, _ = cv2.connectedComponentsWithStats(b.astype(np.uint8))
    if n <= 1:
        return np.zeros_like(b, bool)
    return lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))


def _fit_circle(pts: np.ndarray) -> tuple[float, float, float]:
    """Algebraic least-squares circle (Kasa)."""
    x, y = pts[:, 0].astype(float), pts[:, 1].astype(float)
    A = np.c_[2 * x, 2 * y, np.ones_like(x)]
    c, *_ = np.linalg.lstsq(A, x * x + y * y, rcond=None)
    cx, cy = c[0], c[1]
    return cx, cy, float(np.sqrt(max(c[2] + cx * cx + cy * cy, 0)))


def _ransac_circle(pts: np.ndarray, p: RoiParams, r_min: float, r_max: float, seed: int = 0):
    rng = np.random.default_rng(seed)
    best, best_in = None, None
    for _ in range(p.ransac_iters):
        cx, cy, r = _fit_circle(pts[rng.choice(len(pts), 3, replace=False)])
        if not (r_min <= r <= r_max):
            continue
        inl = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r) < p.ransac_tol_px
        if best_in is None or inl.sum() > best_in.sum():
            best, best_in = (cx, cy, r), inl
    if best is None:
        return None, None
    return _fit_circle(pts[best_in]), best_in


def _limbus(m: np.ndarray, pu: np.ndarray, p: RoiParams, edge: np.ndarray | None = None):
    """Limbus as a circle fitted only to the *visible* outer boundary.

    The visible iris region is cut by the eyelids; fitting its whole contour (or hull)
    shrinks the circle. We keep only contour points that the boundary map marks as an
    iris boundary and fit a circle with RANSAC, so eyelid chords are ignored and the
    circle is extrapolated under the lids. Falls back to the hull ellipse if the visible
    arc is too short or no boundary map is given."""
    region = (m | pu).astype(np.uint8)
    region = cv2.morphologyEx(region, cv2.MORPH_OPEN, _disk(p.open_px))
    region = _largest(region > 0).astype(np.uint8)
    region = cv2.morphologyEx(region, cv2.MORPH_CLOSE, _disk(p.close_px))
    region = _fill_holes(_largest(region > 0))
    cnts, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None, None
    cnt = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(cnt)
    if len(hull) < 5:
        return None, None
    # visible (not eyelid-covered) eye opening over the iris: convex hull of the region, so
    # lesion notches at the edge are filled while eyelid chords stay as the boundary
    visible = np.zeros(m.shape, np.uint8)
    cv2.fillConvexPoly(visible, hull, 1)
    ellipse = cv2.fitEllipse(hull)  # fallback
    method = "hull_ellipse"

    if edge is not None:
        on_edge = cv2.dilate((edge > p.edge_thr).astype(np.uint8), _disk(2)) > 0
        pts = cnt[:, 0, :]
        pts = pts[on_edge[pts[:, 1], pts[:, 0]]]
        if len(pts) >= 20:
            (ecx, ecy), (ew, eh), _ = ellipse
            r_ref = max(ew, eh) / 2
            (cx, cy, r), inl = _ransac_circle(pts, p, 0.6 * r_ref, 1.6 * r_ref)
            if inl is not None:
                ang = np.degrees(np.arctan2(pts[inl, 1] - cy, pts[inl, 0] - cx))
                hist = np.histogram(ang, bins=36, range=(-180, 180))[0] > 0
                if hist.sum() * 10 >= p.min_arc_deg:
                    ellipse = ((float(cx), float(cy)), (2 * r, 2 * r), 0.0)
                    method = "ransac_circle"

    limbus = np.zeros(m.shape, np.uint8)
    cv2.ellipse(limbus, ellipse, 1, -1)
    if p.limbus_dilate_px:
        limbus = cv2.dilate(limbus, _disk(p.limbus_dilate_px))
    return limbus > 0, (ellipse, method, visible > 0, region)


def _pupil(img: np.ndarray | None, pu: np.ndarray, limbus: np.ndarray, ellipse, p: RoiParams) -> np.ndarray:
    (cx, cy), (ew, eh), _ = ellipse
    n, lab, st, cen = cv2.connectedComponentsWithStats((pu & limbus).astype(np.uint8))
    if n <= 1:
        return np.zeros_like(pu, bool)
    r = max(min(ew, eh) / 2, 1)
    dist = np.hypot(cen[1:, 0] - cx, cen[1:, 1] - cy) / r
    area = st[1:, cv2.CC_STAT_AREA] / max(limbus.sum(), 1)
    # The pupil is the most *central* candidate. Darkness alone is not enough: iris holes
    # (e.g. iridectomy) are as dark as the pupil, so it is only a weak tie-breaker.
    score = dist + 1.0 * (area < 0.005)
    if img is not None:
        iris_med = float(np.median(img[limbus & ~pu]))
        dark = np.array([np.percentile(img[lab == k], 10) for k in range(1, n)], float)
        score = score + 0.3 * dark / max(iris_med, 1)
    k = 1 + int(np.argmin(score))
    seed = lab == k

    if img is not None:
        seed_dark = float(np.percentile(img[seed], 10))  # the map is wider than the pupil
        t = seed_dark + 0.5 * (iris_med - seed_dark)
        dark_mask = (img <= t) & limbus
        # include specular reflections inside the pupil: close + fill before connectivity
        dark_mask = cv2.morphologyEx(dark_mask.astype(np.uint8), cv2.MORPH_CLOSE, _disk(p.pupil_close_px)) > 0
        dark_mask = _fill_holes(dark_mask)
        n2, lab2 = cv2.connectedComponents(dark_mask.astype(np.uint8))
        ids = np.unique(lab2[seed & dark_mask])
        ids = ids[ids > 0]
        pupil_m = np.isin(lab2, ids) if ids.size else seed
        # never let the pupil grow far beyond the network's seed (dark lesions touching it)
        grow_limit = cv2.dilate(seed.astype(np.uint8), _disk(max(int(0.08 * r), 3))) > 0
        pupil_m &= grow_limit
        # cut thin dark structures attached to the pupil (radial lesions, lashes)
        r_open = max(int(0.04 * r), 2)
        opened = cv2.morphologyEx(pupil_m.astype(np.uint8), cv2.MORPH_OPEN, _disk(r_open)) > 0
        n3, lab3 = cv2.connectedComponents(opened.astype(np.uint8))
        near_seed = cv2.dilate(seed.astype(np.uint8), _disk(r_open)) > 0
        ids = np.unique(lab3[opened & near_seed])
        ids = ids[ids > 0]
        if ids.size:
            pupil_m = np.isin(lab3, ids)
    else:
        pupil_m = seed
    pupil_m = cv2.morphologyEx(pupil_m.astype(np.uint8), cv2.MORPH_CLOSE, _disk(p.pupil_close_px)) > 0
    pupil_m = _fill_holes(pupil_m)
    if p.pupil_dilate_px:
        pupil_m = cv2.dilate(pupil_m.astype(np.uint8), _disk(p.pupil_dilate_px)) > 0
    return pupil_m


def _eyelid(img, m, annulus, limbus, ellipse, p: RoiParams) -> np.ndarray:
    (cx, cy), _, _ = ellipse
    iris_closed = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, _disk(3)) > 0
    non_iris = annulus & ~iris_closed
    ring = limbus & ~(cv2.erode(limbus.astype(np.uint8), _disk(2)) > 0)
    n, lab, st, cen = cv2.connectedComponentsWithStats(non_iris.astype(np.uint8))
    iris_med = float(np.median(img[annulus & iris_closed])) if img is not None else None
    out = np.zeros_like(m, bool)
    touching = set(np.unique(lab[ring & non_iris]).tolist()) - {0}
    for k in touching:
        if st[k, cv2.CC_STAT_AREA] < p.eyelid_min_area:
            continue
        ang = np.degrees(np.arctan2(abs(cen[k, 0] - cx), abs(cen[k, 1] - cy)))  # 0 = straight up/down
        if ang > p.eyelid_sector_deg:
            continue
        if img is not None and np.mean(img[lab == k]) < iris_med + p.eyelid_brighter:
            continue  # darker than iris -> more likely a lesion than skin
        out |= lab == k
    return out


def _visible(limbus: np.ndarray, hull_mask: np.ndarray, ellipse, p: RoiParams) -> np.ndarray:
    """Limbus minus the eyelid caps. Pixels of the limbus outside the visible hull are
    treated as eyelid only when they lie in the upper/lower sector (eyelids never cover
    the iris from the side); lateral gaps are usually missed iris or lesions and are kept."""
    (cx, cy), _, _ = ellipse
    h, w = limbus.shape
    yy, xx = np.mgrid[0:h, 0:w]
    ang = np.degrees(np.arctan2(np.abs(xx - cx), np.abs(yy - cy)))  # 0 = straight up/down
    lid = limbus & ~hull_mask & (ang <= p.visible_sector_deg)
    # drop slivers left at the ends of the eyelid chord
    lid = cv2.morphologyEx(lid.astype(np.uint8), cv2.MORPH_OPEN, _disk(2)) > 0
    return limbus & ~lid


def _fit_pupil(pupil_m: np.ndarray, p: RoiParams, seed: int = 0):
    """Ellipse through the pupil contour, ignoring bulges (lesions / reflections attached to the
    pupil): RANSAC circle on the contour, then cv2.fitEllipse on its inliers. Returns
    (mask, ellipse) or (pupil_m, None) when the contour is not mostly round."""
    cnts, _ = cv2.findContours(pupil_m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return pupil_m, None
    pts = max(cnts, key=cv2.contourArea)[:, 0, :]
    if len(pts) < 20:
        return pupil_m, None
    r_eq = np.sqrt(pupil_m.sum() / np.pi)
    q = RoiParams(**{**p.__dict__, "ransac_tol_px": p.pupil_tol_px})
    circ, inl = _ransac_circle(pts, q, 0.6 * r_eq, 1.5 * r_eq, seed)
    if inl is None or inl.mean() < p.pupil_min_inliers:
        return pupil_m, None
    cx, cy, r = circ
    ell = ((float(cx), float(cy)), (2 * r, 2 * r), 0.0)
    if inl.sum() >= 20:
        e = cv2.fitEllipse(pts[inl].astype(np.float32))
        (ex, ey), (ew, eh), _ = e
        if 0.8 <= ew / max(eh, 1e-6) <= 1.25 and np.hypot(ex - cx, ey - cy) < 0.2 * r \
                and 0.85 * r <= (ew + eh) / 4 <= 1.15 * r:
            ell = e
    out = np.zeros(pupil_m.shape, np.uint8)
    cv2.ellipse(out, ell, 1, -1)
    if p.pupil_dilate_px:
        out = cv2.dilate(out, _disk(p.pupil_dilate_px))
    return out > 0, ell


def _ransac_parabola(x: np.ndarray, y: np.ndarray, tol: float, upper: bool, iters: int = 500, seed: int = 0):
    rng = np.random.default_rng(seed)
    best, best_n = None, 0
    for _ in range(iters):
        i = rng.choice(len(x), 3, replace=False)
        if len(np.unique(x[i])) < 3:
            continue
        c = np.polyfit(x[i], y[i], 2)
        if (upper and c[0] < -1e-3) or (not upper and c[0] > 1e-3):
            continue  # upper lid opens downward in image coordinates (centre highest), lower lid upward
        n = int((np.abs(np.polyval(c, x) - y) < tol).sum())
        if n > best_n:
            best, best_n = c, n
    if best is None:
        return None
    inl = np.abs(np.polyval(best, x) - y) < tol
    return np.polyfit(x[inl], y[inl], 2) if inl.sum() >= 3 else best


def _fit_lids(region: np.ndarray, ellipse, p: RoiParams, img: np.ndarray | None = None):
    """Eyelid parabolas from the visible iris region (see module docstring).
    Returns {"upper": coeffs or None, "lower": coeffs or None}."""
    iris_med = float(np.median(img[region])) if img is not None and region.any() else None
    (cx, cy), (ew, eh), _ = ellipse
    r = (ew + eh) / 4
    h, w = region.shape
    xs = np.arange(max(int(cx - p.lid_span * r), 0), min(int(cx + p.lid_span * r) + 1, w))
    out = {}
    for side in ("upper", "lower"):
        px, py = [], []
        for x in xs:
            col = np.flatnonzero(region[:, x])
            if not col.size:
                continue
            dy = np.sqrt(max(r * r - (x - cx) ** 2, 0))
            if side == "upper" and col[0] > cy - dy + p.lid_inside_px:
                y, strip = col[0], slice(max(int(cy - dy), 0), col[0])
            elif side == "lower" and col[-1] < cy + dy - p.lid_inside_px:
                y, strip = col[-1], slice(col[-1] + 1, min(int(cy + dy) + 1, h))
            else:
                continue
            if iris_med is not None and np.median(img[strip, x]) < iris_med + p.lid_brighter:
                continue  # darker than the iris above/below the edge: lesion or missed iris, not skin
            px.append(x); py.append(y)
        out[side] = None
        if len(px) >= max(p.lid_min_frac * len(xs), 10):
            c = _ransac_parabola(np.array(px, float), np.array(py, float), p.lid_tol_px, side == "upper")
            if c is None:
                continue
            inl = np.abs(np.polyval(c, np.array(px, float)) - np.array(py)) < p.lid_tol_px
            span = (np.max(np.array(px)[inl]) - np.min(np.array(px)[inl])) / r if inl.any() else 0
            slope = abs(2 * c[0] * cx + c[1])
            if span >= p.lid_min_xspan and slope <= p.lid_max_slope:
                out[side] = c
    return out


def _lid_mask(limbus, hull_lid, ellipse, lids, p: RoiParams) -> np.ndarray:
    """Eyelid cut per side: the parabola if it was found and does not remove much more than the
    hull chord does (guard against a wrong fit), else the hull chord of that side."""
    h, w = limbus.shape
    yy, xx = np.mgrid[0:h, 0:w]
    (cx, cy), _, _ = ellipse
    cut = np.zeros(limbus.shape, bool)
    area = max(limbus.sum(), 1)
    for side in ("upper", "lower"):
        half = yy < cy if side == "upper" else yy >= cy
        hull_side = hull_lid & half
        c = lids.get(side)
        if c is not None:
            par = (yy < np.polyval(c, xx)) if side == "upper" else (yy > np.polyval(c, xx))
            par &= limbus
            if (par & ~hull_side).sum() <= p.lid_max_extra * area:
                cut |= par
                continue
            lids[side] = None  # rejected
        cut |= hull_side
    return cut


def build_iris_roi(mask: np.ndarray, pupil: np.ndarray, image: np.ndarray | None = None,
                   params: RoiParams | None = None, edge: np.ndarray | None = None) -> dict:
    """``mask`` / ``pupil``: IrisParseNet maps in [0, 1] (or 0-255); ``image``: grayscale input
    (strongly recommended, used to separate the pupil from dark lesions).

    Returns bool masks ``roi``, ``annulus``, ``limbus``, ``pupil``, ``eyelid`` and ``ellipse``
    (OpenCV ``((cx, cy), (w, h), angle)``, or ``None`` if nothing usable was found)."""
    p = params or RoiParams()
    scale = 255.0 if max(float(mask.max()), float(pupil.max())) > 1.0 else 1.0
    m = mask / scale > p.thr
    pu = pupil / scale > p.thr
    img = None if image is None else (image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    empty = np.zeros_like(m, bool)

    ed = None if edge is None else edge / (255.0 if float(edge.max()) > 1.0 else 1.0)
    limbus, fit = _limbus(m, pu, p, ed)
    if limbus is None:
        return {"roi": empty, "annulus": empty, "visible": empty, "visible_fit": empty, "open": empty,
                "iris_open": empty,
                "open_fit": empty, "limbus": empty,
                "pupil": empty, "pupil_fit": empty, "eyelid": empty, "ellipse": None, "method": None,
                "lids": {}}
    ellipse, method, hull_mask, region = fit
    visible = _visible(limbus, hull_mask, ellipse, p)
    pupil_m = _pupil(img, pu, limbus, ellipse, p)
    annulus = limbus & ~pupil_m
    eyelid = _eyelid(img, m, annulus, limbus, ellipse, p) if p.remove_eyelid else empty
    pupil_fit, _ = _fit_pupil(pupil_m, p)
    lids = _fit_lids(region > 0, ellipse, p, img)
    hull_lid = limbus & ~visible  # eyelid caps removed by the hull method
    lid_fit = _lid_mask(limbus, hull_lid, ellipse, lids, p)
    visible_fit = limbus & ~pupil_fit & ~lid_fit
    return {"roi": annulus & ~eyelid, "annulus": annulus, "visible": annulus & visible,
            "visible_fit": visible_fit, "open": limbus & ~hull_lid, "open_fit": limbus & ~lid_fit,
            "iris_open": limbus & ~hull_lid & ~pupil_fit,
            "limbus": limbus, "pupil": pupil_m, "pupil_fit": pupil_fit,
            "eyelid": eyelid, "ellipse": ellipse, "method": method, "lids": lids}
