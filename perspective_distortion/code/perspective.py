"""Perspective rectification methods for ECE 253 (Junpeng, Perspective Distortion).

Every method takes an RGB uint8 image and returns a dict:
    image     : RGB uint8 to feed to OCR (the input itself on fallback)
    executed  : True if a geometric warp was applied
    reason    : short code ('ok' or why it fell back)
    quad      : 4x2 float array (TL, TR, BR, BL) in input pixels, or None
    n_parts   : number of geometric primitives used (components / boxes)

Methods
- classical_initial : plate-corner detection (Canny -> contour -> 4-gon) + four-point crop
- classical_adapted : character-based (Otsu -> connected components -> top/bottom
                      line fit + stroke-axis side lines) + shared rectifier
- ai_initial        : PP-OCRv5_mobile_det, highest-score box -> four-point crop
- ai_adapted        : PP-OCRv5_mobile_det, all boxes -> top/bottom line fit + shared rectifier
- oracle            : inverse of the known synthetic homography (SVHN only)

The Adapted methods share `rectify_from_lines` so they differ only in the
geometric evidence (characters vs. detector boxes). Adapted parameters:
    stretch : horizontal scale applied to the rectified width (restores
              foreshortening; selected on dev data only)
    margin  : extra border (fraction of text height) kept around the text
"""
from __future__ import annotations

import cv2
import numpy as np

ADAPTED_DEFAULT = {"stretch": 1.0, "margin": 0.15}
# Classical Adapted variants. "r1" = method frozen for evaluation (dev round 1).
# "r2" = dev round 2 changes (kept for the ablation; did not improve dev accuracy).
CLASSICAL_VARIANTS = {
    "r1": {"area_min": 0.004, "h_min": 0.25, "h_range": (0.6, 1.5), "band": False, "affine_retry": False, "side_mult": 1.0},
    "r2": {"area_min": 0.003, "h_min": 0.15, "h_range": (0.5, 2.0), "band": True, "affine_retry": True, "side_mult": 2.0},
    # r1 component settings + fallback chain (perspective -> affine -> rotation only)
    "r1f": {"area_min": 0.004, "h_min": 0.25, "h_range": (0.6, 1.5), "band": False, "affine_retry": True,
            "side_mult": 1.0, "rot_retry": True},
    "r2f": {"area_min": 0.003, "h_min": 0.15, "h_range": (0.5, 2.0), "band": True, "affine_retry": True,
            "side_mult": 2.0, "rot_retry": True},
}
ANALYSIS_HEIGHT = 200          # classical analysis resolution (text image height)
MIN_QUAD_AREA_FRAC = 0.02      # of input image area
ANGLE_RANGE = (20.0, 160.0)    # interior angles of a valid quad (deg)


def _result(image, executed=False, reason="", quad=None, n_parts=0, info=None):
    return {"image": image, "executed": bool(executed), "reason": reason,
            "quad": None if quad is None else np.asarray(quad, float), "n_parts": int(n_parts),
            "info": info or {}}


# --------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------
def order_quad(pts) -> np.ndarray:
    """Order 4 points as TL, TR, BR, BL (by angle around the centroid)."""
    pts = np.asarray(pts, float).reshape(4, 2)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]                 # clockwise in image coords, starting near -180 deg
    start = np.argmin(pts.sum(axis=1))         # TL = min(x + y)
    return np.roll(pts, -start, axis=0)


def quad_is_valid(quad, shape, min_area_frac=MIN_QUAD_AREA_FRAC, angle_range=ANGLE_RANGE):
    h, w = shape[:2]
    q = np.asarray(quad, float)
    if not np.all(np.isfinite(q)):
        return False, "nonfinite"
    if not cv2.isContourConvex(q.astype(np.float32).reshape(-1, 1, 2)):
        return False, "nonconvex"
    if cv2.contourArea(q.astype(np.float32)) < min_area_frac * h * w:
        return False, "small_quad"
    pad = 0.5 * max(h, w)
    if (q[:, 0].min() < -pad or q[:, 1].min() < -pad
            or q[:, 0].max() > w + pad or q[:, 1].max() > h + pad):
        return False, "outside"
    for i in range(4):
        a, b, c = q[i - 1], q[i], q[(i + 1) % 4]
        v1, v2 = a - b, c - b
        cosang = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
        ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
        if not (angle_range[0] <= ang <= angle_range[1]):
            return False, "bad_angle"
    return True, "ok"


def four_point_transform(rgb, quad, return_H=False):
    """Classic four-point crop (output size from edge lengths)."""
    tl, tr, br, bl = order_quad(quad)
    w = int(round(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl))))
    h = int(round(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl))))
    w, h = max(w, 2), max(h, 2)
    dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    H = cv2.getPerspectiveTransform(np.float32([tl, tr, br, bl]), dst)
    out = cv2.warpPerspective(rgb, H, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return (out, H) if return_H else out


def _line_through(p, d):
    """Homogeneous line through point p with direction d."""
    p1 = np.array([p[0], p[1], 1.0])
    p2 = np.array([p[0] + d[0], p[1] + d[1], 1.0])
    return np.cross(p1, p2)


def _fit_line(points):
    """Total-least-squares line -> (point, unit direction)."""
    pts = np.asarray(points, np.float32).reshape(-1, 2)
    vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
    d = np.array([vx, vy], float)
    if d[0] < 0:
        d = -d
    return np.array([x0, y0], float), d / np.linalg.norm(d)


def _intersect(l1, l2):
    p = np.cross(l1, l2)
    if abs(p[2]) < 1e-9:
        return np.array([np.nan, np.nan])
    return p[:2] / p[2]


def _quad_homography(quad, stretch, margin, side_mult):
    tl, tr, br, bl = quad
    H_txt = 0.5 * (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr))
    W_txt = 0.5 * (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) * stretch
    m = margin * H_txt
    mx = side_mult * m
    dst = np.float32([[mx, m], [mx + W_txt, m], [mx + W_txt, m + H_txt], [mx, m + H_txt]])
    Hm = cv2.getPerspectiveTransform(np.asarray(quad, np.float32), dst)
    return Hm, int(round(W_txt + 2 * mx)), int(round(H_txt + 2 * m)), H_txt


def _warp_full(rgb, Hm, rect_area, max_ratio=6.0, max_side=6000):
    """Warp the WHOLE image with Hm; canvas = bounding box of the warped image.
    Returns None if the horizon crosses the image or the canvas explodes."""
    h, w = rgb.shape[:2]
    c = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    den = np.c_[c, np.ones(4)] @ Hm[2]
    if np.any(den <= 1e-6):
        return None
    wc = cv2.perspectiveTransform(c.reshape(-1, 1, 2), Hm).reshape(-1, 2)
    x0, y0 = wc.min(axis=0)
    cw = int(np.ceil(wc[:, 0].max() - x0)) + 1
    ch = int(np.ceil(wc[:, 1].max() - y0)) + 1
    if cw * ch > max_ratio * rect_area or max(cw, ch) > max_side or min(cw, ch) < 8:
        return None
    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], float)
    fill = tuple(int(v) for v in np.median(rgb.reshape(-1, 3), axis=0))
    return cv2.warpPerspective(rgb, T @ Hm, (cw, ch), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=fill), T @ Hm


def warp_quad(rgb, quad, stretch=1.0, margin=0.15, side_mult=1.0, out_mode="quad",
              aux_parts=None, auto_aspect=None, comp_margin=(0.2, 0.3)):
    """Map the text quad to an upright rectangle.

    stretch     : horizontal scale of the rectified text (fixed), or
    auto_aspect : if set and aux_parts (character point sets, input pixels) are given,
                  stretch = clip(auto_aspect / median(char width / height), 1, 2)
    out_mode    : 'quad'  = crop to the text rectangle (+margins)
                  'full'  = warp the whole image (no crop; nothing can be cut off)
                  'comps' = warp, then crop to the mapped digit components (aux_parts)
    Returns (out, info) with out=None on failure.
    """
    info = {}
    if auto_aspect and aux_parts:
        Hm0, _, _, H0 = _quad_homography(quad, 1.0, margin, side_mult)
        ratios = []
        for pts in aux_parts:
            q = cv2.perspectiveTransform(np.asarray(pts, np.float32).reshape(-1, 1, 2), Hm0).reshape(-1, 2)
            hh = np.ptp(q[:, 1])
            if hh > 0.3 * H0:
                ratios.append(np.ptp(q[:, 0]) / hh)
        if ratios:
            stretch = float(np.clip(auto_aspect / np.median(ratios), 1.0, 2.0))
    info["stretch_used"] = round(float(stretch), 3)
    Hm, out_w, out_h, H_txt = _quad_homography(quad, stretch, margin, side_mult)
    if out_w < 8 or out_h < 8 or out_w > 8000 or out_h > 8000:
        return None, {**info, "why": "bad_size"}
    if out_mode == "comps" and aux_parts:
        # rectify, then crop to the mapped digit components (+ margins): no background,
        # and no digit can be lost as long as it was detected as a component
        pts = np.vstack([np.asarray(p, np.float32) for p in aux_parts])
        q = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), Hm).reshape(-1, 2)
        x0, y0 = q.min(axis=0)
        x1, y1 = q.max(axis=0)
        th = max(y1 - y0, 1.0)
        mv, mh = comp_margin[0] * th, comp_margin[1] * th
        T = np.array([[1, 0, -(x0 - mh)], [0, 1, -(y0 - mv)], [0, 0, 1.0]])
        ow, oh = int(round(x1 - x0 + 2 * mh)), int(round(th + 2 * mv))
        if 8 <= ow <= 8000 and 8 <= oh <= 8000 and ow * oh <= 25e6:
            fill = tuple(int(v) for v in np.median(rgb.reshape(-1, 3), axis=0))
            out = cv2.warpPerspective(rgb, T @ Hm, (ow, oh), flags=cv2.INTER_CUBIC,
                                      borderMode=cv2.BORDER_CONSTANT, borderValue=fill)
            info["out_mode"] = "comps"
            info["H_est"] = (T @ Hm).tolist()
            return out, info
        info["out_mode"] = "comps->quad"
    if out_mode == "full":
        full = _warp_full(rgb, Hm, out_w * out_h)
        if full is not None:
            info["out_mode"] = "full"
            info["H_est"] = np.asarray(full[1]).tolist()
            return full[0], info
        Hm, out_w, out_h, _ = _quad_homography(quad, stretch, 0.5, 2.0)   # generous crop instead
        info["out_mode"] = "full->crop"
    out = cv2.warpPerspective(rgb, Hm, (out_w, out_h), flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REPLICATE)
    info["H_est"] = np.asarray(Hm).tolist()
    return out, info


def rectify_from_lines(rgb, top, bottom, left, right, stretch=1.0, margin=0.15, side_mult=1.0,
                       out_mode="quad", aux_parts=None, auto_aspect=None, comp_margin=(0.2, 0.3)):
    """Build the text quad from 4 homogeneous lines and rectify it (see warp_quad).
    Returns (out or None, quad, reason, info)."""
    tl, tr = _intersect(top, left), _intersect(top, right)
    bl, br = _intersect(bottom, left), _intersect(bottom, right)
    quad = np.array([tl, tr, br, bl])
    ok, why = quad_is_valid(quad, rgb.shape)
    if not ok:
        return None, quad, why, {}
    out, info = warp_quad(rgb, quad, stretch, margin, side_mult, out_mode, aux_parts, auto_aspect,
                          comp_margin)
    if out is None:
        return None, quad, info.get("why", "bad_size"), info
    return out, quad, "ok", info


# --------------------------------------------------------------------------
# Classical — Initial: plate corners
# --------------------------------------------------------------------------
def classical_initial(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return _result(rgb, reason="no_contour")
    found_quad = False
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:10]:
        approx = cv2.approxPolyDP(cnt, 0.02 * cv2.arcLength(cnt, True), True)
        if len(approx) != 4:
            continue
        found_quad = True
        quad = order_quad(approx.reshape(4, 2))
        ok, why = quad_is_valid(quad, rgb.shape, min_area_frac=0.2)
        if ok:
            out, H = four_point_transform(rgb, quad, return_H=True)
            return _result(out, True, "ok", quad, 1, {"H_est": np.asarray(H).tolist()})
    return _result(rgb, reason="invalid_quad" if found_quad else "no_quad")


# --------------------------------------------------------------------------
# Classical — Adapted: character-based
# --------------------------------------------------------------------------
def _components(binary, H, W, area_min=0.004, h_min=0.25, h_range=(0.6, 1.5)):
    """Return labels, stats, candidates (size/shape filters) and keep (height cluster)."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    cand = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < area_min * H * W or h < h_min * H:
            continue
        if (w > 0.9 * W and h > 0.9 * H) or w > 2.5 * h:
            continue
        if (x == 0 and x + w >= W) or (y == 0 and y + h >= H):
            continue
        cand.append(i)
    if not cand:
        return labels, stats, [], []
    hs = np.array([stats[i, 3] for i in cand], float)
    med = np.median(hs)
    keep = [i for i, h in zip(cand, hs) if h_range[0] * med <= h <= h_range[1] * med]
    return labels, stats, cand, keep


def _polarity_score(labels, keep, stats):
    if not keep:
        return -1.0
    hs = np.array([stats[i, 3] for i in keep], float)
    cv = hs.std() / (hs.mean() + 1e-9)
    return float(hs.sum() * (1.0 - min(cv, 1.0)))


def _major_axis(pts):
    """Unit direction of the major axis of a point set, pointing downwards."""
    c = pts - pts.mean(axis=0)
    cov = c.T @ c / max(len(c), 1)
    evals, evecs = np.linalg.eigh(cov)
    d = evecs[:, 1]
    elong = np.sqrt(evals[1] / max(evals[0], 1e-9))
    if d[1] < 0:
        d = -d
    return d, elong


def _signed_dist(line, pts):
    a, b, c = line
    return (pts @ np.array([a, b]) + c) / (np.hypot(a, b) + 1e-12)


def _text_lines(comps):
    """Baseline direction, top line, bottom line (homogeneous) from component pixels."""
    cents = np.array([c.mean(axis=0) for c in comps])
    if len(comps) >= 2:
        _, base = _fit_line(cents)
    else:
        ax, _ = _major_axis(comps[0])
        base = np.array([ax[1], -ax[0]])
        if base[0] < 0:
            base = -base
    normal = np.array([-base[1], base[0]])
    if normal[1] < 0:
        normal = -normal
    tops, bots = [], []
    for c in comps:
        u = c @ base
        mid = np.median(u)
        for half in (c[u <= mid], c[u >= mid]):
            if len(half) == 0:
                continue
            v = half @ normal
            tops.append(half[np.argmin(v)])
            bots.append(half[np.argmax(v)])
    p_top, d_top = _fit_line(tops)
    p_bot, d_bot = _fit_line(bots)
    return base, (p_top, d_top), (p_bot, d_bot)


def classical_adapted(rgb, stretch=1.0, margin=0.15, variant="r1", out_mode="quad", auto_aspect=None,
                      comp_margin=(0.2, 0.3)):
    """Character-based rectification.

    1. Otsu binarisation (both polarities, pick the more text-like set)
    2. connected components -> height cluster (0.5-2x median)
    3. fit top / bottom lines of the digit string
    4. re-include every candidate component lying inside the top-bottom band
       (keeps small far-away digits under strong keystone), refit
    5. side lines along the stroke axes of the outermost digits
    6. full homography; if the quad is invalid, retry with parallel top/bottom
       lines (affine: rotation + shear only) before falling back to the input
    Steps 4 and the affine retry are used only in variant "r2".
    out_mode / auto_aspect: see warp_quad (auto_aspect uses the digit components).
    """
    V = CLASSICAL_VARIANTS[variant]
    h0, w0 = rgb.shape[:2]
    s = ANALYSIS_HEIGHT / h0
    small = cv2.resize(rgb, (max(8, round(w0 * s)), ANALYSIS_HEIGHT),
                       interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), (5, 5), 0)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    H, W = bw.shape
    best = None
    for binary in (bw, 255 - bw):                       # try both polarities
        labels, stats, cand, keep = _components(binary, H, W, V["area_min"], V["h_min"], V["h_range"])
        sc = _polarity_score(labels, keep, stats)
        if best is None or sc > best[0]:
            best = (sc, labels, stats, cand, keep)
    _, labels, stats, cand, keep = best
    if not keep:
        return _result(rgb, reason="no_components")

    pix = {i: np.column_stack(np.nonzero(labels == i)[::-1]).astype(float) for i in cand}
    base, top, bot = _text_lines([pix[i] for i in keep])
    # band re-inclusion
    lt, lb = _line_through(*top), _line_through(*bot)
    added = False
    for i in (cand if V["band"] else []):
        if i in keep:
            continue
        c = pix[i].mean(axis=0)[None]
        dt, db = _signed_dist(lt, c)[0], _signed_dist(lb, c)[0]
        band = abs(_signed_dist(lt, c)[0] - _signed_dist(lb, c)[0])
        if dt * db < 0 and stats[i, 3] >= 0.4 * band:     # centroid strictly between the lines
            keep.append(i)
            added = True
    comps = [pix[i] for i in keep]
    if added:
        base, top, bot = _text_lines(comps)

    cents = np.array([c.mean(axis=0) for c in comps])
    axes = [_major_axis(c) for c in comps]
    normal = np.array([-base[1], base[0]])
    normal = normal if normal[1] >= 0 else -normal
    order = np.argsort(cents @ base)
    good = [a for a, e in axes if e > 1.5]
    vmed = np.median(np.array(good), axis=0) if good else normal
    vmed = vmed / np.linalg.norm(vmed)
    v_left = axes[order[0]][0] if axes[order[0]][1] > 1.5 else vmed
    v_right = axes[order[-1]][0] if axes[order[-1]][1] > 1.5 else vmed
    allpts = np.vstack(comps)
    u_all = allpts @ base
    p_left, p_right = allpts[np.argmin(u_all)], allpts[np.argmax(u_all)]

    S = np.diag([s, s, 1.0])                             # p_small = S p_in  ->  l_in = S^T l_small
    aux = [c[:: max(1, len(c) // 400)] / s for c in comps] if (auto_aspect or out_mode == "comps") else None
    sides = [S.T @ _line_through(p_left, v_left), S.T @ _line_through(p_right, v_right)]
    # attempt 1: full perspective; attempt 2: parallel top/bottom (affine)
    d_mean = top[1] + bot[1]
    d_mean /= np.linalg.norm(d_mean)
    attempts = [("ok", top[1], bot[1])] + ([("ok_affine", d_mean, d_mean)] if V["affine_retry"] else [])
    if V.get("rot_retry"):
        # last resort: parallel top/bottom lines AND side lines perpendicular to them (rotation only)
        perp = np.array([-d_mean[1], d_mean[0]])
        perp = perp if perp[1] >= 0 else -perp
        sides_rot = [S.T @ _line_through(p_left, perp), S.T @ _line_through(p_right, perp)]
    why = "invalid"
    quad = None
    if V.get("rot_retry"):
        # parallel top/bottom + both sides along the median stroke axis (rotation + shear)
        sides_shear = [S.T @ _line_through(p_left, vmed), S.T @ _line_through(p_right, vmed)]
        attempts.append(("ok_shear", d_mean, d_mean))
        attempts.append(("ok_rot", d_mean, d_mean))
    for tag, dt_, db_ in attempts:
        sd = sides_rot if tag == "ok_rot" else (sides_shear if tag == "ok_shear" else sides)
        lines = [S.T @ _line_through(top[0], dt_), S.T @ _line_through(bot[0], db_)] + sd
        out, quad, why, info = rectify_from_lines(rgb, lines[0], lines[1], lines[2], lines[3],
                                                  stretch=stretch, margin=margin, side_mult=V["side_mult"],
                                                  out_mode=out_mode, aux_parts=aux, auto_aspect=auto_aspect,
                                                  comp_margin=comp_margin)
        if out is not None:
            return _result(out, True, tag, quad, len(comps), info)
    return _result(rgb, reason=why, quad=quad, n_parts=len(comps))


# --------------------------------------------------------------------------
# Classical — model-based (r3): estimate the 3-D orientation of the number plane
# --------------------------------------------------------------------------
def _rot(yaw, pitch, roll):
    y, p, r = np.deg2rad([yaw, pitch, roll])
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    Rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    return Ry @ Rx @ Rz


def plane_homography(yaw, pitch, roll, dist, w, h):
    """Pinhole view of a planar sign rotated about its centre.
    Maps frontal plane pixels (u, v) -> image pixels; identity when all angles are 0.
    dist = camera distance (= focal length) in units of max(w, h)."""
    f = d = dist * max(w, h)
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    R = _rot(yaw, pitch, roll)
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    M = K @ np.c_[R[:, 0], R[:, 1], [0, 0, d]]
    T = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1.0]])
    return M @ T


def _extract_components(rgb, V):
    """Digit components (input pixel coords) using the classical_adapted pipeline."""
    h0, w0 = rgb.shape[:2]
    s = ANALYSIS_HEIGHT / h0
    small = cv2.resize(rgb, (max(8, round(w0 * s)), ANALYSIS_HEIGHT),
                       interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), (5, 5), 0)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    H, W = bw.shape
    best = None
    for binary in (bw, 255 - bw):
        labels, stats, cand, keep = _components(binary, H, W, V["area_min"], V["h_min"], V["h_range"])
        sc = _polarity_score(labels, keep, stats)
        if best is None or sc > best[0]:
            best = (sc, labels, stats, cand, keep)
    _, labels, stats, cand, keep = best
    if not keep:
        return None
    pix = {i: np.column_stack(np.nonzero(labels == i)[::-1]).astype(float) for i in cand}
    _, top, bot = _text_lines([pix[i] for i in keep])
    lt, lb = _line_through(*top), _line_through(*bot)
    for i in cand:
        if i in keep:
            continue
        c = pix[i].mean(axis=0)[None]
        dt, db = _signed_dist(lt, c)[0], _signed_dist(lb, c)[0]
        if dt * db < 0 and stats[i, 3] >= 0.4 * abs(dt - db):
            keep.append(i)
    return [pix[i] / s for i in keep]


def _profile_points(comps, base):
    """Top / bottom extreme points (left and right half of each component) and
    stroke-axis segments of elongated components."""
    normal = np.array([-base[1], base[0]])
    normal = normal if normal[1] >= 0 else -normal
    tops, bots, axes = [], [], []
    for c in comps:
        u = c @ base
        mid = np.median(u)
        for half in (c[u <= mid], c[u >= mid]):
            if len(half):
                v = half @ normal
                tops.append(half[np.argmin(v)])
                bots.append(half[np.argmax(v)])
        a, e = _major_axis(c)
        if e > 2.0:
            m = c.mean(axis=0)
            L = 0.4 * np.ptp(c @ a)
            axes.append((m - L * a, m + L * a))
    return np.array(tops), np.array(bots), axes


def fit_plane_orientation(comps, w, h, dist_bounds=(0.7, 8.0)):
    """Robustly fit (yaw, pitch, roll, dist) so that, after rectification, digit tops
    lie on one horizontal line, bottoms on another, and stroke axes are parallel.
    Returns (params, cost, identity_cost)."""
    from scipy.optimize import least_squares
    cents = np.array([c.mean(axis=0) for c in comps])
    if len(comps) >= 2:
        _, base = _fit_line(cents)
    else:
        ax, _ = _major_axis(comps[0])
        base = np.array([ax[1], -ax[0]])
        base = base if base[0] >= 0 else -base
    tops, bots, axes = _profile_points(comps, base)
    ends = np.array([p for seg in axes for p in seg]) if axes else np.zeros((0, 2))

    def res(theta):
        yaw, pitch, roll, logd = theta
        Hi = np.linalg.inv(plane_homography(yaw, pitch, roll, np.exp(logd), w, h))
        T = cv2.perspectiveTransform(tops.reshape(-1, 1, 2).astype(np.float64), Hi).reshape(-1, 2)
        B = cv2.perspectiveTransform(bots.reshape(-1, 1, 2).astype(np.float64), Hi).reshape(-1, 2)
        band = B[:, 1].mean() - T[:, 1].mean()
        if not np.isfinite(band) or band <= 1e-6:
            return np.full(len(tops) + len(bots) + len(axes) + 4, 10.0)
        r = [(T[:, 1] - T[:, 1].mean()) / band, (B[:, 1] - B[:, 1].mean()) / band]
        if len(axes):
            E = cv2.perspectiveTransform(ends.reshape(-1, 1, 2).astype(np.float64), Hi).reshape(-1, 2, 2)
            d = E[:, 1] - E[:, 0]
            ang = np.arctan2(d[:, 0], d[:, 1])           # 0 = vertical stroke
            r.append(0.5 * (ang - np.median(ang)))
        r.append(0.02 * np.array([yaw / 30, pitch / 10, roll / 20, logd - np.log(2.0)]))  # weak prior
        return np.concatenate(r)

    lo = [-75, -25, -35, np.log(dist_bounds[0])]
    hi = [75, 25, 35, np.log(dist_bounds[1])]
    best = None
    for y0 in (-50, -25, 0, 25, 50):
        x0 = [y0, 0.0, 0.0, np.log(2.0)]
        try:
            sol = least_squares(res, x0, bounds=(lo, hi), loss="soft_l1", f_scale=0.05, max_nfev=200)
        except Exception:
            continue
        if best is None or sol.cost < best.cost:
            best = sol
    ident = 0.5 * np.sum(_soft_l1(res([0, 0, 0, np.log(2.0)]), 0.05))
    if best is None:
        return None, np.inf, ident
    return best.x, best.cost, ident


def _soft_l1(r, f_scale):
    z = (r / f_scale) ** 2
    return f_scale ** 2 * 2 * (np.sqrt(1 + z) - 1)


def classical_model(rgb, out_mode="full", min_gain=0.2, margin=0.15):
    """Model-based classical rectification (variant r3).

    Instead of 8 free homography parameters from 4 noisy lines, estimate the
    physical 3-D orientation (yaw, pitch, roll) and viewing distance of the
    number plane with a robust least-squares fit to the digit tops/bottoms and
    stroke axes. The inverse plane homography also restores the horizontal
    foreshortening (no stretch parameter needed). If the fit does not reduce the
    alignment cost by at least `min_gain` (relative to no correction), the input
    is returned unchanged ("do no harm").
    """
    comps = _extract_components(rgb, CLASSICAL_VARIANTS["r2"])
    if not comps:
        return _result(rgb, reason="no_components")
    h, w = rgb.shape[:2]
    theta, cost, ident = fit_plane_orientation(comps, w, h)
    if theta is None:
        return _result(rgb, reason="fit_failed", n_parts=len(comps))
    info = {"yaw": round(float(theta[0]), 1), "pitch": round(float(theta[1]), 1),
            "roll": round(float(theta[2]), 1), "dist": round(float(np.exp(theta[3])), 2),
            "cost": float(cost), "cost_identity": float(ident)}
    if not (cost <= (1 - min_gain) * ident):
        return _result(rgb, reason="no_gain", n_parts=len(comps), info=info)
    Hi = np.linalg.inv(plane_homography(*theta[:3], np.exp(theta[3]), w, h))
    if out_mode == "full":
        full = _warp_full(rgb, Hi, w * h, max_ratio=4.0)
        if full is None:
            return _result(rgb, reason="bad_canvas", n_parts=len(comps), info=info)
        info["H_est"] = np.asarray(full[1]).tolist()
        return _result(full[0], True, "ok", None, len(comps), info)
    # 'quad': crop the rectified text region (bounding box of the mapped components + margin)
    pts = np.vstack(comps)
    q = cv2.perspectiveTransform(pts[:: max(1, len(pts) // 3000)].reshape(-1, 1, 2), Hi).reshape(-1, 2)
    x0, y0 = q.min(axis=0)
    x1, y1 = q.max(axis=0)
    th = y1 - y0
    m = margin * th
    T = np.array([[1, 0, -(x0 - 2 * m)], [0, 1, -(y0 - m)], [0, 0, 1.0]])
    ow, oh = int(round(x1 - x0 + 4 * m)), int(round(th + 2 * m))
    if ow < 8 or oh < 8 or ow > 8000 or oh > 8000:
        return _result(rgb, reason="bad_size", n_parts=len(comps), info=info)
    out = cv2.warpPerspective(rgb, T @ Hi, (ow, oh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    info["H_est"] = (T @ Hi).tolist()
    return _result(out, True, "ok", None, len(comps), info)


# --------------------------------------------------------------------------
# AI — PP-OCRv5_mobile_det
# --------------------------------------------------------------------------
def _find_obj_with(obj, attr, depth=5, seen=None):
    """Depth-first search for an object that has attribute `attr`."""
    seen = set() if seen is None else seen
    if depth < 0 or id(obj) in seen or isinstance(obj, (str, bytes, int, float, np.ndarray)):
        return None
    seen.add(id(obj))
    if hasattr(type(obj), "__mro__") and attr in getattr(obj, "__dict__", {}):
        return obj
    children = list(getattr(obj, "__dict__", {}).values())
    if isinstance(obj, dict):
        children = list(obj.values())
    elif isinstance(obj, (list, tuple)):
        children = list(obj)
    for v in children:
        r = _find_obj_with(v, attr, depth - 1, seen)
        if r is not None:
            return r
    return None


class Detector:
    """Thin wrapper around PaddleOCR TextDetection (detection only).

    mode='quad' : default DB post-processing (rotated rectangles, 4 points)
    mode='poly' : DB post-processing with box_type='poly' (contour polygon of the
                  text region; keeps the trapezoid shape caused by perspective)
    """

    def __init__(self, model_name="PP-OCRv5_mobile_det", device="cpu", mode="quad"):
        from paddleocr import TextDetection
        self.model_name, self.mode = model_name, mode
        self.model = TextDetection(model_name=model_name, device=device)
        if mode == "poly":
            holder = _find_obj_with(self.model, "post_op")
            if holder is None or not hasattr(holder.post_op, "box_type"):
                raise RuntimeError("Could not locate the DB post-processor to switch to box_type='poly'")
            holder.post_op.box_type = "poly"

    def __call__(self, rgb, min_height=None, long_side=None, pad=0.0, text_height=None,
                 box_thresh=None, unclip_ratio=None):
        """Return (polys [N,4,2] in input pixels, scores [N]).

        text_height: rescale so that the image height == text_height (takes priority)
        min_height : upscale so that height >= min_height
        long_side  : rescale so that max(h, w) == long_side (up or down)
        pad        : add a border of pad * (h, w) filled with the median colour,
                     so text that fills the whole frame gets context
        """
        h, w = rgb.shape[:2]
        s = 1.0
        if text_height:                       # crop height ~ text height for our crops
            s = text_height / h
        elif long_side:
            s = long_side / max(h, w)
        elif min_height and h < min_height:
            s = min_height / h
        img = rgb if s == 1.0 else cv2.resize(rgb, (max(1, round(w * s)), max(1, round(h * s))),
                                              interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        px = py = 0
        if pad:
            py, px = int(round(pad * img.shape[0])), int(round(pad * img.shape[1]))
            fill = tuple(int(v) for v in np.median(img.reshape(-1, 3), axis=0))
            img = cv2.copyMakeBorder(img, py, py, px, px, cv2.BORDER_CONSTANT, value=fill)
        kw = {k: v for k, v in (("box_thresh", box_thresh), ("unclip_ratio", unclip_ratio)) if v is not None}
        res = self.model.predict(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), batch_size=1, **kw)[0]
        try:
            polys, scores = res["dt_polys"], res["dt_scores"]
        except Exception:
            j = res.json["res"]
            polys, scores = j["dt_polys"], j["dt_scores"]
        scores = np.asarray(scores, float).reshape(-1)
        if self.mode == "poly":
            return [(np.asarray(p, float).reshape(-1, 2) - np.array([px, py])) / s for p in polys], scores
        polys = (np.asarray(polys, float).reshape(-1, 4, 2) - np.array([px, py])) / s
        return polys, scores


def ai_initial(rgb, detector):
    polys, scores = detector(rgb)
    if len(polys) == 0:
        return _result(rgb, reason="no_detection")
    quad = order_quad(polys[int(np.argmax(scores))])
    ok, why = quad_is_valid(quad, rgb.shape, min_area_frac=0.0)
    if not ok:
        return _result(rgb, reason=why, quad=quad, n_parts=len(polys))
    out, H = four_point_transform(rgb, quad, return_H=True)
    return _result(out, True, "ok", quad, len(polys), {"H_est": np.asarray(H).tolist()})


DET_SCALES = (48, 64, 96)       # target image (~text) heights for the detector


def _clip_box(p, shape):
    """Intersect a (possibly oversized) box with the image and return its min-area rectangle."""
    h, w = shape[:2]
    rect = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    area, inter = cv2.intersectConvexConvex(order_quad(p).astype(np.float32), rect)
    if inter is None or area <= 0:
        return None
    return order_quad(cv2.boxPoints(cv2.minAreaRect(inter.reshape(-1, 2))))


def _box_ok(p, sc, h0, min_score):
    return sc >= min_score and (np.linalg.norm(p[3] - p[0]) + np.linalg.norm(p[2] - p[1])) / 2 >= 0.2 * h0


def _coverage(polys, shape):
    """Fraction of the image covered by the union of boxes (clipped)."""
    h, w = shape[:2]
    f = 200.0 / max(h, w)
    m = np.zeros((max(1, round(h * f)), max(1, round(w * f))), np.uint8)
    for p in polys:
        cv2.fillPoly(m, [np.round(p * f).astype(np.int32)], 1)
    return float(m.mean())


def detect_multiscale(rgb, detector, scales=DET_SCALES, pad=1.0, min_score=0.5, box_thresh=None,
                      unclip_ratio=None, clip=False):
    """Run the detector at several text scales (with median-colour padding) and keep
    the scale whose valid boxes cover the largest part of the image."""
    h0 = rgb.shape[0]
    best = ([], -1.0, None)
    n_raw = 0
    for th in scales:
        polys, scores = detector(rgb, text_height=th, pad=pad, box_thresh=box_thresh,
                                 unclip_ratio=unclip_ratio)
        n_raw += len(polys)
        sel = [(_clip_box(p, rgb.shape) if clip else order_quad(p))
               for p, sc in zip(polys, scores) if _box_ok(p, sc, h0, min_score)]
        sel = [q for q in sel if q is not None]
        cov = _coverage(sel, rgb.shape) if sel else 0.0
        if cov > best[1]:
            best = (sel, cov, th)
    return best[0], best[2], n_raw


def ai_adapted(rgb, detector, stretch=1.0, margin=0.15, min_score=0.5, scales=DET_SCALES,
               det_pad=1.0, box_thresh=None, unclip_ratio=None, clip=False, side_mult=1.0,
               out_mode="quad"):
    """Multi-scale detection with padding (our crops: large text filling the frame), then
    all boxes -> shared top/bottom lines (keystone visible only across several boxes)."""
    sel, _, n_raw = detect_multiscale(rgb, detector, scales, det_pad, min_score, box_thresh, unclip_ratio, clip)
    if not sel:
        return _result(rgb, reason="no_detection" if n_raw == 0 else "filtered_out", n_parts=0)
    tops = np.vstack([[q[0], q[1]] for q in sel])
    bots = np.vstack([[q[3], q[2]] for q in sel])
    p_top, d_top = _fit_line(tops)
    p_bot, d_bot = _fit_line(bots)
    base = d_top + d_bot
    base /= np.linalg.norm(base)
    # side direction: mean of all box side edges (more stable than one box)
    sides = []
    for q in sel:
        for a, b in ((q[0], q[3]), (q[1], q[2])):
            v = (b - a) / (np.linalg.norm(b - a) + 1e-9)
            sides.append(v if v[1] >= 0 else -v)
    vside = np.mean(sides, axis=0)
    vside /= np.linalg.norm(vside)
    corners = np.vstack(sel)
    u = corners @ base
    left = _line_through(corners[np.argmin(u)], vside)
    right = _line_through(corners[np.argmax(u)], vside)
    out, quad, why, info = rectify_from_lines(rgb, _line_through(p_top, d_top), _line_through(p_bot, d_bot),
                                              left, right, stretch=stretch, margin=margin, side_mult=side_mult,
                                              out_mode=out_mode)
    if out is None:
        return _result(rgb, reason=why, quad=quad, n_parts=len(sel))
    return _result(out, True, "ok", quad, len(sel), info)


def _hull_quad(points):
    """Quadrilateral approximating the convex hull of a point set (keeps keystone)."""
    hull = cv2.convexHull(np.asarray(points, np.float32).reshape(-1, 1, 2))
    peri = cv2.arcLength(hull, True)
    for eps in np.linspace(0.01, 0.12, 23):
        ap = cv2.approxPolyDP(hull, eps * peri, True)
        if len(ap) == 4:
            return order_quad(ap.reshape(4, 2)), "ok"
        if len(ap) < 4:
            break
    return order_quad(cv2.boxPoints(cv2.minAreaRect(hull))), "ok_rect"


def ai_poly(rgb, detector_poly, stretch=1.0, margin=0.15, side_mult=1.0, out_mode="quad",
            scales=DET_SCALES, det_pad=1.0, unclip_ratio=None, min_score=0.5, comp_margin=(0.05, 0.05)):
    """PP-OCRv5 text-region polygons (box_type='poly'), multi-scale with padding;
    the convex hull of all valid polygons -> 4-gon -> rectification."""
    h0, w0 = rgb.shape[:2]
    best, n_raw = ([], -1.0), 0
    for th in scales:
        polys, scores = detector_poly(rgb, text_height=th, pad=det_pad, unclip_ratio=unclip_ratio)
        n_raw += len(polys)
        sel = []
        for p, sc in zip(polys, scores):
            if sc < min_score or len(p) < 3:
                continue
            p = np.clip(p, [0, 0], [w0 - 1, h0 - 1])
            if cv2.minAreaRect(p.astype(np.float32))[1][1] < 0.2 * h0 and \
               cv2.minAreaRect(p.astype(np.float32))[1][0] < 0.2 * h0:
                continue
            sel.append(p)
        if sel:
            m = np.zeros((max(1, round(h0 * 200 / max(h0, w0))), max(1, round(w0 * 200 / max(h0, w0)))), np.uint8)
            f = 200.0 / max(h0, w0)
            for p in sel:
                cv2.fillPoly(m, [np.round(p * f).astype(np.int32)], 1)
            cov = float(m.mean())
            if cov > best[1]:
                best = (sel, cov)
    sel = best[0]
    if not sel:
        return _result(rgb, reason="no_detection" if n_raw == 0 else "filtered_out")
    quad, tag = _hull_quad(np.vstack(sel))
    ok, why = quad_is_valid(quad, rgb.shape)
    if not ok:
        return _result(rgb, reason=why, quad=quad, n_parts=len(sel))
    out, info = warp_quad(rgb, quad, stretch, margin, side_mult, out_mode,
                          aux_parts=sel if out_mode == "comps" else None, comp_margin=comp_margin)
    if out is None:
        return _result(rgb, reason=info.get("why", "bad_size"), quad=quad, n_parts=len(sel))
    return _result(out, True, tag, quad, len(sel), info)


class Unwarper:
    """PaddleOCR TextImageUnwarping (UVDoc): learned dense geometric rectification."""

    def __init__(self, model_name="UVDoc", device="cpu"):
        from paddleocr import TextImageUnwarping
        self.model = TextImageUnwarping(model_name=model_name, device=device)

    def __call__(self, rgb, long_side=1024):
        h, w = rgb.shape[:2]
        s = min(1.0, long_side / max(h, w))
        img = rgb if s == 1.0 else cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        res = self.model.predict(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), batch_size=1)[0]
        try:
            out = res["doctr_img"]
        except Exception:
            out = res.json["res"]["doctr_img"]
        out = np.clip(np.asarray(out, np.float32), 0, 255).astype(np.uint8)
        # channel order is not documented: keep the order whose channel means match the input
        mi = img.reshape(-1, 3).mean(axis=0)
        mo = out.reshape(-1, 3).mean(axis=0)
        if np.abs(mo[::-1] - mi).sum() < np.abs(mo - mi).sum():
            out = out[:, :, ::-1]
        return np.ascontiguousarray(out)


def ai_uvdoc(rgb, unwarper):
    return _result(unwarper(rgb), True, "ok")


# --------------------------------------------------------------------------
# Oracle (synthetic only)
# --------------------------------------------------------------------------
def oracle(rgb_warped, H, in_w, in_h):
    """Invert the known original->warped homography back to the original canvas."""
    Hinv = np.linalg.inv(np.asarray(H, float))
    out = cv2.warpPerspective(rgb_warped, Hinv, (int(in_w), int(in_h)), flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REPLICATE)
    return _result(out, True, "ok", None, 0, {"H_est": Hinv.tolist()})


# --------------------------------------------------------------------------
# Evaluation helpers
# --------------------------------------------------------------------------
def geom_error(H_est, H_true, w, h, n=7):
    """Residual perspective distortion after rectification (SVHN only).

    M = H_est @ H_true maps the ORIGINAL (frontal) image into the method's output.
    A perfect rectification makes M an axis-aligned scaling + translation (the
    horizontal stretch is allowed). We fit x' = sx x + tx, y' = sy y + ty on a
    grid of points and return the RMS residual as a fraction of the fitted
    output width/height. 0 = perfect; uncorrected (H_est = I) gives the distortion itself.
    """
    M = np.asarray(H_est, float) @ np.asarray(H_true, float)
    xs, ys = np.meshgrid(np.linspace(0, w - 1, n), np.linspace(0, h - 1, n))
    pts = np.c_[xs.ravel(), ys.ravel()].astype(np.float32)
    q = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), M).reshape(-1, 2)
    if not np.all(np.isfinite(q)):
        return float("nan")
    A = np.c_[pts[:, 0], np.ones(len(pts))]
    cx, *_ = np.linalg.lstsq(A, q[:, 0], rcond=None)
    B = np.c_[pts[:, 1], np.ones(len(pts))]
    cy, *_ = np.linalg.lstsq(B, q[:, 1], rcond=None)
    # residuals in units of the fitted output image size (invariant to the stretch)
    rx = (q[:, 0] - A @ cx) / max(abs(cx[0]) * (w - 1), 1e-9)
    ry = (q[:, 1] - B @ cy) / max(abs(cy[0]) * (h - 1), 1e-9)
    return float(np.sqrt((rx ** 2 + ry ** 2).mean()))


def normalize_text(rgb, margin_v=0.2, margin_h=0.3):
    """Post-rectification text normalisation: crop to the digit components
    (Otsu, both polarities) and add a uniform median-colour margin.
    Returns (image, applied)."""
    h, w = rgb.shape[:2]
    s = min(1.0, 400.0 / max(h, w))
    small = cv2.resize(rgb, (max(8, round(w * s)), max(8, round(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else rgb
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), (3, 3), 0)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    H, W = bw.shape
    best = None
    for b in (bw, 255 - bw):
        n, lab, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
        comps = [st[i] for i in range(1, n)
                 if st[i, 3] >= 0.25 * H and st[i, 4] >= 0.003 * H * W
                 and not (st[i, 2] > 0.9 * W and st[i, 3] > 0.9 * H)
                 and not ((st[i, 0] == 0 and st[i, 0] + st[i, 2] >= W) or (st[i, 1] == 0 and st[i, 1] + st[i, 3] >= H))]
        if not comps:
            continue
        hmax = max(c[3] for c in comps)
        comps = [c for c in comps if c[3] >= 0.4 * hmax]
        score = sum(c[3] for c in comps)
        if best is None or score > best[0]:
            best = (score, comps)
    if best is None:
        return rgb, False
    comps = best[1]
    x0 = min(c[0] for c in comps) / s; y0 = min(c[1] for c in comps) / s
    x1 = max(c[0] + c[2] for c in comps) / s; y1 = max(c[1] + c[3] for c in comps) / s
    th = y1 - y0
    if th < 4:
        return rgb, False
    mv, mh = margin_v * th, margin_h * th
    X0, Y0, X1, Y1 = int(round(x0 - mh)), int(round(y0 - mv)), int(round(x1 + mh)), int(round(y1 + mv))
    fill = tuple(int(v) for v in np.median(rgb.reshape(-1, 3), axis=0))
    padded = cv2.copyMakeBorder(rgb, max(0, -Y0), max(0, Y1 - h), max(0, -X0), max(0, X1 - w),
                                cv2.BORDER_CONSTANT, value=fill)
    ox, oy = max(0, -X0), max(0, -Y0)
    return np.ascontiguousarray(padded[Y0 + oy:Y1 + oy, X0 + ox:X1 + ox]), True


# --------------------------------------------------------------------------
# Classical — aspect restoration (r4)
# --------------------------------------------------------------------------
def _comp_aspects(comps, base):
    """Width / height of each component measured along the baseline / its normal."""
    normal = np.array([-base[1], base[0]])
    out = []
    for c in comps:
        u, v = c @ base, c @ normal
        h = np.ptp(v)
        if h > 0:
            out.append(np.ptp(u) / h)
    return np.array(out)


def classical_aspect(rgb, target_aspect=0.6, max_stretch=2.5, rotate=True, min_comps=1,
                     variant="r2"):
    """Undo the horizontal foreshortening of an oblique view.

    1. digit components (same extraction as classical_adapted)
    2. baseline direction from the component centroids (>= 2 components)
    3. stretch s = clip(target_aspect / median(digit width/height), 1, max_stretch)
    4. one affine warp of the whole image: rotate the baseline to horizontal
       (if rotate=True), then stretch horizontally by s. Nothing is cropped.
    """
    comps = _extract_components(rgb, CLASSICAL_VARIANTS[variant])
    if not comps or len(comps) < min_comps:
        return _result(rgb, reason="no_components")
    cents = np.array([c.mean(axis=0) for c in comps])
    if len(comps) >= 2 and rotate:
        _, base = _fit_line(cents)
    else:
        base = np.array([1.0, 0.0])
    ang = np.degrees(np.arctan2(base[1], base[0]))
    if abs(ang) > 30:                       # implausible baseline -> no rotation
        base, ang = np.array([1.0, 0.0]), 0.0
    asp = _comp_aspects(comps, base)
    if len(asp) == 0:
        return _result(rgb, reason="no_components")
    s = float(np.clip(target_aspect / np.median(asp), 1.0, max_stretch))
    h, w = rgb.shape[:2]
    c = np.array([(w - 1) / 2, (h - 1) / 2])
    th = np.deg2rad(-ang)
    R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    T0 = np.array([[1, 0, -c[0]], [0, 1, -c[1]], [0, 0, 1]])
    S = np.diag([s, 1.0, 1.0])
    A = S @ R @ T0
    out = _warp_full(rgb, A, w * h * max_stretch * 2, max_ratio=1.0)
    if out is None:
        return _result(rgb, reason="bad_canvas", n_parts=len(comps))
    info = {"stretch_used": round(s, 3), "rot_deg": round(-ang, 1), "H_est": np.asarray(out[1]).tolist()}
    return _result(out[0], True, "ok", None, len(comps), info)


# --------------------------------------------------------------------------
# Classical — prior-angle rectification (r5)
# --------------------------------------------------------------------------
def keystone_sign(comps):
    """+1 if the left side of the text is taller (nearer) than the right, -1 otherwise,
    0 if undecidable. Uses the extreme components, or the two halves of a single one."""
    if len(comps) >= 2:
        cents = np.array([c.mean(axis=0) for c in comps])
        o = np.argsort(cents[:, 0])
        hL, hR = np.ptp(comps[o[0]][:, 1]), np.ptp(comps[o[-1]][:, 1])
    else:
        c = comps[0]
        mid = np.median(c[:, 0])
        L, R = c[c[:, 0] <= mid], c[c[:, 0] >= mid]
        if len(L) < 5 or len(R) < 5:
            return 0
        hL, hR = np.ptp(L[:, 1]), np.ptp(R[:, 1])
    if hL <= 0 or hR <= 0 or abs(np.log(hL / hR)) < 0.02:
        return 0
    return 1 if hL > hR else -1


def classical_prior(rgb, yaw_abs=45.0, dist=2.0, out_mode="full", variant="r2"):
    """Undo a plane rotation whose magnitude is a dataset prior (selected on dev data)
    and whose direction comes from the observed keystone (taller side = nearer).
    The inverse plane homography restores foreshortening and keystone together."""
    comps = _extract_components(rgb, CLASSICAL_VARIANTS[variant])
    if not comps:
        return _result(rgb, reason="no_components")
    sgn = keystone_sign(comps)
    if sgn == 0:
        return _result(rgb, reason="no_sign", n_parts=len(comps))
    # left side nearer  <=>  plane rotated so that its left edge comes toward the camera
    yaw = -sgn * yaw_abs
    h, w = rgb.shape[:2]
    Hi = np.linalg.inv(plane_homography(yaw, 0.0, 0.0, dist, w, h))
    info = {"yaw": yaw, "dist": dist}
    full = _warp_full(rgb, Hi, w * h, max_ratio=6.0)
    if full is None:
        return _result(rgb, reason="bad_canvas", n_parts=len(comps), info=info)
    info["H_est"] = np.asarray(full[1]).tolist()
    return _result(full[0], True, "ok", None, len(comps), info)
