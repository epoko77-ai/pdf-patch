"""Closed-loop scan edit gate (R40 M5, owned by implementer B).

Pure NumPy verification of a re-decoded post-edit ``Window`` against the pre-edit ``Window``
and ``EditPlan`` invariants. Never opens a PDF and never imports ``tools/acceptance`` or any
product writer module.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .scan_types import (
    Affine6,
    Box,
    EditPlan,
    Failure,
    LineMetrics,
    Registration,
    Verdict,
    Window,
)

_IDENTITY_AFFINE: Affine6 = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
_X_CHARS = frozenset("acemnorsuvwxz")
_ASC_CHARS = frozenset("bdfhkl")
_DESC_CHARS = frozenset("gjpqy")

_TUNABLE_KNOBS: dict[str, str] = {
    "height": "size",
    "stroke": "weight",
    "colour": "weight",
    "residual": "erase",
    "baseline": "shift",
}


@dataclass(frozen=True)
class _PaperModel:
    """Frozen source-window paper and ink contrast reference."""

    paper: np.ndarray          # float32 (C,)
    noise: float               # scalar level noise on untouched paper
    ink_threshold: float       # contrast threshold separating ink from paper
    bilevel_high_is_ink: bool  # polarity for non-bool 1-bit arrays


def _as_hwc(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim == 2:
        return a[:, :, None]
    if a.ndim == 3:
        return a
    raise ValueError(f"expected 2D or 3D layer array, got shape {a.shape}")


def _invert_affine(m: Affine6) -> Affine6:
    a, b, c, d, e, f = m
    det = float(a * d - b * c)
    if abs(det) < 1e-12:
        return _IDENTITY_AFFINE
    ia = d / det
    ib = -b / det
    ic = -c / det
    id_ = a / det
    ie = -(ia * e + ic * f)
    if_ = -(ib * e + id_ * f)
    return (ia, ib, ic, id_, ie, if_)


def _binary_dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    """Exact Chebyshev (square) binary dilation in O(H*W) pure NumPy."""
    if radius <= 0 or not mask.any():
        return mask.copy()
    k = 2 * radius + 1
    h, w = mask.shape
    padded = np.zeros((h + 2 * radius + 1, w + 2 * radius + 1), dtype=np.int32)
    padded[1 : h + 2 * radius + 1, 1 : w + 2 * radius + 1] = np.pad(
        mask.astype(np.int32), radius, mode="constant", constant_values=0
    )
    cs = padded.cumsum(axis=0).cumsum(axis=1)
    sums = cs[k:, k:] - cs[:-k, k:] - cs[k:, :-k] + cs[:-k, :-k]
    return sums > 0


def _max_connected_area_8(mask: np.ndarray) -> int:
    """Largest 8-connected component area in a small boolean patch (pure NumPy/Python)."""
    if not mask.any():
        return 0
    visited = np.zeros(mask.shape, dtype=bool)
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    best = 0
    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if visited[sy, sx]:
            continue
        visited[sy, sx] = True
        stack = [(sy, sx)]
        area = 0
        while stack:
            cy, cx = stack.pop()
            area += 1
            y0 = 0 if cy == 0 else cy - 1
            y1 = h if cy + 2 > h else cy + 2
            x0 = 0 if cx == 0 else cx - 1
            x1 = w if cx + 2 > w else cx + 2
            for ny in range(y0, y1):
                for nx in range(x0, x1):
                    if mask[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        stack.append((ny, nx))
        if area > best:
            best = area
    return best


def _window_coords_to_layer(
    wx: np.ndarray,
    wy: np.ndarray,
    layer_shape: tuple[int, int],
    l2w: Affine6,
) -> tuple[np.ndarray, np.ndarray]:
    """Map integer window pixel coordinates ``(wx, wy)`` to clamped layer sample indices ``(ly, lx)``."""
    lh, lw = layer_shape
    if l2w == _IDENTITY_AFFINE and lh > 0 and lw > 0:
        return np.clip(wy, 0, lh - 1), np.clip(wx, 0, lw - 1)
    w2l = _invert_affine(l2w)
    px = wx.astype(np.float64) + 0.5
    py = wy.astype(np.float64) + 0.5
    lx = np.floor(w2l[0] * px + w2l[2] * py + w2l[4]).astype(np.int64)
    ly = np.floor(w2l[1] * px + w2l[3] * py + w2l[5]).astype(np.int64)
    return np.clip(ly, 0, max(0, lh - 1)), np.clip(lx, 0, max(0, lw - 1))


def _window_mask_to_layer(
    mask_win: np.ndarray,
    layer_shape: tuple[int, int],
    l2w: Affine6,
) -> np.ndarray:
    """Project a window-grid boolean mask onto a layer's sample grid."""
    lh, lw = layer_shape
    if lh == 0 or lw == 0:
        return np.zeros((lh, lw), dtype=bool)
    if layer_shape == mask_win.shape and l2w == _IDENTITY_AFFINE:
        return mask_win.copy()

    out = np.zeros((lh, lw), dtype=bool)
    wh, ww = mask_win.shape

    # 1. Sample window mask at each layer pixel centre (handles fine -> coarse & 1:1).
    ly_grid, lx_grid = np.mgrid[0:lh, 0:lw]
    px = lx_grid.astype(np.float64) + 0.5
    py = ly_grid.astype(np.float64) + 0.5
    wx = np.floor(l2w[0] * px + l2w[2] * py + l2w[4]).astype(np.int64)
    wy = np.floor(l2w[1] * px + l2w[3] * py + l2w[5]).astype(np.int64)
    valid = (wx >= 0) & (wx < ww) & (wy >= 0) & (wy < wh)
    if valid.any():
        out[valid] = mask_win[wy[valid], wx[valid]]

    # 2. Scatter True window pixels into layer samples (handles coarse MRC layers where 1 layer sample > 1 win px).
    wys, wxs = np.nonzero(mask_win)
    if wys.size > 0:
        w2l = _invert_affine(l2w)
        wpx = wxs.astype(np.float64) + 0.5
        wpy = wys.astype(np.float64) + 0.5
        slx = np.floor(w2l[0] * wpx + w2l[2] * wpy + w2l[4]).astype(np.int64)
        sly = np.floor(w2l[1] * wpx + w2l[3] * wpy + w2l[5]).astype(np.int64)
        svalid = (slx >= 0) & (slx < lw) & (sly >= 0) & (sly < lh)
        if svalid.any():
            out[sly[svalid], slx[svalid]] = True
    return out


def _srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB ``(..., 3)`` in ``[0, 255]`` to CIE L*a*b* (D65)."""
    v = np.clip(np.asarray(rgb, dtype=np.float64) / 255.0, 0.0, 1.0)
    lin = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
    # sRGB to XYZ (D65)
    x = lin[..., 0] * 0.4124564 + lin[..., 1] * 0.3575761 + lin[..., 2] * 0.1804375
    y = lin[..., 0] * 0.2126729 + lin[..., 1] * 0.7151522 + lin[..., 2] * 0.0721750
    z = lin[..., 0] * 0.0193339 + lin[..., 1] * 0.1191920 + lin[..., 2] * 0.9503041
    xyz = np.stack([x / 0.95047, y / 1.00000, z / 1.08883], axis=-1)
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    f = np.where(xyz > eps, np.cbrt(np.maximum(xyz, 0.0)), (kappa * xyz + 16.0) / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def _ciede2000(rgb1: np.ndarray, rgb2: np.ndarray) -> float:
    """Scalar CIEDE2000 colour difference between two 3-channel sRGB colours."""
    lab1 = _srgb_to_lab(np.asarray(rgb1, dtype=np.float64).reshape(3))
    lab2 = _srgb_to_lab(np.asarray(rgb2, dtype=np.float64).reshape(3))
    L1, a1, b1 = float(lab1[0]), float(lab1[1]), float(lab1[2])
    L2, a2, b2 = float(lab2[0]), float(lab2[1]), float(lab2[2])

    C1 = math.hypot(a1, b1)
    C2 = math.hypot(a2, b2)
    C_bar = 0.5 * (C1 + C2)
    C_bar7 = C_bar**7
    G = 0.5 * (1.0 - math.sqrt(C_bar7 / (C_bar7 + 25.0**7)))
    a1p = (1.0 + G) * a1
    a2p = (1.0 + G) * a2
    C1p = math.hypot(a1p, b1)
    C2p = math.hypot(a2p, b2)

    h1p = 0.0 if C1p < 1e-12 else math.degrees(math.atan2(b1, a1p)) % 360.0
    h2p = 0.0 if C2p < 1e-12 else math.degrees(math.atan2(b2, a2p)) % 360.0

    dLp = L2 - L1
    dCp = C2p - C1p
    if C1p * C2p < 1e-12:
        dhp = 0.0
    else:
        dh = h2p - h1p
        if dh > 180.0:
            dh -= 360.0
        elif dh < -180.0:
            dh += 360.0
        dhp = dh
    dHp = 2.0 * math.sqrt(C1p * C2p) * math.sin(math.radians(0.5 * dhp))

    Lp_bar = 0.5 * (L1 + L2)
    Cp_bar = 0.5 * (C1p + C2p)
    if C1p * C2p < 1e-12:
        hp_bar = h1p + h2p
    elif abs(h1p - h2p) <= 180.0:
        hp_bar = 0.5 * (h1p + h2p)
    elif h1p + h2p < 360.0:
        hp_bar = 0.5 * (h1p + h2p + 360.0)
    else:
        hp_bar = 0.5 * (h1p + h2p - 360.0)

    T = (
        1.0
        - 0.17 * math.cos(math.radians(hp_bar - 30.0))
        + 0.24 * math.cos(math.radians(2.0 * hp_bar))
        + 0.32 * math.cos(math.radians(3.0 * hp_bar + 6.0))
        - 0.20 * math.cos(math.radians(4.0 * hp_bar - 63.0))
    )
    dtheta = 30.0 * math.exp(-(((hp_bar - 275.0) / 25.0) ** 2))
    Cp_bar7 = Cp_bar**7
    RC = 2.0 * math.sqrt(Cp_bar7 / (Cp_bar7 + 25.0**7))
    SL = 1.0 + (0.015 * ((Lp_bar - 50.0) ** 2)) / math.sqrt(20.0 + ((Lp_bar - 50.0) ** 2))
    SC = 1.0 + 0.045 * Cp_bar
    SH = 1.0 + 0.015 * Cp_bar * T
    RT = -math.sin(math.radians(2.0 * dtheta)) * RC

    vL = dLp / SL
    vC = dCp / SC
    vH = dHp / SH
    return float(math.sqrt(max(0.0, vL * vL + vC * vC + vH * vH + RT * vC * vH)))


def _bilevel_polarity(raw_ink_layer: np.ndarray, reg: Registration) -> bool:
    """Return True when higher numeric values represent ink in a 1-bit/mask layer."""
    arr = np.asarray(raw_ink_layer)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    if arr.dtype == np.bool_:
        return True
    paper_mask = reg.labels == 0
    ink_ref = reg.own if reg.own.any() else (reg.labels > 0)
    if paper_mask.any() and ink_ref.any():
        p_med = float(np.median(arr[paper_mask]))
        i_med = float(np.median(arr[ink_ref]))
        if abs(i_med - p_med) > 1e-6:
            return i_med > p_med
    max_v = float(arr.max()) if arr.size else 1.0
    if max_v <= 1.0:
        return True
    return float(np.median(arr)) < 128.0


def _bilevel_mask(raw_layer: np.ndarray, high_is_ink: bool) -> np.ndarray:
    arr = np.asarray(raw_layer)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    if arr.dtype == np.bool_:
        return arr.copy()
    mid = 0.5 if float(arr.max(initial=1)) <= 1.0 else 127.5
    return (arr > mid) if high_is_ink else (arr < mid)


def _composite_visible(win: Window, high_is_ink: bool) -> tuple[np.ndarray, np.ndarray | None]:
    """Return ``(visible_hwc_float32, explicit_bilevel_ink_or_None)`` on the window grid."""
    h, w = win.shape
    if win.kind == "mrc":
        mask_raw = win.layers["mask"]
        ink_bool = _bilevel_mask(mask_raw, high_is_ink)
        wy, wx = np.mgrid[0:h, 0:w]
        if "bg" in win.layers:
            bg = _as_hwc(win.layers["bg"]).astype(np.float32)
            by, bx = _window_coords_to_layer(wx, wy, bg.shape[:2], win.layer_to_window.get("bg", _IDENTITY_AFFINE))
            canvas = bg[by, bx].copy()
        else:
            ch = _as_hwc(win.layers["fg"]).shape[2] if "fg" in win.layers else 3
            canvas = np.full((h, w, ch), 255.0, dtype=np.float32)
        if "fg" in win.layers:
            fg = _as_hwc(win.layers["fg"]).astype(np.float32)
            fy, fx = _window_coords_to_layer(wx, wy, fg.shape[:2], win.layer_to_window.get("fg", _IDENTITY_AFFINE))
            fg_win = fg[fy, fx]
            if fg_win.shape[2] != canvas.shape[2]:
                if canvas.shape[2] == 1 and fg_win.shape[2] == 3:
                    canvas = np.repeat(canvas, 3, axis=2)
                elif canvas.shape[2] == 3 and fg_win.shape[2] == 1:
                    fg_win = np.repeat(fg_win, 3, axis=2)
            canvas[ink_bool] = fg_win[ink_bool]
        else:
            canvas[ink_bool] = 0.0
        return canvas, ink_bool

    img = _as_hwc(win.layers[win.ink_layer])
    if win.kind == "bilevel" or img.dtype == np.bool_:
        ink_bool = _bilevel_mask(img, high_is_ink)
        vis = np.where(ink_bool[:, :, None], 0.0, 255.0).astype(np.float32)
        return vis, ink_bool
    return img.astype(np.float32), None


def _build_paper_model(before: Window, reg: Registration) -> _PaperModel:
    raw_ink = before.layers[before.ink_layer]
    high_is_ink = _bilevel_polarity(raw_ink, reg)
    vis, explicit_ink = _composite_visible(before, high_is_ink)
    paper_mask = (reg.labels == 0) & (~reg.foreign)
    if not paper_mask.any():
        paper_mask = ~reg.own & ~reg.foreign
    if paper_mask.any():
        paper_samples = vis[paper_mask]
        paper = np.median(paper_samples, axis=0).astype(np.float32)
        dev = np.max(np.abs(paper_samples - paper[None, :]), axis=1)
        mad = float(np.median(dev))
        noise = float(mad / 0.6745) if mad > 0 else 0.0
    else:
        paper = np.full((vis.shape[2],), 255.0, dtype=np.float32)
        noise = 0.0

    if explicit_ink is not None:
        return _PaperModel(paper=paper, noise=0.0, ink_threshold=127.5, bilevel_high_is_ink=high_is_ink)

    ink_ref = reg.own if reg.own.any() else (reg.labels > 0)
    if ink_ref.any():
        ink_depths = np.max(np.abs(vis[ink_ref] - paper[None, :]), axis=1)
        peak = float(np.percentile(ink_depths, 90)) if ink_depths.size else 60.0
    else:
        peak = 60.0
    ink_thr = max(18.0, 4.0 * noise, min(32.0, 0.25 * peak))
    return _PaperModel(paper=paper, noise=noise, ink_threshold=ink_thr, bilevel_high_is_ink=high_is_ink)


def _ink_mask_and_depth(
    win: Window,
    model: _PaperModel,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(visible_hwc_float32, ink_bool_hw, depth_hw_float32)``."""
    vis, explicit_ink = _composite_visible(win, model.bilevel_high_is_ink)
    depth = np.max(np.abs(vis - model.paper[None, None, :]), axis=2)
    ink_bool = explicit_ink if explicit_ink is not None else (depth >= model.ink_threshold)
    return vis, ink_bool, depth


def _layer_is_lossless_bilevel(win: Window, lname: str, arr: np.ndarray) -> bool:
    if arr.dtype == np.bool_:
        return True
    if win.kind == "bilevel":
        return True
    if win.kind == "mrc" and lname == "mask":
        return True
    return False


def _check_exterior(before: Window, after: Window, permitted: np.ndarray, reg: Registration) -> list[Failure]:
    failures: list[Failure] = []
    for lname, b_raw in before.layers.items():
        a_raw = after.layers[lname]
        b_arr = _as_hwc(b_raw)
        a_arr = _as_hwc(a_raw)
        if b_arr.shape != a_arr.shape:
            failures.append(Failure("exterior", "exterior", 1.0, 0.0, 0.0))
            return failures

        l2w = before.layer_to_window.get(lname, _IDENTITY_AFFINE)
        l_perm = _window_mask_to_layer(permitted, b_arr.shape[:2], l2w)
        ext = ~l_perm
        if not ext.any():
            continue

        lossless_layer = (not before.lossy) or _layer_is_lossless_bilevel(before, lname, b_raw)
        if b_arr.dtype == np.bool_ or a_arr.dtype == np.bool_:
            diff = (b_arr.astype(bool) != a_arr.astype(bool)).any(axis=2)
            changed = int(diff[ext].sum())
            if changed > 0:
                failures.append(Failure("exterior", "exterior", float(changed), 0.0, 0.0))
                return failures
            continue

        abs_diff = np.max(np.abs(a_arr.astype(np.float32) - b_arr.astype(np.float32)), axis=2)
        if lossless_layer:
            changed = int((abs_diff[ext] > 0.0).sum())
            if changed > 0:
                failures.append(Failure("exterior", "exterior", float(changed), 0.0, 0.0))
                return failures
            continue

        # Lossy layer: measure untouched codec noise on far-exterior control samples (>16 samples from permitted).
        near_mcu = _binary_dilate(l_perm, 16)
        far_ctrl = ext & (~near_mcu)
        if far_ctrl.any():
            ctrl_diffs = abs_diff[far_ctrl]
            p99_ctrl = float(np.percentile(ctrl_diffs, 99.5))
            mad_ctrl = float(np.median(ctrl_diffs)) / 0.6745
            if p99_ctrl == 0.0:
                # Coefficient-preserving JPEG: untouched MCUs must stay exact zero.
                far_changed = int((ctrl_diffs > 0.0).sum())
                if far_changed > 0:
                    failures.append(Failure("exterior", "exterior", float(far_changed), 0.0, 0.0))
                    return failures
            else:
                far_tol = max(6.0, p99_ctrl * 2.5, 6.0 * mad_ctrl)
                exceed = int((ctrl_diffs > far_tol).sum())
                if exceed > 0:
                    failures.append(Failure("exterior", "exterior", float(ctrl_diffs.max()), 0.0, far_tol))
                    return failures

        # Straddling MCU collar (0 < dist <= 16): bound by source paper grain + quantization rounding.
        collar = ext & near_mcu
        if collar.any():
            l_paper = _window_mask_to_layer((reg.labels == 0) & (~permitted), b_arr.shape[:2], l2w)
            sigma_src = 0.0
            if b_arr.shape[1] > 1:
                gx = np.max(np.abs(np.diff(b_arr.astype(np.float32), axis=1)), axis=2)
                p_gx = gx[l_paper[:, :-1] & l_paper[:, 1:]]
                if p_gx.size >= 8:
                    sigma_src = float(np.median(p_gx)) / 0.954
            collar_tol = max(6.0, min(14.0, 4.0 + 3.0 * sigma_src))
            collar_diffs = abs_diff[collar]
            if float(collar_diffs.max()) > collar_tol:
                failures.append(Failure("exterior", "exterior", float(collar_diffs.max()), 0.0, collar_tol))
                return failures
    return failures


def _check_foreign(
    before: Window,
    after: Window,
    vis_b: np.ndarray,
    vis_a: np.ndarray,
    ink_b: np.ndarray,
    ink_a: np.ndarray,
    model: _PaperModel,
    reg: Registration,
) -> list[Failure]:
    foreign = np.asarray(reg.foreign, dtype=bool)
    if not foreign.any():
        return []

    if before.kind in ("bilevel", "mrc"):
        lost_mask = int((ink_b[foreign] != ink_a[foreign]).sum())
        if lost_mask > 0:
            return [Failure("inseparable_ink", "foreign", float(lost_mask), 0.0, 0.0)]

    diff = np.max(np.abs(vis_a[foreign] - vis_b[foreign]), axis=1)
    if not before.lossy:
        changed = int((diff > 0.0).sum())
        if changed > 0:
            return [Failure("inseparable_ink", "foreign", float(changed), 0.0, 0.0)]
    else:
        tol = max(8.0, 4.0 * model.noise)
        changed = int((diff > tol).sum())
        if changed > 0:
            return [Failure("inseparable_ink", "foreign", float(diff.max()), 0.0, tol)]
    return []


def _colour_distance(c1: np.ndarray, c2: np.ndarray) -> float:
    v1 = np.asarray(c1, dtype=np.float64).ravel()
    v2 = np.asarray(c2, dtype=np.float64).ravel()
    if v1.size >= 3 and v2.size >= 3:
        return _ciede2000(v1[:3], v2[:3])
    return float(np.max(np.abs(v1 - v2)))


def _placements_mask(shape: tuple[int, int], placements: tuple[tuple[str, Box], ...]) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    h, w = shape
    for ch, (x0, y0, x1, y1) in placements:
        if not ch or ch.isspace():
            continue
        cx0, cy0 = max(0, int(x0)), max(0, int(y0))
        cx1, cy1 = min(w, int(x1)), min(h, int(y1))
        if cx1 > cx0 and cy1 > cy0:
            mask[cy0:cy1, cx0:cx1] = True
    return mask


def _check_moved(
    before: Window,
    after: Window,
    vis_b: np.ndarray,
    vis_a: np.ndarray,
    ink_b: np.ndarray,
    ink_a: np.ndarray,
    depth_b: np.ndarray,
    depth_a: np.ndarray,
    model: _PaperModel,
    plan: EditPlan,
    new_box_union: np.ndarray,
) -> list[Failure]:
    if not plan.moves:
        return []

    reg = plan.registration
    h, w = before.shape
    failures: list[Failure] = []

    moved_dst_union = np.zeros((h, w), dtype=bool)
    moved_src_ink_list: list[tuple[Box, np.ndarray]] = []

    for mv in plan.moves:
        if not (0 <= mv.cluster < len(reg.clusters)):
            failures.append(Failure("neighbour_risk", "moved", 0.0, 1.0, 0.0))
            return failures
        cl = reg.clusters[mv.cluster]
        x0, y0, x1, y1 = cl.bbox
        dx, dy = int(mv.shift[0]), int(mv.shift[1])
        cmask = np.asarray(cl.mask, dtype=bool)
        if cmask.shape != (y1 - y0, x1 - x0):
            failures.append(Failure("neighbour_risk", "moved", 0.0, 1.0, 0.0))
            return failures
        if not cmask.any():
            continue

        # Ensure no True pixel of the moved cluster is clipped outside the window.
        ry, rx = np.nonzero(cmask)
        dst_y = y0 + dy + ry
        dst_x = x0 + dx + rx
        in_bounds = (dst_x >= 0) & (dst_x < w) & (dst_y >= 0) & (dst_y < h)
        if not bool(in_bounds.all()):
            recall = float(in_bounds.mean())
            failures.append(Failure("neighbour_risk", "moved", recall, 1.0, 0.0))
            return failures

        moved_dst_union[dst_y, dst_x] = True

        if before.kind in ("bilevel", "mrc"):
            src_bits = ink_b[y0 + ry, x0 + rx]
            dst_bits = ink_a[dst_y, dst_x]
            moved_src_ink_list.append((cl.bbox, cmask & ink_b[y0:y1, x0:x1]))
            if not np.array_equal(src_bits, dst_bits):
                acc = float(np.mean(src_bits == dst_bits))
                failures.append(Failure("neighbour_risk", "moved", acc, 1.0, 0.0))
                return failures

            # MRC foreground equality under moved ink per component.
            if before.kind == "mrc" and "fg" in before.layers and "fg" in after.layers:
                ink_sel = src_bits
                if ink_sel.any():
                    fg_b = _as_hwc(before.layers["fg"]).astype(np.float32)
                    fg_a = _as_hwc(after.layers["fg"]).astype(np.float32)
                    s_wy = y0 + ry[ink_sel]
                    s_wx = x0 + rx[ink_sel]
                    d_wy = dst_y[ink_sel]
                    d_wx = dst_x[ink_sel]
                    fby, fbx = _window_coords_to_layer(
                        s_wx, s_wy, fg_b.shape[:2], before.layer_to_window.get("fg", _IDENTITY_AFFINE)
                    )
                    fay, fax = _window_coords_to_layer(
                        d_wx, d_wy, fg_a.shape[:2], after.layer_to_window.get("fg", _IDENTITY_AFFINE)
                    )
                    src_col = np.median(fg_b[fby, fbx], axis=0)
                    dst_col = np.median(fg_a[fay, fax], axis=0)
                    dist_col = _colour_distance(src_col, dst_col)
                    tol_col = 8.0 if before.lossy else 2.5
                    if dist_col > tol_col:
                        failures.append(Failure("neighbour_risk", "moved_colour", dist_col, 0.0, tol_col))
                        return failures
        else:
            # Continuous-tone gray or RGB.
            sub_depth_b = depth_b[y0:y1, x0:x1]
            vals = sub_depth_b[cmask]
            peak = float(np.percentile(vals, 90)) if vals.size else 0.0
            core_thr = max(model.ink_threshold, 0.35 * peak)
            core_local = cmask & (sub_depth_b >= core_thr)
            if not core_local.any():
                core_local = cmask & ink_b[y0:y1, x0:x1]
            moved_src_ink_list.append((cl.bbox, core_local))
            if not core_local.any():
                continue

            cry, crx = np.nonzero(core_local)
            c_sy, c_sx = y0 + cry, x0 + crx
            c_dy, c_dx = c_sy + dy, c_sx + dx

            # 1. Shape check: every core ink pixel (including commas/descenders) must still carry ink at dst.
            present_dst = depth_a[c_dy, c_dx] >= model.ink_threshold
            recall = float(present_dst.mean())
            if not before.lossy:
                if recall < 1.0:
                    failures.append(Failure("neighbour_risk", "moved", recall, 1.0, 0.0))
                    return failures
            else:
                missing_patch = np.zeros(core_local.shape, dtype=bool)
                missing_patch[cry[~present_dst], crx[~present_dst]] = True
                max_hole = _max_connected_area_8(missing_patch)
                if recall < 0.96 or max_hole >= 2:
                    failures.append(Failure("neighbour_risk", "moved", recall, 1.0, 0.04))
                    return failures

            # 2. Colour / tone preservation on core ink.
            strong_local = cmask & (sub_depth_b >= max(model.ink_threshold, 0.65 * peak))
            if not strong_local.any():
                strong_local = core_local
            sry, srx = np.nonzero(strong_local)
            src_c = np.median(vis_b[y0 + sry, x0 + srx], axis=0)
            dst_c = np.median(vis_a[y0 + dy + sry, x0 + dx + srx], axis=0)
            dist_c = _colour_distance(src_c, dst_c)
            if vis_b.shape[2] >= 3:
                tol_c = 8.0 if before.lossy else 3.0
            else:
                tol_c = 14.0 if before.lossy else 6.0
            if dist_c > tol_c:
                failures.append(Failure("neighbour_risk", "moved_colour", dist_c, 0.0, tol_c))
                return failures

    # 3. Vacated moved footprints must not retain leftover ink (e.g. un-erased bottom half of a chopped descender).
    for (x0, y0, x1, y1), src_ink_local in moved_src_ink_list:
        if not src_ink_local.any():
            continue
        vac_mask = np.zeros((h, w), dtype=bool)
        vac_mask[y0:y1, x0:x1] = src_ink_local
        vac_mask &= (~moved_dst_union) & (~new_box_union) & (~reg.foreign)
        if not vac_mask.any():
            continue
        leftover = int(ink_a[vac_mask].sum())
        tol_left = 2 if before.lossy else 0
        if leftover > tol_left:
            failures.append(Failure("neighbour_risk", "moved", float(leftover), 0.0, float(tol_left)))
            return failures

    return failures


def _check_residual_own(
    before: Window,
    ink_a: np.ndarray,
    depth_b: np.ndarray,
    depth_a: np.ndarray,
    model: _PaperModel,
    plan: EditPlan,
    new_box_union: np.ndarray,
) -> list[Failure]:
    reg = plan.registration
    own = np.asarray(reg.own, dtype=bool)
    if not own.any():
        return []

    h, w = before.shape
    moved_dst = np.zeros((h, w), dtype=bool)
    for mv in plan.moves:
        if 0 <= mv.cluster < len(reg.clusters):
            cl = reg.clusters[mv.cluster]
            x0, y0, x1, y1 = cl.bbox
            dx, dy = int(mv.shift[0]), int(mv.shift[1])
            ry, rx = np.nonzero(cl.mask)
            dy_arr = y0 + dy + ry
            dx_arr = x0 + dx + rx
            ok = (dx_arr >= 0) & (dx_arr < w) & (dy_arr >= 0) & (dy_arr < h)
            moved_dst[dy_arr[ok], dx_arr[ok]] = True

    outside_new = own & (~new_box_union) & (~moved_dst) & (~reg.foreign)
    if not outside_new.any():
        return []

    if before.kind in ("bilevel", "mrc"):
        rem = int(ink_a[outside_new].sum())
        if rem > 0:
            return [Failure("residual", "residual", float(rem), 0.0, 0.0)]
        return []

    # Ignore ultra-faint source AA outer collar pixels that were already near paper before the edit.
    own_core = outside_new & (depth_b >= model.ink_threshold)
    if not own_core.any():
        return []
    rem_mask = own_core & (depth_a >= model.ink_threshold)
    rem = int(rem_mask.sum())
    tol = 2 if before.lossy else 0
    if rem > tol:
        return [Failure("residual", "residual", float(rem), 0.0, float(tol))]
    return []


def _rect_pt_to_window_box(rect_pt: tuple[float, float, float, float], to_page: Affine6) -> tuple[float, float, float, float]:
    p2w = _invert_affine(to_page)
    x0, y0, x1, y1 = rect_pt
    xs = []
    ys = []
    for px, py in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
        xs.append(p2w[0] * px + p2w[2] * py + p2w[4])
        ys.append(p2w[1] * px + p2w[3] * py + p2w[5])
    return (min(xs), min(ys), max(xs), max(ys))


def _box_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    return float((ix1 - ix0) * (iy1 - iy0))


def _box_area(b: tuple[float, float, float, float]) -> float:
    return max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))


def _check_hidden_text(before: Window, after: Window, plan: EditPlan) -> list[Failure]:
    # When neither Window nor EditPlan carries hidden-layer data, skip silently (synthetic pixel-only test).
    if not before.words and not after.words and not plan.hidden_ops:
        return []

    reg = plan.registration
    own_ys, own_xs = np.nonzero(reg.own)
    own_box: tuple[float, float, float, float] | None = None
    if own_ys.size > 0:
        own_box = (float(own_xs.min()), float(own_ys.min()), float(own_xs.max() + 1), float(own_ys.max() + 1))

    # 1. Verify moved clusters' hidden words shifted by the same vector in window px.
    for mv in plan.moves:
        if not (0 <= mv.cluster < len(reg.clusters)):
            continue
        cl = reg.clusters[mv.cluster]
        cbox = (float(cl.bbox[0]), float(cl.bbox[1]), float(cl.bbox[2]), float(cl.bbox[3]))
        dx, dy = float(mv.shift[0]), float(mv.shift[1])
        ref_dim = max(4.0, float(min(cl.bbox[2] - cl.bbox[0], cl.bbox[3] - cl.bbox[1])))
        tol_px = max(3.0, 0.25 * ref_dim)

        for w_txt, w_box in before.words:
            if not w_txt.strip():
                continue
            wb = (float(w_box[0]), float(w_box[1]), float(w_box[2]), float(w_box[3]))
            if own_box is not None and _box_overlap(wb, own_box) > 0.25 * max(1.0, _box_area(wb)):
                continue
            ov = _box_overlap(wb, cbox)
            if ov < 0.35 * max(1.0, min(_box_area(wb), _box_area(cbox))):
                continue

            exp_cx = 0.5 * (wb[0] + wb[2]) + dx
            exp_cy = 0.5 * (wb[1] + wb[3]) + dy
            candidates = [
                ab for atxt, ab in after.words
                if atxt == w_txt or (w_txt in atxt and len(atxt) <= len(w_txt) + 4)
            ]
            if not candidates:
                return [Failure("hidden_text", "hidden_text", 999.0, 0.0, tol_px)]
            dists = [
                math.hypot(0.5 * (ab[0] + ab[2]) - exp_cx, 0.5 * (ab[1] + ab[3]) - exp_cy)
                for ab in candidates
            ]
            best_d = min(dists)
            if best_d > tol_px:
                return [Failure("hidden_text", "hidden_text", best_d, 0.0, tol_px)]

    # 2. Verify explicit HiddenOps in plan.hidden_ops against Move vectors and after.words.
    p2w = _invert_affine(before.to_page)
    for hop in plan.hidden_ops:
        if hop.kind == "shift":
            s_dx = p2w[0] * hop.shift_pt[0] + p2w[2] * hop.shift_pt[1]
            s_dy = p2w[1] * hop.shift_pt[0] + p2w[3] * hop.shift_pt[1]
            if hop.source_rect_pt is not None and plan.moves:
                src_wb = _rect_pt_to_window_box(hop.source_rect_pt, before.to_page)
                for mv in plan.moves:
                    if not (0 <= mv.cluster < len(reg.clusters)):
                        continue
                    cl = reg.clusters[mv.cluster]
                    cbox = (float(cl.bbox[0]), float(cl.bbox[1]), float(cl.bbox[2]), float(cl.bbox[3]))
                    if _box_overlap(src_wb, cbox) >= 0.30 * max(1.0, min(_box_area(src_wb), _box_area(cbox))):
                        tol_s = max(3.0, 0.20 * max(4.0, float(cl.bbox[3] - cl.bbox[1])))
                        err_s = math.hypot(s_dx - mv.shift[0], s_dy - mv.shift[1])
                        if err_s > tol_s:
                            return [Failure("hidden_text", "hidden_text", err_s, 0.0, tol_s)]
                        break
            if after.words and hop.text.strip():
                exp_wb = _rect_pt_to_window_box(hop.rect_pt, after.to_page)
                tol_h = max(3.5, 0.30 * max(4.0, exp_wb[3] - exp_wb[1]))
                matches = [
                    math.hypot(
                        0.5 * (ab[0] + ab[2]) - 0.5 * (exp_wb[0] + exp_wb[2]),
                        0.5 * (ab[1] + ab[3]) - 0.5 * (exp_wb[1] + exp_wb[3]),
                    )
                    for atxt, ab in after.words
                    if hop.text.strip() in atxt or atxt in hop.text.strip()
                ]
                if not matches or min(matches) > tol_h:
                    return [Failure("hidden_text", "hidden_text", min(matches) if matches else 999.0, 0.0, tol_h)]

        elif hop.kind == "insert" and hop.text.strip():
            exp_wb = _rect_pt_to_window_box(hop.rect_pt, after.to_page)
            tol_i = max(4.0, 0.35 * max(4.0, min(exp_wb[2] - exp_wb[0], exp_wb[3] - exp_wb[1])))
            tokens = hop.text.split()
            joined_after = "".join(t for t, _ in after.words)
            if any(tok not in joined_after for tok in tokens):
                return [Failure("hidden_text", "hidden_text", 999.0, 0.0, tol_i)]
            matched_boxes = [
                ab for atxt, ab in after.words
                if any(tok in atxt or atxt in tok for tok in tokens if atxt)
            ]
            if matched_boxes:
                ux0 = min(b[0] for b in matched_boxes)
                uy0 = min(b[1] for b in matched_boxes)
                ux1 = max(b[2] for b in matched_boxes)
                uy1 = max(b[3] for b in matched_boxes)
                err_i = math.hypot(
                    0.5 * (ux0 + ux1) - 0.5 * (exp_wb[0] + exp_wb[2]),
                    0.5 * (uy0 + uy1) - 0.5 * (exp_wb[1] + exp_wb[3]),
                )
                if err_i > tol_i:
                    return [Failure("hidden_text", "hidden_text", err_i, 0.0, tol_i)]

    # 3. Even if hidden_ops was empty, if after.words exists and placements exist, verify new_text aligns with placements.
    if not plan.hidden_ops and after.words and plan.new_text.strip() and plan.placements:
        tokens = plan.new_text.split()
        joined_after = "".join(t for t, _ in after.words)
        if any(tok not in joined_after for tok in tokens):
            return [Failure("hidden_text", "hidden_text", 999.0, 0.0, 4.0)]
        px0 = min(b[0] for ch, b in plan.placements if not ch.isspace())
        py0 = min(b[1] for ch, b in plan.placements if not ch.isspace())
        px1 = max(b[2] for ch, b in plan.placements if not ch.isspace())
        py1 = max(b[3] for ch, b in plan.placements if not ch.isspace())
        tol_p = max(4.0, 0.35 * max(4.0, float(min(px1 - px0, py1 - py0))))
        matched_boxes = [
            ab for atxt, ab in after.words
            if any(tok in atxt or atxt in tok for tok in tokens if atxt)
        ]
        if matched_boxes:
            dists = [
                math.hypot(0.5 * (ab[0] + ab[2]) - 0.5 * (px0 + px1), 0.5 * (ab[1] + ab[3]) - 0.5 * (py0 + py1))
                for ab in matched_boxes
            ]
            if min(dists) > tol_p and len(tokens) == 1:
                return [Failure("hidden_text", "hidden_text", min(dists), 0.0, tol_p)]

    return []


def _char_height_class(ch: str) -> str | None:
    if not ch or ch.isspace():
        return None
    c = ch[0]
    cp = ord(c)
    if "A" <= c <= "Z":
        return "cap"
    if "0" <= c <= "9":
        return "digit"
    if c in _X_CHARS:
        return "x"
    if c in _ASC_CHARS:
        return "asc"
    if c in _DESC_CHARS:
        return "desc"
    if (
        0xAC00 <= cp <= 0xD7A3
        or 0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0xF900 <= cp <= 0xFAFF
        or 0x3040 <= cp <= 0x30FF
    ):
        return "cjk"
    return None


def _median_stem_width(mask: np.ndarray) -> float | None:
    """Estimate vertical stem width from interior horizontal ink run lengths."""
    if not mask.any():
        return None
    ys = np.flatnonzero(mask.any(axis=1))
    if ys.size < 3:
        return None
    # Sample middle 50% of occupied rows to avoid horizontal crossbars at top/bottom.
    lo = int(ys[0] + 0.25 * (ys[-1] - ys[0]))
    hi = int(ys[-1] - 0.25 * (ys[-1] - ys[0])) + 1
    sub = mask[lo:hi]
    if not sub.any():
        sub = mask[ys[0] : ys[-1] + 1]
    padded = np.pad(sub, ((0, 0), (1, 1)), mode="constant", constant_values=False)
    transitions = np.diff(padded.astype(np.int8), axis=1)
    starts = np.argwhere(transitions == 1)
    ends = np.argwhere(transitions == -1)
    if starts.shape[0] == 0 or starts.shape != ends.shape:
        return None
    runs = (ends[:, 1] - starts[:, 1]).astype(np.float64)
    max_w = max(2.0, 0.55 * float(mask.shape[1]))
    valid = runs[(runs >= 1.0) & (runs <= max_w)]
    if valid.size == 0:
        valid = runs[runs >= 1.0]
    return float(np.median(valid)) if valid.size else None


def _check_new_ink_style(
    after: Window,
    vis_a: np.ndarray,
    ink_a: np.ndarray,
    depth_a: np.ndarray,
    model: _PaperModel,
    plan: EditPlan,
) -> tuple[list[Failure], list[str]]:
    failures: list[Failure] = []
    unchecked: list[str] = []
    reg = plan.registration
    h, w = after.shape

    nonspace_placements = [(ch, box) for ch, box in plan.placements if ch and not ch.isspace()]
    if not nonspace_placements:
        if plan.metrics is None and plan.new_text.strip():
            unchecked.append("unverified_style")
        return failures, unchecked

    # Even without LineMetrics, replacement boxes for non-space characters must contain visible ink.
    metrics: LineMetrics | None = plan.metrics
    if metrics is None:
        for _ch, (x0, y0, x1, y1) in nonspace_placements:
            cx0, cy0 = max(0, int(x0)), max(0, int(y0))
            cx1, cy1 = min(w, int(x1)), min(h, int(y1))
            patch_ink = ink_a[cy0:cy1, cx0:cx1] & (~reg.foreign[cy0:cy1, cx0:cx1])
            if not patch_ink.any():
                failures.append(Failure("height", "height", 0.0, 1.0, 0.0))
                break
        unchecked.append("unverified_style")
        return failures, unchecked

    rot = reg.frame.glyph_rot
    missing_style_metric = False
    bottoms: list[float] = []
    stems: list[float] = []
    all_new_ink = np.zeros((h, w), dtype=bool)

    for ch, (x0, y0, x1, y1) in nonspace_placements:
        cx0, cy0 = max(0, int(x0)), max(0, int(y0))
        cx1, cy1 = min(w, int(x1)), min(h, int(y1))
        if cx1 <= cx0 or cy1 <= cy0:
            failures.append(Failure("height", "height", 0.0, 1.0, 0.0))
            return failures, unchecked

        patch_ink = ink_a[cy0:cy1, cx0:cx1] & (~reg.foreign[cy0:cy1, cx0:cx1])
        if not patch_ink.any():
            cls0 = _char_height_class(ch)
            exp0 = (metrics.class_heights.get(cls0) if cls0 else None) or 1.0
            failures.append(Failure("height", "height", 0.0, float(exp0), 0.0))
            return failures, unchecked

        all_new_ink[cy0:cy1, cx0:cx1] |= patch_ink
        upright_patch = np.rot90(patch_ink, k=(360 - rot) // 90) if rot in (90, 180, 270) else patch_ink
        ys_u = np.flatnonzero(upright_patch.any(axis=1))
        measured_h = float(ys_u[-1] - ys_u[0] + 1)

        cls = _char_height_class(ch)
        if cls is not None:
            exp_h = metrics.class_heights.get(cls)
            if exp_h is None:
                missing_style_metric = True
            elif cls == "desc":
                x_h = metrics.class_heights.get("x")
                if x_h is not None and exp_h < 0.8 * x_h:
                    # exp_h encodes descender drop below baseline; total height is x_h + exp_h.
                    total_exp = float(x_h + exp_h)
                else:
                    total_exp = float(exp_h)
                tol_h = max(1.0, 0.08 * total_exp)
                if abs(measured_h - total_exp) > tol_h:
                    failures.append(Failure("height", "height", measured_h, total_exp, tol_h))
                    return failures, unchecked
            else:
                tol_h = max(1.0, 0.08 * float(exp_h))
                if abs(measured_h - float(exp_h)) > tol_h:
                    failures.append(Failure("height", "height", measured_h, float(exp_h), tol_h))
                    return failures, unchecked

            if cls in ("x", "cap", "asc", "digit") and reg.frame.advance == "x" and rot == 0:
                ys_w = np.flatnonzero(patch_ink.any(axis=1))
                gx_mid = 0.5 * float(cx0 + cx1)
                skew_adj = gx_mid * math.tan(reg.frame.skew) if abs(reg.frame.skew) > 1e-6 else 0.0
                bottoms.append(float(cy0 + ys_w[-1] + 1) - skew_adj)
            elif cls == "cjk" and reg.frame.advance == "y" and rot == 0:
                xs_w = np.flatnonzero(patch_ink.any(axis=0))
                bottoms.append(float(cx0) + 0.5 * float(xs_w[0] + xs_w[-1] + 1))

        sw = _median_stem_width(upright_patch)
        if sw is not None:
            stems.append(sw)

    # Baseline / column-centreline check.
    if bottoms and math.isfinite(metrics.baseline):
        ref_h = (
            metrics.class_heights.get("x")
            or metrics.class_heights.get("cap")
            or metrics.class_heights.get("cjk")
            or max(8.0, metrics.samples_per_xheight)
        )
        tol_base = max(1.0, 0.08 * float(ref_h))
        med_base = float(np.median(bottoms))
        if abs(med_base - metrics.baseline) > tol_base:
            failures.append(Failure("baseline", "baseline", med_base, float(metrics.baseline), tol_base))
            return failures, unchecked

    # Stroke width check.
    exp_stroke = metrics.stroke_v if metrics.stroke_v > 0 else metrics.stroke_h
    if stems and exp_stroke > 0:
        med_stem = float(np.median(stems))
        rel = 0.28 if metrics.samples_per_xheight < 10.0 else 0.20
        tol_s = max(1.0, rel * float(exp_stroke))
        if abs(med_stem - float(exp_stroke)) > tol_s:
            failures.append(Failure("stroke", "stroke", med_stem, float(exp_stroke), tol_s))
            return failures, unchecked

    # Core colour check on continuous-tone / MRC foreground.
    if not metrics.bilevel and metrics.color and all_new_ink.any():
        if after.kind == "mrc" and "fg" in after.layers:
            ny, nx = np.nonzero(all_new_ink)
            fg_a = _as_hwc(after.layers["fg"]).astype(np.float32)
            fy, fx = _window_coords_to_layer(
                nx, ny, fg_a.shape[:2], after.layer_to_window.get("fg", _IDENTITY_AFFINE)
            )
            meas_col = np.median(fg_a[fy, fx], axis=0)
        else:
            vals_d = depth_a[all_new_ink]
            p70 = float(np.percentile(vals_d, 70)) if vals_d.size >= 4 else 0.0
            core_new = all_new_ink & (depth_a >= max(model.ink_threshold, p70))
            if not core_new.any():
                core_new = all_new_ink
            meas_col = np.median(vis_a[core_new], axis=0)
        exp_col = np.asarray(metrics.color, dtype=np.float32)
        dist_col = _colour_distance(meas_col, exp_col)
        if exp_col.size >= 3 and meas_col.size >= 3:
            tol_col = max(12.0, float(metrics.color_spread) + 4.0)
        else:
            tol_col = max(18.0, float(metrics.color_spread) + 6.0)
        if dist_col > tol_col:
            failures.append(Failure("colour", "colour", dist_col, 0.0, tol_col))
            return failures, unchecked

    # Serif / pitch re-classification requires T2 scanreg.line_metrics on `after`.
    if missing_style_metric or metrics.serif is not None or metrics.mono is not None:
        unchecked.append("unverified_style")

    return failures, unchecked


def check(before: Window, after: Window, plan: EditPlan) -> Verdict:
    """Return the gate verdict for one scan operation."""
    reg = plan.registration
    permitted = np.asarray(plan.permitted, dtype=bool)
    if before.shape != after.shape or permitted.shape != before.shape or set(before.layers) != set(after.layers):
        return Verdict(
            ok=False,
            failures=(Failure("exterior", "exterior", 1.0, 0.0, 0.0),),
            retry_knob=None,
            unchecked=(),
        )

    model = _build_paper_model(before, reg)
    vis_b, ink_b, depth_b = _ink_mask_and_depth(before, model)
    vis_a, ink_a, depth_a = _ink_mask_and_depth(after, model)
    new_box_union = _placements_mask(before.shape, plan.placements)

    failures: list[Failure] = []
    unchecked: list[str] = []

    failures.extend(_check_exterior(before, after, permitted, reg))
    failures.extend(_check_foreign(before, after, vis_b, vis_a, ink_b, ink_a, model, reg))
    failures.extend(
        _check_moved(before, after, vis_b, vis_a, ink_b, ink_a, depth_b, depth_a, model, plan, new_box_union)
    )
    failures.extend(_check_residual_own(before, ink_a, depth_b, depth_a, model, plan, new_box_union))

    style_failures, style_unchecked = _check_new_ink_style(after, vis_a, ink_a, depth_a, model, plan)
    failures.extend(style_failures)
    unchecked.extend(style_unchecked)

    failures.extend(_check_hidden_text(before, after, plan))

    # Terminal failures (exterior, foreign, moved, hidden_text) forbid retries.
    retry_knob: str | None = None
    if failures and all(f.metric in _TUNABLE_KNOBS for f in failures):
        retry_knob = _TUNABLE_KNOBS[failures[0].metric]

    dedup_unchecked = tuple(dict.fromkeys(unchecked))
    return Verdict(
        ok=len(failures) == 0,
        failures=tuple(failures),
        retry_knob=retry_knob,
        unchecked=dedup_unchecked,
    )
