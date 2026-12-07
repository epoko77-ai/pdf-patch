"""Closed-loop scan edit gate (R40 M5, owned by implementer B).

Pure NumPy verification of a re-decoded post-edit ``Window`` against the pre-edit ``Window``
and ``EditPlan`` invariants. Never opens a PDF and never imports ``tools/acceptance`` or any
product writer module.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from contextvars import ContextVar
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
_STEM_CHARS = frozenset("BDEFHIJKLMNPRTbdfhijklmnpqrt14")
# The stock selector binds its per-placement source evidence only for the
# current edit. An independent scan gate and an edit without evidence retain
# the existing verdict and serialization.
stroke_target_provider = ContextVar("scan_stroke_target_provider", default=None)
stroke_layout_observer = ContextVar("scan_stroke_layout_observer", default=None)
size_observer = ContextVar("scan_size_observer", default=None)

_TUNABLE_KNOBS: dict[str, str] = {
    "height": "size",
    "stroke": "weight",
    "colour": "weight",
    "residual": "erase",
    "baseline": "shift",
}


@dataclass(frozen=True)
class _PaperModel:
    """Frozen source-window paper, noise, and ink/ghost contrast thresholds from untouched controls."""

    paper: np.ndarray          # float32 (C,)
    ink_sign: np.ndarray       # float32 (C,) +1 when ink > paper, -1 when ink < paper
    noise: float               # scalar MAD-derived sigma on untouched control paper
    paper_p99: float           # 99th percentile deviation on untouched control paper
    ring_max: float            # max DCT/wavelet ringing near untouched source ink (0 on lossless)
    ink_threshold: float       # contrast threshold separating foreground glyph strokes from paper
    ghost_threshold: float     # contrast threshold above which leftover ink/ghost on erased paper fails
    bilevel_high_is_ink: bool  # polarity for non-bool 1-bit arrays


def _failure_dict(f: Failure) -> dict[str, object]:
    return {
        "code": f.code,
        "metric": f.metric,
        "measured": None if f.measured is None else float(f.measured),
        "expected": None if f.expected is None else float(f.expected),
        "tolerance": None if f.tolerance is None else float(f.tolerance),
    }


def verdict_dict(
    verdict: Verdict | Sequence[Verdict] | None = None,
    *,
    status: str | None = None,
    unchecked: Iterable[str] = (),
    error: str | None = None,
) -> dict[str, object]:
    """Serialize one ``Verdict`` (or sequence of per-window verdicts, or non-run status) to a plain dict."""
    extra_unchecked = [str(u) for u in unchecked if u]
    if isinstance(verdict, Verdict):
        verdicts: tuple[Verdict, ...] | None = (verdict,)
    elif verdict is None:
        verdicts = None
    else:
        seq = tuple(verdict)
        verdicts = seq if seq else None

    if verdicts is None:
        eff_status = status or "unchecked"
        unchecked_list = list(dict.fromkeys(extra_unchecked))
        if not unchecked_list and eff_status in ("no_plan", "unchecked"):
            unchecked_list = [eff_status]
        out: dict[str, object] = {
            "status": eff_status,
            "ok": None,
            "failures": [],
            "unchecked": unchecked_list,
            "retry_knob": None,
        }
        if error is not None:
            out["error"] = str(error)
        return out

    all_failures = [f for v in verdicts for f in v.failures]
    serialized_failures = [_failure_dict(f) for f in all_failures]
    unchecked_list = list(
        dict.fromkeys([*(u for v in verdicts for u in v.unchecked), *extra_unchecked])
    )
    ok = all(bool(v.ok) for v in verdicts) and len(serialized_failures) == 0
    eff_status = status or ("failed" if not ok else ("unchecked" if unchecked_list else "ok"))
    retry_knob: str | None = None
    if not ok and all_failures and all(f.metric in _TUNABLE_KNOBS for f in all_failures):
        retry_knob = next(
            (v.retry_knob for v in verdicts if v.retry_knob is not None),
            _TUNABLE_KNOBS[all_failures[0].metric],
        )
    out = {
        "status": eff_status,
        "ok": ok,
        "failures": serialized_failures,
        "unchecked": unchecked_list,
        "retry_knob": retry_knob,
    }
    readings = [item for v in verdicts for item in getattr(v, "stroke_readback", ())]
    if readings:
        out["stroke_readback"] = readings
    if error is not None:
        out["error"] = str(error)
    return out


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
    """Exact Chebyshev (8-connected square) binary dilation in O(H*W) pure NumPy."""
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


def _binary_erode(mask: np.ndarray, radius: int) -> np.ndarray:
    """Exact Chebyshev binary erosion (treats out-of-bounds as False)."""
    if radius <= 0 or not mask.any():
        return mask.copy()
    k = 2 * radius + 1
    area = k * k
    h, w = mask.shape
    padded = np.zeros((h + 2 * radius + 1, w + 2 * radius + 1), dtype=np.int32)
    padded[1 : h + 2 * radius + 1, 1 : w + 2 * radius + 1] = np.pad(
        mask.astype(np.int32), radius, mode="constant", constant_values=0
    )
    cs = padded.cumsum(axis=0).cumsum(axis=1)
    sums = cs[k:, k:] - cs[:-k, k:] - cs[k:, :-k] + cs[:-k, :-k]
    return sums == area


def _connected_areas_8(mask):
    """Yield the area of each 8-connected native ink component."""
    if not mask.any():
        return
    visited = np.zeros(mask.shape, dtype=bool)
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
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
        yield area


def _max_connected_area_8(mask: np.ndarray) -> int:
    return max(_connected_areas_8(mask), default=0)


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


def _ciede2000_batch(rgb1: np.ndarray, rgb2: np.ndarray) -> np.ndarray:
    """Vectorized CIEDE2000 colour difference on paired ``(..., C)`` arrays (1-ch gray or 3-ch RGB)."""
    c1 = np.asarray(rgb1, dtype=np.float64)
    c2 = np.asarray(rgb2, dtype=np.float64)
    if c1.ndim == 1:
        c1 = c1[None, :]
    if c2.ndim == 1:
        c2 = c2[None, :]
    if c1.shape[-1] == 1:
        c1 = np.repeat(c1, 3, axis=-1)
    else:
        c1 = c1[..., :3]
    if c2.shape[-1] == 1:
        c2 = np.repeat(c2, 3, axis=-1)
    else:
        c2 = c2[..., :3]

    lab1 = _srgb_to_lab(c1)
    lab2 = _srgb_to_lab(c2)
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]

    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    C_bar = 0.5 * (C1 + C2)
    C_bar7 = C_bar**7
    G = 0.5 * (1.0 - np.sqrt(C_bar7 / (C_bar7 + 25.0**7)))
    a1p = (1.0 + G) * a1
    a2p = (1.0 + G) * a2
    C1p = np.hypot(a1p, b1)
    C2p = np.hypot(a2p, b2)

    h1p = np.where(C1p < 1e-12, 0.0, np.degrees(np.arctan2(b1, a1p)) % 360.0)
    h2p = np.where(C2p < 1e-12, 0.0, np.degrees(np.arctan2(b2, a2p)) % 360.0)

    dLp = L2 - L1
    dCp = C2p - C1p
    prod_c = C1p * C2p
    dh = h2p - h1p
    dh = np.where(dh > 180.0, dh - 360.0, np.where(dh < -180.0, dh + 360.0, dh))
    dhp = np.where(prod_c < 1e-12, 0.0, dh)
    dHp = 2.0 * np.sqrt(np.maximum(0.0, prod_c)) * np.sin(np.radians(0.5 * dhp))

    Lp_bar = 0.5 * (L1 + L2)
    Cp_bar = 0.5 * (C1p + C2p)
    sum_h = h1p + h2p
    hp_far = np.where(sum_h < 360.0, 0.5 * (sum_h + 360.0), 0.5 * (sum_h - 360.0))
    hp_bar = np.where(
        prod_c < 1e-12,
        sum_h,
        np.where(np.abs(h1p - h2p) <= 180.0, 0.5 * sum_h, hp_far),
    )

    T = (
        1.0
        - 0.17 * np.cos(np.radians(hp_bar - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * hp_bar))
        + 0.32 * np.cos(np.radians(3.0 * hp_bar + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * hp_bar - 63.0))
    )
    dtheta = 30.0 * np.exp(-(((hp_bar - 275.0) / 25.0) ** 2))
    Cp_bar7 = Cp_bar**7
    RC = 2.0 * np.sqrt(Cp_bar7 / (Cp_bar7 + 25.0**7))
    lp_50_sq = (Lp_bar - 50.0) ** 2
    SL = 1.0 + (0.015 * lp_50_sq) / np.sqrt(20.0 + lp_50_sq)
    SC = 1.0 + 0.045 * Cp_bar
    SH = 1.0 + 0.015 * Cp_bar * T
    RT = -np.sin(np.radians(2.0 * dtheta)) * RC

    vL = dLp / SL
    vC = dCp / SC
    vH = dHp / SH
    return np.sqrt(np.maximum(0.0, vL * vL + vC * vC + vH * vH + RT * vC * vH))


def _ciede2000(rgb1: np.ndarray, rgb2: np.ndarray) -> float:
    """Scalar CIEDE2000 colour difference between two 1-ch or 3-ch colours."""
    return float(_ciede2000_batch(np.asarray(rgb1).reshape(1, -1), np.asarray(rgb2).reshape(1, -1))[0])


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


def _line_band_mask(shape: tuple[int, int], reg: Registration, pad_px: int = 0) -> np.ndarray:
    """Boolean mask of the edited line band (expanded by ``pad_px`` along the cross axis)."""
    h, w = shape
    mask = np.zeros((h, w), dtype=bool)
    lo = max(0, int(reg.band[0]) - pad_px)
    hi = int(reg.band[1]) + pad_px
    if reg.frame.advance == "x":
        hi = min(h, hi)
        if hi > lo:
            mask[lo:hi, :] = True
    else:
        hi = min(w, hi)
        if hi > lo:
            mask[:, lo:hi] = True
    return mask


def _build_paper_model(before: Window, reg: Registration, permitted: np.ndarray) -> _PaperModel:
    raw_ink = before.layers[before.ink_layer]
    high_is_ink = _bilevel_polarity(raw_ink, reg)
    vis, explicit_ink = _composite_visible(before, high_is_ink)

    # Prefer untouched control paper outside both the plan footprint and the edited line band.
    near_edit = _binary_dilate(permitted, 8) | _line_band_mask(before.shape, reg, pad_px=4)
    base_paper = (reg.labels == 0) & (~reg.foreign)
    ctrl_paper = base_paper & (~near_edit)
    if int(ctrl_paper.sum()) < 32:
        ctrl_paper = base_paper & (~permitted)
    if not ctrl_paper.any():
        ctrl_paper = base_paper if base_paper.any() else (~reg.own & ~reg.foreign)

    if ctrl_paper.any():
        paper_samples = vis[ctrl_paper]
        paper = np.median(paper_samples, axis=0).astype(np.float32)
        dev = np.max(np.abs(paper_samples - paper[None, :]), axis=1)
        mad = float(np.median(dev))
        noise = float(mad / 0.6745) if mad > 0 else 0.0
        paper_p99 = float(np.percentile(dev, 99)) if dev.size else 0.0
    else:
        paper = np.full((vis.shape[2],), 255.0, dtype=np.float32)
        noise = 0.0
        paper_p99 = 0.0

    if explicit_ink is not None:
        return _PaperModel(
            paper=paper,
            ink_sign=np.full((vis.shape[2],), -1.0, dtype=np.float32),
            noise=0.0,
            paper_p99=0.0,
            ring_max=0.0,
            ink_threshold=127.5,
            ghost_threshold=127.5,
            bilevel_high_is_ink=high_is_ink,
        )

    ink_ref = reg.own if reg.own.any() else (reg.labels > 0)
    if ink_ref.any():
        ink_med = np.median(vis[ink_ref], axis=0).astype(np.float32)
        ink_sign = np.where(ink_med >= paper, 1.0, -1.0).astype(np.float32)
        ink_depths = np.max(np.abs(vis[ink_ref] - paper[None, :]), axis=1)
        peak = float(np.percentile(ink_depths, 90)) if ink_depths.size else 60.0
    else:
        ink_sign = np.where(paper < 128.0, 1.0, -1.0).astype(np.float32)
        peak = 60.0

    ring_max = 0.0
    if before.lossy:
        untouched_ink = (reg.labels > 0) & (~_binary_dilate(permitted, 16))
        if untouched_ink.any():
            ring_collar = _binary_dilate(untouched_ink, 6) & (~untouched_ink) & (~_binary_dilate(permitted, 16)) & (~reg.foreign)
            if int(ring_collar.sum()) >= 8:
                ring_dev = np.max(np.maximum(0.0, (vis[ring_collar] - paper[None, :]) * ink_sign[None, :]), axis=1)
                ring_max = float(min(16.0, ring_dev.max()))

    # Ink threshold separates solid strokes from paper; ghost threshold comes strictly from
    # untouched control paper noise so a 17-level ghost on erased paper always fails.
    ink_thr = max(6.0, 4.5 * noise, min(24.0, 0.22 * peak))
    if not before.lossy:
        ghost_thr = max(3.5, 4.5 * noise, 1.35 * paper_p99)
    else:
        ghost_thr = max(8.0, 5.0 * noise, 1.75 * paper_p99)
    return _PaperModel(
        paper=paper,
        ink_sign=ink_sign,
        noise=noise,
        paper_p99=paper_p99,
        ring_max=ring_max,
        ink_threshold=ink_thr,
        ghost_threshold=ghost_thr,
        bilevel_high_is_ink=high_is_ink,
    )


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


def _measure_untouched_source_controls(
    b_arr: np.ndarray,
    l_perm: np.ndarray,
    near_mcu: np.ndarray,
    l_band: np.ndarray,
    l_labels_pos: np.ndarray,
    l_foreign: np.ndarray,
) -> tuple[float, float]:
    """Measure ``(sigma_paper_src, edge_ring_p99_src)`` strictly on untouched ``before`` controls."""
    b_f = b_arr.astype(np.float32)
    untouched = (~near_mcu) & (~l_band)
    paper_ctrl = untouched & (~l_labels_pos) & (~l_foreign)
    if int(paper_ctrl.sum()) < 32:
        paper_ctrl = (~near_mcu) & (~l_labels_pos) & (~l_foreign)
    if int(paper_ctrl.sum()) < 16:
        paper_ctrl = (~l_perm) & (~l_labels_pos) & (~l_foreign)

    sigma_paper = 0.0
    paper_med = np.full((b_f.shape[2],), 255.0, dtype=np.float32)
    if paper_ctrl.any():
        p_vals = b_f[paper_ctrl]
        paper_med = np.median(p_vals, axis=0)
        dev = np.max(np.abs(p_vals - paper_med[None, :]), axis=1)
        mad = float(np.median(dev))
        sigma_paper = mad / 0.6745 if mad > 0 else 0.0
        if b_f.shape[1] > 1:
            gx = np.max(np.abs(np.diff(b_f, axis=1)), axis=2)
            p_gx = gx[paper_ctrl[:, :-1] & paper_ctrl[:, 1:]]
            if p_gx.size >= 8:
                sigma_paper = max(sigma_paper, float(np.median(p_gx)) / 0.954)

    # Measure source DCT/wavelet ringing on paper samples adjacent (1..6 px) to untouched source ink.
    untouched_ink = l_labels_pos & (~near_mcu)
    ring_p99 = 0.0
    if untouched_ink.any():
        ring_collar = _binary_dilate(untouched_ink, 6) & (~untouched_ink) & (~near_mcu) & (~l_foreign)
        if int(ring_collar.sum()) >= 8:
            ring_dev = np.max(np.abs(b_f[ring_collar] - paper_med[None, :]), axis=1)
            ring_p99 = float(np.percentile(ring_dev, 98))
    return float(min(sigma_paper, 8.0)), float(min(ring_p99, 16.0))


def _check_tail(before, plan, ink_after):
    """Read back the same whole native words, their signed vectors and paper gaps."""
    tail = plan.tail
    if tail is None:
        return []
    reg = plan.registration
    moves = {m.cluster: m.shift for m in plan.moves}
    clusters = {c.bbox: (i, c) for i,c in enumerate(reg.clusters) if c.kind == "peer"}
    previous = None
    for word, printed, step in zip(tail.words, tail.printed or tail.words, tail.shifts):
        box = word.in_window(before.origin)
        found = clusters.get(box)
        vector = step, round(step*tail.slope)
        if found is None or moves.get(found[0], (0, 0)) != vector:
            return [Failure("neighbour_risk", "tail_vector", None, float(step), 0.)]
        if previous is not None:
            gap = printed.x0+step-previous
            if gap < tail.floor:
                return [Failure("neighbour_risk", "word_gap", float(gap), float(tail.floor), 0.)]
        previous = printed.x1+step
        if before.kind == "bilevel":
            l,t,r,b = box
            dx,dy = vector
            actual = ink_after[t+dy:b+dy, l+dx:r+dx]
            # A nonrectangular source mask can straddle protected, stationary
            # specks on paper. They must remain bit-exact at their old positions.
            stationary = reg.foreign[t+dy:b+dy, l+dx:r+dx]
            if not np.array_equal(actual, found[1].mask | stationary):
                return [Failure("neighbour_risk", "tail_ink", None, 0., 0.)]
    return []


def _check_plan_and_clusters(
    before: Window,
    ink_b: np.ndarray,
    depth_b: np.ndarray,
    model: _PaperModel,
    plan: EditPlan,
    permitted: np.ndarray,
    new_box_union: np.ndarray,
) -> list[Failure]:
    """Verify ``plan.permitted``, ``plan.moves``, and ``reg.clusters`` against source ink and line band."""
    reg = plan.registration
    h, w = before.shape
    adv = reg.frame.advance
    cross_len = h if adv == "x" else w
    adv_len = w if adv == "x" else h

    # 1. Establish reference target/glyph cross-axis height so a plan cannot inflate band to cover multiple lines.
    ref_heights: list[float] = []
    if reg.own.any():
        oys, oxs = np.nonzero(reg.own)
        ref_heights.append(float((oys.max() - oys.min() + 1) if adv == "x" else (oxs.max() - oxs.min() + 1)))
    sn_h = (reg.snapped[3] - reg.snapped[1]) if adv == "x" else (reg.snapped[2] - reg.snapped[0])
    if sn_h > 0:
        ref_heights.append(float(sn_h))
    for ch, (x0, y0, x1, y1) in plan.placements:
        if ch and not ch.isspace():
            ph = (y1 - y0) if adv == "x" else (x1 - x0)
            if ph > 0:
                ref_heights.append(float(ph))
    ref_h = float(np.median(ref_heights)) if ref_heights else max(8.0, float(reg.band[1] - reg.band[0]))
    ref_h = max(6.0, ref_h)

    b0, b1 = int(reg.band[0]), int(reg.band[1])
    glyph_slope = math.tan(reg.frame.skew)
    tail_slope = plan.tail.slope if plan.tail is not None else glyph_slope
    skew_drop = max(abs(tail_slope), abs(glyph_slope)) * float(adv_len)
    max_band_span = max(48.0, 3.2 * ref_h + skew_drop + 12.0)
    if b1 < b0 or float(b1 - b0) > max_band_span:
        return [Failure("exterior_damage", "permitted", float(b1 - b0), ref_h, max_band_span)]

    cross_pad = max(6, int(math.ceil(0.65 * ref_h)))
    env_lo = max(0, b0 - cross_pad)
    env_hi = min(cross_len, b1 + cross_pad)

    # 2. Validate every own/peer cluster bbox, line-band membership, and whole-component closure in source ink.
    for cl in reg.clusters:
        x0, y0, x1, y1 = cl.bbox
        cmask = np.asarray(cl.mask, dtype=bool)
        if x0 < 0 or y0 < 0 or x1 > w or y1 > h or x1 <= x0 or y1 <= y0 or cmask.shape != (y1 - y0, x1 - x0):
            code = "neighbour_risk" if cl.kind == "peer" else "ambiguous_target"
            return [Failure(code, "cluster_mask", 0.0, 1.0, 0.0)]
        if cl.kind not in ("own", "peer") or not cmask.any():
            continue

        c_lo, c_hi = (y0, y1) if adv == "x" else (x0, x1)
        if c_lo < env_lo or c_hi > env_hi:
            code = "neighbour_risk" if cl.kind == "peer" else "exterior_damage"
            return [Failure(code, "cluster_mask", float(max(env_lo - c_lo, c_hi - env_hi)), 0.0, float(cross_pad))]

        win_cmask = np.zeros((h, w), dtype=bool)
        win_cmask[y0:y1, x0:x1] = cmask

        if before.kind in ("bilevel", "mrc"):
            core_closure_ink = ink_b & (~reg.foreign)
        else:
            sub_vals = depth_b[win_cmask]
            cl_peak = float(np.percentile(sub_vals, 90)) if sub_vals.size else 0.0
            clos_thr = max(model.ink_threshold, 0.32 * cl_peak)
            core_closure_ink = (depth_b >= clos_thr) & (~reg.foreign)

        inside_core = win_cmask & core_closure_ink
        if not inside_core.any() and not (win_cmask & ink_b).any():
            code = "neighbour_risk" if cl.kind == "peer" else "ambiguous_target"
            return [Failure(code, "cluster_mask", 0.0, 1.0, 0.0)]

        # A whole-component mask has zero 8-adjacent source core ink pixels immediately outside it.
        severed = _binary_dilate(inside_core, 1) & core_closure_ink & (~win_cmask)
        severed_cnt = int(severed.sum())
        sever_tol = 1 if (before.lossy and before.kind not in ("bilevel", "mrc")) else 0
        if severed_cnt > sever_tol:
            code = "neighbour_risk" if cl.kind == "peer" else "ambiguous_target"
            return [Failure(code, "cluster_mask", float(severed_cnt), 0.0, float(sever_tol))]

    # 3. Validate moves stay on the same line (shift along advance axis + baseline skew) and collect footprints.
    tail_boxes = {word.in_window(before.origin) for word in plan.tail.words} if plan.tail else set()
    move_src_union = np.zeros((h, w), dtype=bool)
    move_dst_union = np.zeros((h, w), dtype=bool)
    for mv in plan.moves:
        if not (0 <= mv.cluster < len(reg.clusters)):
            return [Failure("neighbour_risk", "moved", 0.0, 1.0, 0.0)]
        cl = reg.clusters[mv.cluster]
        if cl.kind != "peer":
            return [Failure("neighbour_risk", "moved", 0.0, 1.0, 0.0)]
        dx, dy = int(mv.shift[0]), int(mv.shift[1])
        d_adv = dx if adv == "x" else dy
        d_cross = dy if adv == "x" else dx
        exp_cross = float(d_adv) * (tail_slope if cl.bbox in tail_boxes else glyph_slope)
        tol_cross = max(2.0, 1.5 + 0.03 * abs(float(d_adv)))
        if abs(float(d_cross) - exp_cross) > tol_cross:
            return [Failure("exterior_damage", "permitted", abs(float(d_cross) - exp_cross), 0.0, tol_cross)]

        x0, y0, x1, y1 = cl.bbox
        dst_lo, dst_hi = (y0 + dy, y1 + dy) if adv == "x" else (x0 + dx, x1 + dx)
        if dst_lo < env_lo or dst_hi > env_hi:
            return [
                Failure(
                    "exterior_damage",
                    "permitted",
                    float(max(env_lo - dst_lo, dst_hi - env_hi)),
                    0.0,
                    float(cross_pad),
                )
            ]

        ry, rx = np.nonzero(cl.mask)
        sy, sx = y0 + ry, x0 + rx
        keep = ~reg.foreign[sy, sx]
        sy, sx = sy[keep], sx[keep]
        move_src_union[sy, sx] = True
        ty, tx = sy + dy, sx + dx
        ok = (tx >= 0) & (tx < w) & (ty >= 0) & (ty < h)
        move_dst_union[ty[ok], tx[ok]] = True

    # 4. Validate plan.permitted lies within (own_slot | placements | move footprints) + coarse-layer collar, inside band.
    max_scale = max(
        (
            max(abs(m[0]) + abs(m[2]), abs(m[1]) + abs(m[3]))
            for m in before.layer_to_window.values()
        ),
        default=1.0,
    )
    perm_margin = max(3, int(math.ceil(max_scale)) + 2)
    own_slot = reg.own.copy()
    if reg.own.any():
        oys, oxs = np.nonzero(reg.own)
        own_slot[int(oys.min()) : int(oys.max()) + 1, int(oxs.min()) : int(oxs.max()) + 1] = True
    expected_support = own_slot | move_src_union | move_dst_union | new_box_union
    allowed_perm = _binary_dilate(expected_support, perm_margin)

    band_env_mask = np.zeros((h, w), dtype=bool)
    p_lo = max(0, env_lo - perm_margin)
    p_hi = min(cross_len, env_hi + perm_margin)
    if adv == "x":
        band_env_mask[p_lo:p_hi, :] = True
    else:
        band_env_mask[:, p_lo:p_hi] = True
    allowed_perm &= band_env_mask

    excess_perm = permitted & (~allowed_perm)
    if excess_perm.any():
        return [Failure("exterior_damage", "permitted", float(excess_perm.sum()), 0.0, 0.0)]
    return []


def _check_exterior(before: Window, after: Window, permitted: np.ndarray, reg: Registration) -> list[Failure]:
    failures: list[Failure] = []
    win_band = _line_band_mask(before.shape, reg, pad_px=6)
    win_labels_pos = reg.labels > 0

    for lname, b_raw in before.layers.items():
        a_raw = after.layers[lname]
        b_arr = _as_hwc(b_raw)
        a_arr = _as_hwc(a_raw)
        if b_arr.shape != a_arr.shape:
            failures.append(Failure("exterior_damage", "exterior", 1.0, 0.0, 0.0))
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
                failures.append(Failure("exterior_damage", "exterior", float(changed), 0.0, 0.0))
                return failures
            continue

        abs_diff = np.max(np.abs(a_arr.astype(np.float32) - b_arr.astype(np.float32)), axis=2)
        if lossless_layer:
            changed = int((abs_diff[ext] > 0.0).sum())
            if changed > 0:
                failures.append(Failure("exterior_damage", "exterior", float(changed), 0.0, 0.0))
                return failures
            continue

        # Lossy layer: tolerances come STRICTLY from untouched source controls in `before`,
        # never from `abs_diff` on the samples under test.
        near_mcu = _binary_dilate(l_perm, 16)
        inner_mcu = _binary_dilate(l_perm, 8)
        l_band = _window_mask_to_layer(win_band, b_arr.shape[:2], l2w)
        l_labels_pos = _window_mask_to_layer(win_labels_pos, b_arr.shape[:2], l2w)
        l_foreign = _window_mask_to_layer(reg.foreign, b_arr.shape[:2], l2w)

        sigma_src, ring_src = _measure_untouched_source_controls(
            b_arr, l_perm, near_mcu, l_band, l_labels_pos, l_foreign
        )

        # 1. Far exterior (>16 samples from permitted): capped small bound + zero connected changed blobs.
        far_ext = ext & (~near_mcu)
        if far_ext.any():
            far_tol = min(8.0, max(4.0, 3.0 + 3.0 * sigma_src))
            far_p99_tol = min(4.0, max(2.0, 2.0 * sigma_src))
            far_diffs = abs_diff[far_ext]
            far_max = float(far_diffs.max())
            if far_max > far_tol:
                failures.append(Failure("exterior_damage", "exterior", far_max, 0.0, far_tol))
                return failures
            far_p99 = float(np.percentile(far_diffs, 99))
            if far_p99 > far_p99_tol:
                failures.append(Failure("exterior_damage", "exterior", far_p99, 0.0, far_p99_tol))
                return failures
            speck_thr = max(3.0, 2.5 * sigma_src)
            far_blob_mask = far_ext & (abs_diff > speck_thr)
            if far_blob_mask.any():
                blob_area = _max_connected_area_8(far_blob_mask)
                if blob_area >= 6:
                    failures.append(Failure("exterior_damage", "exterior", float(blob_area), 0.0, 5.0))
                    return failures

        # 2. Outer MCU collar (8 < dist <= 16, 4:2:0 chroma subsampling zone).
        outer_collar = ext & near_mcu & (~inner_mcu)
        if outer_collar.any():
            outer_tol = min(12.0, max(6.0, 4.0 + 3.0 * sigma_src + 0.6 * ring_src))
            outer_max = float(abs_diff[outer_collar].max())
            if outer_max > outer_tol:
                failures.append(Failure("exterior_damage", "exterior", outer_max, 0.0, outer_tol))
                return failures

        # 3. Inner straddling 8x8 DCT MCU collar (0 < dist <= 8): bounded by untouched source edge ringing.
        inner_collar = ext & inner_mcu
        if inner_collar.any():
            inner_tol = min(22.0, max(8.0, 6.0 + 3.0 * sigma_src + 1.25 * ring_src))
            inner_max = float(abs_diff[inner_collar].max())
            if inner_max > inner_tol:
                failures.append(Failure("exterior_damage", "exterior", inner_max, 0.0, inner_tol))
                return failures
    return failures


def _check_foreign(
    before: Window,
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


def _erased_ghost_violation(
    mask: np.ndarray,
    vis_a: np.ndarray,
    ink_a: np.ndarray,
    model: _PaperModel,
    lossy: bool,
) -> tuple[float, float] | None:
    """Return ``(measured, tolerance)`` if erased ``mask`` retains ghost ink above paper noise."""
    if not mask.any():
        return None
    # Signed contrast in the ink direction (bright Gibbs overshoot on white paper is not dark ghost ink).
    signed_depth = np.max(
        np.maximum(0.0, (vis_a - model.paper[None, None, :]) * model.ink_sign[None, None, :]),
        axis=2,
    )
    if lossy and model.ring_max > 0.0 and ink_a.any():
        near_new_ink = _binary_dilate(ink_a, 6)
        ring_tol = max(model.ghost_threshold, min(15.5, 2.5 + model.ring_max))
        tol_map = np.where(near_new_ink, ring_tol, model.ghost_threshold)
        ghost_px = mask & (signed_depth > tol_map)
        eff_tol = float(ring_tol if (ghost_px & near_new_ink).any() else model.ghost_threshold)
    else:
        ghost_px = mask & (signed_depth > model.ghost_threshold)
        eff_tol = model.ghost_threshold
    if not ghost_px.any():
        return None
    peak_ghost = float(signed_depth[ghost_px].max())
    single_cap = (
        min(16.5, max(12.5, eff_tol + 3.0))
        if lossy
        else max(6.0, eff_tol * 1.45)
    )
    if peak_ghost > single_cap:
        return (peak_ghost, eff_tol)
    conn = _max_connected_area_8(ghost_px)
    min_conn = 3 if lossy else 2
    if conn >= min_conn:
        return (peak_ghost, eff_tol)
    return None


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
    moved_src_masks: list[tuple[Box, np.ndarray]] = []

    for mv in plan.moves:
        if not (0 <= mv.cluster < len(reg.clusters)):
            return [Failure("neighbour_risk", "moved", 0.0, 1.0, 0.0)]
        cl = reg.clusters[mv.cluster]
        x0, y0, x1, y1 = cl.bbox
        dx, dy = int(mv.shift[0]), int(mv.shift[1])
        cmask = np.asarray(cl.mask, dtype=bool)
        if cmask.shape != (y1 - y0, x1 - x0):
            return [Failure("neighbour_risk", "moved", 0.0, 1.0, 0.0)]
        active_local = cmask & (~reg.foreign[y0:y1, x0:x1])
        if not active_local.any():
            continue

        ry, rx = np.nonzero(active_local)
        dst_y = y0 + dy + ry
        dst_x = x0 + dx + rx
        in_bounds = (dst_x >= 0) & (dst_x < w) & (dst_y >= 0) & (dst_y < h)
        if not bool(in_bounds.all()):
            recall = float(in_bounds.mean())
            return [Failure("neighbour_risk", "moved", recall, 1.0, 0.0)]

        moved_dst_union[dst_y, dst_x] = True
        moved_src_masks.append((cl.bbox, active_local))

        if before.kind in ("bilevel", "mrc"):
            src_bits = ink_b[y0 + ry, x0 + rx]
            dst_bits = ink_a[dst_y, dst_x]
            if not np.array_equal(src_bits, dst_bits):
                acc = float(np.mean(src_bits == dst_bits))
                return [Failure("neighbour_risk", "moved", acc, 1.0, 0.0)]

            # MRC foreground per-sample colour equality under moved ink (not median).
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
                    de_fg = _ciede2000_batch(fg_b[fby, fbx], fg_a[fay, fax])
                    if not before.lossy:
                        p95_fg = float(np.percentile(de_fg, 95))
                        max_fg = float(de_fg.max())
                        if p95_fg > 3.0 or max_fg >= 12.0:
                            meas = max_fg if max_fg >= 12.0 else p95_fg
                            tol_fg = 12.0 if max_fg >= 12.0 else 3.0
                            return [Failure("neighbour_risk", "moved_colour", meas, 0.0, tol_fg)]
                    else:
                        p90_fg = float(np.percentile(de_fg, 90))
                        if p90_fg >= 12.0:
                            return [Failure("neighbour_risk", "moved_colour", p90_fg, 0.0, 12.0)]
        else:
            # Continuous-tone gray or RGB: per-sample coverage AND per-sample core CIEDE2000.
            sub_depth_b = depth_b[y0:y1, x0:x1]
            vals = sub_depth_b[active_local]
            peak = float(np.percentile(vals, 90)) if vals.size else 0.0
            core_thr = max(model.ink_threshold, 0.35 * peak)
            core_local = active_local & (sub_depth_b >= core_thr)
            if not core_local.any():
                core_local = active_local & ink_b[y0:y1, x0:x1]
            if not core_local.any():
                continue

            cry, crx = np.nonzero(core_local)
            c_sy, c_sx = y0 + cry, x0 + crx
            c_dy, c_dx = c_sy + dy, c_sx + dx

            # 1. Per-sample shape / coverage check: neither holes nor partial fades may pass.
            src_d = depth_b[c_sy, c_sx]
            dst_d = depth_a[c_dy, c_dx]
            present_dst = dst_d >= model.ink_threshold
            recall = float(present_dst.mean())
            if not before.lossy:
                if recall < 1.0:
                    return [Failure("neighbour_risk", "moved", recall, 1.0, 0.0)]
                # Per-sample coverage conservation on lossless transplant.
                cov_drop = src_d - dst_d
                cov_tol = max(6.0, 3.5 * model.noise, 0.12 * peak)
                if float(cov_drop.max()) > cov_tol:
                    return [Failure("neighbour_risk", "moved_colour", float(cov_drop.max()), 0.0, cov_tol)]
            else:
                missing_patch = np.zeros(core_local.shape, dtype=bool)
                faded_or_missing = (~present_dst) | (dst_d < 0.65 * src_d)
                missing_patch[cry[faded_or_missing], crx[faded_or_missing]] = True
                max_hole = _max_connected_area_8(missing_patch)
                keep_ratio = float(np.mean(~faded_or_missing))
                if keep_ratio < 0.95 or max_hole >= 2:
                    metric = "moved" if recall < 0.96 else "moved_colour"
                    return [Failure("neighbour_risk", metric, keep_ratio, 1.0, 0.05)]

            # 2. Per-sample core colour check (CIEDE2000 < 12 on core samples; exact interior on lossless).
            interior_local = _binary_erode(active_local, 1)
            strong_local = active_local & (
                (sub_depth_b >= max(model.ink_threshold, 0.50 * peak)) | interior_local
            )
            if not strong_local.any():
                strong_local = core_local
            sry, srx = np.nonzero(strong_local)
            src_cols = vis_b[y0 + sry, x0 + srx]
            dst_cols = vis_a[y0 + dy + sry, x0 + dx + srx]
            de_samples = _ciede2000_batch(src_cols, dst_cols)
            if not before.lossy:
                max_de = float(de_samples.max())
                if max_de >= 12.0:
                    return [Failure("neighbour_risk", "moved_colour", max_de, 0.0, 12.0)]
                # Interior non-fringe pixels in scan_move.transplant are copied verbatim on lossless layers.
                strict_core = interior_local & (sub_depth_b >= max(model.ink_threshold, 0.50 * peak))
                if strict_core.any():
                    iry, irx = np.nonzero(strict_core)
                    idiff = np.max(
                        np.abs(vis_a[y0 + dy + iry, x0 + dx + irx] - vis_b[y0 + iry, x0 + irx]),
                        axis=1,
                    )
                    itol = max(2.0, 2.5 * model.noise)
                    if float(idiff.max()) > itol:
                        return [Failure("neighbour_risk", "moved_colour", float(idiff.max()), 0.0, itol)]
            else:
                p90_de = float(np.percentile(de_samples, 90))
                if p90_de >= 12.0:
                    return [Failure("neighbour_risk", "moved_colour", p90_de, 0.0, 12.0)]

    # 3. Whole vacated cluster masks must be restored to paper within measured paper noise (catches ghosts & severed tails).
    for (x0, y0, x1, y1), src_mask_local in moved_src_masks:
        vac_mask = np.zeros((h, w), dtype=bool)
        vac_mask[y0:y1, x0:x1] = src_mask_local
        vac_mask &= (~moved_dst_union) & (~new_box_union) & (~reg.foreign)
        if not vac_mask.any():
            continue
        if before.kind in ("bilevel", "mrc"):
            leftover = int(ink_a[vac_mask].sum())
            if leftover > 0:
                return [Failure("neighbour_risk", "moved", float(leftover), 0.0, 0.0)]
        else:
            ghost = _erased_ghost_violation(vac_mask, vis_a, ink_a, model, before.lossy)
            if ghost is not None:
                return [Failure("neighbour_risk", "vacated", ghost[0], 0.0, ghost[1])]

    return failures


def _check_residual_own(
    before: Window,
    vis_a: np.ndarray,
    ink_a: np.ndarray,
    depth_b: np.ndarray,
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
            return [Failure("inseparable_ink", "residual", float(rem), 0.0, 0.0)]
        return []

    # Check every pixel of own that carried source contrast above the paper-noise ghost floor.
    own_above_paper = outside_new & (depth_b > model.ghost_threshold)
    if not own_above_paper.any():
        return []
    ghost = _erased_ghost_violation(own_above_paper, vis_a, ink_a, model, before.lossy)
    if ghost is not None:
        return [Failure("inseparable_ink", "residual", ghost[0], 0.0, ghost[1])]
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


def _pt_tolerance_in_window_px(to_page: Affine6, pt: float = 1.5, min_px: float = 2.0) -> float:
    """Convert ``pt`` page points to window pixels using ``to_page`` (minimum ``min_px``)."""
    sx = math.hypot(float(to_page[0]), float(to_page[1]))
    sy = math.hypot(float(to_page[2]), float(to_page[3]))
    pt_per_px = max(1e-6, min(sx, sy))
    return max(float(min_px), float(pt) / pt_per_px)


def _word_anchor_distance(
    b_src: tuple[float, float, float, float],
    b_dst: tuple[float, float, float, float],
    dx: float,
    dy: float,
    advance: str,
) -> float:
    """Distance between expected shifted word position and ``b_dst`` in window px.

    On horizontal lines, hidden text insertions preserve horizontal span ``(x0, x1)`` and
    baseline bottom ``y1`` (ascender top ``y0`` may differ slightly across stock vs OCR faces).
    """
    exp_cx = 0.5 * (b_src[0] + b_src[2]) + dx
    dst_cx = 0.5 * (b_dst[0] + b_dst[2])
    if advance == "x":
        exp_y1 = b_src[3] + dy
        exp_cy = 0.5 * (b_src[1] + b_src[3]) + dy
        dst_cy = 0.5 * (b_dst[1] + b_dst[3])
        dy_err = min(abs(b_dst[3] - exp_y1), abs(dst_cy - exp_cy))
        return math.hypot(dst_cx - exp_cx, dy_err)
    exp_cy = 0.5 * (b_src[1] + b_src[3]) + dy
    dst_cy = 0.5 * (b_dst[1] + b_dst[3])
    return math.hypot(dst_cx - exp_cx, dst_cy - exp_cy)


def _box_overlaps_mask(box: Box, mask: np.ndarray) -> bool:
    h, w = mask.shape
    x0, y0 = max(0, int(box[0])), max(0, int(box[1]))
    x1, y1 = min(w, int(box[2])), min(h, int(box[3]))
    if x1 <= x0 or y1 <= y0:
        return False
    return bool(mask[y0:y1, x0:x1].any())


def _check_hidden_text(
    before: Window,
    after: Window,
    plan: EditPlan,
    permitted: np.ndarray,
) -> list[Failure]:
    if not before.words and not after.words and not plan.hidden_ops:
        return []

    reg = plan.registration
    adv = reg.frame.advance
    tol_px = _pt_tolerance_in_window_px(before.to_page, pt=1.5, min_px=2.0)

    own_ys, own_xs = np.nonzero(reg.own)
    own_box: tuple[float, float, float, float] | None = None
    if own_ys.size > 0:
        own_box = (float(own_xs.min()), float(own_ys.min()), float(own_xs.max() + 1), float(own_ys.max() + 1))

    delete_src_boxes: list[tuple[str, tuple[float, float, float, float]]] = []
    insert_dst_boxes: list[tuple[str, tuple[float, float, float, float]]] = []
    shift_src_boxes: list[tuple[str, tuple[float, float, float, float], tuple[float, float]]] = []
    shift_dst_boxes: list[tuple[float, float, float, float]] = []

    p2w = _invert_affine(before.to_page)
    for hop in plan.hidden_ops:
        if hop.kind == "delete":
            s_rect = hop.source_rect_pt or hop.rect_pt
            delete_src_boxes.append((hop.text, _rect_pt_to_window_box(s_rect, before.to_page)))
        elif hop.kind == "insert":
            insert_dst_boxes.append((hop.text, _rect_pt_to_window_box(hop.rect_pt, after.to_page)))
        elif hop.kind == "shift":
            s_dx = p2w[0] * hop.shift_pt[0] + p2w[2] * hop.shift_pt[1]
            s_dy = p2w[1] * hop.shift_pt[0] + p2w[3] * hop.shift_pt[1]
            if hop.source_rect_pt is not None:
                shift_src_boxes.append(
                    (hop.text, _rect_pt_to_window_box(hop.source_rect_pt, before.to_page), (s_dx, s_dy))
                )
            shift_dst_boxes.append(_rect_pt_to_window_box(hop.rect_pt, after.to_page))

    moved_clusters_boxes: list[tuple[tuple[float, float, float, float], tuple[float, float]]] = []
    for mv in plan.moves:
        if 0 <= mv.cluster < len(reg.clusters):
            cl = reg.clusters[mv.cluster]
            cbox = (float(cl.bbox[0]), float(cl.bbox[1]), float(cl.bbox[2]), float(cl.bbox[3]))
            moved_clusters_boxes.append((cbox, (float(mv.shift[0]), float(mv.shift[1]))))

    # Classify each before.word into stationary, deleted_target, or moved_peer.
    used_after_stationary: set[int] = set()
    deleted_before_words: list[tuple[str, tuple[float, float, float, float]]] = []

    for w_txt, w_box in before.words:
        if not w_txt.strip():
            continue
        wb = (float(w_box[0]), float(w_box[1]), float(w_box[2]), float(w_box[3]))
        w_area = max(1.0, _box_area(wb))

        is_deleted = any(
            _box_overlap(wb, dbox) >= 0.25 * min(w_area, max(1.0, _box_area(dbox)))
            for _dtxt, dbox in delete_src_boxes
        )
        if not is_deleted and own_box is not None:
            if _box_overlap(wb, own_box) >= 0.25 * min(w_area, max(1.0, _box_area(own_box))):
                is_deleted = True

        matched_move: tuple[float, float] | None = None
        if not is_deleted:
            for cbox, mv_vec in moved_clusters_boxes:
                if _box_overlap(wb, cbox) >= 0.30 * min(w_area, max(1.0, _box_area(cbox))):
                    matched_move = mv_vec
                    break
            if matched_move is None:
                for _stxt, sbox, s_vec in shift_src_boxes:
                    if _box_overlap(wb, sbox) >= 0.30 * min(w_area, max(1.0, _box_area(sbox))):
                        matched_move = s_vec
                        break

        if is_deleted:
            deleted_before_words.append((w_txt, wb))
            continue

        if matched_move is not None:
            dx, dy = matched_move
            candidates = [
                _word_anchor_distance(wb, (float(ab[0]), float(ab[1]), float(ab[2]), float(ab[3])), dx, dy, adv)
                for atxt, ab in after.words
                if atxt == w_txt
            ]
            if not candidates:
                return [Failure("neighbour_risk", "hidden_text", 999.0, 0.0, tol_px)]
            best_d = min(candidates)
            if best_d > tol_px:
                return [Failure("neighbour_risk", "hidden_text", best_d, 0.0, tol_px)]
            continue

        # If a word partially touches `permitted` (e.g. clipped at window edge 0..5), still check it stayed put!
        best_idx = None
        best_stat_d = 1e9
        for idx, (atxt, ab) in enumerate(after.words):
            if idx in used_after_stationary or atxt != w_txt:
                continue
            afb = (float(ab[0]), float(ab[1]), float(ab[2]), float(ab[3]))
            d = _word_anchor_distance(wb, afb, 0.0, 0.0, adv)
            if d < best_stat_d:
                best_stat_d = d
                best_idx = idx
        if best_idx is None or best_stat_d > tol_px:
            return [
                Failure(
                    "exterior_damage",
                    "hidden_text",
                    best_stat_d if best_idx is not None else 999.0,
                    0.0,
                    tol_px,
                )
            ]
        used_after_stationary.add(best_idx)

    # 2. Verify no unexpected extra stationary words appeared in after.words outside the edited footprint.
    new_place_boxes: list[tuple[float, float, float, float]] = [
        (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
        for ch, b in plan.placements
        if ch and not ch.isspace()
    ]
    moved_dst_boxes: list[tuple[float, float, float, float]] = [
        (cbox[0] + mv_vec[0], cbox[1] + mv_vec[1], cbox[2] + mv_vec[0], cbox[3] + mv_vec[1])
        for cbox, mv_vec in moved_clusters_boxes
    ] + shift_dst_boxes

    for idx, (atxt, ab) in enumerate(after.words):
        if idx in used_after_stationary or not atxt.strip():
            continue
        afb = (float(ab[0]), float(ab[1]), float(ab[2]), float(ab[3]))
        a_area = max(1.0, _box_area(afb))
        in_edit = _box_overlaps_mask(ab, permitted)
        if not in_edit:
            in_edit = any(
                _box_overlap(afb, ibox) >= 0.20 * min(a_area, max(1.0, _box_area(ibox)))
                for _itxt, ibox in insert_dst_boxes
            )
        if not in_edit and new_place_boxes:
            ux0 = min(b[0] for b in new_place_boxes) - tol_px
            uy0 = min(b[1] for b in new_place_boxes) - tol_px
            ux1 = max(b[2] for b in new_place_boxes) + tol_px
            uy1 = max(b[3] for b in new_place_boxes) + tol_px
            in_edit = _box_overlap(afb, (ux0, uy0, ux1, uy1)) > 0.0
        if not in_edit:
            in_edit = any(
                _box_overlap(afb, mbox) >= 0.20 * min(a_area, max(1.0, _box_area(mbox)))
                for mbox in moved_dst_boxes
            )
        if not in_edit:
            return [Failure("exterior_damage", "hidden_text", 999.0, 0.0, tol_px)]

    # 3. Verify `delete` ops (and replaced own words) actually removed the old hidden text (no duplicate old+new text).
    expected_new_tokens = (
        [tok for itxt, _ in insert_dst_boxes for tok in itxt.split() if tok]
        if insert_dst_boxes
        else [tok for tok in plan.new_text.split() if tok]
    )
    delete_checks = list(delete_src_boxes)
    if not delete_checks and deleted_before_words:
        delete_checks = deleted_before_words

    for del_txt, del_wb in delete_checks:
        del_tokens = [t for t in del_txt.split() if t]
        # Words in after.words that sit on the deleted slot (excluding stationary and shifted peer words).
        slot_after: list[str] = []
        for idx, (atxt, ab) in enumerate(after.words):
            if idx in used_after_stationary or not atxt.strip():
                continue
            afb = (float(ab[0]), float(ab[1]), float(ab[2]), float(ab[3]))
            if any(
                _box_overlap(afb, mbox) >= 0.45 * min(max(1.0, _box_area(afb)), max(1.0, _box_area(mbox)))
                and _word_anchor_distance(mbox, afb, 0.0, 0.0, adv) <= tol_px * 1.5
                for mbox in moved_dst_boxes
            ):
                continue
            if _box_overlap(afb, del_wb) >= 0.25 * min(max(1.0, _box_area(afb)), max(1.0, _box_area(del_wb))):
                slot_after.append(atxt)

        if not expected_new_tokens:
            # Pure erase/delete: zero words should remain at the deleted slot.
            if slot_after:
                return [Failure("ambiguous_target", "hidden_text", float(len(slot_after)), 0.0, 0.0)]
        else:
            for dtok in del_tokens:
                if dtok not in expected_new_tokens and dtok in slot_after:
                    return [Failure("ambiguous_target", "hidden_text", 1.0, 0.0, 0.0)]
                if dtok in expected_new_tokens:
                    exp_cnt = expected_new_tokens.count(dtok)
                    if slot_after.count(dtok) > exp_cnt:
                        return [Failure("ambiguous_target", "hidden_text", float(slot_after.count(dtok)), float(exp_cnt), 0.0)]

    # 4. Verify explicit `shift` and `insert` HiddenOps against Move vectors and `after.words`.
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
                        err_s = math.hypot(s_dx - mv.shift[0], s_dy - mv.shift[1])
                        if err_s > tol_px:
                            return [Failure("neighbour_risk", "hidden_text", err_s, 0.0, tol_px)]
                        break
            if after.words and hop.text.strip():
                exp_wb = _rect_pt_to_window_box(hop.rect_pt, after.to_page)
                matches = [
                    _word_anchor_distance(exp_wb, (float(ab[0]), float(ab[1]), float(ab[2]), float(ab[3])), 0.0, 0.0, adv)
                    for atxt, ab in after.words
                    if atxt == hop.text.strip()
                ]
                if not matches or min(matches) > tol_px:
                    return [Failure("neighbour_risk", "hidden_text", min(matches) if matches else 999.0, 0.0, tol_px)]

        elif hop.kind == "insert" and hop.text.strip():
            exp_wb = _rect_pt_to_window_box(hop.rect_pt, after.to_page)
            tol_i = max(tol_px, 0.35 * max(4.0, min(exp_wb[2] - exp_wb[0], exp_wb[3] - exp_wb[1])))
            tokens = hop.text.split()
            joined_after = "".join(t for t, _ in after.words)
            if any(tok not in joined_after for tok in tokens):
                return [Failure("ambiguous_target", "hidden_text", 999.0, 0.0, tol_i)]
            matched_boxes = [
                ab for atxt, ab in after.words
                if any(tok == atxt or tok in atxt or atxt in tok for tok in tokens if atxt)
                and _box_overlap((float(ab[0]), float(ab[1]), float(ab[2]), float(ab[3])), exp_wb) > 0.0
            ]
            if not matched_boxes:
                matched_boxes = [
                    ab for atxt, ab in after.words
                    if any(tok == atxt or tok in atxt for tok in tokens if atxt)
                ]
            if matched_boxes:
                ux0 = min(float(b[0]) for b in matched_boxes)
                uy0 = min(float(b[1]) for b in matched_boxes)
                ux1 = max(float(b[2]) for b in matched_boxes)
                uy1 = max(float(b[3]) for b in matched_boxes)
                err_i = _word_anchor_distance(exp_wb, (ux0, uy0, ux1, uy1), 0.0, 0.0, adv)
                if err_i > tol_i:
                    return [Failure("ambiguous_target", "hidden_text", err_i, 0.0, tol_i)]

    # 5. Even if hidden_ops was empty, if after.words exists and placements exist, verify new_text aligns with placements.
    if not plan.hidden_ops and after.words and plan.new_text.strip() and plan.placements:
        tokens = plan.new_text.split()
        joined_after = "".join(t for t, _ in after.words)
        if any(tok not in joined_after for tok in tokens):
            return [Failure("ambiguous_target", "hidden_text", 999.0, 0.0, tol_px)]
        px0 = min(float(b[0]) for ch, b in plan.placements if not ch.isspace())
        py0 = min(float(b[1]) for ch, b in plan.placements if not ch.isspace())
        px1 = max(float(b[2]) for ch, b in plan.placements if not ch.isspace())
        py1 = max(float(b[3]) for ch, b in plan.placements if not ch.isspace())
        tol_p = max(tol_px, 0.35 * max(4.0, float(min(px1 - px0, py1 - py0))))
        matched_boxes = [
            ab for atxt, ab in after.words
            if any(tok == atxt or tok in atxt or atxt in tok for tok in tokens if atxt)
        ]
        if matched_boxes and len(tokens) == 1:
            dists = [
                _word_anchor_distance((px0, py0, px1, py1), (float(ab[0]), float(ab[1]), float(ab[2]), float(ab[3])), 0.0, 0.0, adv)
                for ab in matched_boxes
            ]
            if min(dists) > tol_p:
                return [Failure("ambiguous_target", "hidden_text", min(dists), 0.0, tol_p)]

    return []


def _class_body_height(heights, cls):
    expected = heights.get(cls)
    xheight = heights.get("x")
    if cls == "desc" and expected is not None and xheight and expected < .8 * xheight:
        return expected + xheight
    return expected


def _height_tolerance(expected):
    return max(1., .08 * expected)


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


def _tight_ink(mask):
    ink = np.asarray(mask) >= .5
    rows, cols = np.nonzero(ink)
    if not rows.size:
        return None
    return ink[rows.min():rows.max()+1, cols.min():cols.max()+1]


@dataclass(frozen=True)
class RegisteredStroke:
    expected: float
    tolerance: float
    peers: tuple[tuple[str, float], ...]

    def read(self, mask):
        """Read an upright native binary mask or normalized coverage array."""
        ink = _tight_ink(mask)
        return None if ink is None else _median_stem_width(ink)


def _stroke_tolerance(expected, samples_per_xheight):
    return max(1., (.28 if samples_per_xheight < 10. else .20) * expected)


def _supports_vertical_stem(interior, stem):
    # Hinting and scan skew can move one or both edges while leaving the
    # central portion of the same shaft intact. Trace the actual horizontal
    # run through that core in each row, including crossbars at junctions.
    common = interior.all(axis=0)
    edges = np.flatnonzero(np.diff(np.r_[False, common, False]))
    rows = np.pad(interior, ((0,0),(1,1)))
    for left, right in edges.reshape(-1,2):
        if 2 * (right - left) < stem:
            continue
        column = 1 + (left + right - 1) // 2
        to_left = np.argmax(~rows[:,column::-1],axis=1)
        to_right = np.argmax(~rows[:,column:],axis=1)
        if abs(np.median(to_left + to_right - 1) - stem) <= 1.:
            return True
    return False


def registered_stroke(controls, samples_per_xheight):
    """Measure optical stems in labelled, upright masks of the clicked line."""
    peers = []
    if hasattr(controls, "items"):
        controls = controls.items()
    for ch, mask in controls:
        if not ch or len(ch) != 1:
            continue
        # A letter name only nominates a possible shaft. Rounded bodies,
        # diagonals and the junction of an X do not establish a vertical pen.
        if ch not in _STEM_CHARS and not (0xAC00 <= ord(ch) <= 0xD7A3):
            continue
        ink = _tight_ink(mask)
        if ink is None:
            continue
        stem = _median_stem_width(ink)
        if stem is None:
            continue
        height = ink.shape[0]
        lo, hi = int(.25 * (height - 1)), int(.75 * (height - 1)) + 1
        if hi - lo < max(3, 2 * stem):
            continue
        if _supports_vertical_stem(ink[lo:hi], stem):
            peers.append((ch, stem))
    if not peers:
        return None
    expected = float(np.median([width for _, width in peers]))
    return RegisteredStroke(expected, _stroke_tolerance(expected, samples_per_xheight), tuple(peers))


@dataclass(frozen=True)
class _MeasuredVerdict(Verdict):
    stroke_readback: tuple[dict, ...] = ()


def _read_new_strokes(targets, plan, free_new_ink, core_ink, retained_boxes):
    readings = []
    failures = []
    for index, (evidence, enforce) in targets.items():
        if not 0 <= index < len(plan.placements):
            continue
        ch, box = plan.placements[index]
        l, t, r, b = box
        value = width = height = components = None
        inside = 0 <= l < r <= free_new_ink.shape[1] and 0 <= t < b <= free_new_ink.shape[0]
        if inside and tuple(box) not in retained_boxes:
            patch = free_new_ink[t:b, l:r] & core_ink[t:b, l:r]
            # Overlapping fresh placements do not identify the owner of their
            # shared samples. A rigidly retained neighbour is already excluded.
            ambiguous = False
            for other, (_, near) in enumerate(plan.placements):
                if index == other or tuple(near) in retained_boxes:
                    continue
                x0, y0 = max(l,near[0]), max(t,near[1])
                x1, y1 = min(r,near[2]), min(b,near[3])
                if x0 < x1 and y0 < y1 and patch[y0-t:y1-t, x0-l:x1-l].any():
                    ambiguous = True
                    break
            if not ambiguous:
                rotation = plan.registration.frame.glyph_rot
                if rotation in (90, 180, 270):
                    patch = np.rot90(patch, k=(360 - rotation) // 90)
                ink = _tight_ink(patch)
                if ink is not None:
                    height, width = ink.shape
                    value = evidence.read(ink)
                    components = sum(1 for _ in _connected_areas_8(ink))
        if value is None and not enforce:
            continue
        passed = value is not None and abs(value - evidence.expected) <= evidence.tolerance
        readings.append(dict(char=ch, placement=int(index), measured=value, expected=evidence.expected,
                             tolerance=evidence.tolerance, units="native_px",
                             status="measured" if value is not None else "unverified",
                             within_tolerance=passed, ink_width=width, ink_height=height, components=components,
                             peers=[dict(char=c, stem=v) for c, v in evidence.peers]))
        if enforce and not passed:
            failures.append(Failure("style_mismatch", "stroke", value, evidence.expected, evidence.tolerance))
    return readings, failures


def _check_new_ink_style(
    after: Window,
    vis_a: np.ndarray,
    ink_a: np.ndarray,
    depth_a: np.ndarray,
    model: _PaperModel,
    plan: EditPlan,
    permitted: np.ndarray,
    new_box_union: np.ndarray,
    stroke_targets=None, core_ink=None, stroke_readback=None,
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

    moved_dst = np.zeros((h, w), dtype=bool)
    retained_boxes: set[tuple[int, int, int, int]] = set()
    for mv in plan.moves:
        if 0 <= mv.cluster < len(reg.clusters):
            cl = reg.clusters[mv.cluster]
            x0, y0, x1, y1 = cl.bbox
            dx, dy = int(mv.shift[0]), int(mv.shift[1])
            retained_boxes.add((int(x0) + dx, int(y0) + dy, int(x1) + dx, int(y1) + dy))
            ry, rx = np.nonzero(cl.mask)
            dy_arr = y0 + dy + ry
            dx_arr = x0 + dx + rx
            ok = (dx_arr >= 0) & (dx_arr < w) & (dy_arr >= 0) & (dy_arr < h)
            moved_dst[dy_arr[ok], dx_arr[ok]] = True

    free_new_ink = ink_a & (~reg.foreign) & (~moved_dst) & permitted
    if stroke_targets:
        entries, observed_failures = _read_new_strokes(stroke_targets, plan, free_new_ink, core_ink, retained_boxes)
        stroke_readback.extend(entries)
        failures.extend(observed_failures)

    # `_check_moved` already verifies the exact destination mask of every rigid move.
    # A kerned fresh neighbour may overhang into the empty corner of a moved glyph's
    # bounding box; attribute those samples to the fresh placement, while rejecting
    # any unassigned free ink inside the moved glyph's box.
    fresh_coverage = (
        _placements_mask(
            after.shape,
            tuple(
                (ch, box)
                for ch, box in nonspace_placements
                if (int(box[0]), int(box[1]), int(box[2]), int(box[3])) not in retained_boxes
            ),
        )
        if retained_boxes
        else None
    )

    # New ink must not spill outside the declared placement boxes (catches glyphs exceeding their declared cell).
    allowed_cells = _binary_dilate(new_box_union, 1)
    spilled_new = free_new_ink & (~allowed_cells)
    metrics: LineMetrics | None = plan.metrics
    if metrics is None:
        if spilled_new.any():
            failures.append(Failure("style_mismatch", "height", float(spilled_new.sum()), 0.0, 0.0))
            return failures, unchecked
        for _ch, (x0, y0, x1, y1) in nonspace_placements:
            cx0, cy0 = max(0, int(x0)), max(0, int(y0))
            cx1, cy1 = min(w, int(x1)), min(h, int(y1))
            patch_ink = ink_a[cy0:cy1, cx0:cx1] & (~reg.foreign[cy0:cy1, cx0:cx1])
            if not patch_ink.any():
                failures.append(Failure("style_mismatch", "height", 0.0, 1.0, 0.0))
                break
        unchecked.append("unverified_style")
        return failures, unchecked

    rot = reg.frame.glyph_rot
    adv = reg.frame.advance
    missing_style_metric = False
    bottoms: list[float] = []
    stems: list[float] = []
    all_new_ink = np.zeros((h, w), dtype=bool)

    for ch, (x0, y0, x1, y1) in nonspace_placements:
        cx0, cy0 = max(0, int(x0)), max(0, int(y0))
        cx1, cy1 = min(w, int(x1)), min(h, int(y1))
        if cx1 <= cx0 or cy1 <= cy0:
            failures.append(Failure("style_mismatch", "height", 0.0, 1.0, 0.0))
            return failures, unchecked

        box_free = free_new_ink[cy0:cy1, cx0:cx1]
        if fresh_coverage is not None and (int(x0), int(y0), int(x1), int(y1)) in retained_boxes:
            unassigned = box_free & ~fresh_coverage[cy0:cy1, cx0:cx1]
            if unassigned.any():
                failures.append(Failure("exterior_damage", "permitted", float(unassigned.sum()), 0.0, 0.0))
                return failures, unchecked
            continue

        # Measure full cross-axis extent of new ink in this cell's advance slice (never clipped to cy0..cy1!).
        if adv == "x":
            full_slice = free_new_ink[:, cx0:cx1]
            cell_ink = full_slice if full_slice.any() else (ink_a[cy0:cy1, cx0:cx1] & (~reg.foreign[cy0:cy1, cx0:cx1]))
            slice_y0 = 0 if full_slice.any() else cy0
            slice_x0 = cx0
        else:
            full_slice = free_new_ink[cy0:cy1, :]
            cell_ink = full_slice if full_slice.any() else (ink_a[cy0:cy1, cx0:cx1] & (~reg.foreign[cy0:cy1, cx0:cx1]))
            slice_y0 = cy0
            slice_x0 = 0 if full_slice.any() else cx0

        if not cell_ink.any():
            cls0 = _char_height_class(ch)
            exp0 = (metrics.class_heights.get(cls0) if cls0 else None) or 1.0
            failures.append(Failure("style_mismatch", "height", 0.0, float(exp0), 0.0))
            return failures, unchecked

        all_new_ink[slice_y0 : slice_y0 + cell_ink.shape[0], slice_x0 : slice_x0 + cell_ink.shape[1]] |= cell_ink
        upright_patch = np.rot90(cell_ink, k=(360 - rot) // 90) if rot in (90, 180, 270) else cell_ink
        ys_u = np.flatnonzero(upright_patch.any(axis=1))
        measured_h = float(ys_u[-1] - ys_u[0] + 1)

        cls = _char_height_class(ch)
        if cls is not None:
            exp_h = metrics.class_heights.get(cls)
            if exp_h is None:
                missing_style_metric = True
            else:
                expected = _class_body_height(metrics.class_heights, cls)
                tolerance = _height_tolerance(expected)
                if abs(measured_h - expected) > tolerance:
                    failures.append(Failure("style_mismatch", "height", measured_h, expected, tolerance))
                    return failures, unchecked

            if cls in ("x", "cap", "asc", "digit") and adv == "x" and rot == 0:
                ys_w = np.flatnonzero(cell_ink.any(axis=1))
                gx_mid = 0.5 * float(cx0 + cx1)
                skew_adj = gx_mid * math.tan(reg.frame.skew) if abs(reg.frame.skew) > 1e-6 else 0.0
                bottoms.append(float(slice_y0 + ys_w[-1] + 1) - skew_adj)
            elif cls == "cjk" and adv == "y" and rot == 0:
                xs_w = np.flatnonzero(cell_ink.any(axis=0))
                bottoms.append(float(slice_x0) + 0.5 * float(xs_w[0] + xs_w[-1] + 1))

        sw = _median_stem_width(upright_patch)
        if sw is not None:
            stems.append(sw)

    if spilled_new.any():
        failures.append(Failure("style_mismatch", "height", float(spilled_new.sum()), 0.0, 0.0))
        return failures, unchecked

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
            failures.append(Failure("style_mismatch", "baseline", med_base, float(metrics.baseline), tol_base))
            return failures, unchecked

    # Stroke width check.
    exp_stroke = metrics.stroke_v if metrics.stroke_v > 0 else metrics.stroke_h
    if stems and exp_stroke > 0:
        med_stem = float(np.median(stems))
        tol_s = _stroke_tolerance(float(exp_stroke), metrics.samples_per_xheight)
        if abs(med_stem - float(exp_stroke)) > tol_s:
            failures.append(Failure("style_mismatch", "stroke", med_stem, float(exp_stroke), tol_s))
            return failures, unchecked

    # Core colour check on continuous-tone / MRC foreground (per-sample CIEDE2000).
    if not metrics.bilevel and metrics.color and all_new_ink.any():
        exp_col = np.asarray(metrics.color, dtype=np.float32)
        if after.kind == "mrc" and "fg" in after.layers:
            ny, nx = np.nonzero(all_new_ink)
            fg_a = _as_hwc(after.layers["fg"]).astype(np.float32)
            fy, fx = _window_coords_to_layer(
                nx, ny, fg_a.shape[:2], after.layer_to_window.get("fg", _IDENTITY_AFFINE)
            )
            de_new = _ciede2000_batch(fg_a[fy, fx], exp_col)
            dist_col = float(np.percentile(de_new, 90))
            tol_col = max(12.0, float(metrics.color_spread) + 4.0)
        else:
            vals_d = depth_a[all_new_ink]
            p70 = float(np.percentile(vals_d, 70)) if vals_d.size >= 4 else 0.0
            core_new = all_new_ink & (depth_a >= max(model.ink_threshold, p70))
            if not core_new.any():
                core_new = all_new_ink
            if exp_col.size >= 3 and vis_a.shape[2] >= 3:
                de_new = _ciede2000_batch(vis_a[core_new], exp_col)
                dist_col = float(np.percentile(de_new, 90))
                tol_col = max(12.0, float(metrics.color_spread) + 4.0)
            else:
                meas_col = np.median(vis_a[core_new], axis=0)
                dist_col = _colour_distance(meas_col, exp_col)
                tol_col = max(18.0, float(metrics.color_spread) + 6.0)
        if dist_col > tol_col:
            failures.append(Failure("style_mismatch", "colour", dist_col, 0.0, tol_col))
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
            failures=(Failure("exterior_damage", "exterior", 1.0, 0.0, 0.0),),
            retry_knob=None,
            unchecked=(),
        )

    model = _build_paper_model(before, reg, permitted)
    vis_b, ink_b, depth_b = _ink_mask_and_depth(before, model)
    vis_a, ink_a, depth_a = _ink_mask_and_depth(after, model)
    new_box_union = _placements_mask(before.shape, plan.placements)

    failures: list[Failure] = []
    unchecked: list[str] = []

    failures.extend(_check_plan_and_clusters(before, ink_b, depth_b, model, plan, permitted, new_box_union))
    failures.extend(_check_tail(before, plan, ink_a))
    failures.extend(_check_exterior(before, after, permitted, reg))
    failures.extend(_check_foreign(before, vis_b, vis_a, ink_b, ink_a, model, reg))
    failures.extend(
        _check_moved(before, after, vis_b, vis_a, ink_b, ink_a, depth_b, depth_a, model, plan, new_box_union)
    )
    failures.extend(_check_residual_own(before, vis_a, ink_a, depth_b, model, plan, new_box_union))

    provider = stroke_target_provider.get()
    targets = provider(before,plan) if provider is not None else None
    readings = []
    core = ink_a
    observe_size = size_observer.get()
    if (targets or observe_size) and before.kind not in ("bilevel", "mrc") and reg.own.any():
        core = depth_a >= .5*float(np.percentile(depth_b[reg.own],95))
    if observe_size:
        observe_size(plan, vis_b, vis_a, core)
    style_failures, style_unchecked = _check_new_ink_style(
        after, vis_a, ink_a, depth_a, model, plan, permitted, new_box_union, targets, core, readings
    )
    failures.extend(style_failures)
    unchecked.extend(style_unchecked)

    failures.extend(_check_hidden_text(before, after, plan, permitted))

    # Terminal failures (exterior, permitted, cluster_mask, foreign, moved, vacated, hidden_text) forbid retries.
    retry_knob: str | None = None
    if failures and all(f.metric in _TUNABLE_KNOBS for f in failures):
        retry_knob = _TUNABLE_KNOBS[failures[0].metric]

    dedup_unchecked = tuple(dict.fromkeys(unchecked))
    result = Verdict(
        ok=len(failures) == 0,
        failures=tuple(failures),
        retry_knob=retry_knob,
        unchecked=dedup_unchecked,
    )
    if readings:
        observer = stroke_layout_observer.get()
        if observer and (any(enforce for _, enforce in targets.values())
                         or any(not r["within_tolerance"] for r in readings)):
            observer(before, plan, vis_b, vis_a)
        return _MeasuredVerdict(result.ok,result.failures,result.retry_knob,result.unchecked,tuple(readings))
    return result
