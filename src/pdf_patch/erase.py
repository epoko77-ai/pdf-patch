"""Remove entries from a scan in image pixel coordinates."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

_MIN_RULE_RUN = 48


def _box_sum(a: np.ndarray, radius: int) -> np.ndarray:
    """Sum a square neighbourhood, clipped at the image edge."""
    import cv2

    k = radius * 2 + 1
    src = a.view(np.uint8) if a.dtype == bool else a
    # The inputs are masks or integral 8-bit samples. Even a 129 x 129 window
    # sums exactly in float32. OpenCV uses row buffers and drops singleton channels.
    return cv2.boxFilter(src, cv2.CV_32F, (k, k), normalize=False,
                         borderType=cv2.BORDER_CONSTANT).reshape(a.shape)


def _coarse_paper(a: np.ndarray) -> np.ndarray:
    """Interpolate tile medians, rejecting isolated ink-dominated tiles."""
    h, w, c = a.shape
    step = 16
    padded = np.pad(a, ((0, -h % step), (0, -w % step), (0, 0)), mode="edge")
    tiles = padded.reshape(padded.shape[0] // step, step, -1, step, c)
    levels = np.median(tiles, axis=(1, 3))

    def median_grid(size: int) -> np.ndarray:
        r = size // 2
        border = np.pad(levels, ((r, r), (r, r), (0, 0)), mode="edge")
        tiles = sliding_window_view(border, (size, size), axis=(0, 1))
        return np.median(tiles, axis=(-2, -1))

    near, far = median_grid(3), median_grid(7)
    # Dense writing can obscure several whole tiles. Use the wider neighbourhood
    # there, keeping the finer illumination estimate on ordinary paper.
    levels = np.where(np.abs(near - far) > 24, far, near)
    for axis, length in ((0, h), (1, w)):
        pos = np.clip((np.arange(length) + 0.5) / step - 0.5, 0, levels.shape[axis] - 1)
        lo = pos.astype(int)
        frac = (pos - lo).reshape((-1, 1, 1) if axis == 0 else (1, -1, 1))
        levels = (levels.take(lo, axis=axis) * (1 - frac)
                  + levels.take(np.ceil(pos).astype(int), axis=axis) * frac)
    return levels.astype(np.float32)


def _inpaint_array(a: np.ndarray, mask: np.ndarray, radius: int = 5) -> np.ndarray:
    """Inpaint masked pixels from surrounding clean samples (supports 1, 3, and 4 channels)."""
    import cv2

    h, w, c = a.shape
    mask_u8 = (mask.astype(np.uint8) * 255)
    if not mask_u8.any():
        return a.copy()
    if mask_u8.all():
        return a.copy()
    # Downsample very large tiles before Telea inpainting so 4K display edits stay fast.
    scale = 1.0
    max_side = max(h, w)
    if max_side > 1200:
        scale = 1200.0 / max_side
        sw, sh = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
        src_u8 = np.rint(cv2.resize(a, (sw, sh), interpolation=cv2.INTER_AREA)).clip(0, 255).astype(np.uint8)
        if src_u8.ndim == 2:
            src_u8 = src_u8[..., None]
        m_small = (cv2.resize(mask_u8, (sw, sh), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8) * 255
        if m_small.all():
            return a.copy()
        r_use = max(3, int(round(radius * scale)))
    else:
        src_u8 = np.rint(a).clip(0, 255).astype(np.uint8)
        m_small = mask_u8
        r_use = max(3, int(radius))

    if c == 1:
        filled = cv2.inpaint(src_u8[..., 0], m_small, r_use, cv2.INPAINT_TELEA)[..., None]
    elif c == 3:
        filled = cv2.inpaint(src_u8, m_small, r_use, cv2.INPAINT_TELEA)
    else:
        chans = [cv2.inpaint(src_u8[..., i], m_small, r_use, cv2.INPAINT_TELEA) for i in range(c)]
        filled = np.stack(chans, axis=2)

    if scale < 1.0:
        filled = cv2.resize(filled, (w, h), interpolation=cv2.INTER_LINEAR)
        if filled.ndim == 2:
            filled = filled[..., None]
    out = a.copy()
    out[mask] = filled.astype(np.float32)[mask]
    return out


def _exterior_paper(a: np.ndarray, box: tuple[int, int, int, int],
                    threshold: np.ndarray) -> np.ndarray | None:
    """Interpolate background inside ``box`` strictly from surrounding exterior tiles."""
    h, w, c = a.shape
    x0, y0, x1, y1 = box
    sides = int(y0 >= 4) + int(h - y1 >= 4) + int(x0 >= 4) + int(w - x1 >= 4)
    if sides < 2:
        return None
    step = 8 if (min(x1 - x0, y1 - y0) < 48 and max(h, w) <= 640) else 16
    ph = h + (-h % step)
    pw = w + (-w % step)
    ny, nx = ph // step, pw // step
    padded = np.pad(a, ((0, ph - h), (0, pw - w), (0, 0)), mode="edge")
    inside = np.zeros((ph, pw), dtype=bool)
    inside[y0:y1, x0:x1] = True

    tiles = padded.reshape(ny, step, nx, step, c)
    in_tiles = inside.reshape(ny, step, nx, step)
    ext_frac = (~in_tiles).mean(axis=(1, 3))
    valid = ext_frac >= 0.5
    if int(valid.sum()) < 4:
        return None

    levels = np.median(tiles, axis=(1, 3)).astype(np.float32)
    # Recompute partially-overlapping exterior tiles using only their exterior samples.
    partial = valid & (ext_frac < 0.999)
    for ty, tx in np.argwhere(partial):
        ext_px = tiles[ty, :, tx, :, :][~in_tiles[ty, :, tx, :]]
        if ext_px.size:
            levels[ty, tx] = np.median(ext_px, axis=0)

    # Reject isolated neighbor-text tiles in the exterior collar using valid-only 3x3 medians.
    if ny >= 3 and nx >= 3:
        filtered = levels.copy()
        for ty, tx in np.argwhere(valid):
            y_a, y_b = max(0, ty - 1), min(ny, ty + 2)
            x_a, x_b = max(0, tx - 1), min(nx, tx + 2)
            v_nb = valid[y_a:y_b, x_a:x_b]
            if int(v_nb.sum()) >= 3:
                nb_med = np.median(levels[y_a:y_b, x_a:x_b][v_nb], axis=0)
                if np.max(np.abs(levels[ty, tx] - nb_med)) > 24.0:
                    filtered[ty, tx] = nb_med
        levels = filtered

    if (~valid).any():
        levels = _inpaint_array(levels, ~valid, radius=3)

    for axis, length in ((0, h), (1, w)):
        pos = np.clip((np.arange(length) + 0.5) / step - 0.5, 0, levels.shape[axis] - 1)
        lo = pos.astype(int)
        frac = (pos - lo).reshape((-1, 1, 1) if axis == 0 else (1, -1, 1))
        levels = (levels.take(lo, axis=axis) * (1 - frac)
                  + levels.take(np.ceil(pos).astype(int), axis=axis) * frac)
    ext_paper = levels.astype(np.float32)

    # Guard against a self-contained coloured badge/pill whose entire interior differs from the surround.
    inner = a[y0:y1, x0:x1]
    tol = np.maximum(threshold * 1.5, 22.0)
    agree_ext = float(np.mean((np.abs(inner - ext_paper[y0:y1, x0:x1]) <= tol).all(axis=2)))
    if agree_ext < 0.22 and inner.shape[0] >= 4 and inner.shape[1] >= 4:
        rim = np.concatenate((inner[0], inner[-1], inner[:, 0], inner[:, -1]))
        rim_med = np.median(rim, axis=0).astype(np.float32)
        agree_rim = float(np.mean((np.abs(inner - rim_med) <= tol).all(axis=2)))
        if agree_rim > agree_ext + 0.25:
            out = ext_paper.copy()
            out[y0:y1, x0:x1] = rim_med
            return out
    return ext_paper


def _is_photo_background(a: np.ndarray, clean: np.ndarray) -> bool:
    """True when clean background pixels exhibit genuine multi-block photographic structure."""
    h, w, c = a.shape
    step = 8
    ny, nx = h // step, w // step
    if ny < 2 or nx < 2:
        return False
    c_blocks = clean[:ny * step, :nx * step].reshape(ny, step, nx, step)
    pure = c_blocks.all(axis=(1, 3))
    if int(pure.sum()) < 8:
        return False
    a_blocks = a[:ny * step, :nx * step].reshape(ny, step, nx, step, c)
    means = a_blocks.mean(axis=(1, 3))
    by, bx = np.nonzero(pure)
    vals = means[by, bx]  # (N, C)
    X = np.column_stack((np.ones(len(by), dtype=np.float32),
                         bx.astype(np.float32) / max(nx, 1),
                         by.astype(np.float32) / max(ny, 1)))
    coef, *_ = np.linalg.lstsq(X, vals, rcond=None)
    resid = vals - X @ coef
    return float(np.max(np.std(resid, axis=0))) >= 5.5


def _plane_gradient_paper(a: np.ndarray, clean: np.ndarray, sigma: np.ndarray) -> np.ndarray | None:
    """Fit an exact linear RGB plane when clean pixels form a smooth noiseless gradient."""
    if float(np.max(sigma)) >= 1.5:
        return None
    h, w, _ = a.shape
    ys, xs = np.nonzero(clean)
    if ys.size < 64:
        return None
    step = max(1, ys.size // 4096)
    ys_s, xs_s = ys[::step], xs[::step]
    vals = a[ys_s, xs_s].astype(np.float64)
    span = float(np.max(np.percentile(vals, 95, axis=0) - np.percentile(vals, 5, axis=0)))
    if span <= 4.0:
        return None
    X = np.column_stack((
        np.ones(ys_s.size, dtype=np.float64),
        xs_s.astype(np.float64) / max(w, 1),
        ys_s.astype(np.float64) / max(h, 1),
    ))
    coef, *_ = np.linalg.lstsq(X, vals, rcond=None)
    resid = np.max(np.abs(vals - X @ coef), axis=1)
    if float(np.percentile(resid, 95)) > 2.5 or float(np.percentile(resid, 99)) > 4.5:
        return None
    gx = (np.arange(w, dtype=np.float64) / max(w, 1))[None, :, None]
    gy = (np.arange(h, dtype=np.float64) / max(h, 1))[:, None, None]
    plane = coef[0][None, None, :] + gx * coef[1][None, None, :] + gy * coef[2][None, None, :]
    return np.clip(plane, 0.0, 255.0).astype(np.float32)


def _clean_sigma(a: np.ndarray, clean: np.ndarray) -> np.ndarray | None:
    """Estimate per-channel paper noise strictly on adjacent clean-paper pairs."""
    diffs = []
    if a.shape[0] > 1:
        m0 = clean[:-1, :] & clean[1:, :]
        if m0.any():
            diffs.append(np.abs(a[1:, :] - a[:-1, :])[m0])
    if a.shape[1] > 1:
        m1 = clean[:, :-1] & clean[:, 1:]
        if m1.any():
            diffs.append(np.abs(a[:, 1:] - a[:, :-1])[m1])
    if not diffs:
        return None
    cat = np.concatenate(diffs, axis=0)
    if cat.shape[0] < 64:
        return None
    return np.median(cat, axis=0) / 0.954


def _paper_and_ink(a: np.ndarray,
                   box: tuple[int, int, int, int] | None = None
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Find ink against uneven/dark/photo backgrounds and re-estimate tone from unmarked samples."""
    coarse = _coarse_paper(a)
    # MAD of first differences measures grain without including the illumination gradient.
    diffs = [np.abs(np.diff(a, axis=i)).reshape(-1, a.shape[2]) for i in (0, 1) if a.shape[i] > 1]
    sigma = np.median(np.concatenate(diffs), axis=0) / 0.954 if diffs else np.zeros(a.shape[2])
    threshold = np.maximum(8, 4.5 * sigma)

    paper = coarse
    ext_paper = _exterior_paper(a, box, threshold) if box is not None else None
    if ext_paper is not None and box is not None:
        x0, y0, x1, y1 = box
        paper = coarse.copy()
        paper[y0:y1, x0:x1] = ext_paper[y0:y1, x0:x1]

    ink = (np.abs(a - paper) > threshold).any(axis=2)
    # Exclude antialiasing and ringing before estimating the local paper colour.
    mask = _box_sum(ink, 2) > 0
    clean = ~mask

    # On highly textured photos, background edges outside `box` can trigger `ink` broadly.
    # Re-evaluate using a collar-calibrated background threshold so surrounding photo pixels stay clean.
    if box is not None:
        x0, y0, x1, y1 = box
        outside = np.ones(ink.shape, dtype=bool)
        outside[y0:y1, x0:x1] = False
        if outside.any() and float(mask[outside].mean()) > 0.45:
            collar_dev = np.max(np.abs(a - coarse), axis=2)[outside]
            photo_thr = max(float(threshold.max()), min(55.0, float(np.percentile(collar_dev, 85)) + 10.0))
            ink_out = np.max(np.abs(a - paper), axis=2) > photo_thr
            ink = np.where(outside, ink_out, ink)
            mask = _box_sum(ink, 2) > 0
            clean = ~mask

    plane = _plane_gradient_paper(a, clean, sigma)
    if plane is not None:
        # Refine ink/mask directly against the exact linear gradient plane so zero stroke residue survives.
        ink = (np.abs(a - plane) > np.maximum(5.0, 4.5 * sigma)).any(axis=2)
        mask = _box_sum(ink, 2) > 0
        return plane, ink, mask, False

    is_photo = _is_photo_background(a, clean)
    if is_photo and mask.any() and clean.any():
        paper = _inpaint_array(a, mask, radius=5)
        return paper, ink, mask, True

    missing = np.ones_like(clean)
    for radius in (8, 16, 32, 64, 128, 256):
        count = _box_sum(clean, radius)
        enough = missing & (count >= 12)
        if enough.any():
            total = _box_sum(a * clean[..., None], radius)
            paper[enough] = total[enough] / count[enough, None]
            missing[enough] = False
        if not missing.any():
            break
    if missing.any() and clean.any():
        paper = _inpaint_array(a, missing, radius=5)

    # Dense text columns (e.g. historical newspapers) inflate raw whole-tile MAD sigma
    # through ink edges, leaving gray stroke fringes in `clean` and dragging `paper` dark.
    # Re-estimate sigma strictly on clean paper pairs and refine once when heavily inflated.
    sigma_clean = _clean_sigma(a, clean)
    if (
        sigma_clean is not None
        and float(np.max(sigma)) > 2.0
        and float(np.max(sigma_clean)) < 0.65 * float(np.max(sigma))
    ):
        sigma = np.minimum(sigma, sigma_clean)
        thr_ink = np.maximum(12.0, 4.5 * sigma)
        flat_white = False
        ref_base = paper
        if float(np.max(sigma)) < 0.8 and clean.any():
            c_vals = a[clean]
            if c_vals.shape[0] >= 64 and float(np.mean(np.min(c_vals, axis=1) >= 254.0)) >= 0.35:
                flat_white = True
                ref_base = np.where((paper >= 240.0).all(axis=2, keepdims=True), 255.0, paper)
        ink_ref = (np.abs(a - ref_base) > thr_ink).any(axis=2)
        mask_ref = _box_sum(ink_ref, 2) > 0
        clean_ref = ~mask_ref
        if int(clean_ref.sum()) >= 64:
            paper_ref = ref_base.copy()
            miss_ref = np.ones_like(clean_ref)
            for radius in (8, 16, 32, 64, 128, 256):
                cnt_r = _box_sum(clean_ref, radius)
                ok_r = miss_ref & (cnt_r >= 12)
                if ok_r.any():
                    tot_r = _box_sum(a * clean_ref[..., None], radius)
                    paper_ref[ok_r] = tot_r[ok_r] / cnt_r[ok_r, None]
                    miss_ref[ok_r] = False
                if not miss_ref.any():
                    break
            if miss_ref.any():
                paper_ref = _inpaint_array(a, miss_ref, radius=5)
            if flat_white:
                # On clipped-white dense scans, adjacent-column JPEG ringing drags clean box means
                # down to ~250-253; restore pure white paper so erased strokes don't leave gray halos.
                paper_ref = np.where((paper_ref >= 245.0).all(axis=2, keepdims=True), 255.0, paper_ref)
            paper = paper_ref
            ink = ink | ink_ref
            mask = mask | mask_ref
            clean = ~mask
            if box is not None and flat_white:
                x0, y0, x1, y1 = box
                faint_box = (np.abs(a[y0:y1, x0:x1] - paper[y0:y1, x0:x1]) > 4.5).any(axis=2)
                mask[y0:y1, x0:x1] |= faint_box

    # Pull in faint anti-aliased stroke skirts connected to core ink inside `box`
    # so soft scanner PSF halos around erased glyphs leave zero residual ink.
    if box is not None and ink.any():
        import cv2

        x0, y0, x1, y1 = box
        low_thr = np.maximum(3.5, 2.2 * sigma)
        weak_inner = (np.abs(a[y0:y1, x0:x1] - paper[y0:y1, x0:x1]) > low_thr).any(axis=2)
        seed_inner = ink[y0:y1, x0:x1]
        if seed_inner.any() and weak_inner.any():
            n_cc, labels = cv2.connectedComponents(weak_inner.astype(np.uint8), connectivity=8)
            if n_cc > 1:
                hit_ids = np.unique(labels[seed_inner])
                hit_ids = hit_ids[hit_ids > 0]
                if hit_ids.size:
                    grown = np.isin(labels, hit_ids)
                    # Guard against leaking across an entire illumination-shifted box.
                    if float(grown.mean()) < 0.85 or float(seed_inner.mean()) >= 0.45:
                        extra = _box_sum(grown, 2) > 0
                        mask[y0:y1, x0:x1] |= extra
    # On steep noiseless gradients with wide erased strokes (> 32 px), Telea avoids any box-mean step.
    if box is not None and mask.any() and clean.any() and float(np.max(sigma)) < 1.2:
        x0, y0, x1, y1 = box
        inner_mask = mask[y0:y1, x0:x1]
        if inner_mask.any() and _box_sum(clean, 16)[y0:y1, x0:x1][inner_mask].min() < 12:
            # Wide stroke inside box: check if background has a meaningful gradient.
            bg_vals = paper[clean]
            if bg_vals.size and float(np.max(np.percentile(bg_vals, 95, axis=0) - np.percentile(bg_vals, 5, axis=0))) > 12.0:
                paper = _inpaint_array(a, mask, radius=5)
    return paper, ink, mask, False


def _paper_grain(a: np.ndarray, paper: np.ndarray, mask: np.ndarray,
                 rng: np.random.Generator) -> np.ndarray:
    """Sample clean residuals in small patches to retain scan/JPEG grain and RGB correlation."""
    noise = a - paper
    result = paper.copy()
    step = 8
    h, w = mask.shape
    ny, nx = h // step, w // step
    blocks = mask[:ny * step, :nx * step].reshape(ny, step, nx, step)
    donors = ~blocks.any(axis=(1, 3))
    if donors.any():
        n_blocks = noise[:ny * step, :nx * step].reshape(ny, step, nx, step, a.shape[2])
        blk_max = np.max(np.abs(n_blocks), axis=(1, 3, 4))
        cap = max(14.0, float(np.percentile(blk_max[donors], 75)) * 2.5)
        clean_donors = donors & (blk_max <= cap)
        if clean_donors.any():
            donors = clean_donors
    if not donors.any():
        samples = noise[~mask]
        if len(samples):
            result[mask] += samples[rng.integers(len(samples), size=mask.sum())]
        return result
    padded = np.pad(mask, ((0, -h % step), (0, -w % step)))
    dirty = padded.reshape(padded.shape[0] // step, step, -1, step).any(axis=(1, 3))
    for by, bx in np.argwhere(dirty):
        radius = 4
        while True:
            top, left = max(0, by - radius), max(0, bx - radius)
            nearby = np.argwhere(donors[top:by + radius + 1, left:bx + radius + 1])
            if len(nearby):
                break
            radius *= 2
        sy, sx = (nearby[rng.integers(len(nearby))] + (top, left)) * step
        y, x = by * step, bx * step
        patch = result[y:y + step, x:x + step]
        patch += noise[sy:sy + patch.shape[0], sx:sx + patch.shape[1]]
    return result


def _directional_stripe_paper(tile: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray | None:
    """Reconstruct angled/wide repeating stripes invariant along a diagonal ray ``(dx, dy)``."""
    x0, y0, x1, y1 = box
    th, tw, c = tile.shape
    bw, bh = x1 - x0, y1 - y0
    if bw < 2 or bh < 2:
        return None
    # Sample collar strips strictly outside `box` to detect directional stripe invariance.
    strips = [s.astype(np.int16) for s in (tile[:y0], tile[y1:], tile[:, :x0], tile[:, x1:])
              if s.shape[0] >= 6 and s.shape[1] >= 10]
    if not strips:
        return None

    def _shift_err(dx: int, dy: int) -> float | None:
        num = 0.0
        den = 0
        for s in strips:
            sh, sw = s.shape[:2]
            ax, ay = abs(dx), abs(dy)
            if sh <= ay + 2 or sw <= ax + 2:
                continue
            ys0 = slice(0, sh - ay) if dy >= 0 else slice(ay, sh)
            ys1 = slice(ay, sh) if dy >= 0 else slice(0, sh - ay)
            xs0 = slice(0, sw - ax) if dx >= 0 else slice(ax, sw)
            xs1 = slice(ax, sw) if dx >= 0 else slice(0, sw - ax)
            step_x = max(1, (sw - ax) // 96)
            step_y = max(1, (sh - ay) // 48)
            a = s[ys0, xs0][::step_y, ::step_x]
            b = s[ys1, xs1][::step_y, ::step_x]
            d = np.abs(a - b).max(axis=2)
            num += float(np.minimum(d, 64).sum())
            den += d.size
        return (num / den) if den else None

    # Require distributed background pattern variation across the collar rather than a
    # single isolated dark letter/handwriting stroke on mostly uniform paper.
    non_flat_fracs = []
    for s in strips:
        med_s = np.median(s.reshape(-1, c), axis=0)
        dev_s = np.abs(s - med_s).max(axis=2)
        non_flat_fracs.append(float(np.mean(dev_s >= 6)))
    if not non_flat_fracs or max(non_flat_fracs) < 0.08:
        return None

    best: tuple[float, int, int] | None = None
    for dx, dy in ((1, -1), (1, 1), (2, -1), (1, -2), (2, 1), (1, 2)):
        along = _shift_err(dx, dy)
        perps = [e for k in (1, 2, 4, 8) if (e := _shift_err(-k * dy, k * dx)) is not None]
        perp = max(perps) if perps else None
        if along is None or perp is None or perp < 2.5:
            continue
        if along > min(4.5, 0.22 * perp):
            continue
        ratio = along / perp
        if best is None or ratio < best[0]:
            best = (ratio, dx, dy)
    if best is None:
        return None

    _, dx, dy = best
    yy, xx = np.mgrid[y0:y1, x0:x1]

    def _exit_steps(vx: int, vy: int) -> np.ndarray:
        tx = ((x1 - 1 - xx) // vx + 1) if vx > 0 else ((xx - x0) // (-vx) + 1)
        ty = ((y1 - 1 - yy) // vy + 1) if vy > 0 else ((yy - y0) // (-vy) + 1)
        return np.minimum(tx, ty)

    t_pos = _exit_steps(dx, dy)
    t_neg = _exit_steps(-dx, -dy)
    ks = np.arange(7, dtype=np.int32)[None, None, :]

    def _sample_side(t_start: np.ndarray, sign: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ts = t_start[..., None] + ks
        sx = xx[..., None] + sign * ts * dx
        sy = yy[..., None] + sign * ts * dy
        ok = (sx >= 0) & (sx < tw) & (sy >= 0) & (sy < th)
        sx_c = np.clip(sx, 0, tw - 1)
        sy_c = np.clip(sy, 0, th - 1)
        vals = tile[sy_c, sx_c].astype(np.float32)  # (bh, bw, K, c)
        vals = np.where(ok[..., None], vals, np.nan)
        has = ok.any(axis=2)
        med = np.zeros((y1 - y0, x1 - x0, tile.shape[2]), dtype=np.float32)
        t_med = np.zeros(has.shape, dtype=np.float32)
        if has.any():
            med[has] = np.nanmedian(vals[has], axis=1)
            t_med[has] = np.nanmedian(
                np.where(ok[has], ts[has].astype(np.float32), np.nan), axis=1
            )
        return med, t_med, has

    c_pos, d_pos, has_pos = _sample_side(t_pos, 1)
    c_neg, d_neg, has_neg = _sample_side(t_neg, -1)
    both = has_pos & has_neg
    # A genuine continuing stripe matches on both exits of each ray (modulo a smooth gradient).
    # Localized neighbor letters on one side of the box create large localized disagreement.
    if int(both.sum()) >= 16:
        diff_pn = c_pos[both] - c_neg[both]
        med_shift = np.median(diff_pn, axis=0)
        if float(np.mean(np.max(np.abs(diff_pn - med_shift), axis=-1) > 22.0)) > 0.08:
            return None
    box_model = tile[y0:y1, x0:x1].astype(np.float32)
    if both.any():
        w_pos = (d_neg[both] / np.maximum(d_neg[both] + d_pos[both], 1.0))[:, None]
        box_model[both] = c_neg[both] * (1.0 - w_pos) + c_pos[both] * w_pos
    only_pos = has_pos & ~has_neg
    if only_pos.any():
        box_model[only_pos] = c_pos[only_pos]
    only_neg = has_neg & ~has_pos
    if only_neg.any():
        box_model[only_neg] = c_neg[only_neg]

    residual = np.abs(box_model - tile[y0:y1, x0:x1].astype(np.float32)).max(axis=2)
    if float(np.mean(residual <= 9.0)) < 0.35:
        return None
    # Reject models that project isolated dark foreground blobs from the collar into flat paper.
    if float(np.max(np.percentile(box_model.reshape(-1, c), 95, axis=0)
                    - np.percentile(box_model.reshape(-1, c), 5, axis=0))) < 5.0:
        return None
    model = tile.astype(np.float32)
    model[y0:y1, x0:x1] = box_model
    return model


def _periodic_paper(tile: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray | None:
    """Continue a repeating printed background from its phase on both sides of the word."""
    x0, y0, x1, y1 = box
    best = None
    for axis, lo, hi in ((0, y0, y1), (1, x0, x1)):
        rows = tile.swapaxes(0, axis)
        orth_lo_a, orth_hi_a = (x0, x1) if axis == 0 else (y0, y1)
        orth_mask = np.ones(rows.shape[1], dtype=bool)
        orth_mask[orth_lo_a:orth_hi_a] = False
        # For vertical stripes (axis=1), same-line neighbor words sit inside y0:y1; measure
        # periodicity on the clean orthogonal band when wide enough so neighbor ink cannot mask it.
        orth_rows = rows[:, orth_mask] if (axis == 1 and int(orth_mask.sum()) >= 16) else rows
        edges = [r[:, ::max(1, orth_rows.shape[1] // 96)].astype(np.int16)
                 for r in (orth_rows[:lo], orth_rows[hi:]) if len(r) >= 8]
        if not edges:
            continue
        def error(lag):
            diffs = [np.abs(e[lag:] - e[:-lag]).max(axis=2) for e in edges if len(e) >= lag + 4]
            return sum(np.minimum(d, 64).sum() for d in diffs) / sum(d.size for d in diffs)

        max_edge = max(len(e) for e in edges)
        # Require at least ~1.8 repetitions inside the collar so a single adjacent line of text
        # flanked by flat paper at both collar ends cannot score lag ~ max_edge - 8 as zero error.
        limit = min(64, max_edge // 2)
        if limit < 2:
            continue
        variation = max(error(i) for i in (1, 2, 3, 4))
        if variation < 3:
            continue
        scores = [(error(i), i) for i in range(2, limit + 1)]
        score, period = min(scores)
        if score > min(5, .22 * variation):
            continue
        if best is None or score / variation < best[0]:
            best = (score / variation, period, axis, lo, hi)
    if best is None:
        return _directional_stripe_paper(tile, box)
    _, period, axis, lo, hi = best
    rows = tile.swapaxes(0, axis)
    orth_lo, orth_hi = (x0, x1) if axis == 0 else (y0, y1)
    orth_len = rows.shape[1]
    orth_out = np.ones(orth_len, dtype=bool)
    orth_out[orth_lo:orth_hi] = False
    has_orth_out = int(orth_out.sum()) >= 8
    model = np.empty_like(rows, dtype=np.float32)
    phase_disagree = []
    for phase in range(period):
        indices = np.arange(phase, len(rows), period)
        above, below = indices[indices < lo][-3:], indices[indices >= hi][:3]
        if not len(above) or not len(below):
            samples = np.concatenate([above, below])
            med_s = np.median(rows[samples], axis=0).astype(np.float32)
            if has_orth_out:
                ref_s = np.median(med_s[orth_out], axis=0)
                if float(np.percentile(np.max(np.abs(med_s[orth_out] - ref_s), axis=-1), 85)) <= 12.0:
                    bad = np.max(np.abs(med_s - ref_s), axis=-1) > 24.0
                    med_s[bad] = ref_s
            model[indices] = med_s
        else:
            first = np.median(rows[above], axis=0).astype(np.float32)
            last = np.median(rows[below], axis=0).astype(np.float32)
            if has_orth_out:
                # Reject localized neighbor text sitting in the collar on the same band (e.g. an
                # adjacent word to the left/right on vertical stripes) when the orthogonal collar
                # confirms this phase has a uniform clean stripe value.
                ref_f = np.median(first[orth_out], axis=0)
                ref_l = np.median(last[orth_out], axis=0)
                f_unif = float(np.percentile(np.max(np.abs(first[orth_out] - ref_f), axis=-1), 85)) <= 12.0
                l_unif = float(np.percentile(np.max(np.abs(last[orth_out] - ref_l), axis=-1), 85)) <= 12.0
                if f_unif and l_unif:
                    bad_f = np.max(np.abs(first - ref_f), axis=-1) > 24.0
                    bad_l = np.max(np.abs(last - ref_l), axis=-1) > 24.0
                    if bad_f.any():
                        first[bad_f] = np.where(bad_l[bad_f, None], ref_f, last[bad_f] + (ref_f - ref_l))
                    if bad_l.any():
                        last[bad_l] = np.where(bad_f[bad_l, None], ref_l, first[bad_l] + (ref_l - ref_f))
            diff_fl = first - last
            # Uniform gradient shifts cancel; localized adjacent-line text strokes produce large spread.
            phase_disagree.append(np.max(np.abs(diff_fl - np.median(diff_fl, axis=0)), axis=-1))
            weight = np.clip((indices - np.median(above)) / (np.median(below) - np.median(above)), 0, 1)
            model[indices] = first + diff_fl * (-weight[:, None, None])
    if phase_disagree:
        dis = np.concatenate(phase_disagree)
        if float(np.mean(dis > 24.0)) > 0.12:
            return _directional_stripe_paper(tile, box)
    model = model.swapaxes(0, axis)
    residual = np.abs(model[y0:y1, x0:x1] - tile[y0:y1, x0:x1]).max(axis=2)
    if np.mean(residual <= 7) >= .4:
        return model
    return _directional_stripe_paper(tile, box)


def _rule_tracks(ink: np.ndarray) -> Iterator[tuple[np.ndarray, np.ndarray, float, int]]:
    """Track sustained horizontal runs across strips. A one-pixel collar admits skew."""
    w = ink.shape[1]
    broad = ink.copy()
    broad[1:] |= ink[:-1]
    broad[:-1] |= ink[1:]
    step = min(16, max(4, w // 4))
    tracks: list[list[tuple[int, float, int]]] = []
    active = []
    for x in range(0, w, step):
        strip = broad[:, x:x + step]
        rows = strip.mean(axis=1) >= 0.90
        edges = np.flatnonzero(np.diff(np.r_[False, rows, False]))
        previous = [t for t in active if x - t[-1][0] <= 2 * step]
        active = previous.copy()
        for top, bottom in edges.reshape(-1, 2):
            center = (top + bottom - 1) / 2
            width = bottom - top
            # A crossing may widen one strip, but cannot move a rule by several pixels.
            nearby = [t for t in previous if abs(t[-1][1] - center) <= 2]
            if nearby:
                track = min(nearby, key=lambda t: abs(t[-1][1] - center))
                previous.remove(track)
            else:
                track = []
                tracks.append(track)
                active.append(track)
            track.append((x, center, width))
    for track in tracks:
        x, centers, widths = np.asarray(track).T
        length = min(w, x[-1] + step) - x[0]
        if len(x) < 2 or length < max(min(w, _MIN_RULE_RUN), 5 * (np.median(widths) - 2)):
            continue
        yield x + (step - 1) / 2, centers, float(np.median(widths)), step


def _rule_profile(profile: np.ndarray, phase: np.ndarray, clean: np.ndarray,
                  supported: np.ndarray, binary: bool) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate the transverse profile between clean samples flanking a crossing."""
    refs = np.flatnonzero(clean)
    coarse = np.empty_like(profile)
    # Like subpixel phases are comparable even when a long overprint hides a slanted edge.
    for group in np.array_split(np.argsort(phase), min(32, len(phase))):
        distance = np.abs(phase[refs] - np.median(phase[group]))
        kth = min(6, len(refs) - 1)
        close = distance <= max(0.035, np.partition(distance, kth)[kth])
        coarse[:, group] = np.median(profile[:, refs[close]], axis=1)[:, None]
    contaminated = supported & ~clean
    if not binary:
        # A stroke may darken a rule without protruding on either side.
        excess = np.max(np.abs(profile) - np.abs(coarse), axis=2)
        contaminated |= supported & (excess.max(axis=0) > 38)
    crossed = np.convolve(np.pad(contaminated, 2), np.ones(5), mode="valid") > 0
    refs = np.flatnonzero(clean & ~crossed)
    if refs.size == 0:
        return coarse, crossed
    # Correct the phase-matched profile for local changes of tone and width. Several
    # columns on each side keep a single JPEG block from colouring the entire repair.
    x = np.arange(len(phase))
    pos = np.searchsorted(refs, x)
    residual = profile - coarse

    def flank(offsets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        samples = refs[np.clip(pos[:, None] + offsets, 0, len(refs) - 1)]
        return np.median(residual[:, samples], axis=2), np.median(samples, axis=1)

    before, lo = flank(np.arange(-7, 0))
    after, hi = flank(np.arange(7))
    frac = ((x - lo) / np.maximum(hi - lo, 1)).clip(0, 1)[None, :, None]
    model = coarse + before * (1 - frac) + after * frac
    return model, crossed


def _restore_rules(a: np.ndarray, paper: np.ndarray, ink: np.ndarray,
                   result: np.ndarray, strength: np.ndarray, binary: bool,
                   selection: tuple[int, int], text_height: int) -> None:
    """Preserve clean rule samples and repair overprinted columns from the rule's profile."""
    h, w = ink.shape
    for centers_x, centers_y, width, step in _rule_tracks(ink):
        thickness = max(1.0, width - 2.0)
        # Reject thick bold glyph crossbars (e.g. Hangul ㅠ/ㅜ or display E/H bars).
        if thickness > max(8.0, 0.12 * text_height):
            continue
        slope, offset = np.polyfit(centers_x, centers_y, 1)
        if abs(slope) > 0.04:
            continue
        start = max(0, int(centers_x[0] - 2 * step))
        stop = min(w, int(centers_x[-1] + 2 * step + 1))
        xs = np.arange(start, stop)
        radius = int(np.ceil(width / 2)) + 4
        dy = np.arange(-radius, radius + 1)[:, None]
        line = slope * xs + offset
        rows = np.rint(line).astype(int) + dy
        ys = np.clip(rows, 0, h - 1)
        signal = np.max(np.abs(a[ys, xs] - paper[ys, xs]), axis=2)
        observed = ink[ys, xs] & (rows == ys)
        wings = np.abs(dy) > width / 2 + 1
        weights = signal * observed * ~wings
        mass = weights.sum(axis=0)
        measured = (weights * ys).sum(axis=0) / np.maximum(mass, 1)
        inside = (xs >= centers_x[0]) & (xs <= centers_x[-1])
        clear_wings = ~(observed & wings).any(axis=0)
        fit = inside & clear_wings & (mass > 0) & (np.abs(measured - line) < 1.5)
        if fit.sum() >= 3:
            slope, offset = np.polyfit(xs[fit], measured[fit], 1)
        if abs(slope) > 0.025:
            continue
        line = slope * xs + offset
        center = np.rint(line).astype(int)
        phase = line - center
        rows = center + dy
        ys = np.clip(rows, 0, h - 1)
        profile = a[ys, xs] - paper[ys, xs]
        # Do not propagate a finite segment past its end into nearby writing.
        supported = (ink[ys, xs] & (np.abs(dy) <= width / 2 + 0.5)).any(axis=0)
        # A JPEG halo can bridge the gap between two unrelated dark character bars.
        # Require ink comparable to the measured rule along its actual centerline.
        depth = np.where(np.abs(dy) <= 1, np.max(np.abs(profile), axis=2), 0).max(axis=0)
        reference = depth[inside & supported]
        if reference.size == 0:
            continue
        supported &= depth >= max(6, 0.30 * np.median(reference))
        left = np.flatnonzero(~supported & (xs < centers_x[0]))
        right = np.flatnonzero(~supported & (xs > centers_x[-1]))
        if left.size:
            supported[:left[-1] + 1] = False
        if right.size:
            supported[right[0]:] = False
        # Aligned strokes of adjacent letters can vote in several strips. A rule must
        # also have a continuous run of support at its measured center.
        edges = np.flatnonzero(np.diff(np.r_[False, supported, False]))
        def meets_crossbar(i: int) -> bool:
            yy, xx = int(center[i]), xs[i]
            if not 0 <= yy < h:
                return False
            across = ink[:, max(0, xx - 3):xx + 4].any(axis=1)
            gaps = np.flatnonzero(~np.r_[False, across, False])
            a, b = np.searchsorted(gaps, [yy + 1, yy + 2])
            return a == b and gaps[b] - gaps[a - 1] - 1 >= 1.5 * text_height

        min_slender = max(min(w, _MIN_RULE_RUN), int(round(12.0 * thickness)))
        ext_margin = max(6, int(round(0.20 * text_height)))
        clean_cols = ~(ink[ys, xs] & (rows == ys) & wings).any(axis=0)
        for first, last in edges.reshape(-1, 2):
            seg_len = last - first
            extends = (
                (selection[0] > 0 and xs[first] <= max(0, selection[0] - ext_margin))
                or (selection[1] < w and xs[last - 1] >= min(w - 1, selection[1] + ext_margin))
            )
            # A page-wide line or a side of an enclosing table can terminate
            # inside the selection. Check for transverse rules at both ends.
            full_rule = xs[first] == 0 and xs[last - 1] == w - 1
            frame = (seg_len >= .85 * (selection[1] - selection[0]) and
                     meets_crossbar(first) and meets_crossbar(last - 1))
            if seg_len < min_slender:
                supported[first:last] = False
            elif not (extends or full_rule or frame):
                # Connected letter baseline serifs stay strictly inside the word box and have
                # glyph bodies attached along most columns; a genuine finite rule is mostly open.
                seg_clean = int(clean_cols[first:last].sum())
                if seg_len < 1.5 * text_height or seg_clean < max(12, int(0.35 * seg_len)):
                    supported[first:last] = False
        clean = supported & clean_cols
        if clean.sum() < 3:
            continue

        model, crossed = _rule_profile(profile, phase, clean, supported, binary)
        contrast = np.max(np.abs(model), axis=2)
        core = contrast >= np.maximum(6, 0.06 * contrast.max(axis=0))
        band = core.copy()
        for k in (1, 2):
            band[k:] |= core[:-k]
            band[:-k] |= core[k:]
        # Keep undisturbed samples, including anti-aliasing and ringing at both edges.
        if not binary:
            # A crossing seldom covers the entire thickness. Retain measured edge
            # detail where the sample agrees with the clean profile to within scan noise.
            deviation = profile - model
            error = np.max(np.abs(deviation), axis=2)
            agreement = np.maximum(0, 1 - (error / 24) ** 2) ** 2
            model += deviation * agreement[..., None]
        values = np.where(crossed[None, :, None], paper[ys, xs] + model, a[ys, xs])
        previous = strength[ys, xs]
        # Two rules can form a darker joint than either clean transverse profile.
        joint = (previous > 12) & (contrast > 12)
        joint &= np.max(np.abs(profile), axis=2) <= previous + contrast + 12
        values = np.where(joint[..., None], a[ys, xs], values)
        if binary:
            values = np.where(values < 128, 0, 255)
        take = band & supported & (rows == ys) & ((contrast >= previous) | joint)
        index = ys[take], np.broadcast_to(xs, ys.shape)[take]
        result[index] = values[take]
        strength[index] = np.maximum(contrast, previous)[take]


def erase_patch(pixels: np.ndarray, region: tuple[int, int, int, int], *, protect_lines: bool = True,
                seed: int = 0, inverted: bool = False) -> np.ndarray:
    """Return just the clipped replacement rectangle. An inverted mask has white ink."""
    if pixels.ndim != 3 or pixels.shape[2] < 1 or pixels.dtype != np.uint8:
        raise ValueError("pixels must be an H x W x C uint8 array")
    h, w = pixels.shape[:2]
    x0, y0, x1, y1 = region
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    out = pixels[y0:max(y0, y1), x0:max(x0, x1)].copy()
    if not out.size:
        return out
    rw, rh = x1 - x0, y1 - y0
    pad = max(64, min(144, max(rw, rh) // 4))
    left, top = max(0, x0 - pad), max(0, y0 - pad)
    tile = pixels[top:y1 + pad, left:x1 + pad]
    if inverted:
        tile = 255 - tile
    gray = tile[..., 0]
    binary = np.all((gray == 0) | (gray == 255)) and (tile.shape[2] == 1 or np.all(tile == gray[..., None]))
    box = (x0 - left, y0 - top, x1 - left, y1 - top)
    # 1-bit scans and MRC masks carry binary ink/paper without continuous-tone stripe patterns;
    # running directional stripe projection on binary tiles smears nearby diagonal letters into `box`.
    pattern = None if binary else _periodic_paper(tile, box)
    if binary:
        a = tile
        background = 255 if np.count_nonzero(gray) >= gray.size / 2 else 0
        ink = gray != background
        mask = ink
        paper = np.broadcast_to(np.float32(background), tile.shape)
        result = np.full_like(tile, background)
    elif pattern is not None:
        a = tile.astype(np.float32)
        paper = pattern
        ink = np.max(np.abs(a - paper), axis=2) > 6
        mask = _box_sum(ink, 2) > 0
        result = paper.copy()
    else:
        a = tile.astype(np.float32)
        paper, ink, mask, is_photo = _paper_and_ink(a, box)
        if not mask.any():
            return out
        if is_photo:
            result = paper.copy()
        else:
            # Retain scan/JPEG grain on noisy paper; on noiseless/flat paper keep smooth paper.
            sig_clean = _clean_sigma(a, ~mask)
            if sig_clean is not None:
                sigma_est = float(np.max(sig_clean))
            else:
                diffs_clean = [np.abs(np.diff(a, axis=i)).reshape(-1, a.shape[2]) for i in (0, 1) if a.shape[i] > 1]
                sigma_est = float(np.max(np.median(np.concatenate(diffs_clean), axis=0)) / 0.954) if diffs_clean else 0.0
            result = _paper_grain(a, paper, mask, np.random.default_rng(seed)) if sigma_est >= 0.8 else paper.copy()
    if protect_lines and ink.any():
        strength = np.full(ink.shape, -1, np.float32)
        # The short dimension also handles a vertical selection. A straight stroke
        # wholly inside a word must be substantially longer than a letter to survive.
        height = min(x1 - x0, y1 - y0)
        _restore_rules(a, paper, ink, result, strength, binary, (x0 - left, x1 - left), height)
        _restore_rules(a.swapaxes(0, 1), paper.swapaxes(0, 1), ink.T, result.swapaxes(0, 1),
                       strength.T, binary, (y0 - top, y1 - top), height)
    inner = np.s_[y0 - top:y1 - top, x0 - left:x1 - left]
    values = np.rint(result[inner]).clip(0, 255).astype(np.uint8)
    if inverted:
        np.subtract(255, values, out=values)
    np.copyto(out, values, where=mask[inner][..., None])
    return out


def harmonic_paper_fill(tile: np.ndarray, unknown: np.ndarray) -> np.ndarray:
    """Reconstruct a smooth 2D local paper surface across ``unknown`` from ``~unknown`` (Laplace fill)."""
    import cv2

    a = tile[:, :, None] if tile.ndim == 2 else tile
    if not unknown.any() or unknown.all():
        return a.astype(np.float32)
    h, w, c = a.shape
    known = ~unknown
    base = a.astype(np.float32)
    if h >= 3 and w >= 3:
        med = cv2.medianBlur(a if c > 1 else a[..., 0], 3).reshape(h, w, c).astype(np.float32)
        base = np.where(known[..., None], med, base)

    levels_sum = [base * known[..., None].astype(np.float32)]
    levels_w = [known.astype(np.float32)]
    levels_unk = [unknown]
    while min(levels_w[-1].shape) > 2 and levels_unk[-1].any():
        prev_s = levels_sum[-1]
        prev_w = levels_w[-1]
        ph, pw = prev_w.shape
        nh, nw = max(1, (ph + 1) // 2), max(1, (pw + 1) // 2)
        ws = cv2.resize(prev_w, (nw, nh), interpolation=cv2.INTER_AREA)
        ss = cv2.resize(prev_s, (nw, nh), interpolation=cv2.INTER_AREA).reshape(nh, nw, c)
        levels_sum.append(ss)
        levels_w.append(ws)
        levels_unk.append(ws <= 1e-5)

    top_w = levels_w[-1]
    top_s = levels_sum[-1]
    if (top_w > 1e-5).any():
        fallback = (top_s[top_w > 1e-5].sum(axis=0) / top_w[top_w > 1e-5].sum()).astype(np.float32)
    else:
        fallback = np.median(base[known], axis=0).astype(np.float32)
    u = np.where(top_w[..., None] > 1e-5, top_s / np.maximum(top_w[..., None], 1e-6), fallback[None, None, :])

    for lvl in range(len(levels_w) - 2, -1, -1):
        lh, lw = levels_w[lvl].shape
        u = cv2.resize(u, (lw, lh), interpolation=cv2.INTER_LINEAR).reshape(lh, lw, c)
        w_l = levels_w[lvl]
        if lvl == 0:
            u = np.where(known[..., None], base, u)
            unk_l = unknown
            iters = 40
        else:
            k_l = w_l > 0.25
            val_l = levels_sum[lvl] / np.maximum(w_l[..., None], 1e-6)
            u = np.where(k_l[..., None], val_l, u)
            unk_l = ~k_l
            iters = 20
        if not unk_l.any():
            continue
        for _ in range(iters):
            p = np.pad(u, ((1, 1), (1, 1), (0, 0)), mode="edge")
            avg = 0.25 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:])
            u = np.where(unk_l[..., None], avg, u)
    return u


def is_clean_paper_hole(
    orig: np.ndarray,
    view: np.ndarray,
    paper: np.ndarray,
    known: np.ndarray,
    hole: np.ndarray,
) -> bool:
    """True when ``view[hole]`` already lies within ``orig[known]``'s leave-hole-out paper variation."""
    import cv2

    if not hole.any():
        return True
    orig_f = (orig[:, :, None] if orig.ndim == 2 else orig).astype(np.float32)
    view_f = (view[:, :, None] if view.ndim == 2 else view).astype(np.float32)
    hys, hxs = np.nonzero(hole)
    span_min = min(int(hys.max() - hys.min() + 1), int(hxs.max() - hxs.min() + 1))
    r_in = max(2, min(6, (span_min + 1) // 2))
    r_out = r_in + 4
    kf = known.astype(np.float32)
    vf = orig_f * kf[..., None]
    k_out, k_in = 2 * r_out + 1, 2 * r_in + 1
    w_ann = (
        cv2.boxFilter(kf, cv2.CV_32F, (k_out, k_out), normalize=False, borderType=cv2.BORDER_CONSTANT)
        - cv2.boxFilter(kf, cv2.CV_32F, (k_in, k_in), normalize=False, borderType=cv2.BORDER_CONSTANT)
    )
    s_ann = (
        cv2.boxFilter(vf, cv2.CV_32F, (k_out, k_out), normalize=False, borderType=cv2.BORDER_CONSTANT)
        - cv2.boxFilter(vf, cv2.CV_32F, (k_in, k_in), normalize=False, borderType=cv2.BORDER_CONSTANT)
    ).reshape(orig_f.shape)
    valid_ann = known & (w_ann >= 4.0)
    if int(valid_ann.sum()) >= 8:
        ann_pred = s_ann[valid_ann] / w_ann[valid_ann, None]
        ann_err = np.abs(orig_f[valid_ann] - ann_pred).max(axis=1)
        clean_ceil = float(np.quantile(ann_err, 0.99))
    else:
        clean_ceil = 0.0
    write_resid = np.abs(view_f[hole] - paper[hole]).max(axis=1)
    return float(np.quantile(write_resid, 0.95)) <= max(1.0, clean_ceil + 1.0)


def erase_region(pixels: np.ndarray, region: tuple[int, int, int, int], *, protect_lines: bool = True,
                 seed: int = 0) -> np.ndarray:
    """Return an independent image with ink erased only inside the half-open rectangle."""
    patch = erase_patch(pixels, region, protect_lines=protect_lines, seed=seed)
    out = pixels.copy()
    if patch.size:
        x, y = max(0, region[0]), max(0, region[1])
        out[y:y + patch.shape[0], x:x + patch.shape[1]] = patch
    return out
