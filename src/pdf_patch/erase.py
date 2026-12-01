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


def _paper_and_ink(a: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find ink against uneven paper and re-estimate tone from unmarked samples."""
    paper = _coarse_paper(a)
    # MAD of first differences measures grain without including the illumination gradient.
    diffs = [np.abs(np.diff(a, axis=i)).reshape(-1, a.shape[2]) for i in (0, 1) if a.shape[i] > 1]
    sigma = np.median(np.concatenate(diffs), axis=0) / 0.954 if diffs else np.zeros(a.shape[2])
    threshold = np.maximum(8, 4.5 * sigma)
    ink = (np.abs(a - paper) > threshold).any(axis=2)
    # Exclude antialiasing and ringing before estimating the local paper colour.
    mask = _box_sum(ink, 2) > 0
    clean = ~mask
    missing = np.ones_like(clean)
    for radius in (8, 16, 32, 64):
        count = _box_sum(clean, radius)
        enough = missing & (count >= 12)
        if enough.any():
            total = _box_sum(a * clean[..., None], radius)
            paper[enough] = total[enough] / count[enough, None]
            missing[enough] = False
        if not missing.any():
            break
    return paper, ink, mask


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


def _periodic_paper(tile: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray | None:
    """Continue a repeating printed background from its phase on both sides of the word."""
    x0, y0, x1, y1 = box
    best = None
    for axis, lo, hi in ((0, y0, y1), (1, x0, x1)):
        rows = tile.swapaxes(0, axis)
        edges = [r[:, ::max(1, rows.shape[1] // 96)].astype(np.int16)
                 for r in (rows[:lo], rows[hi:]) if len(r) >= 8]
        if not edges:
            continue
        def error(lag):
            diffs = [np.abs(e[lag:] - e[:-lag]).max(axis=2) for e in edges if len(e) >= lag + 4]
            return sum(np.minimum(d, 64).sum() for d in diffs) / sum(d.size for d in diffs)

        limit = min(48, max(len(e) for e in edges) // 2)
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
        return None
    _, period, axis, lo, hi = best
    rows = tile.swapaxes(0, axis)
    model = np.empty_like(rows, dtype=np.float32)
    for phase in range(period):
        indices = np.arange(phase, len(rows), period)
        above, below = indices[indices < lo][-3:], indices[indices >= hi][:3]
        if not len(above) or not len(below):
            samples = np.concatenate([above, below])
            model[indices] = np.median(rows[samples], axis=0)
        else:
            first, last = np.median(rows[above], axis=0), np.median(rows[below], axis=0)
            weight = np.clip((indices - np.median(above)) / (np.median(below) - np.median(above)), 0, 1)
            model[indices] = first + (last - first) * weight[:, None, None]
    model = model.swapaxes(0, axis)
    residual = np.abs(model[y0:y1, x0:x1] - tile[y0:y1, x0:x1]).max(axis=2)
    return model if np.mean(residual <= 7) >= .4 else None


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

        for first, last in edges.reshape(-1, 2):
            extends = xs[first] < selection[0] - 2 or xs[last - 1] >= selection[1] + 2
            # A page-wide line or a side of an enclosing table can terminate
            # inside the selection. Check for transverse rules at both ends.
            full_rule = xs[first] == 0 and xs[last - 1] == w - 1
            frame = (last - first >= .85 * (selection[1] - selection[0]) and
                     meets_crossbar(first) and meets_crossbar(last - 1))
            if last - first < min(w, _MIN_RULE_RUN) or (not (extends or full_rule or frame)
                                                      and last - first < 1.5 * text_height):
                supported[first:last] = False
        clean = supported & ~(ink[ys, xs] & (rows == ys) & wings).any(axis=0)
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
    left, top = max(0, x0 - 64), max(0, y0 - 64)
    tile = pixels[top:y1 + 64, left:x1 + 64]
    if inverted:
        tile = 255 - tile
    gray = tile[..., 0]
    binary = np.all((gray == 0) | (gray == 255)) and (tile.shape[2] == 1 or np.all(tile == gray[..., None]))
    box = (x0-left, y0-top, x1-left, y1-top)
    pattern = _periodic_paper(tile, box)
    if pattern is not None:
        a = tile.astype(np.float32)
        paper = pattern
        ink = np.max(np.abs(a - paper), axis=2) > 6
        mask = _box_sum(ink, 1) > 0
        result = paper.copy()
    elif binary:
        a = tile
        background = 255 if np.count_nonzero(gray) >= gray.size / 2 else 0
        ink = gray != background
        mask = ink
        paper = np.broadcast_to(np.float32(background), tile.shape)
        result = np.full_like(tile, background)
    else:
        a = tile.astype(np.float32)
        paper, ink, mask = _paper_and_ink(a)
        if not mask.any():
            return out
        result = _paper_grain(a, paper, mask, np.random.default_rng(seed))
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


def erase_region(pixels: np.ndarray, region: tuple[int, int, int, int], *, protect_lines: bool = True,
                 seed: int = 0) -> np.ndarray:
    """Return an independent image with ink erased only inside the half-open rectangle."""
    patch = erase_patch(pixels, region, protect_lines=protect_lines, seed=seed)
    out = pixels.copy()
    if patch.size:
        x, y = max(0, region[0]), max(0, region[1])
        out[y:y + patch.shape[0], x:x + patch.shape[1]] = patch
    return out
