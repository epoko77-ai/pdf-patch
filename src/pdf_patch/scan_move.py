"""Translate whole clusters on a placement's native grid. All witnesses live for one edit."""
from __future__ import annotations

import math
from dataclasses import replace
from fractions import Fraction

import cv2
import numpy as np

from . import erase, memo
from .scan_types import Box, Cluster, Frame, LineMetrics, Move, Registration, ScanRefusal, Window


def _bounds(mask: np.ndarray) -> Box:
    ys, xs = np.nonzero(mask)
    return (int(xs.min()), int(ys.min()), int(xs.max())+1, int(ys.max())+1)


def _slice(box: Box):
    x, y, r, b = box
    return np.s_[y:b, x:r]


def _shift(frame: Frame, advance: int) -> tuple[int, int]:
    cross = round(advance * math.tan(frame.skew))
    return (advance, cross) if frame.advance == "x" else (cross, advance)


def plan_shifts(reg: Registration, metrics: LineMetrics | None, need_px: int) -> tuple[Move, ...]:
    """Allocate integer growth along the reading axis, preserving intra-word spacing."""
    own = [c.order for c in reg.clusters if c.kind == "own"]
    if not own or not need_px:
        return ()
    delta = math.ceil(abs(need_px)) * (1 if need_px > 0 else -1)
    leading = delta if reg.alignment == "right" else (round(delta/2) if reg.alignment == "centre" else 0)
    moves = []
    for i, cluster in enumerate(reg.clusters):
        if cluster.kind != "peer":
            continue
        along = -leading if cluster.order < min(own) else delta-leading
        if along:
            moves.append(Move(i, _shift(reg.frame, along*reg.frame.sign)))
    return tuple(moves)


def layer_periods(window):
    """Mask-grid displacement that preserves foreground sample phase on each axis."""
    a, b, c, d, _, _ = window.layer_to_window["fg"]
    if b or c:
        return (1, 1)
    # A ratio p/q repeats its native sampling phase after p mask samples.
    # Translation of the crop origin does not change this period.
    steps = []
    for value, size in zip((a, d), window.layers["fg"].shape[1::-1]):
        ratio = Fraction(abs(value)).limit_denominator(size)
        if abs(float(ratio)-abs(value)) > np.spacing(np.float32(abs(value))):
            return (1, 1)
        steps.append(ratio.numerator)
    return tuple(steps)


def layer_aligned_shift(window, frame, distance, side):
    """Fit a peer's final movement to the foreground sample lattice and its word gap."""
    shift = _shift(frame, distance)
    if not distance or "fg" not in window.layers:
        return shift
    steps = layer_periods(window)
    along = int(frame.advance == "y")
    step = steps[along]
    # Push an expanding suffix farther; a contracting suffix may only be
    # pulled as far as its measured gap allows. Mirror this on the left.
    dist = (math.ceil if side > 0 else math.floor)(distance/step)*step
    cross = round(dist*math.tan(frame.skew)/steps[1-along])*steps[1-along]
    return (dist, cross) if along == 0 else (cross, dist)


def _indices(reg: Registration, move: Move):
    cluster = reg.clusters[move.cluster]
    x, y, _, _ = cluster.bbox
    cy, cx = np.nonzero(cluster.mask)
    sy, sx = cy+y, cx+x
    keep = ~reg.foreign[sy, sx]
    sy, sx = sy[keep], sx[keep]
    return sy, sx, sy+move.shift[1], sx+move.shift[0]


def footprints(reg: Registration, moves: tuple[Move, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Validate every destination before clearing any source, including overlapping chains."""
    clear = reg.own.copy() & ~reg.foreign
    dest = np.zeros_like(clear)
    h, w = clear.shape
    for m in moves:
        if reg.clusters[m.cluster].kind != "peer":
            raise ScanRefusal("neighbour_risk", {"reason": "non_peer_move"})
        sy, sx, dy, dx = _indices(reg, m)
        if ((dy < 0) | (dy >= h) | (dx < 0) | (dx >= w)).any():
            raise ScanRefusal("no_room", {"reason": "move_out_of_bounds"})
        if dest[dy, dx].any():
            raise ScanRefusal("no_room", {"reason": "moving_peers_overlap"})
        clear[sy, sx] = True
        dest[dy, dx] = True
    if reg.stationary_specks is not None:
        # Already-black debris stays outside the write footprint, even
        # when a black tail sample lands on the same 1-bit sample.
        dest &= ~reg.stationary_specks
    if (dest & reg.foreign).any() or (dest & (reg.labels != 0) & ~clear).any():
        raise ScanRefusal("neighbour_risk", {"reason": "stationary_ink_collision"})
    return clear, dest


def fit_word_gaps(reg: Registration, moves: tuple[Move, ...], *, minimum_gap: int | None = None) -> tuple[Move, ...]:
    """Spend available word gaps to clear stationary ink before committing the moves."""
    try:
        footprints(reg, moves)
        return moves
    except ScanRefusal as exc:
        if exc.detail.get("reason") not in ("stationary_ink_collision", "moving_peers_overlap") or reg.frame.advance != "x":
            raise
        refusal = exc

    fixed = (reg.labels != 0) & ~reg.own
    for move in moves:
        ys, xs, _, _ = _indices(reg, move)
        fixed[ys, xs] = False
    fixed |= reg.foreign
    gap_floor = math.ceil(.3*(reg.band[1]-reg.band[0])) if minimum_gap is None else minimum_gap

    def clears(ys, xs, advance):
        dx, dy = _shift(reg.frame, advance)
        y, x = ys+dy, xs+dx
        return (not x.size or (0 <= x.min() and x.max() < fixed.shape[1] and 0 <= y.min()
                and y.max() < fixed.shape[0] and not fixed[y, x].any()))

    fitted = {}
    for sign in (-1, 1):
        side = [m for m in moves if m.shift[0]*sign > 0]
        side.sort(key=lambda m: -sign*reg.clusters[m.cluster].bbox[0])
        next_edge = None
        feasible = []
        for move in side:
            cluster = reg.clusters[move.cluster]
            left, _, right, _ = cluster.bbox
            inner, outer = (left, right) if sign > 0 else (-right, -left)
            limit = abs(move.shift[0])
            if next_edge is not None:
                gap = max(0, next_source-outer)
                min_gap = min(gap, gap_floor)
                limit = next_edge-min_gap-outer
            ys, xs, _, _ = _indices(reg, move)

            # Work back from the physical line limit to find the capacity at
            # each gap. A far peer may need to move further to make room inward.
            maximum = next((s for s in range(limit, 0, -1) if clears(ys, xs, sign*s)), None)
            if maximum is None:
                raise refusal
            feasible.append((move, inner, outer, maximum, ys, xs))
            next_source, next_edge = inner, inner+maximum

        previous_edge = None
        for move, inner, outer, maximum, ys, xs in reversed(feasible):
            minimum = 1
            if previous_edge is not None:
                gap = max(0, inner-previous_source)
                min_gap = min(gap, gap_floor)
                minimum = max(1, previous_edge+min_gap-inner)
            planned = abs(move.shift[0])
            choices = sorted(range(minimum, maximum+1), key=lambda s: (abs(s-planned), s))
            step = next((s for s in choices if clears(ys, xs, sign*s)), None)
            if step is None:
                raise refusal
            fitted[move.cluster] = Move(move.cluster, _shift(reg.frame, sign*step))
            previous_source, previous_edge = outer, outer+step
    result = tuple(fitted[m.cluster] for m in moves)
    footprints(reg, result)
    return result


def rigid_sides(reg: Registration, moves: tuple[Move, ...]) -> tuple[Move, ...]:
    """Translate all moving source ink on one side of the edit by one common vector.

    A side whose components received different vectors keeps no word, and no
    gap between words, intact. Use the farthest component's vector, or the
    largest smaller one down to the smallest vector already planned on that
    side, at which every component clears stationary ink. Otherwise keep the
    planned moves unchanged.
    """
    axis = 0 if reg.frame.advance == "x" else 1
    result = list(moves)
    for direction in (1, -1):
        side = [i for i, m in enumerate(moves) if m.shift[axis]*direction > 0]
        if len({moves[i].shift for i in side}) < 2:
            continue
        farthest = max(side, key=lambda i: direction*reg.clusters[moves[i].cluster].bbox[axis])
        lowest = min(abs(moves[i].shift[axis]) for i in side)
        for along in range(abs(moves[farthest].shift[axis]), lowest-1, -1):
            vector = _shift(reg.frame, direction*along)
            trial = list(result)
            for i in side:
                trial[i] = Move(moves[i].cluster, vector)
            try:
                footprints(reg, tuple(trial))
            except ScanRefusal:
                continue
            result = trial
            break
    return tuple(result)


def translate_coverage(samples, reg, moves, paper):
    """Preserve native opacity as well as the binary support of soft foreground masks."""
    clear, _ = footprints(reg, moves)
    result = samples.copy()
    result[clear] = paper
    for m in moves:
        sy, sx, dy, dx = _indices(reg, m)
        result[dy, dx] = samples[sy, sx]
    return result


def layer_indices(window: Window, name: str, y, x):
    """Map window sample centres to the containing native layer samples."""
    a, b, c, d, e, f = window.layer_to_window[name]
    det = a*d-b*c
    px, py = x+.5-e, y+.5-f
    lx = np.floor((d*px-c*py)/det).astype(np.intp)
    ly = np.floor((a*py-b*px)/det).astype(np.intp)
    return ly, lx


@memo.arrays(maxsize=8)  # A stock-face retry redraws from the clean input: same tile, same model.
def _paper_model(samples: np.ndarray, hint: Box, *, exact_columns=False) -> np.ndarray:
    """Reconstruct a line's stock using the erase engine's stripe / gradient models."""
    tile = samples if samples.ndim == 3 else samples[..., None]
    x, y, r, b = hint
    # Measure quiet stock above/below the printed run. On flat stock this also
    # recovers weak antialias samples which a thresholded erase patch would retain.
    strips = np.concatenate((tile[:y], tile[b:]), axis=0)
    flat_columns = None
    if len(strips):
        columns = np.median(strips, axis=0)
        if np.percentile(np.abs(strips-columns), 95) <= 1:
            return np.broadcast_to(np.rint(columns).astype(np.uint8), tile.shape)
        if exact_columns and y > 0 and b < len(tile):
            # A solid panel can share a scan line with a photograph or other
            # texture. If both sides of a column agree, its exact paper sample
            # survives even when a single paper model cannot describe the line.
            flat_columns = np.all(strips.max(axis=0) == strips.min(axis=0), axis=1)
    a = tile.astype(np.float32)
    paper = erase._periodic_paper(tile, hint)
    if paper is None:
        paper, _, _, _ = erase._paper_and_ink(a, hint)
    stock = np.rint(paper).clip(0, 255).astype(np.uint8)
    if flat_columns is not None:
        stock[:, flat_columns] = strips[0, flat_columns]
    return stock


def _peer_skew(points, height: int, fallback: float) -> float:
    """Fit the common body baseline. Descenders vote for a different intercept."""
    if len({peer for _, _, peer in points}) < 2:
        return fallback
    # Limit candidate pairs on a very long line while keeping the entire span.
    anchors = sorted(points)[::max(1, math.ceil(len(points)/48))]
    x, y, group = np.array(points).T
    best = None
    for i, (left, bottom, peer) in enumerate(anchors):
        for right, base, other in anchors[i+1:]:
            if other == peer or right-left < 2*height:
                continue
            slope = (base-bottom)/(right-left)
            residual = np.abs(y-bottom-slope*(x-left))
            inliers = residual <= 1
            if inliers.sum() < 3 or len(np.unique(group[inliers])) < 2:
                continue
            score = (int(inliers.sum()), -float(residual[inliers].sum()), -abs(slope))
            if best is None or score > best[0]:
                best = score, inliers
    if best is None or best[1].sum() <= len(points)/2:
        return fallback
    support = best[1]
    groups, counts = np.unique(group[support], return_counts=True)
    stable = groups[counts >= 2]
    if len(stable) < 2:
        return fallback
    support &= np.isin(group, stable)
    xs, ys = x[support], y[support]
    if np.ptp(ys) <= 1:
        return 0.
    return math.atan(float(np.polyfit(xs, ys, 1)[0]))


@memo.arrays(maxsize=4)  # Each checked trial asks about the same source region.
def _segments(roi, length):
    return cv2.HoughLinesP(roi, 1, np.pi/360, length//2, minLineLength=length, maxLineGap=1)


def _diagonal_strike(ink, hint):
    """Find a straight pen crossing printed cells and continuing beyond the word."""
    l, t, r, b = hint
    height = max(1, b-t)
    left, right = max(0, l-4*height), min(ink.shape[1], r+4*height)
    top, bottom = max(0, t-height), min(ink.shape[0], b+height)
    roi = np.ascontiguousarray(ink[top:bottom, left:right], np.uint8)
    length = max(2, math.ceil(3*height))
    if roi.shape[1] < length or not roi.any():
        return None
    lines = _segments(roi, length)
    if lines is None:
        return None
    lines = sorted(lines.reshape(-1,4), key=lambda p: -abs(int(p[2])-int(p[0])))
    for x, y, ex, ey in lines:
        if ex <= x:
            continue
        slope = (ey-y)/(ex-x)
        offset = y-slope*x
        start, end = max(l-left, x), min(r-left, ex)
        if (end-start < height or min(x+left-l, r-ex-left) > -.4*height
                or min(offset+slope*start, offset+slope*end) > b-top
                or max(offset+slope*start, offset+slope*end) < t-top):
            continue
        # Ink columns containing just the pen give an independent estimate
        # of its centre and thickness. A junction with a glyph widens them.
        columns, centres, widths = [], [], []
        for col in range(int(x), int(ex)+1):
            row = round(offset+slope*col)
            if not (0 <= row < roi.shape[0] and roi[row,col]):
                continue
            a = row
            while a and roi[a-1,col]:
                a -= 1
            z = row+1
            while z < roi.shape[0] and roi[z,col]:
                z += 1
            if 0 < a and z < roi.shape[0] and z-a <= math.ceil(height*.3):
                columns.append(col)
                centres.append((a+z-1)/2)
                widths.append(z-a)
        if len(columns) < max(2, .25*(ex-x)) or np.ptp(columns) < 2*height:
            continue
        columns, centres, widths = map(np.asarray, (columns, centres, widths))
        thin = widths <= np.median(widths)
        if np.ptp(columns[thin]) < 2*height:
            continue
        slope, offset = np.polyfit(columns[thin], centres[thin], 1)
        if np.percentile(abs(centres[thin]-(slope*columns[thin]+offset)), 90) > 1:
            continue
        yy, xx = np.ogrid[:roi.shape[0], :roi.shape[1]]
        pen = float(np.median(widths[thin]))
        clear = ((widths == pen) & (columns > x+height/2) & (columns < ex-height/2)
                 & (abs(centres-(slope*columns+offset)) <= .75))
        if clear.sum() < 2 or np.ptp(columns[clear]) < height:
            continue
        # A digitised straight stroke steps one row at a time. Fit the
        # narrowest parallel strip containing its measured row centres.
        # Both limits come from the uncertainty of one native raster sample.
        axis = columns[clear]-np.mean(columns[clear])
        ys = centres[clear]
        uncertainty = 1.5/np.ptp(axis)
        low, high = slope-uncertainty, slope+uncertainty
        for _ in range(24):
            first, last = (2*low+high)/3, (low+2*high)/3
            if np.ptp(ys-first*axis) <= np.ptp(ys-last*axis):
                high = last
            else:
                low = first
        fitted = (low+high)/2
        ends = ys-fitted*axis
        centre = fitted*(xx-np.mean(columns[clear]))+(ends.min()+ends.max())/2
        upper = np.floor(centre-(pen-1)/2+.5)
        lower = np.floor(centre+(pen-1)/2+.5)
        stripe = (yy >= upper) & (yy <= lower)
        occupied = (stripe & roi).any(axis=0).astype(np.uint8)
        runs = np.flatnonzero(np.diff(np.pad(occupied, 1))).reshape(-1,2)
        for first, last in runs:
            if first <= x+1 and last >= ex:
                protected = np.zeros_like(ink)
                protected[top:bottom,left+first:left+last] = (stripe & roi)[:,first:last]
                return protected
    return None


def register_clusters(window: Window, hint: Box, peers: list[Box], alignment: str,
                      *, blank: bool = False, placement_skew: float = 0., struck: bool = False,
                      column_peers: bool = False) -> Registration:
    """T1 adapter. Existing layout boxes seed labels in a larger, unclipped native window."""
    return register_components(window, hint, peers, alignment, blank=blank,
                               placement_skew=placement_skew, struck=struck,
                               column_peers=column_peers)[0]


def register_components(window, hint, peers, alignment, *, blank=False,
                        placement_skew=0., struck=False, column_peers=False):
    """Return the registration and native CC statistics from the same labelling pass."""
    h, w = window.shape
    boxes = [hint, *peers]
    line = (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))
    samples = window.layers[window.ink_layer]
    if window.kind == "mrc":
        ink = samples
    elif window.kind == "bilevel":
        ink = samples.reshape(h, w) != (255 if np.median(samples) >= 128 else 0)
    else:
        tile = samples.reshape(h, w, -1)
        depth = np.abs(tile.astype(np.int16)-_paper_model(tile, line)).max(axis=2)
        quiet = np.concatenate((depth[:line[1]].ravel(), depth[line[3]:].ravel()))
        noise = np.median(quiet) / .6745 if quiet.size else 0.
        peak = np.percentile(depth[_slice(hint)], 93) if hint[2]>hint[0] and hint[3]>hint[1] else 0.
        core = depth > max(5., 5*noise, .18*peak)
        # Grow only real fringe adjacent to a visible core. JPEG ringing elsewhere is stock.
        collar = cv2.dilate(core.astype(np.uint8), np.ones((3, 3), np.uint8))
        ink = core | ((collar != 0) & (depth > 2*noise))
    strike = _diagonal_strike(ink, hint) if struck and not blank else None
    if strike is not None:
        ink = ink & ~strike
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    sets = [[] for _ in boxes]
    height = max(1, hint[3]-hint[1])
    # The first mode of the horizontal gap histogram measures within-word spacing.
    # Overlapping projections join detached dots to their stems. Punctuation may
    # lie just beyond the old cluster seed, even wholly outside its height.
    band = ink[max(0, line[1]):min(h, line[3])]
    cols = np.flatnonzero(band.any(axis=0))
    gaps = np.diff(cols)-1
    small = gaps[(gaps > 0) & (gaps <= height/2)]
    attach = min(height/2, 2*np.median(small)) if len(small) else height/4
    for label, (x, y, width, tall, area) in enumerate(stats[1:], 1):
        r, b = x+width, y+tall
        # Rules and objects bridging lines cannot be severed by a band boundary.
        if tall > 2.3*height or width > max(box[2]-box[0] for box in boxes) + height:
            overlaps = [(max(x, l), max(y, t), min(r, right), min(b, bot))
                        for l, t, right, bot in peers
                        if x < right and l < r and y < bot and t < b]
            if overlaps:
                component = (labels[y:b, x:r] == label).astype(np.uint8)
                length = max(2, math.ceil(2*height))
                rules = np.zeros_like(component)
                for kernel in ((1, length), (length, 1)):
                    rules |= cv2.morphologyEx(component, cv2.MORPH_OPEN, np.ones(kernel, np.uint8))
                body = component & ~rules
                if any(body[t-y:bot-y, l-x:right-x].any() for l, t, right, bot in overlaps):
                    raise ScanRefusal("neighbour_risk", {"reason": "peer_fused_to_rule"})
            continue
        best, score = None, 0.
        for i, (l, t, right, bot) in enumerate(boxes):
            if blank and i == 0:
                continue
            ox = min(right, r)-max(l, x)
            oy = min(bot, b)-max(t, y)
            overlap = max(0, ox)*max(0, oy)/(width*tall)
            if overlap > 0:
                hits = labels[max(y, t):min(b, bot), max(x, l):min(r, right)]
                if not np.any(hits == label):
                    continue
                candidate = 1 + overlap
            elif (i and column_peers and ox >= .6*min(width, right-l)
                  and width <= 1.25*height and tall < .4*height and -oy <= .20*height
                  and max(b, bot)-min(y, t) <= 1.25*height):
                # A detached jamo can project across the body of its own
                # upright syllable, with a gutter before its other strokes.
                candidate = 1-max(0, -oy)/(height+1)
            elif i and max(tall, width) < height/2:
                # A trailing comma on a tilted baseline can miss the seed
                # in both axes. Use its two-dimensional gap to the word.
                gap = math.hypot(max(0, -ox), max(0, -oy))
                if gap > attach:
                    continue
                candidate = 1 - gap/(attach+1)
            else:
                continue
            if candidate > score:
                best, score = i, candidate
        if best is not None:
            sets[best].append(label)

    order = sorted(range(len(boxes)), key=lambda i: boxes[i][0])
    clusters = []
    own = np.zeros((h, w), bool)
    foreign = ink.copy()
    baselines = []
    for rank, index in enumerate(order):
        ids = sets[index]
        if not ids:
            if index and peers:
                raise ScanRefusal("neighbour_risk", {"reason": "unregistered_peer"})
            continue
        parts = stats[ids]
        x, y = parts[:, :2].min(axis=0)
        r, b = (parts[:, :2] + parts[:, 2:4]).max(axis=0)
        bbox = int(x), int(y), int(r), int(b)
        mask = np.isin(labels[_slice(bbox)], ids)
        kind = "peer" if index else "own"
        if not index:
            own[_slice(bbox)] = mask
        foreign[_slice(bbox)] &= ~mask
        clusters.append(Cluster(bbox, mask, kind, rank))
        if index:
            for label, (left, top, width, tall, _) in zip(ids, parts):
                if height*.4 <= tall <= 1.5*height and width <= 1.5*height:
                    bottom = top+tall
                    feet = np.flatnonzero(labels[bottom-1, left:left+width] == label)
                    baselines.append((left+float(np.median(feet))+.5, bottom, index))
    skew = _peer_skew(baselines, height, placement_skew)
    if strike is not None:
        foreign |= strike
    confidence = {"ownership": "inferred"}
    if strike is not None:
        confidence["strike"] = "measured"
    return Registration(Frame("x", 1, 0, skew), (line[1], line[3]), labels, own, foreign,
                        tuple(clusters), _bounds(own) if own.any() else hint, False, (),
                        "centre" if alignment == "center" else alignment, confidence), stats


def _backing_paper(tile, bounds):
    """Estimate the stock underneath a backing-plane impression."""
    _, top, _, bottom = bounds
    h = tile.shape[0]
    height = bottom-top
    # On a smooth backing, the optical blur itself contaminates the paper
    # immediately beside a mask edge. Interpolate between unprinted strips
    # one body height away. Retain the erase engine's patterned-stock model
    # where those two strips do not support a smooth local paper surface.
    paper = _paper_model(tile, bounds, exact_columns=True)
    low, high = max(0, top-height), min(h, bottom+height)
    upper, lower = tile[:low], tile[high:]
    if len(upper) and len(lower):
        upper_colour, lower_colour = (np.median(x, axis=0) for x in (upper, lower))
        row0 = (low-1)/2
        row1 = (high+h-1)/2
        fraction = ((np.arange(h)-row0)/(row1-row0)).clip(0, 1)
        smooth = np.rint(upper_colour+(lower_colour-upper_colour)*fraction[:, None, None])
        bands = np.r_[0:low, high:h]
        deviation = np.abs(smooth[bands]-tile[bands])
        # Compare cross-row paper variation with its native difference noise.
        # A steady strip with quantized colour can span one digital level.
        noise_samples = np.concatenate([np.diff(strip.astype(float),axis=0)
                                        for strip in (upper, lower)])
        if len(noise_samples):
            stable = np.quantile(deviation,.75,axis=0) <= 1+np.quantile(abs(noise_samples),.95,axis=0)
            paper = np.where(stable, smooth, paper).astype(np.uint8)
    return paper


def _backing_stroke_contrast(tile, owner, direction, distance):
    # A ruled line or a shadow across the writing band can be darker than
    # the upper and lower paper controls without carrying any of the glyph.
    # At each occupied sample compare the backing with the nearest exposed
    # paper on both sides in the same row. A linear paper ramp cancels.
    rim = (distance >= 1) & (distance < 2)
    ink_level = tile @ direction
    contrasts = []
    for y in np.flatnonzero((owner > 0).any(axis=1)):
        xs = np.flatnonzero(rim[y])
        if len(xs) < 2:
            continue
        ink_x = np.flatnonzero(owner[y] > 0)
        ink_x = ink_x[(ink_x > xs[0]) & (ink_x < xs[-1])]
        if ink_x.size:
            contrasts.extend(ink_level[y, ink_x] - np.interp(ink_x, xs, ink_level[y, xs]))
    return bool(contrasts) and np.median(contrasts) > abs(direction).sum()


def _move_backing(window, key, registration, moves, clear):
    """Carry a measured backing-plane impression with the nearest foreground body."""
    source = window.layers[key]
    tile = source.reshape(*source.shape[:2], -1)
    h, w = tile.shape[:2]
    owner = np.zeros((h, w), np.int32)

    def project(y, x, value):
        iy, ix = layer_indices(window, key, y, x)
        valid = (iy >= 0) & (ix >= 0) & (iy < h) & (ix < w)
        owner[iy[valid], ix[valid]] = value

    project(*np.nonzero(registration.own & clear), 1)
    vectors = list(dict.fromkeys(move.shift for move in moves))
    for move in moves:
        sy, sx, _, _ = _indices(registration, move)
        project(sy, sx, 2 + vectors.index(move.shift))
    # Two mask samples can share a backing pixel. Preserve stationary print
    # when its backing sample also lies under an erased or moving mask edge.
    project(*np.nonzero(window.layers["mask"] & ~clear), -1)
    if not (owner > 0).any():
        return source
    seeds = owner != 0
    bounds = _bounds(seeds)
    height = bounds[3]-bounds[1]
    paper = _backing_paper(tile, bounds)
    residual = tile.astype(np.int16) - paper
    strength = np.abs(residual).max(axis=2)
    distance, label = cv2.distanceTransformWithLabels((~seeds).astype(np.uint8), cv2.DIST_L2, 5,
                                                      labelType=cv2.DIST_LABEL_PIXEL)
    owner_by_label = np.zeros(label.max()+1, np.int32)
    owner_by_label[label[seeds]] = owner[seeds]
    nearest = owner_by_label[label]
    # Measure the backing stock's native variation away from the impressions.
    # A halo ends where the median of the next one-sample shell
    # returns to the noise of the unprinted stock.
    quiet = distance > np.median(distance)
    native = tile if tile.shape[2] > 1 else tile[..., 0]
    median = cv2.medianBlur(native, 3).reshape(tile.shape)
    noise = np.abs(tile.astype(np.int16) - median).max(axis=2)
    floor = (max(float(np.quantile(noise[quiet], .95)), float(np.quantile(strength[quiet], .9)))
             if quiet.any() else 0.)
    # A backing inscription has a consistent colour displacement on the
    # front-mask strokes. Random stock texture may have a high unsigned
    # variation under those same strokes, in either direction.
    signature = np.median(residual[owner > 0], axis=0)
    length = np.linalg.norm(signature)
    if not length:
        return source
    direction = signature/length
    signal = residual @ direction
    background = signal[quiet]
    threshold = 1 + (float(np.quantile(background, .90)) if background.size else 0.)
    relevant = nearest > 0
    if np.median(signal[owner > 0]) <= threshold or np.quantile(strength[owner > 0], .75) <= floor:
        return source
    if not _backing_stroke_contrast(tile, owner, direction, distance):
        return source
    radius = 1
    while radius < height:
        ring = relevant & (distance >= radius) & (distance < radius+1)
        if not ring.any() or np.median(signal[ring]) <= threshold:
            break
        radius += 1
    affected = relevant & (distance < radius) & (strength > floor)
    if not affected.any():
        return source
    # A background-only mark near a moved word has no foreground attachment.
    _, groups = cv2.connectedComponents(affected.astype(np.uint8))
    anchored = np.unique(groups[affected & seeds])
    affected &= np.isin(groups, anchored)
    result = tile.copy()
    result[affected] = paper[affected]
    a, b, c, d, _, _ = window.layer_to_window[key]
    det = a*d-b*c
    for number, (dx, dy) in enumerate(vectors, 2):
        yy, xx = np.nonzero(affected & (nearest == number))
        # Coarser planes use the nearest native cell at the same page vector.
        tx = xx + math.floor(.5 + (d*dx-c*dy)/det)
        ty = yy + math.floor(.5 + (a*dy-b*dx)/det)
        valid = (tx >= 0) & (ty >= 0) & (tx < w) & (ty < h)
        yy, xx, ty, tx = yy[valid], xx[valid], ty[valid], tx[valid]
        writable = (nearest[ty, tx] >= 0) | (distance[ty, tx] >= radius)
        ty, tx, yy, xx = ty[writable], tx[writable], yy[writable], xx[writable]
        result[ty, tx] = (result[ty, tx].astype(np.int16) + residual[yy, xx]).clip(0, 255)
    return result.reshape(source.shape)


def transplant(window: Window, moves: tuple[Move, ...], reg: Registration) -> Window:
    """Erase owned ink and translate peers from immutable native source samples."""
    clear, dest = footprints(reg, moves)
    layers = dict(window.layers)
    key = window.ink_layer
    source = layers[key]
    out = source.copy()
    layers[key] = out
    paper = None
    if window.kind == "mrc":
        out[clear] = False
    elif window.kind == "bilevel":
        out[clear] = 255 if np.median(source) >= 128 else 0
    elif clear.any():
        tile = source.reshape(*window.shape, -1)
        # Retained source ink still occupies the stock-sampling collar when
        # only part of the word is vacated. Exclude the entire registered word.
        l, t, r, b = _bounds(clear | dest)
        x, y, right, bottom = reg.snapped
        box = min(l, x), min(t, y), max(r, right), max(b, bottom)
        paper = _paper_model(tile, box).reshape(source.shape)
        out[clear] = paper[clear]
        # A dark strike through the stock-sampling collar can tint an
        # interpolated paper estimate. Preserve exact native paper samples
        # independently supported by a broad plateau in both dimensions.
        if reg.confidence.get("strike") == "measured":
            stock = np.median(tile.reshape(-1, tile.shape[-1]), axis=0)
            flat = (tile == stock).all(axis=2)
            if flat.mean(axis=0).min() > .5 and flat.mean(axis=1).min() > .35:
                native_paper = clear & flat
                out[native_paper] = source[native_paper]

    if "fg" in layers:
        fg = layers["fg"]
        new_fg = fg.copy()
        layers["fg"] = new_fg
        protected = np.zeros(fg.shape[:2], bool)
        protected[layer_indices(window, "fg", *np.nonzero(source & ~clear))] = True
        assigned = np.zeros_like(protected)
    for m in moves:
        sy, sx, dy, dx = _indices(reg, m)
        if reg.stationary_specks is not None:
            writable = dest[dy, dx]
            sy, sx, dy, dx = sy[writable], sx[writable], dy[writable], dx[writable]
        values = source[sy, sx]
        if not len(sy):
            continue
        if paper is not None:
            residual = values.astype(np.int16) - paper[sy, sx]
            strength = np.abs(residual).reshape(len(sy), -1).max(axis=1)
            cluster = reg.clusters[m.cluster]
            inner = cv2.erode(cluster.mask.astype(np.uint8), np.ones((3, 3), np.uint8),
                              borderType=cv2.BORDER_CONSTANT, borderValue=0)
            edge = inner[sy-cluster.bbox[1], sx-cluster.bbox[0]] == 0
            fringe = edge & (strength < .5*np.percentile(strength, 90))
            values = values.copy()
            values[fringe] = (paper[dy[fringe], dx[fringe]].astype(np.int16)
                              + residual[fringe]).clip(0, 255)
        out[dy, dx] = values
        if "fg" in layers:
            fy, fx = layer_indices(window, "fg", dy, dx)
            gy, gx = layer_indices(window, "fg", sy, sx)
            colour = fg[gy, gx]
            # Nearest-sample coverage can map two different source cells to one
            # destination cell. A single colour there must reproduce both.
            order = np.argsort(fy*fg.shape[1]+fx)
            same = (np.diff(fy[order]) == 0) & (np.diff(fx[order]) == 0)
            rows = colour.reshape(len(sy), -1)[order]
            if np.any(same & (rows[1:] != rows[:-1]).any(axis=1)):
                raise ScanRefusal("neighbour_risk", {"reason": "foreground_cell_conflict"})
            if np.any((protected[fy, fx] | assigned[fy, fx]) &
                      (new_fg[fy, fx] != colour).reshape(len(sy), -1).any(axis=1)):
                raise ScanRefusal("neighbour_risk", {"reason": "foreground_cell_protected"})
            new_fg[fy, fx] = colour
            assigned[fy, fx] = True
    if window.kind == "mrc" and clear.any():
        for key in window.layers:
            if key.startswith("bg"):
                layers[key] = _move_backing(window, key, reg, moves, clear)
    return replace(window, layers=layers)


def retain(reg: Registration, pieces, moves):
    """Remove stationary source letters from the erase mask and schedule rigid translations."""
    own = reg.own.copy()
    clusters = list(reg.clusters)
    translations = list(moves)
    fixed = np.zeros_like(own)
    cells = []
    # A source can stay in the first copy of a word and travel to its
    # second copy. Explicitly restore the stationary instance after clearing
    # the shared source footprint. All reads come from the immutable window.
    travelling = {(cluster.bbox, id(cluster.mask)) for _, cluster, shift in pieces if any(shift)}
    for char, cluster, shift in pieces:
        box = cluster.bbox
        sl = _slice(box)
        mask = cluster.mask
        if not mask.any() or (mask & reg.foreign[sl]).any():
            raise ScanRefusal("ambiguous_target", {"reason": "retained_ink_unregistered"})
        dx, dy = shift
        cells.append((char, (box[0]+dx, box[1]+dy, box[2]+dx, box[3]+dy)))
        own[sl] &= ~mask
        if dx or dy or (box, id(mask)) in travelling:
            translations.append(Move(len(clusters), shift))
            clusters.append(replace(cluster, mask=mask))
        else:
            fixed[sl] |= mask
    for i, cluster in enumerate(reg.clusters):
        if cluster.kind == "own":
            rest = cluster.mask & own[_slice(cluster.bbox)]
            bbox = cluster.bbox
            if rest.any():
                l, t, r, b = _bounds(rest)
                x, y = bbox[:2]
                bbox = x+l, y+t, x+r, y+b
                rest = rest[t:b,l:r]
            clusters[i] = replace(cluster, bbox=bbox, mask=rest)
    return replace(reg, own=own, clusters=tuple(clusters)), tuple(translations), fixed, cells
