"""Plan a longer printed word against complete native words on its source line."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from bisect import bisect_left
import math

from . import scan_move, scancheck
from .scan_types import Cluster, ScanRefusal
import cv2
import numpy as np


class Unproved(Exception):
    """The proposed complete-word registration did not survive native readback."""


@dataclass(frozen=True)
class Word:
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def box(self):
        return self.x0, self.y0, self.x1, self.y1

    def in_window(self, origin):
        x, y = origin
        return self.x0-x, self.y0-y, self.x1-x, self.y1-y


@dataclass(frozen=True)
class Tail:
    words: tuple[Word, ...]
    shifts: tuple[int, ...]
    growth: int
    slope: float
    block_edge: int
    room: int
    floor: int
    spent: int
    overrun: int

    placement_slope: float | None = None  # fitted on the selected run and its line before transport
    printed: tuple[Word, ...] = ()
    masks: tuple[np.ndarray, ...] = field(default=(), repr=False, compare=False)

    stationary_xy: tuple[np.ndarray, ...] = field(default=(), repr=False, compare=False)
    line_left: int | None = None
    measured_block_edge: int | None = None
    requested_growth: int | None = None
    first_slack: int = 0

    def report(self):
        return dict(words=[w.box for w in self.words], printed_boxes=[w.box for w in self.printed], vectors=[
            (d, round(d*self.slope)) for d in self.shifts], growth_px=self.growth,
            skew_tan=self.slope, block_edge_px=self.block_edge, room_px=self.room,
            gap_floor_px=self.floor, gap_slack_used_px=self.spent, overrun_px=self.overrun,
            warning_code="margin_overrun" if self.overrun else None)


def allocate(words, growth, slope, block_edge, floor, first_slack=0, allowed=None):
    """Use the farthest spare gutter first. Every letter in a word takes its vector."""
    if allowed is not None:
        start = bisect_left(allowed, growth)
        if start == len(allowed):
            raise ScanRefusal("no_room", {"reason":"native_move_outside_page"})
        growth = allowed[start]
    room = max(0, block_edge-words[-1].x1)
    short = max(0, growth-room)
    takes = [0]*len(words)
    for i in range(len(words)-1, 0, -1):
        takes[i] = min(short, max(0, words[i].x0-words[i-1].x1-floor))
        short -= takes[i]
    takes[0] = min(first_slack, short)
    shifts = []
    step = growth
    for take in takes:
        step -= take
        if allowed is not None:
            step = allowed[bisect_left(allowed, step)]
        shifts.append(step)
    return Tail(tuple(words), tuple(shifts), growth, slope, block_edge, room, floor,
                growth-shifts[-1], max(0, words[-1].x1+shifts[-1]-block_edge))


def _slope(parts, height):
    """Robust common baseline of complete letter bodies on both sides of the edit."""
    if len(parts) < 4:
        return 0.
    points = parts[parts[:, 0].argsort()][::max(1, math.ceil(len(parts)/90))]
    x = points[:, 0]+.5*points[:, 2]
    y = points[:, 1]+points[:, 3]
    dx = x[:, None]-x
    wide = dx > 3*height
    if not wide.any():
        return 0.
    slope = float(np.median((y[:,None]-y)[wide]/dx[wide]))
    residual = y-slope*x
    good = np.abs(residual-np.median(residual)) <= max(1., .13*height)
    if good.sum() < 4 or np.ptp(x[good]) < 4*height:
        return 0.
    xx, yy = x[good], y[good]
    dx = xx[:,None]-xx
    wide = dx > 3*height
    if not wide.any():
        return 0.
    slope = float(np.median((yy[:,None]-yy)[wide]/dx[wide]))
    flat = np.median(np.abs(yy-np.median(yy)))
    tilted = yy-slope*xx
    if abs(slope)*np.ptp(xx) < 1 or np.median(np.abs(tilted-np.median(tilted))) >= flat:
        return 0.
    return slope


def _transport_slope(labels, box, fallback):
    """Fit the baseline of complete character bodies in the source word's line band."""
    _, top, _, bottom = box
    height = max(4, bottom-top)
    start, end = max(0, top-height), min(len(labels), bottom+height)
    ink = (labels[start:end] != 0).astype(np.uint8)
    # Reconnect vertically separated parts (dots, jamo, broken type) for
    # measurement only. Ownership and the pixels to move use the original labels.
    kernel = np.ones((max(3, round(.35*height)), 1), np.uint8)
    bodies = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, kernel)
    stats = cv2.connectedComponentsWithStats(bodies, connectivity=8)[2][1:]
    x, y, w, h, area = stats.T
    middle = (top+bottom)/2-start
    letters = ((abs(y+h/2-middle) <= .75*height) & (h >= max(4, int(.45*height))) &
               (h <= 1.8*height) & (w <= 3*height) & (area >= 10))
    sample = stats[letters]
    if len(sample) < 4:
        return fallback
    if len(sample) > 80:
        sample = sample[np.argsort(sample[:, 0])[np.linspace(0, len(sample)-1, 80, dtype=int)]]
    x = sample[:, 0]+sample[:, 2]/2
    tops = sample[:, 1]
    feet = tops+sample[:, 3]

    def fit(xx, yy):
        dx = xx[:, None]-xx
        separated = dx >= 3*height
        if not separated.any():
            return None
        return float(np.median((yy[:, None]-yy)[separated]/dx[separated]))

    slope = fit(x, feet)
    if slope is None:
        return fallback
    residual = feet-slope*x
    inliers = abs(residual-np.median(residual)) <= .15*height
    xx, yy = (x[inliers], feet[inliers]) if inliers.sum() >= 4 else (x, feet)
    refined = fit(xx, yy)
    if refined is not None:
        slope = refined
    span = np.ptp(xx)
    if span < 5*height or abs(slope) > .15:
        return fallback
    rise = abs(slope)*span
    scatter = lambda values: np.median(abs(values-np.median(values)))
    if rise < 1 or (rise < 2 and scatter(yy-slope*xx) >= scatter(yy)):
        return 0.
    # A level cap line and uneven feet can reflect differing glyph profiles.
    top_slope = fit(x, tops)
    if scatter(tops) <= .04*height and top_slope is not None and abs(top_slope) < .25*abs(slope):
        return 0.
    return slope


def _groups(parts, gutter):
    groups = []
    for x,y,w,h,_ in sorted(parts.tolist()):
        if groups and x-groups[-1].x1 < gutter:
            a = groups[-1]
            groups[-1] = Word(a.x0, min(a.y0,y), max(a.x1,x+w), max(a.y1,y+h))
        else:
            groups.append(Word(x,y,x+w,y+h))
    return groups


def _block_edge(bodies, slope, height, middle, left, right):
    # Measure neighbouring lines in the same column. Break a row at a column
    # gutter before using its end. Short final lines cannot define the margin.
    centers = bodies[:,1]+.5*bodies[:,3]-slope*(bodies[:,0]+.5*bodies[:,2])
    order = np.argsort(centers)
    rows = []
    for i in order:
        if not rows or centers[i]-centers[rows[-1][0]] > .55*height:
            rows.append([])
        rows[-1].append(i)
    segments = []
    for ids in rows:
        if len(ids) < 3 or abs(float(np.median(centers[ids]))-middle) < .8*height:
            continue
        row = bodies[ids]
        for group in _groups(row, 3.25*height):
            # Isolated sticks at a recurring x coordinate on successive rows
            # are often a broken scan border. A margin requires a text run.
            members = row[(row[:,0] >= group.x0) & (row[:,0]+row[:,2] <= group.x1)]
            if len(members) >= 2 and group.x1-group.x0 >= height:
                segments.append(group)
    edges = []
    # Follow overlapping row spans to include indented paragraphs and titles,
    # stopping at a column gutter shared across the neighbouring lines.
    while segments:
        adjacent = [s for s in segments if min(right,s.x1)-max(left,s.x0) >= height]
        if not adjacent:
            break
        left = min(left, *(s.x0 for s in adjacent))
        right = max(right, *(s.x1 for s in adjacent))
        edges.extend(s.x1 for s in adjacent)
        segments = [s for s in segments if s not in adjacent]
    return int(np.percentile(edges, 90, method="nearest")) if edges else None


def measure(window, registration, stats, hint, growth, initial_skew, *, source_word_box=None):
    """Assign whole native labels to the edited line, then form words at ink gutters."""
    l, t, r, b = registration.snapped
    height = max(4, b - t)
    midx, midy = (l + r) / 2, (b + t) / 2
    parts = stats[1:]
    x, y, w, h, area = parts.T
    cx, cy = x + .5*w, y + .5*h
    normal = (h >= .35*height) & (h < 1.8*height) & (w <= 3*height) & (area >= 4)
    slope = _slope(parts[normal & (abs(cy - midy) < .75*height)], height)
    if not slope:
        slope = math.tan(initial_skew)
    centre = cy - slope*(cx - midx)
    near = abs(centre - midy) < .74*height
    # Use substantial letter bodies to locate the row and its neighbours.
    # These rows bound the subsequent ownership search for detached marks.
    levels = sorted(centre[normal & ~near].tolist())
    neighbours = []
    for level in levels:
        if not neighbours or level - neighbours[-1][0] > .6*height:
            neighbours.append([])
        neighbours[-1].append(level)
    above = max((np.median(row) for row in neighbours if len(row) >= 2 and row[-1] < midy), default=midy-3*height)
    below = min((np.median(row) for row in neighbours if len(row) >= 2 and row[0] > midy), default=midy+3*height)
    lo, hi = (above+midy)/2, (below+midy)/2
    # A ruled separator can cross many lines. Do not acquire it as lettering.
    lettering = (h <= 2.2*height) & (w <= 5*height)
    on_line = (centre > lo) & (centre < hi) & lettering & (abs(centre-midy) <= .72*height)
    trusted = np.zeros(len(parts), bool)
    for peer in registration.clusters:
        if peer.kind == "peer":
            pl,pt,pr,pb = peer.bbox
            labels = registration.labels[pt:pb,pl:pr][peer.mask]
            trusted[np.unique(labels)-1] = True
    on_line |= trusted
    bodies = on_line & (area >= max(3, .012*height**2)) & (h >= .24*height)
    right = np.flatnonzero(bodies & (x >= r))
    if not len(right):
        return None
    # Learn the two horizontal gap sizes from the selected word and its
    # first outside neighbour. A source word may contain widely spaced letters.
    own_cols = np.flatnonzero(registration.own.any(axis=0))
    inner = np.diff(own_cols)-1
    inner = inner[(inner > 0) & (inner < .65*height)]
    first_gap = int(min(x[right])) - r
    gutter = max(.22*height, min(.68*height, (first_gap + (np.percentile(inner, 90) if inner.size else .12*height))/2))
    tail_words = _groups(parts[right], gutter)
    end = r
    words = []
    for word in tail_words:
        if word.x0-end > max(3.25*height, 3*first_gap if not words else 0):
            break
        words.append(word)
        end = word.x1
    if not words:
        return None
    before = _groups(parts[bodies & (x+w <= l)], gutter)
    line = [*before, Word(l,t,r,b), *words]
    gaps = [right.x0-left.x1 for left,right in zip(line,line[1:]) if right.x0-left.x1 >= gutter]
    # The measured space between words bounds lateral ownership. Along the
    # cross axis a detached mark must belong to a printed word's ink band.
    # An entire connected body travels intact even if its outline overhangs.
    reach = float(np.median(gaps)) if gaps else max(gutter, first_gap)
    pen = scancheck._median_stem_width(registration.own[t:b, l:r]) or 1.
    cuts = np.array([(a.x1+b.x0)/2 for a,b in zip(words,words[1:])])
    membership = np.searchsorted(cuts, cx)
    bounds = np.asarray([word.box for word in words])[membership]
    left, top, right_edge, bottom = bounds.T
    along_gap = np.maximum(left-(x+w), x-right_edge)
    cross_gap = np.maximum(top-(y+h), y-bottom)
    # A free island with fewer samples than one transverse pen run has no
    # printed stroke witness. Connected ink remains on its parent label.
    # A punctuation mark can cross the baseline. A detached mark lying
    # entirely below the printed body has no shared baseline with this word.
    detached = (along_gap <= reach) & (cross_gap <= pen) & (y < bottom) & (area >= pen)
    candidates = on_line & (x >= r) & (bodies | detached) & (along_gap <= reach)
    ids = np.arange(1, len(stats))
    native = []
    masks = []
    ox, oy = window.origin
    for index in range(len(words)):
        selected = candidates & (membership == index)
        if not selected.any():
            continue
        # A single connected component which reaches an adjacent row has no
        # unique owner. A shared axis-aligned bounding rectangle is harmless.
        if ((centre[selected]-.5*h[selected] <= above+.2*height) |
            (centre[selected]+.5*h[selected] >= below-.2*height)).any():
            raise Unproved("component bridges adjacent lines")
        xx, yy, ww, hh, _ = parts[selected].T
        wl, wt = int(xx.min()), int(yy.min())
        wr, wb = int((xx+ww).max()), int((yy+hh).max())
        mask = np.isin(registration.labels[wt:wb, wl:wr], ids[selected])
        masks.append(mask)
        native.append(Word(ox+wl, oy+wt, ox+wr, oy+wb))
    if not native:
        return None
    printed = tuple(Word(ox+word.x0, oy+word.y0, ox+word.x1, oy+word.y1) for word in words)
    initial_gap = printed[0].x0-(ox+r)
    floor = max(0, min([initial_gap, *gaps]))
    edge = _block_edge(parts[normal], slope, height, midy-slope*midx, line[0].x0, end)
    # A pre-existing projection into the margin consumes all available room.
    # Only the additional overrun belongs to the current edit.
    block_edge = ox+max(end, edge if edge is not None else end)
    placement_slope = slope
    if window.kind == "bilevel":
        slope = _transport_slope(registration.labels, source_word_box or hint, slope)
    allowed = None
    if "fg" in window.layers:
        along, cross = scan_move.layer_periods(window)
        if (along, cross) != (1, 1):
            allowed = [step for step in range(0, window.shape[1]+1, along)
                       if round(step*slope) % cross == 0]
    plan = allocate(printed, growth, slope, block_edge, floor, max(0,initial_gap-floor), allowed)
    stationary_xy = ()
    if window.kind == "bilevel":
        # These detached labels are paper debris. Their native black samples
        # can already supply black ink at a destination without a write.
        cross_shift = abs(round(plan.shifts[0] * plan.slope))
        swept_band = abs(centre - midy) <= .72*height + cross_shift
        grains = (area < pen) & (np.maximum(w, h) <= pen)
        specks = ((on_line & ~bodies) | (swept_band & grains)) & ~candidates & (x >= r) & (x < end + growth)
        if specks.any():
            sy, sx = np.nonzero(np.isin(registration.labels, ids[specks]))
            stationary_xy = (sx + ox, sy + oy)
    return replace(plan, placement_slope=placement_slope, words=tuple(native), printed=printed, masks=tuple(masks),
                   stationary_xy=stationary_xy, line_left=ox+line[0].x0,
                   measured_block_edge=ox+edge if edge is not None else None,
                   requested_growth=growth, first_slack=max(0, initial_gap-floor))


def _binary_samples(window):
    """Recover one complete ink coverage channel from the decoded samples.

    A two-colour stock (or a two-level alpha plane) has one unambiguous
    foreground. Check the actual samples, independently of the PDF filter,
    colour model or registration threshold. A fringe on textured/antialiased
    stock can change a gutter or a snapped source extent under another decode.
    """
    samples = window.layers[window.ink_layer].reshape(*window.shape, -1)
    dark = None
    for level in np.moveaxis(samples, -1, 0):
        lo, hi = level.min(), level.max()
        if lo == hi:
            continue
        if ((level != lo) & (level != hi)).any():
            raise Unproved("decoded samples do not establish a unique bilevel footprint")
        coverage = level == lo
        if dark is None:
            dark = coverage
        elif not np.array_equal(dark, coverage) and not np.array_equal(dark, ~coverage):
            raise Unproved("colour channels disagree on the native ink footprint")
    if dark is None or np.count_nonzero(dark)*2 == dark.size:
        raise Unproved("decoded samples do not distinguish ink from paper")
    return np.where(dark, np.uint8(0), np.uint8(255))


def register_source(window, hint, seeds):
    """Register the canonical decoded ink instead of a codec-specific fringe."""
    direct = replace(window, kind="bilevel", layers={"image": _binary_samples(window)}, ink_layer="image")
    return scan_move.register_components(direct, hint, seeds, "left")


def source_growth(source, old_count, new_count, required_px):
    """Reserve native cells for added graphemes, independently of their rendering."""
    if old_count < 3 or new_count <= old_count:
        raise Unproved("the selected word has no independent advance measurements")
    l, t, r, b = source.snapped
    columns = source.own[t:b,l:r].any(axis=0)
    edges = np.flatnonzero(np.diff(np.r_[False, columns, False]))
    if len(edges) != 2*old_count:
        # Touching letters or disjoint pieces of a single glyph do not identify
        # an advance without a character-to-ink correspondence.
        raise Unproved("the source does not establish one ink cell per grapheme")
    left, right = edges[::2], edges[1::2]
    # A proportional glyph's width changes a measured edge advance. For a
    # common cell pitch, each adjacent pair must independently bracket that
    # pitch between its leading-edge and trailing-edge advances. A unique
    # native pixel advance must explain every pair.
    leading, trailing = np.diff(left), np.diff(right)
    lower = np.minimum(leading, trailing).max()
    upper = np.maximum(leading, trailing).min()
    if lower != upper:
        raise Unproved("the source glyphs do not establish a shared native pitch")
    # Left alignment fixes the near edge. A different terminal glyph in the
    # last cell can extend the ink width by the source run's bearing range.
    growth = int(lower)*(new_count-old_count) + int(np.ptp(right-left))
    if required_px > growth:
        raise Unproved("the rendered word exceeds the source-cell reservation")
    return growth


def _check_stationary_contacts(window, source, tail):
    """An incoming word must keep its own connected native ink boundary."""
    moving = source.own.copy()
    for word, mask in zip(tail.words, tail.masks):
        l,t,r,b = word.in_window(window.origin)
        moving[t:b,l:r] |= mask
    stationary = (source.labels != 0) & ~moving
    height,width = window.shape
    kernel = np.ones((3,3),np.uint8)
    for word, mask, dx in zip(tail.words, tail.masks, tail.shifts):
        l,t,r,b = word.in_window(window.origin)
        dy = round(dx*tail.slope)
        l,t,r,b = l+dx,t+dy,r+dx,b+dy
        if not (0 <= l < r <= width and 0 <= t < b <= height):
            raise Unproved("the native source cannot certify the destination footprint")
        # Any additional black neighbour changes the printed component. Dust
        # inside a still-disconnected paper pocket stays stationary.
        padded = np.pad(mask,1)
        collar = cv2.dilate(padded.astype(np.uint8),kernel).astype(bool) & ~padded
        x0,y0,x1,y1 = max(0,l-1),max(0,t-1),min(width,r+1),min(height,b+1)
        if (stationary[y0:y1,x0:x1] & collar[y0-t+1:y1-t+1,x0-l+1:x1-l+1]).any():
            raise Unproved("stationary ink would join a translated word")


def prove(window, source, stats, tail):
    """Admit a measured whole-word transport only on reproducible native geometry."""
    if tail.measured_block_edge is None:
        # The last word itself cannot certify a margin. Its end on a lone
        # line previously supplied zero room and made tiny, encoder-sensitive
        # differences between letter extents consume different word gaps.
        raise Unproved("no independent source block margin")
    samples = _binary_samples(window)
    ink = samples != (255 if np.count_nonzero(samples) > samples.size/2 else 0)
    if not np.array_equal(ink, source.labels != 0):
        raise Unproved("decoded samples do not establish a unique bilevel footprint")
    selected_labels = np.unique(source.labels[source.own])
    if (not selected_labels.size or selected_labels[0] == 0
            or stats[selected_labels, cv2.CC_STAT_AREA].sum() != source.own.sum()):
        raise Unproved("the selected source extent cuts a native component")
    # A coarser pigment grid may carry a canonical vector if it is exactly
    # representable. It must never change the vector selected by the ink plane.
    # The canonical baseline uses the native ink extent alone. The candidate
    # may also have an OCR word band or a registration placement estimate.
    slope = _transport_slope(source.labels, source.snapped, 0.)
    reference = allocate(tail.printed, tail.requested_growth, slope, tail.block_edge,
                         tail.floor, tail.first_slack)
    if reference.shifts != tail.shifts or reference.growth != tail.growth:
        raise Unproved("source vector depends on the pigment grid")
    for dx in tail.shifts:
        cross = round(dx*slope)
        if cross != round(dx*tail.placement_slope) or cross != round(dx*tail.slope):
            raise Unproved("source baseline fits disagree on the transport vector")
    ox, oy = window.origin
    for left, right, ld, rd in zip(tail.words, tail.words[1:], tail.shifts, tail.shifts[1:]):
        # A gap that exists between substantial letter bodies can disappear
        # when the other complete, registered components are included. Two
        # groups need an intact source and destination word gap before they
        # can be given different advances.
        if ld == rd:
            continue
        gap = right.x0-left.x1
        needed = tail.floor + ld-rd
        if gap >= needed:
            top, bottom = min(left.y0,right.y0)-oy, max(left.y1,right.y1)-oy
            columns = source.labels[top:bottom, left.x1-ox:right.x0-ox].any(axis=0)
            # Include stationary islands between the two words. A differential
            # translation must leave one continuous, source-proven paper gutter.
            occupied = np.r_[-1, np.flatnonzero(columns), gap]
            if (np.diff(occupied)-1).max() >= needed:
                continue
        raise Unproved("complete component footprints do not support a word gap")
    _check_stationary_contacts(window, source, tail)


def bind(reg, window, tail):
    """Use the planned native labels directly on the writer's cropped grid."""
    ox, oy = window.origin
    own = reg.own.copy()
    foreign = reg.foreign.copy()
    clusters = [c for c in reg.clusters if c.kind == "own"]
    for index, (word, mask) in enumerate(zip(tail.words,tail.masks), 1):
        l, t, r, b = word.in_window(window.origin)
        if not (0 <= l < r <= window.shape[1] and 0 <= t < b <= window.shape[0]):
            raise Unproved("native window does not cover the body")
        if own[t:b,l:r][mask].any():
            raise Unproved("same label belongs to selection and tail")
        foreign[t:b,l:r] &= ~mask
        clusters.append(Cluster((l,t,r,b), mask, "peer", index))
    stationary = None
    if tail.stationary_xy and window.kind == "bilevel":
        xs, ys = tail.stationary_xy[0] - ox, tail.stationary_xy[1] - oy
        rows, cols = window.shape
        inside = (xs >= 0) & (ys >= 0) & (xs < cols) & (ys < rows)
        stationary = np.zeros_like(own)
        stationary[ys[inside], xs[inside]] = True
        stationary &= foreign & (reg.labels > 0)
    return replace(reg, clusters=tuple(clusters), foreign=foreign, alignment="left", stationary_specks=stationary,
                   band=(min(c.bbox[1] for c in clusters), max(c.bbox[3] for c in clusters)))
