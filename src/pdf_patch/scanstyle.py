"""Optical line measurements. Boxes use unrotated crop-box space, lengths are PDF points."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Generator, Iterator
import math

import cv2
import numpy as np
import pymupdf as pdf


class RasterCache:
    """Byte-bounded overviews and native-resolution composite rasters for expensive JPX layers."""

    def __init__(self, byte_limit: int = 44 << 20):
        self.limit = byte_limit
        self.used = 0
        self.images = OrderedDict()

    def _put(self, key, array):
        if array.nbytes <= self.limit:
            while self.used + array.nbytes > self.limit:
                self.used -= self.images.popitem(last=False)[1].nbytes
            self.images[key] = array
            self.used += array.nbytes
        return array

    def composite(self, page, revision):
        """Cache at most one native grid per page, including the displayed colour and masks."""
        images = page.get_images(full=True)
        if len(images) > 64 or not any(im[8] == "JPXDecode" for im in images):
            return None
        scales = []
        for im in images:
            box, mat = page.get_image_bbox(im[7], transform=True)
            if box.is_empty or box.is_infinite or not box.intersects(page.rect*page.derotation_matrix):
                continue
            dx, dy = math.hypot(mat.a, mat.b), math.hypot(mat.c, mat.d)
            if min(dx, dy) > 0:
                scales.extend((im[2]/dx, im[3]/dy))
        if not scales:
            return None
        scale = max(scales)
        size = (page.rect*scale).irect
        if scale < 1 or scale > 16 or 3*size.width*size.height > min(36 << 20, self.limit):
            return None
        key = (revision, page.xref, tuple(page.cropbox), page.rotation, scale, "native-rgb")
        if key in self.images:
            self.images.move_to_end(key)
            return self.images[key], scale
        pix = page.get_pixmap(matrix=pdf.Matrix(scale, scale), alpha=False)
        arr = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
        return self._put(key, arr), scale

    def overview(self, page, revision, scale, displayed=None):
        # A page in an immutable revision fixes all image placements, including masks.
        key = (revision, page.xref, tuple(page.cropbox), page.rotation, scale)
        if key in self.images:
            self.images.move_to_end(key)
            return self.images[key]
        pix = displayed
        if pix is None:
            pix = page.get_pixmap(matrix=pdf.Matrix(scale,scale), colorspace=pdf.csRGB, alpha=False)
        rgb = np.frombuffer(pix.samples_mv, np.uint8).reshape(pix.height,pix.width,3)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        return self._put(key, gray)


def blank_samples(boxes: list[pdf.Rect], pt: pdf.Point) -> Iterator[pdf.Rect]:
    """Rank displayed body words using only the geometry of the source page.

    Group 4–36 pt words into lines across gaps of at most two word heights
    and center offsets of at most 0.4 height. Prefer lines within one line
    height horizontally, or within three heights when continuing the row.
    Rank lines, then their words, by dx² + 4 dy² to the click. If no line
    qualifies as same-column, rank all eligible lines by that distance.
    """
    lines: list[tuple[pdf.Rect, list[pdf.Rect]]] = []
    for box in sorted(boxes, key=tuple):
        if not (4 <= box.height <= 36 and box.width >= .25 * box.height):
            continue
        for line, words in lines:
            h = min(line.height, box.height)
            if abs((line.y0 + line.y1) - (box.y0 + box.y1)) <= .8*h and box.x0-line.x1 <= 2*h:
                line.include_rect(box)
                words.append(box)
                break
        else:
            lines.append((pdf.Rect(box), [box]))

    def gaps(r):
        return max(r.x0-pt.x, pt.x-r.x1, 0.), abs((r.y0+r.y1)/2-pt.y)

    def distance(r):
        dx, dy = gaps(r)
        return dx*dx + 4*dy*dy

    def rank(entry):
        line, _ = entry
        dx, dy = gaps(line)
        same_column = dx <= line.height or (dx <= 3*line.height and dy <= line.height)
        return not same_column, distance(line)

    for _, words in sorted(lines, key=rank):
        yield from sorted(words, key=distance)


def _runs(gray, scale, origin, details):
    """Group letter components in a bounded grayscale search, without recognition."""
    h, w = gray.shape
    # Per-tile modal paper, including reverse type. Bincount the entire grid in C.
    y, x = np.ogrid[:h,:w]
    tile_ids = (y//32)*((w+31)//32) + x//32
    counts = np.bincount(((tile_ids << 5) + (gray >> 3)).ravel(),
                         minlength=(int(tile_ids[-1,-1])+1)*32).reshape(-1,32)
    paper = (counts.argmax(axis=1)*8+4).astype(np.int16)
    stable = counts.max(axis=1) >= .18*counts.sum(axis=1)
    mask = ((np.abs(gray-paper[tile_ids]) >= 40) & stable[tile_ids]).astype(np.uint8)
    length = max(3, math.ceil(40*scale))
    for shape in [(1, length), (length, 1)]:
        rules = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones(shape, np.uint8),
                                 borderType=cv2.BORDER_CONSTANT, borderValue=0)
        # Even-length OpenCV kernels translate the opening one pixel.
        if length % 2 == 0:
            if shape[0] == 1:
                rules = np.pad(rules[:, 1:], ((0, 0), (0, 1)))
            else:
                rules = np.pad(rules[1:], ((0, 1), (0, 0)))
        mask[rules != 0] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count > 12000:
        return []
    rim = np.pad(labels, 1)
    perimeter = np.zeros(count, np.int32)
    for other in (rim[:-2,1:-1], rim[2:,1:-1], rim[1:-1,:-2], rim[1:-1,2:]):
        perimeter += np.bincount(labels[labels != other], minlength=count).astype(np.int32)
    chars = [(int(x), int(y), int(x+cw), int(y+ch), float(2*area/max(1,perimeter[i+1])))
             for i,(x,y,cw,ch,area) in enumerate(stats[1:])
             if 2*scale <= ch <= 36*scale and cw <= min(75*scale, 6*ch) and ch <= 11*cw
             and area >= max(3, .08*cw*ch)]
    if len(chars) > 5000:
        return []
    runs, active = [], []
    for x, y, r, b, stroke in sorted(chars):
        height = b-y
        active = [run for run in active if x-run[2] <= max(2, 11*scale)]
        matches = []
        for run in active:
            gap = x-run[2]
            mh = max(height, run[4])
            if (-mh <= gap <= max(2, .30*mh) and abs(b-run[5]) <= .4*mh
                    and min(b, run[3])-max(y, run[1]) >= .4*min(height, run[4])):
                matches.append((abs(b-run[5])+.2*abs(gap), run))
        if matches:
            run = min(matches, key=lambda pair: (pair[0], pair[1][:4]))[1]
            run[1:4] = min(y, run[1]), max(r, run[2]), max(b, run[3])
            if height >= run[4]:
                run[4:6] = height, b
            run[6].append((height, stroke, r-x, b))
        else:
            run = [x,y,r,b,height,b,[(height, stroke, r-x, b)]]
            active.append(run)
            runs.append(run)
    ox, oy = origin
    boxes = []
    for x,y,r,b,height,_,letters in runs:
        eligible = sum(h >= .55*height and stem < .35*h and width < 3*h for h,stem,width,_ in letters)
        if eligible < 2 or r-x < .7*height or height < 4*scale:
            continue
        pad = min(1.5*scale, .1*height)
        box = pdf.Rect(ox+max(0,x-pad), oy+max(0,y-pad), ox+min(w,r+pad), oy+min(h,b+pad))/scale
        bodies = [part for part in letters if part[0] >= .45*height]
        def quantile(items, fraction):
            return sorted(items)[math.floor((len(items)-1)*fraction+.5)]
        details[tuple(box)] = (quantile([part[0] for part in bodies], .85)/scale,
                               (oy+quantile([part[3] for part in bodies], .5))/scale)
        boxes.append(box)
    return boxes


def _complete_run(gray, scale, box):
    """Include disconnected dots and lower Hangul radicals adjoining this body."""
    bounds = ((box + (-1,-.65*box.height,1,.65*box.height))*scale).irect
    bounds &= pdf.IRect(0,0,gray.shape[1],gray.shape[0])
    tile = gray[bounds.y0:bounds.y1, bounds.x0:bounds.x1]
    if not tile.size:
        return box
    paper = float(np.median(tile))
    ink = np.abs(tile.astype(np.float32)-paper) > 40
    bands = np.flatnonzero(np.diff(np.pad(ink.any(axis=1), 1))).reshape(-1,2)
    start, end = box.y0*scale-bounds.y0, box.y1*scale-bounds.y0
    pad = min(1.5, .1*box.height)*scale
    for a,b in bands:
        if ((b-a < .56*box.height*scale or min(end,b)-max(start,a) >= .55*box.height*scale)
                and min(end,b) >= max(start,a)-.24*box.height*scale
                and ink[a:b].any(axis=0).sum() >= .15*tile.shape[1]):
            start, end = min(start, a-pad), max(end,b+pad)
    extended = pdf.Rect(box.x0, (bounds.y0+start)/scale, box.x1, (bounds.y0+end)/scale)
    return extended if extended.height <= min(36., 1.55*box.height) else box


def _source_word(page, box, layer):
    """Register spelling only when the PDF layer overlaps the chosen optical word."""
    rot = page.rotation_matrix
    matches = []
    for w in layer:
        r = pdf.Rect(w[:4]) * rot
        if w[4].isprintable() and r.intersects(box):
            overlap = abs(r & box)
            if overlap > .35*min(abs(r), abs(box)):
                matches.append((-overlap / abs(r | box), tuple(r), w[4]))
    return min(matches)[2] if matches else None


def _register_hint(gray, scale, hint):
    """Register the centre of the PDF word against nearby contrasting ink."""
    reach = .5*hint.height
    patch = ((hint + (-reach, -reach, reach, reach))*scale).irect
    patch &= pdf.IRect(0, 0, gray.shape[1], gray.shape[0])
    tile = gray[patch.y0:patch.y1, patch.x0:patch.x1]
    if not tile.size:
        return hint
    paper = float(np.median(tile))
    if 90 < paper < 165:
        return hint
    mask = tile > paper + 65 if paper <= 90 else tile < paper-65
    runs = np.flatnonzero(np.diff(np.pad(mask.any(axis=0), 1))).reshape(-1, 2)
    for left, right in runs:
        if (right-left < .25*hint.height*scale and
                (patch.x0+right < hint.x0*scale or patch.x0+left > hint.x1*scale)):
            mask[:,left:right] = False
    yy, xx = np.nonzero(mask)
    if not len(yy):
        return hint
    ink = pdf.Rect(patch.x0+int(xx.min()), patch.y0+int(yy.min()),
                   patch.x0+int(xx.max())+1, patch.y0+int(yy.max())+1)/scale
    if abs(ink.width-hint.width) > .28*hint.height:
        return hint
    if paper > 90 and 1.18*ink.height <= hint.height <= 1.6*ink.height:
        # A font box can include ascender/descender slack around a short word.
        # Retain the original centre for isolated punctuation or tiny strokes.
        if ink.width >= 1.5*ink.height and ink.height >= 4.:
            return ink + (-.5, -.5, .5, .5)
    if abs(ink.height-hint.height) > .28*hint.height or paper > 90:
        return hint
    delta = (ink.tl+ink.br-hint.tl-hint.br)/2
    if abs(delta) <= reach:
        return hint + (delta.x, delta.y, delta.x, delta.y)
    return hint


def blank_reference(page: pdf.Page, at, revision: str, *, cache=None) -> dict:
    """Resolve a displayed click on this source revision to one frozen optical observation."""
    steps = blank_reference_steps(page, at, revision, cache=cache)
    try:
        while True:
            next(steps)
    except StopIteration as done:
        return done.value


def blank_reference_steps(page: pdf.Page, at, revision: str, *, cache=None,
                          recognize=False, displayed=None) -> Generator[pdf.Page | None, list | None, dict]:
    """Yield between optical passes so an obsolete click can release its raster."""
    at = pdf.Point(at)
    scale = min(2., 3072/max(page.rect.width, page.rect.height))
    cache = cache or RasterCache()
    gray = cache.overview(page, revision, scale, displayed)
    yield
    window = (pdf.Rect(at.x-150, at.y-110, at.x+150, at.y+110) * scale).irect
    window &= pdf.IRect(0, 0, gray.shape[1], gray.shape[0])
    details = {}
    def search(image, density, origin, window):
        candidates = _runs(image, density, origin, details)
        return [r for r in candidates if
                (window.x0 <= 0 or r.x0 > window.x0+.5) and (window.y0 <= 0 or r.y0 > window.y0+.5)
                and (window.x1 >= page.rect.x1 or r.x1 < window.x1-.5)
                and (window.y1 >= page.rect.y1 or r.y1 < window.y1-.5)]

    boxes = search(gray[window.y0:window.y1, window.x0:window.x1], scale, window.tl, window/scale)
    pick = next(blank_samples(boxes, at), None)
    cap = details[tuple(pick)][0] if pick is not None else 0.
    dx = max(pick.x0-at.x, at.x-pick.x1, 0) if pick else 0.
    if (pick is None or (dx > cap and math.hypot(dx, max(pick.y0-at.y, at.y-pick.y1, 0)) > 3*cap)):
        small_scale = min(1., 880/max(gray.shape))
        small = cv2.resize(gray, None, fx=small_scale, fy=small_scale, interpolation=cv2.INTER_NEAREST_EXACT)
        overview = search(small, scale*small_scale, (0,0), page.rect)
        broad = next(blank_samples(overview, at), None)
        if broad is not None and (pick is None or
                (not broad.intersects(pick) and next(blank_samples([pick, broad], at)) == broad)):
            detail = ((broad + (-12,-12,12,12))*scale).irect & pdf.IRect(0,0,gray.shape[1],gray.shape[0])
            nearby = search(gray[detail.y0:detail.y1, detail.x0:detail.x1], scale, detail.tl, detail/scale)
            pick = next(blank_samples(nearby, (broad.tl+broad.br)/2), broad)
            boxes = nearby or overview
    yield
    optical_pick = pick
    layer = page.get_text("words")
    if len(layer) > 1024:
        # Bound row grouping on documents with unusually fine hidden word runs.
        import heapq

        def proximity(word):
            box = pdf.Rect(word[:4])*page.rotation_matrix
            dx = max(0., box.x0-at.x, at.x-box.x1)
            dy = abs((box.y0+box.y1)/2-at.y)
            return dx > box.height, dx*dx+4*dy*dy, (*box, word[4])
        layer = heapq.nsmallest(1024, layer, key=proximity)
    # Optical components can split tracking or an isolated numeral. The nearest
    # hidden word is eligible only if its own crop independently contains ink.
    by_box = {tuple(pdf.Rect(w[:4])*page.rotation_matrix): w[4] for w in layer if w[4].isprintable()}
    hint = next(blank_samples([pdf.Rect(r) for r in by_box], at), None)
    registered = False
    if hint and (pick is None or hint.intersects(pick) or next(blank_samples([hint, pick], at), None) == hint):
        area = (hint*scale).irect & pdf.IRect(0,0,gray.shape[1],gray.shape[0])
        sub = gray[area.y0:area.y1, area.x0:area.x1]
        if sub.size and np.ptp(sub) > 32:
            overlap = abs(hint & pick) if pick is not None else 0.
            if (pick is None or overlap < .65*min(abs(pick),abs(hint))
                    or not .65 < pick.width/hint.width < 1.5 or not .65 < pick.height/hint.height < 1.6):
                pick = _register_hint(gray, scale, hint)
            registered = True
    # A registered label on reverse type, or in a column of similarly sized
    # body text, supplies both spelling and a locally verified ink envelope.
    if recognize and registered and optical_pick is not None and hint.intersects(optical_pick):
        body = [w for w in layer if .8*hint.height <= (pdf.Rect(w[:4])*page.rotation_matrix).height <= 1.25*hint.height]
        coherent_column = (len({(w[5], w[6]) for w in body if len(w) > 6}) >= 8 and
                           max(hint.x0-at.x, at.x-hint.x1, 0) <= .15*hint.height and
                           abs((hint.y0+hint.y1)/2-at.y) <= 6*hint.height and
                           abs(hint & optical_pick) >= .5*abs(hint))
        recognize = not (coherent_column or np.median(sub) < 90)
    if recognize:
        # On noisy scans a run of connected components may contain just one
        # radical, or parts of several words. Rank complete recognized words
        # in page space, then measure their ink on the pristine revision.
        from .clone_edit import _blank_peers

        words = (yield page) or []
        bounds = page.rect * page.derotation_matrix
        labels = {tuple(pdf.Rect(w[:4]) * page.rotation_matrix): w[4] for w in words
                  if w[4].strip() and w[4].isprintable() and bounds.contains(pdf.Rect(w[:4]))}
        box = next(blank_samples([pdf.Rect(key) for key in labels], at), None)
        if box is not None:
            rect = box * page.derotation_matrix
            label = labels[tuple(box)]
            # A recognizer can split widely tracked capitals into several
            # words. Keep a complete layer word when its ends match the ink.
            if registered and label.casefold() in by_box[tuple(hint)].casefold() and box.intersects(hint):
                fragments = sorted((b, word) for b, word in labels.items()
                                   if hint.contains((pdf.Rect(b).tl + pdf.Rect(b).br)/2)
                                   and abs((b[1]+b[3]-box.y0-box.y1)/2) < .4*box.height)
                spelling = by_box[tuple(hint)]
                if len(fragments) > 1 and "".join(w for _, w in fragments).casefold() == spelling.casefold():
                    # The layer establishes the spelling. Its em box can be
                    # vertically displaced even when both ends match the print.
                    printed = pdf.Rect()
                    for bounds_, _ in fragments:
                        printed |= pdf.Rect(bounds_)
                    rect, label = printed * page.derotation_matrix, spelling
            peers = [(list(r), text) for r, text in _blank_peers(rect, words, page.rotation_matrix)
                     if bounds.contains(r)]
            composite = cache.composite(page, revision) if peers else None
            yield
            style = measure_line_style(page, rect, revision, label, peers, composite=composite)
            if style["samples"][0]:
                return style
    if pick is None:
        return measure_line_style(page, None, revision)
    if not registered and .85 <= pick.width/pick.height <= 1.75:
        pick = _complete_run(gray, scale, pick)
    pick &= page.rect
    label = by_box[tuple(hint)] if registered else _source_word(page, pick, layer)
    peers = []
    if registered:
        boxes = [pdf.Rect(r) for r in by_box]
    for box in sorted(boxes, key=lambda b: (min(abs(b.x0-pick.x1), abs(pick.x0-b.x1)), tuple(b))):
        if (not box.intersects(pick) and abs(box.y1-pick.y1) < .2*pick.height
                and .8*pick.height <= box.height <= 1.2*pick.height
                and min(abs(box.x0-pick.x1), abs(pick.x0-box.x1)) < 3*pick.height):
            peers.append((list((box & page.rect)*page.derotation_matrix), _source_word(page, box, layer)))
            if len(peers) == 4:
                break
    yield
    composite = cache.composite(page, revision)
    yield
    style = measure_line_style(page, pick*page.derotation_matrix, revision, label, peers, composite=composite)
    if optical_pick is not None and pick.intersects(optical_pick):
        body, _ = details[tuple(optical_pick)]
        aligned = [base for rect, (cap, base) in details.items()
                   if abs(cap-body) <= .25*body and max(0, rect[0]-pick.x1, pick.x0-rect[2]) < body]
        baselines = []
        for base in sorted(aligned):
            if not baselines or base-baselines[-1] > .45*body:
                baselines.append(base)
        pitches = [delta for delta in np.diff(baselines) if body < delta < 4*body]
        if len(pitches) >= 2:
            pitch = float(np.median(pitches))
            if sum(abs(p-pitch) <= .12*pitch for p in pitches) >= 2:
                dy = at.y-(pick.y0+pick.y1)/2
                shift = round(dy/pitch)*pitch-dy
                if abs(shift) <= min(1., .08*body):
                    style["grid_shift_pt"] = shift
    return style


def _printed_blank_ink(page, rect, text, zoom, pix):
    """Measure the composited source, including coloured ink carried by an MRC backing layer."""
    from .clone_edit import _blank_height_class, _blank_pen, _is_cjk, _strip_blank_borders, _vertical_stem_px, _word_upright

    box = (pdf.Rect(rect)*page.rotation_matrix) & page.rect
    roi = (box * zoom).irect & pix.irect
    if min(roi.width, roi.height) < 3:
        return None
    rgb = np.frombuffer(pix.samples_mv, np.uint8).reshape(pix.height, pix.width, 3)
    rgb = rgb[roi.y0-pix.y:roi.y1-pix.y, roi.x0-pix.x:roi.x1-pix.x]
    rim = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
    paper = np.median(rim, axis=0)
    depth = np.max(np.abs(rgb - paper), axis=2)
    signal = depth[depth > 8.]
    if len(signal) < 4:
        return None
    peak = np.percentile(signal, 95)
    raw = depth >= max(10., .5 * peak)
    if (text and text.isascii() and text.isalnum() and text.upper() == text
            and len(text) >= 2 and box.height > 1.5*box.width):
        # A sideways folio is a whole word along y. The transverse extent
        # of each digit is its cap height when setting a horizontal entry.
        _, labels, stats, _ = cv2.connectedComponentsWithStats(raw.astype(np.uint8))
        parts = np.flatnonzero((stats[1:, 2] >= .48*raw.shape[1]) &
                               (stats[1:, 4] >= .015*raw.size)) + 1
        digits = sorted(stats[parts].tolist(), key=lambda part: part[1])
        if len(digits) == len(text) and all(a[1]+a[3] <= b[1] for a,b in zip(digits, digits[1:])):
            visible = np.isin(labels, parts)
            h = float(np.median([part[2] for part in digits]))/zoom
            baseline = (box.y0+box.y1+h)/2
            pigment = np.percentile(depth[visible], 95)
            return dict(height=h, bottom=baseline, stroke=_blank_pen(visible.T)/zoom,
                        color=np.median(rgb[visible & (depth >= .94*pigment)], axis=0).tolist(),
                        bodies=[], square_script=False, glyph_upright=None,
                        vertical_stroke=None, horizontal_stroke=None)
    mask = _strip_blank_borders(raw, text)
    if text is None:
        # A ruled frame may sit wholly inside the sample. Remove only a thin
        # enclosing component with several separate glyphs inside its bounds.
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        for k in range(1, count):
            x, y, w, h, area = stats[k]
            if w < .75 * mask.shape[1] or h < .6 * mask.shape[0] or area > .25 * w * h:
                continue
            inner = stats[1:]
            inside = ((inner[:, 0] > x) & (inner[:, 0]+inner[:, 2] < x+w) &
                      (inner[:, 1] > y) & (inner[:, 1]+inner[:, 3] < y+h) & (inner[:, 3] > .3*h))
            if np.count_nonzero(inside) >= 2:
                mask &= labels != k
    rows = np.flatnonzero(mask.any(axis=1))
    # A surrounding box is independent ink. Inside the accepted word body,
    # retain detached speckles and holes when measuring typewriter strokes.
    stem_mask = raw.copy()
    if rows.size:
        cols = np.flatnonzero(mask.any(axis=0))
        stem_mask[:rows[0]] = stem_mask[rows[-1]+1:] = False
        stem_mask[:, :cols[0]] = stem_mask[:, cols[-1]+1:] = False
    core = mask & (depth >= max(10., .94 * peak))
    if rows.size < 2 or not core.any():
        return None
    bodies = []
    gutters = np.diff(np.pad((depth > max(8., .04 * peak)).any(axis=0), 1))
    segments = np.flatnonzero(gutters).reshape(-1, 2)
    letters = "".join((text or "").split())
    if len(segments) == len(letters):
        for char, (left, right) in zip(letters, segments):
            visible = np.flatnonzero(mask[:, left:right].any(axis=1))
            # An isolated fleck can occupy the gutter of a damaged numeral.
            # Retain its word's overall ink measurement but exclude the fleck
            # from the full-height letter estimates.
            if (len(visible) and char.isalnum() and
                    (not letters.isdigit() or visible[-1] - visible[0] + 1 >= .6 * (rows[-1] - rows[0] + 1))):
                bodies.append(("hangul" if _is_cjk(char) else _blank_height_class(char), (roi.y0 + visible[0]) / zoom,
                               (roi.y0 + visible[-1] + 1) / zoom))
    square_script = False
    if text is None:
        # No transcription is required to find the locally repeated baseline.
        # Detached dust, punctuation and the tails of descenders should not
        # set the height of a newly typed capital.
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        heights = stats[1:, cv2.CC_STAT_HEIGHT]
        widths = stats[1:, cv2.CC_STAT_WIDTH]
        body = stats[1:][(heights >= .45*(rows[-1]+1-rows[0])) & (widths < 4*heights)]
        # Disconnected radicals in square syllable blocks often have three
        # or more strokes above each other. Test the occupied columns at word
        # scale instead of treating each radical as a Latin letter.
        columns = np.flatnonzero(np.diff(np.pad(mask.any(axis=0), 1))).reshape(-1, 2)
        block_aspects = []
        for left, right in columns:
            part = mask[:, left:right]
            yy = np.flatnonzero(part.any(axis=1))
            if len(yy) and yy[-1]-yy[0] >= .6*(rows[-1]-rows[0]):
                block_aspects.append((right-left)/(yy[-1]-yy[0]+1))
        if block_aspects:
            square_script = .8 <= np.median(block_aspects) <= 1.2 and np.median(
                np.count_nonzero(np.diff(np.pad(mask, ((1,1),(0,0))), axis=0), axis=0)[mask.any(axis=0)]
            ) >= 6
        if not square_script and len(block_aspects) == 1 and .75 <= block_aspects[0] <= 1.25:
            # A single Hangul block can have just one bottom radical. An isolated
            # Latin dot is narrower and occupies much less of its character body.
            height = rows[-1]-rows[0]+1
            square_script = any(y > rows[0]+.45*height and h >= .23*height and w >= .45*height
                                for _,y,w,h,_ in stats[1:])
        if len(body) >= 2 and not square_script:
            bottom = body[:, cv2.CC_STAT_TOP] + body[:, cv2.CC_STAT_HEIGHT]
            baseline = float(np.median(bottom))
            aligned = body[np.abs(bottom-baseline) <= max(1., .15*(rows[-1]+1-rows[0]))]
            if len(aligned):
                cap = float(np.percentile(aligned[:, cv2.CC_STAT_HEIGHT], 85))
                if cap >= .82 * (rows[-1]+1-rows[0]):
                    bodies.append(("cap", (roi.y0+baseline-cap)/zoom, (roi.y0+baseline)/zoom))
    vertical = _vertical_stem_px(mask)
    horizontal = _vertical_stem_px(mask.T)
    upright = _word_upright(mask, text) if text else None
    return dict(height=float(rows[-1]+1-rows[0])/zoom, bottom=float(roi.y0+rows[-1]+1)/zoom,
                stroke=_blank_pen(stem_mask)/zoom, color=np.median(rgb[core], axis=0).tolist(),
                bodies=[[c,float(t),float(b)] for c,t,b in bodies], square_script=bool(square_script),
                glyph_upright=upright/zoom if upright else None, vertical_stroke=vertical/zoom if vertical else None,
                horizontal_stroke=horizontal/zoom if horizontal else None)


def _measurement_crop(page, boxes, composite=None):
    crop = pdf.Rect()
    for box in boxes:
        crop |= pdf.Rect(box)*page.rotation_matrix
    if crop.is_empty:
        return None, 1.
    crop = (crop + (-2,-2,2,2)) & page.rect
    scale = min(12., math.sqrt(400_000 / max(1., abs(crop))), 2000/max(1., crop.width, crop.height))
    if composite is None:
        return page.get_pixmap(clip=crop, matrix=pdf.Matrix(scale, scale), colorspace=pdf.csRGB,
                               alpha=False), scale
    rgb, density = composite
    # Resample just the chosen crop on its PDF device grid. Original JPX sample
    # centres, including MRC mask alignment, come from the composited native grid.
    grid = (crop*scale).irect
    ratio = density/scale
    transform = np.float32([[ratio, 0, (grid.x0+.5)*ratio-.5],
                            [0, ratio, (grid.y0+.5)*ratio-.5]])
    view = cv2.warpAffine(rgb, transform, (grid.width, grid.height),
                          flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    pix = pdf.Pixmap(pdf.csRGB, grid.width, grid.height, view.tobytes(), False)
    pix.set_origin(grid.x0,grid.y0)
    return pix, scale


def measure_line_style(page: pdf.Page, rect, revision: str, text=None, peers=(), *, native=None,
                       composite=None, raster=None) -> dict:
    """Measure primary and peers in one bounded RGB crop. Unknown classes stay null."""
    measurements = []
    boxes = [] if rect is None else [(list(rect), text), *peers]
    separate = composite is not None and len(boxes) > 1 and native is None and raster is None
    pix, scale = (None, 1.) if separate else raster or _measurement_crop(page, [box for box, _ in boxes], composite)
    for box, label in boxes:
        # The pen of a wide word should not depend on the distance to a peer.
        # A cached native grid lets each word use its own bounded sampling scale.
        tile, zoom = _measurement_crop(page, [box], composite) if separate else (pix, scale)
        observation = _printed_blank_ink(page, box, label, zoom, tile) if tile else None
        if (observation and label and len(label.strip()) <= 2 and not observation["bodies"]
                and tile is not None and composite is None and native is None and raster is None):
            # A short label can have just one measurable stem. Its medial
            # diameter can change by a whole sample as the print meets the
            # device grid. Measure it at two neighboring scales as well.
            area = (pdf.Rect(box)*page.rotation_matrix + (-2,-2,2,2)) & page.rect
            pens = [observation["stroke"]]
            for density in (zoom*5/6, zoom*7/6):
                other = page.get_pixmap(clip=area, matrix=pdf.Matrix(density, density),
                                        colorspace=pdf.csRGB, alpha=False)
                ink = _printed_blank_ink(page, box, label, density, other)
                if ink and abs(ink["height"]-observation["height"]) <= 2/density:
                    pens.append(ink["stroke"])
            observation["stroke"] = float(np.median(pens))
        measurements.append(observation)
    primary = measurements[0] if measurements else None
    heights = dict.fromkeys(("cap", "x-height", "ascender", "descender", "t", "hangul"))
    baseline = None
    if primary:
        for cls in heights:
            bodies = [(t,b) for ((_, label), obs) in zip(boxes, measurements) if label and obs
                      and abs(obs["height"]/primary["height"]-1) <= .08
                      for c,t,b in obs["bodies"] if c == cls]
            if bodies:
                heights[cls] = float(np.median([b-t for t,b in bodies]))
        bottoms = [b for c,_,b in primary["bodies"] if c in ("cap","x-height","ascender","t","hangul")]
        baseline = float(np.median(bottoms)) if bottoms else primary["bottom"]
    display = pdf.Rect(rect)*page.rotation_matrix if rect is not None else None
    extra = {}
    if native is not None:
        extra["native"] = native
        # Known PDF ink colour isolates authored type on a nonuniform background.
        if pix and display:
            from .clone_edit import _measure_stroke_width

            roi = (display*scale).irect & pix.irect
            rgb = np.frombuffer(pix.samples_mv, np.uint8).reshape(pix.height, pix.width, 3)
            rgb = rgb[roi.y0-pix.y:roi.y1-pix.y, roi.x0-pix.x:roi.x1-pix.x].astype(np.float32)
            if min(rgb.shape[:2]) >= 2:
                paper = np.median(np.concatenate((rgb[0], rgb[-1], rgb[:,0], rgb[:,-1])), axis=0)
                pigment = np.array([(native["color"] >> n) & 255 for n in (16,8,0)])-paper
                if max(abs(pigment)) >= 24:
                    alpha = np.clip(((rgb-paper) @ pigment)/(pigment @ pigment), 0, 1)
                    rows = np.flatnonzero((alpha >= .5).any(axis=1))
                    if rows.size:
                        extra["authored_ink"] = [float(rows[-1]-rows[0]+1)/scale,
                                                (roi.y0+float(rows[-1])+1)/scale-(display.y0+display.y1)/2,
                                                _measure_stroke_width(alpha, peak=1.)/scale]
    return dict(**extra, version=1, source_revision=revision, page=page.number+1, rotation=page.rotation,
                box_frame="unrotated-crop", metric_frame="display-top-left", units="pt", color_space="sRGB8",
                rect=list(rect) if rect is not None else None, display_rect=list(display) if display else None,
                text=text, peers=list(peers), samples=measurements, class_heights=heights,
                baseline_offset=baseline-(display.y0+display.y1)/2 if baseline is not None else None,
                confidence=dict(height="measured" if primary else "unknown",
                                baseline="observed" if primary and bottoms else "estimated" if primary else "unknown",
                                vertical_stroke="measured" if primary and primary["vertical_stroke"] else "unknown",
                                horizontal_stroke="measured" if primary and primary["horizontal_stroke"] else "unknown",
                                stroke="measured" if primary else "unknown", color="measured" if primary else "unknown",
                                class_heights={c:"observed" if h is not None else "unknown" for c,h in heights.items()}))


def validate(style, page, bounds):
    """Validate a portable observation before a recipe or request can feed the rasterizer."""
    def number(n, low, high):
        return type(n) in (int, float) and low <= n <= high

    def box(r):
        return (isinstance(r, (list, tuple)) and len(r) == 4 and all(number(v,-1e6,1e6) for v in r)
                and not pdf.Rect(r).is_empty and bounds.contains(pdf.Rect(r)))

    def label(s):
        return s is None or isinstance(s, str) and len(s) <= 4096

    try:
        if not (style["version"] == 1 and style["page"] == page and style["units"] == "pt"
                and style["box_frame"] == "unrotated-crop" and style["metric_frame"] == "display-top-left"
                and style["rotation"] in (0,90,180,270) and isinstance(style["source_revision"], str)
                and len(style["source_revision"]) <= 128 and label(style["text"])
                and (style["rect"] is None or box(style["rect"]))
                and len(style["peers"]) <= 4 and all(box(r) and label(t) for r,t in style["peers"])
                and len(style["samples"]) == len(style["peers"]) + int(style["rect"] is not None)
                and number(style.get("grid_shift_pt", 0),-1,1)
                and (style["baseline_offset"] is None or number(style["baseline_offset"], -1000, 1000))
                and all(h is None or number(h,0,1000) for h in style["class_heights"].values())
                and "cap" in style["class_heights"]):
            raise ValueError
        if "native" in style:
            native = style["native"]
            if not (native["source"] == "text" and label(native["font_name"])
                    and native["font_class"] in ("sans", "serif") and isinstance(native["font_name"], str) and type(native["color"]) is int
                    and 0 <= native["color"] <= 0xffffff and number(native["size_pt"], .001, 4096)
                    and set(native) <= {"source","font_name","font_class","color","size_pt","blank_standard","blank_baseline"}
                    and ("blank_standard" not in native or native["blank_standard"] in pdf.Base14_fontnames)
                    and number(native.get("blank_baseline", 0), -4096, 4096)):
                raise ValueError
        if "authored_ink" in style and not (len(style["authored_ink"]) == 3 and
                all(number(v,-4096,4096) for v in style["authored_ink"])):
            raise ValueError
        for obs in style["samples"]:
            if obs is not None and not (number(obs["height"], .001, 1000) and number(obs["stroke"], 0, 1000)
                    and (obs.get("glyph_upright") is None or number(obs["glyph_upright"], 0, 1000))
                    and number(obs["bottom"], -1e6, 1e6) and len(obs["color"]) == 3
                    and all(number(c,0,255) for c in obs["color"]) and isinstance(obs["square_script"], bool)
                    and len(obs["bodies"]) <= 4096 and all(isinstance(c,str) and number(t,-1e6,1e6)
                    and number(b,t,t+1000) for c,t,b in obs["bodies"])):
                raise ValueError
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ValueError("invalid measured line style") from exc


def revision_id(doc: pdf.Document) -> str:
    """Digest the input revision without making a second in-memory copy."""
    import hashlib

    if doc.stream is not None:
        return hashlib.sha256(doc.stream).hexdigest()
    if doc.name:
        with open(doc.name, "rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    return hashlib.sha256(doc.tobytes(no_new_id=True)).hexdigest()


def _target_pixels(page, rect, scale):
    pix = page.get_pixmap(clip=rect, matrix=pdf.Matrix(scale, scale), colorspace=pdf.csGRAY, alpha=False)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height,pix.width), pdf.IRect(pix.irect)


def target_snapshot(page, op, revision):
    """Keep only the clicked target's original core ink for saved-revision checks."""
    box = pdf.Rect(op.blank_bounds or op.rect)
    disp = (box * page.rotation_matrix) & page.rect
    style = op.line_style
    if style is None:
        sample = pdf.Rect(op.sample_rect or op.rect)
        label = op.sample_text or _source_word(page, sample*page.rotation_matrix, page.get_text("words"))
        style = measure_line_style(page, sample, revision, label)
    scale = min(4., math.sqrt(65536/max(1., abs(disp))), 1024/max(1., disp.width, disp.height))
    if op.kind == "type_scan":
        # Insertion owns no pre-existing glyphs. A neighbouring word can lie
        # inside the draft bounds and must survive unchanged.
        return style, disp, scale, None, None, None, None
    pixels, grid = _target_pixels(page, disp, scale)
    bg = float(np.median(pixels)) if pixels.size else 255.
    dark = bg >= 128
    distance = (bg-pixels) if dark else (pixels-bg)
    mask = distance > max(24., .5*float(distance.max(initial=0)))
    return style, disp, scale, grid, mask, bg, dark


def saved_metrics(page, op, report, snapshot, revision):
    """Measure the reopened encoded output and old ink outside localized replacement words."""
    source, original, scale, grid, previous, paper, dark = snapshot
    permitted = pdf.Rect(report.get("affected_rect") or report.get("rect") or op.rect)
    permitted |= pdf.Rect(op.blank_bounds or op.rect)
    area = (permitted*page.rotation_matrix + (-3,-3,3,3)) & page.rect
    expected = "".join(op.value.split())
    words = [w for w in page.get_text("words") if (pdf.Rect(w[:4])*page.rotation_matrix).intersects(area)]
    choices = []
    for i,w in enumerate(words):
        if not expected.startswith(w[4]) or not w[4]:
            continue
        letters = ""
        for j in range(i,len(words)):
            letters += words[j][4]
            if not expected.startswith(letters):
                break
            if letters == expected:
                r = pdf.Rect(w[:4])*page.rotation_matrix
                choices.append((abs(r.x0-original.x0)+abs(r.y0-original.y0), i,j+1))
                break
    selected = []
    if choices:
        _,i,j = min(choices)
        selected = words[i:j]
    raster = _measurement_crop(page, [w[:4] for w in selected])
    saved = [measure_line_style(page, w[:4], revision, w[4], raster=raster) for w in selected]
    residual = 0
    if previous is not None:
        after, _ = _target_pixels(page, original, scale)
        retained = previous & ((paper-after if dark else after-paper) > 24)
        for w in selected:
            covered = (pdf.Rect(w[:4])*page.rotation_matrix*scale).irect & grid
            if not covered.is_empty:
                retained[covered.y0-grid.y0:covered.y1-grid.y0, covered.x0-grid.x0:covered.x1-grid.x0] = False
        residual = int(retained.sum())
    anchor = pdf.Rect(op.rect)*page.rotation_matrix if op.kind == "type_scan" else original
    baseline = source["baseline_offset"]
    source_y = (anchor.y0+anchor.y1)/2 + baseline if baseline is not None else None
    offsets = [s["baseline_offset"]+(s["display_rect"][1]+s["display_rect"][3])/2-source_y
               if source_y is not None and s["baseline_offset"] is not None else None for s in saved]
    return dict(source=source, saved=saved, expected_baseline_y_pt=source_y, baseline_error_pt=offsets,
                residual_old_px=residual if selected else None, residual_px_per_pt=scale,
                residual_coverage="outside replacement word envelopes", saved_revision=revision)
