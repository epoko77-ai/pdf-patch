"""Rendered typography checks shared by the checklist and the real-document sweep."""

from __future__ import annotations

from contextlib import ExitStack, closing
import ctypes
from dataclasses import dataclass
from functools import lru_cache
import math

import cv2
import numpy as np
import pymupdf as pdf
from PIL import Image, ImageDraw, ImageFont
from pdf_patch import fields, fonts, inspector, ui

if __package__:
    from .native_stencil import residual_pixels
    from .scan_stencil import paint_stencil, rasterize_stencil
else:
    from native_stencil import residual_pixels
    from scan_stencil import paint_stencil, rasterize_stencil


def delta_e2000(rgb1, rgb2) -> float:
    """CIEDE2000 with D65 sRGB input and unit parametric weights."""
    rgb = np.float32([[rgb1, rgb2]]) / 255
    (l1, a1, b1), (l2, a2, b2) = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[0].astype(float)
    c = (math.hypot(a1, b1) + math.hypot(a2, b2)) / 2
    g = (1 - math.sqrt(c**7 / (c**7 + 25**7))) / 2
    a1, a2 = (1 + g) * a1, (1 + g) * a2
    c1, c2 = math.hypot(a1, b1), math.hypot(a2, b2)
    h1, h2 = (math.degrees(math.atan2(b, a)) % 360 for a, b in [(a1, b1), (a2, b2)])
    dl, dc = l2 - l1, c2 - c1
    dh = (h2 - h1 + 180) % 360 - 180 if c1 * c2 else 0
    dh = 2 * math.sqrt(c1 * c2) * math.sin(math.radians(dh / 2))
    h = (h1 + h2) / 2
    if not c1 * c2:
        h = h1 + h2
    elif abs(h1 - h2) > 180:
        h += 180 if h < 180 else -180
    def cos(x):
        return math.cos(math.radians(x))
    t = 1 - .17*cos(h-30) + .24*cos(2*h) + .32*cos(3*h+6) - .20*cos(4*h-63)
    l, c = (l1 + l2) / 2, (c1 + c2) / 2
    dl /= 1 + .015*(l-50)**2 / math.sqrt(20+(l-50)**2)
    dc /= 1 + .045*c
    dh /= 1 + .015*c*t
    rt = -2 * math.sqrt(c**7 / (c**7+25**7)) * math.sin(
        math.radians(60 * math.exp(-((h-275)/25)**2)))
    return math.sqrt(dl*dl + dc*dc + dh*dh + rt*dc*dh)


def _words(page, box):
    return [w for w in page.get_text("words") if (pdf.Point(w[:2])+pdf.Point(w[2:4]))/2 in box]


def blank_reference(words, at, rotation=pdf.Identity):
    """Find a body-sized printed line in the click's column, in displayed space."""
    candidates = [(pdf.Rect(w[:4]) * rotation, w) for w in words if w[4].strip()]
    # The blank writer samples horizontal body print in this height range.
    # A display title spanning several columns is not a body-line exemplar.
    candidates = [(r, w) for r, w in candidates if 4 <= r.height <= 36 and r.width >= .25*r.height]
    lines = []
    for box, word in sorted(candidates, key=lambda pair: pair[0].x0):
        cy = (box.y0+box.y1)/2
        for extent, members in lines:
            h = min(extent.height, box.height)
            if abs((extent.y0+extent.y1)/2-cy) <= .4*h and box.x0-extent.x1 <= 2*h:
                extent.include_rect(box)
                members.append((box, word))
                break
        else:
            lines.append((pdf.Rect(box), [(box, word)]))
    if not lines:
        return None
    def dx(r):
        return max(r.x0-at[0], at[0]-r.x1, 0.)
    def distance(r):
        return dx(r)**2 + 4*((r.y0+r.y1)/2-at[1])**2
    def same_column(r):
        # Blank space immediately following a line is a continuation of
        # that line, including when the paragraph below extends farther right.
        return dx(r) <= r.height or (dx(r) <= 3*r.height and abs((r.y0+r.y1)/2-at[1]) <= r.height)
    column = [line for line in lines if same_column(line[0])]
    _, members = min(column or lines, key=lambda line: distance(line[0]))
    return min(members, key=lambda pair: distance(pair[0]))[1]


def stationary_hidden_swap(before, after, source, original, output):
    """Prove that *only* the named hidden glyphs changed on the entire page."""
    def remaining(page, spans, box, token):
        selected = set()
        text = []
        for span in spans:
            if span.visibility == "visible":
                continue
            for ch, origin, bounds in span.chars:
                r = pdf.Rect(bounds)
                if not ch.isspace() and (r.tl+r.br)/2 in box:
                    selected.add((span.seqno, ord(ch), origin, bounds))
                    text.append(ch)
        if "".join(text) != token:
            return None
        # Use the raw trace for the comparison. An unmapped adjacent glyph
        # still has an identity and a position even if extraction omits it.
        return [(span["font"], span["type"], glyph) for span in page.get_texttrace() for glyph in span["chars"]
                if not (0 <= glyph[0] <= 0x10ffff and chr(glyph[0]).isspace())
                and (span["seqno"], glyph[0], glyph[2], glyph[3]) not in selected]

    spans = inspector.text_spans(before)
    run = ui._hidden_run([s for s in spans if s.visibility != "visible"], source, original, before.rotation_matrix)
    if not run:
        return False
    old = remaining(before, spans, pdf.Rect(run[1]), original)
    return old is not None and old == remaining(after, inspector.text_spans(after), pdf.Rect(output[:4]), output[4])


def _knockout(page, stack):
    """Render the original artwork under the native glyphs in a disposable page."""
    doc = stack.enter_context(pdf.open())
    doc.insert_pdf(page.parent, from_page=page.number, to_page=page.number)
    pg = doc[0]
    pg.add_redact_annot(pg.rect * pg.derotation_matrix, fill=False)
    pg.apply_redactions(images=0, graphics=0)
    return pg


def _rgb(page, clip, zoom):
    pix = page.get_pixmap(clip=clip, matrix=pdf.Matrix(zoom, zoom), colorspace=pdf.csRGB, alpha=False)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)


def _stem(mask):
    # Diameter at medial ridges measures strokes in any orientation, including
    # crossbars and curves. Exclude the zero padding from the distance field.
    dist = cv2.distanceTransform(np.pad(mask.astype('uint8'), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    ridge = (dist > 0) & (dist >= cv2.dilate(dist, np.ones((3, 3), np.uint8)) - .01)
    diameters = 2*dist[ridge]
    return float(np.mean(np.clip(diameters, *np.percentile(diameters, [25, 75]))))


@dataclass
class Ink:
    text: str
    box: pdf.Rect
    height: float
    bottom: float
    stroke: float
    color: np.ndarray
    bodies: list[tuple[str, float, float, np.ndarray]]
    normal: tuple[float, float]


def _rim_background(rgb):
    # Sample the local paper, which may be black or strongly coloured. A
    # border median is less sensitive to bold type than a whole-word quantile.
    rim = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
    return np.median(rim, axis=0).astype(np.int16)


class _Render:
    def __init__(self, page, background, clip, zoom):
        self.zoom = zoom
        self.rotation = page.rotation_matrix
        self.origin = (clip * zoom).irect.tl
        self.rgb = _rgb(page, clip, zoom)
        self.background = _rgb(background, clip, zoom) if background is not None else None
        self.glyphs = []
        self.native = background is not None
        self.directions = [(pdf.Rect(s["bbox"]), s["dir"]) for s in page.get_texttrace()
                           if self.native and s["type"] in (0, 1)]
        if background is not None:
            import pypdfium2 as pdfium

            with pdf.open() as single:
                single.insert_pdf(page.parent, from_page=page.number, to_page=page.number)
                data = single.tobytes()
            with closing(pdfium.PdfDocument(data)) as doc, closing(doc[0]) as pg, closing(pg.get_textpage()) as tp:
                left, bottom, right, top = pg.get_bbox()
                unit = (page.rect * page.derotation_matrix).width / (right-left)
                matrix = pdf.Matrix(unit, 0, 0, -unit, -left*unit, top*unit)
                for i in range(tp.count_chars()):
                    c = chr(pdfium.raw.FPDFText_GetUnicode(tp, i))
                    if c.isspace():
                        continue
                    r = pdf.Rect(tp.get_charbox(i)) * matrix
                    if not r.is_empty and (r * self.rotation).intersects(clip):
                        obj = pdfium.raw.FPDFText_GetTextObject(tp, i)
                        if not obj:
                            continue
                        mode = pdfium.raw.FPDFTextObj_GetTextRenderMode(obj)
                        if mode not in (0, 1, 2, 4, 5, 6):
                            continue
                        if mode in (1, 2, 5, 6):
                            width = ctypes.c_float()
                            pdfium.raw.FPDFPageObj_GetStrokeWidth(obj, ctypes.byref(width))
                            radius = width.value * unit / 2
                            r += (-radius,-radius,radius,radius)
                        self.glyphs.append((c, r))

    def region(self, rect):
        r = ((rect * self.rotation) * self.zoom).irect
        x, y = map(int, self.origin)
        return (slice(max(0, r.y0-y), max(0, r.y1-y)), slice(max(0, r.x0-x), max(0, r.x1-x)))

    def mask(self, rect):
        region = self.region(rect)
        rgb = self.rgb[region]
        if min(rgb.shape[:2]) == 0:
            raise ValueError("ink box is outside the render")
        bg = self.background[region] if self.background is not None else _rim_background(rgb)
        diff = np.abs(rgb.astype(np.int16) - bg).max(axis=2)
        samples = diff[diff > 8]
        if not len(samples):
            raise ValueError("no measurable replacement or reference ink")
        peak = np.percentile(samples, 95)
        return diff >= max(10, .5*peak), np.median(rgb[diff >= max(10, .94*peak)], axis=0)

    def measure(self, box, text):
        glyphs = [(c, r) for c, r in self.glyphs if (r.tl+r.br)/2 in box]
        if glyphs:
            # Loose em boxes can contain the tops of glyphs on the next row.
            # PDFium's character ink bounds isolate the actual painted bodies.
            extent = pdf.Rect()
            for _, r in glyphs:
                extent |= r
            margin = 1/self.zoom
            box = extent + (-margin, -margin, margin, margin)
        mask, color = self.mask(box)
        if glyphs:
            support = np.zeros_like(mask)
            rows, cols = self.region(box)
            for _, r in glyphs:
                y, x = self.region(r + (-margin,-margin,margin,margin))
                support[y.start-rows.start:y.stop-rows.start, x.start-cols.start:x.stop-cols.start] = True
            mask &= support
        if not mask.any():
            raise ValueError("glyph bounds contain no visible ink")
        rows, cols = self.region(box)
        rgb = self.rgb[rows, cols]
        background = self.background[rows, cols] if self.background is not None else _rim_background(rgb)
        contrast = np.abs(rgb.astype(np.int16)-background).max(axis=2)
        # Physical gutters can isolate letters even when the scan has no text
        # objects. Map them only if the ordered run count agrees with the word.
        # Native glyph extents also isolate touching letters and kerning.
        segments = []
        faint = contrast > max(8, .04*contrast.max())
        bounds = np.flatnonzero(np.diff(np.pad(faint.any(axis=0), 1))).reshape(-1, 2)
        letters = ''.join(text.split())
        if glyphs and ''.join(c for c, _ in glyphs) == letters:
            for c, r in glyphs:
                gy, gx = self.region(r + (-margin,-margin,margin,margin))
                segments.append((c, slice(max(0, gy.start-rows.start), gy.stop-rows.start),
                                 slice(max(0, gx.start-cols.start), gx.stop-cols.start)))
        elif letters and all('가' <= c <= '힣' for c in letters) and len(bounds):
            # The jamo inside a syllable may have a wider gap than the margin
            # between adjacent syllables. Find each boundary near the measured
            # full-width advance, allowing antialiased edges in the gutter.
            left, right = bounds[0, 0], bounds[-1, 1]
            pitch = (right-left)/len(letters)
            gutters = np.flatnonzero(~mask.any(axis=0))
            cuts = [left]
            for n in range(1, len(letters)):
                mid = left+n*pitch
                near = gutters[np.abs(gutters-mid) < .25*pitch]
                if not near.size:
                    break
                cuts.append(int(near[np.argmin(np.abs(near-mid))]))
            if len(cuts) == len(letters):
                segments = [(c, slice(0, len(mask)), slice(l, r))
                            for c, l, r in zip(letters, cuts, [*cuts[1:], right])]
        elif len(bounds) == len(letters):
            segments = [(c, slice(0, len(mask)), slice(l, r)) for c, (l, r) in zip(letters, bounds)]
        direction = (1., 0.)
        if self.native:
            directions = [(abs(span & box), d) for span, d in self.directions if span.intersects(box)]
            dx, dy = max(directions, default=(0, direction), key=lambda entry: entry[0])[1]
            matrix = self.rotation
            direction = (dx*matrix.a+dy*matrix.c, dx*matrix.b+dy*matrix.d)
        nx, ny = -direction[1], direction[0]
        def extent(ink, x0, y0):
            ys, xs = np.nonzero(ink)
            projection = nx*(xs+x0+self.origin.x+.5) + ny*(ys+y0+self.origin.y+.5)
            half = (abs(nx)+abs(ny))/2
            return (np.ptp(projection)+2*half)/self.zoom, (projection.max()+half)/self.zoom

        bodies = []
        for c, yr, xr in segments:
            if not c.isalnum():
                continue
            strength = contrast[yr, xr]
            ink = strength[strength > 8]
            if not ink.size:
                raise ValueError("glyph bounds contain no visible ink")
            peak = np.percentile(ink, 95)
            local = strength >= max(10, .5*peak)
            core = strength >= max(10, .94*peak)
            h, base = extent(local, cols.start+xr.start, rows.start+yr.start)
            bodies.append((c, h, base, np.median(rgb[yr, xr][core], axis=0)))
        height, bottom = extent(mask, cols.start, rows.start)
        return Ink(text, box, height, bottom, _stem(mask)/self.zoom, color, bodies, (nx, ny))


def _kind(text):
    if any('가' <= c <= '힣' for c in text):
        return 'hangul'
    if any(c in 'gjpqy' for c in text):
        return 'descenders'
    if any(c.isupper() or c.isdigit() or c in 'bdfhklt' for c in text):
        return 'cap'
    return 'lower'


def _median(samples, attr):
    return np.median([getattr(s, attr) for s in samples], axis=0)


@lru_cache(maxsize=512)
def _body_sample(path, value, em):
    font = ImageFont.truetype(path, em)
    l, t, r, b = font.getbbox(value, anchor="ls")
    mask = Image.new("L", (max(1, r-l+2), max(1, b-t+2)))
    ImageDraw.Draw(mask).text((1-l, 1-t), value, font=font, anchor="ls", fill=255)
    ink = np.asarray(mask) > 127
    rows = np.flatnonzero(ink.any(axis=1))
    if not rows.size:
        raise ValueError("reference font produced empty ink")
    return rows[-1]-rows[0]+1, b, _stem(ink)


def _body_proportions(path, original, text, em):
    """Calibrate the natural differences between two strings in the source face."""
    h, b, w = _body_sample(path, original, em)
    nh, nb, nw = _body_sample(path, text, em)
    return nh/h, (nb-b)/h, nw/w


def compare_fidelity(before: pdf.Page, after: pdf.Page, source_box, output_words, *, scan=False, original_text="",
                     blank_at=None, shift_y=0., leading=None, scan_edit=None, stencil=None, reference_words=None) -> tuple[dict, list[str]]:
    """Compare each saved word to source typography in unrotated PDF coordinates."""
    stats, errors = {}, []
    try:
        src = pdf.Rect(source_box)
        words = _words(before, src)
        if not words or original_text and len(original_text.split()) == 1:
            words = [(*src, original_text)]
        outputs = [(pdf.Rect(w[:4]), w[4]) for w in output_words]
        if not outputs:
            raise ValueError("missing localized replacement")
        near = []
        for w in before.get_text("words") if reference_words is None else reference_words:
            r = pdf.Rect(w[:4])
            if not r.intersects(src) and abs(r.y1-src.y1) < .2*src.height and .8*src.height <= r.height <= 1.2*src.height:
                near.append((r, w[4]))
        near.sort(key=lambda item: min(abs(item[0].x0-src.x1), abs(src.x0-item[0].x1)))
        near = [pair for pair in near[:2] if min(abs(pair[0].x0-src.x1), abs(src.x0-pair[0].x1)) < 3*src.height]
        clip = src
        for box, _ in outputs+near:
            clip = clip | box
        clip = (clip * before.rotation_matrix + (-1,-1,1,1)) & before.rect
        zoom = min(12., math.sqrt(6_000_000/max(1., abs(clip))))
        with ExitStack() as stack:
            old, new = [_Render(p, None if scan else _knockout(p, stack), clip, zoom) for p in (before, after)]
            samples = [old.measure(pdf.Rect(w[:4]), w[4]) for w in words]
            neighbors = [old.measure(r, text) for r, text in near]
            painted = [new.measure(r, text) for r, text in outputs]
            stats.update(reference_words=len(samples), same_line_neighbors=len(neighbors), words=[])
            # Use only neighbours belonging to the source style. A slide often
            # places two independently coloured labels on the same baseline.
            same_style = [n for n in neighbors if delta_e2000(n.color, _median(samples, 'color')) < 12
                          and abs(n.height / _median(samples, 'height') - 1) <= .08]
            refs = samples + same_style
            bases = sorted(s.bottom for s in samples)
            rows = []
            for base in bases:
                if not rows or base-rows[-1][-1] > .45*_median(samples, 'height'):
                    rows.append([])
                rows[-1].append(base)
            leads = np.diff([np.median(row) for row in rows])
            spans = [s for s in before.get_texttrace() if src.intersects(s["bbox"])]
            name = spans[0]["font"] if spans else ""
            family = fields.font_class(name) if name else "sans"
            profile = fonts.nanum_fallback(family)
            exact_profile = name in ("NanumMyeongjo", "NanumGothic", "NanumMyeongjoRegular", "NanumGothicRegular")
            em = round(zoom*spans[0]["size"]) if spans else 128
            for p in painted:
                comparable = ([s for s in refs if s.text == p.text]
                              or [s for s in refs if _kind(s.text) == _kind(p.text)] or refs)
                height = float(_median(comparable, 'height'))
                stroke = float(_median(comparable, 'stroke'))
                source_base = min((s.bottom + shift_y for s in comparable), key=lambda b: abs(b-p.bottom))
                step = leading or (float(np.median(leads)) if len(leads) else None)
                if step and abs(p.bottom-source_base) > .5*step:
                    # Use the source line sequence extended by its measured leading.
                    source_base += max(-len(rows)+1, round((p.bottom-source_base)/step))*step
                if blank_at is not None:
                    center = ((src.tl+src.br)/2) * old.rotation
                    nx, ny = p.normal
                    source_base = (_median(comparable, 'bottom') + nx*(blank_at[0]-center.x)
                                   + ny*(blank_at[1]-center.y))
                cross_script = all(_kind(s.text) != _kind(p.text) for s in comparable)
                if cross_script or exact_profile and p.text != comparable[0].text:
                    source_word = comparable[0].text
                    if not source_word:
                        raise ValueError("reference script is unknown")
                    h, base, width = _body_proportions(profile, source_word, p.text, max(16, em))
                    height = comparable[0].height
                    stroke = comparable[0].stroke
                    source_base += base * height
                    height *= h
                    stroke *= width
                metrics = dict(height_ratio=p.height/height, stroke_ratio=p.stroke/stroke,
                               delta_e2000=delta_e2000(p.color, _median(comparable, 'color')),
                               baseline_offset=(p.bottom-source_base)/height)
                stats['words'].append({k: round(float(v), 4) for k, v in metrics.items()})
                for label, failed in [('ink height', abs(metrics['height_ratio']-1) > (.08 if scan else .05)),
                                      ('stroke width', abs(metrics['stroke_ratio']-1) > .20),
                                      ('ink colour', metrics['delta_e2000'] >= 12),
                                      ('baseline', abs(metrics['baseline_offset']) > .08)]:
                    if failed and label not in errors:
                        errors.append(label)
                for letter, body, bottom, color in p.bodies:
                    # A single short or discoloured letter can disappear in a
                    # word-wide median. Compare the same character when its
                    # source silhouette can be identified without guessing.
                    peers = [(ref, h, b, col) for ref in comparable for c, h, b, col in ref.bodies if c == letter]
                    if not peers:
                        if delta_e2000(color, _median(comparable, 'color')) >= 12 and 'ink colour' not in errors:
                            errors.append('ink colour')
                        # Latin flat-topped capitals share the cap height and baseline.
                        if letter in 'EFHIKLMNTXZ':
                            peers = [(ref, h, b, col) for ref in comparable for c, h, b, col in ref.bodies
                                     if c in 'EFHIKLMNTXZ']
                        if not peers:
                            continue
                    h = float(np.median([v[1] for v in peers]))
                    offset = np.median([v[2]-v[0].bottom for v in peers])
                    body_ratio = body/h
                    de = delta_e2000(color, np.median([v[3] for v in peers], axis=0))
                    baseline = (bottom-source_base-offset)/height
                    checks = [('ink height', abs(body_ratio-1) > (.08 if scan else .05)),
                              ('ink colour', de >= 12), ('baseline', abs(baseline) > .08)]
                    for label, failed in checks:
                        if failed and label not in errors:
                            errors.append(label)
                    if any(failed for _, failed in checks):
                        stats.setdefault('glyph_failures', []).append(dict(letter=letter,
                            height_ratio=round(float(body_ratio), 4), delta_e2000=round(de, 4),
                            baseline_offset=round(float(baseline), 4)))
            residual = 0
            support = None
            if scan_edit is not None:
                selected = pdf.Rect(scan_edit["rect"]) * before.derotation_matrix
                stencil = paint_stencil(before, selected, scan_edit["value"], scan_edit.get("layer_rect"),
                                        original_text=original_text, rgb=lambda page: _rgb(page, clip, zoom))
            if stencil is not None:
                support = rasterize_stencil(stencil, before, clip, zoom)
                stats["mask_source"] = "source glyph stencil"
            if blank_at is None:
                for w in words:
                    box = pdf.Rect(w[:4])
                    if support is not None:
                        region = old.region(box)
                        src_rgb = old.rgb[region].astype(np.float32)
                        bg = _rim_background(src_rgb)
                        # Project onto the original ink direction, including
                        # faded ghosts on dark and chromatic backgrounds.
                        vec = src_rgb-bg
                        norm = np.maximum(1., np.linalg.norm(vec, axis=2))
                        paint = new.rgb[region].astype(np.float32)
                        if len(stencil) >= 3 and stencil[2] is not None:
                            paint -= stencil[2][region]
                        surviving = ((paint-bg)*vec).sum(axis=2)/norm
                        # On solid paper, any surviving source-coloured sample
                        # counts, including the antialiased outline. Textured
                        # scans require separation from the local paper noise.
                        rim = np.concatenate((src_rgb[0], src_rgb[-1], src_rgb[:,0], src_rgb[:,-1]))
                        noise = float(np.percentile(np.linalg.norm(rim-bg, axis=1), 75))
                        threshold = 0. if noise < 1. else max(1., noise)
                        source_ink = np.linalg.norm(vec, axis=2) > threshold
                        if len(stencil) >= 3 and stencil[2] is not None:
                            # The source JPEG already contains ringing in clean
                            # paper. Identify its printed strokes by the two
                            # classes in the original contrast histogram. The
                            # saved residual is still tested to the paper floor.
                            contrast = np.max(np.abs(vec), axis=2).astype(np.uint8)
                            _, classified = cv2.threshold(contrast, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
                            source_ink &= classified != 0
                        residual += int((source_ink & ~support[region] & (surviving > threshold)).sum())
                    elif scan:
                        raise ValueError("missing independent scan glyph stencil")
                    else:
                        residual = residual_pixels(before, after, words, outputs, clip, zoom)
                        stats["mask_source"] = "isolated native glyph paint"
                        break
            stats['residual_old_px'] = residual
            if residual:
                errors.append('residual old ink')
    except (ValueError, RuntimeError, ArithmeticError, OSError, IndexError) as exc:
        errors.append(f'cannot measure ink ({exc})')
    return stats, ['fidelity: ' + e for e in errors]
