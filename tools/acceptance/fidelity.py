"""Rendered typography checks shared by the checklist and the real-document sweep."""

from __future__ import annotations

from contextlib import ExitStack, closing
import ctypes
from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
import math

import cv2
import numpy as np
import pymupdf as pdf
from PIL import Image, ImageDraw, ImageFont
from pdf_patch import fields, fonts, inspector, ocr, overlay
from pdf_patch.geometry import placements

if __package__:
    from .native_stencil import residual_pixels
    from .scan_oracle import detect_vertical_column, isolate_vertical_column, segment_vertical_cells
    from .scan_stencil import paint_stencil, rasterize_stencil
else:
    from native_stencil import residual_pixels
    from scan_oracle import detect_vertical_column, isolate_vertical_column, segment_vertical_cells
    from scan_stencil import paint_stencil, rasterize_stencil


def blank_reference(words, at, rotation=pdf.Identity):
    """Independently rank printed rows and their words in displayed coordinates."""
    rows = []
    for w in sorted(words, key=lambda w: (*tuple(pdf.Rect(w[:4])*rotation), w[4] or "")):
        box = pdf.Rect(w[:4])*rotation
        if not w[4] or not w[4].strip() or not 4 <= box.height <= 36 or box.width < box.height/4:
            continue
        for extent, members in rows:
            h = min(box.height, extent.height)
            if abs(box.y0+box.y1-extent.y0-extent.y1) <= .8*h and box.x0-extent.x1 <= 2*h:
                extent.include_rect(box)
                members.append((box,w))
                break
        else:
            rows.append((pdf.Rect(box), [(box,w)]))
    def rank(box):
        dx = max(0, box.x0-at[0], at[0]-box.x1)
        dy = abs((box.y0+box.y1)/2-at[1])
        aligned = dx <= box.height or dx <= 3*box.height and dy <= box.height
        return not aligned, dx*dx + 4*dy*dy, tuple(box)
    if rows:
        _, members = min(rows, key=lambda row: rank(row[0]))
        return min(members, key=lambda member: rank(member[0])[1:])[1]


def _regional_reference(page, at):
    """A page OCR miss needs an independent crop reading before a cover verdict."""
    scale = min(2., 1600/max(page.rect.width, page.rect.height))
    pix = page.get_pixmap(matrix=pdf.Matrix(scale, scale), colorspace=pdf.csGRAY)
    gray = np.frombuffer(pix.samples_mv, np.uint8).reshape(pix.height, pix.width)
    paper = cv2.medianBlur(gray, 21)
    ink = (cv2.absdiff(gray, paper) > 40).astype(np.uint8)
    joined = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3,max(3,round(3*scale))), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(joined)
    runs = []
    for x,y,w,h,area in stats[1:]:
        if 4*scale <= h <= 36*scale and .7*h <= w <= 150*scale and area >= .1*w*h:
            runs.append((*list(pdf.Rect(x,y,x+w,y+h)/scale), "?"))
    while runs:
        run = blank_reference(runs, at)
        if run is None:
            break
        runs.remove(run)
        rect = pdf.Rect(run[:4])
        crop = (rect+(-4,-3,4,3)) & page.rect
        zoom = min(4., 1024/max(crop.width, crop.height))
        pix = page.get_pixmap(matrix=pdf.Matrix(zoom,zoom), clip=crop)
        with pdf.open() as scratch:
            tile = scratch.new_page(width=pix.width/zoom+16, height=pix.height/zoom+16)
            tile.insert_image((8,8,tile.rect.width-8,tile.rect.height-8), pixmap=pix)
            words = []
            for w in ocr.page_words(tile):
                box = pdf.Rect(w[:4]) + (pix.x/zoom-8, pix.y/zoom-8, pix.x/zoom-8, pix.y/zoom-8)
                if any(c.isalnum() for c in w[4]) and abs(box & rect) >= .4*min(abs(box),abs(rect)):
                    words.append((*list(box*page.derotation_matrix), w[4]))
            match = blank_reference(words, at, page.rotation_matrix)
            if match:
                # A clipped stroke from a large illustration can read as a
                # letter in isolation. It must still be a word in context.
                body = pdf.Rect(match[:4]) * page.rotation_matrix
                pad = max(body.width, body.height)
                context = (body + (-pad, -pad, pad, pad)) & page.rect
                if len(match[4]) > 1 or match[4] in _read_crop(page, context):
                    return match, True
    # Shading and a few dust pixels are common on unprinted flyleaves.
    # Require the high-pass image to be free of even one body-sized mark.
    _, _, marks, _ = cv2.connectedComponentsWithStats(ink)
    flat = not any(h >= 2*scale or w >= 2*scale for _, _, w, h, _ in marks[1:])
    return None, flat


def freeze_blank(page, target, historical=None):
    """Pin the primary and comparison neighbours using only the pristine page."""
    scan = target["route"].startswith("scan_") and not target.get("native_blank")
    rot = page.rotation_matrix
    words = page.get_text("words")
    if scan and ocr.available():
        optical = ocr.page_words(page)
        if optical:
            words = optical
    elif not scan:
        visible = [pdf.Rect(s["bbox"]) for s in page.get_texttrace() if s["type"] in (0,1)]
        words = [w for w in words if any(r.intersects(w[:4]) for r in visible)]
    if historical is not None:
        # A recorded null is an explicit cover verdict. A missing reference is a failure.
        primary = historical.get("blank_reference")
        cover = "blank_reference" in historical and primary is None
    else:
        word = blank_reference(words, target["at"], rot)
        primary = dict(rect=list(pdf.Rect(word[:4])*rot), text=word[4]) if word else None
        # Only classify textless covers after a second source-only reading.
        if not primary and scan and ocr.available():
            words = ocr.page_words(page, dpi=144)
            word = blank_reference(words, target["at"], rot)
            if word:
                primary = dict(rect=list(pdf.Rect(word[:4])*rot), text=word[4])
        cover = False
        if primary is None and scan and ocr.available():
            word, flat = _regional_reference(page, target["at"])
            if word:
                primary = dict(rect=list(pdf.Rect(word[:4])*rot), text=word[4])
            else:
                cover = not words and (page.number == 0 or flat)
    peers = []
    if primary:
        row = pdf.Rect(primary["rect"])
        for w in words:
            box = pdf.Rect(w[:4])*rot
            gap = min(abs(box.x0-row.x1), abs(row.x0-box.x1))
            if (not box.intersects(row) and abs(box.y1-row.y1) < .2*row.height
                    and .8*row.height <= box.height <= 1.2*row.height and gap < 3*row.height):
                peers.append((gap, list(w[:5])))
    return dict(primary=primary, cover=cover, peers=[w for _,w in sorted(peers)[:2]])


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
    # Match only an exact contiguous hidden spelling near the optical target.
    # Verify the rest of the document by glyph identity, including unencoded glyphs.
    target = pdf.Rect(source)
    local = target + (-12,-12,12,12)
    hidden = [(ch, pdf.Rect(r)) for span in spans if span.visibility != "visible"
              for ch,_,r in span.chars if not ch.isspace() and local.intersects(r)]
    spelling = "".join(ch for ch,_ in hidden)
    candidates = []
    for start in range(len(hidden)):
        if original and spelling.startswith(original,start):
            r = pdf.Rect()
            for _, box in hidden[start:start+len(original)]:
                r |= box
            if r.intersects(local):
                candidates.append((abs(r.tl-target.tl) + abs(r.br-target.br), tuple(r)))
    if not candidates:
        return False
    old = remaining(before, spans, pdf.Rect(min(candidates)[1]), original)
    return old is not None and old == remaining(after, inspector.text_spans(after), pdf.Rect(output[:4]), output[4])


def _paired_bitmaps(before, after, stencil, *, canonical_decode=False):
    """Decode comparable pages only when the image is their entire visible content."""
    images, saved = placements(before), placements(after)
    if len(images) != 1 or len(saved) != 1 or before.rotation or after.rotation:
        return None
    src, dst = images[0], saved[0]
    def decode(page, image):
        key = page.parent.xref_get_key(image.xref, "Decode")
        if canonical_decode and key == ("null", "null"):
            return ("array", "[0 1]")  # DeviceGray default
        return key
    if (src.matrix != dst.matrix or src.matrix != stencil[1].matrix or src.matrix.b or src.matrix.c or
            src.matrix.a <= 0 or src.matrix.d <= 0 or not src.xref or not dst.xref or
            any(p.parent.xref_get_key(im.xref, "BitsPerComponent")[1] != "1" or
                p.parent.xref_get_key(im.xref, "ColorSpace")[1] != "/DeviceGray" or
                any(p.parent.xref_get_key(im.xref, k)[0] != "null" for k in ("SMask", "Mask"))
                for p, im in [(before, src), (after, dst)]) or
            any(e[0] not in ("fill-image", "ignore-text") for e in before.get_bboxlog()) or
            decode(before, src) != decode(after, dst) or
            before.parent.xref_get_key(src.xref, "Interpolate") != after.parent.xref_get_key(dst.xref, "Interpolate") or
            [entry for entry in before.get_bboxlog() if entry[0] != "ignore-text"] !=
            [entry for entry in after.get_bboxlog() if entry[0] != "ignore-text"]):
        return None
    original = overlay.decode_pixels(before.parent, src.xref)[:, :, 0] < 128
    final = overlay.decode_pixels(after.parent, dst.xref)[:, :, 0] < 128
    if final.shape != original.shape or original.shape != stencil[0].shape:
        return None
    return src, original, final


def _exact_cell_substitution(before, after, selected, old, value, stencil):
    """Verify a whole one-bit page against an independently segmented character cell."""
    if (len(old) != len(value) or len(old) < 3 or not old.isascii() or not old.isalnum()
            or sum(a != b for a, b in zip(old, value)) != 1):
        return False
    pair = _paired_bitmaps(before, after, stencil)
    if pair is None:
        return False
    src, original, final = pair
    r = src.pixel_rect_for(selected)
    mask = original[r.y0:r.y1, r.x0:r.x1]
    if not mask.size:
        return False
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    h = mask.shape[0]
    letters = sorted((p for p in stats[1:] if p[3] >= .4*h and p[4] >= .035*h*h), key=lambda p:p[0])
    if len(letters) != len(old) or any(a[0]+a[2] > b[0] for a,b in zip(letters,letters[1:])):
        return False
    i = next(i for i,(a,b) in enumerate(zip(old,value)) if a != b)
    x, y, w, height, _ = letters[i]
    left = r.x0+((letters[i-1][0]+letters[i-1][2]+x)//2 if i else 0)
    right = r.x0+((x+w+letters[i+1][0])//2 if i+1<len(old) else mask.shape[1])
    expected = original.copy()
    cell = np.s_[r.y0:r.y1, left:right]
    expected[cell] = stencil[0][cell].astype(bool)
    return bool(np.any(original[cell] != expected[cell]) and np.array_equal(expected, final))


def _exact_prefix(before, after, selected, old, value, output, stencil):
    """Prove that only the adjoining prefix was added and the entire old page survived."""
    if not (value.endswith(old) and len(value) > len(old) >= 4 and value.isascii()
            and value.isalpha() and value.isupper()):
        return False
    pair = _paired_bitmaps(before, after, stencil, canonical_decode=True)
    if pair is None:
        return False
    src, original, final = pair
    word = src.pixel_rect_for(selected)
    ink = stencil[0].astype(bool)
    y, x = np.nonzero(ink)
    if not x.size or not (word.x0-.55*word.height <= x.max()+1 <= word.x0
                          and word.y0-1 <= y.min() < y.max() <= word.y1+1):
        return False
    # Preserve existing paper grain. Reject overwriting a distinct printed
    # neighbour even if the new dark strokes would merely cover its ink.
    field = original[y.min():y.max()+1, x.min():word.x0]
    _, _, parts, _ = cv2.connectedComponentsWithStats(field.astype(np.uint8))
    height = y.max()-y.min()+1
    if any(part[3] >= .36*height or part[4] >= .055*height*height for part in parts[1:]):
        return False
    if np.count_nonzero(ink & ~original) < 4 or not np.array_equal(final, original | ink):
        return False
    return (_read_crop(before, selected*before.rotation_matrix) == [old]
            and _read_crop(after, output*after.rotation_matrix) == [value])


def _lost_neighbor(before, after, reference, selected, old, value, stencil):
    """Check a complete body across the paper gap beyond a frozen word's right edge."""
    if (len(old) != len(value) or not old.isascii() or not old.isalnum()
            or abs(selected.x0-reference.x0) > .25*reference.height
            or selected.x1-reference.x1 < .55*reference.height):
        return False
    pair = _paired_bitmaps(before, after, stencil, canonical_decode=True)
    if pair is None:
        return False
    src, original, final = pair
    word, submitted = (src.pixel_rect_for(r) for r in (reference, selected))
    y0 = max(0, min(word.y0, submitted.y0)-1)
    y1 = min(original.shape[0], max(word.y1, submitted.y1)+1)
    tile = original[y0:y1, word.x1:submitted.x1+1]
    if not tile.size:
        return False
    _, _, parts, _ = cv2.connectedComponentsWithStats(tile.astype(np.uint8))
    for x, y, w, h, area in parts[1:]:
        if (h < .65*word.height or area < .09*word.height**2 or x < max(2, .12*h)
                or tile[:, :x].any() or y == 0 or y+h == tile.shape[0] or x+w >= tile.shape[1]):
            continue
        # A wider substitution may translate the neighbour on its baseline.
        # Match the complete source sample grid, including its counters.
        glyph = tile[y:y+h, x:x+w]
        start = word.x1+x
        band = final[y0+y:y0+y+h]
        for left in range(max(0, start-word.height), min(band.shape[1]-w, start+word.height)+1):
            if np.array_equal(band[:, left:left+w], glyph):
                break
        else:
            return True
    return False


def _barcode_reference(render, box, token):
    """Separate a printed number from parallel bars crossing its frozen reference."""
    if len(token) < 2 or not token.isascii() or not token.isdigit():
        return None
    rows, cols = render.region(box)
    rgb = render.rgb[rows, cols]
    if min(rgb.shape[:2]) < 12:
        return None
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    _, mask = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    # A long, fixed run of coincident black/white transitions is required above
    # an uninterrupted paper gutter. The digits must belong to a separate row.
    n = max(3, round(render.zoom))
    vertical = cv2.erode(mask, np.ones((n, 1), np.uint8))
    edges = np.count_nonzero(np.diff(vertical, axis=1), axis=1)
    stripes = np.flatnonzero(edges >= max(12, 3*len(token)))
    if stripes.size < n:
        return None
    gaps = np.flatnonzero(np.diff(np.pad(~mask.any(axis=1), 1))).reshape(-1, 2)
    gutters = [(a,b) for a,b in gaps if b < .65*len(gray) and b-a >= .4*render.zoom
               and np.count_nonzero(stripes < a) >= n and np.max(edges[:a], initial=0) >= 4*len(token)]
    if not gutters:
        return None
    a,b = gutters[0]
    labels = np.where(mask[b:].any(axis=1))[0]
    if not labels.size or labels[-1]-labels[0] < 2*render.zoom:
        return None
    cut = (a+b)//2
    ref = box*render.rotation
    ref.y0 = (render.origin.y+rows.start+cut)/render.zoom
    return ref*~render.rotation, (slice(rows.start, rows.start+cut), cols)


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


def _mrc_paper(page: pdf.Page, box: pdf.Rect, clip: pdf.Rect,
               render: _Render) -> tuple[np.ndarray, np.ndarray] | None:
    """Isolate an explicit bilevel foreground over a separate source paper image."""
    layers = [pl for pl in placements(page) if pl.bbox.intersects(box)]
    if len(layers) != 2 or any(not pl.bbox.contains(box) or not pl.xref for pl in layers):
        return None
    foreground = layers[-1]
    for key in ("SMask", "Mask"):
        kind, ref = page.parent.xref_get_key(foreground.xref, key)
        if kind == "xref":
            break
    else:
        return None
    mask_xref = int(ref.split()[0])
    if page.parent.xref_get_key(mask_xref, "BitsPerComponent")[1] != "1" and (
            page.parent.xref_get_key(mask_xref, "ImageMask")[1] != "true"):
        return None
    samples = overlay.decode_pixels(page.parent, mask_xref)[:, :, 0]
    ink = samples > 0 if key == "SMask" else samples == 0
    if ink.mean() >= .5:  # An opaque page-clipping mask cannot isolate lettering.
        return None
    placement = replace(foreground, xref=mask_xref, height=ink.shape[0], width=ink.shape[1])
    interpolate = page.parent.xref_get_key(mask_xref, "Interpolate")[1] == "true"
    mask = rasterize_stencil((ink, placement, None, interpolate), page, clip, render.zoom)
    region = render.region(box)
    rgb = render.rgb[region]
    contrast = np.abs(rgb.astype(np.int16) - _rim_background(rgb)).max(axis=2)
    visible = contrast[contrast > 8]
    if not visible.size or np.any((contrast >= max(10, .94*np.percentile(visible, 95))) & ~mask[region]):
        # A watermark or a sparse clipping mask over flattened body print
        # cannot establish which parts of that print belong to the word.
        return None
    with pdf.open() as scratch:
        scratch.insert_pdf(page.parent, from_page=page.number, to_page=page.number)
        copy = scratch[0]
        fg = [pl for pl in placements(copy) if pl.bbox.intersects(box)][-1]
        scratch.update_object(fg.xref, "<</Type/XObject/Subtype/Form/BBox[0 0 1 1]/Resources<<>>>>")
        scratch.update_stream(fg.xref, b"")
        paper = _rgb(copy, clip, render.zoom)
    return mask, paper


def _separate_scan_row(box: pdf.Rect, render: _Render, mask: np.ndarray) -> tuple[pdf.Rect, list[tuple[slice, slice]]]:
    """Split only across a paper gutter from ink continuing into another row."""
    displayed = box * render.rotation
    rows, cols = render.region(box)
    occupied = mask[:, cols].any(axis=1)
    bands = [(a, b) for a, b in np.flatnonzero(np.diff(np.pad(occupied, 1))).reshape(-1, 2)
             if a < rows.stop and rows.start < b]
    if len(bands) < 2 or displayed.height > displayed.width:
        return box, []
    lo, hi = rows.start, rows.stop
    mid = (lo + hi) / 2
    body = next((b-a for a, b in bands if a <= mid < b), None)
    if body is None:
        return box, []
    protected = []
    for a, b in (bands[0], bands[-1]):
        if b-a < .5*body:  # A separated dot or accent is not another body line.
            continue
        if a < lo and (a+b)/2 < lo and b < mid:
            protected.append((slice(lo, b), cols))
            displayed.y0 = (render.origin.y + (b+bands[1][0])/2) / render.zoom
        elif b > hi and (a+b)/2 > hi and a > mid:
            protected.append((slice(a, hi), cols))
            displayed.y1 = (render.origin.y + (bands[-2][1]+a)/2) / render.zoom
    return displayed * ~render.rotation, protected


def _ink_projection(source: np.ndarray, saved: np.ndarray, paper: np.ndarray) -> np.ndarray:
    paper = paper.astype(np.float32, copy=False)
    direction = source - paper
    return ((saved-paper)*direction).sum(axis=2) / np.maximum(1., np.linalg.norm(direction, axis=2))


def _mrc_residue(source: np.ndarray, saved: np.ndarray, mask: np.ndarray, paper: np.ndarray,
                 threshold: float) -> np.ndarray:
    """Measure foreground residue and any old stroke carried by the backing image."""
    if mask.all():
        raise ValueError("foreground covers the entire paper sample")
    local = _ink_projection(source, saved, paper)
    plain = cv2.inpaint(paper, mask.astype(np.uint8), 3, cv2.INPAINT_NS)
    shadow = _ink_projection(source, paper, plain)
    clean = paper[~mask]
    unusual = ((paper < clean.min(axis=0)) | (paper > clean.max(axis=0))).any(axis=2)
    # Inpainting cannot predict the grain under a glyph. Only use its estimate
    # where the backing itself carries anomalous ink-coloured samples or a
    # coherent stroke-shaped deviation above the measured paper noise floor.
    count, labels, bounds, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    for idx in range(1, count):
        x, y, w, h = bounds[idx, :4]
        region = np.s_[y:y+h, x:x+w]
        component = labels[region] == idx
        if np.median(shadow[region][component]) > threshold:
            unusual[region] |= component
    backed = unusual & (shadow > threshold)
    return np.maximum(local, np.where(backed, _ink_projection(source, saved, plain), 0.))


def _read_crop(page, box):
    """Read a flattened crop with a clean margin and no text-layer hints."""
    scale = min(3., 2400/max(box.width, box.height))
    pix = page.get_pixmap(matrix=pdf.Matrix(scale,scale), clip=box, alpha=False)
    with pdf.open() as doc:
        crop = doc.new_page(width=box.width+24, height=box.height+24)
        crop.insert_image((12,12,12+box.width,12+box.height), pixmap=pix)
        return [w[4] for w in ocr.page_words(crop)]


def cover_typing(before: pdf.Page, after: pdf.Page, output_words: list, at: tuple | list,
                 value: str) -> tuple[dict, list[str]]:
    """Check newly painted body text when the scan has no body-style exemplar."""
    stats, errors = {"reference_words": 0, "words": []}, []
    extent = pdf.Rect()
    for word in output_words:
        box = pdf.Rect(word[:4]) * after.rotation_matrix
        extent |= box
        zoom = 8
        paper, ink = (_rgb(pg, box, zoom) for pg in (before, after))
        strength = np.abs(ink.astype(np.int16) - paper).max(axis=2)
        visible = strength[strength > 8]
        if not visible.size or strength.max() < 10:
            errors.append("no newly painted cover text")
            continue
        peak = np.percentile(visible, 95)
        body = strength >= max(10, .5*peak)
        ys = np.nonzero(body)[0]
        height = (np.ptp(ys)+1)/zoom
        offset = ((box*zoom).irect.y0 + (ys.min()+ys.max()+1)/2)/zoom - at[1]
        # Require contrast in each physically separated part of the word.
        # A single pale glyph cannot borrow the neighboring glyph's dark core.
        def luminance(rgb):
            v = rgb / 255.
            return np.where(v <= .04045, v/12.92, ((v+.055)/1.055)**2.4) @ [.2126,.7152,.0722]
        contrasts = []
        for x0, x1 in np.flatnonzero(np.diff(np.pad((strength > 8).any(axis=0), 1))).reshape(-1, 2):
            band = strength[:, x0:x1]
            core = band >= np.percentile(band[band > 8], 95)
            a, b = sorted(luminance(np.median(s[:, x0:x1][core], axis=0)) for s in (paper, ink))
            contrasts.append((b+.05)/(a+.05))
        stats["words"].append(dict(height_pt=round(float(height), 3), contrast=round(min(contrasts), 3),
                                   center_offset_pt=round(float(offset), 3)))
        if not 6 <= height <= 16:
            errors.append("cover ink height")
        if min(contrasts) < 4.5:
            errors.append("cover ink contrast")
        if abs(offset) > .08*height:
            errors.append("cover text placement")
    # Read rendered pixels in a fresh image-only crop. The download's hidden
    # text cannot establish that the visible marks actually spell the phrase.
    recognized = _read_crop(after, (extent + (-2,-2,2,2)) & after.rect) if output_words else []
    if not output_words or "".join("".join(w.split()) for w in recognized) != "".join(value.split()):
        errors.append("cover text unreadable in rendered crop")
    return stats, ["fidelity: " + error for error in dict.fromkeys(errors)]


def _stem(mask):
    # Diameter at medial ridges measures strokes in any orientation, including
    # crossbars and curves. Exclude the zero padding from the distance field.
    dist = cv2.distanceTransform(np.pad(mask.astype('uint8'), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    ridge = (dist > 0) & (dist >= cv2.dilate(dist, np.ones((3, 3), np.uint8)) - .01)
    diameters = 2*dist[ridge]
    return float(np.mean(np.clip(diameters, *np.percentile(diameters, [25, 75]))))


def _vertical_stem(mask: np.ndarray) -> float | None:
    """Width of straight strokes that persist through half a glyph's ink height."""
    ys = np.nonzero(mask)[0]
    length = max(2, math.ceil((np.ptp(ys) + 1) / 2))
    stems = cv2.erode(np.pad(mask.astype(np.uint8), ((length, length), (1, 1))),
                      np.ones((length, 1), np.uint8))
    edges = np.diff(stems.astype(np.int8), axis=1)
    widths = np.nonzero(edges < 0)[1] - np.nonzero(edges > 0)[1]
    return float(np.median(widths)) if widths.size else None


def _unruled_body(mask: np.ndarray, text: str):
    """Recognize a disconnected cell border around a complete horizontal word."""
    if len(text) < 2 or not text.isascii() or not all(c.isalnum() or c in "-./" for c in text):
        return None
    # Require a horizontal rule spanning the two edges near the top or bottom.
    band = max(1, mask.shape[0] // 10)
    border_rows = np.r_[mask[:band].all(axis=1), mask[-band:].all(axis=1)]
    # A tight OCR crop can cut off both horizontal rules, leaving the two
    # sides of a rounded frame entering and leaving the crop.
    margin = max(1, mask.shape[0] // 4)
    sides = all(region[0].any() and region[-1].any() for region in (mask[:, :margin], mask[:, -margin:]))
    if not border_rows.any() and not sides:
        return None
    _, labels, boxes, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    edges = np.r_[labels[:band, 0], labels[-band:, 0]]
    border = set(edges[border_rows])
    if sides:
        tall = [(i, x, x+w) for i, (x, y, w, h, _) in enumerate(boxes[1:], 1)
                if y == 0 and h == mask.shape[0] and w <= margin]
        left = [i for i, _, right in tall if right <= margin]
        right = [i for i, left, _ in tall if left >= mask.shape[1]-margin]
        if left and right:
            border.update(left + right)
    if not border:
        return None
    remainder = mask & ~np.isin(labels, list(border))
    ys, xs = np.nonzero(remainder)
    if not len(xs):
        return None
    # A touching letter, stray rule or diacritic must not authorize trimming.
    runs = np.flatnonzero(np.diff(np.pad(remainder.any(axis=0), 1))).reshape(-1, 2)
    interior = slice(ys.min(), ys.max()+1), slice(xs.min(), xs.max()+1)
    if len(runs) == len(text) and np.array_equal(mask[interior], remainder[interior]):
        return interior
    return None


@dataclass
class Glyph:
    char: str
    height: float
    bottom: float
    color: np.ndarray
    stroke: float


@dataclass
class Ink:
    text: str
    box: pdf.Rect
    height: float
    bottom: float
    stroke: float
    color: np.ndarray
    bodies: list[Glyph]
    normal: tuple[float, float]
    baseline: float
    start: float
    end: float
    face: str
    em: float
    hscale: float
    upright: float | None
    silhouette: np.ndarray | None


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
        self.alpha = None
        if self.background is not None and np.ptp(self.background, axis=(0, 1)).max() > 16:
            ops = [op for op, _ in page.get_bboxlog()]
            first_text = next((i for i, op in enumerate(ops) if op.endswith("text")), len(ops))
            images_under_text = (first_text > 0 and all(op == "fill-image" for op in ops[:first_text])
                                 and all(op.endswith("text") for op in ops[first_text:]))
            # Black text over black marks on a scan has zero difference from
            # the backdrop. Only remove images painted below all native text.
            if images_under_text:
                self.alpha = self._text_alpha(page, clip)
        self.glyphs = []
        self.native = background is not None
        trace = page.get_texttrace() if self.native else []
        self.origins = [(pdf.Rect(c[3]), pdf.Point(c[2])*self.rotation, s["font"], s["size"]) for s in trace
                        if s["type"] in (0, 1) for c in s["chars"] if c[0] > 32]
        self.directions = [(pdf.Rect(s["bbox"]), s["dir"]) for s in trace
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

    def _text_alpha(self, page, clip):
        with pdf.open() as single:
            single.insert_pdf(page.parent, from_page=page.number, to_page=page.number)
            plate = single[0]
            for xref in {f[0] for f in plate.get_images(full=True)}:
                # Retain the original text operators, stroke widths and clips.
                single.update_object(xref, "<</Type/XObject/Subtype/Form/BBox[0 0 1 1]/Resources<<>>>>")
                single.update_stream(xref, b"")
            if all(op.endswith("text") for op, _ in plate.get_bboxlog()):
                pix = plate.get_pixmap(clip=clip, matrix=pdf.Matrix(self.zoom, self.zoom),
                                       colorspace=pdf.csGRAY, alpha=True)
                return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 2)[:, :, 1]
        return None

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

    def _measure_vertical_column(self, box, text, displayed, rows, cols, rgb, contrast, mask, *, force_vertical):
        """Measure per-glyph cells across an upright vertical column (G3)."""
        letters = "".join(text.split())
        if force_vertical:
            iso = isolate_vertical_column(mask)
            if iso is None or (len(letters) >= 2 and iso[2].shape[0] < 1.25 * iso[2].shape[1]):
                raise ValueError("vertical column output is not vertically stacked")
            row_slice, col_slice, col_mask = iso
            cells = segment_vertical_cells(col_mask, expected_n=len(letters) if len(letters) >= 2 else None)
            if not cells or (len(letters) >= 2 and len(cells) < 2):
                raise ValueError("cannot segment vertical output glyph cells")
        else:
            vcol = detect_vertical_column(mask)
            if vcol is None:
                return None
            row_slice, col_slice, col_mask, cells = vcol["rows"], vcol["cols"], vcol["col_mask"], vcol["cells"]

        cell_heights, cell_cxs, cell_strokes, cell_colors = [], [], [], []
        bodies = []
        for t, b in cells:
            yr = slice(row_slice.start + t, row_slice.start + b)
            xr = col_slice
            strength = contrast[yr, xr]
            ink = strength[strength > 8]
            if not ink.size:
                raise ValueError("vertical glyph cell contains no visible ink")
            peak = np.percentile(ink, 95)
            local = strength >= max(10, .5 * peak)
            core = strength >= max(10, .94 * peak)
            if not local.any() or not core.any():
                raise ValueError("vertical glyph cell contains no visible ink")
            cys, cxs = np.nonzero(local)
            ch = (np.ptp(cys) + 1) / self.zoom
            ccx = (self.origin.x + cols.start + xr.start + (cxs.min() + cxs.max() + 1) / 2.0) / self.zoom
            cstroke = _stem(local) / self.zoom
            ccol = np.median(rgb[yr, xr][core], axis=0)
            cell_heights.append(ch)
            cell_cxs.append(ccx)
            cell_strokes.append(cstroke)
            cell_colors.append(ccol)
            # Scan vertical columns use OCR text labels that may not match source
            # glyphs 1-to-1; keep anonymous cell bodies for cell-count stats and
            # per-cell colour checks rather than guessing character identity.
            bodies.append(Glyph("", ch, ccx, ccol, cstroke))
        height = float(np.median(cell_heights))
        center_x = float(np.median(cell_cxs))
        stroke = float(np.median(cell_strokes))
        color = np.median(cell_colors, axis=0)
        return Ink(text, box, height, center_x, stroke, color, bodies, (1., 0.),
                   center_x, displayed.y0, displayed.y1, "", 1., 1., None, None)

    def measure(self, box, text, *, ruled_reference=False, vertical_column=False):
        word_box = box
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
        alpha = None
        if self.alpha is not None:
            region = self.region(box)
            if np.ptp(self.background[region], axis=(0, 1)).max() > 16:
                alpha = self.alpha[region]
                mask = alpha >= max(10, .5*alpha.max())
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
        displayed = box*self.rotation
        if not self.native and not ruled_reference and (vertical_column or displayed.height > 1.5*displayed.width):
            vertical_ink = self._measure_vertical_column(
                box, text, displayed, rows, cols, rgb, contrast, mask, force_vertical=vertical_column
            )
            if vertical_ink is not None:
                return vertical_ink
        if (ruled_reference and text.isascii() and text.isalnum() and text.upper() == text and len(text) > 1
                and displayed.height > 1.5*displayed.width):
            # Sideways numerals have distinct bodies along y. Measure their
            # cap height across x before centering horizontal text at the click.
            bands = np.flatnonzero(np.diff(np.pad(mask.sum(axis=1) > .12*mask.shape[1], 1))).reshape(-1, 2)
            bands = [(t,b) for t,b in bands if mask[t:b].sum() >= .015*mask.size]
            if len(bands) == len(text):
                letters = np.zeros_like(mask)
                for top, end in bands:
                    _, cc, stats, _ = cv2.connectedComponentsWithStats(mask[top:end].astype(np.uint8))
                    letters[top:end] = cc == (1+stats[1:,4].argmax())
                widths = [np.ptp(np.nonzero(letters[t:b])[1])+1 for t,b in bands]
                if min(widths) >= .48*mask.shape[1]:
                    h = float(np.median(widths))/self.zoom
                    base = (displayed.y0+displayed.y1+h)/2
                    return Ink(text, box, h, base, _stem(letters)/self.zoom, color, [], (0., 1.),
                               base, displayed.x0, displayed.x1, "", 1., 1., None, None)
        if ruled_reference:
            # On a boxed label the two horizontal rules can dominate the rim.
            # Accept the interior paper estimate only with a distinct border
            # and a complete run of physically separated source glyphs.
            paper = np.median(rgb.reshape(-1, 3), axis=0)
            strength = np.abs(rgb-paper).max(axis=2)
            ink = strength[strength > 8]
            printed = strength >= max(10, .5*np.percentile(ink, 95)) if ink.size else mask
            interior = _unruled_body(printed, text)
            if interior is not None:
                contrast = np.zeros_like(contrast)
                contrast[interior] = strength[interior]
                peak = np.percentile(contrast[contrast > 8], 95)
                mask = contrast >= max(10, .5*peak)
                color = np.median(rgb[contrast >= max(10, .94*peak)], axis=0)
        # Physical gutters can isolate letters even when the scan has no text
        # objects. Map them only if the ordered run count agrees with the word.
        # Native glyph extents also isolate touching letters and kerning.
        segments = []
        faint = contrast > max(8, .04*contrast.max())
        bounds = np.flatnonzero(np.diff(np.pad(faint.any(axis=0), 1))).reshape(-1, 2)
        letters = ''.join(text.split())
        if len(bounds) == len(letters) and any(contrast[:, l:r].max() < 10 for l, r in bounds):
            # A paper fleck below the measurement floor can look like an I
            # while an equally faint bridge joins the actual I to its neighbour.
            # Use the word's measured ink cores to locate the physical bodies.
            bounds = np.flatnonzero(np.diff(np.pad(mask.any(axis=0), 1))).reshape(-1, 2)
            if len(bounds) != len(letters):
                raise ValueError("glyph bounds contain no visible ink")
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
        uprights = []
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
            if alpha is not None:
                shape = alpha[yr, xr]
                local = shape >= max(10, .5*shape.max())
            if not local.any() or not core.any():
                raise ValueError("glyph bounds contain no visible ink")
            h, base = extent(local, cols.start+xr.start, rows.start+yr.start)
            if c in "14BDEFHIKLMNPRTbdhiklmnpr":
                width = _vertical_stem(local)
                if width is not None:
                    uprights.append(width/self.zoom)
            bodies.append(Glyph(c, h, base, np.median(rgb[yr, xr][core], axis=0), _stem(local)/self.zoom))
        height, bottom = extent(mask, cols.start, rows.start)
        chars = [(r, o, f, z) for r, o, f, z in self.origins if (r.tl+r.br)/2 in word_box]
        origins = [nx*o.x + ny*o.y for _, o, _, _ in chars]
        face = Counter(c[2] for c in chars).most_common(1)[0][0] if chars else ""
        # The standard-face model paints a horizontal displayed line. A stored
        # vertical glyph on a /Rotate 90 page has its em across the raw x axis.
        em_boxes = [r*self.rotation if abs(ny) > .999 else r for r, _, f, _ in chars if f == face]
        vertical = float(np.median([r.height for r in em_boxes])) if face else 1.
        size = float(np.median([z for _, _, f, z in chars if f == face])) if face else 1.
        corners = [pt*self.rotation for pt in (word_box.tl, word_box.tr, word_box.bl, word_box.br)]
        inline = [direction[0]*pt.x + direction[1]*pt.y for pt in corners]
        shape = None
        if ruled_reference and text.isascii() and 3 <= len(text) <= 32:
            ys, xs = np.nonzero(mask)
            shape = mask[ys.min():ys.max()+1, xs.min():xs.max()+1].astype(np.uint8)
        return Ink(text, box, height, bottom, _stem(mask)/self.zoom, color, bodies, (nx, ny),
                   float(np.median(origins)) if origins else bottom, min(inline), max(inline),
                   face, vertical, size/max(vertical, .001), float(np.median(uprights)) if uprights else None, shape)


def _height_class(char: str) -> str:
    """Only pool glyphs sharing a vertical metric and baseline in Latin type."""
    if char in "ABCDEFGHIJKLMNOPRSTUVWXYZ0123456789":
        return "cap"
    if char in "acemnorsuvwxz":
        return "x-height"
    if char in "bdhkl":
        return "ascender"
    if char in "gpqy":
        return "descender"
    # t can have a short ascender. Dotted i/j, Q and f have their own extents.
    return char


def _glyph_peers(refs: list[Ink], letter: str) -> list[tuple[Ink, Glyph]]:
    """Prefer identical glyphs, then matching numeral or letter body metrics."""
    pool = [(ref, g) for ref in refs for g in ref.bodies]
    exact = [(ref, g) for ref, g in pool if g.char == letter]
    if exact:
        return exact
    matched = [(ref, g) for ref, g in pool if _height_class(g.char) == _height_class(letter)]
    return [(ref, g) for ref, g in matched if g.char.isdigit() == letter.isdigit()] or matched


def _kind(text):
    if any('가' <= c <= '힣' or '\u4e00' <= c <= '\u9fff' for c in text):
        return 'hangul'
    desc = any(c in 'gjpqy' for c in text)
    tall = any(c.isupper() or c.isdigit() or c in 'bdfhkl' for c in text)
    if desc and tall:
        return 'cap_descenders'
    if desc:
        return 'descenders'
    if tall:
        return 'cap'
    return 'lower'


def _median(samples, attr):
    return np.median([getattr(s, attr) for s in samples], axis=0)


@lru_cache(maxsize=512)
def _body_sample(path, value, em):
    if not path:
        raise ValueError("missing source font profile")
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


def _weight_class(text: str) -> str:
    if not text.isascii():
        return _kind(text)
    letters = [c for c in text if c.isalnum()]
    if letters and all(c.isdigit() for c in letters):
        return "numerals"
    if text.isupper():
        return "capitals"
    if text.islower():
        return "lowercase"
    return "mixed"


def _blank_stroke(painted: Ink, refs: list[Ink], profile: str, em: int) -> tuple[float, str, float | None]:
    """Compare whole-word weight, preserving an independent common-stem check."""
    exact = [s for s in refs if s.text == painted.text]
    peers = exact or [s for s in refs if _weight_class(s.text) == _weight_class(painted.text)]
    if peers:
        return painted.stroke/float(_median(peers, "stroke")), "same-class ridges", None

    # Transfer the shape-dependent ridge statistic using the same fixed source
    # profile used for cross-script proportions. Never select a profile or a
    # reference word by its agreement with the download.
    weights = [s.stroke * _body_proportions(profile, s.text, painted.text, em)[2] for s in refs]
    ratio = painted.stroke/float(np.median(weights))
    stem = None
    if painted.upright and all(s.upright and abs(s.upright/s.stroke-1) <= .20 for s in refs):
        # In a high-contrast face the hairline and main-stem widths differ by
        # design. Compare uprights across classes only for uniform-weight ink.
        stem = painted.upright/float(_median(refs, "upright"))
    return ratio, "profile-adjusted ridges", stem


@lru_cache(maxsize=256)
def _standard_word(face, em, hscale, text, zoom):
    """Paint the replacement in the source Base 14 face at its original em."""
    width = max(4., pdf.get_text_length(text, fontname=face, fontsize=em)*hscale + 2*em)
    with pdf.open() as doc, ExitStack() as stack:
        pg = doc.new_page(width=width, height=4*em)
        origin = pdf.Point(em, 2*em)
        pg.insert_text(origin, text, fontname=face, fontsize=em,
                       morph=(origin, pdf.Matrix(hscale, 1)))
        plate = _Render(pg, _knockout(pg, stack), pg.rect, zoom)
        return plate.measure(pg.rect, text)


@lru_cache(maxsize=32)
def _standard_shape(face: str, text: str, em: int) -> np.ndarray:
    """Render a source-word template at the specified pixels per em."""
    with pdf.open() as doc:
        width = pdf.get_text_length(text, fontname=face, fontsize=em)
        pg = doc.new_page(width=width+2*em, height=3*em)
        pg.insert_text((em, 2*em), text, fontname=face, fontsize=em)
        pix = pg.get_pixmap(colorspace=pdf.csGRAY)
        mask = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width) < 128
        ys, xs = np.nonzero(mask)
        return mask[ys.min():ys.max()+1, xs.min():xs.max()+1].astype(np.uint8)


def _shape_iou(ink: np.ndarray, model: np.ndarray) -> float:
    """Register separated glyphs horizontally and compare their complete silhouettes."""
    def runs(mask):
        return np.flatnonzero(np.diff(np.pad(mask.any(axis=0), 1))).reshape(-1, 2)
    src_runs, model_runs = runs(ink), runs(model)
    if len(src_runs) != len(model_runs):
        src_runs, model_runs = [(0, ink.shape[1])], [(0, model.shape[1])]
    overlap = union = width_error = 0
    for (l, r), (a, b) in zip(src_runs, model_runs):
        width_error += abs((r-l) - (b-a)*ink.shape[1]/model.shape[1])
        sample = cv2.resize(model[:, a:b].astype(np.float32), (r-l, ink.shape[0]),
                            interpolation=cv2.INTER_AREA) >= .5
        overlap += np.count_nonzero(sample & ink[:, l:r])
        union += np.count_nonzero(sample | ink[:, l:r])
    return overlap/union if width_error <= .10*ink.shape[1] else 0.


def _scan_face(source: Ink, page: pdf.Page) -> tuple[str, float, float, float] | None:
    """Identify a standard face using only a distinctive word and its source image grid."""
    ink = source.silhouette
    if ink is None or len({c for c in source.text if c.isalnum()}) < 3:
        return None
    image = next((p for p in reversed(placements(page)) if p.axis_aligned and p.bbox.contains(source.box)), None)
    if image is None or not all(image.dpi) or abs(image.dpi[0]/image.dpi[1]-1) > .02:
        return None
    scale = image.dpi[1]/72
    h = round(source.height*scale)
    if not 8 <= h <= 160:
        return None
    w = max(1, round(ink.shape[1]*h/ink.shape[0]))
    ink = cv2.resize(ink.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) >= .5
    scores = []
    for face in ("Helvetica", "Helvetica-Bold", "Times-Roman", "Times-Bold", "Courier", "Courier-Bold"):
        reference = _standard_shape(face, source.text, 128)
        ppem = round(h*128/reference.shape[0])
        fits = []
        # Raster hinting rounds both the top and bottom at the native resolution.
        for pixels in range(max(1, ppem-2), ppem+3):
            model = _standard_shape(face, source.text, pixels)
            hscale = (w/h) / (model.shape[1]/model.shape[0])
            if abs(model.shape[0]-h) <= 1 and abs(hscale-1) <= .10:
                fits.append((_shape_iou(ink, model), face, pixels/scale, hscale))
        if fits:
            scores.append(max(fits))
    scores.sort(reverse=True)
    if not scores or scores[0][0] < .90 or len(scores) > 1 and scores[0][0]-scores[1][0] < .05:
        return None
    score, face, em, hscale = scores[0]
    return face, em, hscale, score


def _scan_model_word(source: Ink, match: tuple, text: str, zoom: float) -> Ink:
    """Transfer metrics within the identified face, anchored to the actual source ink."""
    face, em, hscale, _ = match
    original = _standard_word(face, em, hscale, source.text, zoom)
    ideal = _standard_word(face, em, hscale, text, zoom)
    scale = source.height/original.height
    weight = source.stroke/original.stroke
    def bottom(y):
        return source.bottom + (y-original.bottom)*scale
    bodies = [replace(g, height=g.height*scale, bottom=bottom(g.bottom), color=source.color,
                      stroke=g.stroke*weight) for g in ideal.bodies]
    return replace(ideal, height=ideal.height*scale, stroke=ideal.stroke*weight, bottom=bottom(ideal.bottom),
                   color=source.color, bodies=bodies)


def _line_grid(words):
    rows = []
    for word in sorted(words, key=lambda w: w.baseline):
        if not rows or word.baseline - rows[-1][0].baseline > .45 * rows[-1][0].height:
            rows.append([])
        rows[-1].append(word)
    return rows


def _hangul_envelope(samples, source, text):
    """Measure syllable tops and bottoms from the original row style."""
    letters = [c for c in text if "가" <= c <= "힣"]
    if not letters or any(c not in letters and c != "." for c in text):
        return None
    def same_face(face):
        return face == source.face or face.startswith("Type3 (") and source.face.startswith("Type3 (")

    peers = [s for s in samples if same_face(s.face) and abs(s.em-source.em) < .02
             and delta_e2000(s.color, source.color) < 1.]
    bodies = [(g.char, g.height, g.bottom-s.baseline) for s in peers for g in s.bodies if "가" <= g.char <= "힣"]
    if not bodies:
        return None
    tops, bottoms = [], []
    for c in letters:
        shape = [v for v in bodies if v[0] == c]
        if not shape:
            # Blocks with and without a final consonant have different extents.
            final = (ord(c)-0xac00) % 28 != 0
            shape = [v for v in bodies if ((ord(v[0])-0xac00) % 28 != 0) == final] or bodies
        tops.append(float(np.median([b-h for _, h, b in shape])))
        bottoms.append(float(np.median([b for _, h, b in shape])))
    return max(bottoms)-min(tops), max(bottoms)


def _paragraph_reference(source, painted, shift, leading, stats, errors):
    """Pair lines by ordinal, extending only the original paragraph's grid."""
    rows, output = _line_grid(source), _line_grid(painted)
    bases = [float(_median(row, "baseline")) for row in rows]
    step = leading or (float(np.median(np.diff(bases))) if len(rows) > 1 else None)
    lefts = [min(w.start for w in row) for row in rows]
    rights = [max(w.end for w in row) for row in rows]
    centers = [(x+y)/2 for x, y in zip(lefts, rights)]
    tolerance = .08 * float(_median(source, "height"))
    align = "left"
    if len(rows) > 1 and np.ptp(lefts) > tolerance:
        if np.ptp(rights) <= tolerance:
            align = "right"
        elif np.ptp(centers) <= tolerance:
            align = "center"
    mapping = {}
    stats["line_grid"] = []
    for index, row in enumerate(output):
        ref = min(index, len(rows)-1)
        if index > ref and step is None:
            raise ValueError("no source leading for additional paragraph line")
        expected = bases[ref] + shift + (index-ref)*(step or 0.)
        actual = float(_median(row, "baseline"))
        ink_height = float(_median(rows[ref], "height"))
        left, right = min(w.start for w in row), max(w.end for w in row)
        offset = {"left": left-lefts[ref], "right": right-rights[ref],
                  "center": (left+right)/2-centers[ref]}[align]
        stats["line_grid"].append(dict(expected_pt=round(expected, 4), actual_pt=round(actual, 4),
                                       alignment=align, edge_offset_pt=round(offset, 4)))
        # A replacement face can require a different text origin to put its
        # painted baseline on the grid. The word and glyph checks below use
        # this ordinal's expected baseline, even when an entire row is shifted.
        if abs(offset) > .08*ink_height and "paragraph alignment" not in errors:
            errors.append("paragraph alignment")
        for w in row:
            mapping[id(w)] = rows[ref], expected, bases[ref]
    return mapping


def compare_fidelity(before: pdf.Page, after: pdf.Page, source_box, output_words, *, scan=False, original_text="",
                     blank_at=None, shift_y=0., leading=None, paragraph=False, scan_edit=None, stencil=None, reference_words=None) -> tuple[dict, list[str]]:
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
        # The blank selector finds horizontal print on the displayed page.
        # Keep neighboring reference bodies on that same displayed line.
        rotated = blank_at is not None and before.rotation != 0
        row = src * before.rotation_matrix if rotated else src
        nearby_words = []
        for w in before.get_text("words") if reference_words is None else reference_words:
            r = pdf.Rect(w[:4])
            box = r * before.rotation_matrix if rotated else r
            gap = min(abs(box.x0-row.x1), abs(row.x0-box.x1))
            if (not r.intersects(src) and abs(box.y1-row.y1) < .2*row.height
                    and .8*row.height <= box.height <= 1.2*row.height and gap < 3*row.height):
                nearby_words.append((gap, r, w[4]))
        near = [(r, t) for _, r, t in sorted(nearby_words, key=lambda candidate: candidate[0])[:2]]
        clip = src
        for box, _ in outputs+near:
            clip = clip | box
        layered = scan and any(im[1] for im in before.get_images())
        halo = (src * before.rotation_matrix).height if layered else 1
        clip = (clip * before.rotation_matrix + (-1,-halo,1,halo)) & before.rect
        zoom = min(12., math.sqrt(6_000_000/max(1., abs(clip))))
        with ExitStack() as stack:
            old, new = [_Render(p, None if scan else _knockout(p, stack), clip, zoom) for p in (before, after)]
            numbered_label = False
            if scan and scan_edit and len(words) == 1:
                reference = _barcode_reference(old, src, original_text)
                if reference:
                    numbered_label = True
                    src, bars = reference
                    words = [(*src, original_text)]
                    stats["printed_number_rect"] = list(src)
                    changed = int(np.any(old.rgb[bars] != new.rgb[bars], axis=2).sum())
                    stats["barcode_changed_px"] = changed
                    if changed:
                        errors.append("barcode bars changed")
            mrc = _mrc_paper(before, src, clip, old) if layered else None
            if mrc is not None and len(words) == 1:
                box, adjacent = _separate_scan_row(pdf.Rect(words[0][:4]), old, mrc[0])
                if adjacent:
                    src = box
                    words = [(*src, words[0][4])]
                    stats["source_row_rect"] = list(box)
                    changed = sum(int(np.any(old.rgb[r] != new.rgb[r], axis=2).sum()) for r in adjacent)
                    stats["neighbor_changed_px"] = changed
                    if changed:
                        errors.append("neighboring scan row changed")
            ruled = scan and blank_at is not None
            samples = [old.measure(pdf.Rect(w[:4]), w[4], ruled_reference=ruled) for w in words]
            vertical_column = bool(scan and blank_at is None and not paragraph
                                   and len(samples) == 1 and samples[0].normal == (1., 0.))
            neighbors = [] if vertical_column else [old.measure(r, text, ruled_reference=ruled) for r, text in near]
            painted = [new.measure(r, text, vertical_column=vertical_column) for r, text in outputs]
            if vertical_column:
                stats["vertical_column"] = dict(
                    source_cell_height_pt=round(float(samples[0].height), 4),
                    output_cell_height_pt=round(float(painted[0].height), 4),
                    source_cells=len(samples[0].bodies) or None,
                    output_cells=len(painted[0].bodies) or None,
                )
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
            exact_profile = not scan and name in (
                "NanumMyeongjo", "NanumGothic", "NanumMyeongjoRegular", "NanumGothicRegular")
            em = round(zoom*spans[0]["size"]) if spans else 128
            standard_faces = {f[3] for f in before.get_fonts(full=True) if f[2] == "Type1"
                              and f[3] in pdf.Base14_fontnames and (not f[0] or not before.parent.extract_font(f[0])[-1])}
            standard_faces.difference_update(s["font"] for s in spans if s["type"] == 1)
            grid = _paragraph_reference(samples, painted, shift_y, leading, stats, errors) if paragraph else {}
            model = _scan_face(samples[0], before) if ruled and len(samples) == 1 else None
            if model:
                stats["source_face_match"] = {"face": model[0], "source_word_iou": round(model[3], 4)}
            for p in painted:
                direct = []
                if paragraph:
                    refs, expected, row_base = grid[id(p)]
                    refs = [s for s in refs if any(c.isalnum() for c in s.text)] or refs
                comparable = ([s for s in refs if s.text == p.text]
                              or [s for s in refs if _kind(s.text) == _kind(p.text)] or refs)
                height = float(_median(comparable, 'height'))
                stroke = float(_median(comparable, 'stroke'))
                source_base = min((s.bottom + (0. if vertical_column else shift_y) for s in comparable),
                                  key=lambda b: abs(b-p.bottom))
                step = leading or (float(np.median(leads)) if len(leads) else None)
                if paragraph:
                    source_base = expected + float(_median(comparable, 'bottom')) - row_base
                elif step and abs(p.bottom-source_base) > .5*step:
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
                    if paragraph:
                        source_base = expected + comparable[0].bottom - row_base
                    source_base += base * height
                    height *= h
                    stroke *= width
                stem_ratio = None
                stroke_metric = "word ridges"
                if paragraph or blank_at is not None:
                    faces = Counter()
                    for ref in refs:
                        faces[ref.face] += sum(c.isalpha() for c in ref.text)
                    family = max(faces, key=faces.get)
                    source = (max((s for s in refs if s.face == family), key=lambda s: sum(c.isalpha() for c in s.text))
                              if paragraph else samples[0])
                    if blank_at is not None:
                        translation = nx*(blank_at[0]-center.x) + ny*(blank_at[1]-center.y)
                        row_base = source.baseline
                        expected = row_base + translation
                    if (source.face in standard_faces and abs(p.normal[1]) > .999 and p.text.isascii()
                            and source.face not in ("Symbol", "ZapfDingbats")):
                        ideal = _standard_word(source.face, source.em, source.hscale, p.text, zoom)
                        height, stroke = ideal.height, ideal.stroke
                        source_base = expected + ideal.bottom - ideal.baseline
                        comparable = [replace(ideal, color=source.color, bodies=[
                            replace(g, bottom=g.bottom + row_base - ideal.baseline, color=source.color) for g in ideal.bodies])]
                        stroke_metric = "source face"
                    elif model and p.text.isascii() and p.text.isalnum():
                        direct = comparable
                        ideal = _scan_model_word(source, model, p.text, zoom)
                        height, stroke = ideal.height, ideal.stroke
                        source_base = ideal.bottom + translation
                        comparable = [ideal]
                        stroke_metric = "source face"
                    elif paragraph:
                        if envelope := _hangul_envelope(samples, source, p.text):
                            height, bottom = envelope
                            source_base = expected + bottom
                    elif p.text.isascii() and p.text.isalnum():
                        groups = [_glyph_peers(comparable, c) for c in p.text]
                        if all(groups):
                            # Measure the envelope of this spelling. For instance a short
                            # t need not reach the height of the l in a reference word.
                            top = min(float(np.median([g.bottom-g.height for _, g in group])) for group in groups)
                            bottom = max(float(np.median([g.bottom for _, g in group])) for group in groups)
                            height, source_base = bottom-top, bottom+translation
                stroke_ratio = p.stroke/stroke
                if (blank_at is not None and stroke_metric != "source face" and p.text.isascii()
                        and p.text.isalnum() and all(s.text and s.text.isascii() for s in comparable)
                        and not exact_profile):
                    stroke_ratio, stroke_metric, stem_ratio = _blank_stroke(p, comparable, profile, max(16, em))
                metrics = dict(height_ratio=p.height/height, stroke_ratio=stroke_ratio,
                               delta_e2000=delta_e2000(p.color, _median(comparable, 'color')),
                               baseline_offset=(p.bottom-source_base)/height)
                stats['words'].append({k: round(float(v), 4) for k, v in metrics.items()})
                if blank_at is not None:
                    if stem_ratio is not None:
                        stats['words'][-1]['vertical_stem_ratio'] = round(stem_ratio, 4)
                    stats['words'][-1].update(stroke_metric=stroke_metric,
                                              source_height_pt=round(height, 4), saved_height_pt=round(p.height, 4))
                for label, failed in [('ink height', abs(metrics['height_ratio']-1) > (.08 if scan else .05)),
                                      ('stroke width', abs(metrics['stroke_ratio']-1) > .20
                                       or stem_ratio is not None and abs(stem_ratio-1) > .20),
                                      ('ink colour', metrics['delta_e2000'] >= 12),
                                      ('baseline', abs(metrics['baseline_offset']) > .08)]:
                    if failed and label not in errors:
                        errors.append(label)
                for glyph in p.bodies:
                    letter, body, bottom, color = glyph.char, glyph.height, glyph.bottom, glyph.color
                    # A single short or discoloured letter can disappear in a
                    # word-wide median. Compare the same character when its
                    # source silhouette can be identified without guessing.
                    peers = [(ref, g) for ref in direct for g in ref.bodies if letter and g.char == letter]
                    peers = peers or (_glyph_peers(comparable, letter) if letter else [])
                    if not peers:
                        if delta_e2000(color, _median(comparable, 'color')) >= 12 and 'ink colour' not in errors:
                            errors.append('ink colour')
                        if vertical_column and abs((bottom - source_base) / height) > .25 and 'baseline' not in errors:
                            errors.append('baseline')
                        continue
                    h = float(np.median([g.height for _, g in peers]))
                    offset = np.median([g.bottom-ref.bottom for ref, g in peers])
                    body_ratio = body/h
                    de = delta_e2000(color, np.median([g.color for _, g in peers], axis=0))
                    if paragraph or blank_at is not None:
                        glyph_base = expected + float(np.median([g.bottom-row_base for _, g in peers]))
                    else:
                        glyph_base = source_base + offset
                    baseline = (bottom-glyph_base)/height
                    checks = [('ink height', abs(body_ratio-1) > (.08 if scan else .05)),
                              ('ink colour', de >= 12), ('baseline', abs(baseline) > .08)]
                    stroke_ratio = None
                    observed = not model or any(g.char == letter for s in direct for g in s.bodies)
                    if blank_at is not None and observed and all(g.char == letter for _, g in peers):
                        stroke_ratio = glyph.stroke / float(np.median([g.stroke for _, g in peers]))
                        checks.append(("stroke width", abs(stroke_ratio-1) > .20))
                    for label, failed in checks:
                        if failed and label not in errors:
                            errors.append(label)
                    if any(failed for _, failed in checks):
                        stats.setdefault('glyph_failures', []).append(dict(letter=letter,
                            source_letters=[g.char for _, g in peers],
                            stroke_ratio=round(stroke_ratio, 4) if stroke_ratio is not None else None,
                            source_height_pt=round(h, 4), saved_height_pt=round(float(body), 4),
                            height_ratio=round(float(body_ratio), 4), delta_e2000=round(de, 4),
                            baseline_offset=round(float(baseline), 4)))
            residual = 0
            support = None
            if scan_edit is not None:
                selected = pdf.Rect(scan_edit["rect"]) * before.derotation_matrix
                stencil = paint_stencil(before, selected, scan_edit["value"], scan_edit.get("layer_rect"),
                                        original_text=original_text, spelling=(scan_edit.get("line_style") or {}).get("text"),
                                        rgb=lambda page: _rgb(page, clip, zoom))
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
                        if mrc is not None:
                            # The PDF supplies the foreground support and the actual
                            # paper at each pixel. Some backdrops also contain a
                            # ghost of the type. Check paper interpolated from just
                            # outside its strokes as well as the pristine backdrop.
                            mask, paper = mrc
                            paper = paper[region]
                            mask = mask[region]
                            source_ink &= mask
                            local = _mrc_residue(src_rgb, paint, mask, paper, threshold)
                            surviving = np.minimum(surviving, local)
                            stats["source_ink_mask"] = "PDF bilevel foreground"
                            # A smear can also land entirely between old strokes.
                            # Compare new paint there directly with the SAME
                            # source paper pixel. Stationary grain cancels.
                            _, color = old.mask(box)
                            added = _ink_projection(color, paint, src_rgb)
                            solid = np.linalg.norm(color-src_rgb, axis=2)
                            off_stroke = ~mask & ~support[region]
                            extra = int((off_stroke & (added > threshold) & (added >= .5*solid)).sum())
                            stats["unexpected_ink_px"] = stats.get("unexpected_ink_px", 0) + extra
                            if extra and "unexpected ink on paper" not in errors:
                                errors.append("unexpected ink on paper")
                        residue = source_ink & ~support[region] & (surviving > threshold)
                        if numbered_label and residue.any() and len(outputs) == 1:
                            # A scan's colour gradient can trip the rim-distance test
                            # on the unchanged paper above and below the printed row.
                            gray = cv2.cvtColor(src_rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY)
                            _, dark = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
                            lines = np.flatnonzero(dark.any(axis=1))
                            if lines.size:
                                untouched = np.all(src_rgb == new.rgb[region], axis=(1, 2))
                                untouched[lines[0]:lines[-1]+1] = False
                                outlines, text = outputs[0]
                                if untouched.any() and _read_crop(after, outlines*after.rotation_matrix) == [text]:
                                    residue[untouched] = False
                                    stats["unchanged_paper_rows"] = int(untouched.sum())
                        residual += int(residue.sum())
                    elif scan:
                        raise ValueError("missing independent scan glyph stencil")
                    else:
                        residual = residual_pixels(before, after, words, outputs, clip, zoom)
                        stats["mask_source"] = "isolated native glyph paint"
                        break
            if (scan_edit and stencil is not None and len(outputs) == 1 and
                    _lost_neighbor(before, after, pdf.Rect(source_box), selected, original_text, outputs[0][1], stencil)):
                errors.append("neighboring glyph outside the source word was lost")
            if (residual and scan_edit and stencil is not None and len(outputs) == 1
                    and _exact_cell_substitution(before, after, selected, original_text, outputs[0][1], stencil)):
                # Every sample outside the substituted character, including
                # the surviving letters and all paper marks, is identical.
                stats["exact_cell_substitution"] = True
                residual = 0
            if (scan_edit and stencil is not None and len(outputs) == 1 and
                    _exact_prefix(before, after, selected, original_text, outputs[0][1], outputs[0][0], stencil)):
                stats["exact_prefix"] = True
                residual = 0
            stats['residual_old_px'] = residual
            if residual:
                errors.append('residual old ink')
    except (ValueError, RuntimeError, ArithmeticError, OSError, IndexError) as exc:
        errors.append(f'cannot measure ink ({exc})')
    return stats, ['fidelity: ' + e for e in errors]
