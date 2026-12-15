"""Compose applicant operations on one copy of the distributed PDF."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import groupby
import math
import os
import re
from pathlib import Path
import tempfile
import threading
import zlib

import numpy as np
import pymupdf
from PIL import Image

from . import clone_edit, fill, fonts, provenance, inspector, native_edit, overlay, reflow, policy, stamp, verify, pdfsec, scancheck, scan_face, scanstyle, scan_writer
from .fields import Field
from .geometry import PixelRect, placements
from .scan_types import Failure, REFUSAL_CODES, ScanRefusal


def _has_legacy_tz_texttrace_bug() -> bool:
    """True on MuPDF < 1.28 where get_texttrace() scales vertical char boxes by Tz."""
    try:
        parts = tuple(int(p) for p in str(pymupdf.version[1]).split(".")[:2])
        return len(parts) >= 2 and parts < (1, 28)
    except (AttributeError, IndexError, TypeError, ValueError):
        return False


_MUPDF_LEGACY_TZ_BBOX = _has_legacy_tz_texttrace_bug()
_TEXTTRACE_LOCK = threading.RLock()
_TEXTTRACE_TARGETS: dict[tuple[int, int], int] = {}
_TEXTTRACE_ORIG = None


def _fix_tz_texttrace_spans(
    spans: list[dict],
    rawdict: dict,
    derot: pymupdf.Matrix | None = None,
    *, native: bool = False,
) -> list[dict]:
    """Undo MuPDF < 1.28's Tz vertical inflation on the requested texttrace spans.

    In MuPDF 1.27, ``get_texttrace()`` sets ``span['size']`` to ``s_y * (Tz / 100)``
    and scales char height by that value, while ``get_text('rawdict')`` reports
    ``sqrt(s_x * s_y)``. Therefore ``s_y / s_x = (raw_size / trace_size) ** 2``.
    Rescaling each char bbox perpendicular to ``dir`` around its exact ``origin``
    restores MuPDF 1.28's true vertical bounds without modifying stream parsing.
    """
    if not spans or not rawdict:
        return spans
    mat = derot if derot is not None else pymupdf.Identity
    by_font_pos: dict[tuple[int, float, float, str], float] = {}
    by_pos: dict[tuple[int, float, float], float] = {}
    for block in rawdict.get("blocks", ()):
        for line in block.get("lines", ()):
            for sp in line.get("spans", ()):
                rsize = float(sp.get("size") or 0.0)
                if rsize <= 0.0:
                    continue
                font = str(sp.get("font") or "")
                for ch in sp.get("chars", ()):
                    c = ch.get("c")
                    org = ch.get("origin")
                    if not c or not org:
                        continue
                    pt = pymupdf.Point(org) * mat
                    u = ord(c[0])
                    ox, oy = round(pt.x, 1), round(pt.y, 1)
                    by_font_pos.setdefault((u, ox, oy, font), rsize)
                    by_pos.setdefault((u, ox, oy), rsize)

    if not by_pos:
        return spans

    fixed: list[dict] = []
    for sp in spans:
        if (sp.get("type") == 3) == native or not sp.get("chars"):
            fixed.append(sp)
            continue
        tsize = float(sp.get("size") or 0.0)
        if tsize <= 0.0:
            fixed.append(sp)
            continue
        dx, dy = sp.get("dir", (1.0, 0.0))
        horiz = abs(dy) < 1e-6
        vert = abs(dx) < 1e-6
        font = str(sp.get("font") or "")
        changed = False
        new_chars = []
        ux0 = uy0 = float("inf")
        ux1 = uy1 = float("-inf")
        for item in sp["chars"]:
            u, gid, org, rc = item
            ox, oy = float(org[0]), float(org[1])
            x0, y0, x1, y1 = float(rc[0]), float(rc[1]), float(rc[2]), float(rc[3])
            rsize = by_font_pos.get((u, round(ox, 1), round(oy, 1), font))
            if rsize is None:
                rsize = by_pos.get((u, round(ox, 1), round(oy, 1)))
            if rsize is not None and rsize > 0.0:
                ratio = (rsize / tsize) ** 2
                if abs(ratio - 1.0) > 1e-4 and 0.02 <= ratio <= 20.0:
                    if horiz:
                        ny0 = oy + (y0 - oy) * ratio
                        ny1 = oy + (y1 - oy) * ratio
                        y0, y1 = (ny0, ny1) if ny0 <= ny1 else (ny1, ny0)
                    elif vert:
                        nx0 = ox + (x0 - ox) * ratio
                        nx1 = ox + (x1 - ox) * ratio
                        x0, x1 = (nx0, nx1) if nx0 <= nx1 else (nx1, nx0)
                    else:
                        # The traced box encloses a rotated em rectangle. Its
                        # center projects onto the same normal as the glyph
                        # center, even though its corners are page-aligned.
                        nx, ny = -dy, dx
                        center = ((x0+x1)/2-ox)*nx + ((y0+y1)/2-oy)*ny
                        shift = center * (ratio-1)
                        grow = .5 * tsize * (ratio-1)
                        x0 += nx*shift - abs(nx)*grow
                        x1 += nx*shift + abs(nx)*grow
                        y0 += ny*shift - abs(ny)*grow
                        y1 += ny*shift + abs(ny)*grow
                    changed = True
            nrc = (x0, y0, x1, y1)
            new_chars.append((u, gid, org, nrc))
            if x0 < ux0:
                ux0 = x0
            if y0 < uy0:
                uy0 = y0
            if x1 > ux1:
                ux1 = x1
            if y1 > uy1:
                uy1 = y1
        if changed:
            nsp = dict(sp)
            nsp["chars"] = tuple(new_chars)
            nsp["bbox"] = (ux0, uy0, ux1, uy1)
            fixed.append(nsp)
        else:
            fixed.append(sp)
    return fixed


@contextmanager
def _normalized_legacy_texttrace(page: pymupdf.Page):
    """Normalize MuPDF < 1.28 Tz-inflated hidden texttrace boxes for ``page`` only."""
    if not _MUPDF_LEGACY_TZ_BBOX:
        yield
        return
    global _TEXTTRACE_ORIG
    key = (id(page.parent), int(page.number))
    cache: dict[tuple, dict] = {}
    in_rawdict = False

    def _wrapped(self: pymupdf.Page, *args, **kwargs):
        nonlocal in_rawdict
        orig = _TEXTTRACE_ORIG
        spans = orig(self, *args, **kwargs)
        if in_rawdict or (id(self.parent), int(self.number)) not in _TEXTTRACE_TARGETS:
            return spans
        if not any(s.get("type") == 3 for s in spans):
            return spans
        sig = (tuple(self.get_contents()), len(self.read_contents()), int(self.rotation))
        rawdict = cache.get(sig)
        if rawdict is None:
            in_rawdict = True
            try:
                flags = pymupdf.TEXTFLAGS_RAWDICT & ~pymupdf.TEXT_PRESERVE_IMAGES
                rawdict = self.get_text("rawdict", flags=flags)
            finally:
                in_rawdict = False
            cache.clear()
            cache[sig] = rawdict
        # Both extractors report origins in unrotated crop-box space, even
        # when the page is displayed at 90 or 270 degrees.
        return _fix_tz_texttrace_spans(spans, rawdict)

    with _TEXTTRACE_LOCK:
        _TEXTTRACE_TARGETS[key] = _TEXTTRACE_TARGETS.get(key, 0) + 1
        if _TEXTTRACE_ORIG is None:
            _TEXTTRACE_ORIG = pymupdf.Page.get_texttrace
            pymupdf.Page.get_texttrace = _wrapped
    try:
        yield
    finally:
        with _TEXTTRACE_LOCK:
            rem = _TEXTTRACE_TARGETS.get(key, 1) - 1
            if rem <= 0:
                _TEXTTRACE_TARGETS.pop(key, None)
            else:
                _TEXTTRACE_TARGETS[key] = rem
            if not _TEXTTRACE_TARGETS and _TEXTTRACE_ORIG is not None:
                pymupdf.Page.get_texttrace = _TEXTTRACE_ORIG
                _TEXTTRACE_ORIG = None


@dataclass(frozen=True)
class _SlantedWord:
    text: str
    centers: tuple[pymupdf.Point, ...]
    layer: pymupdf.Rect
    first: pymupdf.Rect

    def matches_print(self, rect: pymupdf.Rect, rotation: pymupdf.Matrix) -> bool:
        display = rect * rotation
        advance = abs(self.centers[-1] - self.centers[0])
        pad = min(2., .15 * display.height)
        return (self.centers[0] * rotation in display + (0, -pad, 0, pad)
                and display.width >= .8 * advance and display.width > display.height)


def _centers_box(points: tuple[pymupdf.Point, ...]) -> pymupdf.Rect:
    xs, ys = zip(*points)
    return pymupdf.Rect(min(xs)-.1, min(ys)-.1, max(xs)+.1, max(ys)+.1)


def slanted_hidden_words(spans: list[inspector.Span], rotation: pymupdf.Matrix) -> Iterator[_SlantedWord]:
    """Whole tokens whose hidden baseline runs diagonally across horizontal print."""
    hidden = [span for span in spans if span.visibility != "visible"]
    for span in hidden:
        if len(span.chars) < 2:
            continue
        delta = (pymupdf.Point(span.chars[-1][1]) * rotation
                 - pymupdf.Point(span.chars[0][1]) * rotation)
        if min(abs(delta.x), abs(delta.y)) < .15 * abs(delta) or abs(delta) < 1:
            continue
        for space, group in groupby(span.chars, key=lambda c: c[0].isspace()):
            if space:
                continue
            chars = list(group)
            if len(chars) < 2:
                continue
            boxes = [pymupdf.Rect(c[2]) for c in chars]
            centers = tuple((r.tl + r.br) / 2 for r in boxes)
            layer = _centers_box(centers)
            # The writer selects by centre. Exclude neighbouring words from
            # other lines and spans, including those in the same text object.
            nearby = (pymupdf.Rect(c[2]) for s in hidden if layer.intersects(s.bbox) for c in s.chars)
            if sum((r.tl + r.br) / 2 in layer for r in nearby) == len(chars):
                yield _SlantedWord("".join(c[0] for c in chars), centers, layer, boxes[0])


def _hidden_strip_chars(page: pymupdf.Page, band: pymupdf.Rect) -> list[str]:
    """Read the same glyph centres as the hidden-layer writer."""
    chars = []
    middle = (band.y0+band.y1)/2
    for span in inspector.text_spans(page):
        if span.visibility == "visible" or not band.intersects(span.bbox):
            continue
        for ch, _, bounds in span.chars:
            r = pymupdf.Rect(bounds)
            center = (r.tl+r.br)/2
            crosses = band.height <= 1 and band.x0 <= center.x <= band.x1 and r.y0 <= middle <= r.y1
            if not ch.isspace() and (center in band or crosses):
                chars.append(ch)
    return chars


def _aligned_strip(page: pymupdf.Page, rect: pymupdf.Rect, token: str) -> list[float]:
    """Return the reinserted word's traced centres in this renderer."""
    for span in inspector.text_spans(page):
        if span.visibility != "visible" and span.text == token:
            boxes = [pymupdf.Rect(c[2]) for c in span.chars]
            local = _centers_box(tuple((b.tl+b.br)/2 for b in boxes))
            if rect.contains(local):
                return list(local)
    raise ValueError("realigned hidden word does not fit the printed selection")


def _align_hidden_word(page: pymupdf.Page, rect: pymupdf.Rect, layer_rect):
    """Put a displaced source word on its printed baseline before raster editing."""
    if layer_rect is None:
        return None
    band = pymupdf.Rect(layer_rect)
    display = rect * page.rotation_matrix
    strip = band * page.rotation_matrix
    if strip.height <= 1 and strip.width > 1 and not display.contains(strip):
        # A horizontal OCR line can be a character out of register. In that
        # case the clone lookup would take the preceding letter's bitmap for
        # each successive letter. Re-anchor only the selected hidden run.
        pad = min(12., display.height * .55)
        if not (display + (-pad, -pad, pad, pad)).contains(strip):
            return layer_rect
        chars = _hidden_strip_chars(page, band)
        if len(chars) >= 2:
            token = "".join(chars)
            reflow._replace_hidden_run(page, [band], [(token, rect)])
            return _aligned_strip(page, rect, token)
    if band.height <= 1 or band.width <= 1:
        return layer_rect
    for word in slanted_hidden_words(inspector.text_spans(page), page.rotation_matrix):
        if max(abs(a-b) for a, b in zip(band, word.layer)) > .001 or not word.matches_print(rect, page.rotation_matrix):
            continue
        # Select the entire original show together. Redacting one tilted glyph
        # at a time can also remove its overlapping neighbour on older MuPDF.
        centers = {(pt.x, pt.y) for pt in word.centers}
        picked = []
        for span in page.get_texttrace():
            for char in span["chars"]:
                box = pymupdf.Rect(char[3])
                if tuple((box.tl + box.br) / 2) in centers:
                    picked.append((char, span))
        if "".join(chr(c[0]) for c, _ in picked) != word.text:
            raise ValueError("hidden glyphs do not isolate the printed word")
        data, glyphs, shows, removed, invocation = reflow._remove_native_glyphs(page, picked, include_hidden=True)
        if invocation:
            reflow._replace_hidden_run(page, [band], [(word.text, rect)])
        else:
            slot, edits = reflow._split_replacement(page, shows, removed, glyphs, picked)
            if slot.matrix != pymupdf.Identity:
                # Keep the surviving glyph in its source CTM. Wrapping it in
                # a rounded inverse can put a second edit on a non-identity CTM.
                tail = [pymupdf.Rect(pt.x-.05, pt.y-.51, pt.x+.05, pt.y+.51)
                        for pt in word.centers[1:]]
                reflow._replace_hidden_run(page, tail, [])
                return list(_centers_box(word.centers[:1]))
            reflow._local_resources(page)
            overlay.insert_hidden_text(page, rect, word.text)
            doc = page.parent
            added = doc.xref_stream(page.get_contents()[-1])
            # A fresh BT still inherits the original text scale and spacing.
            # Set defaults inside the slot's q/Q, leaving subsequent shows intact.
            content = slot.splice(data, edits, b"BT 0 Tc 0 Tw 100 Tz 0 Ts ET\n" + added)
            page.set_contents(overlay.new_stream_object(doc, "<<>>", content, compress=True))
        return _aligned_strip(page, rect, word.text)
    return layer_rect


@dataclass
class Entry:
    field: Field
    value: str
    erase: bool = False
    override: dict | None = None


@dataclass
class Mark:
    page: int
    rect: list[float]
    artwork: Image.Image | stamp.SignaturePath


@dataclass
class TextEdit:
    page: int
    rect: list[float]
    value: str
    kind: str
    layer_rect: list[float] | None = None
    scope: str = "fixed"
    fit: str = "auto"
    sample_rect: list[float] | None = None
    blank_bounds: list[float] | None = None
    sample_text: str | None = None
    sample_peers: list | None = None
    line_style: dict | None = None
    # When the edit was first drawn: later redraws use only the fonts there then.
    fonts_as_of: float | None = field(default=None, compare=False)
    # The downloaded catalog faces it was first drawn with, by file name.
    catalog_used: tuple[str, ...] | None = field(default=None, compare=False)


class NoRoom(ValueError):
    """The requested replacement cannot fit within its layout boundaries."""

    def __init__(self, reason: str, *, extra_width_pt: float = 0., extra_height_pt: float = 0.):
        super().__init__(reason)
        self.extra_width_pt = extra_width_pt
        self.extra_height_pt = extra_height_pt


_JPX_PAINT = b"/PdfPatchOriginal Do\n/PdfPatchPixels Do\n"


@dataclass
class _JpxWrite:
    """Keep the source codestream visible outside the re-encoded image samples."""

    form: int
    original: int
    image: int
    width: int
    height: int
    prior_mask: int
    mask_key: str | None = None
    orig_mask: int = 0
    mask_work: int = 0
    regions: set[PixelRect] = field(default_factory=set)
    mask_regions: set[PixelRect] = field(default_factory=set)

    def finish(self, doc: pymupdf.Document) -> None:
        # Both images use the original Do's CTM and full sample grid. A mask
        # also avoids renderer-dependent resampling of a clipped subimage.
        if self.regions and doc.xref_get_key(self.image, "Filter")[1] == "/JPXDecode":
            # JPEG 2000 decoders can discard resolution levels before applying
            # the alpha mask. Use the full, lossless sample grid in both editions
            # for the edited colors. The original codestream supplies the paper.
            pixels = overlay.decode_pixels(doc, self.image)
            doc.update_stream(self.image, zlib.compress(memoryview(np.ascontiguousarray(pixels))), compress=False)
            doc.xref_set_key(self.image, "Filter", "/FlateDecode")
        if self.mask_key is not None and self.orig_mask and self.mask_work:
            if not self.regions and not self.mask_regions:
                doc.xref_set_key(self.form, "Resources/XObject/PdfPatchOriginal", f"{self.original} 0 R")
                doc.update_stream(self.form, b"/PdfPatchOriginal Do\n")
                return
            m_pixels = overlay.decode_pixels(doc, self.mask_work)
            mh, mw = m_pixels.shape[:2]
            is_stencil = self.mask_key == "Mask" and doc.xref_get_key(self.orig_mask, "ImageMask")[1] == "true"
            transparent_val = 255 if is_stencil else 0
            region_mask = np.zeros((mh, mw), dtype=bool)
            for r in self.regions:
                mx0 = max(0, int(math.floor(r.x0 * mw / max(self.width, 1))) - 1)
                my0 = max(0, int(math.floor(r.y0 * mh / max(self.height, 1))) - 1)
                mx1 = min(mw, int(math.ceil(r.x1 * mw / max(self.width, 1))) + 1)
                my1 = min(mh, int(math.ceil(r.y1 * mh / max(self.height, 1))) + 1)
                if mx1 > mx0 and my1 > my0:
                    region_mask[my0:my1, mx0:mx1] = True
            for mr in self.mask_regions:
                mx0 = max(0, mr.x0)
                my0 = max(0, mr.y0)
                mx1 = min(mw, mr.x1)
                my1 = min(mh, mr.y1)
                if mx1 > mx0 and my1 > my0:
                    region_mask[my0:my1, mx0:mx1] = True
            m_patch = np.full_like(m_pixels, transparent_val)
            m_patch[region_mask] = m_pixels[region_mask]
            overlay.reencode_in_place(doc, self.orig_mask, m_patch, target_xref=self.mask_work)
            doc.xref_set_key(self.image, self.mask_key, f"{self.mask_work} 0 R")

            orig_ref = self.original
            m_orig_src = overlay.decode_pixels(doc, self.orig_mask)
            if bool((np.any(m_orig_src != transparent_val, axis=2) & region_mask).any()):
                orig_ref = overlay.clone_stream_object(doc, self.original)
                m_orig = m_orig_src.copy()
                m_orig[region_mask] = transparent_val
                m_orig_xref = overlay.clone_stream_object(doc, self.orig_mask)
                overlay.reencode_in_place(doc, self.orig_mask, m_orig, target_xref=m_orig_xref)
                doc.xref_set_key(orig_ref, self.mask_key, f"{m_orig_xref} 0 R")
            doc.xref_set_key(self.form, "Resources/XObject/PdfPatchOriginal", f"{orig_ref} 0 R")
            doc.update_stream(self.form, _JPX_PAINT)
            return

        if not self.regions and not self.prior_mask:
            doc.xref_set_key(self.form, "Resources/XObject/PdfPatchOriginal", f"{self.original} 0 R")
            doc.update_stream(self.form, b"/PdfPatchOriginal Do\n")
            return
        if self.prior_mask:
            mask = overlay.decode_pixels(doc, self.prior_mask)[:, :, 0]
        else:
            mask = np.zeros((self.height, self.width), np.uint8)
        for r in self.regions:
            mask[r.y0:r.y1, r.x0:r.x1] = 255
        alpha = overlay.new_stream_object(doc,
            f"<< /Type/XObject /Subtype/Image /Width {self.width} /Height {self.height}"
            " /ColorSpace/DeviceGray /BitsPerComponent 1 >>",
            np.packbits(mask, axis=1).tobytes(), compress=True)
        doc.xref_set_key(self.image, "SMask", f"{alpha} 0 R")
        # MuPDF interpolates magnified opaque JPX paper, but switches to
        # nearest-neighbor for the masked Flate image unless asked explicitly.
        # Keep the original paper gradient through an erased stroke.
        if doc.xref_get_key(self.original, "Interpolate")[0] == "null":
            doc.xref_set_key(self.image, "Interpolate", "true")
        doc.xref_set_key(self.form, "Resources/XObject/PdfPatchOriginal", f"{self.original} 0 R")
        doc.update_stream(self.form, _JPX_PAINT)


def _jpx_source(
    doc: pymupdf.Document, image: tuple, scan_edit: bool
) -> tuple[int, int, int, str | None, int] | None:
    """Identify an opaque or masked JPX or reopen a unit-square Form written by finish()."""
    xref, smask, width, height, _, _, _, name, encoding, owner = image
    if name == "PdfPatchPixels" and owner and smask:
        kind, ref = doc.xref_get_key(owner, "Resources/XObject/PdfPatchOriginal")
        if (kind != "xref" or doc.xref_stream(owner) != _JPX_PAINT
                or doc.xref_get_key(owner, "BBox")[1] != "[0 0 1 1]"
                or doc.xref_get_key(xref, "SMask") != ("xref", f"{smask} 0 R")
                or doc.xref_get_key(smask, "ColorSpace")[1] != "/DeviceGray"
                or doc.xref_get_key(smask, "Width")[1] != str(width)
                or doc.xref_get_key(smask, "Height")[1] != str(height)
                or set(doc.xref_get_keys(owner)) - {"Type", "Subtype", "BBox", "Resources", "Length", "Filter"}):
            return None
        return owner, int(ref.split()[0]), smask, None, 0
    elif scan_edit and encoding == "JPXDecode":
        if (doc.xref_get_key(xref, "SMaskInData")[1] not in ("null", "0")
                or doc.xref_get_key(xref, "ImageMask")[1] == "true"):
            return None
        sm_kind, sm_val = doc.xref_get_key(xref, "SMask")
        mk_kind, mk_val = doc.xref_get_key(xref, "Mask")
        if sm_kind == "null" and mk_kind == "null":
            return xref, xref, 0, None, 0
        if sm_kind == "xref" and mk_kind == "null":
            return xref, xref, 0, "SMask", int(sm_val.split()[0])
        if mk_kind == "xref" and sm_kind == "null":
            return xref, xref, 0, "Mask", int(mk_val.split()[0])
    return None


def _stage_jpx(doc: pymupdf.Document, ops: list[Entry | Mark | TextEdit]) -> list[_JpxWrite]:
    """Give the ordinary scan writer a private image at the original paint position."""
    targets = {}
    for op in ops:
        if isinstance(op, Entry):
            targets.setdefault(op.field.page, []).append((op.field.rect, "entry"))
        elif isinstance(op, Mark):
            targets.setdefault(op.page, []).append((op.rect, "mark"))
        elif isinstance(op, TextEdit) and op.kind in ("edit_printed", "type_scan"):
            targets.setdefault(op.page, []).append((op.rect, "scan"))
    writes = []
    for number, selections in targets.items():
        page = doc[number - 1]
        restage_fn = getattr(clone_edit, "restage_jpx", None)
        restaged = restage_fn(page, selections, _JpxWrite) if restage_fn is not None else []
        writes.extend(restaged)
        images = {i[0]: i for i in page.get_images(full=True) if i[8] == "JPXDecode" or i[7] == "PdfPatchPixels"}
        if not images:
            continue
        drawn = placements(page)
        staged = {w.image for w in restaged}
        staged_owners = {w.form for w in restaged}
        for rect, kind in selections:
            if kind == "entry" and not fill.is_scanned(page, rect):
                continue
            scan_edit = kind == "scan"
            box = pymupdf.Rect(rect)
            hits = [p for p in reversed(drawn) if p.bbox.intersects(box)]
            if not scan_edit:
                hits = hits[:1]
            for pl in hits:
                if pl.xref in staged or pl.xref not in images:
                    continue
                if images[pl.xref][9] in staged_owners:
                    continue
                source = _jpx_source(doc, images[pl.xref], scan_edit)
                if source is None:
                    continue
                owner, original, prior_mask, mask_key, orig_mask = source
                pixels = overlay.clone_stream_object(doc, pl.xref)
                mask_work = 0
                if prior_mask:
                    doc.xref_set_key(pixels, "SMask", "null")
                elif mask_key and orig_mask:
                    mask_work = overlay.clone_stream_object(doc, orig_mask)
                    doc.xref_set_key(pixels, mask_key, f"{mask_work} 0 R")
                form = overlay.new_stream_object(doc,
                    "<< /Type/XObject /Subtype/Form /BBox[0 0 1 1] "
                    f"/Resources<< /XObject<< /PdfPatchPixels {pixels} 0 R >> >> >>", b"/PdfPatchPixels Do")
                if not overlay.repoint_page_image(doc, page, owner, form):
                    raise ValueError("could not isolate the JPEG 2000 scan")
                staged.add(pl.xref)
                staged.add(original)
                if owner != pl.xref:
                    staged_owners.add(owner)
                writes.append(_JpxWrite(
                    form, original, pixels, pl.width, pl.height, prior_mask,
                    mask_key=mask_key, orig_mask=orig_mask, mask_work=mask_work,
                ))
    return writes


def _record_jpx_write(doc: pymupdf.Document, writes: list[_JpxWrite]) -> None:
    # changed_region describes the most recent write. Keep separate clips for
    # successive operations, including stamps and groups of adjacent fields.
    for write in writes:
        write.regions.update(overlay.changed_region(write.image, doc=doc))
        if write.mask_work:
            write.mask_regions.update(overlay.changed_region(write.mask_work, doc=doc))


def _flat_dark_scan(page, rect, *, printed):
    """Recognize a solid reverse-contrast writing surface in displayed pixels."""
    band = (pymupdf.Rect(rect) * page.rotation_matrix + (0, -2, 0, 2)) & page.rect
    pix = page.get_pixmap(clip=band, matrix=pymupdf.Matrix(2, 2), colorspace=pymupdf.csRGB, alpha=False)
    if not pix.width or not pix.height:
        return False
    rgb = np.frombuffer(pix.samples_mv, np.uint8).reshape(pix.height, pix.width, 3)
    rim = np.concatenate((rgb[0], rgb[-1]))
    paper = np.median(rim, axis=0)
    if paper.max() >= 96 or np.percentile(np.abs(rim-paper), 95) > 8:
        return False
    return np.percentile(rgb, 98) > paper.max()+40 if printed else np.max(np.abs(rgb-paper)) < 12


def _type_scan(page: pymupdf.Page, op: TextEdit) -> dict:
    """Fit blank typing to the sampled line while respecting the draft bounds."""
    doc = page.parent
    if op.blank_bounds and op.sample_rect:
        try:
            result = clone_edit.type_blank_scan_document(
                doc, op.page, op.blank_bounds, op.value, sample_rect=op.sample_rect, anchor_rect=op.rect,
                sample_text=op.sample_text, sample_peers=op.sample_peers or (), line_style=op.line_style,
                wrap=op.line_style is None or op.fit == "shrink",
            )
        except clone_edit._NotScannedSelection:
            if op.line_style is not None:
                # A broad input box may brush native lettering at its far edge.
                # Trim to that obstacle and retry with the original measurement.
                area = pymupdf.Rect(op.blank_bounds)*page.rotation_matrix
                obstacles = [pymupdf.Rect(s.bbox)*page.rotation_matrix for s in inspector.text_spans(page)
                             if s.visibility == "visible" and s.text.strip()]
                edge = min((r.x0 for r in obstacles if r.intersects(area)), default=area.x1)
                if edge >= area.x1 or edge <= area.x0+1:
                    raise
                area.x1 = edge-.5
                return clone_edit.type_blank_scan_document(
                    doc, op.page, area*page.derotation_matrix, op.value, anchor_rect=op.rect,
                    sample_rect=op.sample_rect, line_style=op.line_style, wrap=op.fit == "shrink")
        else:
            if op.line_style is not None or result.get("status") != "no_room":
                return result
    plan = reflow.plan_scan_line_shift(page, op.rect, op.value, use_ocr=False,
                                       blank_sample=op.sample_rect, blank_bounds=op.blank_bounds)
    if not plan.ok:
        raise NoRoom(plan.suggestion, extra_width_pt=plan.overflow_pt)
    if inspector.classify_region(doc, page, plan.affected_rect_unrot).route == inspector.NATIVE_TEXT:
        raise ValueError("blank insertion would cover visible native text")
    before = page.get_displaylist()
    result = reflow.apply_scan_line_shift(doc, plan)
    reflow.verify_reflow(before, page, result, op.value, refresh_images=True)
    return result


@contextmanager
def _blamed(op):
    """Name the text edit a failed draw stopped at (see ui.Session._apply)."""
    try:
        yield
    except Exception as exc:
        if getattr(exc, "text_edit", None) is None:
            try:
                exc.text_edit = op
            except AttributeError:
                pass
        raise


def _paint_group(op):
    if (isinstance(op, Entry) and op.field.kind == "free" and op.field.style.get("size_pt")
            and "baseline_offset" in op.field.style
            and ("blank_stroke" in op.field.style or op.field.style.get("blank_standard"))):
        return type(op), op.field.id
    return type(op), None


def _paint_native_blank(doc, field, value):
    """Preserve the measured body height and baseline inside a narrow free field."""
    page = doc[field.page - 1]
    style = field.style
    standard = style.get("blank_standard") if value.isascii() and not page.rotation else None
    size = style["size_pt"]
    box = pymupdf.Rect(field.rect) * page.rotation_matrix
    color = fill._color(style)
    if standard:
        width = pymupdf.get_text_length(value, fontname=standard, fontsize=size)
    else:
        chain = fonts.resolve(style.get("font_name", ""), style.get("font_class", "serif"))
        line = fill._line(field, value, chain)
        width = line.width * size
    scale = min(1., max(1., box.width - 3.) / max(1., width))
    pen = pymupdf.Point(box.x0 + 1.5, box.y0 + style["baseline_offset"])
    origin = pen * page.derotation_matrix
    if standard:
        overlay._materialize_page_resources(page)
        page.wrap_contents()
        page.insert_text(origin, value, fontname=standard, fontsize=size, color=color,
                         morph=(origin, pymupdf.Matrix(scale, 1)))
    else:
        thickness = style.get("blank_stroke", 0)
        for run in line.runs:
            overlay.write_upright_text(page, pen * page.derotation_matrix, run.text, line.faces[run.path],
                                       size * run.scale, scale_x=scale, color=color, render_mode=2 if thickness else 0)
            if thickness:
                # TextWriter sets its pen width inside the newly appended text object.
                xref = page.get_contents()[-1]
                stream = doc.xref_stream(xref)
                doc.update_stream(xref, re.sub(rb"(?m)^2 Tr\n[.0-9]+ w$",
                                              f"2 Tr\n1 j\n{thickness:.5f} w".encode(), stream, count=1))
            pen.x += run.width * size * scale
    report = dict(field=field.id, label=field.label, kind=field.kind, mode="vector", size=round(size, 2),
                  origin=list(origin), font=standard or Path(chain.primary).name, font_exact=bool(standard))
    entry = provenance.log_entry(page=field.page, rect=field.rect, mode="fill")
    entry["selections"] = [pymupdf.Rect(field.rect)]
    return [report], [entry]


def _failure_to_refusal_code(failure: Failure) -> str:
    if failure.code in REFUSAL_CODES:
        return failure.code
    return {
        "exterior": "exterior_damage",
        "permitted": "exterior_damage",
        "hidden_text": "exterior_damage",
        "moved": "neighbour_risk",
        "moved_colour": "neighbour_risk",
        "vacated": "neighbour_risk",
        "cluster_mask": "neighbour_risk",
        "foreign": "inseparable_ink",
        "residual": "inseparable_ink",
        "height": "style_mismatch",
        "baseline": "style_mismatch",
        "stroke": "style_mismatch",
        "colour": "style_mismatch",
        "face": "style_mismatch",
        "pitch": "style_mismatch",
    }.get(failure.metric, "unverified_style")


def _scan_writer_name(result: dict, op_kind: str) -> str:
    if "font_scale" in result:
        return "reflow"
    if "ink_rect" in result:
        return "barcode"
    if op_kind == "type_scan":
        return "type_blank"
    return "clone"


def _touches_jpx_write(
    doc: pymupdf.Document,
    page: pymupdf.Page,
    rect,
    jpx_writes: list[_JpxWrite],
    gate_inputs,
) -> bool:
    if gate_inputs:
        for gi in gate_inputs:
            if gi.before.revision.startswith("jpx-"):
                return True
            for src in gi.before.sources:
                if src[0] and "JPXDecode" in doc.xref_get_key(src[0], "Filter")[1]:
                    return True
    if not jpx_writes:
        return False
    page_forms = {x[0] for x in page.get_xobjects()}
    page_jpx = [w for w in jpx_writes if w.form in page_forms]
    if not page_jpx:
        return False
    jpx_xrefs = {
        x
        for w in page_jpx
        for x in (w.form, w.original, w.image, w.orig_mask, w.mask_work)
        if x
    }
    if gate_inputs:
        return any(src[0] in jpx_xrefs for gi in gate_inputs for src in gi.before.sources)
    box = pymupdf.Rect(rect)
    if any(pl.bbox.intersects(box) and pl.xref in jpx_xrefs for pl in placements(page)):
        return True
    return any(
        bool(overlay.changed_region(w.image, doc=doc))
        or bool(w.mask_work and overlay.changed_region(w.mask_work, doc=doc))
        for w in page_jpx
    )


def _run_scan_gate(
    doc: pymupdf.Document,
    page_no: int,
    rect,
    result: dict,
    jpx_writes: list[_JpxWrite],
    *,
    enforce: bool,
) -> None:
    """Evaluate the M5 gate per operation on the open staged document and drop GateInput."""
    gate_inputs = result.pop("scan_gate", None)
    if result.get("status") == "no_room":
        return
    page = doc[page_no - 1]
    if _touches_jpx_write(doc, page, rect, jpx_writes, gate_inputs):
        scan_face.reject_unverified_tail(gate_inputs or ())
        result["scan_gate"] = scancheck.verdict_dict(None, status="unchecked", unchecked=("jpx",))
        return
    if not gate_inputs:
        result["scan_gate"] = scancheck.verdict_dict(None, status="no_plan", unchecked=("no_plan",))
        return
    reopen = getattr(clone_edit, "reopen_window", None)
    if reopen is None:
        scan_face.reject_unverified_tail(gate_inputs)
        result["scan_gate"] = scancheck.verdict_dict(None, status="unchecked", unchecked=("reopen_window",))
        return

    verdicts = []
    try:
        for gi in gate_inputs:
            after = reopen(doc, gi.before)
            verdicts.append(scancheck.check(gi.before, after, gi.plan))
            del after
    except Exception as exc:
        scan_face.reject_unverified_tail(gate_inputs)
        if enforce:
            if isinstance(exc, ScanRefusal):
                raise
            raise ScanRefusal(
                "unverified_style",
                {"reason": "gate_error", "error": type(exc).__name__},
            ) from exc
        result["scan_gate"] = scancheck.verdict_dict(
            None,
            status="error",
            unchecked=("gate_error",),
            error=type(exc).__name__,
        )
        return

    gate_dict = scancheck.verdict_dict(verdicts)
    result["scan_gate"] = gate_dict
    scan_face.readback(gate_inputs, gate_dict)
    if enforce and gate_dict["ok"] is False:
        all_failures = [f for v in verdicts for f in v.failures]
        serialized_failures = gate_dict["failures"]
        f0 = all_failures[0]
        first = serialized_failures[0]
        raise ScanRefusal(
            _failure_to_refusal_code(f0),
            {
                "metric": f0.metric,
                "failure_code": f0.code,
                "measured": first["measured"],
                "expected": first["expected"],
                "tolerance": first["tolerance"],
                "failures": serialized_failures,
            },
        )


def _draw_printed_edit(doc, op, rsr):
    page = doc[op.page-1]
    edit_rect = op.rect
    with _normalized_legacy_texttrace(page):
        layer_rect = _align_hidden_word(page, pymupdf.Rect(edit_rect), op.layer_rect)
        style = op.line_style or {}
        same_rect = style.get("rect") == list(edit_rect)
        spelling = style.get("text") if same_rect else None
        if rsr is not None:
            result = scan_writer.edit_scan(
                doc, op, layer_rect, spelling, force_redraw=(rsr,)
            )
        else:
            result = scan_writer.edit_scan(doc, op, layer_rect, spelling)
    result.setdefault("writer", _scan_writer_name(result, op.kind))
    return result


@scan_face.verified_writes
def apply(
    src: str | Path,
    dst: str | Path,
    ops: list[Entry | Mark | TextEdit],
    *,
    enforce: bool = False,
    rsr: int | None = None,
) -> list[dict]:
    """Replay active operations in paint order and publish one complete revision."""
    # Refused with downloaded or supplied faces on hand: as 0.5.1 would draw it.
    return fonts.released_fallback(lambda out: _apply_once(src, out, ops, enforce=enforce, rsr=rsr), src, dst,
                                   passthrough=scan_face.RETRIES)


def _apply_once(
    src: str | Path,
    dst: str | Path,
    ops: list[Entry | Mark | TextEdit],
    *,
    enforce: bool = False,
    rsr: int | None = None,
) -> list[dict]:
    if rsr is not None:
        if os.environ.get("PDF_PATCH_TEST_HOOKS") != "1":
            raise ValueError("rsr requires PDF_PATCH_TEST_HOOKS=1")
        if type(rsr) is not int or rsr < 0:
            raise ValueError("rsr must be a non-negative int")
        if len(ops) != 1 or not isinstance(ops[0], TextEdit) or ops[0].kind != "edit_printed":
            raise ValueError("rsr requires a single edit_printed TextEdit")
    src, dst = Path(src), Path(dst)
    if dst.exists() and src.samefile(dst):
        raise ValueError("refusing to edit the input file in place")
    reports, log = [], []
    measurements = []
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        staged = Path(tmp) / "applicant.pdf"
        permission = pdfsec.OP_FILL
        if any(isinstance(op, TextEdit) and op.kind == "edit_printed" for op in ops):
            permission = pdfsec.OP_EDIT_PRINTED
        elif any(isinstance(op, TextEdit) and op.kind != "type_scan" for op in ops):
            permission = pdfsec.OP_EDIT_TEXT
        with overlay.open_copy(str(src), str(staged), operation=permission) as doc:
            jpx = _stage_jpx(doc, ops)
            stencils: set[int] = set()
            active_entries: set[str] = set()
            for (kind, weighted_field), group in groupby(ops, _paint_group):
                if kind is Entry:
                  # Field values use the bundled and installed faces only, never one fetched
                  # or supplied for a text edit: they look the same in every redraw and resume.
                  with fonts.fonts_as_of(0.):
                    # Adjacent entries share a scan decode and font subset. Each
                    # field has one current value in an applicant draft.
                    fields, values, erased, overrides = [], {}, set(), {}
                    field_metrics = {}
                    for op in group:
                        fid = op.field.id
                        style = op.field.style.get("line_style")
                        if style and op.value.strip():
                            pg = doc[op.field.page-1]
                            bounds = pymupdf.Rect(op.field.rect)
                            center = (bounds.tl + bounds.br)/2 * pg.rotation_matrix
                            x, y = op.field.style.get("blank_at", center)
                            anchor = pymupdf.Rect(x, y-.5, x+1, y+.5)*pg.derotation_matrix
                            measured = TextEdit(op.field.page, list(anchor), op.value, "type_scan",
                                                blank_bounds=list(bounds), line_style=style)
                            field_metrics[fid] = (measured, scanstyle.target_snapshot(pg, measured, style["source_revision"]))
                        if fid in active_entries:
                            raise ValueError("duplicate active entry")
                        active_entries.add(fid)
                        fields.append(op.field)
                        values[fid] = op.value
                        if op.erase:
                            erased.add(fid)
                        if op.override:
                            overrides[fid] = op.override
                    if (weighted_field and not erased and not overrides and values[weighted_field].strip()
                            and not fill.is_scanned(doc[fields[0].page - 1], fields[0].rect)):
                        report, entries = _paint_native_blank(doc, fields[0], values[weighted_field])
                    else:
                        report, entries = fill.fill_document(doc, values, fields, erased, overrides=overrides)
                    for item in report:
                        item.pop("scan_gate", None)
                        if item.get("field") in field_metrics:
                            measurements.append((item, *field_metrics[item["field"]]))
                    reports.extend(report)
                    log.extend(entries)
                    _record_jpx_write(doc, jpx)
                elif kind is TextEdit:
                    if log:
                        overlay.write_raster_log(doc, log)
                        log.clear()
                    for op in group:
                      # A new edit draws with every face on hand, unless the whole replay is
                      # drawn as 0.5.1 would (fonts.released_fallback).
                      moment = op.fonts_as_of if op.fonts_as_of is not None else fonts._FONTS_AS_OF.get()
                      if op.fonts_as_of is None:
                          op.catalog_used = []  # filled while it is first drawn
                      used = op.catalog_used if op.fonts_as_of is None else (
                          tuple(op.catalog_used) if op.catalog_used is not None else None)
                      with fonts.fonts_as_of(moment, used), fonts.drawing(), _blamed(op):
                        snapshot = None
                        if op.kind in ("edit_printed", "type_scan"):
                            source_revision = op.line_style["source_revision"] if op.line_style else scanstyle.revision_id(doc)
                            snapshot = scanstyle.target_snapshot(doc[op.page-1], op, source_revision)
                        if op.scope in ("paragraph", "page") and op.kind == "edit_text":
                            pg = doc[op.page - 1]
                            if op.scope == "paragraph" and op.fit == "auto" and inspector.has_backdrop(pg, op.rect):
                                result = native_edit.edit_display_paragraph(pg, op.rect, op.value)
                            else:
                                result = reflow.edit_blocks_document(doc, op.page, op.rect, op.value,
                                                                     scope=op.scope, fit=op.fit)
                            if (result.get("status") == "no_room" and op.scope == "paragraph"
                                    and op.fit == "auto" and op.value.strip() and "\n" not in op.value):
                                # A one-line caption or footer can fit on its own baseline
                                # even when the block planner cannot add another row.
                                try:
                                    result = native_edit.edit_text_document(doc, op.page, op.rect, op.value,
                                                                            align="left", fit_selection=True)
                                except ValueError:
                                    # apply() discards the staged PDF on a refused edit.
                                    raise NoRoom(result["suggestion"], extra_height_pt=result.get("extra_height_pt", 0.),
                                                 extra_width_pt=result.get("extra_width_pt", 0.))
                        elif op.kind == "edit_text":
                            result = native_edit.edit_text_document(doc, op.page, op.rect, op.value,
                                                                    reflow=op.scope == "word")
                        elif op.kind == "type_scan":
                            result = _type_scan(doc[op.page-1], op)
                            result.setdefault("writer", _scan_writer_name(result, op.kind))
                            _run_scan_gate(doc, op.page, op.blank_bounds or op.rect, result, jpx, enforce=enforce)
                        elif op.kind == "edit_printed":
                            with scan_face.checked_edit():
                                result = _draw_printed_edit(doc, op, rsr)
                                _run_scan_gate(doc, op.page, op.rect, result, jpx, enforce=enforce)
                        else:
                            raise ValueError("unknown text edit")
                        if result.get("status") == "no_room":
                            raise NoRoom(result["suggestion"], extra_width_pt=result.get("extra_width_pt", 0.),
                                         extra_height_pt=result.get("extra_height_pt", 0.))
                        if snapshot is not None:
                            measurements.append((result, op, snapshot))
                        reports.append(result)
                        _record_jpx_write(doc, jpx)
                elif kind is Mark:
                    for op in group:
                        report, entry = stamp.stamp_document(
                            doc, op.artwork, page=op.page, rect=op.rect, applicant_stencils=stencils)
                        reports.append(report)
                        log.append(entry)
                        _record_jpx_write(doc, jpx)
                else:
                    raise ValueError("unknown applicant operation")
            if log or not ops:
                overlay.write_raster_log(doc, log)
            for image in jpx:
                image.finish(doc)
            overlay.save_incremental(doc)
        if measurements:
            with pymupdf.open(staged) as saved:
                revision = scanstyle.revision_id(saved)
                for report, op, snapshot in measurements:
                    report["line_metrics"] = scanstyle.saved_metrics(saved[op.page-1], op, report, snapshot, revision)
        staged.replace(dst)
    return reports


def resume_values(src: str | Path, audit: dict) -> tuple[bytes, dict[str, str]]:
    """Recover current text and checkboxes on the verifier-identified issuance prefix."""
    raw = Path(src).read_bytes()
    revisions, _ = verify._parse_revision_chain(raw)
    history = audit["revisions"]
    count = history["post_policy_count"]
    if not history["policy_intact"] or len(revisions) != history["count"] or not 0 < count < len(revisions):
        raise ValueError("missing applicant revision")
    # The verifier excludes the issuer's pure PolicyBase anchor from this count.
    anchor = revisions[-count - 1]
    index = history["policy_revision_index"]
    digest = audit["policy"]["policy_base"]
    if anchor.index != index + 1 or digest not in revisions[index].candidate_hashes.values():
        raise ValueError("missing issuance anchor")
    issued = raw[:anchor.section_end]
    with pymupdf.open(stream=raw[:revisions[index].section_end]) as pinned, pymupdf.open(stream=issued) as clean:
        rules = policy.read_from_xmp(policy.read_catalog_xmp(pinned))
        if not verify._is_pure_policy_base_anchor_rev(anchor, pinned, clean, rules, digest):
            raise ValueError("invalid issuance anchor")

    values = {}
    with pymupdf.open(stream=issued) as clean, pymupdf.open(stream=raw) as submitted:
        filled = {item["name"] for item in audit["fields"] if item["filled"]}
        for rule in rules.fields:
            if rule.name not in filled:
                continue
            if rule.kind == "checkbox":
                values[rule.name] = "v"
            else:
                bp, fp = clean[rule.page - 1], submitted[rule.page - 1]
                if value := verify._extract_added_text(bp, fp, pymupdf.Rect(rule.rect)):
                    values[rule.name] = value
    return issued, values
