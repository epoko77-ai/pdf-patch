"""Edit printed text on a scanned page by copying glyph bitmaps from the same page.

Follows the expired Xerox US 5,167,016 / 5,548,700 bitmap-copy approach and enforces
the design-around guardrails documented in ``docs/PATENT-NOTES.md``:

1. No font program, vector outlines, or synthesized font is ever built or saved.
2. Source glyphs are looked up on demand from the current page image for each edit
   and discarded when the call returns; no persistent glyph library exists.
3. Only pixels inside the selected region are modified (erased via
   ``pdf_patch.erase.erase_region`` and repopulated with matted glyph bitmaps);
   nothing outside the selected region is replaced.
4. The searchable hidden text layer uses standard fonts via
   ``overlay.swap_hidden_text`` / ``overlay.insert_hidden_text``.
5. Always runs in the separate ``"edit-printed"`` mode with mandatory XMP provenance
   logging and mandatory incremental saving (original revision always preserved).
"""

from __future__ import annotations

import math
import os
import re
import tempfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFont

from . import erase, fonts, inspector, ocr, overlay, pdfsec, provenance
from .geometry import (
    Placement,
    PixelRect,
    displayed_to_pixel_matrix,
    page_box,
    pixel_center_matrix,
    pixel_to_pixel_matrix,
    placements,
    rect_from_displayed,
    rect_to_displayed,
)

MODE_NAME = "edit-printed"
HEIGHT_TOLERANCE = 0.10  # ±10% height match for same-page clone candidates
_CJK_TO_CAP = 0.72 / 0.86  # typical Latin cap-height / Hangul em-height ratio
_HANGUL_BELOW_BASELINE = 0.08  # typical Hangul bottom drop below Latin baseline (fraction of Hangul height)
PAGE_MARGIN_PT = 18.0
MIN_CONDENSE_X = 0.70
MIN_SIZE_SCALE = 0.85
MIN_EXTENDED_CONDENSE_X = 0.50
MIN_EXTENDED_SIZE_SCALE = 0.65
MIN_WIDTH_RATIO = MIN_EXTENDED_CONDENSE_X * MIN_EXTENDED_SIZE_SCALE  # 0.325 (extended condense + size floor)

_PUNCT_CHARS = set(".,-·:;~'\"`")
_DESCENDER_LATIN = set("gjpqy")
_NO_DESCENDER_LATIN = set("acehkmnorsuvwxz")


# ------------------------------------------------------------------ data models (ephemeral per edit)
@dataclass(frozen=True)
class _CharBox:
    """One character occurrence discovered on the current page (ephemeral)."""

    char: str
    bbox_disp: pymupdf.Rect
    origin_disp: pymupdf.Point
    advance_pt: float
    has_baseline: bool
    source: str  # "text_layer" | "ocr"
    confidence: float
    span_id: int
    line_id: int


@dataclass
class _SegmentedGlyph:
    """Segmented ink matte and geometry extracted from one character occurrence."""

    alpha: np.ndarray  # float32 (H, W) in [0, 1]
    gx0: int  # crop left in upright image coords
    gy0: int  # crop top in upright image coords
    core_x0: int
    core_y0: int
    core_x1: int
    core_y1: int
    ink_color: np.ndarray  # float32 (C,)
    paper_color: np.ndarray  # float32 (C,)

    @property
    def core_w(self) -> int:
        return self.core_x1 - self.core_x0

    @property
    def core_h(self) -> int:
        return self.core_y1 - self.core_y0


@dataclass
class _GlyphPlan:
    """One character scheduled to be composited into the erased target region."""

    char: str
    source: str  # "cloned" | "rendered" | "space"
    alpha: np.ndarray | None  # float32 (H, W) in [0, 1] at destination upright pixel scale
    core_left: int  # x offset of core ink inside alpha
    core_w: int
    dy_top: float  # offset from target baseline_px to top of alpha crop
    advance_px: float
    ink_color: np.ndarray | None  # float32 (C,)
    source_bbox_unrot: list[float] | None = None
    distance_pt: float | None = None
    font_name: str | None = None


@dataclass
class _UprightImage:
    """View of one decoded page image aligned to displayed reading order.

    For axis-aligned placements (0/90/180/270 deg rotations and flips), ``upright`` is
    a zero-copy NumPy view (or inverted working copy for SMask) so edits map 1-to-1
    back to raw image pixels with zero resampling blur.
    """

    placement: Placement
    raw: np.ndarray  # (H, W, C) uint8 in PDF decoded polarity
    work: np.ndarray  # (H, W, C) uint8 with ink dark / paper bright
    upright: np.ndarray | None  # view into work when axis_aligned else None
    m_d2i: pymupdf.Matrix  # displayed pts -> raw pixels
    m_d2u: pymupdf.Matrix  # displayed pts -> upright pixels (scale + offset)
    sx: float  # upright pixels per displayed pt (x)
    sy: float  # upright pixels per displayed pt (y)
    bilevel: bool
    inverted_mask: bool
    axis_aligned: bool
    is_mask: bool = False
    dirty: bool = False

    def disp_to_upright(self, rect_disp: pymupdf.Rect) -> tuple[float, float, float, float]:
        p0 = pymupdf.Point(rect_disp.x0, rect_disp.y0) * self.m_d2u
        p1 = pymupdf.Point(rect_disp.x1, rect_disp.y1) * self.m_d2u
        return min(p0.x, p1.x), min(p0.y, p1.y), max(p0.x, p1.x), max(p0.y, p1.y)

    def upright_to_disp_rect(self, x0: float, y0: float, x1: float, y1: float) -> pymupdf.Rect:
        inv = ~self.m_d2u
        p0 = pymupdf.Point(x0, y0) * inv
        p1 = pymupdf.Point(x1, y1) * inv
        return pymupdf.Rect(min(p0.x, p1.x), min(p0.y, p1.y), max(p0.x, p1.x), max(p0.y, p1.y))

    def upright_size(self) -> tuple[int, int]:
        if self.upright is not None:
            return self.upright.shape[1], self.upright.shape[0]
        h, w = self.work.shape[:2]
        return w, h

    def crop_upright(self, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
        """Return an (y1-y0, x1-x0, C) uint8 upright crop."""
        if self.upright is not None:
            return self.upright[y0:y1, x0:x1].copy()
        # General non-axis-aligned placement: warp from raw work pixels into upright patch.
        m_u2i = ~self.m_d2u * self.m_d2i
        m_patch = pymupdf.Matrix(1, 0, 0, 1, x0, y0) * m_u2i
        mc = pixel_center_matrix(m_patch)
        # warpAffine with WARP_INVERSE_MAP takes dst -> src.
        m23 = np.array([[mc.a, mc.c, mc.e], [mc.b, mc.d, mc.f]], dtype=np.float64)
        w, h = max(1, x1 - x0), max(1, y1 - y0)
        flags = (cv2.INTER_NEAREST if self.bilevel else cv2.INTER_LINEAR) | cv2.WARP_INVERSE_MAP
        warped = cv2.warpAffine(
            self.work, m23, (w, h), flags=flags, borderMode=cv2.BORDER_REPLICATE,
        )
        if warped.ndim == 2:
            warped = warped[..., None]
        return warped

    def sync_work_to_raw(self) -> None:
        if self.inverted_mask:
            self.raw[...] = (255 - self.work).astype(np.uint8)
        elif self.work is not self.raw:
            self.raw[...] = self.work


# ------------------------------------------------------------------ character classes
def _is_cjk(ch: str) -> bool:
    cp = ord(ch)
    return (
        0xAC00 <= cp <= 0xD7AF  # Hangul syllables
        or 0x1100 <= cp <= 0x11FF  # Hangul Jamo
        or 0x3130 <= cp <= 0x318F  # Hangul Compatibility Jamo
        or 0x4E00 <= cp <= 0x9FFF  # CJK Unified Ideographs
    )


def _is_latin_cap(ch: str) -> bool:
    return ch.isdigit() or ("A" <= ch <= "Z")


def _is_full_height(ch: str) -> bool:
    return _is_latin_cap(ch) or _is_cjk(ch)


def _is_baseline_anchor(ch: str) -> bool:
    """Characters whose ink bottom sits directly on the typographic baseline."""
    return ch.isdigit() or ("A" <= ch <= "Z") or ch in _NO_DESCENDER_LATIN


def _char_category(ch: str) -> str:
    if ch.isspace():
        return "space"
    if ch.isdigit():
        return "digit"
    if ch in _PUNCT_CHARS:
        return "punct"
    if _is_cjk(ch):
        return "cjk"
    return "latin"


# ------------------------------------------------------------------ image helpers
def _mrc_mask_info(doc: pymupdf.Document, xref: int) -> tuple[str | None, int | None]:
    sm_t, sm_v = doc.xref_get_key(xref, "SMask")
    if sm_t == "xref":
        return "smask", int(sm_v.split()[0])
    m_t, m_v = doc.xref_get_key(xref, "Mask")
    if m_t == "xref":
        return "mask", int(m_v.split()[0])
    _, im_v = doc.xref_get_key(xref, "ImageMask")
    if im_v == "true":
        return "imagemask", xref
    return None, None


def _resolve_scan_placement(
    doc: pymupdf.Document,
    imgs: list[Placement],
) -> tuple[Placement, Placement, int | None, str | None, bool, bool, list[Placement]]:
    """Resolve the editable raster placement (handling true MRC masks vs opaque clipping masks)."""
    top_p = imgs[-1]
    mask_kind, mask_xref = _mrc_mask_info(doc, top_p.xref)
    if mask_kind is not None and mask_xref is not None:
        m_raw = overlay.decode_pixels(doc, mask_xref)
        # An explicit PDF /Mask with >70% opaque (0) pixels is a page/clipping mask over a
        # full raster scan in top_p (e.g. kr-form-17), NOT a sparse MRC foreground text mask.
        if mask_kind == "mask" and float((m_raw < 128).mean()) > 0.70:
            return top_p, top_p, None, None, False, False, []
        mh, mw = m_raw.shape[:2]
        target_p = Placement(
            xref=mask_xref, width=mw, height=mh, matrix=top_p.matrix, bbox=top_p.bbox, seq=top_p.seq
        )
        parent_xref = top_p.xref if mask_kind in ("smask", "mask") else None
        inverted_mask = mask_kind == "smask"
        bgs = [q for q in imgs[:-1] if q.xref not in (mask_xref, parent_xref)]
        is_mask = mask_kind in ("smask", "mask")
        return top_p, target_p, parent_xref, mask_kind, inverted_mask, is_mask, bgs
    return top_p, top_p, None, None, False, False, []


def _build_upright_image(
    doc: pymupdf.Document,
    page: pymupdf.Page,
    placement: Placement,
    *,
    is_mask: bool = False,
    inverted_mask: bool = False,
) -> _UprightImage:
    _, bpc = doc.xref_get_key(placement.xref, "BitsPerComponent")
    _, imask = doc.xref_get_key(placement.xref, "ImageMask")
    raw = overlay.decode_pixels(doc, placement.xref)
    bilevel = bpc == "1" or imask == "true"
    work = (255 - raw).astype(np.uint8) if inverted_mask else raw
    m = displayed_to_pixel_matrix(page, placement)
    h, w = work.shape[:2]

    if abs(m.b) < 1e-6 and abs(m.c) < 1e-6:
        view = work
        if m.d < 0:
            view = view[::-1, :]
            ey = h - m.f
        else:
            ey = m.f
        if m.a < 0:
            view = view[:, ::-1]
            ex = w - m.e
        else:
            ex = m.e
        sx, sy = abs(m.a), abs(m.d)
        m_d2u = pymupdf.Matrix(sx, 0, 0, sy, ex, ey)
        return _UprightImage(
            placement=placement, raw=raw, work=work, upright=view,
            m_d2i=m, m_d2u=m_d2u, sx=sx, sy=sy,
            bilevel=bilevel, inverted_mask=inverted_mask, axis_aligned=True, is_mask=is_mask,
        )

    if abs(m.a) < 1e-6 and abs(m.d) < 1e-6:
        # ix = c * y_disp + e (axis 0 after swapaxes, len W); iy = b * x_disp + f (axis 1, len H)
        view = work.swapaxes(0, 1)
        if m.c < 0:
            view = view[::-1, :]
            ey = w - m.e
        else:
            ey = m.e
        if m.b < 0:
            view = view[:, ::-1]
            ex = h - m.f
        else:
            ex = m.f
        sx, sy = abs(m.b), abs(m.c)
        m_d2u = pymupdf.Matrix(sx, 0, 0, sy, ex, ey)
        return _UprightImage(
            placement=placement, raw=raw, work=work, upright=view,
            m_d2i=m, m_d2u=m_d2u, sx=sx, sy=sy,
            bilevel=bilevel, inverted_mask=inverted_mask, axis_aligned=True, is_mask=is_mask,
        )

    # Oblique (non-axis-aligned) placement: work in displayed-scaled upright pixel coords.
    sx = math.hypot(m.a, m.b)
    sy = math.hypot(m.c, m.d)
    m_d2u = pymupdf.Matrix(sx, 0, 0, sy, 0.0, 0.0)
    return _UprightImage(
        placement=placement, raw=raw, work=work, upright=None,
        m_d2i=m, m_d2u=m_d2u, sx=sx, sy=sy,
        bilevel=bilevel, inverted_mask=inverted_mask, axis_aligned=False, is_mask=is_mask,
    )


def _assign_lines(chars: list[_CharBox]) -> list[_CharBox]:
    """Group characters on the same horizontal reading line into shared line_ids."""
    if not chars:
        return []
    indexed = sorted(enumerate(chars), key=lambda it: (it[1].bbox_disp.y0 + it[1].bbox_disp.y1) * 0.5)
    line_ids = [0] * len(chars)
    cur_line = 0
    cur_cy = (indexed[0][1].bbox_disp.y0 + indexed[0][1].bbox_disp.y1) * 0.5
    cur_h = max(1.0, indexed[0][1].bbox_disp.height)
    for orig_idx, cb in indexed:
        cy = (cb.bbox_disp.y0 + cb.bbox_disp.y1) * 0.5
        ch_h = max(1.0, cb.bbox_disp.height)
        if abs(cy - cur_cy) > 0.55 * max(cur_h, ch_h):
            cur_line += 1
            cur_cy = cy
            cur_h = ch_h
        else:
            cur_cy = 0.7 * cur_cy + 0.3 * cy
            cur_h = max(cur_h, ch_h)
        line_ids[orig_idx] = cur_line
    return [
        _CharBox(
            char=cb.char, bbox_disp=cb.bbox_disp, origin_disp=cb.origin_disp,
            advance_pt=cb.advance_pt, has_baseline=cb.has_baseline, source=cb.source,
            confidence=cb.confidence, span_id=cb.span_id, line_id=line_ids[i],
        )
        for i, cb in enumerate(chars)
    ]


def _text_layer_chars(page: pymupdf.Page, spans: list[inspector.Span]) -> list[_CharBox]:
    """Extract hidden/OCR character boxes from the page's PDF text layer."""
    rot = page.rotation_matrix
    out: list[_CharBox] = []
    span_id = 0
    for sp in spans:
        if sp.visibility == "visible":
            continue
        span_entries: list[tuple[str, pymupdf.Rect, pymupdf.Point]] = []
        for ch, origin, box in sp.chars:
            if ch.isspace():
                continue
            r_disp = rect_to_displayed(page, pymupdf.Rect(box))
            if r_disp.is_empty or r_disp.width <= 0 or r_disp.height <= 0:
                continue
            o_disp = pymupdf.Point(origin) * rot
            span_entries.append((ch, r_disp, o_disp))
        if not span_entries:
            continue

        for i, (ch, r_disp, o_disp) in enumerate(span_entries):
            if i + 1 < len(span_entries):
                nxt_x = span_entries[i + 1][2].x
                adv = nxt_x - o_disp.x
                if not (0.25 * r_disp.width <= adv <= 3.0 * max(r_disp.width, r_disp.height)):
                    adv = r_disp.width
            else:
                adv = r_disp.width
            out.append(
                _CharBox(
                    char=ch, bbox_disp=r_disp, origin_disp=o_disp,
                    advance_pt=float(adv), has_baseline=True, source="text_layer",
                    confidence=1.0, span_id=span_id, line_id=0,
                )
            )
        span_id += 1
    return _assign_lines(out)


def _quad_bbox(quad: Any) -> tuple[float, float, float, float]:
    xs = [float(pt[0]) for pt in quad]
    ys = [float(pt[1]) for pt in quad]
    return min(xs), min(ys), max(xs), max(ys)


def _ocr_chars(page: pymupdf.Page, *, dpi: int = 200) -> list[_CharBox]:
    """Run local offline RapidOCR on ``page`` (only when installed + models present) for single-char boxes."""
    if not ocr.available():
        return []
    scale = min(float(dpi) / 72.0, ocr._MAX_RENDER_SIDE / max(page.rect.width, page.rect.height, 1.0))
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csRGB, alpha=False)
    if pix.width <= 0 or pix.height <= 0:
        return []
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)[:, :, ::-1].copy()
    with ocr._INFERENCE_LOCK:
        engine = ocr._get_engine()
        if engine is None:
            return []
        try:
            res = engine(img)
        finally:
            ocr._schedule_idle_release()
    txts = getattr(res, "txts", None)
    boxes = getattr(res, "boxes", None)
    word_results = getattr(res, "word_results", None) or ()
    if not txts or boxes is None or len(boxes) == 0:
        return []

    disp_box = pymupdf.Rect(0, 0, page.rect.width, page.rect.height)
    out: list[_CharBox] = []
    span_id = 0
    for idx, (quad, txt) in enumerate(zip(boxes, txts)):
        txt_s = str(txt or "").strip()
        if not txt_s:
            continue
        char_items = word_results[idx] if idx < len(word_results) else None
        items: list[tuple[str, float, pymupdf.Rect]] = []
        if char_items:
            for item in char_items:
                if not (isinstance(item, (tuple, list)) and len(item) >= 3 and item[2] is not None):
                    continue
                ch = str(item[0])
                if not ch or ch.isspace():
                    continue
                conf = float(item[1]) if item[1] is not None else 0.8
                x0, y0, x1, y1 = _quad_bbox(item[2])
                r = pymupdf.Rect(x0 / scale, y0 / scale, x1 / scale, y1 / scale) & disp_box
                if r.is_empty:
                    continue
                items.append((ch, conf, r))
        if not items:
            # Proportional fallback along the line quad.
            lx0, ly0, lx1, ly1 = _quad_bbox(quad)
            weights = [0.5 if c.isascii() else 1.0 for c in txt_s]
            tot = sum(weights) or 1.0
            acc = 0.0
            for ch, wt in zip(txt_s, weights):
                cx0 = lx0 + (lx1 - lx0) * (acc / tot)
                acc += wt
                cx1 = lx0 + (lx1 - lx0) * (acc / tot)
                if ch.isspace():
                    continue
                r = pymupdf.Rect(cx0 / scale, ly0 / scale, cx1 / scale, ly1 / scale) & disp_box
                if not r.is_empty:
                    items.append((ch, 0.75, r))

        for i, (ch, conf, r) in enumerate(items):
            if i + 1 < len(items):
                adv = items[i + 1][2].x0 - r.x0
                if not (0.25 * r.width <= adv <= 2.5 * max(r.width, r.height)):
                    adv = r.width
            else:
                adv = r.width
            out.append(
                _CharBox(
                    char=ch, bbox_disp=r,
                    origin_disp=pymupdf.Point(r.x0, r.y1 - 0.16 * r.height),
                    advance_pt=float(adv), has_baseline=False, source="ocr",
                    confidence=conf, span_id=span_id, line_id=0,
                )
            )
        span_id += 1
    return _assign_lines(out)


# ------------------------------------------------------------------ ink segmentation & matting
def _estimate_paper(crop: np.ndarray, cmyk: bool) -> np.ndarray:
    flat = crop.reshape(-1, crop.shape[2]).astype(np.float32)
    light = np.percentile(flat, 10 if cmyk else 90, axis=0).astype(np.float32)
    # The perimeter is less likely to be dominated by a bold letter. On
    # coloured stock retain the measured RGB instead of whitening each channel.
    rim = np.concatenate((crop[0], crop[-1], crop[:, 0], crop[:, -1]))
    color = np.median(rim, axis=0)
    if np.max(np.abs(light - color)) > 20 or (color.max() > 110 if cmyk else color.min() < 145):
        return color.astype(np.float32)
    return light


def _set_scan_polarity(uimg: _UprightImage, box) -> None:
    """Composite white ink on dark bilevel stock before the original 1-bit encoder."""
    if uimg.bilevel and not (uimg.is_mask or uimg.inverted_mask):
        coords = uimg.disp_to_upright(box)
        w, h = uimg.upright_size()
        x0, y0, x1, y1 = (int(np.clip(v, 0, end)) for v, end in zip(coords, (w, h, w, h)))
        if x1 > x0 and y1 > y0 and _estimate_paper(uimg.crop_upright(x0, y0, x1, y1), False)[0] < 128:
            uimg.bilevel = False


def needs_local_scan_edit(page: pymupdf.Page, rect) -> bool:
    """Keep shifts off native neighbours and textured or reverse-contrast backgrounds."""
    if any(s.visibility == "visible" and s.text.strip() for s in inspector.text_spans(page)):
        return True
    box = rect_to_displayed(page, pymupdf.Rect(rect)) & page.rect
    if box.is_empty:
        return False
    scale = min(2., 256 / max(box.width, box.height))
    pix = page.get_pixmap(clip=box, matrix=pymupdf.Matrix(scale, scale), alpha=False)
    crop = np.frombuffer(pix.samples_mv, np.uint8).reshape(pix.height, pix.width, 3)
    if not crop.size:
        return False
    paper = _estimate_paper(crop, False)
    light = np.percentile(crop.reshape(-1, 3), 95, axis=0)
    return bool(paper.min() < 145 or np.any(light > paper + 25))


def _ink_darkness(crop: np.ndarray, paper: np.ndarray, cmyk: bool) -> np.ndarray:
    """Measure ink contrast in the source channels for either print polarity."""
    return np.max(np.abs(crop.astype(np.float32) - paper), axis=2)


def _segment_glyph(uimg: _UprightImage, cb: _CharBox) -> _SegmentedGlyph | None:
    """Segment one glyph's connected components inside ``cb`` and build a soft alpha matte."""
    x0, y0, x1, y1 = uimg.disp_to_upright(cb.bbox_disp)
    bw, bh = x1 - x0, y1 - y0
    if bw < 2.0 or bh < 3.0:
        return None
    img_w, img_h = uimg.upright_size()
    pad_x = max(3, int(round(0.28 * bw)))
    pad_top = max(4, int(round(0.38 * bh)))
    pad_bot = max(4, int(round(0.28 * bh)))
    px0 = max(0, int(math.floor(x0)) - pad_x)
    py0 = max(0, int(math.floor(y0)) - pad_top)
    px1 = min(img_w, int(math.ceil(x1)) + pad_x)
    py1 = min(img_h, int(math.ceil(y1)) + pad_bot)
    if px1 - px0 < 3 or py1 - py0 < 3:
        return None

    crop = uimg.crop_upright(px0, py0, px1, py1)
    n_ch = crop.shape[2]
    cmyk = n_ch == 4

    if uimg.bilevel:
        ink_mask = crop[..., 0] < 128
        paper = np.full(n_ch, 255.0, np.float32)
        darkness = ink_mask.astype(np.float32) * 255.0
    else:
        paper = _estimate_paper(crop, cmyk)
        darkness = _ink_darkness(crop, paper, cmyk)
        nz = darkness[darkness > 10.0]
        if nz.size < 2:
            return None
        peak = float(np.percentile(nz, 90))
        if peak < 20.0:
            return None
        thresh = max(18.0, min(80.0, 0.25 * peak))
        ink_mask = darkness > thresh

    if not ink_mask.any():
        return None

    n_cc, labels, stats, centroids = cv2.connectedComponentsWithStats(ink_mask.astype(np.uint8), connectivity=8)
    roi_h, roi_w = ink_mask.shape
    kept_ids: list[int] = []
    min_area = 1 if cb.char in (".", ",", "'", "`", "·") else 2
    max_comp_w = max(bw * 2.1, bh * 2.2)
    max_comp_h = max(bh * 2.1, 20.0)

    for k in range(1, n_cc):
        area = int(stats[k, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        cw = int(stats[k, cv2.CC_STAT_WIDTH])
        ch_h = int(stats[k, cv2.CC_STAT_HEIGHT])
        cl = int(stats[k, cv2.CC_STAT_LEFT])
        ct = int(stats[k, cv2.CC_STAT_TOP])
        # Reject table rules, box borders, and solid redaction bars spanning the ROI.
        if cw > max_comp_w or ch_h > max_comp_h:
            continue
        if cw >= roi_w - 1 and ch_h <= max(4, int(round(0.16 * bh))):
            continue
        if cw >= max(10, int(0.85 * roi_w)) and cw >= 2.2 * ch_h and area >= 0.70 * cw * ch_h:
            continue
        if ch_h >= roi_h - 1 and cw <= max(4, int(round(0.16 * bw))):
            continue

        cx = centroids[k][0] + px0
        cy = centroids[k][1] + py0
        if not (x0 - 1.5 <= cx <= x1 + 1.5):
            continue
        if not (y0 - max(2.0, 0.20 * bh) <= cy <= y1 + max(2.0, 0.20 * bh)):
            continue
        comp_ys, comp_xs = np.nonzero(labels == k)
        in_x = float(((comp_xs + px0 >= x0 - 1.5) & (comp_xs + px0 <= x1 + 1.5)).mean())
        in_y = float(((comp_ys + py0 >= y0 - 1.5) & (comp_ys + py0 <= y1 + 1.5)).mean())
        if in_x < 0.55 or in_y < 0.55:
            continue
        kept_ids.append(k)

    if not kept_ids:
        return None

    # Drop detached border/bleed pieces that sit far above/below the primary glyph stroke.
    if len(kept_ids) > 1:
        main_k = max(kept_ids, key=lambda k: int(stats[k, cv2.CC_STAT_AREA]))
        mt = int(stats[main_k, cv2.CC_STAT_TOP])
        mb = mt + int(stats[main_k, cv2.CC_STAT_HEIGHT])
        mh = max(1, mb - mt)
        mw = int(stats[main_k, cv2.CC_STAT_WIDTH])
        pruned: list[int] = [main_k]
        for k in kept_ids:
            if k == main_k:
                continue
            kt = int(stats[k, cv2.CC_STAT_TOP])
            kb = kt + int(stats[k, cv2.CC_STAT_HEIGHT])
            kh = max(1, kb - kt)
            vgap = max(kt - mb, mt - kb, 0)
            if vgap >= 2 and kh <= max(6, int(0.30 * mh)) and mw > 0.45 * mh:
                continue
            if max(mb, kb) - min(mt, kt) > max(int(round(1.45 * mh)), int(round(1.15 * bh))):
                continue
            pruned.append(k)
        kept_ids = pruned

    kept = np.isin(labels, kept_ids)
    ys, xs = np.nonzero(kept)
    cy0, cy1 = int(ys.min()), int(ys.max()) + 1
    cx0, cx1 = int(xs.min()), int(xs.max()) + 1
    comb_w = cx1 - cx0
    comb_h = cy1 - cy0

    # Reject merged double-character blobs or frame-polluted blobs for single narrow ASCII characters.
    if cb.char.isascii() and not cb.char.isspace():
        if comb_w > max(bw * 1.65, bh * 1.35):
            return None
        if bh >= 16.0 and comb_h > 1.30 * bh:
            return None
        if cb.char in (".", ",", "-", "·") and bh >= 14.0 and comb_h > 0.65 * bh:
            return None

    other = ink_mask & ~kept
    if uimg.bilevel:
        alpha = kept[cy0:cy1, cx0:cx1].astype(np.float32)
        ink_col = np.zeros(n_ch, np.float32)
        return _SegmentedGlyph(
            alpha=alpha, gx0=px0 + cx0, gy0=py0 + cy0,
            core_x0=px0 + cx0, core_y0=py0 + cy0,
            core_x1=px0 + cx1, core_y1=py0 + cy1,
            ink_color=ink_col, paper_color=paper,
        )

    # Expand by 1-2 px to capture antialiased edges and scan blur without pulling in neighbor ink.
    dil_r = 1 if bh < 24.0 else 2
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dil_r + 1, 2 * dil_r + 1))
    support = cv2.dilate(kept.astype(np.uint8), kernel) > 0
    if other.any():
        dist_kept = cv2.distanceTransform((~kept).astype(np.uint8), cv2.DIST_L2, 3)
        dist_other = cv2.distanceTransform((~other).astype(np.uint8), cv2.DIST_L2, 3)
        support &= dist_kept <= dist_other

    # Clean paper estimate excludes all dilated ink in the ROI.
    all_dil = cv2.dilate(ink_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    clean = ~all_dil
    crop_f = crop.astype(np.float32)
    if int(clean.sum()) >= 12:
        src_paper = np.median(crop_f[clean], axis=0).astype(np.float32)
    else:
        src_paper = paper

    # Estimate solid ink color from the darkest quartile of the glyph core.
    core_dark = darkness[kept]
    cutoff = float(np.percentile(core_dark, 75))
    dark_core = kept & (darkness >= cutoff)
    if not dark_core.any():
        dark_core = kept
    src_ink = np.median(crop_f[dark_core], axis=0).astype(np.float32)

    vec = src_ink - src_paper
    denom = float(np.dot(vec, vec))
    if denom < 16.0:
        return None

    # Linear alpha matte: P = (1 - a) * paper + a * ink.
    proj = np.tensordot(crop_f - src_paper[None, None, :], vec, axes=([2], [0])) / denom
    if int(clean.sum()) >= 12:
        bg_proj = np.abs(proj[clean])
        noise_sigma = max(0.02, min(0.09, float(np.median(bg_proj)) * 1.4826))
    else:
        noise_sigma = 0.04
    lo = min(0.14, 2.5 * noise_sigma)
    alpha_full = np.clip((proj - lo) / max(1.0 - lo, 0.25), 0.0, 1.0).astype(np.float32)
    alpha_full[~support] = 0.0

    ays, axs = np.nonzero(alpha_full > 0.02)
    if ays.size == 0:
        return None
    sy0, sy1 = int(ays.min()), int(ays.max()) + 1
    sx0, sx1 = int(axs.min()), int(axs.max()) + 1
    return _SegmentedGlyph(
        alpha=alpha_full[sy0:sy1, sx0:sx1].copy(),
        gx0=px0 + sx0, gy0=py0 + sy0,
        core_x0=px0 + cx0, core_y0=py0 + cy0,
        core_x1=px0 + cx1, core_y1=py0 + cy1,
        ink_color=src_ink, paper_color=src_paper,
    )


def _segment_region_components(
    uimg: _UprightImage,
    ux0: int,
    uy0: int,
    ux1: int,
    uy1: int,
) -> tuple[float | None, float | None, np.ndarray | None, np.ndarray]:
    """Measure baseline, cap height, ink color, and paper color directly from ink inside a pixel rect."""
    crop = uimg.crop_upright(ux0, uy0, ux1, uy1)
    n_ch = crop.shape[2]
    cmyk = n_ch == 4
    rh, rw = crop.shape[:2]
    if rh < 3 or rw < 3:
        return None, None, None, np.full(n_ch, 0.0 if cmyk else 245.0, np.float32)

    if uimg.bilevel:
        ink_mask = crop[..., 0] < 128
        paper = np.full(n_ch, 255.0, np.float32)
        darkness = ink_mask.astype(np.float32) * 255.0
    else:
        paper = _estimate_paper(crop, cmyk)
        darkness = _ink_darkness(crop, paper, cmyk)
        nz = darkness[darkness > 10.0]
        if nz.size < 4:
            return None, None, None, paper
        peak = float(np.percentile(nz, 90))
        if peak < 20.0:
            return None, None, None, paper
        ink_mask = darkness > max(18.0, min(80.0, 0.25 * peak))

    if not ink_mask.any():
        return None, None, None, paper

    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(ink_mask.astype(np.uint8), connectivity=8)
    comp_boxes: list[tuple[int, int, int, int]] = []
    frame_boxes: list[tuple[int, int, int, int]] = []
    glyph_mask = np.zeros_like(ink_mask)
    for k in range(1, n_cc):
        area = int(stats[k, cv2.CC_STAT_AREA])
        cl = int(stats[k, cv2.CC_STAT_LEFT])
        ct = int(stats[k, cv2.CC_STAT_TOP])
        cw = int(stats[k, cv2.CC_STAT_WIDTH])
        ch_h = int(stats[k, cv2.CC_STAT_HEIGHT])
        if area < 4:
            continue
        # Reject horizontal rules and full-width solid redaction/frame bars.
        if cw >= max(12, int(0.80 * rw)) and (
            ch_h <= max(4, int(0.22 * rh)) or area >= 0.78 * cw * ch_h
        ):
            continue
        if ch_h >= rh - 1 and cw <= max(4, int(0.18 * rw)):
            continue
        box = (ux0 + cl, uy0 + ct, ux0 + cl + cw, uy0 + ct + ch_h)
        if rh > 24 and ch_h >= int(0.92 * rh):
            frame_boxes.append(box)
            continue
        comp_boxes.append(box)
        glyph_mask |= labels == k

    if not comp_boxes and frame_boxes:
        comp_boxes = frame_boxes

    # Group horizontally overlapping AND vertically adjacent strokes into characters/syllables
    # (e.g. Hangul jamo or 'i' dots), without gluing detached speckles or adjacent-line bleed.
    # Process larger primary strokes first so tiny noise dots cannot snowball into clusters.
    comp_boxes.sort(key=lambda b: -((b[2] - b[0]) * (b[3] - b[1])))
    merged_chars: list[tuple[int, int, int, int]] = []
    for bx0, by0, bx1, by1 in comp_boxes:
        bw = bx1 - bx0
        bh = by1 - by0
        b_edge = rh > 24 and (by0 <= uy0 + 1 or by1 >= uy1 - 1)
        best_i = -1
        best_vgap = 10**9
        for i, (px0, py0, px1, py1) in enumerate(merged_chars):
            ov_x = min(px1, bx1) - max(px0, bx0)
            if ov_x <= 0:
                continue
            pw = px1 - px0
            ph = py1 - py0
            if ov_x < max(1, int(round(0.35 * min(pw, bw)))):
                continue
            p_edge = rh > 24 and (py0 <= uy0 + 1 or py1 >= uy1 - 1)
            vgap = max(by0 - py1, py0 - by1, 0)
            max_h_pair = max(ph, bh)
            min_h_pair = min(ph, bh)
            # Never merge adjacent-line/border bleed touching the crop edge onto an interior glyph.
            if b_edge != p_edge:
                continue
            # Never attach tiny detached scanner specks onto a full glyph (keep thin-stem i/j dots).
            tall_w = pw if ph >= bh else bw
            if vgap >= 2 and min_h_pair <= max(7, int(round(0.35 * max_h_pair))) and tall_w > 0.45 * max_h_pair:
                continue
            if vgap > max(2, int(round(0.16 * max_h_pair))):
                continue
            comb_h = max(py1, by1) - min(py0, by0)
            if comb_h > min(int(round(1.75 * max_h_pair)), int(round(0.85 * rh))):
                continue
            if rh > 24 and comb_h >= int(0.92 * rh):
                continue
            if vgap < best_vgap:
                best_vgap = vgap
                best_i = i
        if best_i >= 0:
            px0, py0, px1, py1 = merged_chars[best_i]
            merged_chars[best_i] = (min(px0, bx0), min(py0, by0), max(px1, bx1), max(py1, by1))
        else:
            merged_chars.append((bx0, by0, bx1, by1))

    ink_color = None
    if glyph_mask.any():
        if uimg.bilevel:
            ink_color = np.zeros(n_ch, np.float32)
        else:
            gd = darkness[glyph_mask]
            cut = float(np.percentile(gd, 75))
            core = glyph_mask & (darkness >= cut)
            ink_color = np.median(crop.astype(np.float32)[core if core.any() else glyph_mask], axis=0).astype(np.float32)

    # Candidate tuples: (height, bottom_y, center_y, top_y, bot_y)
    all_cands = [
        (float(b[3] - b[1]), float(b[3]), 0.5 * (b[1] + b[3]), b[1], b[3])
        for b in merged_chars
        if (b[3] - b[1]) >= max(5, int(0.18 * rh))
    ]
    if rh > 24:
        non_frame = [c for c in all_cands if c[0] < 0.92 * rh]
        if non_frame:
            all_cands = non_frame
    # Ignore edge bleed from adjacent lines/columns when the crop center has >=2 glyph candidates.
    if len(all_cands) >= 3:
        band_lo = uy0 + 0.15 * rh
        band_hi = uy1 - 0.15 * rh
        central = [c for c in all_cands if band_lo <= c[2] <= band_hi]
        if len(central) >= 2:
            all_cands = central
    # Reject isolated anomalous tall outliers BEFORE height thresholding so one tall edge
    # component cannot discard a whole row of small digits (e.g. 6-7 px digits + one 20 px bar).
    all_cands.sort(key=lambda c: c[0])
    while len(all_cands) >= 4:
        top_c = all_cands[-1]
        sec_h = all_cands[-2][0]
        touches_edge = top_c[3] <= uy0 + 1 or top_c[4] >= uy1 - 1
        if top_c[0] > 1.65 * sec_h or (touches_edge and top_c[0] > 1.40 * sec_h):
            all_cands.pop()
        else:
            break
    preferred = [c for c in all_cands if c[0] >= max(5, int(0.28 * rh))]
    chosen = preferred if (len(preferred) >= 2 or len(all_cands) < 3) else all_cands
    if not chosen:
        return None, None, ink_color, paper
    max_h = max(c[0] for c in chosen)
    tall = [c for c in chosen if c[0] >= 0.65 * max_h]
    cap_h = float(np.median([c[0] for c in tall]))
    base_y = float(np.median([c[1] for c in tall]))
    return base_y, cap_h, ink_color, paper


# ------------------------------------------------------------------ fallback glyph rendering
def _load_pil_font(font_file: str, size_px: int) -> ImageFont.FreeTypeFont:
    """Load a Pillow FreeType face from a font file path or bundled `.ttf.xz` asset."""
    return ImageFont.truetype(fonts._source(font_file), max(1, int(size_px)))


def _calibrate_pil_font(
    font_file: str,
    target_cap_h_px: float,
    *,
    target_cjk_h_px: float | None = None,
    sample_text: str = "",
) -> ImageFont.FreeTypeFont:
    """Pick a Pillow pixel font size matching the measured cap/CJK height."""
    use_cjk = target_cjk_h_px is not None and any(_is_cjk(c) for c in sample_text)
    probe_ch = "가" if use_cjk else "0"
    target_h = float(target_cjk_h_px) if use_cjk else float(target_cap_h_px)
    divisor = 0.84 if use_cjk else 0.72
    probe_size = max(8, int(round(target_h / divisor)))
    f = _load_pil_font(font_file, probe_size)
    im = Image.new("L", (max(48, probe_size * 2), max(48, probe_size * 2)), 0)
    d = ImageDraw.Draw(im)
    ox, oy = probe_size // 2, int(round(probe_size * 1.4))
    d.text((ox, oy), probe_ch, font=f, fill=255, anchor="ls")
    ys = np.nonzero(np.asarray(im) > 64)[0]
    if ys.size >= 4:
        probe_h = float(ys.max() - ys.min() + 1)
        if probe_h > 2.0:
            adj = max(6, int(round(probe_size * (target_h / probe_h))))
            if adj != probe_size:
                return _load_pil_font(font_file, adj)
    return f


def _render_fallback_glyph(
    ch: str,
    pil_font: ImageFont.FreeTypeFont,
    font_basename: str,
    *,
    bilevel: bool,
    sx: float,
    sy: float,
    ink_color: np.ndarray,
    digit_adv_px: float | None,
) -> _GlyphPlan:
    """Render one missing character using a matched installed/OFL font, matched to scan blur."""
    adv_nat = float(pil_font.getlength(ch))
    size_est = max(16, int(round(getattr(pil_font, "size", 24))))
    pad = max(12, size_est)
    w = max(32, int(math.ceil(adv_nat)) + 2 * pad)
    h = max(32, size_est * 3)
    ox = float(pad)
    oy = float(int(round(size_est * 1.8)))

    im = Image.new("L", (w, h), 0)
    ImageDraw.Draw(im).text((ox, oy), ch, font=pil_font, fill=255, anchor="ls")
    alpha = np.asarray(im, np.float32) / 255.0

    if bilevel:
        alpha = (alpha >= 0.5).astype(np.float32)
    else:
        sigma = 0.45 * math.sqrt(sx * sy) / (300.0 / 72.0)
        if sigma > 0.2:
            alpha = cv2.GaussianBlur(alpha, (0, 0), sigma)
            alpha = np.clip(alpha, 0.0, 1.0)

    ays, axs = np.nonzero(alpha > 0.02)
    if ays.size == 0:
        return _GlyphPlan(
            char=ch, source="rendered", alpha=None, core_left=0, core_w=0,
            dy_top=0.0, advance_px=max(2.0, adv_nat), ink_color=ink_color,
            font_name=font_basename,
        )
    sy0, sy1 = int(ays.min()), int(ays.max()) + 1
    sx0, sx1 = int(axs.min()), int(axs.max()) + 1
    sub = alpha[sy0:sy1, sx0:sx1].copy()
    core_xs = np.nonzero(sub >= 0.35)[1]
    if core_xs.size:
        c_left = int(core_xs.min())
        c_w = int(core_xs.max()) - c_left + 1
    else:
        c_left, c_w = 0, sub.shape[1]

    adv = adv_nat
    if ch.isdigit() and digit_adv_px is not None and digit_adv_px >= c_w + 1:
        adv = digit_adv_px
    return _GlyphPlan(
        char=ch, source="rendered", alpha=sub, core_left=c_left, core_w=c_w,
        dy_top=float(sy0) - oy, advance_px=max(float(c_w) + 1.0, adv),
        ink_color=ink_color, font_name=font_basename,
    )


# ------------------------------------------------------------------ compositing
def _composite_glyph(
    dst_region: np.ndarray,
    glyph: _GlyphPlan,
    paste_x0: int,
    paste_y0: int,
    *,
    bilevel: bool,
    cmyk: bool,
    dst_paper: np.ndarray,
    fallback_ink: np.ndarray,
) -> None:
    """Alpha-matte one glyph onto ``dst_region`` (float32, clipped to region bounds)."""
    if glyph.alpha is None:
        return
    rh, rw = dst_region.shape[:2]
    gh, gw = glyph.alpha.shape[:2]
    x0 = max(0, paste_x0)
    y0 = max(0, paste_y0)
    x1 = min(rw, paste_x0 + gw)
    y1 = min(rh, paste_y0 + gh)
    if x0 >= x1 or y0 >= y1:
        return
    gx0 = x0 - paste_x0
    gy0 = y0 - paste_y0
    a = glyph.alpha[gy0:gy0 + (y1 - y0), gx0:gx0 + (x1 - x0)]
    if not (a > 0.0).any():
        return
    sub = dst_region[y0:y1, x0:x1]
    if bilevel:
        sub[...] = np.where(a[..., None] >= 0.5, 0.0, sub)
        return
    ink = glyph.ink_color if glyph.ink_color is not None else fallback_ink
    a3 = a[..., None]
    lerp = sub * (1.0 - a3) + ink[None, None, :] * a3
    if cmyk and bool(np.all(ink >= dst_paper - 15.0)):
        sub[...] = np.maximum(sub, lerp)
    elif not cmyk and bool(np.all(ink <= dst_paper + 15.0)):
        # Dark ink on bright paper: never lighten darker underlying table rules.
        sub[...] = np.minimum(sub, lerp)
    else:
        sub[...] = lerp


def _contrast_mrc_foreground(doc, page, parent_xref, placement, rect, dirty_images):
    """Retain the foreground colour when visible against the local MRC background."""
    pr = overlay.inward_pixels(placement, rect)
    if pr.is_empty():
        return
    foreground = overlay.decode_pixels(doc, parent_xref)
    crop = foreground[pr.y0:pr.y1, pr.x0:pr.x1]
    channels = foreground.shape[2]
    clip = rect_to_displayed(page, rect) & page.rect
    pix = page.get_pixmap(clip=clip, colorspace=pymupdf.csGRAY)
    if not pix.width or not pix.height:
        return
    paper = np.median(np.frombuffer(pix.samples_mv, np.uint8))
    ink = 255. - crop[..., 3] if channels == 4 else crop.mean(axis=2)
    if abs(np.median(ink) - paper) >= 48:
        return
    level = 235 if paper < 128 else 30
    color = [0, 0, 0, 255 - level] if channels == 4 else [level] * channels
    quad = overlay.inward_mask(placement, rect, pr)
    np.copyto(crop, np.array(color, np.uint8), where=True if quad is None else quad[..., None])
    dirty_images[parent_xref] = (foreground, False)


def _erase_mrc_backgrounds(
    doc: pymupdf.Document,
    page: pymupdf.Page,
    target_p: Placement,
    rect: pymupdf.Rect,
    pr: PixelRect,
    cleared: np.ndarray,
    bgs: list[Placement],
    seed: int,
    dirty_images: dict[int, tuple[np.ndarray, bool]],
) -> None:
    """Clear colored bleed in MRC background image layers under erased foreground mask strokes."""
    for bg in bgs:
        bpr = overlay.inward_pixels(bg, rect)
        if bpr.is_empty():
            continue
        if bg.xref in dirty_images:
            bg_full = dirty_images[bg.xref][0]
        else:
            bg_full = overlay.decode_pixels(doc, bg.xref)
        bg_er = erase.erase_region(bg_full, (bpr.x0, bpr.y0, bpr.x1, bpr.y1), seed=seed)
        bg_orig_sub = bg_full[bpr.y0:bpr.y1, bpr.x0:bpr.x1]
        bg_er_sub = bg_er[bpr.y0:bpr.y1, bpr.x0:bpr.x1]
        want = (bg_er_sub != bg_orig_sub).any(axis=2)
        if not want.any():
            continue
        bg_quad = overlay.inward_mask(bg, rect, bpr)
        if bg_quad is not None:
            want &= bg_quad
        if cleared.any():
            m_p2b = (
                pymupdf.Matrix(1, 0, 0, 1, pr.x0, pr.y0)
                * pixel_to_pixel_matrix(target_p, bg)
                * pymupdf.Matrix(1, 0, 0, 1, -bpr.x0, -bpr.y0)
            )
            mc = pixel_center_matrix(m_p2b)
            m23 = np.array([[mc.a, mc.c, mc.e], [mc.b, mc.d, mc.f]], dtype=np.float64)
            ratio = max(1, int(math.ceil(max(target_p.width / max(bg.width, 1), target_p.height / max(bg.height, 1)))))
            k_pre = 2 * ratio + 1
            src_u8 = cv2.dilate(cleared.astype(np.uint8) * 255, np.ones((k_pre, k_pre), np.uint8))
            proj = cv2.warpAffine(
                src_u8, m23, (bpr.width, bpr.height),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
            ) > 0
            halo = cv2.dilate(proj.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            _, labels = cv2.connectedComponents(want.astype(np.uint8))
            touch = [int(v) for v in np.unique(labels[halo]) if v > 0]
            keep = np.isin(labels, touch) if touch else np.zeros_like(want)
        else:
            keep = want
        if keep.any():
            np.copyto(bg_full[bpr.y0:bpr.y1, bpr.x0:bpr.x1], bg_er_sub, where=keep[..., None])
            dirty_images[bg.xref] = (bg_full, False)


# ------------------------------------------------------------------ free paper & blank-space helpers
def _binarize_upright_crop(crop: np.ndarray, bilevel: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(ink_mask, darkness, paper_color)`` for an upright scan crop."""
    n_ch = crop.shape[2]
    cmyk = n_ch == 4
    if bilevel:
        ink = crop[..., 0] < 128
        paper = np.full(n_ch, 255.0, np.float32)
        dark = ink.astype(np.float32) * 255.0
        return ink, dark, paper
    paper = _estimate_paper(crop, cmyk)
    dark = _ink_darkness(crop, paper, cmyk)
    nz = dark[dark > 10.0]
    if nz.size < 4:
        return np.zeros(crop.shape[:2], dtype=bool), dark, paper
    peak = float(np.percentile(nz, 90))
    if peak < 20.0:
        return np.zeros(crop.shape[:2], dtype=bool), dark, paper
    thr = max(18.0, min(75.0, 0.25 * peak))
    return dark > thr, dark, paper


def _free_right_limit_px(
    uimg: _UprightImage,
    page: pymupdf.Page,
    ux0: int,
    uy0: int,
    ux1: int,
    uy1: int,
) -> int:
    """Return the rightmost upright pixel x of free paper on the same line (up to cell border / margin - 18 pt)."""
    img_w, img_h = uimg.upright_size()
    line_h = max(8, uy1 - uy0)
    rect_disp = uimg.upright_to_disp_rect(ux0, uy0, ux1, uy1)
    margin_right_disp = max(rect_disp.x1, float(page.rect.width) - PAGE_MARGIN_PT)
    margin_x_px, _, _, _ = uimg.disp_to_upright(
        pymupdf.Rect(margin_right_disp, rect_disp.y0, margin_right_disp, rect_disp.y1)
    )
    limit_x = min(img_w - 1, max(ux1, int(math.floor(margin_x_px))))
    if limit_x <= ux1 + 2:
        return ux1

    # 1. Check vector vertical rules if present.
    rule_pad = max(3, int(round(0.16 * line_h)))
    min_gain = max(3, int(round(0.10 * line_h)))
    ymid = 0.5 * (uy0 + uy1)
    try:
        rot = page.rotation_matrix
        for d in page.get_drawings():
            dr = d.get("rect")
            if dr is None:
                continue
            r_d = pymupdf.Rect(dr) * rot
            if r_d.width <= 3.0 and r_d.height >= 1.2 * rect_disp.height:
                px0, py0, _, py1 = uimg.disp_to_upright(r_d)
                if py0 - 2 <= ymid <= py1 + 2 and px0 >= ux1 - 1:
                    limit_x = min(limit_x, max(ux1, int(round(px0)) - rule_pad))
    except Exception:  # noqa: BLE001
        pass

    if limit_x <= ux1 + 2:
        return ux1

    # 2. Detect pixel-level vertical cell borders spanning above and below this line.
    ext_y0 = max(0, uy0 - int(round(0.9 * line_h)))
    ext_y1 = min(img_h, uy1 + int(round(0.9 * line_h)))
    if ext_y1 - ext_y0 >= max(16, int(1.4 * line_h)):
        vstrip = uimg.crop_upright(ux1, ext_y0, limit_x, ext_y1)
        vink, _, _ = _binarize_upright_crop(vstrip, uimg.bilevel)
        vink_w = cv2.dilate(vink.astype(np.uint8), np.ones((1, 3), np.uint8)) > 0
        rule_cols = np.flatnonzero(vink_w.mean(axis=0) >= 0.72)
        if rule_cols.size:
            mid_rel = int(round(ymid)) - ext_y0
            for c_rel in rule_cols:
                col_ink = vink_w[:, c_rel]
                above = col_ink[:max(1, mid_rel - line_h // 2)].mean() if mid_rel > line_h // 2 else 1.0
                below = col_ink[min(len(col_ink) - 1, mid_rel + line_h // 2):].mean()
                if above >= 0.55 and below >= 0.55:
                    limit_x = min(limit_x, max(ux1, ux1 + int(c_rel) - rule_pad))
                    break

    if limit_x <= ux1 + 2:
        return ux1

    # 3. Stop before any real neighbor printed ink on the same horizontal band,
    #    keeping a normal word-space gap so we never crowd or overwrite adjacent text.
    v_inset = max(1, int(round(0.10 * line_h)))
    sy0 = min(uy1 - 1, uy0 + v_inset)
    sy1 = max(sy0 + 1, uy1 - v_inset)
    strip = uimg.crop_upright(ux1, sy0, limit_x, sy1)
    ink, _, _ = _binarize_upright_crop(strip, uimg.bilevel)
    if ink.any():
        sh, sw = ink.shape
        n_cc, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
        min_h = max(4, int(round(0.28 * line_h)))
        min_area = max(12, int(round(0.05 * line_h * line_h)))
        first_ink_x: int | None = None
        for k in range(1, n_cc):
            area = int(stats[k, cv2.CC_STAT_AREA])
            cl = int(stats[k, cv2.CC_STAT_LEFT])
            cw = int(stats[k, cv2.CC_STAT_WIDTH])
            ch = int(stats[k, cv2.CC_STAT_HEIGHT])
            # Ignore thin full-span underline rules and tiny scanner dust specks.
            if cw >= max(24, int(0.70 * sw)) and ch <= max(4, int(0.20 * line_h)):
                continue
            if ch < min_h and area < min_area:
                continue
            first_ink_x = cl if first_ink_x is None else min(first_ink_x, cl)
        if first_ink_x is not None:
            word_gap = max(4, int(round(0.35 * line_h)))
            limit_x = min(limit_x, max(ux1, ux1 + first_ink_x - word_gap))

    if limit_x <= ux1 + min_gain:
        return ux1
    return max(ux1, limit_x)


def _is_blank_scan_region(uimg: _UprightImage, ux0: int, uy0: int, ux1: int, uy1: int) -> bool:
    """True when the central writing band of ``[ux0, uy0, ux1, uy1]`` contains no printed glyph ink."""
    rw, rh = ux1 - ux0, uy1 - uy0
    if rw < 6 or rh < 6:
        return False
    # Check the central vertical band anchored at the left side (the click zone) so
    # grazing top/bottom page borders or neighboring lines outside the click do not mask blank paper.
    cy = 0.5 * (uy0 + uy1)
    half_h = min(max(3.0, 0.32 * rh), 7.0 * uimg.sy)
    cy0 = max(uy0, int(math.floor(cy - half_h)))
    cy1 = min(uy1, int(math.ceil(cy + half_h)))
    cx1 = min(ux1, ux0 + max(rw // 2, int(round(48.0 * uimg.sx))))
    if cx1 <= ux0 + 2 or cy1 <= cy0 + 2:
        return False
    crop = uimg.crop_upright(ux0, cy0, cx1, cy1)
    ink, _, paper = _binarize_upright_crop(crop, uimg.bilevel)
    if not uimg.bilevel and crop.shape[2] != 4 and (float(np.mean(paper)) < 145.0 or float(np.mean(crop)) < 130.0):
        return False
    if not ink.any():
        return True
    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    min_h = max(4, int(round(3.5 * uimg.sy)))
    min_area = max(10, int(round(8.0 * uimg.sx * uimg.sy)))
    for k in range(1, n_cc):
        area = int(stats[k, cv2.CC_STAT_AREA])
        ch = int(stats[k, cv2.CC_STAT_HEIGHT])
        cw = int(stats[k, cv2.CC_STAT_WIDTH])
        if (ch >= min_h and area >= max(6, min_area // 2)) or (area >= min_area and min(cw, ch) >= 3):
            return False
    return True


def _clear_blank_subrect(uimg: _UprightImage, ux0: int, uy0: int, ux1: int, uy1: int) -> tuple[int, int, int, int]:
    """Trim pre-existing border/neighbor ink at the edges of a blank rect, keeping pure clear paper."""
    crop = uimg.crop_upright(ux0, uy0, ux1, uy1)
    rh, rw = crop.shape[:2]
    ink, _, _ = _binarize_upright_crop(crop, uimg.bilevel)
    if not ink.any():
        return ux0, uy0, ux1, uy1

    # Remove tiny isolated dust specks before measuring clear bounds.
    clean_ink = np.zeros_like(ink)
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    for k in range(1, n_cc):
        area = int(stats[k, cv2.CC_STAT_AREA])
        cw = int(stats[k, cv2.CC_STAT_WIDTH])
        ch = int(stats[k, cv2.CC_STAT_HEIGHT])
        if area >= 6 or max(cw, ch) >= 4:
            clean_ink |= labels == k
    if not clean_ink.any():
        return ux0, uy0, ux1, uy1

    cy = rh // 2
    probe_w = min(rw, max(int(round(48.0 * uimg.sx)), rw // 2))
    row_has = clean_ink[:, :probe_w].sum(axis=1) >= 2
    top_rel = 0
    for r_i in range(cy, -1, -1):
        if row_has[r_i]:
            top_rel = min(cy, r_i + 2)
            break
    bot_rel = rh
    for r_i in range(cy, rh):
        if row_has[r_i]:
            bot_rel = max(cy + 1, r_i - 1)
            break
    if bot_rel - top_rel < max(6, int(round(6.0 * uimg.sy))):
        top_rel, bot_rel = 0, rh

    # Trim right boundary before any real ink column inside [top_rel:bot_rel].
    sub = clean_ink[top_rel:bot_rel, :]
    col_has = sub.sum(axis=0) >= 2
    right_rel = rw
    min_x_rel = max(2, int(round(2.0 * uimg.sx)))
    for c_i in range(min_x_rel, rw):
        if col_has[c_i]:
            right_rel = max(min_x_rel + 1, c_i - 2)
            break
    if right_rel < max(8, int(round(8.0 * uimg.sx))):
        right_rel = rw

    return ux0, uy0 + top_rel, ux0 + right_rel, uy0 + bot_rel


def _nearest_printed_line_metrics(
    doc: pymupdf.Document,
    page: pymupdf.Page,
    uimg: _UprightImage,
    cx0: int,
    cy0: int,
    cx1: int,
    cy1: int,
    *,
    font_class: str | None = None,
) -> tuple[float, float, np.ndarray, np.ndarray, str]:
    """Measure ``(cap_h_px, cjk_h_px, ink_color, paper_color, font_class)`` from the nearest printed line."""
    img_w, img_h = uimg.upright_size()
    crop_blank = uimg.crop_upright(cx0, cy0, cx1, cy1)
    n_ch = crop_blank.shape[2]
    cmyk = n_ch == 4
    _, _, dst_paper = _binarize_upright_crop(crop_blank, uimg.bilevel)
    default_ink = (
        np.zeros(n_ch, np.float32)
        if uimg.bilevel
        else (np.array([0.0, 0.0, 0.0, 220.0], np.float32) if cmyk else np.full(n_ch, 32.0, np.float32))
    )
    lightness = (255 - np.mean(dst_paper[:3])) * (1 - dst_paper[3] / 255) if cmyk else np.mean(dst_paper)
    reverse = not uimg.bilevel and lightness < 115
    if reverse:
        default_ink.fill(0. if cmyk else 235.)
    default_cap = min(11.0 * uimg.sy, max(6.0 * uimg.sy, 0.55 * (cy1 - cy0)))
    fclass = font_class or "sans"

    # Downsample to ~1.5 px/pt for fast page-wide horizontal printed-line discovery.
    ds = max(1.0, max(uimg.sx, uimg.sy) / 1.5)
    if uimg.axis_aligned and uimg.upright is not None:
        full_src = uimg.upright
        cy0_off = 0
    else:
        win_y0 = max(0, cy0 - int(round(220.0 * uimg.sy)))
        win_y1 = min(img_h, cy1 + int(round(220.0 * uimg.sy)))
        full_src = uimg.crop_upright(0, win_y0, img_w, win_y1)
        cy0_off = win_y0

    fh, fw = full_src.shape[:2]
    sw = max(16, int(round(fw / ds)))
    sh = max(16, int(round(fh / ds)))
    small = cv2.resize(full_src, (sw, sh), interpolation=cv2.INTER_AREA)
    if small.ndim == 2:
        small = small[..., None]
    gray = (255 - small[..., 3]) if n_ch == 4 else (
        cv2.cvtColor(small, cv2.COLOR_RGB2GRAY) if n_ch == 3 else small[..., 0]
    )
    if reverse:
        gray = 255 - gray
    if uimg.bilevel:
        ink_s = (gray < 128).astype(np.uint8) * 255
    else:
        ink_s = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 16)
    # Remove long horizontal/vertical table rules before finding glyph components.
    for kw, kh in ((max(20, sw // 18), 1), (1, max(20, sh // 18))):
        rules = cv2.morphologyEx(ink_s, cv2.MORPH_OPEN, np.ones((kh, kw), np.uint8))
        ink_s = cv2.subtract(ink_s, rules)
    letters = cv2.morphologyEx(ink_s, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(letters, connectivity=8)

    pt_per_s_y = ds / max(uimg.sy, 1e-6)
    pt_per_s_x = ds / max(uimg.sx, 1e-6)
    chars: list[tuple[float, float, float, float]] = []
    for k in range(1, n_cc):
        x, y, w, h, area = (
            int(stats[k, cv2.CC_STAT_LEFT]),
            int(stats[k, cv2.CC_STAT_TOP]),
            int(stats[k, cv2.CC_STAT_WIDTH]),
            int(stats[k, cv2.CC_STAT_HEIGHT]),
            int(stats[k, cv2.CC_STAT_AREA]),
        )
        h_pt = h * pt_per_s_y
        w_pt = w * pt_per_s_x
        if area < 3 or not (4.0 <= h_pt <= 34.0) or w_pt < 1.2 or w > sw * 0.45:
            continue
        # Reject solid dark blocks/redaction bars.
        if w_pt > 2.5 * h_pt and area >= 0.78 * w * h:
            continue
        ux_a, uy_a = x * ds, cy0_off + y * ds
        ux_b, uy_b = (x + w) * ds, cy0_off + (y + h) * ds
        # Exclude anything inside the blank box itself.
        if ux_b > cx0 and ux_a < cx1 and uy_b > cy0 and uy_a < cy1:
            continue
        chars.append((ux_a, uy_a, ux_b, uy_b))

    if not chars:
        return default_cap, default_cap / _CJK_TO_CAP, default_ink, dst_paper, fclass

    # Group characters into horizontal printed runs.
    chars.sort(key=lambda b: (0.5 * (b[1] + b[3]), b[0]))
    rows: list[list[Any]] = []
    for box in chars:
        bcy = 0.5 * (box[1] + box[3])
        bh = box[3] - box[1]
        row = next((r for r in reversed(rows) if abs(r[0] - bcy) <= 0.45 * max(r[1], bh)), None)
        if row is None:
            rows.append([bcy, bh, [box]])
        else:
            row[2].append(box)
            if bh > row[1]:
                row[0], row[1] = bcy, bh

    runs: list[tuple[float, float, float, float, float]] = []
    for _, _, rboxes in rows:
        rboxes.sort(key=lambda b: b[0])
        med_h = float(np.median([b[3] - b[1] for b in rboxes]))
        cur: list[tuple[float, float, float, float]] = [rboxes[0]]
        for b in rboxes[1:]:
            if b[0] - cur[-1][2] <= max(3.0 * uimg.sx, 0.55 * med_h):
                cur.append(b)
            else:
                if len(cur) >= 2 or (cur[-1][2] - cur[0][0]) >= 0.55 * med_h:
                    ch_med = float(np.median([c[3] - c[1] for c in cur]))
                    runs.append((
                        min(c[0] for c in cur), min(c[1] for c in cur),
                        max(c[2] for c in cur), max(c[3] for c in cur), ch_med,
                    ))
                cur = [b]
        if len(cur) >= 2 or (cur[-1][2] - cur[0][0]) >= 0.55 * med_h:
            ch_med = float(np.median([c[3] - c[1] for c in cur]))
            runs.append((
                min(c[0] for c in cur), min(c[1] for c in cur),
                max(c[2] for c in cur), max(c[3] for c in cur), ch_med,
            ))

    if not runs:
        return default_cap, default_cap / _CJK_TO_CAP, default_ink, dst_paper, fclass

    px_pt = cx0 / max(uimg.sx, 1e-6)
    py_pt = 0.5 * (cy0 + cy1) / max(uimg.sy, 1e-6)

    def _dx_dy(r: tuple[float, float, float, float, float]) -> tuple[float, float]:
        rx0, ry0, rx1, ry1, _ = r
        dx = max(rx0 / uimg.sx - px_pt, px_pt - rx1 / uimg.sx, 0.0)
        dy = abs(0.5 * (ry0 + ry1) / uimg.sy - py_pt)
        return dx, dy

    def _run_dist(r: tuple[float, float, float, float, float]) -> float:
        dx, dy = _dx_dy(r)
        return dx * dx + 4.0 * dy * dy

    # 1) If the user clicked directly beside a printed run on the same baseline (e.g. continuing a heading),
    #    honor that line's height directly.
    same_line = [
        r for r in runs
        if _dx_dy(r)[1] <= max(8.0, 0.65 * (r[4] / max(uimg.sy, 1e-6))) and _dx_dy(r)[0] <= 100.0
    ]
    pdf_cap_med: float | None = None
    if same_line:
        near = min(same_line, key=_run_dist)
        near_is_same_line = True
    else:
        near_is_same_line = False
        # 2) Otherwise (blank margin away from any baseline), prefer body-sized lines over giant
        #    display headers/stamps whenever normal body lines exist on the page.
        body_hs = [r[4] / max(uimg.sy, 1e-6) for r in runs]
        med_body_pt = float(np.median(body_hs))
        try:
            pdf_hs = [
                (w[3] - w[1]) * 0.72
                for w in page.get_text("words")
                if 5.0 <= (w[3] - w[1]) <= 30.0 and (w[2] - w[0]) >= 0.45 * (w[3] - w[1])
            ]
            if len(pdf_hs) >= 5:
                pdf_cap_med = float(np.median(pdf_hs))
                med_body_pt = min(med_body_pt, pdf_cap_med)
        except Exception:  # noqa: BLE001
            pass
        cap_lim = max(12.5, 1.45 * med_body_pt)
        normal_runs = [r for r in runs if (r[4] / max(uimg.sy, 1e-6)) <= cap_lim]
        pool = normal_runs if len(normal_runs) >= 3 else runs
        near = min(pool, key=_run_dist)

    near_h_pt = near[4] / max(uimg.sy, 1e-6)
    near_dx, near_dy = _dx_dy(near)
    # 3) Sparse cover/flyleaf page whose only visible mark is a distant giant display stamp (>15 pt):
    #    infer normal body text height from sibling pages (or standard ~9.5 pt cap height).
    if not near_is_same_line and len(runs) <= 2 and near_h_pt > 15.0 and (near_dx > 100.0 or near_dy > 25.0):
        doc_body_pt: float | None = None
        for p_idx in range(min(len(doc), 6)):
            if p_idx == page.number:
                continue
            try:
                p_hs = [
                    (w[3] - w[1]) * 0.72
                    for w in doc[p_idx].get_text("words")
                    if 5.0 <= (w[3] - w[1]) <= 22.0 and (w[2] - w[0]) >= 0.45 * (w[3] - w[1])
                ]
                if len(p_hs) >= 6:
                    doc_body_pt = float(np.median(p_hs))
                    break
            except Exception:  # noqa: BLE001
                continue
        cap_h_px = max(6.0, min(12.0, doc_body_pt if doc_body_pt is not None else 9.5)) * uimg.sy
        cjk_h_px = cap_h_px / _CJK_TO_CAP
        return cap_h_px, cjk_h_px, default_ink, dst_paper, fclass

    sx0 = max(0, int(math.floor(near[0])) - 2)
    sy0 = max(0, int(math.floor(near[1])) - 2)
    sx1 = min(img_w, int(math.ceil(near[2])) + 2)
    sy1 = min(img_h, int(math.ceil(near[3])) + 2)
    _, reg_cap, reg_ink, _ = _segment_region_components(uimg, sx0, sy0, sx1, sy1)
    if reg_cap is not None:
        cap_h_px = max(0.65 * near[4], min(1.25 * near[4], reg_cap))
    else:
        cap_h_px = near[4]
    if not near_is_same_line and pdf_cap_med is not None:
        cap_h_px = min(cap_h_px, max(12.5, 1.35 * pdf_cap_med) * uimg.sy)
    cap_h_px = max(5.0 * uimg.sy, min(30.0 * uimg.sy, cap_h_px))
    cjk_h_px = cap_h_px / _CJK_TO_CAP
    ink_col = reg_ink if reg_ink is not None else default_ink
    if reverse and np.max(np.abs(ink_col - dst_paper)) < 45:
        ink_col = default_ink
    return cap_h_px, cjk_h_px, ink_col, dst_paper, fclass


def _render_blank_line_matte(
    line_text: str,
    chain: fonts.FontChain,
    primary_pil: ImageFont.FreeTypeFont,
    primary_size: float,
    pil_cache: dict[tuple[str, float], ImageFont.FreeTypeFont],
    *,
    bilevel: bool,
    sx: float,
    sy: float,
) -> tuple[np.ndarray, float, float] | None:
    """Render one single wrapped line into ``(alpha, dy_top, advance_px)``."""
    if not line_text:
        return None
    runs = chain.runs(line_text)
    run_fonts: list[tuple[str, ImageFont.FreeTypeFont, float]] = []
    tot_w = 0.0
    for run in runs:
        key = (run.path, run.scale)
        pf = pil_cache.get(key)
        if pf is None:
            pf = primary_pil if (run.path == chain.primary and abs(run.scale - 1.0) < 1e-4) else _load_pil_font(
                run.path, max(6, int(round(primary_size * run.scale)))
            )
            pil_cache[key] = pf
        w_r = float(pf.getlength(run.text))
        run_fonts.append((run.text, pf, w_r))
        tot_w += w_r

    pad = max(10, int(round(primary_size)))
    w = max(24, int(math.ceil(tot_w)) + 2 * pad)
    h = max(24, int(round(primary_size * 3.0)))
    ox = float(pad)
    oy = float(int(round(primary_size * 1.8)))
    im = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(im)
    cur_x = ox
    for rtxt, pf, rw_f in run_fonts:
        draw.text((cur_x, oy), rtxt, font=pf, fill=255, anchor="ls")
        cur_x += rw_f

    alpha = np.asarray(im, np.float32) / 255.0
    if bilevel:
        alpha = (alpha >= 0.5).astype(np.float32)
    else:
        sigma = 0.45 * math.sqrt(sx * sy) / (300.0 / 72.0)
        if sigma > 0.2:
            alpha = np.clip(cv2.GaussianBlur(alpha, (0, 0), sigma), 0.0, 1.0)
    ays, axs = np.nonzero(alpha > 0.02)
    if ays.size == 0:
        return None
    sy0, sy1 = int(ays.min()), int(ays.max()) + 1
    sx0, sx1 = int(axs.min()), int(axs.max()) + 1
    return alpha[sy0:sy1, sx0:sx1].copy(), float(sy0) - oy, tot_w


def _measure_chain_text_px(
    text: str,
    chain: fonts.FontChain,
    primary_pil: ImageFont.FreeTypeFont,
    primary_size: float,
    pil_cache: dict[tuple[str, float], ImageFont.FreeTypeFont],
) -> float:
    if not text:
        return 0.0
    tot = 0.0
    for run in chain.runs(text):
        key = (run.path, run.scale)
        pf = pil_cache.get(key)
        if pf is None:
            pf = primary_pil if (run.path == chain.primary and abs(run.scale - 1.0) < 1e-4) else _load_pil_font(
                run.path, max(6, int(round(primary_size * run.scale)))
            )
            pil_cache[key] = pf
        tot += float(pf.getlength(run.text))
    return tot


def _wrap_blank_lines(
    text: str,
    max_w_px: float,
    chain: fonts.FontChain,
    primary_pil: ImageFont.FreeTypeFont,
    primary_size: float,
    pil_cache: dict[tuple[str, float], ImageFont.FreeTypeFont],
) -> list[str]:
    """Word-wrap ``text`` (with character fallback for overlong words) to fit ``max_w_px``."""
    words = text.strip().split()
    if not words:
        return []

    def _w(s: str) -> float:
        return _measure_chain_text_px(s, chain, primary_pil, primary_size, pil_cache)

    lines: list[str] = []
    cur = ""
    for word in words:
        cand = f"{cur} {word}" if cur else word
        if _w(cand) <= max_w_px:
            cur = cand
            continue
        if cur:
            lines.append(cur)
            cur = ""
        if _w(word) <= max_w_px:
            cur = word
            continue
        # Break single oversized token by character.
        piece = ""
        for ch in word:
            if piece and _w(piece + ch) > max_w_px:
                lines.append(piece)
                piece = ch
            else:
                piece += ch
        cur = piece
    if cur:
        lines.append(cur)
    return lines


def _is_jpx_filter(doc: pymupdf.Document, xref: int) -> bool:
    ft, fv = doc.xref_get_key(xref, "Filter")
    return ft in ("name", "array") and "JPXDecode" in fv


def _is_already_staged_jpx(page: pymupdf.Page, xref: int) -> bool:
    return any(img[0] == xref and img[7] == "PdfPatchPixels" for img in page.get_images(full=True))


def _isolate_jpx_reencode(
    doc: pymupdf.Document,
    page: pymupdf.Page,
    xref: int,
    pix_arr: np.ndarray,
    dirty_images: dict[int, tuple[np.ndarray, bool]],
) -> tuple[int, str] | None:
    """Keep an unstaged JPX codestream untouched outside changed pixels via a masked Form XObject.

    Prevents cross-decoder (e.g. WASM vs native OpenJPEG) exterior pixel drift when
    re-encoding MRC JPX backgrounds/foregrounds or standalone JPX images not staged
    by ``session._stage_jpx``. Returns ``(logged_xref, encoding)`` on success, or
    ``None`` to fall back to standard ``overlay.reencode_for_page``.
    """
    if not _is_jpx_filter(doc, xref) or _is_already_staged_jpx(page, xref):
        return None
    if doc.xref_get_key(xref, "ImageMask")[1] == "true":
        return None
    if doc.xref_get_key(xref, "SMaskInData")[1] not in ("null", "0"):
        return None

    mask_key: str | None = None
    mask_xref: int | None = None
    for mk in ("SMask", "Mask"):
        mt, mv = doc.xref_get_key(xref, mk)
        if mt == "xref":
            mask_key = mk
            mask_xref = int(mv.split()[0])
            break
        if mt != "null":
            return None  # Colour-key / array mask: fall back to ordinary re-encode.

    # Unmasked JPX (e.g. MRC background or standalone JPX scan).
    if mask_key is None:
        patch_xref = overlay.clone_stream_object(doc, xref)
        enc = overlay.reencode_in_place(doc, xref, pix_arr, target_xref=patch_xref)
        regions = overlay.changed_region(patch_xref, doc=doc)
        if not regions:
            return xref, enc
        h, w = pix_arr.shape[:2]
        mask = np.zeros((h, w), np.uint8)
        for r in regions:
            mask[r.y0:r.y1, r.x0:r.x1] = 255
        alpha = overlay.new_stream_object(
            doc,
            f"<< /Type/XObject /Subtype/Image /Width {w} /Height {h}"
            " /ColorSpace/DeviceGray /BitsPerComponent 1 >>",
            np.packbits(mask, axis=1).tobytes(),
            compress=True,
        )
        doc.xref_set_key(patch_xref, "SMask", f"{alpha} 0 R")
        form = overlay.new_stream_object(
            doc,
            "<< /Type/XObject /Subtype/Form /BBox[0 0 1 1] "
            f"/Resources<< /XObject<< /PdfPatchOriginal {xref} 0 R /PdfPatchPixels {patch_xref} 0 R >> >> >>",
            b"/PdfPatchOriginal Do\n/PdfPatchPixels Do\n",
        )
        if not overlay.repoint_page_image(doc, page, xref, form):
            return None
        return patch_xref, enc

    # Masked JPX (e.g. MRC foreground with /Mask or /SMask): preserve original JPX
    # bytes untouched and overlay the re-encoded patch clipped to its changed region.
    assert mask_xref is not None
    patch_xref = overlay.clone_stream_object(doc, xref)
    enc = overlay.reencode_in_place(doc, xref, pix_arr, target_xref=patch_xref)
    regions = overlay.changed_region(patch_xref, doc=doc)
    if not regions:
        return xref, enc

    m_pixels = dirty_images[mask_xref][0] if mask_xref in dirty_images else overlay.decode_pixels(doc, mask_xref)
    mh, mw = m_pixels.shape[:2]
    ph, pw = pix_arr.shape[:2]
    is_stencil = mask_key == "Mask" and doc.xref_get_key(mask_xref, "ImageMask")[1] == "true"
    transparent_val = 255 if is_stencil else 0
    m_patch = np.full_like(m_pixels, transparent_val)
    region_mask = np.zeros((mh, mw), dtype=bool)
    for r in regions:
        mx0 = max(0, int(math.floor(r.x0 * mw / max(pw, 1))) - 1)
        my0 = max(0, int(math.floor(r.y0 * mh / max(ph, 1))) - 1)
        mx1 = min(mw, int(math.ceil(r.x1 * mw / max(pw, 1))) + 1)
        my1 = min(mh, int(math.ceil(r.y1 * mh / max(ph, 1))) + 1)
        if mx1 > mx0 and my1 > my0:
            region_mask[my0:my1, mx0:mx1] = True
            m_patch[my0:my1, mx0:mx1] = m_pixels[my0:my1, mx0:mx1]
    m_patch_xref = overlay.clone_stream_object(doc, mask_xref)
    overlay.reencode_in_place(doc, mask_xref, m_patch, target_xref=m_patch_xref)
    doc.xref_set_key(patch_xref, mask_key, f"{m_patch_xref} 0 R")

    orig_ref = xref
    # If SMask has semi-transparent pixels inside the changed region, zero them on a
    # cloned original reference (raw JPX bytes untouched) so alpha does not blend twice.
    if not is_stencil and bool(((m_pixels[..., 0] > 0) & (m_pixels[..., 0] < 255) & region_mask).any()):
        orig_ref = overlay.clone_stream_object(doc, xref)
        m_orig = m_pixels.copy()
        m_orig[region_mask] = 0
        m_orig_xref = overlay.clone_stream_object(doc, mask_xref)
        overlay.reencode_in_place(doc, mask_xref, m_orig, target_xref=m_orig_xref)
        doc.xref_set_key(orig_ref, mask_key, f"{m_orig_xref} 0 R")
    elif mask_xref in dirty_images and any(u != page.number for u in overlay.image_users(doc, xref)):
        orig_ref = overlay.clone_stream_object(doc, xref)

    form = overlay.new_stream_object(
        doc,
        "<< /Type/XObject /Subtype/Form /BBox[0 0 1 1] "
        f"/Resources<< /XObject<< /PdfPatchOriginal {orig_ref} 0 R /PdfPatchPixels {patch_xref} 0 R >> >> >>",
        b"/PdfPatchOriginal Do\n/PdfPatchPixels Do\n",
    )
    if not overlay.repoint_page_image(doc, page, xref, form):
        return None
    return patch_xref, enc


def _reencode_dirty_images(
    doc: pymupdf.Document,
    page: pymupdf.Page,
    dirty_images: dict[int, tuple[np.ndarray, bool]],
    imgs: list[Placement],
    target_p: Placement,
    log: dict[str, Any],
) -> str:
    """Re-encode all modified scan images on ``page``, isolating unstaged JPX streams."""
    encoding_used = ""
    for xref, (pix_arr, _mask_flag) in sorted(dirty_images.items(), key=lambda kv: kv[1][1]):
        isolated = _isolate_jpx_reencode(doc, page, xref, pix_arr, dirty_images)
        if isolated is not None:
            dest, enc = isolated
        else:
            dest, enc = overlay.reencode_for_page(doc, page, xref, pix_arr)
        pl = target_p if xref == target_p.xref else next(p for p in imgs if p.xref == xref)
        overlay.log_image_changes(doc, dest, pl, [log])
        if xref == target_p.xref:
            encoding_used = enc
    return encoding_used


def _type_blank_in_region(
    doc: pymupdf.Document,
    page: pymupdf.Page,
    page_number: int,
    rect: pymupdf.Rect,
    new_text: str,
    *,
    info: Any,
    imgs: list[Placement],
    top_p: Placement,
    target_p: Placement,
    target_uimg: _UprightImage,
    parent_xref: int | None,
    ux0: int,
    uy0: int,
    ux1: int,
    uy1: int,
    font_class: str | None = None,
) -> dict[str, Any]:
    """Type new text into a blank scan region, wrapping onto multiple lines and scaling down to 85%."""
    text = new_text.strip()
    cx0, cy0, cx1, cy1 = _clear_blank_subrect(target_uimg, ux0, uy0, ux1, uy1)
    clear_w = float(max(1, cx1 - cx0))
    clear_h = float(max(1, cy1 - cy0))
    cap_h_px, cjk_h_px, dst_ink, dst_paper, fclass = _nearest_printed_line_metrics(
        doc, page, target_uimg, cx0, cy0, cx1, cy1, font_class=font_class,
    )
    chain = fonts.resolve("", fclass)
    base_line_h = max(cap_h_px * 1.25, cjk_h_px * 1.15)
    has_cjk = any(_is_cjk(c) for c in text)
    n_ch = target_uimg.work.shape[2]
    cmyk = n_ch == 4

    chosen_lines: list[tuple[str, np.ndarray, float]] | None = None
    chosen_scale = 1.0
    chosen_step_y = base_line_h
    chosen_total_h = 0.0
    last_shortfall_h = 0.0
    last_shortfall_w = 0.0

    for size_scale in (1.0, 0.95, 0.90, MIN_SIZE_SCALE):
        sc_cap = cap_h_px * size_scale
        sc_cjk = cjk_h_px * size_scale
        primary_pil = _calibrate_pil_font(
            chain.primary, sc_cap, target_cjk_h_px=sc_cjk if has_cjk else None, sample_text=text,
        )
        primary_size = float(getattr(primary_pil, "size", max(8, int(round(sc_cap / 0.72)))))
        pil_cache: dict[tuple[str, float], ImageFont.FreeTypeFont] = {(chain.primary, 1.0): primary_pil}
        wrapped = _wrap_blank_lines(text, max(1.0, clear_w - 2.0), chain, primary_pil, primary_size, pil_cache)
        if not wrapped:
            continue
        rendered: list[tuple[str, np.ndarray, float]] = []
        max_line_w = 0.0
        for ln in wrapped:
            m = _render_blank_line_matte(
                ln, chain, primary_pil, primary_size, pil_cache,
                bilevel=target_uimg.bilevel, sx=target_uimg.sx, sy=target_uimg.sy,
            )
            if m is not None:
                alpha, dy_top, _ = m
                rendered.append((ln, alpha, dy_top))
                max_line_w = max(max_line_w, float(alpha.shape[1]))
        if not rendered:
            continue

        # Measure actual block height using nearest-line leading scaled by size_scale.
        min_gap = max(2.0, 0.18 * sc_cap)
        line_h_max = max(float(a.shape[0]) for _, a, _ in rendered)
        step_y = max(base_line_h * size_scale, line_h_max + min_gap)
        if len(rendered) == 1:
            total_h = float(rendered[0][1].shape[0])
        else:
            # Cap step_y cleanly at tight line height + 18% gap if needed for multi-line fit.
            tight_step = line_h_max + min_gap
            for cand_step in (step_y, tight_step):
                top_y = rendered[0][2]
                bot_y = (len(rendered) - 1) * cand_step + rendered[-1][2] + rendered[-1][1].shape[0]
                if bot_y - top_y <= clear_h + 1e-4:
                    step_y = cand_step
                    break
            top_y = rendered[0][2]
            bot_y = (len(rendered) - 1) * step_y + rendered[-1][2] + rendered[-1][1].shape[0]
            total_h = bot_y - top_y

        last_shortfall_h = max(0.0, total_h - clear_h)
        last_shortfall_w = max(0.0, max_line_w - clear_w)
        if total_h <= clear_h + 1e-4 and max_line_w <= clear_w + 1e-4:
            chosen_lines = rendered
            chosen_scale = size_scale
            chosen_step_y = step_y
            chosen_total_h = total_h
            break

    if chosen_lines is None:
        # Partial-width scan fallback: when the blank selection extends past the scan image
        # XObject into uncovered white PDF page margin (e.g. us-cia-07), wrap and render
        # standard-font text inside the clear page margin rather than falsely refusing.
        rect_disp = rect_to_displayed(page, rect) & page.rect
        if rect_disp.width > (clear_w / max(target_uimg.sx, 1e-6)) + 4.0 and rect_disp.height >= 8.0:
            pix_m = page.get_pixmap(
                matrix=pymupdf.Matrix(2.0, 2.0), clip=rect_disp, colorspace=pymupdf.csGRAY, alpha=False,
            )
            if pix_m.width >= 4 and pix_m.height >= 4:
                g_arr = np.frombuffer(pix_m.samples, np.uint8).reshape(pix_m.height, pix_m.width)
                m_ink = g_arr < 185
                m_col = m_ink.sum(axis=0) >= 2
                mw_px = pix_m.width
                for ci in range(4, pix_m.width):
                    if m_col[ci]:
                        mw_px = max(4, ci - 3)
                        break
                margin_w_pt = min(rect_disp.width, mw_px / 2.0)
                margin_h_pt = rect_disp.height
                cap_pt = cap_h_px / max(target_uimg.sy, 1e-6)
                cjk_pt = cjk_h_px / max(target_uimg.sy, 1e-6)
                pm_font = pymupdf.Font("helv") if text.isascii() else fonts.subset_font("korea", text)

                def _wrap_pt(s: str, fs_pt: float, max_w: float) -> list[str]:
                    words_l = s.split()
                    out_l: list[str] = []
                    cur_s = ""
                    for w_tok in words_l:
                        cand_s = f"{cur_s} {w_tok}" if cur_s else w_tok
                        if pm_font.text_length(cand_s, fontsize=fs_pt) <= max_w:
                            cur_s = cand_s
                            continue
                        if cur_s:
                            out_l.append(cur_s)
                            cur_s = ""
                        if pm_font.text_length(w_tok, fontsize=fs_pt) <= max_w:
                            cur_s = w_tok
                            continue
                        piece_s = ""
                        for ch_c in w_tok:
                            if piece_s and pm_font.text_length(piece_s + ch_c, fontsize=fs_pt) > max_w:
                                out_l.append(piece_s)
                                piece_s = ch_c
                            else:
                                piece_s += ch_c
                        cur_s = piece_s
                    if cur_s:
                        out_l.append(cur_s)
                    return out_l

                vec_choice: tuple[list[tuple[str, float]], float, float, float, float] | None = None
                for size_scale in (1.0, 0.95, 0.90, MIN_SIZE_SCALE):
                    sc_cap_pt = cap_pt * size_scale
                    sc_cjk_pt = cjk_pt * size_scale
                    fs_pt = max(5.0, (sc_cjk_pt / 0.84) if has_cjk else (sc_cap_pt / 0.72))
                    box_h_pt = fs_pt / 0.85
                    wrapped_v = _wrap_pt(text, fs_pt, max(4.0, margin_w_pt - 1.0))
                    if not wrapped_v:
                        continue
                    widths_v = [(ln, max(2.0, float(pm_font.text_length(ln, fontsize=fs_pt)))) for ln in wrapped_v]
                    max_wv = max(w for _, w in widths_v)
                    step_v = max(box_h_pt * 1.08, sc_cap_pt * 1.25)
                    tight_v = box_h_pt * 1.02
                    tot_hv = box_h_pt if len(widths_v) == 1 else (len(widths_v) - 1) * step_v + box_h_pt
                    if tot_hv > margin_h_pt + 0.5 and len(widths_v) > 1:
                        step_v = tight_v
                        tot_hv = (len(widths_v) - 1) * step_v + box_h_pt
                    if tot_hv <= margin_h_pt + 0.5 and max_wv <= margin_w_pt + 0.5:
                        vec_choice = (widths_v, size_scale, box_h_pt, step_v, tot_hv)
                        break

                if vec_choice is not None:
                    widths_v, vec_scale, box_h_pt, step_v, tot_hv = vec_choice
                    mid_y_pt = 0.5 * (rect_disp.y0 + rect_disp.y1)
                    top_y_pt = max(
                        rect_disp.y0,
                        min(rect_disp.y1 - tot_hv, mid_y_pt - 0.5 * tot_hv),
                    )
                    placed_v: list[tuple[str, pymupdf.Rect]] = []
                    for idx_v, (ln_txt, ln_w) in enumerate(widths_v):
                        ly0_pt = top_y_pt + idx_v * step_v
                        ly1_pt = min(rect_disp.y1, ly0_pt + box_h_pt)
                        lx0_pt = rect_disp.x0
                        lx1_pt = min(rect_disp.x0 + margin_w_pt, lx0_pt + ln_w)
                        ln_unrot = rect_from_displayed(page, pymupdf.Rect(lx0_pt, ly0_pt, lx1_pt, ly1_pt))
                        overlay.insert_hidden_text(page, ln_unrot, ln_txt, render_mode=0, font=pm_font)
                        placed_v.append((ln_txt, ln_unrot))
                    log = provenance.log_entry(page=page_number, rect=rect, mode=MODE_NAME)
                    log["selections"] = [rect]
                    overlay.write_raster_log(doc, [log])
                    rect_out = [round(float(v), 2) for v in rect]
                    return {
                        "page": page_number,
                        "rect": rect_out,
                        "affected_rect": rect_out,
                        "mode": MODE_NAME,
                        "route": info.route,
                        "encoding": "vector-margin",
                        "align": "left",
                        "text_source": "none",
                        "blank_wrapped": True,
                        "wrapped_lines": len(placed_v),
                        "lines": [ln for ln, _ in placed_v],
                        "size_scale": round(vec_scale, 4),
                        "cloned": [],
                        "rendered": [c for c in text if not c.isspace()],
                        "cloned_count": 0,
                        "rendered_count": sum(1 for c in text if not c.isspace()),
                        "fallback_font": getattr(pm_font, "name", "helv"),
                        "characters": [
                            {"char": c, "source": "rendered", "font": getattr(pm_font, "name", "helv")}
                            for c in text if not c.isspace()
                        ],
                        "overflow": False,
                        "extra_width_pt": 0.0,
                    }

        short_h_pt = round(last_shortfall_h / max(target_uimg.sy, 1e-6), 2)
        short_w_pt = round(last_shortfall_w / max(target_uimg.sx, 1e-6), 2)
        extra_pt = max(short_h_pt, short_w_pt)
        return {
            "page": page_number,
            "rect": [round(float(v), 2) for v in rect],
            "mode": MODE_NAME,
            "route": info.route,
            "status": "no_room",
            "overflow": True,
            "extra_width_pt": short_w_pt,
            "extra_height_pt": short_h_pt,
            "suggestion": (
                f"Text cannot fit inside the blank scan region even wrapped at 85% size "
                f"(short by {extra_pt:.1f} pt); use shorter text."
            ),
        }

    # Position the wrapped block centered on the click midpoint while staying inside [cy0, cy1].
    mid_y = 0.5 * (uy0 + uy1)
    first_h = float(chosen_lines[0][1].shape[0])
    block_top = mid_y - 0.5 * chosen_total_h
    # Keep Line 0 intersecting mid_y ± 6 pt whenever possible so click-anchored searches match Line 0.
    anchor_lim = 6.0 * target_uimg.sy
    if block_top + first_h < mid_y - anchor_lim:
        block_top = min(float(cy1) - chosen_total_h, mid_y - anchor_lim - first_h)
    elif block_top > mid_y + anchor_lim:
        block_top = max(float(cy0), mid_y + anchor_lim)
    block_top = max(float(cy0), min(float(cy1) - chosen_total_h, block_top))
    base0 = block_top - chosen_lines[0][2]

    # Composite wrapped lines onto blank paper (no erase_region needed).
    dirty_images: dict[int, tuple[np.ndarray, bool]] = {}
    placed_lines: list[tuple[str, pymupdf.Rect]] = []
    rh, rw = cy1 - cy0, cx1 - cx0
    canvas = target_uimg.crop_upright(cx0, cy0, cx1, cy1).astype(np.float32)

    for idx, (ln_text, alpha, dy_top) in enumerate(chosen_lines):
        gh, gw = alpha.shape[:2]
        py_rel = int(round(base0 + idx * chosen_step_y + dy_top)) - cy0
        py_rel = int(np.clip(py_rel, 0, max(0, rh - gh)))
        px_rel = 0
        g_plan = _GlyphPlan(
            char=ln_text, source="rendered", alpha=alpha,
            core_left=0, core_w=gw, dy_top=dy_top, advance_px=float(gw),
            ink_color=dst_ink, font_name=os.path.basename(chain.primary),
        )
        _composite_glyph(
            canvas, g_plan, px_rel, py_rel,
            bilevel=target_uimg.bilevel, cmyk=cmyk,
            dst_paper=dst_paper, fallback_ink=dst_ink,
        )
        lx0, ly0 = float(cx0 + px_rel), float(cy0 + py_rel)
        lx1, ly1 = float(min(cx1, cx0 + px_rel + gw)), float(min(cy1, cy0 + py_rel + gh))
        l_disp = target_uimg.upright_to_disp_rect(lx0, ly0, lx1, ly1)
        placed_lines.append((ln_text, rect_from_displayed(page, l_disp)))

    if target_uimg.axis_aligned and target_uimg.upright is not None:
        target_uimg.upright[cy0:cy1, cx0:cx1] = np.rint(canvas).clip(0, 255).astype(np.uint8)
        target_uimg.sync_work_to_raw()
        target_uimg.dirty = True
        dirty_images[target_p.xref] = (target_uimg.raw, target_uimg.is_mask)
    else:
        pr = overlay.inward_pixels(target_p, rect)
        quad_mask = overlay.inward_mask(target_p, rect, pr)
        m_u2i = ~target_uimg.m_d2u * target_uimg.m_d2i
        m_p2r = pymupdf.Matrix(1, 0, 0, 1, cx0, cy0) * m_u2i * pymupdf.Matrix(1, 0, 0, 1, -pr.x0, -pr.y0)
        mc = pixel_center_matrix(m_p2r)
        m23 = np.array([[mc.a, mc.c, mc.e], [mc.b, mc.d, mc.f]], dtype=np.float64)
        warped = cv2.warpAffine(
            np.rint(canvas).clip(0, 255).astype(np.uint8),
            m23, (pr.width, pr.height),
            flags=(cv2.INTER_NEAREST if target_uimg.bilevel else cv2.INTER_LINEAR),
            borderMode=cv2.BORDER_TRANSPARENT,
            dst=target_uimg.work[pr.y0:pr.y1, pr.x0:pr.x1].copy(),
        )
        if warped.ndim == 2:
            warped = warped[..., None]
        if quad_mask is not None:
            np.copyto(target_uimg.work[pr.y0:pr.y1, pr.x0:pr.x1], warped, where=quad_mask[..., None])
        else:
            target_uimg.work[pr.y0:pr.y1, pr.x0:pr.x1] = warped
        target_uimg.sync_work_to_raw()
        target_uimg.dirty = True
        dirty_images[target_p.xref] = (target_uimg.raw, target_uimg.is_mask)

    if parent_xref is not None and placed_lines:
        paint_rect = pymupdf.Rect(placed_lines[0][1])
        for _, lr in placed_lines[1:]:
            paint_rect |= lr
        paint_rect = (paint_rect + (-1.0, -1.0, 1.0, 1.0)) & rect
        _contrast_mrc_foreground(doc, page, parent_xref, top_p, paint_rect, dirty_images)

    log = provenance.log_entry(page=page_number, rect=rect, mode=MODE_NAME)
    log["selections"] = [rect]
    encoding_used = _reencode_dirty_images(doc, page, dirty_images, imgs, target_p, log)

    for ln_text, ln_rect in placed_lines:
        if ln_text.strip():
            overlay.insert_hidden_text(page, ln_rect, ln_text.strip())
    overlay.write_raster_log(doc, [log])

    rect_out = [round(float(v), 2) for v in rect]
    return {
        "page": page_number,
        "rect": rect_out,
        "affected_rect": rect_out,
        "mode": MODE_NAME,
        "route": info.route,
        "encoding": encoding_used,
        "align": "left",
        "text_source": "none",
        "blank_wrapped": True,
        "wrapped_lines": len(placed_lines),
        "lines": [ln for ln, _ in placed_lines],
        "size_scale": round(chosen_scale, 4),
        "cloned": [],
        "rendered": [c for c in text if not c.isspace()],
        "cloned_count": 0,
        "rendered_count": sum(1 for c in text if not c.isspace()),
        "fallback_font": os.path.basename(chain.primary),
        "characters": [{"char": c, "source": "rendered", "font": os.path.basename(chain.primary)} for c in text if not c.isspace()],
        "overflow": False,
        "extra_width_pt": 0.0,
    }


# ------------------------------------------------------------------ core edit logic
def _edit_printed_doc(
    doc: pymupdf.Document,
    page_number: int,
    rect: pymupdf.Rect,
    new_text: str,
    *,
    align: str = "auto",
    use_ocr: bool = True,
    font_class: str | None = None,
    layer_rect=None,
    min_scale_x: float | None = None,
    expand_right: bool = False,
    max_right_disp: float | None = None,
    enforce_room: bool = False,
    allow_blank_wrap: bool = False,
) -> dict[str, Any]:
    if not 1 <= page_number <= doc.page_count:
        raise ValueError("page number outside document")
    page = doc[page_number - 1]
    bboxlog = page.get_bboxlog()
    all_placements = placements(page)
    spans = inspector.text_spans(page, bboxlog)
    info = inspector.classify_region(doc, page, rect, spans=spans, plc=all_placements, bboxlog=bboxlog)

    if layer_rect is not None:
        # A submitted recipe must not be able to clear unrelated page content.
        band = pymupdf.Rect(layer_rect)
        pad = min(12, rect_to_displayed(page, rect).height * .55)
        nearby = rect + (-pad, -pad, pad, pad)
        if band.is_empty or not nearby.contains(band) or not any(
                s.visibility != "visible" and pymupdf.Rect(s.bbox).intersects(band) for s in spans):
            raise ValueError("hidden text selection does not match the printed run")
    if info.route == inspector.NATIVE_TEXT:
        raise ValueError("selected region contains native visible text; use `pdf-patch edit` instead")
    if info.route not in (inspector.SCAN_WITH_TEXT_LAYER, inspector.SCAN_IMAGE_ONLY):
        raise ValueError(f"selected region is not a scanned image ({info.route})")

    imgs = [p for p in all_placements if p.bbox.intersects(rect) and p.xref]
    if not imgs:
        raise ValueError("no embedded image XObject under selected region (inline images are unsupported)")
    # Resolve MRC mask / normal image target (ignoring opaque page-clipping masks).
    top_p, target_p, parent_xref, mask_kind, inverted_mask, is_mask, bgs = _resolve_scan_placement(doc, imgs)

    m_check = displayed_to_pixel_matrix(page, target_p)
    if abs(m_check.a * m_check.d - m_check.b * m_check.c) < 1e-12:
        raise ValueError("degenerate image transform")

    # Ephemeral per-edit decoded image map (discarded when this function exits; never persisted).
    uimg_by_xref: dict[int, _UprightImage] = {}
    target_uimg = _build_upright_image(doc, page, target_p, is_mask=is_mask, inverted_mask=inverted_mask)
    _set_scan_polarity(target_uimg, rect_to_displayed(page, rect))
    uimg_by_xref[target_p.xref] = target_uimg

    def _uimg_for_point_disp(pt_disp: pymupdf.Point) -> _UprightImage | None:
        pt_unrot = pt_disp * page.derotation_matrix
        if target_p.bbox.contains(pt_unrot):
            return target_uimg
        # Multi-strip scans (e.g. syn09-strips-ocr): look up the strip containing this character.
        for pl in reversed(all_placements):
            if pl.xref and pl.bbox.contains(pt_unrot):
                if pl.xref == target_p.xref:
                    return target_uimg
                mk, mx = _mrc_mask_info(doc, pl.xref)
                if mk is not None and mx is not None:
                    if mx in uimg_by_xref:
                        return uimg_by_xref[mx]
                    raw_m = overlay.decode_pixels(doc, mx)
                    mp = Placement(xref=mx, width=raw_m.shape[1], height=raw_m.shape[0],
                                   matrix=pl.matrix, bbox=pl.bbox, seq=pl.seq)
                    u = _build_upright_image(doc, page, mp, is_mask=(mk in ("smask", "mask")),
                                             inverted_mask=(mk == "smask"))
                    uimg_by_xref[mx] = u
                    return u
                if pl.xref not in uimg_by_xref:
                    uimg_by_xref[pl.xref] = _build_upright_image(doc, page, pl)
                return uimg_by_xref[pl.xref]
        return None

    rect_disp = rect_to_displayed(page, rect)
    rx0_f, ry0_f, rx1_f, ry1_f = target_uimg.disp_to_upright(rect_to_displayed(page, overlay.raster_selection(target_p, rect)))
    img_w, img_h = target_uimg.upright_size()
    if target_uimg.axis_aligned:
        ux0 = max(0, int(math.ceil(rx0_f - 1e-4)))
        uy0 = max(0, int(math.ceil(ry0_f - 1e-4)))
        ux1 = min(img_w, int(math.floor(rx1_f + 1e-4)))
        uy1 = min(img_h, int(math.floor(ry1_f + 1e-4)))
    else:
        ux0 = int(math.floor(rx0_f + 1e-6))
        uy0 = int(math.floor(ry0_f + 1e-6))
        ux1 = int(math.ceil(rx1_f - 1e-6))
        uy1 = int(math.ceil(ry1_f - 1e-6))
    if ux1 <= ux0 or uy1 <= uy0:
        raise ValueError("selected region lies outside the scanned image")

    has_hidden_overlap = any(
        s.visibility != "visible" and s.text.strip() and pymupdf.Rect(s.bbox).intersects(rect)
        for s in spans
    )
    is_blank_target = False
    if (
        allow_blank_wrap
        and new_text.strip()
        and layer_rect is None
        and not has_hidden_overlap
        and _is_blank_scan_region(target_uimg, ux0, uy0, ux1, uy1)
    ):
        is_blank_target = True
        if target_uimg.is_mask:
            # On MRC scans an empty foreground mask can sit over a dark background photo/border.
            pix_bg = page.get_pixmap(
                matrix=pymupdf.Matrix(1.0, 1.0), clip=rect_disp, colorspace=pymupdf.csGRAY, alpha=False,
            )
            if pix_bg.width > 0 and pix_bg.height > 0:
                bg_arr = np.frombuffer(pix_bg.samples, np.uint8)
                if float(np.mean(bg_arr)) < 130.0:
                    is_blank_target = False
    if is_blank_target:
        return _type_blank_in_region(
            doc, page, page_number, rect, new_text,
            info=info, imgs=imgs, top_p=top_p, target_p=target_p,
            target_uimg=target_uimg, parent_xref=parent_xref,
            ux0=ux0, uy0=uy0, ux1=ux1, uy1=uy1, font_class=font_class,
        )

    # 1. Discover character boxes on the current page (text layer first, else optional local OCR).
    page_chars = _text_layer_chars(page, spans)
    if page_chars:
        text_source = "text_layer"
    elif use_ocr:
        page_chars = _ocr_chars(page)
        text_source = "ocr" if page_chars else "none"
    else:
        text_source = "none"

    # Ephemeral segmentation memo for THIS edit only (never leaves this call).
    seg_memo: dict[int, _SegmentedGlyph | None] = {}
    span_chars_map: dict[int, list[tuple[int, _CharBox]]] = {}
    line_chars_map: dict[int, list[tuple[int, _CharBox]]] = {}
    for idx_c, cb in enumerate(page_chars):
        span_chars_map.setdefault(cb.span_id, []).append((idx_c, cb))
        line_chars_map.setdefault(cb.line_id, []).append((idx_c, cb))

    def _get_seg(idx_c: int) -> tuple[_SegmentedGlyph | None, _UprightImage | None]:
        cb = page_chars[idx_c]
        center = pymupdf.Point((cb.bbox_disp.x0 + cb.bbox_disp.x1) * 0.5, (cb.bbox_disp.y0 + cb.bbox_disp.y1) * 0.5)
        uimg = _uimg_for_point_disp(center)
        if uimg is None:
            return None, None
        if idx_c not in seg_memo:
            seg_memo[idx_c] = _segment_glyph(uimg, cb)
        return seg_memo[idx_c], uimg

    # Detect mis-stretched OCR spans (e.g. legacy fixed-width CJK fallback metrics on ASCII).
    span_trusted: dict[int, bool] = {}

    def _is_span_trusted(span_id: int) -> bool:
        if span_id in span_trusted:
            return span_trusted[span_id]
        items = span_chars_map.get(span_id, [])
        if len(items) < 2 or items[0][1].source != "text_layer":
            span_trusted[span_id] = True
            return True
        has_big_gap = any(
            items[i + 1][1].bbox_disp.x0 - items[i][1].bbox_disp.x1 > 0.45 * max(items[i][1].bbox_disp.width, 1.0)
            for i in range(len(items) - 1)
        )
        if has_big_gap:
            last_seg, _ = _get_seg(items[-1][0])
            if last_seg is None:
                span_trusted[span_id] = False
                return False
        span_trusted[span_id] = True
        return True

    span_metrics_memo: dict[int, tuple[float, float]] = {}

    def _span_baseline_and_cap(span_id: int, fallback_uimg: _UprightImage) -> tuple[float, float]:
        """Return ``(baseline_px, cap_h_pt)`` normalized to Latin cap-height scale."""
        if span_id in span_metrics_memo:
            return span_metrics_memo[span_id]
        items = span_chars_map.get(span_id, [])
        anchors: list[float] = []
        hangul_bots: list[float] = []
        latin_cap_hs_pt: list[float] = []
        cjk_hs_px: list[float] = []
        cjk_hs_pt: list[float] = []
        for idx_c, cb in items:
            seg, uimg = _get_seg(idx_c)
            if seg is None or uimg is None:
                continue
            if _is_baseline_anchor(cb.char):
                anchors.append(float(seg.core_y1))
            elif _is_cjk(cb.char):
                hangul_bots.append(float(seg.core_y1))
            if _is_latin_cap(cb.char):
                latin_cap_hs_pt.append(seg.core_h / uimg.sy)
            elif _is_cjk(cb.char):
                cjk_hs_px.append(float(seg.core_h))
                cjk_hs_pt.append(seg.core_h / uimg.sy)

        # If the span had no full-height chars (e.g. standalone punctuation), consult the same line.
        if (not anchors or (not latin_cap_hs_pt and not cjk_hs_pt)) and items:
            line_id = items[0][1].line_id
            for idx_c, cb in line_chars_map.get(line_id, []):
                if cb.span_id == span_id:
                    continue
                seg, uimg = _get_seg(idx_c)
                if seg is None or uimg is None:
                    continue
                if not anchors and _is_baseline_anchor(cb.char):
                    anchors.append(float(seg.core_y1))
                if not latin_cap_hs_pt and _is_latin_cap(cb.char):
                    latin_cap_hs_pt.append(seg.core_h / uimg.sy)
                elif not cjk_hs_pt and _is_cjk(cb.char):
                    cjk_hs_px.append(float(seg.core_h))
                    cjk_hs_pt.append(seg.core_h / uimg.sy)

        if anchors:
            base_px = float(np.median(anchors))
        elif hangul_bots:
            ch_med = float(np.median(cjk_hs_px)) if cjk_hs_px else 0.0
            base_px = float(np.median(hangul_bots)) - _HANGUL_BELOW_BASELINE * ch_med
        elif items and items[0][1].has_baseline:
            p_base = items[0][1].origin_disp * fallback_uimg.m_d2u
            base_px = float(p_base.y)
        elif items:
            _, y0_u, _, y1_u = fallback_uimg.disp_to_upright(items[0][1].bbox_disp)
            base_px = y1_u - 0.14 * (y1_u - y0_u)
        else:
            base_px = float(uy1) - 0.14 * (uy1 - uy0)

        if latin_cap_hs_pt:
            cap_pt = float(np.median(latin_cap_hs_pt))
        elif cjk_hs_pt:
            cap_pt = float(np.median(cjk_hs_pt)) * _CJK_TO_CAP
        elif items:
            cap_pt = float(np.median([cb.bbox_disp.height for _, cb in items])) * 0.72
        else:
            cap_pt = (uy1 - uy0) / fallback_uimg.sy * 0.72

        res = (base_px, max(1.0, cap_pt))
        span_metrics_memo[span_id] = res
        return res

    # 2. Analyse original text inside the selected region BEFORE erasing.
    orig_in_rect: list[tuple[int, _CharBox]] = []
    for idx_c, cb in enumerate(page_chars):
        cx = (cb.bbox_disp.x0 + cb.bbox_disp.x1) * 0.5
        cy = (cb.bbox_disp.y0 + cb.bbox_disp.y1) * 0.5
        if rect_disp.x0 - 0.5 <= cx <= rect_disp.x1 + 0.5 and rect_disp.y0 - 0.5 <= cy <= rect_disp.y1 + 0.5:
            orig_in_rect.append((idx_c, cb))
    orig_in_rect.sort(key=lambda it: it[1].bbox_disp.x0)

    orig_segs: list[tuple[_CharBox, _SegmentedGlyph | None]] = []
    target_anchors: list[float] = []
    target_hangul_bots: list[float] = []
    target_latin_cap_hs_px: list[float] = []
    target_cjk_hs_px: list[float] = []
    target_inks: list[np.ndarray] = []
    digit_advs_px: list[float] = []
    gaps_px: list[float] = []

    prev_seg: _SegmentedGlyph | None = None
    for idx_c, cb in orig_in_rect:
        seg, uimg = _get_seg(idx_c)
        orig_segs.append((cb, seg))
        if seg is not None and uimg is target_uimg:
            if _is_baseline_anchor(cb.char):
                target_anchors.append(float(seg.core_y1))
            elif _is_cjk(cb.char):
                target_hangul_bots.append(float(seg.core_y1))
            if _is_latin_cap(cb.char):
                target_latin_cap_hs_px.append(float(seg.core_h))
            elif _is_cjk(cb.char):
                target_cjk_hs_px.append(float(seg.core_h))
            target_inks.append(seg.ink_color)
            if prev_seg is not None:
                gap = float(seg.core_x0 - prev_seg.core_x1)
                if 0.0 <= gap <= 0.6 * max(seg.core_h, prev_seg.core_h, 6.0):
                    gaps_px.append(gap)
            prev_seg = seg
        else:
            prev_seg = None
        if cb.char.isdigit():
            adv_px = cb.advance_pt * target_uimg.sx
            if seg is None or adv_px >= seg.core_w * 0.85:
                digit_advs_px.append(adv_px)

    reg_base, reg_cap, reg_ink, dst_paper = _segment_region_components(target_uimg, ux0, uy0, ux1, uy1)
    has_cjk_new = any(_is_cjk(c) for c in new_text)

    if target_latin_cap_hs_px:
        med_lat = float(np.median(target_latin_cap_hs_px))
        # Guard against OCR char boxes polluted by stamp/frame borders above/below the glyphs.
        if reg_cap is not None and med_lat > 1.35 * reg_cap:
            med_lat = reg_cap
        target_cap_h_px = med_lat
        target_cjk_h_px = (
            float(np.median(target_cjk_hs_px))
            if target_cjk_hs_px
            else target_cap_h_px / _CJK_TO_CAP
        )
    elif target_cjk_hs_px:
        med_cjk = float(np.median(target_cjk_hs_px))
        if reg_cap is not None and med_cjk > 1.35 * reg_cap:
            med_cjk = reg_cap
        target_cjk_h_px = med_cjk
        target_cap_h_px = target_cjk_h_px * _CJK_TO_CAP
    elif reg_cap is not None:
        if has_cjk_new:
            target_cjk_h_px = reg_cap
            target_cap_h_px = reg_cap * _CJK_TO_CAP
        else:
            target_cap_h_px = reg_cap
            target_cjk_h_px = reg_cap / _CJK_TO_CAP
    elif orig_in_rect:
        target_cap_h_px = float(np.median([cb.bbox_disp.height for _, cb in orig_in_rect])) * target_uimg.sy * 0.72
        target_cjk_h_px = target_cap_h_px / _CJK_TO_CAP
    else:
        target_cap_h_px = max(6.0, 0.68 * (uy1 - uy0))
        target_cjk_h_px = target_cap_h_px / _CJK_TO_CAP

    if target_anchors:
        target_baseline_px = float(np.median(target_anchors))
    elif target_hangul_bots:
        target_baseline_px = float(np.median(target_hangul_bots)) - _HANGUL_BELOW_BASELINE * target_cjk_h_px
    elif reg_base is not None:
        target_baseline_px = (
            reg_base - _HANGUL_BELOW_BASELINE * target_cjk_h_px if has_cjk_new else reg_base
        )
    elif orig_in_rect and orig_in_rect[0][1].has_baseline:
        target_baseline_px = float((orig_in_rect[0][1].origin_disp * target_uimg.m_d2u).y)
    else:
        target_baseline_px = float(uy0) + 0.80 * (uy1 - uy0)

    target_cap_h_pt = target_cap_h_px / target_uimg.sy
    target_cjk_h_pt = target_cjk_h_px / target_uimg.sy
    n_ch = target_uimg.work.shape[2]
    cmyk = n_ch == 4

    if target_inks:
        dst_ink_color = np.median(np.stack(target_inks, axis=0), axis=0).astype(np.float32)
    elif reg_ink is not None:
        dst_ink_color = reg_ink
    elif target_uimg.bilevel:
        dst_ink_color = np.zeros(n_ch, np.float32)
    elif cmyk:
        dst_ink_color = np.array([0.0, 0.0, 0.0, 220.0], np.float32)
    else:
        dst_ink_color = np.full(n_ch, 32.0, np.float32)

    # Whole-word fallback on dark covers/backgrounds: ensure replacement glyphs have readable contrast.
    if not target_uimg.bilevel and not cmyk and float(np.mean(dst_paper)) < 95.0:
        if float(np.max(np.abs(dst_ink_color - dst_paper))) < 45.0:
            dst_ink_color = np.full(n_ch, 235.0, np.float32)

    segmentation_failed = (not any(s is not None for _, s in orig_segs)) and (reg_cap is None)

    # Also measure digit advance from nearby same-height digits if the target had none.
    if not digit_advs_px:
        for cb in page_chars:
            if cb.char.isdigit() and 0.75 * target_cap_h_pt <= cb.bbox_disp.height <= 1.55 * target_cap_h_pt:
                digit_advs_px.append(cb.advance_pt * target_uimg.sx)
    orig_digit_adv_px = float(np.median(digit_advs_px)) if digit_advs_px else None
    orig_gap_px = float(np.median(gaps_px)) if gaps_px else max(2.0, 0.13 * target_cap_h_px)
    est_box_h_pt = float(np.median([cb.bbox_disp.height for _, cb in orig_in_rect])) if orig_in_rect else target_cap_h_pt / 0.72

    # 3. For each character in new_text, look up the nearest same-character, ±10% height match
    #    on the current page image, or fall back to rendering with fonts.resolve.
    same_slots = (
        len(new_text) > 0
        and len(new_text) == len(orig_segs)
        and all(_char_category(a) == _char_category(cb.char) for a, (cb, _) in zip(new_text, orig_segs))
    )
    target_center = pymupdf.Point((rect_disp.x0 + rect_disp.x1) * 0.5, (rect_disp.y0 + rect_disp.y1) * 0.5)

    # Index page chars by character for fast ephemeral lookup.
    by_char: dict[str, list[int]] = {}
    for idx_c, cb in enumerate(page_chars):
        by_char.setdefault(cb.char, []).append(idx_c)

    fallback_chain: fonts.FontChain | None = None
    fallback_primary_size: float | None = None
    fallback_pil_cache: dict[tuple[str, float], ImageFont.FreeTypeFont] = {}
    fallback_basename: str | None = None

    def _ensure_fallback_chain() -> tuple[fonts.FontChain, float]:
        nonlocal fallback_chain, fallback_primary_size
        if fallback_chain is None:
            fclass = font_class or "serif"
            fallback_chain = fonts.resolve("", fclass)
            primary_pil = _calibrate_pil_font(
                fallback_chain.primary,
                target_cap_h_px,
                target_cjk_h_px=target_cjk_h_px if has_cjk_new else None,
                sample_text=new_text,
            )
            fallback_primary_size = float(
                getattr(primary_pil, "size", max(8, int(round(target_cap_h_px / 0.72))))
            )
            fallback_pil_cache[(fallback_chain.primary, 1.0)] = primary_pil
        return fallback_chain, fallback_primary_size  # type: ignore[return-value]

    def _pil_face_for_run(run: fonts.FontRun, primary_size: float) -> tuple[ImageFont.FreeTypeFont, str]:
        key = (run.path, run.scale)
        pil_font = fallback_pil_cache.get(key)
        if pil_font is None:
            scaled = max(6, int(round(primary_size * run.scale)))
            pil_font = _load_pil_font(run.path, scaled)
            fallback_pil_cache[key] = pil_font
        return pil_font, os.path.basename(run.path)

    plans: list[_GlyphPlan | None] = []
    pending_fallback: list[tuple[int, str]] = []
    for pos_i, ch in enumerate(new_text):
        if ch.isspace():
            plans.append(
                _GlyphPlan(
                    char=ch, source="space", alpha=None, core_left=0, core_w=0,
                    dy_top=0.0, advance_px=max(4.0, 0.35 * target_cap_h_px), ink_color=None,
                )
            )
            continue

        if same_slots:
            sb = orig_segs[pos_i][0].bbox_disp
            ref_pt = pymupdf.Point((sb.x0 + sb.x1) * 0.5, (sb.y0 + sb.y1) * 0.5)
        elif len(new_text) > 1:
            frac = (pos_i + 0.5) / len(new_text)
            ref_pt = pymupdf.Point(rect_disp.x0 + rect_disp.width * frac, target_center.y)
        else:
            ref_pt = target_center

        cands = by_char.get(ch, [])
        # Prefer high-confidence OCR boxes over low-confidence ones, then nearest Euclidean distance.
        def _cand_key(idx_c: int) -> tuple[int, float]:
            cb = page_chars[idx_c]
            cx = (cb.bbox_disp.x0 + cb.bbox_disp.x1) * 0.5
            cy = (cb.bbox_disp.y0 + cb.bbox_disp.y1) * 0.5
            dist = math.hypot(cx - ref_pt.x, cy - ref_pt.y)
            low_conf = 1 if cb.confidence < 0.70 else 0
            return (low_conf, dist)

        chosen_plan: _GlyphPlan | None = None
        for idx_c in sorted(cands, key=_cand_key):
            cb = page_chars[idx_c]
            if cb.confidence < 0.55:
                continue
            if not _is_span_trusted(cb.span_id):
                continue
            # Loose box-height pre-filter before running connected components.
            if not (0.45 * est_box_h_pt <= cb.bbox_disp.height <= 2.1 * max(est_box_h_pt, target_cap_h_pt)):
                continue

            seg, src_uimg = _get_seg(idx_c)
            if seg is None or src_uimg is None:
                continue

            src_base_px, src_span_cap_pt = _span_baseline_and_cap(cb.span_id, src_uimg)
            if _is_cjk(ch):
                cand_h_pt = seg.core_h / src_uimg.sy
                ref_h_pt = target_cjk_h_pt
            elif _is_latin_cap(ch):
                cand_h_pt = seg.core_h / src_uimg.sy
                ref_h_pt = target_cap_h_pt
            else:
                cand_h_pt = src_span_cap_pt
                ref_h_pt = target_cap_h_pt
            if abs(cand_h_pt - ref_h_pt) / max(ref_h_pt, 1e-6) > HEIGHT_TOLERANCE:
                continue

            alpha = seg.alpha
            dy_top = float(seg.gy0) - src_base_px
            core_left = seg.core_x0 - seg.gx0
            core_w = seg.core_w

            # Rescale ONLY when source and destination image strips have different DPI (>2%).
            rx = target_uimg.sx / src_uimg.sx
            ry = target_uimg.sy / src_uimg.sy
            if abs(rx - 1.0) > 0.02 or abs(ry - 1.0) > 0.02:
                nw = max(1, int(round(alpha.shape[1] * rx)))
                nh = max(1, int(round(alpha.shape[0] * ry)))
                interp = cv2.INTER_NEAREST if target_uimg.bilevel else cv2.INTER_LINEAR
                alpha = cv2.resize(alpha, (nw, nh), interpolation=interp)
                if target_uimg.bilevel:
                    alpha = (alpha >= 0.5).astype(np.float32)
                dy_top *= ry
                core_left = int(round(core_left * rx))
                core_w = max(1, int(round(core_w * rx)))
            elif target_uimg.bilevel and not src_uimg.bilevel:
                alpha = (alpha >= 0.5).astype(np.float32)

            src_adv_px = cb.advance_pt * target_uimg.sx
            if ch.isdigit() and orig_digit_adv_px is not None and orig_digit_adv_px >= core_w + 1:
                adv_px = orig_digit_adv_px
            elif core_w + 1.0 <= src_adv_px <= max(core_w * 2.0, core_w + 0.55 * target_cap_h_px):
                adv_px = src_adv_px
            else:
                gap_use = orig_gap_px * (0.75 if ch in _PUNCT_CHARS else 1.0)
                adv_px = float(core_w) + max(1.5, gap_use)

            # Use the target line's measured ink color when available (same channel count), else source ink.
            use_ink = dst_ink_color if dst_ink_color.shape == (n_ch,) else (
                seg.ink_color if seg.ink_color.shape == (n_ch,) else dst_ink_color
            )
            unrot_src = rect_from_displayed(page, cb.bbox_disp)
            cx = (cb.bbox_disp.x0 + cb.bbox_disp.x1) * 0.5
            cy = (cb.bbox_disp.y0 + cb.bbox_disp.y1) * 0.5
            dist_pt = math.hypot(cx - ref_pt.x, cy - ref_pt.y)
            chosen_plan = _GlyphPlan(
                char=ch, source="cloned", alpha=alpha, core_left=core_left, core_w=core_w,
                dy_top=dy_top, advance_px=adv_px, ink_color=use_ink,
                source_bbox_unrot=[round(v, 2) for v in unrot_src],
                distance_pt=round(dist_pt, 2),
            )
            break

        if chosen_plan is not None:
            plans.append(chosen_plan)
        else:
            pending_fallback.append((len(plans), ch))
            plans.append(None)

    if pending_fallback:
        chain, primary_size = _ensure_fallback_chain()
        fallback_text = "".join(ch for _, ch in pending_fallback)
        runs = chain.runs(fallback_text)
        cursor = 0
        for run in runs:
            pil_font, fbase = _pil_face_for_run(run, primary_size)
            if fallback_basename is None:
                fallback_basename = fbase
            for ch in run.text:
                plan_idx, _ = pending_fallback[cursor]
                cursor += 1
                plans[plan_idx] = _render_fallback_glyph(
                    ch, pil_font, fbase,
                    bilevel=target_uimg.bilevel,
                    sx=target_uimg.sx, sy=target_uimg.sy,
                    ink_color=dst_ink_color,
                    digit_adv_px=orig_digit_adv_px,
                )

    plans_resolved: list[_GlyphPlan] = [p for p in plans if p is not None]
    plans = plans_resolved  # type: ignore[assignment]

    # 4. Determine horizontal positions inside [ux0, work_ux1] aligned to original text.
    eff_align = align
    if eff_align == "auto":
        eff_align = "right" if (new_text.strip() and re.fullmatch(r"[\d,.\-]+", new_text.strip())) else "left"

    orig_ux1 = ux1
    work_ux1 = ux1
    eff_rect = rect
    expanded_right = False
    avail_w = float(work_ux1 - ux0)
    # Measure original ink horizontal span inside [ux0, ux1] for anchoring.
    valid_orig_xs = [(s.core_x0, s.core_x1) for _, s in orig_segs if s is not None]
    if valid_orig_xs:
        anchor_left = float(max(ux0, min(a for a, _ in valid_orig_xs)))
        anchor_right = float(min(ux1, max(b for _, b in valid_orig_xs)))
    else:
        pad_edge = min(4.0, 0.05 * avail_w)
        anchor_left = float(ux0) + pad_edge
        anchor_right = float(ux1) - pad_edge

    # Compute each glyph's core-ink x placement (relative to ux0).
    overflow = False
    extra_width_pt = 0.0
    used_scale_x = 1.0
    used_size_scale = 1.0
    paste_positions: list[tuple[int, int]] = []  # (paste_x0_rel, paste_y0_rel)

    if same_slots and all(s is not None for _, s in orig_segs):
        # Exact 1-to-1 slot preservation: center each replacement glyph in its original slot.
        for g, (_, orig_s) in zip(plans, orig_segs):
            assert orig_s is not None
            slot_cx = 0.5 * (orig_s.core_x0 + orig_s.core_x1)
            px = int(round(slot_cx - 0.5 * g.core_w - g.core_left)) - ux0
            py = int(round(target_baseline_px + g.dy_top)) - uy0
            paste_positions.append((px, py))
    else:
        # Printed-line fitting order:
        # 1) free paper to the right (up to cell border / page margin - 18 pt / neighbor ink),
        # 2) tighter letter spacing,
        # 3) horizontal condense down to 70 %,
        # 4) size down to 85 % with baseline kept (refuse only if < 60 % width needed).
        advs = [g.advance_px for g in plans]
        if plans and plans[-1].source != "space" and plans[-1].core_w > 0:
            # The last character has no following character, so drop trailing inter-char gap.
            advs[-1] = min(advs[-1], float(plans[-1].core_w) + 1.0)
        total_w = sum(advs)
        if total_w > avail_w and plans:
            # Stage 1: expand into free paper to the right (only when reflow/expand_right is enabled).
            if expand_right:
                free_limit = _free_right_limit_px(target_uimg, page, ux0, uy0, orig_ux1, uy1)
                if max_right_disp is not None:
                    cap_x_px, _, _, _ = target_uimg.disp_to_upright(
                        pymupdf.Rect(max_right_disp, rect_disp.y0, max_right_disp, rect_disp.y1)
                    )
                    free_limit = min(free_limit, max(orig_ux1, int(math.floor(cap_x_px))))
                if free_limit > orig_ux1 + 1:
                    desired_ux1 = min(free_limit, ux0 + int(math.ceil(total_w)) + 2)
                    cand_disp = target_uimg.upright_to_disp_rect(ux0, uy0, desired_ux1, uy1)
                    cand_rect = rect | rect_from_displayed(page, cand_disp)
                    _, _, cand_rx1_f, _ = target_uimg.disp_to_upright(
                        rect_to_displayed(page, overlay.raster_selection(target_p, cand_rect))
                    )
                    safe_ux1 = (
                        min(free_limit, int(math.floor(cand_rx1_f + 1e-4)))
                        if target_uimg.axis_aligned
                        else min(free_limit, int(math.ceil(cand_rx1_f - 1e-6)))
                    )
                    if safe_ux1 > orig_ux1:
                        work_ux1 = safe_ux1
                        eff_rect = cand_rect
                        expanded_right = True
                        avail_w = float(work_ux1 - ux0)
                        if eff_align == "right":
                            anchor_right = float(work_ux1) - min(4.0, 0.05 * avail_w)

            if total_w > avail_w:
                # Stage 2: tighten inter-character spacing down to tight core width + 0.5 px.
                min_advs = [
                    max(2.0, g.advance_px * 0.65) if g.source == "space" else float(g.core_w) + 0.5
                    for g in plans
                ]
                min_tot = sum(min_advs)
                if min_tot <= avail_w and total_w > min_tot:
                    t = (avail_w - min_tot) / (total_w - min_tot)
                    advs = [mn + t * (av - mn) for mn, av in zip(min_advs, advs)]
                    total_w = sum(advs)
                else:
                    raw_ratio = avail_w / max(min_tot, 1.0)
                    if enforce_room:
                        floor_ratio = MIN_WIDTH_RATIO if min_scale_x is None else min_scale_x
                        if raw_ratio < floor_ratio - 1e-6:
                            shortfall_pt = round((min_tot * floor_ratio - avail_w) / target_uimg.sx, 2)
                            return {
                                "page": page_number,
                                "rect": [round(float(v), 2) for v in rect],
                                "mode": MODE_NAME,
                                "route": info.route,
                                "status": "no_room",
                                "overflow": True,
                                "extra_width_pt": shortfall_pt,
                                "shortfall_pt": shortfall_pt,
                                "suggestion": (
                                    f"Replacement exceeds available scan line width by {shortfall_pt:.1f} pt "
                                    f"even at {int(round(floor_ratio * 100))}% width "
                                    f"({int(round(MIN_EXTENDED_CONDENSE_X * 100))}% condense + "
                                    f"{int(round(MIN_EXTENDED_SIZE_SCALE * 100))}% size); "
                                    "use a shorter replacement."
                                ),
                            }
                        # Stage 3: horizontal condense down to 70% at full height.
                        if raw_ratio >= MIN_CONDENSE_X:
                            used_scale_x = min(1.0, raw_ratio)
                            used_size_scale = 1.0
                        elif raw_ratio >= MIN_CONDENSE_X * MIN_SIZE_SCALE:
                            # Stage 4: size down to 85% at 70% condense, keeping baseline locked.
                            used_scale_x = MIN_CONDENSE_X
                            used_size_scale = max(MIN_SIZE_SCALE, min(1.0, raw_ratio / MIN_CONDENSE_X))
                        elif raw_ratio >= MIN_CONDENSE_X * MIN_EXTENDED_SIZE_SCALE:
                            # Stage 5a: extend size down to 65% at 70% condense, keeping baseline locked.
                            used_scale_x = MIN_CONDENSE_X
                            used_size_scale = max(MIN_EXTENDED_SIZE_SCALE, min(MIN_SIZE_SCALE, raw_ratio / MIN_CONDENSE_X))
                        else:
                            # Stage 5b: extend horizontal condense down to 50% at 65% size (baseline locked).
                            used_size_scale = MIN_EXTENDED_SIZE_SCALE
                            used_scale_x = max(
                                MIN_EXTENDED_CONDENSE_X,
                                min(MIN_CONDENSE_X, raw_ratio / MIN_EXTENDED_SIZE_SCALE),
                            )
                        eff_scale_x = used_scale_x * used_size_scale
                        advs = [mn * eff_scale_x for mn in min_advs]
                        for g in plans:
                            if g.alpha is not None and (eff_scale_x < 0.995 or used_size_scale < 0.995):
                                nw = max(1, int(round(g.alpha.shape[1] * eff_scale_x)))
                                nh = max(1, int(round(g.alpha.shape[0] * used_size_scale)))
                                interp = cv2.INTER_NEAREST if target_uimg.bilevel else cv2.INTER_AREA
                                g.alpha = cv2.resize(g.alpha, (nw, nh), interpolation=interp)
                                if target_uimg.bilevel:
                                    g.alpha = (g.alpha >= 0.5).astype(np.float32)
                                g.dy_top *= used_size_scale
                                g.core_left = int(round(g.core_left * eff_scale_x))
                                g.core_w = max(1, int(round(g.core_w * eff_scale_x)))
                        total_w = sum(advs)
                    else:
                        overflow = True
                        extra_width_pt = round((min_tot - avail_w) / target_uimg.sx, 2)
                        if min_scale_x is not None and raw_ratio < min_scale_x - 1e-6:
                            return {
                                "page": page_number,
                                "rect": [round(float(v), 2) for v in rect],
                                "mode": MODE_NAME,
                                "route": info.route,
                                "status": "no_room",
                                "overflow": True,
                                "extra_width_pt": extra_width_pt,
                                "suggestion": (
                                    f"Replacement exceeds selected scan region by {extra_width_pt:.1f} pt "
                                    f"even at {int(round(min_scale_x * 100))}% width; use a shorter replacement."
                                ),
                            }
                        used_scale_x = max(0.35, raw_ratio)
                        advs = [mn * used_scale_x for mn in min_advs]
                        for g in plans:
                            if g.alpha is not None and used_scale_x < 0.99:
                                nw = max(1, int(round(g.alpha.shape[1] * used_scale_x)))
                                interp = cv2.INTER_NEAREST if target_uimg.bilevel else cv2.INTER_AREA
                                g.alpha = cv2.resize(g.alpha, (nw, g.alpha.shape[0]), interpolation=interp)
                                if target_uimg.bilevel:
                                    g.alpha = (g.alpha >= 0.5).astype(np.float32)
                                g.core_left = int(round(g.core_left * used_scale_x))
                                g.core_w = max(1, int(round(g.core_w * used_scale_x)))
                        total_w = sum(advs)

        if eff_align == "right":
            x_cur = anchor_right - total_w
        elif eff_align == "center":
            x_cur = ux0 + 0.5 * (avail_w - total_w)
        else:
            x_cur = anchor_left
        # Keep the entire laid-out run strictly within [ux0, work_ux1] whenever it fits.
        if total_w <= avail_w:
            if x_cur < ux0:
                x_cur = float(ux0)
            if x_cur + total_w > work_ux1:
                x_cur = float(work_ux1) - total_w

        for g, adv in zip(plans, advs):
            slot_cx = x_cur + 0.5 * adv
            px = int(round(slot_cx - 0.5 * g.core_w - g.core_left)) - ux0
            py = int(round(target_baseline_px + g.dy_top)) - uy0
            paste_positions.append((px, py))
            x_cur += adv

    # A misregistered OCR baseline or source slot can put an otherwise fitting
    # digit across the edge. Fit the actual bitmap, including its antialiasing.
    for i, (glyph, (px, py)) in enumerate(zip(plans, paste_positions)):
        if glyph.alpha is None:
            continue
        h, w = glyph.alpha.shape
        factor = min(1.0, (uy1 - uy0) / h, (work_ux1 - ux0) / w)
        if factor < 1:
            w, h = max(1, round(w * factor)), max(1, round(h * factor))
            glyph.alpha = cv2.resize(glyph.alpha, (w, h), interpolation=cv2.INTER_AREA)
        paste_positions[i] = (int(np.clip(px, 0, work_ux1 - ux0 - w)), int(np.clip(py, 0, uy1 - uy0 - h)))

    # 5. Erase ONLY the original selected printed region [ux0, orig_ux1], then composite glyphs.
    seed = zlib.crc32(f"{page_number}|{rect.x0:.2f},{rect.y0:.2f},{rect.x1:.2f},{rect.y1:.2f}".encode())
    dirty_images: dict[int, tuple[np.ndarray, bool]] = {}

    if target_uimg.axis_aligned and target_uimg.upright is not None:
        # Erase in upright coordinates so horizontal/vertical rule protection aligns with reading axes.
        before_roi = target_uimg.upright[uy0:uy1, ux0:orig_ux1].copy()
        erased_full = erase.erase_region(
            np.ascontiguousarray(target_uimg.upright),
            (ux0, uy0, orig_ux1, uy1),
            protect_lines=True,
            seed=seed,
        )
        # Single-unit fallback: when glyph segmentation failed on merged/ornate ink and
        # protect_lines left the word untouched, erase the whole word box unless a continuous
        # table rule extends beyond the selection edges.
        if segmentation_failed and not target_uimg.bilevel:
            ink_before, _, _ = _binarize_upright_crop(before_roi, False)
            if int(ink_before.sum()) >= 8:
                er_sub = erased_full[uy0:uy1, ux0:orig_ux1]
                changed_ink = (np.abs(er_sub.astype(np.int16) - before_roi.astype(np.int16)).max(axis=2) > 12) & ink_before
                if float(changed_ink.sum()) < 0.15 * float(ink_before.sum()):
                    pad_ext = 6
                    has_outer_rule = False
                    if ux0 >= pad_ext and orig_ux1 + pad_ext <= img_w:
                        l_ext, _, _ = _binarize_upright_crop(target_uimg.upright[uy0:uy1, ux0 - pad_ext:ux0], False)
                        r_ext, _, _ = _binarize_upright_crop(target_uimg.upright[uy0:uy1, orig_ux1:orig_ux1 + pad_ext], False)
                        if (l_ext.mean(axis=1) > 0.65).any() and (r_ext.mean(axis=1) > 0.65).any():
                            has_outer_rule = True
                    if not has_outer_rule:
                        erased_full = erase.erase_region(
                            np.ascontiguousarray(target_uimg.upright),
                            (ux0, uy0, orig_ux1, uy1),
                            protect_lines=False,
                            seed=seed,
                        )
        region_f = target_uimg.upright[uy0:uy1, ux0:work_ux1].astype(np.float32)
        region_f[:, :orig_ux1 - ux0] = erased_full[uy0:uy1, ux0:orig_ux1].astype(np.float32)
        cleared_upright = (before_roi[..., 0] < 128) & (erased_full[uy0:uy1, ux0:orig_ux1, 0] >= 128)

        for g, (px, py) in zip(plans, paste_positions):
            _composite_glyph(
                region_f, g, px, py,
                bilevel=target_uimg.bilevel, cmyk=cmyk,
                dst_paper=dst_paper, fallback_ink=dst_ink_color,
            )

        out_roi = np.rint(region_f).clip(0, 255).astype(np.uint8)
        target_uimg.upright[uy0:uy1, ux0:work_ux1] = out_roi
        target_uimg.sync_work_to_raw()
        target_uimg.dirty = True
        dirty_images[target_p.xref] = (target_uimg.raw, target_uimg.is_mask)

        if mask_kind is not None and bgs:
            pr = overlay.inward_pixels(target_p, rect)
            # Map upright cleared mask back to raw pixel orientation for MRC background cleanup.
            raw_cleared_full = np.zeros(target_uimg.work.shape[:2], dtype=bool)
            # Mirror view transform on boolean array.
            m = target_uimg.m_d2i
            if abs(m.b) < 1e-6 and abs(m.c) < 1e-6:
                v_clr = raw_cleared_full
                if m.d < 0:
                    v_clr = v_clr[::-1, :]
                if m.a < 0:
                    v_clr = v_clr[:, ::-1]
            else:
                v_clr = raw_cleared_full.swapaxes(0, 1)
                if m.c < 0:
                    v_clr = v_clr[::-1, :]
                if m.b < 0:
                    v_clr = v_clr[:, ::-1]
            v_clr[uy0:uy1, ux0:orig_ux1] = cleared_upright
            _erase_mrc_backgrounds(
                doc, page, target_p, rect, pr,
                raw_cleared_full[pr.y0:pr.y1, pr.x0:pr.x1],
                bgs, seed, dirty_images,
            )
    else:
        # Oblique placement fallback: erase on raw pixels masked to quad, warp composited patch back.
        pr = overlay.inward_pixels(target_p, rect)
        quad_mask = overlay.inward_mask(target_p, rect, pr)
        erased_raw = erase.erase_region(target_uimg.work, (pr.x0, pr.y0, pr.x1, pr.y1), protect_lines=True, seed=seed)
        cleared = (target_uimg.work[pr.y0:pr.y1, pr.x0:pr.x1, 0] < 128) & (erased_raw[pr.y0:pr.y1, pr.x0:pr.x1, 0] >= 128)
        if quad_mask is not None:
            cleared &= quad_mask
            np.copyto(target_uimg.work[pr.y0:pr.y1, pr.x0:pr.x1], erased_raw[pr.y0:pr.y1, pr.x0:pr.x1], where=quad_mask[..., None])
        else:
            target_uimg.work[...] = erased_raw

        # Render upright glyph alpha + ink canvas and warp onto raw patch.
        erased_upright = target_uimg.crop_upright(ux0, uy0, work_ux1, uy1).astype(np.float32)
        for g, (px, py) in zip(plans, paste_positions):
            _composite_glyph(
                erased_upright, g, px, py,
                bilevel=target_uimg.bilevel, cmyk=cmyk,
                dst_paper=dst_paper, fallback_ink=dst_ink_color,
            )
        pr_eff = overlay.inward_pixels(target_p, eff_rect)
        quad_eff = overlay.inward_mask(target_p, eff_rect, pr_eff)
        m_u2i = ~target_uimg.m_d2u * target_uimg.m_d2i
        m_p2r = pymupdf.Matrix(1, 0, 0, 1, ux0, uy0) * m_u2i * pymupdf.Matrix(1, 0, 0, 1, -pr_eff.x0, -pr_eff.y0)
        mc = pixel_center_matrix(m_p2r)
        m23 = np.array([[mc.a, mc.c, mc.e], [mc.b, mc.d, mc.f]], dtype=np.float64)
        warped = cv2.warpAffine(
            np.rint(erased_upright).clip(0, 255).astype(np.uint8),
            m23, (pr_eff.width, pr_eff.height),
            flags=(cv2.INTER_NEAREST if target_uimg.bilevel else cv2.INTER_LINEAR),
            borderMode=cv2.BORDER_TRANSPARENT,
            dst=target_uimg.work[pr_eff.y0:pr_eff.y1, pr_eff.x0:pr_eff.x1].copy(),
        )
        if warped.ndim == 2:
            warped = warped[..., None]
        if quad_eff is not None:
            np.copyto(target_uimg.work[pr_eff.y0:pr_eff.y1, pr_eff.x0:pr_eff.x1], warped, where=quad_eff[..., None])
        else:
            target_uimg.work[pr_eff.y0:pr_eff.y1, pr_eff.x0:pr_eff.x1] = warped
        target_uimg.sync_work_to_raw()
        target_uimg.dirty = True
        dirty_images[target_p.xref] = (target_uimg.raw, target_uimg.is_mask)
        if mask_kind is not None and bgs:
            _erase_mrc_backgrounds(doc, page, target_p, rect, pr, cleared, bgs, seed, dirty_images)

    if parent_xref is not None and any(g.alpha is not None for g in plans):
        _contrast_mrc_foreground(doc, page, parent_xref, top_p, eff_rect, dirty_images)

    # 6. Re-encode modified page image(s) in place (cloning per page if shared;
    #    isolating unstaged JPX streams so untouched exterior pixels never drift).
    log = provenance.log_entry(page=page_number, rect=eff_rect, mode=MODE_NAME)
    log["selections"] = [eff_rect]
    encoding_used = _reencode_dirty_images(doc, page, dirty_images, imgs, target_p, log)

    # 7. Sync searchable hidden text layer in stream reading order using standard fonts only.
    clean_text = new_text.strip()
    if layer_rect is not None:
        # OCR word bounds describe ink. A coarse hidden line can lay out its
        # characters at different positions, so remove its matched run separately.
        _sync_hidden_text_in_order(page, [pymupdf.Rect(layer_rect)], eff_rect, clean_text)
    elif has_hidden_overlap:
        inset = min(0.4, rect.width * 0.1, rect.height * 0.1)
        redact_r = rect + (inset, inset, -inset, -inset)
        _sync_hidden_text_in_order(page, [redact_r], eff_rect if expanded_right else redact_r, clean_text)
    elif clean_text:
        overlay.insert_hidden_text(page, eff_rect, clean_text)

    # 8. Mandatory provenance log (never records old/new strings; mode is always "edit-printed").
    overlay.write_raster_log(doc, [log])

    cloned_chars = [g.char for g in plans if g.source == "cloned"]
    rendered_chars = [g.char for g in plans if g.source == "rendered"]
    char_report = []
    for g in plans:
        entry: dict[str, Any] = {"char": g.char, "source": g.source}
        if g.source == "cloned":
            entry["source_bbox"] = g.source_bbox_unrot
            entry["distance_pt"] = g.distance_pt
        elif g.source == "rendered":
            entry["font"] = g.font_name
        char_report.append(entry)

    out_report: dict[str, Any] = {
        "page": page_number,
        "rect": [round(float(v), 2) for v in eff_rect],
        "mode": MODE_NAME,
        "route": info.route,
        "encoding": encoding_used,
        "align": eff_align,
        "text_source": text_source,
        "cloned": cloned_chars,
        "rendered": rendered_chars,
        "cloned_count": len(cloned_chars),
        "rendered_count": len(rendered_chars),
        "fallback_font": fallback_basename,
        "fallback_unit": bool(segmentation_failed),
        "characters": char_report,
        "overflow": overflow,
        "extra_width_pt": extra_width_pt,
        "scale_x": round(used_scale_x, 4),
        "size_scale": round(used_size_scale, 4),
    }
    if expanded_right:
        out_report["affected_rect"] = [round(float(v), 2) for v in eff_rect]
    return out_report


def _sync_hidden_text_in_order(
    page: pymupdf.Page,
    redact_rects: list[pymupdf.Rect],
    insert_rect: pymupdf.Rect,
    text: str,
) -> None:
    """Replace hidden OCR text at its original stream position in reading order."""
    insertions = [(text, insert_rect)] if text else []
    if redact_rects:
        try:
            from . import reflow as _reflow

            _reflow._replace_hidden_run(page, redact_rects, insertions)
            return
        except (ValueError, RuntimeError, KeyError):
            pass
        overlay.redact_text_only(page, redact_rects)
    if text:
        overlay.insert_hidden_text(page, insert_rect, text)


def _clusters_are_only_speckles(page: pymupdf.Page, plan: Any) -> bool:
    """True when every planned right-side shift cluster is only scanner dust, not real glyphs."""
    clusters = getattr(plan, "clusters", None) or ()
    if not clusters:
        return False
    cap_pt = max(6.0, float(getattr(plan, "cap_h_px", 12.0)) / max(1.0, float(plan.edit_box_px[3] - plan.edit_box_px[1])) * max(1.0, rect_to_displayed(page, pymupdf.Rect(plan.rect)).height))
    scale = 2.0
    min_h_px = max(4, int(round(0.35 * cap_pt * scale)))
    min_area_px = max(14, int(round(0.12 * (cap_pt * scale) ** 2)))
    for cl in clusters:
        box = pymupdf.Rect(cl.bbox_disp) & page.rect
        if box.is_empty:
            continue
        pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=box + (-1, -1, 1, 1), colorspace=pymupdf.csGRAY, alpha=False)
        if pix.width <= 0 or pix.height <= 0:
            continue
        gray = np.frombuffer(pix.samples_mv, np.uint8).reshape(pix.height, pix.width)
        paper = float(np.percentile(gray, 90))
        ink = gray < min(210.0, paper - 28.0)
        if not ink.any():
            continue
        n_cc, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
        for k in range(1, n_cc):
            area = int(stats[k, cv2.CC_STAT_AREA])
            ch = int(stats[k, cv2.CC_STAT_HEIGHT])
            if ch >= min_h_px or area >= min_area_px:
                return False
    return True


def edit_printed_document(
    doc: pymupdf.Document, page: int, rect, new_text: str, *, align: str = "auto",
    ocr: bool = True, font_class: str | None = None, layer_rect=None, reflow: bool = False,
    enforce_room: bool | None = None,
) -> dict[str, Any]:
    """Edit the scan pixels and synchronize the selected hidden run in the current document."""
    r = pymupdf.Rect(rect)
    if r.is_empty or r.is_infinite or not all(map(math.isfinite, r)):
        raise ValueError("a finite nonempty selection is required")
    if align not in ("auto", "left", "right", "center"):
        raise ValueError("unknown alignment")
    if font_class is not None and font_class not in ("serif", "sans"):
        raise ValueError("font_class must be 'serif' or 'sans'")
    if any(ord(c) < 32 for c in new_text):
        raise ValueError("replacement must be a single line")
    from .native_edit import verify_edit

    if not 1 <= page <= len(doc):
        raise ValueError("page number outside document")
    pg = doc[page - 1]
    if reflow and needs_local_scan_edit(pg, r):
        reflow, enforce_room = False, True
    before = pg.get_displaylist()
    rotation = pg.rotation
    display = rect_to_displayed(pg, r)
    vertical = (
        (display.height >= 1.5 * display.width and len(new_text) >= 3)
        or (display.height > 3.0 * display.width and len(new_text) > 1)
    )
    if vertical:
        # The OCR reader straightens tall crops counterclockwise. Work in that
        # same frame so a vertical barcode/column label gets a readable replacement.
        down = True
        for span in pg.get_texttrace():
            if not r.intersects(span["bbox"]):
                continue
            vector = pymupdf.Point(span["dir"]) * pg.rotation_matrix - pymupdf.Point(0, 0) * pg.rotation_matrix
            if abs(vector.y) > 2 * abs(vector.x):
                down = vector.y > 0
                break
        pg.set_rotation((rotation + (270 if down else 90)) % 360)
    used_reflow = False
    try:
        if vertical:
            # Vertical columns do not reflow horizontally: keep pixel changes strictly inside `r`,
            # applying tighter spacing -> 70% condense -> 85% size (60% floor) when reflow=True.
            report = _edit_printed_doc(
                doc, page, r, new_text, align=align, use_ocr=ocr,
                font_class=font_class, layer_rect=layer_rect,
                enforce_room=reflow,
            )
        elif reflow:
            from . import reflow as _reflow
            plan = _reflow.plan_scan_line_shift(
                pg, r, new_text, doc=doc, layer_rect=layer_rect,
                font_class=font_class, use_ocr=ocr,
            )
            # Guard against reflow._measure_scan_target_ink mistaking a full-height
            # narrow leading glyph (e.g. 'S' in a tight OCR box) for a vertical rule
            # when ch_h >= rh - 1, which shifts ink_x0 right and inflates shift_px / affected_rect.
            if (
                plan.ok
                and (plan.ink_x0_px - plan.edit_box_px[0]) > max(6.0, 0.45 * plan.cap_h_px)
            ):
                r_pad = (r + (0.0, -0.30, 0.0, 0.30)) & page_box(pg)
                if not r_pad.is_empty:
                    plan_pad = _reflow.plan_scan_line_shift(
                        pg, r_pad, new_text, doc=doc, layer_rect=layer_rect,
                        font_class=font_class, use_ocr=ocr,
                    )
                    if (
                        plan_pad.ok
                        and plan_pad.ink_x0_px < plan.ink_x0_px - 3.0
                        and (
                            plan_pad.shift_px < plan.shift_px - 2.0
                            or plan_pad.affected_rect_unrot[2] < plan.affected_rect_unrot[2] - 0.5
                        )
                    ):
                        plan = plan_pad
            speckle_only = bool(plan.clusters) and _clusters_are_only_speckles(pg, plan)
            edit_w_px = max(1.0, float(plan.edit_box_px[2] - plan.edit_box_px[0]))
            minor_growth = plan.shift_px <= max(4.0, 0.22 * edit_w_px)
            if plan.ok and plan.shift_px > 1.0 and not minor_growth and plan.clusters and not speckle_only:
                # Genuinely growing edit with real neighbor words that fit by shifting right.
                used_reflow = True
                report = _reflow.apply_scan_line_shift(doc, plan, font_class=font_class, layer_rect=layer_rect)
            else:
                # Same-width/minor-growth edit (never disturb neighbors!), open right margin,
                # speckle-only margin, or tighter same-line fit:
                # expand right ONLY when plan.ok permits free paper without real clusters;
                # otherwise fit strictly inside `r` via the extended spacing/condense/size chain.
                allow_right = bool(plan.ok and not (plan.clusters and not speckle_only))
                max_right_disp = (
                    float((pymupdf.Rect(plan.affected_rect_unrot) * pg.rotation_matrix).x1)
                    if allow_right else None
                )
                report = _edit_printed_doc(
                    doc, page, r, new_text, align=align, use_ocr=ocr,
                    font_class=font_class, layer_rect=layer_rect,
                    expand_right=allow_right,
                    max_right_disp=max_right_disp,
                    enforce_room=True,
                    allow_blank_wrap=True,
                )
        else:
            report = _edit_printed_doc(
                doc, page, r, new_text, align=align, use_ocr=ocr,
                font_class=font_class, layer_rect=layer_rect,
                enforce_room=bool(enforce_room),
                allow_blank_wrap=True,
            )
    finally:
        if pg.rotation != rotation:
            pg.set_rotation(rotation)
    if report.get("status") == "no_room":
        return report
    if used_reflow or report.get("affected_rect"):
        from . import reflow as _reflow
        _reflow.verify_reflow(before, doc[page - 1], report, new_text, refresh_images=True)
    else:
        verify_edit(before, doc[page - 1], r, new_text, refresh_images=True)
    return report


def type_blank_scan_document(
    doc: pymupdf.Document,
    page: int,
    rect,
    new_text: str,
    *,
    font_class: str | None = None,
) -> dict[str, Any]:
    """Type new text into a blank region on a scanned page, wrapping lines inside ``rect``."""
    r = pymupdf.Rect(rect)
    if r.is_empty or r.is_infinite or not all(map(math.isfinite, r)):
        raise ValueError("a finite nonempty selection is required")
    if not isinstance(new_text, str) or not new_text.strip():
        raise ValueError("non-empty text is required")
    if font_class is not None and font_class not in ("serif", "sans"):
        raise ValueError("font_class must be 'serif' or 'sans'")
    if not 1 <= page <= len(doc):
        raise ValueError("page number outside document")
    pg = doc[page - 1]
    before = pg.get_displaylist()
    bboxlog = pg.get_bboxlog()
    all_placements = placements(pg)
    spans = inspector.text_spans(pg, bboxlog)
    info = inspector.classify_region(doc, pg, r, spans=spans, plc=all_placements, bboxlog=bboxlog)
    if info.route not in (inspector.SCAN_WITH_TEXT_LAYER, inspector.SCAN_IMAGE_ONLY):
        raise ValueError(f"selected region is not a scanned image ({info.route})")
    imgs = [p for p in all_placements if p.bbox.intersects(r) and p.xref]
    if not imgs:
        raise ValueError("no embedded image XObject under selected region")
    top_p, target_p, parent_xref, _, inverted_mask, is_mask, _ = _resolve_scan_placement(doc, imgs)
    target_uimg = _build_upright_image(doc, pg, target_p, is_mask=is_mask, inverted_mask=inverted_mask)
    _set_scan_polarity(target_uimg, rect_to_displayed(pg, r))
    rx0_f, ry0_f, rx1_f, ry1_f = target_uimg.disp_to_upright(rect_to_displayed(pg, overlay.raster_selection(target_p, r)))
    img_w, img_h = target_uimg.upright_size()
    if target_uimg.axis_aligned:
        ux0 = max(0, int(math.ceil(rx0_f - 1e-4)))
        uy0 = max(0, int(math.ceil(ry0_f - 1e-4)))
        ux1 = min(img_w, int(math.floor(rx1_f + 1e-4)))
        uy1 = min(img_h, int(math.floor(ry1_f + 1e-4)))
    else:
        ux0, uy0 = int(math.floor(rx0_f + 1e-6)), int(math.floor(ry0_f + 1e-6))
        ux1, uy1 = int(math.ceil(rx1_f - 1e-6)), int(math.ceil(ry1_f - 1e-6))
    if ux1 <= ux0 or uy1 <= uy0:
        raise ValueError("selected region lies outside the scanned image")
    report = _type_blank_in_region(
        doc, pg, page, r, new_text,
        info=info, imgs=imgs, top_p=top_p, target_p=target_p,
        target_uimg=target_uimg, parent_xref=parent_xref,
        ux0=ux0, uy0=uy0, ux1=ux1, uy1=uy1, font_class=font_class,
    )
    if report.get("status") != "no_room":
        from . import reflow as _reflow
        _reflow.verify_reflow(before, pg, report, new_text, refresh_images=True)
    return report


def edit_printed(
    src: str,
    dst: str,
    page: int,
    rect,
    new_text: str,
    *,
    align: str = "auto",
    ocr: bool = True,
    font_class: str | None = None,
    reflow: bool = False,
) -> dict[str, Any]:
    """Replace printed content inside ``rect`` on a scanned page by cloning same-page glyphs.

    Parameters
    ----------
    src, dst:
        Source and destination PDF paths (refuses in-place edits).
    page:
        1-based page number.
    rect:
        Selection rectangle ``(x0, y0, x1, y1)`` in unrotated page space (points).
    new_text:
        Single-line replacement string.
    align:
        ``"auto"`` (right for numeric tokens, left otherwise), ``"left"``, ``"right"``, or ``"center"``.
    ocr:
        When True and the page has no hidden text layer, use local offline ``pdf_patch.ocr``
        if installed and models are present.
    font_class:
        Optional ``"serif"`` or ``"sans"`` hint for fallback rendering of characters not
        found on the current page.

    Always logs ``mode="edit-printed"`` in XMP metadata and always writes via incremental
    save so the original PDF revision remains intact as a byte prefix of ``dst``.
    """
    if Path(src).resolve() == Path(dst).resolve() or (os.path.exists(dst) and os.path.samefile(src, dst)):
        raise ValueError("refusing to edit the input file in place")

    dst_parent = Path(dst).resolve().parent
    dst_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst_parent) as tmp:
        staged = os.path.join(tmp, "edit_printed.pdf")
        with overlay.open_copy(src, staged, operation=pdfsec.OP_EDIT_PRINTED) as doc:
            report = edit_printed_document(
                doc, page, rect, new_text, align=align, ocr=ocr, font_class=font_class, reflow=reflow,
            )
            if report.get("status") == "no_room":
                return report
            warns = pdfsec.doc_warnings(doc)
            if warns:
                report["warnings"] = warns
            overlay.save_incremental(doc)
        os.replace(staged, dst)
    return report
