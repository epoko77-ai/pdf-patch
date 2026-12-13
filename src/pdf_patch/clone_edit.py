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

import hashlib
import io
import math
import os
import re
import tempfile
import zlib
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import lru_cache, wraps
from pathlib import Path
from typing import Any, NamedTuple

import cv2
import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFont

from . import erase, fonts, inspector, ocr, overlay, pdfsec, provenance
from . import ocr_donors, scan_face, scan_move, scan_synth, scan_tail
from .scan_types import Box, Cluster, EditPlan, GateInput, HiddenOp, LineMetrics, Move, Registration, ScanRefusal, Window
from .geometry import (
    Placement,
    PixelRect,
    displayed_to_pixel_matrix,
    page_box,
    pixel_center_matrix,
    pixel_to_pixel_matrix,
    placements as _placements,
    rect_from_displayed,
    rect_to_displayed,
)

MODE_NAME = "edit-printed"
HEIGHT_TOLERANCE = 0.05  # ±5% height match for same-page clone candidates
_CJK_TO_CAP = 0.72 / 0.86  # typical Latin cap-height / Hangul em-height ratio
_HANGUL_BELOW_BASELINE = 0.08  # typical Hangul bottom drop below Latin baseline (fraction of Hangul height)
PAGE_MARGIN_PT = 18.0
MIN_CONDENSE_X = 0.70
MIN_SIZE_SCALE = 0.85

_PUNCT_CHARS = set(".,-·:;~'\"`")
_DESCENDER_LATIN = set("gjpqy")
_NO_DESCENDER_LATIN = set("acehkmnorsuvwxz")
_X_HEIGHT_LATIN = set("acemnorsuvwxz")
_ASCENDER_LATIN = set("bdhkl")
_ROUND_LATIN = set("ocesuOCGSU035689")


def _glyph_height_class(ch: str) -> str:
    """Group glyphs sharing vertical height & baseline metrics for per-class calibration."""
    if _is_cjk(ch):
        return "cjk"
    if ch in "ABCDEFGHIJKLMNOPRSTUVWXYZ0123456789":
        return "cap"
    if ch in _X_HEIGHT_LATIN:
        return "x"
    if ch in _ASCENDER_LATIN:
        return "asc"
    if ch in "gpqy":
        return "desc"
    if ch == "t":
        return "t"
    return ch


@dataclass
class _FallbackStyle:
    """Resolved fallback face + synthesized weight/blur calibration for one edit."""

    chain: fonts.FontChain
    primary_path: str
    primary_index: int
    primary_pil: ImageFont.FreeTypeFont
    primary_size: float
    stroke_width: int = 0
    morph_delta: float = 0.0
    blur_sigma: float = 0.0
    cjk_bot_offset: float | None = None
    latin_bot_offset: float | None = None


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
    word_id: int = 0


@dataclass(frozen=True)
class _OpticalSyllable:
    """One real-ink segmented syllable/glyph on a horizontal line (ephemeral)."""

    x0: int
    y0: int
    x1: int
    y1: int
    comp_ids: tuple[int, ...]

    @property
    def w(self) -> int:
        return self.x1 - self.x0

    @property
    def h(self) -> int:
        return self.y1 - self.y0


@dataclass(frozen=True)
class _OpticalWord:
    """One real-ink optical word bounded by >= 0.25 em inter-word gaps (ephemeral)."""

    x0: int
    y0: int
    x1: int
    y1: int
    syllables: tuple[_OpticalSyllable, ...]

    @property
    def w(self) -> int:
        return self.x1 - self.x0

    @property
    def h(self) -> int:
        return self.y1 - self.y0


@dataclass
class _LocatedWordInk:
    """Real-ink location of the target word snapped to whole syllables (ephemeral)."""

    ink_x0: int
    ink_y0: int
    ink_x1: int
    ink_y1: int
    erase_x0: int
    erase_y0: int
    erase_x1: int
    erase_y1: int
    work_x0: int
    work_y0: int
    work_x1: int
    work_y1: int
    drifted_x: bool
    drifted_y: bool
    syllables: tuple[_OpticalSyllable, ...]
    line_med_syl_w: float
    line_ink_h: float
    line_full_bot: float
    neighbor_left_x1: int | None
    neighbor_right_x0: int | None
    win_sx0: int
    win_sy0: int
    win_labels: np.ndarray
    win_crop: np.ndarray
    win_darkness: np.ndarray
    win_bg_surface: np.ndarray | None
    win_paper: np.ndarray
    win_peak: float
    struck: bool = False

    @property
    def drifted(self) -> bool:
        return self.drifted_x or self.drifted_y


@dataclass
class _LineInkInfo:
    """Ephemeral real-ink word/syllable segmentation for one source line."""

    sx0: int
    sy0: int
    labels: np.ndarray
    crop: np.ndarray
    darkness: np.ndarray
    bg_surface: np.ndarray | None
    paper: np.ndarray
    words: tuple[_OpticalWord, ...]
    all_syllables: tuple[_OpticalSyllable, ...]
    med_syl_w_px: float
    full_cjk_h_px: float
    baseline_px: float
    line_ink_h: float
    char_to_syllable: dict[int, _OpticalSyllable | None]
    word_mapped: dict[int, bool]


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
    retained: Cluster | None = None  # absolute native-grid source, with its whole-component mask
    source_xy: tuple[float, float] | None = None  # same anchor in the layout grid
    bearing: float = 0.
    source_index: int | None = None
    donor_witness: dict | None = None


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
    cp = ord(ch[0])
    return (
        0xAC00 <= cp <= 0xD7AF  # Hangul syllables
        or 0x1100 <= cp <= 0x11FF  # Hangul Jamo
        or 0x3130 <= cp <= 0x318F  # Hangul Compatibility Jamo
        or 0x4E00 <= cp <= 0x9FFF  # CJK Unified Ideographs
    )


def _is_full_height_cjk(ch: str) -> bool:
    """True for CJK/Hangul syllables spanning the full em-box height (excluding open
    horizontal-vowel syllables without batchim such as '보', '구', '소' which sit ~18% shorter)."""
    if not _is_cjk(ch):
        return False
    cp = ord(ch[0])
    if 0xAC00 <= cp <= 0xD7A3:
        idx = cp - 0xAC00
        jong = idx % 28
        jung = (idx // 28) % 21
        if jong == 0 and jung in (8, 12, 13, 17, 18):  # ㅗ, ㅛ, ㅜ, ㅠ, ㅡ without batchim
            return False
    return True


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


# Native decodes are scoped to a single planning/writing call. Never expose a
# mutable cached array to a compositor, and never reuse a cache for readback.
_scan_samples = ContextVar("scan_operation_samples", default=None)


def _scan_operation(fn):
    @wraps(fn)
    def run(*args, **kwargs):
        if _scan_samples.get() is not None:
            return fn(*args, **kwargs)
        token = _scan_samples.set({"original_faces": scan_face.use_incumbent()})
        try:
            try:
                return fn(*args, **kwargs)
            except scan_face.InadmissibleFace:
                # The native placement check precedes the first write. Replan
                # once with the original faces, including their original widths.
                _scan_samples.set({"original_faces": True})
                return fn(*args, **kwargs)
        finally:
            _scan_samples.reset(token)
    return run


def _jpeg_parts(doc, xref):
    """Read the stock and cropped image references of one logical JPEG placement."""
    kind, ref = doc.xref_get_key(xref, "PdfPatchStockRef")
    if kind != "xref":
        return None
    refs = doc.xref_get_key(xref, "PdfPatchCrops")[1]
    return int(ref.split()[0]), [int(x) for x in re.findall(r"(\d+) 0 R", refs)]


class _JpxParts(NamedTuple):
    stock: int
    pixels: int
    mask_key: str | None
    stock_mask: int | None
    patch_mask: int

    def opacity(self, doc):
        patch = _source_pixels(doc, self.patch_mask)
        return 255 - patch if self.mask_key == "mask" else patch

    def colour(self, doc):
        stock, patch = (_source_pixels(doc, ref) for ref in (self.stock, self.pixels))
        # The two foreground masks have disjoint painted support. Retain native
        # colour samples and native opacity, even when their resolutions differ.
        coverage = self.opacity(doc)[..., 0]
        if coverage.shape != stock.shape[:2]:
            coverage = cv2.resize(coverage.astype(np.float32), stock.shape[1::-1], interpolation=cv2.INTER_AREA)
        return np.where(coverage[..., None] > 0, patch, stock)

    def mask(self, doc):
        stock, patch = (_source_pixels(doc, ref) for ref in (self.stock_mask, self.patch_mask))
        return np.minimum(stock, patch) if self.mask_key == "mask" else np.maximum(stock, patch)


def _jpx_parts(doc, form):
    """Recognize only the writer's final two-draw unit-square JPX form."""
    if (doc.xref_get_key(form, "Resources/XObject/PdfPatchOriginal")[0] != "xref"
            or doc.xref_get_key(form, "BBox")[1] != "[0 0 1 1]"
            or doc.xref_stream(form) != b"/PdfPatchOriginal Do\n/PdfPatchPixels Do\n"):
        return None
    refs = [doc.xref_get_key(form, f"Resources/XObject/{name}") for name in ("PdfPatchOriginal", "PdfPatchPixels")]
    if any(kind != "xref" for kind, _ in refs):
        return None
    # Older sessions restaged the child image and finalized an unchanged
    # draw as a one-child Form. Such a unit-square wrapper paints identically.
    images = []
    for _, value in refs:
        ref = int(value.split()[0])
        seen = set()
        while doc.xref_get_key(ref, "Subtype")[1] == "/Form":
            if (ref in seen or doc.xref_get_key(ref, "BBox")[1] != "[0 0 1 1]"
                    or doc.xref_stream(ref) != b"/PdfPatchOriginal Do\n"):
                return None
            seen.add(ref)
            kind, value = doc.xref_get_key(ref, "Resources/XObject/PdfPatchOriginal")
            if kind != "xref":
                return None
            ref = int(value.split()[0])
        images.append(ref)
    stock, pixels = images
    if (not _is_jpx_filter(doc, stock)
            or any(doc.xref_get_key(ref, "Subtype")[1] != "/Image" for ref in (stock, pixels))
            or any(doc.xref_get_key(stock, k) != doc.xref_get_key(pixels, k) for k in ("Width", "Height"))):
        return None
    key, stock_mask = _mrc_mask_info(doc, stock)
    patch_key, patch_mask = _mrc_mask_info(doc, pixels)
    if patch_key != (key or "smask") or not patch_mask:
        return None
    if stock_mask and any(doc.xref_get_key(stock_mask, k) != doc.xref_get_key(patch_mask, k)
                          for k in ("Width", "Height")):
        return None
    return _JpxParts(stock, pixels, key, stock_mask, patch_mask)


def restage_jpx(page, selections, write_type):
    """Restore complete native working planes for each previously finalized JPX draw."""
    edits = [pymupdf.Rect(rect) for rect, kind in selections if kind == "scan"]
    if not edits:
        return []
    doc = page.parent
    forms = {form: parts for form, *_ in page.get_xobjects() if (parts := _jpx_parts(doc, form))}
    if not forms:
        return []
    drawn = placements(page, jpx=forms)
    active = [pl for pl in drawn if pl.xref in forms and any(pl.bbox.intersects(rect) for rect in edits)]
    writes = []
    for pl in reversed(active):
        parts = forms[pl.xref]
        image = overlay.clone_stream_object(doc, parts.pixels)
        colour = parts.colour(doc)
        overlay.reencode_in_place(doc, parts.pixels, colour, target_xref=image, exact_samples=True)
        prior = 0
        mask_work = 0
        key = None
        previous_ink = set()
        if parts.stock_mask:
            key = "Mask" if parts.mask_key == "mask" else "SMask"
            mask_work = overlay.clone_stream_object(doc, parts.patch_mask)
            overlay.reencode_in_place(doc, parts.patch_mask, parts.mask(doc), target_xref=mask_work)
            doc.xref_set_key(image, key, f"{mask_work} 0 R")
            # The original underlay is already punched out where the preceding
            # edit erased ink. Carry forward the patch's surviving impressions.
            prior_coverage = parts.opacity(doc)[..., 0] > 0
            previous_ink.update(overlay._mcu_rects(prior_coverage, 1, 1))
        else:
            prior = parts.patch_mask
            doc.xref_set_key(image, "SMask", "null")
        work = overlay.new_stream_object(doc, "<< /Type/XObject /Subtype/Form /BBox[0 0 1 1] "
                                         f"/Resources<< /XObject<< /PdfPatchPixels {image} 0 R >> >> >>",
                                         b"/PdfPatchPixels Do")
        paths = [paint[1] for paint in _logical_paints(page, forms) if paint]
        index = sum(bool(p.xref) for p in drawn[:pl.seq])
        overlay.repoint_image_call(page, paths[index], work)
        writes.append(write_type(work, parts.stock, image, pl.width, pl.height, prior, key,
                                 parts.stock_mask or 0, mask_work, mask_regions=previous_ink))
    return writes


@contextmanager
def writable_jpx(page, rect):
    """Stage a prior edited surface for a standalone writer outside session.apply."""
    from .session import _JpxWrite, _record_jpx_write

    doc = page.parent
    writes = restage_jpx(page, ((rect, "scan"),), _JpxWrite)
    yield
    _record_jpx_write(doc, writes)
    for write in writes:
        write.finish(doc)


def _crop_box(doc, xref):
    return tuple(map(int, doc.xref_get_key(xref, "PdfPatchBox")[1].strip("[]").split()))


def _source_pixels(doc, xref, *, writable=False):
    source = _scan_samples.get()
    key = (id(doc), xref)
    if source is not None and key in source:
        return source[key].copy() if writable else source[key]
    parts = _jpeg_parts(doc, xref)
    if parts:
        stock, crops = parts
        samples = overlay.decode_pixels(doc, stock)
        for crop in crops:
            l, t, r, b = _crop_box(doc, crop)
            samples[t:b, l:r] = overlay.decode_pixels(doc, crop)
    else:
        samples = overlay.decode_pixels(doc, xref)
    if source is not None:
        samples.flags.writeable = False
        source[key] = samples
        return samples.copy() if writable else samples
    return samples


def _logical_paints(page, jpx=None):
    """Pair physical image draws with the path of their logical paint occurrence."""
    forms = {form: parts[0] for form, *_ in page.get_xobjects()
             if (parts := _jpeg_parts(page.parent, form))}
    forms.update({form: parts.stock for form, parts in (jpx or {}).items()})
    for xref, path in overlay.image_calls(page):
        for i, step in enumerate(path):
            if step[0] in forms:
                yield (step[0], path[:i]) if xref == forms[step[0]] else None
                break
        else:
            yield xref, path


def placements(page, *, jpx=None):
    drawn = _placements(page)
    refs = [p.xref for p in drawn if p.xref]
    forms = page.get_xobjects()
    if (jpx or len(set(refs)) != len(refs) or
            any(_jpeg_parts(page.parent, form) for form, *_ in forms)):
        calls = list(_logical_paints(page, jpx))
        if len(calls) == len(refs):
            it = iter(calls)
            logical = []
            for pl in drawn:
                paint = next(it) if pl.xref else (0, ())
                if paint is not None:
                    logical.append(replace(pl, xref=paint[0], seq=len(logical)))
            drawn = logical
    # Files saved by the first T1 writer contain a full-size lossless surface.
    surfaces = overlay.jpeg_surfaces(page)
    if surfaces:
        logical = []
        for p in drawn:
            if p.xref in surfaces and logical and logical[-1].xref == surfaces[p.xref][0]:
                logical.pop()
            logical.append(replace(p, seq=len(logical)))
        return logical
    return drawn


def _clicked_stack(drawn, rect):
    """Choose the paint covering the click centre, allowing for oblique placements."""
    hits = [p for p in drawn if p.xref and p.bbox.intersects(rect)]
    centre = (pymupdf.Rect(rect).tl+pymupdf.Rect(rect).br)/2
    for p in reversed(hits):
        point = centre * ~p.matrix
        if 0 <= point.x <= 1 and 0 <= point.y <= 1:
            return [q for q in hits if q.seq <= p.seq]
    return hits


def _resolve_scan_placement(
    doc: pymupdf.Document,
    imgs: list[Placement], *, jpx=None,
) -> tuple[Placement, Placement, int | None, str | None, bool, bool, list[Placement]]:
    """Resolve the editable raster placement (handling true MRC masks vs opaque clipping masks)."""
    top_p = imgs[-1]
    parts = (jpx or {}).get(top_p.xref)
    mask_kind, mask_xref = ((parts.mask_key, parts.patch_mask if parts.mask_key else None)
                            if parts else _mrc_mask_info(doc, top_p.xref))
    if mask_kind is not None and mask_xref is not None:
        m_raw = parts.mask(doc) if parts else _source_pixels(doc, mask_xref)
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


def _native_view(raw, placement, orientation):
    """Orient by quarter turns and reflections only, retaining obliquity in the affine."""
    h, w = raw.shape[:2]
    raw_page = pymupdf.Matrix(1/w, 0, 0, 1/h, 0, 0) * placement.matrix
    direction = raw_page * orientation
    if abs(direction.a) >= abs(direction.b):
        view = raw
        sx, sy = (1 if direction.a >= 0 else -1), (1 if direction.d >= 0 else -1)
        to_raw = pymupdf.Matrix(sx, 0, 0, sy, w if sx < 0 else 0, h if sy < 0 else 0)
    else:
        view = raw.swapaxes(0, 1)
        sx, sy = (1 if direction.c >= 0 else -1), (1 if direction.b >= 0 else -1)
        to_raw = pymupdf.Matrix(0, sx, sy, 0, w if sy < 0 else 0, h if sx < 0 else 0)
    return view[::sy, ::sx], to_raw * raw_page


def _window_boxes(rect, page_to_grid, shape) -> Box:
    r = pymupdf.Rect(rect) * page_to_grid
    h, w = shape
    return (max(0, math.floor(r.x0 + 1e-4)), max(0, math.floor(r.y0 + 1e-4)),
            min(w, math.ceil(r.x1 - 1e-4)), min(h, math.ceil(r.y1 - 1e-4)))


def _read_window(doc, page, rect, margin, *, area=None, previous=None) -> Window:
    jpx = {form: parts for form, *_ in page.get_xobjects() if (parts := _jpx_parts(doc, form))}
    drawn = placements(page, jpx=jpx)
    reopened_jpx = previous is not None and previous.revision.startswith("jpx-")
    if previous is None:
        clicked = _clicked_stack(drawn, rect)
        orientation = page.rotation_matrix
    else:
        seq = previous.sources[0][1]
        # JPX finalization can split one physical draw into two. The recorded
        # native grid identifies the logical occurrence across that change.
        clicked = (_clicked_stack(drawn, rect) if reopened_jpx else
                   [p for p in drawn if p.xref and p.seq <= seq and p.bbox.intersects(rect)])
        orientation = ~pymupdf.Matrix(previous.to_page)
    if not clicked:
        raise ValueError("no embedded scan placement under selection")
    top, ink, fg, mask_kind, inverted, _, backgrounds = _resolve_scan_placement(doc, clicked, jpx=jpx)
    if previous is not None and not reopened_jpx and top.seq != previous.sources[0][1]:
        raise ScanRefusal("ambiguous_target", {"reason": "reopen_occurrence_mismatch"})
    ink_name = "mask" if fg or (mask_kind == "imagemask" and backgrounds) else "image"
    planes = [(ink_name, ink)]
    if fg:
        planes.append(("fg", top))
    if ink_name == "mask" and backgrounds:
        for i, bg in enumerate(reversed(backgrounds)):
            planes.append(("bg" if i == 0 else f"bg{i+1}", bg))
    layers, scales, sources = {}, {}, []
    mask_digest = b""
    lossy = has_jpx = False
    for name, pl in planes:
        parts = jpx.get(top.xref if name == "mask" else pl.xref)
        raw = ((parts.mask(doc) if name == "mask" else parts.colour(doc)) if parts
               else _source_pixels(doc, pl.xref))
        view, to_page = _native_view(raw, pl, orientation)
        if name == ink_name:
            x, y, r, b = _window_boxes(area or rect, ~to_page, view.shape[:2])
            if previous is None:
                x, y = max(0, x-margin), max(0, y-margin)
                r, b = min(view.shape[1], r+margin), min(view.shape[0], b+margin)
            else:
                x, y = previous.origin
                r, b = x+previous.shape[1], y+previous.shape[0]
            if r <= x or b <= y or r > view.shape[1] or b > view.shape[0]:
                raise ValueError("scan window outside the selected image")
            origin = x, y
            shape = b-y, r-x
            window_page = pymupdf.Matrix(1, 0, 0, 1, x, y) * to_page
            if reopened_jpx and window_page != pymupdf.Matrix(previous.to_page):
                raise ScanRefusal("ambiguous_target", {"reason": "reopen_occurrence_mismatch"})
            edges = pymupdf.Rect(0, 0, r-x, b-y)
            layer_matrix = pymupdf.Identity
        else:
            layer_window = to_page * ~window_page
            x, y, r, b = _window_boxes(edges, ~layer_window, view.shape[:2])
            if r <= x or b <= y:
                continue
            layer_matrix = pymupdf.Matrix(1, 0, 0, 1, x, y) * layer_window
        patch = view[y:b, x:r]
        if name == "mask":
            mask_digest = hashlib.sha256(np.ascontiguousarray(patch)).digest()
            patch = patch[..., 0] > 0 if inverted else patch[..., 0] < 255
        layers[name] = np.array(patch, copy=True, order="C")
        layers[name].flags.writeable = False
        scales[name] = tuple(layer_matrix)
        coverage = _window_boxes(pymupdf.Rect(0, 0, r-x, b-y), layer_matrix, shape)
        sources.append((pl.xref, pl.seq, coverage))
        logical = _jpeg_parts(doc, pl.xref)
        filter_ref = parts.stock if parts else logical[0] if logical else pl.xref
        filters = doc.xref_get_key(filter_ref, "Filter")[1]
        has_jpx |= "JPXDecode" in filters
        lossy |= any(codec in filters for codec in ("DCTDecode", "JPXDecode", "JBIG2Decode"))
    words = []
    hidden = [pymupdf.Rect(span.bbox) for span in inspector.text_spans(page) if span.visibility != "visible"]
    for word in page.get_text("words"):
        if not any(box.intersects(word[:4]) for box in hidden):
            continue
        box = _window_boxes(word[:4], ~window_page, shape)
        if box[2] > box[0] and box[3] > box[1]:
            words.append((word[4], box))
    from . import scanstyle
    cache = _scan_samples.get()
    prefix_key = (id(doc), "prefix")
    if cache is not None and prefix_key not in cache:
        cache[prefix_key] = scanstyle.revision_id(doc)
    prefix = scanstyle.revision_id(doc) if cache is None else cache[prefix_key]
    digest = hashlib.sha256(prefix.encode())
    digest.update(mask_digest)
    digest.update(repr((origin, tuple(window_page), sources, words)).encode())
    for name, layer in layers.items():
        digest.update(repr((name, layer.shape, scales[name])).encode())
        digest.update(layer)
    ref = jpx[ink.xref].stock if ink.xref in jpx else ink.xref
    bpc = doc.xref_get_key(ref, "BitsPerComponent")[1]
    kind = ("mrc" if ink_name == "mask" else "bilevel" if bpc == "1" or mask_kind == "imagemask"
            else "gray" if layers["image"].shape[-1] == 1 else "rgb")
    return Window(page.number+1, shape, tuple(sources), layers, ink_name, scales, kind, lossy,
                  tuple(window_page), origin, ("jpx-" if has_jpx else "")+digest.hexdigest(), tuple(words))


@_scan_operation
def upright_window(doc: pymupdf.Document, page: int | pymupdf.Page, rect, margin: int = 0, *, area=None) -> Window:
    """Decode the clicked image and associated MRC planes; margin is in native ink pixels."""
    pg = doc[page-1] if isinstance(page, int) else page
    return _read_window(doc, pg, pymupdf.Rect(rect), max(0, math.ceil(margin)), area=area)


def reopen_window(doc: pymupdf.Document, before: Window) -> Window:
    """Re-read the same occurrence and native grid after page-private xref replacement."""
    page = doc[before.page-1]
    rect = pymupdf.Rect(0, 0, before.shape[1], before.shape[0]) * pymupdf.Matrix(before.to_page)
    token = _scan_samples.set({})
    try:
        return _read_window(doc, page, rect, 0, previous=before)
    finally:
        _scan_samples.reset(token)


@dataclass
class _RedrawProbe:
    doc: pymupdf.Document
    index: int
    payload: dict | None = None
    spelling: str | None = None


# The ruled-cell planner, private trial and real compositor all use the same
# request. Only the final destination document contributes a placed sample.
_redraw_probe: ContextVar[_RedrawProbe | None] = ContextVar("rsr_redraw", default=None)


def _redraw_identity(value, source_word):
    probe = _redraw_probe.get()
    return probe is not None and value == (source_word or probe.spelling)


@dataclass
class _RedrawSample:
    glyph: _GlyphPlan  # The fitter can replace this occurrence's alpha after measurement.
    cell: Cluster
    ink: np.ndarray

    def placed(self, observation, window, dest, matte, paint):
        dx = observation.window.origin[0] - window.origin[0]
        dy = observation.window.origin[1] - window.origin[1]
        l, t, r, b = self.cell.bbox
        box = (l+dx, t+dy, r+dx, b+dy)
        if not (0 <= box[0] < box[2] <= window.shape[1] and 0 <= box[1] < box[3] <= window.shape[0]):
            raise ScanRefusal("ambiguous_target", {"reason": "rsr_source_outside_window"})
        source = np.zeros(window.shape, bool)
        source[scan_move._slice(box)] = self.ink
        drawn = np.zeros(window.shape, np.float32)
        drawn[dest] = np.where(paint, matte, 0)
        return dict(cell_box=box, source_ink=source, drawn_alpha=drawn, font=self.glyph.font_name,
                    window_kind=window.kind, lossy=window.lossy, glyph_rot=observation.registration.frame.glyph_rot)


class _LineObservation(NamedTuple):
    metrics: LineMetrics
    window: Window
    registration: Registration
    hints: tuple = ()
    redraw: _RedrawSample | None = None
    switched: tuple[_GlyphPlan, ...] = ()


def _column_body(window, registration, metrics, hints, quarter_turn):
    """Measure upright CJK body height along a temporarily horizontal column."""
    frame = replace(registration.frame, glyph_rot=90*quarter_turn)
    reg = replace(registration, frame=frame)
    depth, _ = scan_synth._depth(window, reg)
    values = depth[reg.own]
    if not values.size:
        return reg, metrics
    core = depth >= max(1., .5*np.percentile(values, 95))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(core.astype(np.uint8))
    l, t, r, b = reg.snapped
    thickness = max(1, b-t)
    heights = {"peer": [], "own": []}
    for word, box in hints:
        if not word or not all(_is_cjk(c) for c in word):
            continue
        body = scan_synth._peer_bodies(labels, stats, box, (t,b), thickness)
        if body is None:
            continue
        mask, x, _ = body
        source = "own" if x < r and x+mask.shape[1] > l else "peer"
        cells = scan_synth.column_cells(mask)
        for i, (a, z) in enumerate(cells):
            # Open horizontal vowels have a naturally shorter upright body.
            # Only a count-matched spelling can identify those cells reliably.
            if len(cells) == len(word) and not _is_full_height_cjk(word[i]):
                continue
            ink = np.flatnonzero(mask[:,a:z].any(axis=0))
            if ink.size:
                heights[source].append(ink[-1]-ink[0]+1)
    if not any(heights.values()):
        mask = (reg.own & core)[t:b,l:r]
        for a, z in scan_synth.column_cells(mask):
            ink = np.flatnonzero(mask[:,a:z].any(axis=0))
            if ink.size:
                heights["own"].append(ink[-1]-ink[0]+1)
    source = "peer" if heights["peer"] else "own"
    if not heights[source]:
        return reg, metrics
    return reg, replace(metrics, class_heights={**metrics.class_heights, "cjk": float(np.median(heights[source]))},
                        class_source={**metrics.class_source, "cjk": source},
                        stroke_h=metrics.stroke_v, stroke_v=metrics.stroke_h)


def _tail_paper(window, registration, tail):
    """Prove the swept region has a white stock outside registered source ink."""
    region = pymupdf.Rect(registration.snapped)
    for word, dx in zip(tail.words, tail.shifts):
        box = pymupdf.Rect(word.in_window(window.origin))
        dy = round(dx*tail.slope)
        region |= box | (box + (dx, dy, dx, dy))
    height, width = window.shape
    if not pymupdf.Rect(0, 0, width, height).contains(region):
        return False
    l, t, r, b = region.irect
    if window.kind == "mrc":
        # A mask describes the ink. Check its actual underlying paper planes.
        backgrounds = [name for name in window.layers if name.startswith("bg")]
        if not backgrounds:
            return False
        for name in backgrounds:
            plane = window.layers[name]
            sample_box = region * ~pymupdf.Matrix(window.layer_to_window[name])
            if not pymupdf.Rect(0, 0, plane.shape[1], plane.shape[0]).contains(sample_box):
                return False
            x0, y0, x1, y1 = sample_box.irect
            if not np.all(plane[y0:y1, x0:x1] == 255):
                return False
        return True
    paper = window.layers[window.ink_layer][t:b, l:r][registration.labels[t:b, l:r] == 0]
    return bool(paper.size and np.all(paper == 255))


def _tail_left_aligned(page, line):
    """Require a shared left edge or affirmative left-margin evidence on a short line."""
    em = line.height
    edges = _block_alignments(page, line, em)
    if edges:
        return edges == {"left"}
    # Mirror the writer's right-alignment margin proof. Balanced margins or
    # an indeterminate block cannot certify a left-anchored rigid move.
    return page.rect.width-line.x1 > max(2*line.x0, 3*em)


def _registered_tail(doc, page, image, selected, bounds, left, right, width, observation, layout, nominations,
                     old_count, new_count):
    """Measure in the placement's true sample grid, including oblique placements."""
    x, t, r, b = bounds
    h = b-t
    work_to_page = ~image.m_d2u * page.derotation_matrix
    area = pymupdf.Rect(0, t-12*h, image.upright_size()[0], b+12*h) * work_to_page
    window = upright_window(doc, page, selected, area=area)
    to_work = pymupdf.Matrix(window.to_page) * page.rotation_matrix * image.m_d2u
    hint = _window_boxes(bounds, ~to_work, window.shape)
    seeds = [_window_boxes((c.x0,c.y0,c.x1,c.y1), ~to_work, window.shape)
             for c in layout.clusters]
    source, stats = scan_tail.register_source(window, hint, seeds)
    amount = math.ceil((width-(right-left))/to_work.a)
    if amount <= 0:
        return None, ()
    amount = scan_tail.source_growth(source, old_count, new_count, amount)
    # Ink registration tightly crops the visible word. The source text rectangle
    # also spans its typographic line band. Reuse an overlapping word supplied
    # by the hidden layer or the OCR already acquired for the donor search.
    source_box = None
    if window.kind == "bilevel":
        text_boxes = [box for _, box in window.words]
        if nominations is not None:
            display_to_window = page.derotation_matrix * ~pymupdf.Matrix(window.to_page)
            text_boxes.extend(_window_boxes(rect, display_to_window, window.shape)
                              for text, rect, _ in nominations.__dict__.get("labels", ())
                              if text == nominations.spelling)
        clicked = pymupdf.Rect(hint)
        matches = [box for box in text_boxes if abs(clicked & pymupdf.Rect(box)) >
                   .6*max(abs(clicked), abs(pymupdf.Rect(box)))]
        if len(matches) == 1:
            source_box = matches[0]
    tail = scan_tail.measure(window, source, stats, hint, amount, observation.registration.frame.skew,
                             source_word_box=source_box)
    if tail is None:
        return None, ()
    ox, oy = window.origin
    line = pymupdf.Rect(tail.line_left-ox, hint[1], tail.printed[-1].x1-ox, hint[3])
    line = line * pymupdf.Matrix(window.to_page) * page.rotation_matrix
    if not _tail_left_aligned(page, line) or not _tail_paper(window, source, tail):
        return None, ()
    scan_tail.prove(window, source, stats, tail)
    shifts = []
    for w, delta in zip(tail.words, tail.shifts):
        rect = pymupdf.Rect(w.x0-ox,w.y0-oy,w.x1-ox,w.y1-oy) * to_work
        work_word = _RightCluster(math.floor(rect.x0), math.floor(rect.y0),
                                  math.ceil(rect.x1), math.ceil(rect.y1))
        shift = round(delta*to_work.a+round(delta*tail.slope)*to_work.c)
        # A warned overrun can use clear paper beyond a text block, up to the
        # existing protected page inset, separator, or stationary element.
        if work_word.x1 + shift > layout.hard_limit_x:
            return None, ()
        shifts.append((work_word, shift))
    return tail, tuple(shifts)


def _make_gate(*args, rigid_sides=False, **kwargs):
    """Freeze the gate of a written edit, with one common vector per moving side if it fits.

    A side whose source components received different vectors keeps neither
    its words nor its gaps intact. If the rigid moves do not fit the planned
    replacement and every native footprint, the edit keeps the planned moves.
    """
    if not rigid_sides:
        return _build_gate(*args, **kwargs)
    applied = []
    try:
        return _build_gate(*args, rigid_sides=applied, **kwargs)
    except ScanRefusal:
        if not applied:
            raise
    return _build_gate(*args, **kwargs)


def _build_gate(doc, page, uimg, selected, old_box, area, shifts, alignment, new_text,
                glyphs, *, blank=False, rim_dust=False, retained=(), metrics=None, fixed_rect=False, paint_clip=None,
                tail=None, rigid_sides=None):
    """Freeze source, whole native components and planned replacement coverage before writing."""
    to_page = ~uimg.m_d2u * page.derotation_matrix
    margin = max(2, max((a.shape[0] for _, a, _, _ in glyphs if a is not None), default=2)
                 if blank else old_box[3]-old_box[1])
    full, _ = _native_view(uimg.raw, uimg.placement, page.rotation_matrix)
    from importlib.util import find_spec
    measured_ownership = not blank and find_spec(__package__ + ".scanreg") is not None
    # Reuse M1's observation when it covers the stationary edit. Re-registering
    # a cropped word alone can change ownership of its edges and lose its peers.
    existing = None
    if not shifts and metrics is not None and (measured_ownership or retained):
        observed = metrics.window
        clip = pymupdf.Rect(0, 0, observed.shape[1], observed.shape[0])
        if clip.contains(pymupdf.Rect(area) * ~pymupdf.Matrix(observed.to_page)):
            existing = observed
    while True:
        window = existing or upright_window(doc, page, selected, margin, area=area)
        inv = ~pymupdf.Matrix(window.to_page)
        to_window = to_page * inv
        hint = _window_boxes(old_box, to_window, window.shape)
        peers = [_window_boxes(box, to_window, window.shape) for box, _ in shifts]
        if existing is not None:
            reg = metrics.registration
            if not measured_ownership:
                reg = replace(reg, alignment="centre" if alignment == "center" else alignment)
        elif measured_ownership:
            from . import scanreg
            reg = scanreg.register(window, hint, window.words)
        else:
            reg = scan_move.register_clusters(
                window, hint, peers, alignment, blank=blank,
                placement_skew=math.atan2(to_window.b, to_window.a),
                struck=bool(metrics and metrics.registration.confidence.get("strike") == "measured"),
                column_peers=bool(metrics and metrics.registration.frame.glyph_rot in (90, 270)))
        x, y = window.origin
        h, w = window.shape
        if tail is not None:
            # The local peer registration supplies the selected word's placement
            # frame. Only the exact tail masks may release other ink for transport.
            reg = replace(reg, foreign=reg.foreign | ((reg.labels != 0) & ~reg.own))
            reg = scan_tail.bind(reg, window, tail)
            peers = [c.bbox for c in reg.clusters if c.kind == "peer"]
        incomplete = any((l == 0 and x > 0) or (t == 0 and y > 0) or
                         (r == w and x+w < full.shape[1]) or (b == h and y+h < full.shape[0])
                         for l, t, r, b in (c.bbox for c in reg.clusters if c.kind == "own"
                                              or c.kind == "peer" and any(pymupdf.Rect(p).intersects(c.bbox) for p in peers)))
        if not incomplete:
            break
        existing = None
        margin *= 2
    if metrics is not None and retained and window is not metrics.window and not measured_ownership:
        # Use the same complete source word for segmentation and erasure even
        # when a neighbour push needs a larger reconstruction window.
        observed = metrics.window
        source = metrics.registration
        dx, dy = observed.origin[0]-window.origin[0], observed.origin[1]-window.origin[1]
        sl, st, sr, sb = source.snapped
        bbox = (sl+dx, st+dy, sr+dx, sb+dy)
        if 0 <= bbox[0] < bbox[2] <= w and 0 <= bbox[1] < bbox[3] <= h:
            own = np.zeros_like(reg.own)
            own[scan_move._slice(bbox)] = source.own[st:sb,sl:sr]
            for peer in reg.clusters:
                if peer.kind == "peer":
                    own[scan_move._slice(peer.bbox)] &= ~peer.mask
            clusters = tuple(replace(c, bbox=bbox, mask=own[scan_move._slice(bbox)].copy())
                             if c.kind == "own" else c for c in reg.clusters)
            reg = replace(reg, own=own, clusters=clusters, snapped=bbox,
                          foreign=(reg.foreign | reg.own) & ~own)
    if metrics is not None and window is not metrics.window and not blank:
        # Moving peers can require a wider native observation. Its crop must
        # not acquire marks that the pristine source word classified as foreign.
        observed, source = metrics.window, metrics.registration
        dx, dy = observed.origin[0]-window.origin[0], observed.origin[1]-window.origin[1]
        # Detached marks can lie outside the refined snapped word. The overlap
        # with the fresh OWN mask limits the transfer to the selected target.
        l, t = max(0, dx), max(0, dy)
        r, b = min(w, dx+observed.shape[1]), min(h, dy+observed.shape[0])
        if l < r and t < b:
            protected = source.foreign[t-dy:b-dy, l-dx:r-dx] & reg.own[t:b, l:r]
            if protected.any():
                own = reg.own.copy()
                own[t:b, l:r] &= ~protected
                clusters = tuple(replace(c, mask=c.mask & own[scan_move._slice(c.bbox)])
                                 if c.kind == "own" else c for c in reg.clusters)
                reg = replace(reg, own=own, foreign=reg.foreign | (reg.own & ~own), clusters=clusters)
    if rim_dust and not measured_ownership:
        l,t,r,b = hint
        own = reg.own.copy()
        sizes = np.bincount(reg.labels.ravel())
        for row in (t-1, b):
            if 0 <= row < own.shape[0]:
                ids = reg.labels[row,l:r]
                own[row,l:r] |= (ids != 0) & (sizes[ids] == 1)
        reg = replace(reg, own=own, foreign=reg.foreign & ~own)
    if metrics is not None and not measured_ownership:
        # The observation has peers on both sides. The reconstruction window
        # has complete outgoing peers. Pool agreeing fits to reduce rounding
        # error from stair-stepped baselines on the native pixel grid.
        frame = metrics.registration.frame
        if frame.advance == reg.frame.advance:
            if not shifts:
                reg = replace(reg, frame=replace(reg.frame, skew=frame.skew))
            elif frame.skew * reg.frame.skew > 0 and abs(frame.skew-reg.frame.skew) < math.radians(.15):
                reg = replace(reg, frame=replace(reg.frame, skew=(frame.skew+reg.frame.skew)/2))
    prescribed = {}
    for box, (_, shift) in zip(peers, shifts):
        hits = [(abs(pymupdf.Rect(box) & c.bbox), i) for i,c in enumerate(reg.clusters) if c.kind == "peer"]
        overlap, index = max(hits, default=(0, -1))
        if not overlap or index in prescribed:
            raise ScanRefusal("neighbour_risk", {"reason":"unregistered_peer"})
        prescribed[index] = tail.shifts[len(prescribed)] if tail is not None else round(to_window.a*shift)
    leading = [d for i, d in prescribed.items() if reg.clusters[i].bbox[0] < hint[0]]
    trailing = [d for i, d in prescribed.items() if reg.clusters[i].bbox[0] >= hint[0]]
    growth = max(trailing, key=abs, default=0) - min(leading, default=0)
    # Only the outgoing tail words follow its measured transport slope.
    # Retained letters in the edited word keep the placement frame below.
    if tail is not None:
        moves = tuple(Move(i, (dx, round(dx*tail.slope))) for i, dx in prescribed.items() if dx)
    else:
        uniform = {m.cluster: m for m in scan_move.plan_shifts(reg, None, growth)}
        moves = tuple(uniform[i] if i in uniform and uniform[i].shift[0] == dx
                      else Move(i, scan_move._shift(reg.frame, dx))
                      for i, dx in prescribed.items() if dx)
    column_gap = None
    if metrics is not None and metrics.registration.frame.glyph_rot in (90, 270):
        line = metrics[0]
        column_gap = max(1, math.ceil(max(line.stroke_h, line.stroke_v)))
    if tail is None:
        moves = scan_move.fit_word_gaps(reg, moves, minimum_gap=column_gap)
        if rigid_sides is not None:
            planned, moves = moves, scan_move.rigid_sides(reg, moves)
            if moves != planned:
                rigid_sides.append(planned)
    else:
        try:
            scan_move.footprints(reg, moves)
        except ScanRefusal as exc:
            if exc.detail.get("reason") == "stationary_ink_collision":
                raise scan_tail.Unproved("translated tail intersects stationary ink") from exc
            raise
    if moves and "fg" in window.layers:
        axis = int(reg.frame.advance == "y")
        aligned = []
        move_frame = replace(reg.frame, skew=math.atan(tail.slope)) if tail is not None else reg.frame
        for move in moves:
            side = 1 if reg.clusters[move.cluster].bbox[axis] >= reg.snapped[axis] else -1
            vector = scan_move.layer_aligned_shift(window, move_frame, move.shift[axis], side)
            # A zero shift still witnesses the actual destination of a peer
            # whose prescribed contraction was smaller than one native period.
            aligned.append(Move(move.cluster, vector))
        moves = tuple(aligned)
        scan_move.footprints(reg, moves)
    # A retained letter moves as a native source component on its measured
    # baseline. Fresh letters keep the compositor frame used by style readback.
    retained_frame = reg.frame
    if tail is not None and tail.placement_slope is not None:
        retained_frame = replace(retained_frame, skew=math.atan(tail.placement_slope))
    pieces = []
    for g, px, py in retained:
        src = g.retained
        l, t, r, b = src.bbox
        ox, oy = window.origin
        if l < ox or t < oy or r > ox+w or b > oy+h:
            raise ScanRefusal("ambiguous_target", {"reason": "retained_source_outside_window"})
        cluster = replace(src, bbox=(l-ox, t-oy, r-ox, b-oy))
        dx = round(to_window.a*(px-g.source_xy[0]))
        shift = scan_move._shift(retained_frame, dx)
        pieces.append((g.char, cluster, shift))
    reg, moves, fixed, cells = scan_move.retain(reg, pieces, moves)
    if fixed_rect and uimg.axis_aligned:
        # Registration keeps the entire connected outline, including a digit
        # straddling a manually selected edge. Limit the erase operation on
        # changed letters to complete editable samples. Retained components
        # have already been removed from OWN and still travel as whole masks.
        safe = selected * inv
        l, t = max(0, math.ceil(safe.x0-1e-4)), max(0, math.ceil(safe.y0-1e-4))
        r, b = min(window.shape[1], math.floor(safe.x1+1e-4)), min(window.shape[0], math.floor(safe.y1+1e-4))
        erase = np.zeros_like(reg.own)
        erase[t:b,l:r] = reg.own[t:b,l:r]
        clipped = reg.own & ~erase
        if clipped.any():
            straddles = set(reg.straddle) | set(map(int, reg.labels[clipped]))
            reg = replace(reg, own=erase, straddle=tuple(sorted(straddles - {0})))
    clear, dest = scan_move.footprints(reg, moves)
    permitted = clear | dest
    moving = {move.cluster for move in moves}
    for i, cluster in enumerate(reg.clusters):
        if cluster.kind == "peer" and i not in moving:
            fixed[scan_move._slice(cluster.bbox)] |= cluster.mask
    sample = metrics.redraw if metrics is not None else None
    placed = None
    switched = False
    for char, alpha, x, y in glyphs:
        switched_glyph = next((g for g in metrics.switched if g.alpha is alpha), None) if metrics else None
        if alpha is None or not alpha.size:
            if switched_glyph is not None:
                raise scan_face.InadmissibleFace()
            continue
        ah, aw = alpha.shape
        box = _window_boxes((x, y, x+aw, y+ah), to_window, window.shape)
        if box[2] <= box[0] or box[3] <= box[1]:
            if switched_glyph is not None:
                raise scan_face.InadmissibleFace()
            continue
        m = (pymupdf.Matrix(1, 0, 0, 1, x, y) * to_window
             * pymupdf.Matrix(1, 0, 0, 1, -box[0], -box[1]))
        mc = pixel_center_matrix(m)
        flags = cv2.INTER_NEAREST if uimg.bilevel else cv2.INTER_LINEAR
        matte = cv2.warpAffine(alpha, np.array([[mc.a, mc.c, mc.e], [mc.b, mc.d, mc.f]]),
                               (box[2]-box[0], box[3]-box[1]), flags=flags)
        paint = matte >= .5 if uimg.bilevel else matte > 0
        cells.append((char, box))
        patch = np.s_[box[1]:box[3], box[0]:box[2]]
        if np.any((dest[patch] | fixed[patch]) & paint):
            raise ScanRefusal("no_room", {"reason": "replacement_overlaps_peer"})
        paint &= ~reg.foreign[patch]
        permitted[patch] |= paint
        if switched_glyph is not None:
            core = (matte >= .5) & paint
            if paint_clip is not None:
                l, t, r, b = _window_boxes(paint_clip, to_window, window.shape)
                core[:max(0, t-box[1])] = False
                core[max(0, b-box[1]):] = False
                core[:, :max(0, l-box[0])] = False
                core[:, max(0, r-box[0]):] = False
            scan_face.check_placement(switched_glyph.font_name, char, core, metrics.metrics.class_heights)
            switched = True
        if sample is not None and alpha is sample.glyph.alpha:
            coverage = (matte >= .5) if uimg.bilevel else matte
            placed = sample.placed(metrics, window, patch, coverage, paint)
            if paint_clip is not None:
                # The bounded compositor clips this glyph to its working canvas.
                l, t, r, b = _window_boxes(paint_clip, to_window, window.shape)
                drawn = placed["drawn_alpha"]
                drawn[:t] = drawn[b:] = 0
                drawn[:, :l] = drawn[:, r:] = 0
    if sample is not None and glyphs:
        if placed is None:
            raise ScanRefusal("ambiguous_target", {"reason": "rsr_draw_unlocated"})
        probe = _redraw_probe.get()
        if doc is probe.doc:
            probe.payload = placed
    # Metrics are measured on the same native grid, in the observation window.
    if metrics is not None:
        measured, observed, measurement = metrics[:3]
        measured = scan_synth.control_metrics(observed, measurement, measured, new_text,
                                              hints=metrics.hints or observed.words)
        if reg.frame.advance == measurement.frame.advance:
            reg = replace(reg, frame=replace(reg.frame, glyph_rot=measurement.frame.glyph_rot))
        origin, frame = observed.origin, measurement.frame
        axis = 0 if frame.advance == "x" else 1
        cross = 1-axis
        centre = (reg.snapped[axis]+reg.snapped[axis+2])/2
        source_at_centre = centre+window.origin[axis]-origin[axis]
        baseline = measured.baseline + origin[cross]-window.origin[cross] + source_at_centre*math.tan(frame.skew)
        # M1 and its checker reference the selected cluster's centre. The
        # T1 adapter references coordinate zero in the verification window.
        if not measured_ownership:
            baseline -= centre*math.tan(reg.frame.skew)
        metrics = replace(measured, baseline=baseline)
    axis = 0 if reg.frame.advance == "x" else 1
    cells.sort(key=lambda item: reg.frame.sign*(item[1][axis]+item[1][axis+2]))
    return GateInput(window, EditPlan(reg, metrics, new_text, tuple(cells), moves, permitted, (),
                                      switched_face=switched, tail=tail))


def _native_slot(gate, uimg, page, old_box, left, right):
    """Reserve the actual registered neighbours' destinations in the layout frame."""
    transform = pymupdf.Matrix(gate.before.to_page)*page.rotation_matrix*uimg.m_d2u
    for move in gate.plan.moves:
        cluster = gate.plan.registration.clusters[move.cluster]
        peer = pymupdf.Rect(cluster.bbox)
        dx, dy = move.shift
        source = peer*transform
        dest = (peer+pymupdf.Rect(dx, dy, dx, dy))*transform
        if source.x0 >= old_box[2]-2:
            right = min(right, math.floor(dest.x0)-1)
        elif source.x1 <= old_box[0]+2:
            left = max(left, math.ceil(dest.x1)+1)
    return left, right


def _chebyshev_dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0 or not mask.any():
        return mask.copy()
    k = 2 * radius + 1
    return cv2.dilate(mask.astype(np.uint8), np.ones((k, k), np.uint8)) > 0


def _project_mask_to_plane(
    mask_src: np.ndarray,
    dst_shape: tuple[int, int],
    src_to_dst: pymupdf.Matrix,
    dst_to_src: pymupdf.Matrix,
    *,
    scatter: bool = True,
) -> np.ndarray:
    dh, dw = dst_shape
    sh, sw = mask_src.shape
    out = np.zeros((dh, dw), dtype=bool)
    if dh == 0 or dw == 0 or not mask_src.any():
        return out
    dy_g, dx_g = np.mgrid[0:dh, 0:dw]
    px = dx_g.astype(np.float64) + 0.5
    py = dy_g.astype(np.float64) + 0.5
    sx = np.floor(dst_to_src.a * px + dst_to_src.c * py + dst_to_src.e).astype(np.intp)
    sy = np.floor(dst_to_src.b * px + dst_to_src.d * py + dst_to_src.f).astype(np.intp)
    valid = (sx >= 0) & (sx < sw) & (sy >= 0) & (sy < sh)
    if valid.any():
        out[valid] = mask_src[sy[valid], sx[valid]]
    if scatter:
        sys_i, sxs_i = np.nonzero(mask_src)
        if sys_i.size > 0:
            spx = sxs_i.astype(np.float64) + 0.5
            spy = sys_i.astype(np.float64) + 0.5
            dx = np.floor(src_to_dst.a * spx + src_to_dst.c * spy + src_to_dst.e).astype(np.intp)
            dy = np.floor(src_to_dst.b * spx + src_to_dst.d * spy + src_to_dst.f).astype(np.intp)
            sv = (dx >= 0) & (dx < dw) & (dy >= 0) & (dy < dh)
            if sv.any():
                out[dy[sv], dx[sv]] = True
    return out


def _apply_transplant(doc, page, gate, target, dirty, imgs):
    """Install native window differences into each original decoded layer, including coarser FG."""
    window = gate.before
    reg = gate.plan.registration
    result = scan_move.transplant(window, gate.plan.moves, reg)
    clear, dest = scan_move.footprints(reg, gate.plan.moves)
    cd = clear | dest
    orientation = ~pymupdf.Matrix(window.to_page)
    permitted = gate.plan.permitted
    for (key, samples), (xref, seq, _) in zip(result.layers.items(), window.sources):
        old = window.layers[key]
        if key != "mask" and key.startswith("bg"):
            if not gate.plan.moves:
                continue
            if not np.array_equal(samples, old):
                # Keep backing-impression updates strictly within the optical halo of vacated/moved
                # strokes (2 native samples on 1:1 full-res backing, 1 coarse cell on downsampled MRC)
                # so gradients never spill onto untouched clean paper.
                l2w = pymupdf.Matrix(window.layer_to_window[key])
                scale_k = max(abs(l2w.a) + abs(l2w.c), abs(l2w.b) + abs(l2w.d))
                tp_halo_r = 2 if scale_k < 1.5 else 1
                proj_cd = _project_mask_to_plane(cd, old.shape[:2], ~l2w, l2w, scatter=True)
                allowed_bg = _chebyshev_dilate(proj_cd, tp_halo_r)
                samples = np.where(allowed_bg if samples.ndim == 2 else allowed_bg[..., None], samples, old)
        if key != "mask" and np.array_equal(samples, old):
            continue
        pl = target.placement if key == window.ink_layer else next(p for p in imgs if p.seq == seq)
        raw = target.work if key == window.ink_layer else _source_pixels(doc, xref, writable=True)
        view, to_page = _native_view(raw, pl, orientation)
        offset = pymupdf.Point(0, 0) * pymupdf.Matrix(window.layer_to_window[key]) * pymupdf.Matrix(window.to_page) * ~to_page
        x, y = round(offset.x), round(offset.y)
        tile = view[y:y+samples.shape[0], x:x+samples.shape[1]]
        if key == "mask":
            if np.any((tile > 0) & (tile < 255)):
                tile[..., 0] = scan_move.translate_coverage(tile[..., 0], gate.plan.registration, gate.plan.moves, 255)
            else:
                changed = samples != old
                tile[..., 0][changed] = np.where(samples[changed], 0, 255)
        else:
            if key.startswith("bg"):
                # Each changed backing sample owns all mask-grid samples
                # projecting to that native cell, including any visible halo.
                changed = np.any(samples.reshape(*samples.shape[:2], -1)
                                 != old.reshape(*old.shape[:2], -1), axis=2)
                yy, xx = np.indices(window.shape)
                iy, ix = scan_move.layer_indices(window, key, yy, xx)
                valid = (iy >= 0) & (ix >= 0) & (iy < changed.shape[0]) & (ix < changed.shape[1])
                if permitted is gate.plan.permitted:
                    permitted = permitted.copy()
                permitted[valid] |= changed[iy[valid], ix[valid]]
            tile[:] = samples
        if key != window.ink_layer:
            dirty[xref] = (raw, False)
    return GateInput(window, replace(gate.plan, permitted=permitted))


def _restore_mrc_local_paper(doc, page, gate, target_p, imgs, dirty_images, rect):
    """Fill vacated MRC background cells with smooth local 2D harmonic paper from the untouched ring.

    Applies uniformly to both stationary edits and edits with peer/retained moves, with one
    general fallback preserving parent state if local paper reconstruction cannot be met.
    """
    window = gate.before
    if window.kind != "mrc":
        return gate
    reg = gate.plan.registration
    clear, dest = scan_move.footprints(reg, gate.plan.moves)
    if not clear.any():
        return gate

    saved_gate = gate
    saved_dirty = {
        xref: (dirty_images[xref][0].copy(), dirty_images[xref][1])
        for name, (xref, _, _) in zip(window.layers, window.sources)
        if name.startswith("bg") and xref in dirty_images
    }
    pre_bg_xrefs = set(saved_dirty)

    try:
        orientation = ~pymupdf.Matrix(window.to_page)
        src_mask = window.layers["mask"]
        keep_mask = (src_mask & (~clear)) | reg.foreign

        max_scale = max(
            (max(abs(m[0]) + abs(m[2]), abs(m[1]) + abs(m[3])) for m in window.layer_to_window.values()),
            default=1.0,
        )
        perm_margin = max(3, int(math.ceil(max_scale)) + 2)
        own_slot = reg.own.copy()
        if reg.own.any():
            oys, oxs = np.nonzero(reg.own)
            own_slot[int(oys.min()) : int(oys.max()) + 1, int(oxs.min()) : int(oxs.max()) + 1] = True
        new_box_union = np.zeros(window.shape, dtype=bool)
        for _ch, (gx0, gy0, gx1, gy1) in gate.plan.placements:
            new_box_union[max(0, gy0) : min(window.shape[0], gy1), max(0, gx0) : min(window.shape[1], gx1)] = True
        expected_support = own_slot | clear | dest | new_box_union
        allowed_perm = _chebyshev_dilate(expected_support, perm_margin)

        wh, ww = window.shape
        adv = reg.frame.advance
        cross_len = wh if adv == "x" else ww
        ref_heights: list[float] = []
        if reg.own.any():
            oys, oxs = np.nonzero(reg.own)
            ref_heights.append(float((oys.max() - oys.min() + 1) if adv == "x" else (oxs.max() - oxs.min() + 1)))
        sn_h = (reg.snapped[3] - reg.snapped[1]) if adv == "x" else (reg.snapped[2] - reg.snapped[0])
        if sn_h > 0:
            ref_heights.append(float(sn_h))
        for ch, (x0, y0, x1, y1) in gate.plan.placements:
            if ch and not ch.isspace():
                ph = (y1 - y0) if adv == "x" else (x1 - x0)
                if ph > 0:
                    ref_heights.append(float(ph))
        ref_h = max(6.0, float(np.median(ref_heights)) if ref_heights else max(8.0, float(reg.band[1] - reg.band[0])))
        cross_pad = max(6, int(math.ceil(0.65 * ref_h)))
        p_lo = max(0, int(reg.band[0]) - cross_pad - perm_margin)
        p_hi = min(cross_len, int(reg.band[1]) + cross_pad + perm_margin)
        band_env = np.zeros(window.shape, dtype=bool)
        if adv == "x":
            band_env[p_lo:p_hi, :] = True
        else:
            band_env[:, p_lo:p_hi] = True
        allowed_perm &= band_env

        clear_halo_win = _chebyshev_dilate(clear, 3) & (~keep_mask) & (~dest)

        jpx = {form: parts for form, *_ in page.get_xobjects() if (parts := _jpx_parts(doc, form))}
        top_pl = next((p for p in imgs if p.seq == window.sources[0][1]), target_p)
        parts_m = jpx.get(top_pl.xref)
        _, _, _, _, inv_m, _, _ = _resolve_scan_placement(doc, imgs, jpx=jpx)
        full_mask_raw = parts_m.mask(doc) if parts_m is not None else _source_pixels(doc, target_p.xref)
        full_mask_view, mask_to_page = _native_view(full_mask_raw, target_p, orientation)
        full_src_ink = full_mask_view[..., 0] > 0 if inv_m else full_mask_view[..., 0] < 255

        permitted = gate.plan.permitted
        yy_w, xx_w = np.indices(window.shape)

        for (name, _), (xref, seq, _) in zip(window.layers.items(), window.sources):
            if not name.startswith("bg"):
                continue
            pl = next(p for p in imgs if p.seq == seq)
            already_dirty = xref in dirty_images
            src_orig_raw = _source_pixels(doc, xref)
            raw = dirty_images[xref][0] if already_dirty else src_orig_raw.copy()
            view, bg_to_page = _native_view(raw, pl, orientation)
            orig_view, _ = _native_view(src_orig_raw, pl, orientation)

            win_to_bg = pymupdf.Matrix(window.to_page) * ~bg_to_page
            bg_to_win = bg_to_page * ~pymupdf.Matrix(window.to_page)
            mask_to_bg = mask_to_page * ~bg_to_page
            bg_to_mask = bg_to_page * ~mask_to_page

            parts_bg = jpx.get(pl.xref)
            logical_bg = _jpeg_parts(doc, pl.xref)
            f_ref = parts_bg.stock if parts_bg else logical_bg[0] if logical_bg else pl.xref
            bg_filters = doc.xref_get_key(f_ref, "Filter")[1]
            bg_lossy = any(c in bg_filters for c in ("DCTDecode", "JPXDecode"))

            core_clear_bg = _project_mask_to_plane(clear, view.shape[:2], win_to_bg, bg_to_win, scatter=True)
            if not core_clear_bg.any():
                continue
            if bg_lossy and max_scale < 1.5:
                halo_clear_bg = _project_mask_to_plane(
                    clear_halo_win, view.shape[:2], win_to_bg, bg_to_win, scatter=False
                )
                write_bg = core_clear_bg | halo_clear_bg
            else:
                write_bg = core_clear_bg.copy()

            keep_bg = _project_mask_to_plane(keep_mask, view.shape[:2], win_to_bg, bg_to_win, scatter=True)
            dest_bg = _project_mask_to_plane(dest, view.shape[:2], win_to_bg, bg_to_win, scatter=True)
            if already_dirty and dest_bg.any():
                tp_moved = np.any(
                    view.reshape(*view.shape[:2], -1) != orig_view.reshape(*orig_view.shape[:2], -1),
                    axis=2,
                )
                dest_bg = dest_bg | (_chebyshev_dilate(dest_bg, 1) & tp_moved)

            forbid_bg = _project_mask_to_plane(~allowed_perm, view.shape[:2], win_to_bg, bg_to_win, scatter=True)
            iy_w = np.floor(win_to_bg.b * (xx_w + 0.5) + win_to_bg.d * (yy_w + 0.5) + win_to_bg.f).astype(np.intp)
            ix_w = np.floor(win_to_bg.a * (xx_w + 0.5) + win_to_bg.c * (yy_w + 0.5) + win_to_bg.e).astype(np.intp)
            in_win_bg = np.zeros(view.shape[:2], dtype=bool)
            vw = (iy_w >= 0) & (iy_w < view.shape[0]) & (ix_w >= 0) & (ix_w < view.shape[1])
            in_win_bg[iy_w[vw], ix_w[vw]] = True

            base_free_bg = in_win_bg & (~keep_bg) & (~dest_bg)
            legal_bg = base_free_bg & (~forbid_bg)
            write_bg &= legal_bg
            if not gate.plan.moves:
                clear_rect = rect | (pymupdf.Rect(scan_move._bounds(clear)) * pymupdf.Matrix(window.to_page))
                ys_b, xs_b = np.nonzero(write_bg)
                if ys_b.size:
                    pts_x = (xs_b + 0.5) * bg_to_page.a + (ys_b + 0.5) * bg_to_page.c + bg_to_page.e
                    pts_y = (xs_b + 0.5) * bg_to_page.b + (ys_b + 0.5) * bg_to_page.d + bg_to_page.f
                    in_r = (
                        (pts_x >= clear_rect.x0) & (pts_x <= clear_rect.x1)
                        & (pts_y >= clear_rect.y0) & (pts_y <= clear_rect.y1)
                    )
                    if in_r.any():
                        write_bg[ys_b[~in_r], xs_b[~in_r]] = False
            if not write_bg.any():
                continue

            if not bg_lossy and not gate.plan.moves:
                raw_own_bg = _project_mask_to_plane(own_slot, view.shape[:2], win_to_bg, bg_to_win, scatter=True)
                box_zone_bg = _chebyshev_dilate(raw_own_bg, 4) & base_free_bg
                ys_l, xs_l = np.nonzero(box_zone_bg)
                if ys_l.size:
                    pts_x = (xs_l + 0.5) * bg_to_page.a + (ys_l + 0.5) * bg_to_page.c + bg_to_page.e
                    pts_y = (xs_l + 0.5) * bg_to_page.b + (ys_l + 0.5) * bg_to_page.d + bg_to_page.f
                    in_r = (pts_x >= rect.x0) & (pts_x <= rect.x1) & (pts_y >= rect.y0) & (pts_y <= rect.y1)
                    if in_r.any():
                        box_zone_bg[ys_l[~in_r], xs_l[~in_r]] = False
                wys_b, wxs_b = np.nonzero(write_bg | box_zone_bg)
            else:
                box_zone_bg = None
                wys_b, wxs_b = np.nonzero(write_bg)

            pad = 18
            ty0 = max(0, int(wys_b.min()) - pad)
            ty1 = min(view.shape[0], int(wys_b.max()) + 1 + pad)
            tx0 = max(0, int(wxs_b.min()) - pad)
            tx1 = min(view.shape[1], int(wxs_b.max()) + 1 + pad)

            sub_orig = orig_view[ty0:ty1, tx0:tx1]
            sub_view = view[ty0:ty1, tx0:tx1]
            if sub_orig.ndim == 2:
                sub_orig = sub_orig[..., None]
                sub_view = sub_view[..., None]
            sub_write = write_bg[ty0:ty1, tx0:tx1].copy()
            sub_box_zone = box_zone_bg[ty0:ty1, tx0:tx1] if box_zone_bg is not None else None

            mx0, my0, mx1, my1 = _window_boxes(
                pymupdf.Rect(tx0, ty0, tx1, ty1), bg_to_mask, full_src_ink.shape
            )
            sub_full_ink = full_src_ink[my0:my1, mx0:mx1]
            if bg_lossy:
                excl_r = 4 * max(int(round(max_scale)), 3)
                sub_full_ink_dil = _chebyshev_dilate(sub_full_ink, excl_r)
            else:
                sub_full_ink_dil = _chebyshev_dilate(sub_full_ink, 2 * max(1, int(round(max_scale))))
            sub_m2b = pymupdf.Matrix(1, 0, 0, 1, mx0, my0) * mask_to_bg * pymupdf.Matrix(1, 0, 0, 1, -tx0, -ty0)
            sub_b2m = pymupdf.Matrix(1, 0, 0, 1, tx0, ty0) * bg_to_mask * pymupdf.Matrix(1, 0, 0, 1, -mx0, -my0)
            ink_excl_bg = _project_mask_to_plane(
                sub_full_ink_dil, (ty1 - ty0, tx1 - tx0), sub_m2b, sub_b2m, scatter=True
            )
            unknown = sub_write | ink_excl_bg
            if unknown.all():
                unknown = sub_write.copy()
            if unknown.all():
                continue

            known = ~unknown
            sub_orig_f = sub_orig.astype(np.float32)
            if int(known.sum()) >= 16:
                sw_ys, sw_xs = np.nonzero(sub_write)
                band_known = np.zeros_like(known)
                if adv == "x":
                    by_lo = max(0, int(sw_ys.min()) - 2)
                    by_hi = min(known.shape[0], int(sw_ys.max()) + 3)
                    band_known[by_lo:by_hi, :] = known[by_lo:by_hi, :]
                else:
                    bx_lo = max(0, int(sw_xs.min()) - 2)
                    bx_hi = min(known.shape[1], int(sw_xs.max()) + 3)
                    band_known[:, bx_lo:bx_hi] = known[:, bx_lo:bx_hi]
                ref_known = band_known if int(band_known.sum()) >= 8 else known
                k_vals = sub_orig_f[ref_known]
                k_med = np.median(k_vals, axis=0)
                k_mad = np.median(np.abs(k_vals - k_med[None, :]), axis=0) / 0.6745
                step_diffs = []
                if sub_orig_f.shape[0] > 1:
                    m0 = known[:-1, :] & known[1:, :]
                    if m0.any():
                        step_diffs.append(np.abs(sub_orig_f[1:, :] - sub_orig_f[:-1, :])[m0])
                if sub_orig_f.shape[1] > 1:
                    m1 = known[:, :-1] & known[:, 1:]
                    if m1.any():
                        step_diffs.append(np.abs(sub_orig_f[:, 1:] - sub_orig_f[:, :-1])[m1])
                step_sig = (
                    np.median(np.concatenate(step_diffs, axis=0), axis=0) / 0.954
                    if step_diffs
                    else np.ones(sub_orig_f.shape[2], dtype=np.float32)
                )
                step_sig = np.maximum(step_sig, 1.0)
                k_scale = np.maximum(2.0 * step_sig, np.minimum(k_mad, 4.0 * step_sig))
                inlier = np.all(np.abs(sub_orig_f - k_med[None, None, :]) <= 3.5 * k_scale[None, None, :], axis=2)
                if sub_box_zone is not None:
                    sub_view_f = sub_view.astype(np.float32)
                    inlier_view = np.all(
                        np.abs(sub_view_f - k_med[None, None, :]) <= 3.5 * k_scale[None, None, :],
                        axis=2,
                    )
                    cand_box = sub_box_zone & (~inlier_view)
                    if cand_box.any():
                        _, cc_labels = cv2.connectedComponents((cand_box | sub_write).astype(np.uint8))
                        anchored_ids = np.unique(cc_labels[sub_write])
                        anchored_ids = anchored_ids[anchored_ids > 0]
                        box_ghost = cand_box & np.isin(cc_labels, anchored_ids)
                        if box_ghost.any():
                            sub_write |= box_ghost
                            unknown |= box_ghost
                refined_known = (~unknown) & inlier
                if int(refined_known.sum()) >= 8:
                    known = refined_known
                    unknown = ~known

            paper_f = erase.harmonic_paper_fill(sub_orig, unknown)
            if erase.is_clean_paper_hole(sub_orig, sub_view, paper_f, known, sub_write):
                continue

            filled_u8 = np.rint(paper_f).clip(0, 255).astype(np.uint8)
            new_sub = np.where(sub_write[..., None], filled_u8, sub_view)
            if np.array_equal(new_sub, sub_view):
                continue
            if view.ndim == 2:
                view[ty0:ty1, tx0:tx1] = new_sub[..., 0]
            else:
                view[ty0:ty1, tx0:tx1] = new_sub
            dirty_images[xref] = (raw, False)

            full_delta = np.any(
                view.reshape(*view.shape[:2], -1) != orig_view.reshape(*orig_view.shape[:2], -1),
                axis=2,
            )
            if permitted is gate.plan.permitted:
                permitted = permitted.copy()
            permitted[vw] |= full_delta[iy_w[vw], ix_w[vw]]

        return GateInput(window, replace(gate.plan, permitted=permitted))
    except Exception:  # noqa: BLE001
        for name, (xref, _, _) in zip(window.layers, window.sources):
            if not name.startswith("bg"):
                continue
            if xref in pre_bg_xrefs:
                dirty_images[xref] = saved_dirty[xref]
            else:
                dirty_images.pop(xref, None)
        return saved_gate


def _stationary_mrc_paper(doc, page, gate, target, backgrounds, rect, seed):
    """Measure backing-layer bleed on vacated ink and include its native footprint."""
    source = gate.before
    pr = target.pixel_rect_for(rect)
    clear = gate.plan.registration.own & source.layers["mask"]
    if pr.is_empty() or not clear.any():
        return gate, {}
    raw = np.zeros((target.height, target.width), bool)
    view, _ = _native_view(raw, target, ~pymupdf.Matrix(source.to_page))
    x, y = source.origin
    h, w = source.shape
    view[y:y+h, x:x+w] = clear
    dirty = {}
    _erase_mrc_backgrounds(doc, page, target, rect, pr, raw[pr.y0:pr.y1, pr.x0:pr.x1],
                           backgrounds, seed, dirty)
    permitted = gate.plan.permitted.copy()
    yy, xx = np.indices(source.shape)
    for name, (xref, seq, _) in zip(source.layers, source.sources):
        if not name.startswith("bg") or xref not in dirty:
            continue
        background = next(pl for pl in backgrounds if pl.seq == seq)
        delta = np.any(dirty[xref][0] != _source_pixels(doc, xref), axis=2)
        native, to_page = _native_view(delta, background, ~pymupdf.Matrix(source.to_page))
        window_to_bg = pymupdf.Matrix(source.to_page) * ~to_page
        iy = np.floor(window_to_bg.b*(xx+.5)+window_to_bg.d*(yy+.5)+window_to_bg.f).astype(int)
        ix = np.floor(window_to_bg.a*(xx+.5)+window_to_bg.c*(yy+.5)+window_to_bg.e).astype(int)
        valid = (iy >= 0) & (iy < native.shape[0]) & (ix >= 0) & (ix < native.shape[1])
        permitted[valid] |= native[iy[valid], ix[valid]]
    return GateInput(source, replace(gate.plan, permitted=permitted)), dirty


def _protect_transplant(doc, gate, target, dirty):
    """Keep foreign and exterior ink-layer samples even inside a replacement glyph box."""
    source = gate.before
    reg = gate.plan.registration
    allowed = gate.plan.permitted & ~reg.foreign
    raw, _ = _native_view(target.work, target.placement, ~pymupdf.Matrix(source.to_page))
    x, y = source.origin
    h, w = source.shape
    tile = raw[y:y+h, x:x+w]
    original = source.layers[source.ink_layer]
    if source.ink_layer == "mask":
        # A soft mask can carry fractional coverage outside the move. Recover
        # those actual native samples rather than expanding its boolean witness.
        raw_mask = _source_pixels(doc, target.placement.xref)
        oriented, _ = _native_view(raw_mask, target.placement, ~pymupdf.Matrix(source.to_page))
        original = oriented[y:y+h, x:x+w]
        if target.inverted_mask:
            original = 255-original
    np.copyto(tile, original.astype(tile.dtype, copy=False), where=~allowed[..., None])
    target.sync_work_to_raw()
    # A replacement stroke may share a coarse colour cell with a stationary
    # or newly moved stroke, even when their mask footprints are disjoint.
    if "fg" in source.layers:
        fg_xref = source.sources[list(source.layers).index("fg")][0]
        if fg_xref not in dirty:
            return
        fg = source.layers["fg"]
        view, to_page = _native_view(dirty[fg_xref][0], target.placement, ~pymupdf.Matrix(source.to_page))
        offset = pymupdf.Point(0, 0) * pymupdf.Matrix(source.layer_to_window["fg"]) * pymupdf.Matrix(source.to_page) * ~to_page
        x, y = round(offset.x), round(offset.y)
        tile = view[y:y+fg.shape[0], x:x+fg.shape[1]]
        clear, _ = scan_move.footprints(reg, gate.plan.moves)
        fixed = scan_move.layer_indices(source, "fg", *np.nonzero(source.layers["mask"] & ~clear))
        tile[fixed] = fg[fixed]
        for move in gate.plan.moves:
            sy, sx, dy, dx = scan_move._indices(reg, move)
            tile[scan_move.layer_indices(source, "fg", dy, dx)] = fg[scan_move.layer_indices(source, "fg", sy, sx)]


def _moved_hidden_rect(gate, source, fallback):
    """Translate a hidden word by the same page vector as its registered peer."""
    wr = pymupdf.Rect(source)
    matrix = pymupdf.Matrix(gate.before.to_page)
    box = wr * ~matrix
    matches = []
    for move in gate.plan.moves:
        c = gate.plan.registration.clusters[move.cluster]
        peer = pymupdf.Rect(c.bbox)
        overlap = abs(peer & box)
        if overlap:
            matches.append((overlap, move))
    if not matches:
        return pymupdf.Rect(fallback)
    dx, dy = max(matches, key=lambda item: item[0])[1].shift
    vx, vy = matrix.a*dx + matrix.c*dy, matrix.b*dx + matrix.d*dy
    return wr + (vx, vy, vx, vy)


def _gate_hidden(gate, insertions, deletes, shifted=()):
    ops = []
    for rect in deletes:
        area = pymupdf.Rect(rect) * ~pymupdf.Matrix(gate.before.to_page)
        text = " ".join(word for word, box in gate.before.words if area.intersects(box))
        ops.append(HiddenOp("delete", text, tuple(rect), tuple(rect), (0., 0.)))
    for text, rect in insertions:
        ops.append(HiddenOp("insert", text, tuple(rect), None, (0., 0.)))
    for text, old, new in shifted:
        ops.append(HiddenOp("shift", text, tuple(new), tuple(old), (new[0]-old[0], new[1]-old[1])))
    return (GateInput(gate.before, replace(gate.plan, hidden_ops=tuple(ops))),)


def _direct_gate(doc, report):
    """Check each completed operation before a standalone publisher saves the revision."""
    from . import scancheck

    verdicts, unchecked = [], []
    inputs = report.pop("scan_gate")
    for item in inputs:
        if item.before.revision.startswith("jpx-") or any(_is_jpx_filter(doc, xref) for xref, _, _ in item.before.sources):
            unchecked.append("jpx")
            scan_face.reject_unverified_tail((item,))
        else:
            try:
                verdicts.append(scancheck.check(item.before, reopen_window(doc, item.before), item.plan))
            except Exception:
                scan_face.reject_unverified_tail((item,))
                raise
    report["scan_gate"] = scancheck.verdict_dict(verdicts, unchecked=unchecked if inputs else ["raster_plan"])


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
    raw = _source_pixels(doc, placement.xref, writable=True)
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
            word_id=cb.word_id,
        )
        for i, cb in enumerate(chars)
    ]


def _text_layer_chars(page: pymupdf.Page, spans: list[inspector.Span]) -> list[_CharBox]:
    """Extract hidden/OCR character boxes from the page's PDF text layer."""
    rot = page.rotation_matrix
    out: list[_CharBox] = []
    span_id = 0
    word_id = 0
    for sp in spans:
        if sp.visibility == "visible":
            continue
        span_entries: list[tuple[str, pymupdf.Rect, pymupdf.Point, int]] = []
        had_space = False
        for ch, origin, box in sp.chars:
            if ch.isspace():
                if span_entries and not had_space:
                    word_id += 1
                    had_space = True
                continue
            r_disp = rect_to_displayed(page, pymupdf.Rect(box))
            if r_disp.is_empty or r_disp.width <= 0 or r_disp.height <= 0:
                continue
            o_disp = pymupdf.Point(origin) * rot
            if span_entries and not had_space:
                prev_r = span_entries[-1][1]
                if r_disp.x0 - prev_r.x1 > 0.25 * max(prev_r.height, r_disp.height, 1.0):
                    word_id += 1
            had_space = False
            span_entries.append((ch, r_disp, o_disp, word_id))
        if not span_entries:
            continue

        for i, (ch, r_disp, o_disp, wid) in enumerate(span_entries):
            if i + 1 < len(span_entries) and span_entries[i + 1][3] == wid:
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
                    confidence=1.0, span_id=span_id, line_id=0, word_id=wid,
                )
            )
        span_id += 1
        word_id += 1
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
    word_id = 0
    for idx, (quad, txt) in enumerate(zip(boxes, txts)):
        txt_s = str(txt or "").strip()
        if not txt_s:
            continue
        char_items = word_results[idx] if idx < len(word_results) else None
        items: list[tuple[str, float, pymupdf.Rect, int]] = []
        had_space = False
        if char_items:
            for item in char_items:
                if not (isinstance(item, (tuple, list)) and len(item) >= 3 and item[2] is not None):
                    continue
                ch = str(item[0])
                if not ch or ch.isspace():
                    if items and not had_space:
                        word_id += 1
                        had_space = True
                    continue
                conf = float(item[1]) if item[1] is not None else 0.8
                x0, y0, x1, y1 = _quad_bbox(item[2])
                r = pymupdf.Rect(x0 / scale, y0 / scale, x1 / scale, y1 / scale) & disp_box
                if r.is_empty:
                    continue
                if items and not had_space:
                    prev_r = items[-1][2]
                    if r.x0 - prev_r.x1 > 0.25 * max(prev_r.height, r.height, 1.0):
                        word_id += 1
                had_space = False
                items.append((ch, conf, r, word_id))
        if not items:
            # Proportional fallback along the line quad.
            lx0, ly0, lx1, ly1 = _quad_bbox(quad)
            weights = [0.5 if c.isascii() else 1.0 for c in txt_s]
            tot = sum(weights) or 1.0
            acc = 0.0
            had_space = False
            for ch, wt in zip(txt_s, weights):
                cx0 = lx0 + (lx1 - lx0) * (acc / tot)
                acc += wt
                cx1 = lx0 + (lx1 - lx0) * (acc / tot)
                if ch.isspace():
                    if items and not had_space:
                        word_id += 1
                        had_space = True
                    continue
                r = pymupdf.Rect(cx0 / scale, ly0 / scale, cx1 / scale, ly1 / scale) & disp_box
                if not r.is_empty:
                    had_space = False
                    items.append((ch, 0.75, r, word_id))

        for i, (ch, conf, r, wid) in enumerate(items):
            if i + 1 < len(items) and items[i + 1][3] == wid:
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
                    confidence=conf, span_id=span_id, line_id=0, word_id=wid,
                )
            )
        span_id += 1
        word_id += 1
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
    """Keep shifts off native neighbours, blank scan clicks, and textured/reverse backgrounds."""
    if any(s.visibility == "visible" and s.text.strip() and pymupdf.Rect(s.bbox).intersects(rect)
           for s in inspector.text_spans(page)):
        return True
    box = rect_to_displayed(page, pymupdf.Rect(rect)) & page.rect
    if box.is_empty:
        return False
    # Blank cursor sliver from ui.type_blank (<= 1.25 pt wide): route to clone_edit's
    # optical blank typer so light-paper, MRC, and bilevel scans match ink colour,
    # stroke weight, height, and baseline (while preserving edit_printed width>=height callers).
    if box.width <= 1.25 and box.height >= 4.0:
        return True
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


def _measure_stroke_width(depth: np.ndarray, peak: float | None = None, *, bilevel: bool = False) -> float:
    """Medial-ridge stroke diameter at half contrast in pixels (upsampled on small/bilevel glyphs)."""
    if depth.size == 0:
        return 0.0
    if peak is None:
        nz = depth[depth > 0.05]
        if nz.size < 2:
            return 0.0
        peak = float(np.percentile(nz, 95))
    if peak <= 1e-4:
        return 0.0
    h, w = depth.shape[:2]
    if bilevel:
        # Match high-DPI nearest-neighbor rendering of 1-bit scans so 2-5 px strokes have
        # zero odd-integer distanceTransform quantization bias, and close tiny 1-2 px scan
        # pinholes inside thick 1-bit stems so distanceTransform reflects true perceived weight.
        scale = 4 if min(h, w) < 120 else 2
        mask_raw = (depth > peak * 0.5).astype(np.uint8)
        if not mask_raw.any():
            return 0.0
        # Strip isolated tiny salt-and-pepper dust specks so noisy Xerox scans never pull
        # the median ridge stroke width down to 1-2 px.
        if min(h, w) >= 24:
            n_sp, lbl_sp, st_sp, _ = cv2.connectedComponentsWithStats(mask_raw, connectivity=8)
            if n_sp > 2:
                areas_sp = st_sp[1:, cv2.CC_STAT_AREA]
                max_area_sp = int(areas_sp.max())
                tot_area_sp = int(areas_sp.sum())
                speck_dim = max(3, int(round(0.11 * min(h, w))))
                speck_area = max(6, int(round(0.015 * max_area_sp)))
                if max_area_sp >= 36:
                    drop_ids = [
                        k for k in range(1, n_sp)
                        if int(st_sp[k, cv2.CC_STAT_AREA]) <= speck_area
                        and int(st_sp[k, cv2.CC_STAT_WIDTH]) <= speck_dim
                        and int(st_sp[k, cv2.CC_STAT_HEIGHT]) <= speck_dim
                    ]
                    if drop_ids:
                        kept_area = tot_area_sp - sum(int(st_sp[k, cv2.CC_STAT_AREA]) for k in drop_ids)
                        if kept_area >= 0.70 * tot_area_sp:
                            mask_raw = mask_raw.copy()
                            for dk in drop_ids:
                                mask_raw[lbl_sp == dk] = 0
        if min(h, w) >= 50 and int(cv2.erode(mask_raw, np.ones((5, 5), np.uint8)).sum()) >= 0.10 * int(mask_raw.sum()):
            inv_m = 1 - mask_raw
            n_h, lbl_h, st_h, _ = cv2.connectedComponentsWithStats(inv_m, connectivity=4)
            if n_h > 1:
                for hk in range(1, n_h):
                    hx = int(st_h[hk, cv2.CC_STAT_LEFT])
                    hy = int(st_h[hk, cv2.CC_STAT_TOP])
                    hw = int(st_h[hk, cv2.CC_STAT_WIDTH])
                    hh = int(st_h[hk, cv2.CC_STAT_HEIGHT])
                    ha = int(st_h[hk, cv2.CC_STAT_AREA])
                    if hx > 0 and hy > 0 and hx + hw < w and hy + hh < h and ha <= 2 and max(hw, hh) <= 2:
                        mask_raw[lbl_h == hk] = 1
        mask = cv2.resize(mask_raw, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)
    else:
        scale = 2 if min(h, w) < 40 else 1
        arr = (
            cv2.resize(depth.astype(np.float32), None, fx=2.0, fy=2.0, interpolation=cv2.INTER_LINEAR)
            if scale == 2
            else depth.astype(np.float32)
        )
        mask = (arr > peak * 0.5).astype(np.uint8)
        if not mask.any():
            return 0.0
        if min(mask.shape[:2]) >= 24:
            n_sp, lbl_sp, st_sp, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            if n_sp > 2:
                areas_sp = st_sp[1:, cv2.CC_STAT_AREA]
                max_area_sp = int(areas_sp.max())
                tot_area_sp = int(areas_sp.sum())
                speck_dim = max(3, int(round(0.11 * min(mask.shape[:2]))))
                speck_area = max(6, int(round(0.015 * max_area_sp)))
                if max_area_sp >= 36:
                    drop_ids = [
                        k for k in range(1, n_sp)
                        if int(st_sp[k, cv2.CC_STAT_AREA]) <= speck_area
                        and int(st_sp[k, cv2.CC_STAT_WIDTH]) <= speck_dim
                        and int(st_sp[k, cv2.CC_STAT_HEIGHT]) <= speck_dim
                    ]
                    if drop_ids:
                        kept_area = tot_area_sp - sum(int(st_sp[k, cv2.CC_STAT_AREA]) for k in drop_ids)
                        if kept_area >= 0.70 * tot_area_sp:
                            mask = mask.copy()
                            for dk in drop_ids:
                                mask[lbl_sp == dk] = 0
    dist = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    ridge = (dist > 0) & (dist >= cv2.dilate(dist, np.ones((3, 3), np.uint8)) - 0.01)
    if ridge.any():
        diams = (2.0 * dist[ridge]) / float(scale)
        lo, hi = np.percentile(diams, [25, 75])
        return max(0.5, float(np.mean(np.clip(diams, lo, hi))))
    mean_d = float(dist[mask != 0].mean())
    return max(0.5, (2.0 * mean_d) / float(scale))


def _word_stroke(depth, peak, bilevel, neighbours, crowded_cap):
    sw = _measure_stroke_width(depth, peak=peak, bilevel=bilevel)
    if sw < .6:
        return None
    # Match only same-weight neighbours, particularly on stacked-jamo words.
    matching = [v for v in neighbours if abs(v - sw) <= .22 * max(sw, 1.)]
    stroke = .5 * sw + .5 * float(np.median(matching)) if matching else sw
    # Touching letters at low DPI close counters and inflate the ridge diameter.
    if crowded_cap and stroke > .32 * crowded_cap:
        return .29 * crowded_cap
    return stroke


def _redraw_source_cell(window, reg, parts, index, chars, segments, located, to_native):
    """Resolve an unassigned probe from the ordinary writer's segmented source occurrence."""
    def unlocated(cause):
        raise ScanRefusal("ambiguous_target", {"reason": "rsr_source_cell_unlocated", "locator": cause})

    if index >= len(chars) or chars[index].isspace():
        unlocated("no_source_grapheme")
    if not reg.own.any():
        unlocated("empty_registration")
    depth, _ = scan_synth._depth(window, reg)
    core = reg.own & (depth >= np.percentile(depth[reg.own], 95)/2)
    # A soft shoulder can join a retained run while its half-contrast print
    # still has one measured paper gutter between every pair of letters.
    for group, cluster in parts.items():
        if index not in group or group != tuple(range(group[0], group[-1]+1)) or group[0] < 0 or reg.frame.glyph_rot:
            continue
        patch = scan_move._slice(cluster.bbox)
        ink = cluster.mask & core[patch]
        if not ink.any():
            continue
        spans = scan_synth._runs(ink.any(axis=0))
        if len(spans) != len(group):
            continue
        slot = group.index(index)
        left = (spans[slot-1, 1] + spans[slot, 0])//2 if slot else 0
        right = (spans[slot, 1] + spans[slot+1, 0])//2 if slot+1 < len(spans) else ink.shape[1]
        mask = cluster.mask[:, left:right]
        l, t, r, b = scan_move._bounds(mask)
        x, y = cluster.bbox[:2]
        return Cluster((x+left+l, y+t, x+left+r, y+b), mask[t:b, l:r].copy(), "peer", 0)
    printed = [i for i, ch in enumerate(chars) if not ch.isspace()]
    slot = printed.index(index)
    labelled = [(ch, seg) for ch, seg in segments if not ch.isspace()]
    if [ch for ch, _ in labelled] == [chars[i] for i in printed] and labelled[slot][1] is not None:
        seg = labelled[slot][1]
        support, x, y = seg.alpha > 0, seg.gx0, seg.gy0
        # Two OCR letters may have snapped to the very same donor on their line.
        for j, (_, other) in enumerate(labelled):
            if j == slot or other is None:
                continue
            l, t = max(x, other.gx0), max(y, other.gy0)
            r = min(x+support.shape[1], other.gx0+other.alpha.shape[1])
            b = min(y+support.shape[0], other.gy0+other.alpha.shape[0])
            if r > l and b > t and np.any((seg.alpha[t-y:b-y, l-x:r-x] >= .5)
                    & (other.alpha[t-other.gy0:b-other.gy0, l-other.gx0:r-other.gx0] >= .5)):
                unlocated("shared_segment_ink")
    elif located is not None and len(located.syllables) == len(printed):
        syl = located.syllables[slot]
        x, y = syl.x0, syl.y0
        labels = located.win_labels[y-located.win_sy0:syl.y1-located.win_sy0,
                                     x-located.win_sx0:syl.x1-located.win_sx0]
        support = np.isin(labels, syl.comp_ids)
    else:
        unlocated("no_registered_slot")
    # A char box clipped out of a connected glyph is not a measured source cell.
    # Test the whole registered component on the same half-contrast grid as RSR.
    transform = pixel_center_matrix(pymupdf.Matrix(1, 0, 0, 1, x, y) * to_native)
    support = cv2.warpAffine(support.astype(np.uint8),
                             np.array([[transform.a, transform.c, transform.e],
                                       [transform.b, transform.d, transform.f]]),
                             window.shape[::-1], flags=cv2.INTER_NEAREST).astype(bool)
    _, components = cv2.connectedComponents(core.astype(np.uint8))
    ids = np.unique(components[support & core])
    if not ids.size:
        unlocated("slot_without_owned_ink")
    body = np.isin(components, ids)
    if np.any(body & ~support):
        unlocated("joined_source_ink")
    for group, cluster in parts.items():
        if index not in group and np.any(body[scan_move._slice(cluster.bbox)] & cluster.mask):
            unlocated("conflicting_source_ownership")
    mask = support & reg.own
    box = scan_move._bounds(mask)
    return Cluster(box, mask[scan_move._slice(box)].copy(), "peer", 0)


def _held_out_word_stroke(cell, to_native, source_box, roi_diff, bilevel,
                          neighbours, own_segments, crowded_cap):
    """Use the same r41 ROI and segment fallbacks, omitting the held-out native ink."""
    cell_box = pymupdf.Rect(cell.bbox) * ~to_native

    def without_cell(samples, x, y):
        h, w = samples.shape
        if not cell_box.intersects((x, y, x+w, y+h)):
            return samples
        l, t, _, _ = cell.bbox
        transform = (pymupdf.Matrix(1, 0, 0, 1, l, t) * ~to_native
                     * pymupdf.Matrix(1, 0, 0, 1, -x, -y))
        m = pixel_center_matrix(transform)
        excluded = cv2.warpAffine(cell.mask.astype(np.uint8), np.array([[m.a, m.c, m.e], [m.b, m.d, m.f]]),
                                  (w, h), flags=cv2.INTER_NEAREST)
        return np.where(excluded, 0, samples)

    peers = []
    for seg, sw in neighbours:
        alpha = without_cell(seg.alpha, seg.gx0, seg.gy0)
        if alpha is not seg.alpha:
            sw = _measure_stroke_width(alpha, bilevel=bilevel)
        if sw >= .6:
            peers.append(sw)
    if roi_diff is not None:
        depth = without_cell(roi_diff, *source_box[:2])
        mask = depth > 0
        peak = 255.
        if not bilevel:
            samples = depth[depth > 12.]
            peak = float(np.percentile(samples, 92)) if samples.size >= 4 else 0.
            mask = depth > max(18., min(85., .28*peak))
        if peak >= 20. and mask.sum() >= 8:
            stroke = _word_stroke(depth * mask, peak, bilevel, peers, crowded_cap)
            if stroke is not None:
                return stroke
    if peers:
        return float(np.median(peers))
    strokes = [_measure_stroke_width(without_cell(seg.alpha, seg.gx0, seg.gy0), bilevel=bilevel)
               for _, seg in own_segments if seg is not None and seg.alpha is not None and seg.alpha.size >= 16]
    strokes = [sw for sw in strokes if sw >= .6]
    return float(np.median(strokes)) if strokes else None


def _measure_stem_hv(mask_bool: np.ndarray) -> tuple[float, float]:
    """Measure parallel-sided (vertical_stem_px, horizontal_stem_px) medians on a glyph mask."""
    if mask_bool.size == 0 or not mask_bool.any():
        return 0.0, 0.0
    ink = np.pad(mask_bool.astype(bool), 2)
    ys = np.where(ink.any(axis=1))[0]
    if not ys.size:
        return 0.0, 0.0
    gh = max(4, int(ys[-1] - ys[0] + 1))
    reach = max(1, int(round(gh * 0.04)))

    def _stems(lines: np.ndarray) -> float:
        edges = np.argwhere(lines[:, 1:] != lines[:, :-1])
        if len(edges) < 2:
            return 0.0
        y, start = edges[::2].T
        end = edges[1::2, 1]
        lo = (y - reach).clip(0, len(lines) - 1)
        hi = (y + reach).clip(0, len(lines) - 1)
        w_lim = lines.shape[1] - 1
        good = (end - start) < max(6, 0.35 * gh)
        for side in (lo, hi):
            s2 = np.minimum(start + 2, w_lim)
            e1 = np.maximum(end - 1, 0)
            s_1 = np.maximum(start - 1, 0)
            e2 = np.minimum(end + 2, w_lim)
            good &= lines[side, s2] & lines[side, e1] & ~lines[side, s_1] & ~lines[side, e2]
        return float(np.median((end - start)[good])) if good.any() else 0.0

    return _stems(ink), _stems(ink.T)


def _measure_hv_contrast(mask_bool: np.ndarray) -> float | None:
    """Estimate horizontal-bar to vertical-stem thickness ratio (serif ~0.35-0.65, sans/mono ~0.78-1.05)."""
    if mask_bool.size < 16 or int(mask_bool.sum()) < 16:
        return None
    v_stem, h_stem = _measure_stem_hv(mask_bool)
    if v_stem >= 2.0 and h_stem >= 1.0:
        return float(np.clip(h_stem / v_stem, 0.20, 1.30))
    # Fallback via 1D run-length lower quartiles for smaller/bilevel crops.
    m = mask_bool.astype(np.int8)
    dh = np.diff(np.pad(m, ((0, 0), (1, 1))), axis=1)
    h_starts = np.flatnonzero(dh > 0)
    h_ends = np.flatnonzero(dh < 0)
    h_runs = h_ends - h_starts
    dv = np.diff(np.pad(m.T, ((0, 0), (1, 1))), axis=1)
    v_starts = np.flatnonzero(dv > 0)
    v_ends = np.flatnonzero(dv < 0)
    v_runs = v_ends - v_starts
    if h_runs.size < 4 or v_runs.size < 4:
        return None
    v_bar = float(np.percentile(v_runs, 25))
    h_st = float(np.percentile(h_runs, 35))
    if h_st <= 0.5:
        return None
    return float(np.clip(v_bar / h_st, 0.20, 1.30))


def _measure_edge_blur_sigma(diff: np.ndarray, peak: float, sx: float, sy: float) -> float:
    """Return matched Gaussian blur sigma (0.0 on crisp digital slides, calibrated on soft scans)."""
    default_sigma = 0.45 * math.sqrt(sx * sy) / (300.0 / 72.0)
    if diff.size == 0 or peak < 20.0:
        return default_sigma if default_sigma > 0.2 else 0.0
    mask = (diff > 0.5 * peak).astype(np.uint8)
    if int(mask.sum()) < 8:
        return default_sigma if default_sigma > 0.2 else 0.0
    k3 = np.ones((3, 3), np.uint8)
    k5 = np.ones((5, 5), np.uint8)
    d1 = cv2.dilate(mask, k3) > 0
    d2 = (cv2.dilate(mask, k5) > 0) & ~d1
    if int(d2.sum()) < 8:
        return 0.0
    # Crisp digital renders drop to near-zero contrast 2 px outside the half-contrast edge.
    tail = float(np.mean(diff[d2])) / max(peak, 1.0)
    if tail < 0.08:
        return 0.0
    if tail < 0.14:
        return min(default_sigma, 0.28)
    return default_sigma if default_sigma > 0.2 else 0.0


def _detect_font_class(
    mask_bool: np.ndarray,
    spans: list[inspector.Span],
    rect: pymupdf.Rect,
    *,
    stroke_ratio: float = 0.0,
    dark_bg: bool = False,
) -> str:
    """Infer 'sans' vs 'serif' from stroke stem contrast, span font hints, and backdrop."""
    v_stem, h_stem = _measure_stem_hv(mask_bool)
    if v_stem >= 3.0 and h_stem >= 1.5:
        return "serif" if (h_stem / v_stem) < 0.63 else "sans"
    # Check hidden text-layer font name ONLY when it explicitly names a known serif or sans family.
    from . import fields as _fields

    for sp in spans:
        if sp.visibility == "visible" or not pymupdf.Rect(sp.bbox).intersects(rect):
            continue
        fname = _fields.fix_mojibake(sp.font or "").lower()
        if not fname or "glyphless" in fname:
            continue
        if any(h in fname for h in _fields.SERIF_HINTS):
            return "serif"
        if any(h in fname for h in _fields.SANS_HINTS):
            return "sans"
    if dark_bg or stroke_ratio >= 0.115:
        return "sans"
    return "serif"


def _sample_core_ink(
    crop_f: np.ndarray,
    darkness: np.ndarray,
    mask: np.ndarray,
    *,
    stroke_w_hint: float | None = None,
) -> np.ndarray:
    """Sample true stroke-centerline ink colour without antialiased fringe dimming."""
    sw = stroke_w_hint if stroke_w_hint is not None else _measure_stroke_width(darkness * mask)
    use_mask = mask
    if sw >= 3.5:
        eroded = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        if int(eroded.sum()) >= 8:
            use_mask = eroded
    vals = darkness[use_mask]
    if vals.size == 0:
        vals = darkness[mask]
        use_mask = mask
    p_lo = 65.0 if sw >= 3.5 else 80.0
    lo = float(np.percentile(vals, p_lo))
    hi = float(np.percentile(vals, 99.0)) if vals.size >= 25 else float(vals.max())
    core = use_mask & (darkness >= lo) & (darkness <= hi)
    if not core.any():
        core = use_mask & (darkness >= lo)
    if not core.any():
        core = use_mask
    return np.median(crop_f[core], axis=0).astype(np.float32)


def _segment_glyph(
    uimg: _UprightImage,
    cb: _CharBox,
    *,
    bg_override: tuple[int, int, np.ndarray] | None = None,
) -> _SegmentedGlyph | None:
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
    bg_surface: np.ndarray | None = None

    if uimg.bilevel:
        ink_mask = crop[..., 0] < 128
        paper = np.full(n_ch, 255.0, np.float32)
        darkness = ink_mask.astype(np.float32) * 255.0
    else:
        # Use per-pixel reconstructed background when provided or when the crop sits on a
        # striped/gradient/photo backdrop whose top/bottom margins vary significantly.
        if bg_override is not None:
            ox_b, oy_b, bg_arr = bg_override
            bh_b, bw_b = bg_arr.shape[:2]
            ix0, iy0 = max(px0, ox_b), max(py0, oy_b)
            ix1, iy1 = min(px1, ox_b + bw_b), min(py1, oy_b + bh_b)
            if ix0 <= x0 + 1.5 and iy0 <= y0 + 1.5 and ix1 >= x1 - 1.5 and iy1 >= y1 - 1.5:
                bg_flat_spread = float(
                    np.max(np.percentile(bg_arr.reshape(-1, n_ch), 90, axis=0)
                           - np.percentile(bg_arr.reshape(-1, n_ch), 10, axis=0))
                )
                if bg_flat_spread <= 18.0:
                    # Fill outside bg_override with reconstructed paper median rather than raw crop
                    # so glyph strokes extending slightly beyond bg_override are never zeroed out.
                    bg_med = np.median(bg_arr.reshape(-1, n_ch), axis=0).astype(np.float32)
                    bg_surface = np.broadcast_to(bg_med, crop.shape).copy()
                else:
                    bg_surface = crop.astype(np.float32)
                bg_surface[iy0 - py0:iy1 - py0, ix0 - px0:ix1 - px0] = bg_arr[
                    iy0 - oy_b:iy1 - oy_b, ix0 - ox_b:ix1 - ox_b
                ]
        if bg_surface is None and crop.shape[0] >= 8 and crop.shape[1] >= 8:
            # Inspect top/bottom margins (not left/right rims, which often touch sibling letters).
            top_rim = crop[0].astype(np.float32)
            bot_rim = crop[-1].astype(np.float32)
            top_spread = float(np.max(np.percentile(top_rim, 85, axis=0) - np.percentile(top_rim, 15, axis=0)))
            bot_spread = float(np.max(np.percentile(bot_rim, 85, axis=0) - np.percentile(bot_rim, 15, axis=0)))
            tb_shift = float(np.max(np.abs(np.median(top_rim, axis=0) - np.median(bot_rim, axis=0))))
            r_top = max(2, min(crop.shape[0] // 4, int(math.floor(y0)) - py0))
            if r_top >= 3:
                row_meds = np.median(crop[:r_top].astype(np.float32), axis=1)
                hstripe_spread = float(np.max(row_meds.max(axis=0) - row_meds.min(axis=0)))
            else:
                hstripe_spread = 0.0
            if min(top_spread, bot_spread) > 16.0 or tb_shift > 16.0 or hstripe_spread > 16.0:
                v_pad = max(2, int(round(0.14 * bh)))
                bx0_r = max(2, int(math.floor(x0)) - px0 - 1)
                by0_r = max(2, int(math.floor(y0)) - py0 - v_pad)
                bx1_r = min(crop.shape[1] - 2, int(math.ceil(x1)) - px0 + 1)
                by1_r = min(crop.shape[0] - 2, int(math.ceil(y1)) - py0 + v_pad)
                if bx1_r > bx0_r + 1 and by1_r > by0_r + 1:
                    ep = erase.erase_patch(
                        np.ascontiguousarray(crop),
                        (bx0_r, by0_r, bx1_r, by1_r),
                        protect_lines=True,
                        seed=0,
                    )
                    bg_surface = crop.astype(np.float32)
                    bg_surface[by0_r:by1_r, bx0_r:bx1_r] = ep.astype(np.float32)
        if bg_surface is not None:
            paper = np.median(bg_surface.reshape(-1, n_ch), axis=0).astype(np.float32)
            darkness = np.max(np.abs(crop.astype(np.float32) - bg_surface), axis=2)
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
        y_pad_in = max(2.0, 0.22 * bh) if _is_cjk(cb.char) else 1.5
        in_y = float(((comp_ys + py0 >= y0 - y_pad_in) & (comp_ys + py0 <= y1 + y_pad_in)).mean())
        if in_x < 0.55 or in_y < 0.55:
            continue
        kept_ids.append(k)

    if not kept_ids:
        return None

    # Drop detached border/bleed pieces that sit far above/below the primary glyph stroke.
    # Preserve detached Hangul jamo ticks (e.g. top stroke of ㅎ / ㅊ) inside the syllable box.
    is_cjk_char = _is_cjk(cb.char)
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
            inside_char_y = (
                (py0 + kt >= y0 - max(3.0, 0.12 * bh))
                and (py0 + kb <= y1 + max(4.0, 0.14 * bh))
            )
            if not (is_cjk_char and inside_char_y):
                if vgap >= 2 and kh <= max(6, int(0.30 * mh)) and mw > 0.45 * mh:
                    continue
            max_span_h = max(int(round(1.45 * mh)), int(round((1.25 if is_cjk_char else 1.18) * bh)))
            if max(mb, kb) - min(mt, kt) > max_span_h:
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
        if cb.char not in ("m", "w", "M", "W") and bw >= 4.0 and comb_w > max(bw * 1.55, 6.0) and comb_w > 1.10 * comb_h:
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
    if bg_surface is not None:
        src_paper = np.median(bg_surface[support], axis=0).astype(np.float32) if support.any() else paper
    elif int(clean.sum()) >= 12:
        src_paper = np.median(crop_f[clean], axis=0).astype(np.float32)
    else:
        src_paper = paper

    # Estimate solid ink color from the high-contrast core of the glyph strokes.
    src_ink = _sample_core_ink(crop_f, darkness, kept)

    if bg_surface is not None:
        bg_ref = bg_surface
        vec_field = src_ink[None, None, :] - bg_ref
        denom_field = np.sum(vec_field * vec_field, axis=2)
        if float(np.median(denom_field[kept])) < 16.0:
            return None
        proj = np.sum((crop_f - bg_ref) * vec_field, axis=2) / np.maximum(denom_field, 16.0)
    else:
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
    *,
    bg_crop: np.ndarray | None = None,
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
    elif bg_crop is not None and bg_crop.shape == crop.shape:
        bg_f = bg_crop.astype(np.float32)
        paper = np.median(bg_f.reshape(-1, n_ch), axis=0).astype(np.float32)
        darkness = np.max(np.abs(crop.astype(np.float32) - bg_f), axis=2)
        nz = darkness[darkness > 10.0]
        if nz.size < 4:
            return None, None, None, paper
        peak = float(np.percentile(nz, 90))
        if peak < 20.0:
            return None, None, None, paper
        ink_mask = darkness > max(18.0, min(80.0, 0.25 * peak))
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
        # Reject horizontal rules and solid redaction/frame bars.
        if cw >= max(12, int(0.80 * rw)) and (
            ch_h <= max(4, int(0.22 * rh)) or area >= 0.78 * cw * ch_h
        ):
            continue
        if cw >= max(16, int(0.55 * rw)) and cw >= 1.5 * ch_h and area >= 0.65 * cw * ch_h:
            continue
        if ch_h >= rh - 1 and cw <= max(4, int(0.18 * rw)):
            continue
        box = (ux0 + cl, uy0 + ct, ux0 + cl + cw, uy0 + ct + ch_h)
        if rh > 24 and ch_h >= int(0.95 * rh) and cw <= max(6, int(0.25 * rh)):
            frame_boxes.append(box)
            continue
        comp_boxes.append(box)
        glyph_mask |= labels == k

    if not comp_boxes and frame_boxes:
        comp_boxes = frame_boxes

    # Group horizontally overlapping AND vertically adjacent strokes into characters/syllables
    # (e.g. multi-tier Hangul jamo or 'i' dots), without gluing detached speckles or adjacent-line bleed.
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
            comb_w = max(px1, bx1) - min(px0, bx0)
            comb_h = max(py1, by1) - min(py0, by0)
            # Shallow bleed touching the crop edge (e.g. adjacent-line descenders) must not attach,
            # while a real Hangul jamo grazing the bottom of a tight OCR box SHOULD merge into its syllable.
            if b_edge != p_edge:
                edge_h = bh if b_edge else ph
                if edge_h <= max(8, int(round(0.24 * rh))) and vgap >= max(3, int(round(0.08 * rh))):
                    continue
                if comb_h > int(round(1.38 * max(comb_w, 12))):
                    continue
            # Never attach tiny detached scanner specks onto a full glyph (keep thin-stem i/j dots
            # and substantial Hangul jamo components such as ㅎ/ㅊ top ticks).
            tall_w = pw if ph >= bh else bw
            is_cjk_jamo_pair = (
                comb_h <= int(round(1.38 * max(comb_w, 12)))
                and comb_w >= max(8, int(round(0.40 * rh)))
                and min_h_pair >= max(4, int(round(0.09 * rh)))
                and vgap <= max(3, int(round(0.14 * rh)))
            )
            if not is_cjk_jamo_pair:
                if vgap >= 2 and min_h_pair <= max(7, int(round(0.35 * max_h_pair))) and tall_w > 0.45 * max_h_pair:
                    continue
                if vgap > max(2, int(round(0.16 * max_h_pair))):
                    continue
                if comb_h > min(int(round(1.75 * max_h_pair)), int(round(0.85 * rh))):
                    continue
            else:
                if comb_h > min(int(round(2.9 * max_h_pair)), int(round(0.98 * rh))):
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
            ink_color = _sample_core_ink(crop.astype(np.float32), darkness, glyph_mask)

    # Candidate tuples: (height, bottom_y, center_y, top_y, bot_y, width)
    all_cands = [
        (float(b[3] - b[1]), float(b[3]), 0.5 * (b[1] + b[3]), b[1], b[3], float(b[2] - b[0]))
        for b in merged_chars
        if (b[3] - b[1]) >= max(5, int(0.18 * rh))
    ]
    if rh > 24:
        # Only filter tall narrow vertical frame strokes, not full-width cap letters in tight crops.
        non_frame = [c for c in all_cands if c[0] < 0.96 * rh or c[5] > 0.35 * rh]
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
    base_y = float(np.median([c[1] for c in tall]))
    # In mixed-case Latin words (e.g. 'Cross' with 1 cap + 4 x-height letters),
    # do not let lowercase letters dilute cap_h; take the upper baseline-aligned tier.
    upper_tier = [c[0] for c in tall if c[0] >= 0.86 * max_h and abs(c[1] - base_y) <= max(3.0, 0.16 * max_h)]
    if upper_tier and len(tall) >= 3 and float(np.median([c[0] for c in tall])) < 0.88 * max_h:
        cap_h = float(np.median(upper_tier))
    else:
        cap_h = float(np.median([c[0] for c in tall]))
    return base_y, cap_h, ink_color, paper


# ------------------------------------------------------------------ fallback glyph rendering
def _load_pil_font(font_file: str, size_px: int, *, index: int = 0) -> ImageFont.FreeTypeFont:
    """Load a Pillow FreeType face from a font file path or bundled `.ttf.xz` asset."""
    return ImageFont.truetype(fonts._source(font_file), max(1, int(size_px)), index=int(index))


def _apply_morph_weight(alpha: np.ndarray, morph_delta: float, *, bilevel: bool) -> np.ndarray:
    """Apply fractional morphological thickening (>0, up to 2 steps) or thinning (<0) to a glyph matte."""
    if abs(morph_delta) <= 0.02:
        return (alpha >= 0.5).astype(np.float32) if bilevel else alpha
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k2 = np.ones((2, 2), np.uint8)
    if bilevel:
        # Use antialiased grayscale threshold shifting for subtle sub-pixel adjustments
        # ([-0.50, +0.45]) and 2x2 (1 px) erosion/dilation before 3x3 (2 px) so thin
        # 1-bit scans get smooth ~0.3 px stroke granularity instead of ±2 px step cliffs.
        if morph_delta > 0.0:
            if morph_delta <= 0.45:
                thr = max(0.08, 0.50 - 0.90 * float(morph_delta))
                return (alpha >= thr).astype(np.float32)
            elif morph_delta <= 0.95:
                t = (float(morph_delta) - 0.45) / 0.50
                dil = cv2.dilate(alpha, k2)
                out = alpha * (1.0 - t) + dil * t
                return (out >= 0.35).astype(np.float32)
            else:
                steps = min(2.0, float(morph_delta) - 0.45)
                cur = alpha
                while steps > 1.0:
                    cur = cv2.dilate(cur, k3)
                    steps -= 1.0
                dil = cv2.dilate(cur, k3)
                out = cur * (1.0 - steps) + dil * steps
                return (out >= 0.5).astype(np.float32)
        else:
            mag = float(-morph_delta)
            if mag <= 0.55:
                thr = min(0.96, 0.50 + 0.82 * mag)
                out = (alpha >= thr).astype(np.float32)
            elif mag <= 0.95:
                t = (mag - 0.55) / 0.40
                ero2 = cv2.erode(alpha, k2)
                blend = alpha * (1.0 - t) + ero2 * t
                out = (blend >= 0.50 + 0.25 * (1.0 - t)).astype(np.float32)
            else:
                steps = min(2.0, (mag - 0.55) / 0.60)
                cur = alpha
                while steps > 1.0:
                    cur = cv2.erode(cur, k3)
                    steps -= 1.0
                ero = cv2.erode(cur, k3)
                out = ((cur * (1.0 - steps) + ero * steps) >= 0.5).astype(np.float32)
            if not out.any() and (alpha >= 0.5).any():
                return (alpha >= 0.5).astype(np.float32)
            return out
    if morph_delta > 0.0:
        steps = min(2.0, float(morph_delta))
        cur = alpha
        while steps > 1.0:
            cur = cv2.dilate(cur, k3)
            steps -= 1.0
        dil = cv2.dilate(cur, k3)
        out = cur * (1.0 - steps) + dil * steps
    else:
        t = min(0.55, float(-morph_delta))
        ero = cv2.erode(alpha, k3)
        out = alpha * (1.0 - t) + ero * t
        prev_peak = float(alpha.max())
        new_peak = float(out.max())
        if prev_peak >= 0.90 and 0.35 < new_peak < prev_peak * 0.96:
            out = np.clip(out * (prev_peak / new_peak), 0.0, 1.0)
    return out.astype(np.float32)


@dataclass(frozen=True)
class _FaceSignature:
    """Cached normalized Latin typographic signature of one (font_path, face_index)."""

    x_ratio: float           # ink_h('o') / ink_h('H')
    t_ratio: float           # ink_h('t') / ink_h('H')
    digit_ratio: float       # ink_h('42') / ink_h('H')
    sw_ratio: float          # stroke_w('Test') / ink_h('H')
    digit_sw_balance: float  # stroke_w('42') / stroke_w('Test')
    hv_contrast: float       # horizontal-bar / vertical-stem thickness on 'HOE'
    style_lower: str


@lru_cache(maxsize=256)
def _face_signature(font_path: str, face_index: int) -> _FaceSignature | None:
    """Measure normalized typographic proportions of a FreeType face once and cache."""
    try:
        pil_f = _load_pil_font(font_path, 96, index=face_index)
        fam_name, style_name = pil_f.getname()
        style_low = (style_name or "").lower()
        full_low = f"{fam_name or ''} {style_name or ''}".lower()
        if any(
            bad in full_low
            for bad in ("italic", "oblique", "condensed", "narrow", "compressed", "caption", "ultralight", "hairline")
        ):
            return None
        h_cap, _, _, _ = _render_probe_metrics(pil_f, "H")
        if h_cap < 20.0:
            return None
        h_x, _, _, _ = _render_probe_metrics(pil_f, "o")
        h_t, _, _, _ = _render_probe_metrics(pil_f, "t")
        h_dig, _, sw_dig, _ = _render_probe_metrics(pil_f, "42")
        _, _, sw_txt, _ = _render_probe_metrics(pil_f, "Test")
        if min(h_x, h_t, h_dig, sw_dig, sw_txt) <= 1.0:
            return None
        x_ratio = h_x / h_cap
        # Reject .notdef / non-Latin script fonts where 'o' and 'H' draw identical tofu boxes.
        if x_ratio > 0.90 or x_ratio < 0.45:
            return None
        im_hv = Image.new("L", (320, 180), 0)
        ImageDraw.Draw(im_hv).text((16, 130), "HOE", font=pil_f, fill=255, anchor="ls")
        hv = _measure_hv_contrast(np.asarray(im_hv, np.uint8) >= 115)
        return _FaceSignature(
            x_ratio=float(x_ratio),
            t_ratio=float(h_t / h_cap),
            digit_ratio=float(h_dig / h_cap),
            sw_ratio=float(sw_txt / h_cap),
            digit_sw_balance=float(sw_dig / max(sw_txt, 0.5)),
            hv_contrast=float(hv if hv is not None else 0.75),
            style_lower=style_low,
        )
    except Exception:  # noqa: BLE001
        return None


def _candidate_weight_faces(
    primary_path: str,
    fclass: str,
    *,
    has_cjk: bool,
    heavy_wanted: bool,
    thin_wanted: bool = False,
    allow_cross_class: bool = False,
    prefer_hinted_bundled: bool = False,
) -> list[tuple[str, int]]:
    """Return candidate ``(font_path, face_index)`` pairs from active font dirs matching class/weight.

    Strictly respects ``PDF_PATCH_FONT_DIRS`` via ``fonts.font_dirs()`` so bundled-only mode never
    leaks system fonts. Never imports ``fontTools`` directly. Includes bundled ``.ttf.xz`` assets.
    """
    out: list[tuple[str, int]] = []
    seen: set[tuple[str, int]] = set()

    def _add(path: str, idx: int) -> None:
        key = (path, idx)
        if key not in seen:
            seen.add(key)
            out.append(key)

    for p, i in fonts.style_faces(primary_path):
        _add(p, i)

    idx_map = fonts._index(tuple(fonts.font_dirs()))
    cjk_serif = ("nanummyeongjo", "formserifkr", "notoserifkr", "notoserifcjk", "kopubbatang", "hcrbatang")
    cjk_sans = (
        "nanumgothic",
        "formsanskr",
        "pretendard",
        "notosanskr",
        "notosanscjk",
        "applesdgothicneo",
        "malgun",
        "kopubdotum",
        "nanumsquare",
        "nanumbarungothic",
        "wantedsans",
        "spoqahansans",
    )
    lat_serif = (
        "formserifkr",
        "notoserifkr",
        "ptserif",
        "sourceserif",
        "georgia",
        "timesnewroman",
        "times",
        "charter",
        "ebgaramond",
        "spectral",
        "baskerville",
        "palatino",
        "couriernew",
        "courier",
        "americantypewriter",
        "nanummyeongjo",
    )
    lat_sans = (
        "formsanskr",
        "nanumgothic",
        "pretendard",
        "helvetica",
        "helveticaneue",
        "arial",
        "worksans",
        "archivo",
        "geist",
        "ptsans",
        "applesdgothicneo",
        "notosanskr",
        "verdana",
        "tahoma",
    )

    if has_cjk:
        fam_tokens = cjk_serif if fclass == "serif" else cjk_sans
    elif fclass == "serif":
        fam_tokens = lat_serif + (lat_sans[:5] if allow_cross_class else ("formsanskr", "nanumgothic"))
    else:
        fam_tokens = lat_sans + (lat_serif[:5] if allow_cross_class else ("formserifkr", "nanummyeongjo"))

    if thin_wanted:
        weight_tokens = ("thin", "ultralight", "extralight", "light", "regular", "book")
    elif heavy_wanted:
        weight_tokens = ("heavy", "black", "extrabold", "ultrabold", "bold", "semibold", "demibold", "medium")
    else:
        weight_tokens = ("regular", "book", "medium", "roman", "light", "bold", "semibold")

    # Short prefixes that must match the start of the stem (or after 'dd5') to avoid
    # matching unrelated script fonts like 'arialhb' or 'notosansadlam'.
    prefix_strict = {"times", "arial", "courier", "helvetica", "georgia", "charter", "palatino", "baskerville", "verdana", "tahoma"}
    bad_common = ("italic", "oblique", "condensed", "narrow", "pen", "brush", "emoji", "symbol", "arialhb", "timeslt", "rounded")

    # Unhinted bundled FormSansKR/FormSerifKR rely on FreeType's auto-hinter, whose outlines
    # diverge across FreeType builds (e.g. 2.13 in Pyodide vs 2.14 on macOS). When TrueType-hinted
    # bundled Nanum faces are present and deterministic cross-runtime rendering is requested,
    # exclude unhinted Form* from primary weight search (keeping them in FontChain for rare glyphs).
    skip_unhinted_bundled = (
        prefer_hinted_bundled
        and len(idx_map) <= 8
        and any(
            fn.lower() in ("nanumgothic-regular.ttf", "nanummyeongjo-regular.ttf")
            for fn in idx_map
        )
    )

    matched_files: list[tuple[int, int, str]] = []
    for fname, fpath in idx_map.items():
        fn_clean = fname[:-3] if fname.lower().endswith(".xz") else fname
        stem = Path(fn_clean).stem.lower().replace("-", "").replace("_", "").replace(" ", "")
        if skip_unhinted_bundled and stem in ("formsanskr", "formserifkr"):
            continue
        if any(bad in stem for bad in bad_common):
            continue
        fam_rank = -1
        for rank, ft in enumerate(fam_tokens):
            if ft in prefix_strict:
                if stem == ft or stem.startswith(ft) or stem.startswith("dd5" + ft):
                    fam_rank = rank
                    break
            elif ft in stem:
                fam_rank = rank
                break
        if fam_rank < 0:
            continue
        if thin_wanted:
            if any(bad in stem for bad in ("mono", "heavy", "black", "extrabold", "bold")):
                continue
        elif heavy_wanted:
            if any(bad in stem for bad in ("mono", "thin", "ultralight", "extralight", "light")):
                continue
        else:
            if any(bad in stem for bad in ("mono", "heavy", "black", "extrabold", "ultrabold", "thin", "ultralight")):
                continue
        is_bundled_xz = fname.lower().endswith(".xz")
        is_ttc = fn_clean.lower().endswith(".ttc")
        has_wt = any(wt in stem for wt in weight_tokens)
        is_bare_family = any(stem == ft for ft in fam_tokens)
        if is_bundled_xz or is_ttc or has_wt or is_bare_family:
            # Prefer regular/bare family files before light/bold when neither heavy nor thin wanted.
            wt_pri = 0 if (is_bundled_xz or is_bare_family or "regular" in stem or "book" in stem or is_ttc) else 1
            matched_files.append((fam_rank, wt_pri, fpath))

    matched_files.sort(key=lambda it: (it[0], it[1], it[2]))
    max_files = 28 if not has_cjk else 18
    for _, _, fpath in matched_files[:max_files]:
        n_faces = fonts._face_count(fpath)
        low_name = os.path.basename(fpath).lower()
        if "applesdgothicneo" in low_name and n_faces >= 17:
            idxs = (0, 8, 10, 12) if thin_wanted else ((0, 2, 4, 6, 14, 16) if heavy_wanted else (0, 2, 10))
            for fi in idxs:
                if fi < n_faces:
                    _add(fpath, fi)
        elif n_faces > 4:
            # Inspect up to 8 faces of multi-face system .ttc collections, skipping italic/condensed.
            for fi in range(min(n_faces, 8)):
                if not has_cjk:
                    sig = _face_signature(fpath, fi)
                    if sig is None:
                        continue
                _add(fpath, fi)
        else:
            for fi in range(n_faces):
                _add(fpath, fi)
    return out


def _render_probe_metrics(
    pil_font: ImageFont.FreeTypeFont,
    text: str,
    *,
    stroke_width: int = 0,
    morph_delta: float = 0.0,
    bilevel: bool = False,
) -> tuple[float, float, float, float]:
    """Render ``text`` at ``anchor='ls'`` and return ``(ink_h, bot_offset, stroke_w, top_offset)``."""
    size_est = max(12, int(round(getattr(pil_font, "size", 24))))
    adv = max(float(size_est), float(pil_font.getlength(text)))
    pad = max(10, stroke_width * 2 + max(8, size_est // 4))
    w = max(32, int(math.ceil(adv)) + 2 * pad)
    h = max(32, int(round(size_est * 2.2)) + 2 * stroke_width)
    ox = float(pad)
    oy = float(int(round(size_est * 1.45)) + stroke_width)
    im = Image.new("L", (w, h), 0)
    kw: dict[str, Any] = {"font": pil_font, "fill": 255, "anchor": "ls"}
    if stroke_width > 0:
        kw["stroke_width"] = int(stroke_width)
        kw["stroke_fill"] = 255
    ImageDraw.Draw(im).text((ox, oy), text, **kw)
    alpha = np.asarray(im, np.float32) / 255.0
    if abs(morph_delta) > 0.02:
        alpha = _apply_morph_weight(alpha, morph_delta, bilevel=bilevel)
    elif bilevel:
        alpha = (alpha >= 0.5).astype(np.float32)
    ys = np.nonzero((alpha >= 0.45).any(axis=1))[0]
    if ys.size < 2:
        ys = np.nonzero((alpha > 0.15).any(axis=1))[0]
    if ys.size < 2:
        return 0.0, 0.0, 0.0, 0.0
    ink_h = float(ys[-1] - ys[0] + 1)
    bot_off = float(ys[-1] + 1) - oy
    top_off = float(ys[0]) - oy
    sw = _measure_stroke_width(alpha, bilevel=bilevel)
    return ink_h, bot_off, sw, top_off


def _calibrate_pil_font(
    font_file: str,
    target_cap_h_px: float,
    *,
    target_cjk_h_px: float | None = None,
    target_x_h_px: float | None = None,
    sample_text: str = "",
    index: int = 0,
    stroke_width: int = 0,
    bilevel: bool = False,
) -> ImageFont.FreeTypeFont:
    """Pick a Pillow pixel font size matching the measured cap/x/CJK height (including stroke_width)."""
    use_cjk = target_cjk_h_px is not None and any(_is_cjk(c) for c in sample_text)
    has_upper = any(_is_latin_cap(c) for c in sample_text)
    use_x = (
        not use_cjk
        and not has_upper
        and target_x_h_px is not None
        and any(c in _X_HEIGHT_LATIN for c in sample_text)
    )
    if use_cjk:
        probe_chars = ("한", "가")
        target_h = float(target_cjk_h_px)
        divisor = 0.84
    elif use_x:
        probe_chars = ("x", "o")
        target_h = float(target_x_h_px)  # type: ignore[arg-type]
        divisor = 0.54
    else:
        probe_chars = ("0",) if (sample_text and all(not c.isalpha() for c in sample_text)) else ("H", "0")
        target_h = float(target_cap_h_px)
        divisor = 0.72

    # Account for stroke_width expanding vertical height by ~2*stroke_width.
    inner_h = max(4.0, target_h - 2.0 * float(stroke_width))
    size_cur = max(6, int(round(inner_h / divisor)))
    best_f = _load_pil_font(font_file, size_cur, index=index)
    best_err = float("inf")

    for _ in range(3):
        f = _load_pil_font(font_file, size_cur, index=index)
        hs = []
        for pch in probe_chars:
            ph, _, _, _ = _render_probe_metrics(f, pch, stroke_width=stroke_width, bilevel=bilevel)
            if ph > 2.0:
                hs.append(ph)
        if not hs:
            return f
        probe_h = float(np.median(hs))
        err = abs(probe_h - target_h)
        if err < best_err:
            best_err = err
            best_f = f
        if err <= max(0.8, 0.015 * target_h):
            return f
        # Adjust font size proportional to core height minus fixed 2*stroke_width contribution.
        core_cur = max(2.0, probe_h - 2.0 * float(stroke_width))
        core_want = max(2.0, target_h - 2.0 * float(stroke_width))
        next_size = max(5, int(round(size_cur * (core_want / core_cur))))
        if next_size == size_cur:
            step = 1 if probe_h < target_h else -1
            next_size = max(5, size_cur + step)
            if next_size == size_cur:
                break
        size_cur = next_size
    return best_f


def _build_fallback_style(
    fclass: str,
    target_cap_h_px: float,
    target_cjk_h_px: float,
    *,
    target_x_h_px: float | None = None,
    target_stroke_w_px: float | None = None,
    blur_sigma: float = 0.0,
    sample_text: str = "",
    bilevel: bool = False,
    target_x_ratio: float | None = None,
    target_t_ratio: float | None = None,
    target_digit_ratio: float | None = None,
    target_hv_contrast: float | None = None,
    prefer_balanced_digits: bool | None = None,
    prefer_hinted_bundled: bool = False,
) -> _FallbackStyle:
    """Resolve fallback font chain, select closest typeface/weight, and synthesize weight if needed."""
    chain = fonts.resolve("", fclass)
    has_cjk = any(_is_cjk(c) for c in sample_text)
    has_upper = any(_is_latin_cap(c) for c in sample_text)
    has_alpha = any(c.isalpha() and c.isascii() for c in sample_text)
    has_digit = any(c.isdigit() for c in sample_text)
    has_t = "t" in sample_text
    if prefer_balanced_digits is None:
        prefer_balanced_digits = bool(not has_cjk and has_alpha and has_digit)
    use_x = (
        not has_cjk
        and not has_upper
        and target_x_h_px is not None
        and any(c in _X_HEIGHT_LATIN for c in sample_text)
    )
    target_h = target_cjk_h_px if has_cjk else (float(target_x_h_px) if use_x else target_cap_h_px)  # type: ignore[arg-type]

    def _face_covers(path: str, idx: int, chars: str) -> bool:
        try:
            tf = _load_pil_font(path, 24, index=idx)
            for c in chars:
                bb = tf.getbbox(c)
                if bb is None or (bb[2] - bb[0]) <= 0 or (bb[3] - bb[1]) <= 0:
                    return False
            return True
        except OSError:
            return False

    # Pick representative probe text covered by chain.primary so rare Hanja/symbols
    # (e.g. '金', '㎡') never distort primary-face stroke-width measurement.
    primary_chars = [
        c for c in sample_text
        if not c.isspace()
        and (_is_cjk(c) if has_cjk else c.isalnum())
        and _face_covers(chain.primary, 0, c)
    ]
    if primary_chars:
        probe_str = "".join(dict.fromkeys(primary_chars))[:4]
    else:
        probe_str = "한글" if has_cjk else ("xno" if use_x else "HA")

    best_path = chain.primary
    best_idx = 0
    best_pil = _calibrate_pil_font(
        best_path,
        target_cap_h_px,
        target_cjk_h_px=target_cjk_h_px if has_cjk else None,
        target_x_h_px=target_x_h_px if use_x else None,
        sample_text=sample_text,
        index=0,
        stroke_width=0,
        bilevel=bilevel,
    )
    _, _, best_sw, _ = _render_probe_metrics(best_pil, probe_str, stroke_width=0, bilevel=bilevel)

    has_lower_x = (not has_cjk) and has_upper and any(c in _X_HEIGHT_LATIN for c in sample_text)
    measured_x_ratio: float | None = None
    if target_x_ratio is not None and 0.48 <= target_x_ratio <= 0.88:
        measured_x_ratio = float(target_x_ratio)
    elif target_x_h_px is not None and target_x_h_px > 2.0 and target_cap_h_px > 2.0:
        xr_tmp = float(target_x_h_px) / float(target_cap_h_px)
        if 0.48 <= xr_tmp <= 0.88:
            measured_x_ratio = xr_tmp
    want_x_ratio = measured_x_ratio if measured_x_ratio is not None else (0.71 if fclass == "serif" else 0.75)

    sw_scale = max(target_stroke_w_px or 2.0, 2.0)

    def _shape_pen(path: str, idx: int, pil_f: ImageFont.FreeTypeFont | None = None) -> float:
        """Typographic mismatch penalty (x/H, t/H, digit/H, digit weight balance, h/v contrast)."""
        if has_cjk:
            return 0.0
        sig = _face_signature(path, idx)
        if sig is None:
            return sw_scale * 4.0
        pen = 0.0
        # 1. Two-sided x-height / cap-height ratio matching (keeps per-glyph x-height within +-8%).
        if has_lower_x or measured_x_ratio is not None:
            xr = sig.x_ratio
            if pil_f is not None and target_cap_h_px < 45.0:
                ch_cap, _, _, _ = _render_probe_metrics(pil_f, "H", stroke_width=0, bilevel=bilevel)
                ch_x, _, _, _ = _render_probe_metrics(pil_f, "o", stroke_width=0, bilevel=bilevel)
                if ch_cap > 2.0 and ch_x > 2.0:
                    xr = ch_x / ch_cap
            if measured_x_ratio is not None:
                x_diff = abs(xr - want_x_ratio)
                x_dead = max(0.03, 1.1 / max(target_cap_h_px, 12.0))
                pen += max(0.0, x_diff - x_dead) * sw_scale * 14.0
            else:
                # Without measured x-height, strongly penalize extreme low x-height (<0.68) on mixed text.
                pen += max(0.0, want_x_ratio - xr - 0.03) * sw_scale * 8.0
        # 2. 't' ascender ratio matching (e.g. prevents 14% tall/short 't' failures).
        if has_t:
            if target_t_ratio is not None and 0.65 <= target_t_ratio <= 1.10:
                tr = sig.t_ratio
                if pil_f is not None and target_cap_h_px < 45.0:
                    ch_cap, _, _, _ = _render_probe_metrics(pil_f, "H", stroke_width=0, bilevel=bilevel)
                    ch_t, _, _, _ = _render_probe_metrics(pil_f, "t", stroke_width=0, bilevel=bilevel)
                    if ch_cap > 2.0 and ch_t > 2.0:
                        tr = ch_t / ch_cap
                t_dead = max(0.03, 1.1 / max(target_cap_h_px, 12.0))
                pen += max(0.0, abs(tr - target_t_ratio) - t_dead) * sw_scale * 12.0
            elif measured_x_ratio is not None:
                # Expect 't' height correlated with x-height when not measured directly.
                exp_t = float(np.clip(want_x_ratio + 0.18, 0.78, 0.98))
                pen += max(0.0, abs(sig.t_ratio - exp_t) - 0.04) * sw_scale * 5.0
        # 3. Digit height and letter-vs-digit stroke balance (prevents 27% heavier or thinner digits).
        if has_digit:
            want_d = float(target_digit_ratio) if (target_digit_ratio is not None and 0.80 <= target_digit_ratio <= 1.15) else 1.00
            dr = sig.digit_ratio
            if pil_f is not None and target_cap_h_px < 70.0:
                ch_cap, _, _, _ = _render_probe_metrics(pil_f, "H", stroke_width=0, bilevel=bilevel)
                ch_dig, _, _, _ = _render_probe_metrics(pil_f, "42", stroke_width=0, bilevel=bilevel)
                if ch_cap > 2.0 and ch_dig > 2.0:
                    dr = ch_dig / ch_cap
            # Allow 1-px raster quantization at small sizes (never switch fonts over 37px vs 36px).
            d_dead = max(0.03, 1.1 / max(target_cap_h_px, 12.0))
            pen += max(0.0, abs(dr - want_d) - d_dead) * sw_scale * 14.0
        if prefer_balanced_digits:
            dbal = sig.digit_sw_balance
            if pil_f is not None:
                _, _, sw_t_loc, _ = _render_probe_metrics(pil_f, "Test", stroke_width=0, bilevel=bilevel)
                _, _, sw_d_loc, _ = _render_probe_metrics(pil_f, "42", stroke_width=0, bilevel=bilevel)
                if sw_t_loc > 0.5 and sw_d_loc > 0.5:
                    dbal = sw_d_loc / sw_t_loc
            # Only penalize digit-vs-letter stroke imbalance beyond ±12% (e.g. +27% serif digits),
            # never switching a matched regular sans face (~0.88) to an overly heavy face.
            pen += max(0.0, abs(dbal - 1.0) - 0.12) * sw_scale * 11.0
        # 4. Horizontal/vertical stroke contrast (keeps uniform-weight sans/typewriter faces off
        #    high-contrast serifs so vertical_stem_ratio stays inside [0.80, 1.25]).
        if target_hv_contrast is not None:
            if not (target_hv_contrast >= 0.72 and sig.hv_contrast >= 0.72):
                if target_hv_contrast >= 0.72 and sig.hv_contrast < 0.62:
                    pen += max(0.0, abs(sig.hv_contrast - target_hv_contrast) - 0.10) * sw_scale * 7.5
                else:
                    pen += max(0.0, abs(sig.hv_contrast - target_hv_contrast) - 0.16) * sw_scale * 3.5
        elif fclass == "sans" and sig.hv_contrast < 0.60:
            pen += (0.60 - sig.hv_contrast) * sw_scale * 7.5
        return pen

    stroke_ratio_target = (target_stroke_w_px / max(target_h, 1.0)) if target_stroke_w_px else 0.0
    # On tiny <=14 px 1-bit scans (72 dpi), stroke junctions inflate distanceTransform diameter;
    # avoid switching to Black/Heavy display weights unless the stroke ratio is genuinely extreme.
    heavy_wanted = stroke_ratio_target >= (0.28 if (bilevel and target_h <= 14.0) else 0.115)
    thin_wanted = bool(bilevel and target_stroke_w_px and best_sw > target_stroke_w_px * 1.12)
    sw_switch_tol = 0.10 if (heavy_wanted or thin_wanted) else 0.18
    primary_shape_pen = _shape_pen(best_path, best_idx, best_pil)
    need_search = (
        (
            target_stroke_w_px is not None
            and target_stroke_w_px >= 0.8
            and (
                best_sw <= 0.0
                or abs(best_sw - target_stroke_w_px) / target_stroke_w_px > sw_switch_tol
            )
        )
        or (not has_cjk and primary_shape_pen > 0.35)
    )
    if need_search:
        # 1. Choose the closest installed/bundled face in shape and weight before synthesizing weight.
        sw_err_0 = abs(best_sw - target_stroke_w_px) if (target_stroke_w_px and best_sw > 0.0) else 0.0
        base_err = sw_err_0 + primary_shape_pen
        best_score = base_err * (0.93 if (not heavy_wanted and primary_shape_pen <= 0.25) else 1.0)

        allow_cross = bool(
            not has_cjk
            and (
                (target_hv_contrast is not None and 0.55 <= target_hv_contrast <= 0.85)
                or measured_x_ratio is not None
                or target_t_ratio is not None
                or prefer_balanced_digits
            )
        )
        cands = _candidate_weight_faces(
            chain.primary, fclass, has_cjk=has_cjk,
            heavy_wanted=heavy_wanted, thin_wanted=thin_wanted,
            allow_cross_class=allow_cross,
            prefer_hinted_bundled=prefer_hinted_bundled,
        )
        # Fast pre-rank Latin candidates via cached _face_signature so we only calibrate top ~10 faces.
        if not has_cjk and len(cands) > 10:
            ranked_cands: list[tuple[float, str, int]] = []
            for cp, ci in cands:
                if cp == chain.primary and ci == 0:
                    continue
                sig = _face_signature(cp, ci)
                if sig is None:
                    continue
                est_sw_err = abs(sig.sw_ratio - stroke_ratio_target) * max(target_h, 12.0) if stroke_ratio_target > 0.0 else 0.0
                est_pen = _shape_pen(cp, ci, None)
                ranked_cands.append((est_sw_err + est_pen, cp, ci))
            ranked_cands.sort(key=lambda it: it[0])
            cands_to_eval = [(cp, ci) for _, cp, ci in ranked_cands[:10]]
        else:
            cands_to_eval = [(cp, ci) for cp, ci in cands if not (cp == chain.primary and ci == 0)]

        for cand_path, cand_idx in cands_to_eval:
            if not _face_covers(cand_path, cand_idx, probe_str):
                continue
            try:
                cand_pil = _calibrate_pil_font(
                    cand_path,
                    target_cap_h_px,
                    target_cjk_h_px=target_cjk_h_px if has_cjk else None,
                    target_x_h_px=target_x_h_px if use_x else None,
                    sample_text=sample_text,
                    index=cand_idx,
                    stroke_width=0,
                    bilevel=bilevel,
                )
            except OSError:
                continue
            _, _, cand_sw, _ = _render_probe_metrics(cand_pil, probe_str, stroke_width=0, bilevel=bilevel)
            if cand_sw <= 0.0:
                continue
            if target_stroke_w_px is not None and target_stroke_w_px >= 0.8:
                # Prefer faces <= target weight (+8% tolerance) so any residual delta is crisp thickening;
                # strongly discourage switching to an oversized non-bilevel face (> +12%) since continuous
                # thickening is cleaner than morphological erosion.
                if bilevel:
                    penalty = 1.0 if cand_sw <= target_stroke_w_px * 1.08 else 1.25
                elif cand_sw <= target_stroke_w_px * 1.08:
                    penalty = 1.0
                elif cand_sw <= target_stroke_w_px * 1.14:
                    penalty = 1.65
                else:
                    penalty = 2.60
                sw_score = abs(cand_sw - target_stroke_w_px) * penalty
            else:
                sw_score = 0.0
            score = sw_score + _shape_pen(cand_path, cand_idx, cand_pil)
            if score < best_score:
                best_score = score
                best_path = cand_path
                best_idx = cand_idx
                best_pil = cand_pil
                best_sw = cand_sw

    # 2. Synthesize stroke weight when the closest installed/bundled face differs by > 6%.
    chosen_sw_int = 0
    chosen_morph = 0.0
    if target_stroke_w_px is not None and target_stroke_w_px >= 0.8 and best_sw > 0.0:
        rel_err = abs(best_sw - target_stroke_w_px) / target_stroke_w_px
        if rel_err > (0.10 if bilevel else 0.06):
            if best_sw < target_stroke_w_px:
                # Cap FreeType stroke_width so Hangul internal counters stay open while ultra-heavy
                # Korean headlines (stroke/h >= 0.15) and Latin display faces reach full weight.
                if has_cjk:
                    sw_cap_frac = 0.12 if stroke_ratio_target >= 0.15 else 0.10
                else:
                    sw_cap_frac = 0.18 if stroke_ratio_target >= 0.17 else 0.13
                max_sw = max(0, int(round(sw_cap_frac * target_h)))
                est = max(0, int(round((target_stroke_w_px - best_sw) / 1.9)))
                cand_sws: list[int] = [0]
                if max_sw >= 1:
                    lo_s = max(1, min(max_sw, est - 2))
                    hi_s = min(max_sw, max(1, est + 2))
                    cand_sws.extend(range(lo_s, hi_s + 1))
                    if est > 6:
                        # Coarse brackets when target is huge (display 60pt+).
                        for mult in (0.75, 1.25):
                            m_s = int(round(est * mult))
                            if 1 <= m_s <= max_sw and m_s not in cand_sws:
                                cand_sws.append(m_s)
                best_int_err = abs(best_sw - target_stroke_w_px)
                cur_sw = best_sw
                for sw_k in sorted(set(cand_sws)):
                    if sw_k == 0:
                        continue
                    pil_k = _calibrate_pil_font(
                        best_path,
                        target_cap_h_px,
                        target_cjk_h_px=target_cjk_h_px if has_cjk else None,
                        target_x_h_px=target_x_h_px if use_x else None,
                        sample_text=sample_text,
                        index=best_idx,
                        stroke_width=sw_k,
                        bilevel=bilevel,
                    )
                    _, _, sw_m, _ = _render_probe_metrics(pil_k, probe_str, stroke_width=sw_k, bilevel=bilevel)
                    err_k = abs(sw_m - target_stroke_w_px)
                    if err_k < best_int_err:
                        best_int_err = err_k
                        chosen_sw_int = sw_k
                        best_pil = pil_k
                        cur_sw = sw_m
                # Fine-tune fractional sub-pixel stroke weight with 6-step binary search (including bilevel,
                # where morphing continuous FreeType alpha before thresholding gives smooth sub-pixel steps).
                if abs(cur_sw - target_stroke_w_px) > 0.05 * target_stroke_w_px:
                    spread = cur_sw < target_stroke_w_px
                    hi_cap = 1.80 if (spread and cur_sw < 0.88 * target_stroke_w_px) else (0.95 if spread else 0.55)
                    if spread and has_cjk and not bilevel and target_h <= 17.0:
                        hi_cap = min(hi_cap, 0.12)
                    lo_m, hi_m = 0.0, hi_cap
                    best_m_err = abs(cur_sw - target_stroke_w_px)
                    for _ in range(7):
                        mid = 0.5 * (lo_m + hi_m)
                        md = mid if spread else -mid
                        _, _, sw_m, _ = _render_probe_metrics(
                            best_pil, probe_str, stroke_width=chosen_sw_int, morph_delta=md, bilevel=bilevel,
                        )
                        err_m = abs(sw_m - target_stroke_w_px)
                        if err_m < best_m_err:
                            best_m_err = err_m
                            chosen_morph = md
                        if (sw_m < target_stroke_w_px) == spread:
                            lo_m = mid
                        else:
                            hi_m = mid
            elif best_sw > target_stroke_w_px * (1.15 if bilevel else 1.08):
                # Target strokes are noticeably thinner than the lightest face -> gentle erosion.
                lo_m, hi_m = 0.0, (0.85 if bilevel else 0.55)
                best_m_err = abs(best_sw - target_stroke_w_px)
                for _ in range(7):
                    mid = 0.5 * (lo_m + hi_m)
                    _, _, sw_m, _ = _render_probe_metrics(
                        best_pil, probe_str, stroke_width=0, morph_delta=-mid, bilevel=bilevel,
                    )
                    err_m = abs(sw_m - target_stroke_w_px)
                    if err_m < best_m_err:
                        best_m_err = err_m
                        chosen_morph = -mid
                    if sw_m > target_stroke_w_px:
                        lo_m = mid
                    else:
                        hi_m = mid
        # Re-verify rendered height after morphological thickening/thinning so tall strokes stay within +-3%.
        if abs(chosen_morph) > 0.10:
            probe_h_ch = "한" if has_cjk else ("x" if use_x else "H")
            ph_after, _, _, _ = _render_probe_metrics(
                best_pil, probe_h_ch, stroke_width=chosen_sw_int, morph_delta=chosen_morph, bilevel=bilevel,
            )
            if ph_after > 3.0 and abs(ph_after - target_h) > max(1.0, 0.04 * target_h):
                cur_sz = int(getattr(best_pil, "size", 16))
                adj_sz = max(5, int(round(cur_sz * (target_h / ph_after))))
                if adj_sz != cur_sz:
                    cand_adj = _load_pil_font(best_path, adj_sz, index=best_idx)
                    ph_adj, _, _, _ = _render_probe_metrics(
                        cand_adj, probe_h_ch, stroke_width=chosen_sw_int, morph_delta=chosen_morph, bilevel=bilevel,
                    )
                    if abs(ph_adj - target_h) < abs(ph_after - target_h):
                        best_pil = cand_adj

    # Measure exact baseline bottom offsets for CJK and Latin cap with the chosen style.
    _, cjk_bot, _, _ = _render_probe_metrics(
        best_pil, "한", stroke_width=chosen_sw_int, morph_delta=chosen_morph, bilevel=bilevel,
    )
    _, lat_bot, _, _ = _render_probe_metrics(
        best_pil, "H", stroke_width=chosen_sw_int, morph_delta=chosen_morph, bilevel=bilevel,
    )

    # Ensure chain.primary matches best_path when index == 0, or keep chain for multi-script fallback runs.
    if best_path != chain.primary:
        chain = fonts.FontChain(tuple(dict.fromkeys((best_path, *chain.paths))), chain.exact)
    primary_size = float(getattr(best_pil, "size", max(8, int(round(target_cap_h_px / 0.72)))))
    return _FallbackStyle(
        chain=chain,
        primary_path=best_path,
        primary_index=best_idx,
        primary_pil=best_pil,
        primary_size=primary_size,
        stroke_width=chosen_sw_int,
        morph_delta=chosen_morph,
        blur_sigma=blur_sigma,
        cjk_bot_offset=cjk_bot if cjk_bot != 0.0 or chosen_sw_int > 0 else 0.0,
        latin_bot_offset=lat_bot,
    )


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
    stroke_width: int = 0,
    morph_delta: float = 0.0,
    blur_sigma: float | None = None,
    cjk_bot_offset: float | None = None,
    latin_bot_offset: float | None = None,
    cjk_baseline_drop_px: float | None = None,
    target_h_px: float | None = None,
    target_drop_px: float | None = None,
    target_stroke_w_px: float | None = None,
    font_path: str | None = None,
    font_index: int = 0,
    class_font_cache: dict[tuple[str, int, str, int], tuple[ImageFont.FreeTypeFont, float]] | None = None,
) -> _GlyphPlan:
    """Render one missing character using a matched installed/OFL font, per-class calibration, and scan blur."""

    def _rasterize_raw(
        f_use: ImageFont.FreeTypeFont, sw_use: int, md_use: float,
    ) -> tuple[np.ndarray, float, float]:
        adv_u = float(f_use.getlength(ch))
        sz_u = max(16, int(round(getattr(f_use, "size", 24))))
        pad_u = max(12, sw_use * 2 + max(12, sz_u // 2))
        w_u = max(32, int(math.ceil(adv_u)) + 2 * pad_u)
        h_u = max(32, int(round(sz_u * 2.4)) + 2 * sw_use + 16)
        ox_u = float(pad_u)
        oy_u = float(int(round(sz_u * 1.55)) + sw_use + 8)
        im_u = Image.new("L", (w_u, h_u), 0)
        kw_u: dict[str, Any] = {"font": f_use, "fill": 255, "anchor": "ls"}
        if sw_use > 0:
            kw_u["stroke_width"] = int(sw_use)
            kw_u["stroke_fill"] = 255
        ImageDraw.Draw(im_u).text((ox_u, oy_u), ch, **kw_u)
        a_u = np.asarray(im_u, np.float32) / 255.0
        if abs(md_use) > 0.02:
            a_u = _apply_morph_weight(a_u, md_use, bilevel=bilevel)
        return a_u, oy_u, adv_u

    use_font = pil_font
    use_md = float(morph_delta)
    alpha_cont, oy, adv_nat = _rasterize_raw(use_font, stroke_width, use_md)

    def _half_ink_span(a_arr: np.ndarray) -> tuple[int, int] | None:
        ys_h = np.nonzero(a_arr >= 0.5)[0]
        if ys_h.size == 0:
            ys_h = np.nonzero(a_arr >= 0.30)[0]
        if ys_h.size == 0:
            return None
        return int(ys_h[0]), int(ys_h[-1]) + 1

    # Per-glyph-class height calibration (Latin/digits): match measured class height within +-2.5%
    # without altering stroke weight, handling x-height, ascender, descender, and 't' mismatches.
    calibrated_height = False
    span0 = _half_ink_span(alpha_cont)
    if (
        target_h_px is not None
        and target_h_px >= 6.0
        and span0 is not None
        and not _is_cjk(ch)
        and ch.isalnum()
    ):
        # Round x-height letters ('o','c','e','s') naturally overshoot flat letters by ~2.5%
        # (slightly more on large 'o' glyphs); preserve overshoot without pushing 'e' past +8%.
        if ch == "o" and _glyph_height_class(ch) == "x" and target_h_px >= 25.0:
            eff_target_h = target_h_px * 1.032
        elif ch in "oces" and _glyph_height_class(ch) == "x" and target_h_px >= 25.0:
            eff_target_h = target_h_px * 1.022
        else:
            eff_target_h = target_h_px
        got_h = float(span0[1] - span0[0])
        h_tol = 0.016 if eff_target_h >= 25.0 else max(0.025, 0.65 / eff_target_h)
        if got_h >= 4.0 and abs(got_h - eff_target_h) / eff_target_h > h_tol:
            base_sz = max(6, int(round(getattr(pil_font, "size", 24))))
            # Account for constant 2*stroke_width vertical addition when estimating new point size.
            core_got = max(2.0, got_h - 2.0 * float(stroke_width))
            core_want = max(2.0, eff_target_h - 2.0 * float(stroke_width))
            adj_sz = int(round(base_sz * (core_want / core_got)))
            adj_sz = max(max(5, int(round(base_sz * 0.65))), min(int(round(base_sz * 1.45)), adj_sz))
            if font_path is not None and adj_sz != base_sz:
                gcls = _glyph_height_class(ch)
                ckey = (font_path, font_index, gcls, int(round(eff_target_h * 2.0)))
                cached_cf = class_font_cache.get(ckey) if class_font_cache is not None else None
                if cached_cf is not None:
                    use_font, use_md = cached_cf
                else:
                    use_font = _load_pil_font(font_path, adj_sz, index=font_index)
                    use_md = float(morph_delta)
                    # If size changed significantly (>8%), keep stroke weight aligned to target_stroke_w_px.
                    if target_stroke_w_px is not None and target_stroke_w_px >= 1.0 and abs(adj_sz - base_sz) / float(base_sz) > 0.08:
                        probe_c = "o" if gcls == "x" else ("d" if gcls == "asc" else ("p" if gcls == "desc" else ch))
                        _, _, sw_c, _ = _render_probe_metrics(
                            use_font, probe_c, stroke_width=stroke_width, morph_delta=use_md, bilevel=bilevel,
                        )
                        if sw_c >= 0.6 and abs(sw_c - target_stroke_w_px) / target_stroke_w_px > 0.10:
                            lo_c = max(-0.85, use_md - 0.75)
                            hi_c = min(1.80, use_md + 0.90)
                            best_md_c = use_md
                            best_err_c = abs(sw_c - target_stroke_w_px)
                            for _ in range(5):
                                mid_c = 0.5 * (lo_c + hi_c)
                                _, _, sw_try, _ = _render_probe_metrics(
                                    use_font, probe_c, stroke_width=stroke_width, morph_delta=mid_c, bilevel=bilevel,
                                )
                                err_try = abs(sw_try - target_stroke_w_px)
                                if err_try < best_err_c:
                                    best_err_c = err_try
                                    best_md_c = mid_c
                                if sw_try < target_stroke_w_px:
                                    lo_c = mid_c
                                else:
                                    hi_c = mid_c
                            use_md = best_md_c
                    if class_font_cache is not None:
                        class_font_cache[ckey] = (use_font, use_md)
                alpha_cont, oy, adv_nat = _rasterize_raw(use_font, stroke_width, use_md)
                span0 = _half_ink_span(alpha_cont)
                calibrated_height = True

            # Fine-tune residual height error from integer font-size quantization or font metrics
            # by cleanly scaling the continuous pre-threshold alpha matte.
            if span0 is not None:
                got_h2 = float(span0[1] - span0[0])
                if got_h2 >= 4.0 and abs(got_h2 - eff_target_h) / eff_target_h > h_tol:
                    sy_adj = float(np.clip(eff_target_h / got_h2, 0.72, 1.38))
                    sx_adj = float(np.clip(math.sqrt(sy_adj), 0.85, 1.18))
                    ays_c, axs_c = np.nonzero(alpha_cont > 0.01)
                    if ays_c.size:
                        cy0, cy1 = int(ays_c.min()), int(ays_c.max()) + 1
                        cx0, cx1 = int(axs_c.min()), int(axs_c.max()) + 1
                        crop_c = alpha_cont[cy0:cy1, cx0:cx1]
                        nw_c = max(2, int(round(crop_c.shape[1] * sx_adj)))
                        nh_c = max(4, int(round(crop_c.shape[0] * sy_adj)))
                        interp_c = cv2.INTER_AREA if sy_adj < 1.0 else cv2.INTER_LINEAR
                        pre_pk = float(crop_c.max())
                        resized_c = cv2.resize(crop_c, (nw_c, nh_c), interpolation=interp_c).astype(np.float32)
                        post_pk = float(resized_c.max())
                        if pre_pk >= 0.92 and 0.35 < post_pk < pre_pk * 0.97:
                            resized_c = np.clip(resized_c * (pre_pk / post_pk), 0.0, 1.0)
                        pad_r = 6
                        canvas = np.zeros((nh_c + 2 * pad_r, nw_c + 2 * pad_r), dtype=np.float32)
                        canvas[pad_r:pad_r + nh_c, pad_r:pad_r + nw_c] = resized_c
                        # Map oy proportionally into resized coordinates.
                        oy = pad_r + (oy - float(cy0)) * (float(nh_c) / float(max(1, cy1 - cy0)))
                        adv_nat = adv_nat * sx_adj
                        alpha_cont = canvas
                        calibrated_height = True

    alpha = alpha_cont
    if bilevel:
        alpha = (alpha >= 0.5).astype(np.float32)
    else:
        sigma = (
            float(blur_sigma)
            if blur_sigma is not None
            else (0.45 * math.sqrt(sx * sy) / (300.0 / 72.0))
        )
        if sigma > 0.18:
            pre_peak = float(alpha.max())
            alpha = cv2.GaussianBlur(alpha, (0, 0), sigma)
            alpha = np.clip(alpha, 0.0, 1.0)
            post_peak = float(alpha.max())
            # Never let blur dim thin strokes into grey on dark backgrounds.
            if pre_peak >= 0.92 and 0.25 < post_peak < pre_peak * 0.96:
                alpha = np.clip(alpha * (pre_peak / post_peak), 0.0, 1.0)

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

    # Align baseline accurately even when stroke_width shifts ink downward, per-class size changes,
    # or Hangul / descender drop differs from the chosen fallback face.
    sub_span = _half_ink_span(sub)
    if _is_cjk(ch) and cjk_bot_offset is not None and cjk_baseline_drop_px is not None:
        dy_top = float(sy0) - (oy + cjk_bot_offset) + cjk_baseline_drop_px
    elif target_drop_px is not None and sub_span is not None and not _is_cjk(ch) and ch.isalnum():
        core_bot_local = float(sub_span[1])
        if ch in _DESCENDER_LATIN:
            dy_top = float(target_drop_px) - core_bot_local
        else:
            # Allow tiny natural optical overshoot (<= 1 px / 2.5%) for round bottoms so flat and round
            # glyphs stay optically balanced while keeping baseline_offset tightly near 0.
            round_ov = min(1.0, 0.025 * float(target_h_px or sub_span[1])) if ch in _ROUND_LATIN else 0.0
            dy_top = float(target_drop_px) + round_ov - core_bot_local
    elif calibrated_height and sub_span is not None and not _is_cjk(ch) and ch not in _DESCENDER_LATIN and ch not in _PUNCT_CHARS:
        round_ov = min(1.0, 0.025 * float(target_h_px or sub_span[1])) if ch in _ROUND_LATIN else 0.0
        dy_top = round_ov - float(sub_span[1])
    elif latin_bot_offset is not None:
        dy_top = float(sy0) - (oy + latin_bot_offset)
    else:
        dy_top = float(sy0) - oy

    adv = adv_nat + (1.2 * float(stroke_width) if stroke_width > 0 else 0.0)
    if ch.isdigit() and digit_adv_px is not None and digit_adv_px >= c_w + 1:
        adv = digit_adv_px
    return _GlyphPlan(
        char=ch, source="rendered", alpha=sub, core_left=c_left, core_w=c_w,
        dy_top=dy_top, advance_px=max(float(c_w) + 1.0, adv),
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
    elif not cmyk and float(dst_paper.min()) >= 160.0 and bool(np.all(ink <= dst_paper - 20.0)):
        # Dark ink on bright paper: never lighten darker underlying table rules.
        sub[...] = np.minimum(sub, lerp)
    else:
        sub[...] = lerp


def _mrc_paper_rgb(page, foreground, clip, scale=1.):
    """Sample the opaque backing image for optical contrast and obstacle probes."""
    doc = page.parent
    box = clip * page.derotation_matrix
    behind = [p for p in placements(page) if p.seq < foreground.seq and p.bbox.intersects(box)]
    if behind:
        paper = behind[-1]
        # Complex artwork needs the PDF compositor. For the usual raster
        # stack, the same decoded backing plane also supplies the eraser.
        if (paper.xref and paper.axis_aligned and paper.bbox.contains(box)
                and _mrc_mask_info(doc, paper.xref)[0] is None
                and not any(kind not in ("fill-image", "ignore-text") and box.intersects(bounds)
                            for kind, bounds, *_ in page.get_bboxlog())):
            raw = _source_pixels(doc, paper.xref)
            if raw.shape[2] in (1, 3):
                grid = (clip * scale).irect
                to_raw = displayed_to_pixel_matrix(page, paper)
                x = (np.arange(grid.x0, grid.x1)[None, :] + .5) / scale
                y = (np.arange(grid.y0, grid.y1)[:, None] + .5) / scale
                col = np.floor(to_raw.a*x + to_raw.c*y + to_raw.e).astype(np.intp)
                row = np.floor(to_raw.b*x + to_raw.d*y + to_raw.f).astype(np.intp)
                tile = raw[row.clip(0, raw.shape[0]-1), col.clip(0, raw.shape[1]-1)]
                return np.broadcast_to(tile, (*tile.shape[:2], 3))
    pix = page.get_pixmap(clip=clip, matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csRGB)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)


def _sample_mrc_foreground_ink(
    doc: pymupdf.Document,
    page: pymupdf.Page,
    parent_xref: int,
    top_p: Placement,
    target_p: Placement,
    target_uimg: _UprightImage,
    ux0: int,
    uy0: int,
    ux1: int,
    uy1: int,
) -> np.ndarray | None:
    """Sample true dark/chromatic ink colour from an MRC foreground layer under original mask strokes."""
    fg_full = _source_pixels(doc, parent_xref)
    n_ch = fg_full.shape[2]
    # Sample from the upright mask crop (0 = ink, 255 = transparent) inside (ux0, uy0, ux1, uy1).
    m_crop = target_uimg.crop_upright(ux0, uy0, ux1, uy1)
    if m_crop.size == 0:
        return None
    ink_u = m_crop[..., 0] < 128
    if not ink_u.any():
        return None
    # Prefer stroke interiors so low-res foreground blur at glyph edges does not wash out colour.
    eroded = cv2.erode(ink_u.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    core_u = eroded if int(eroded.sum()) >= 8 else ink_u
    ys_u, xs_u = np.nonzero(core_u)
    # Map upright mask coordinates -> raw mask coordinates -> foreground coordinates.
    m_u2m = ~target_uimg.m_d2u * target_uimg.m_d2i
    m_m2fg = pixel_to_pixel_matrix(target_p, top_p)
    m_u2fg = m_u2m * m_m2fg
    fx = (xs_u + ux0 + 0.5) * m_u2fg.a + (ys_u + uy0 + 0.5) * m_u2fg.c + m_u2fg.e
    fy = (xs_u + ux0 + 0.5) * m_u2fg.b + (ys_u + uy0 + 0.5) * m_u2fg.d + m_u2fg.f
    fh, fw = fg_full.shape[:2]
    ix = np.clip(np.floor(fx).astype(np.int32), 0, fw - 1)
    iy = np.clip(np.floor(fy).astype(np.int32), 0, fh - 1)
    samples = fg_full[iy, ix].astype(np.float32)
    if samples.shape[0] == 0:
        return None
    # Compare against local rendered page background to pick the highest-contrast core samples
    # (matching fidelity.py's >= 0.94*peak core colour without grey edge contamination).
    disp_r = target_uimg.upright_to_disp_rect(ux0, uy0, ux1, uy1) & page.rect
    bg_rgb: np.ndarray | None = None
    if not disp_r.is_empty:
        clip = (disp_r + (-2.0, -2.0, 2.0, 2.0)) & page.rect
        arr = _mrc_paper_rgb(page, top_p, clip)
        if min(arr.shape[:2]) >= 2:
            rim = np.concatenate((arr[0], arr[-1], arr[:, 0], arr[:, -1]))
            bg_rgb = np.median(rim, axis=0).astype(np.float32)
    if bg_rgb is not None and n_ch == 3:
        contrast = np.max(np.abs(samples - bg_rgb[None, :]), axis=1)
        p95 = float(np.percentile(contrast, 95)) if contrast.size >= 8 else float(contrast.max())
        strong = contrast >= max(10.0, 0.90 * p95)
        if int(strong.sum()) >= 3:
            return np.median(samples[strong], axis=0).astype(np.float32)
        p75 = float(np.percentile(contrast, 75)) if contrast.size >= 4 else 0.0
        strong2 = contrast >= max(10.0, p75)
        if int(strong2.sum()) >= 2:
            return np.median(samples[strong2], axis=0).astype(np.float32)
    return np.median(samples, axis=0).astype(np.float32)


def _contrast_mrc_foreground(
    doc,
    page,
    parent_xref,
    placement,
    rect,
    dirty_images,
    *,
    target_ink: np.ndarray | None = None,
    paint_mask_raw: np.ndarray | None = None,
    mask_placement: Placement | None = None,
):
    """Paint the sampled ink colour into the MRC foreground layer under replacement strokes."""
    foreground = (
        dirty_images[parent_xref][0]
        if parent_xref in dirty_images
        else _source_pixels(doc, parent_xref, writable=True)
    )
    channels = foreground.shape[2]
    color = (np.rint(target_ink).clip(0, 255).astype(np.uint8)
             if target_ink is not None and target_ink.size == channels else None)
    if color is not None and paint_mask_raw is not None and mask_placement is not None:
        # The painted mask is already on the native grid. A second inward
        # rectangle would keep the old pigment on the first and last rows.
        ys, xs = np.nonzero(paint_mask_raw)
        m = pixel_to_pixel_matrix(mask_placement, placement)
        fx = np.floor(m.a*(xs+.5) + m.c*(ys+.5) + m.e).astype(np.intp)
        fy = np.floor(m.b*(xs+.5) + m.d*(ys+.5) + m.f).astype(np.intp)
        h, w = foreground.shape[:2]
        inside = (fx >= 0) & (fx < w) & (fy >= 0) & (fy < h)
        if inside.any():
            foreground[fy[inside], fx[inside]] = color
            dirty_images[parent_xref] = (foreground, False)
        return
    pr = overlay.inward_pixels(placement, rect)
    if pr.is_empty():
        return
    crop = foreground[pr.y0:pr.y1, pr.x0:pr.x1]
    quad = overlay.inward_mask(placement, rect, pr)
    if color is not None:
        np.copyto(crop, color, where=True if quad is None else quad[..., None])
        dirty_images[parent_xref] = (foreground, False)
        return

    clip = rect_to_displayed(page, rect) & page.rect
    pix = page.get_pixmap(clip=clip, colorspace=pymupdf.csGRAY)
    if not pix.width or not pix.height:
        return
    paper = np.median(np.frombuffer(pix.samples_mv, np.uint8))
    ink = 255. - crop[..., 3] if channels == 4 else crop.mean(axis=2)
    if abs(np.median(ink) - paper) >= 72:
        return
    level = 235 if paper < 128 else 30
    color = [0, 0, 0, 255 - level] if channels == 4 else [level] * channels
    np.copyto(crop, np.array(color, np.uint8), where=True if quad is None else quad[..., None])
    dirty_images[parent_xref] = (foreground, False)


def _interpolate_scan_paper(tile: np.ndarray, mask: np.ndarray, paper: np.ndarray) -> np.ndarray:
    """Interpolate smooth paper across masked ink from the surrounding rows."""
    # Median strip samples are stable in the presence of compression flecks.
    # Use integer weights so host and WASM reconstruct identical gradients.
    result = tile.copy()
    height, width = mask.shape
    for x in np.flatnonzero(mask.any(axis=0)):
        columns = slice(max(0, x-3), min(width, x+4))
        for start, end in np.flatnonzero(np.diff(np.pad(mask[:, x], 1))).reshape(-1, 2):
            upper = np.s_[max(0, start-5):start, columns]
            lower = np.s_[end:min(height, end+5), columns]
            above = tile[upper][~mask[upper]]
            below = tile[lower][~mask[lower]]
            top = np.rint(np.median(above, axis=0) if len(above) else paper).astype(np.int32)
            bottom = np.rint(np.median(below, axis=0) if len(below) else paper).astype(np.int32)
            steps = end-start+1
            weight = np.arange(1, steps)[:, None]
            result[start:end, x] = (top*(steps-weight) + bottom*weight + steps//2) // steps
    return result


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
    """Clear colored bleed and dark ghost shadows in MRC background layers under erased mask strokes."""
    for bg in bgs:
        # On low-res MRC backgrounds (often 3x coarser than the 1-bit mask), inward_pixels can
        # drop a boundary background pixel row/column that lies directly under cleared mask strokes.
        # Cover the full pixel_rect_for when cleared strokes are present; shadow_mask still restricts
        # writes strictly to dark ghost shadows directly beneath erased strokes.
        bpr = bg.pixel_rect_for(rect) if cleared.any() else overlay.inward_pixels(bg, rect)
        if bpr.is_empty():
            continue
        if bg.xref in dirty_images:
            bg_full = dirty_images[bg.xref][0]
        else:
            bg_full = _source_pixels(doc, bg.xref, writable=True)
        bg_orig_sub = bg_full[bpr.y0:bpr.y1, bpr.x0:bpr.x1].copy()
        bg_quad = overlay.inward_mask(bg, rect, bpr)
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
            if not proj.any():
                continue
            # Dilate slightly to cover low-res MRC ghost/halo blur around erased strokes,
            # while staying strictly inside `bpr` (and `bg_quad` if oblique).
            pad_r = max(3, min(6, ratio + 2))
            footprint = cv2.dilate(
                proj.astype(np.uint8),
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad_r + 1, 2 * pad_r + 1)),
            ) > 0
            if bg_quad is not None:
                footprint &= bg_quad
            # Keep background writes strictly to bg pixels whose centers lie inside `rect`
            # so coarser MRC backdrops never modify a pixel outside the permitted layout region.
            if bg.axis_aligned and bpr.width > 0 and bpr.height > 0:
                xs_c = (np.arange(bpr.x0, bpr.x1, dtype=np.float64) + 0.5) / float(max(bg.width, 1))
                ys_c = (np.arange(bpr.y0, bpr.y1, dtype=np.float64) + 0.5) / float(max(bg.height, 1))
                m_bg = bg.matrix
                px_pt = xs_c * m_bg.a + m_bg.e
                py_pt = ys_c * m_bg.d + m_bg.f
                in_x = (px_pt >= rect.x0) & (px_pt <= rect.x1)
                in_y = (py_pt >= rect.y0) & (py_pt <= rect.y1)
                if in_x.any() and in_y.any():
                    footprint &= in_y[:, None] & in_x[None, :]
            if not footprint.any():
                continue
            # First check whether `bg` actually carries ink/ghost contrast inside `footprint`
            # compared to surrounding clean paper; avoid unnecessarily modifying already-clean paper.
            bh_f, bw_f = bg_full.shape[:2]
            tpad = max(24, min(64, max(bpr.width, bpr.height) // 2))
            tx0, ty0 = max(0, bpr.x0 - tpad), max(0, bpr.y0 - tpad)
            tx1, ty1 = min(bw_f, bpr.x1 + tpad), min(bh_f, bpr.y1 + tpad)
            tile_f = bg_full[ty0:ty1, tx0:tx1].astype(np.float32)
            tmask = np.zeros(tile_f.shape[:2], dtype=bool)
            bx0_r, by0_r = bpr.x0 - tx0, bpr.y0 - ty0
            tmask[by0_r:by0_r + bpr.height, bx0_r:bx0_r + bpr.width] = footprint
            # Also exclude any high-contrast marks/graphics in the collar from clean paper estimation.
            ext_vals = tile_f[~tmask] if (~tmask).any() else tile_f.reshape(-1, tile_f.shape[2])
            t_med = np.median(ext_vals, axis=0)
            diffs_bg = [np.abs(np.diff(tile_f, axis=i)).reshape(-1, tile_f.shape[2]) for i in (0, 1) if tile_f.shape[i] > 1]
            sig_bg = float(np.max(np.median(np.concatenate(diffs_bg), axis=0)) / 0.954) if diffs_bg else 0.0
            clean_paper_ref = t_med.astype(np.float32)
            has_dark_graphic = False
            if float(np.mean(t_med)) >= 120.0 and ext_vals.shape[0] >= 16:
                t_p80 = np.percentile(ext_vals, 80, axis=0).astype(np.float32)
                dark_frac = float(np.mean(np.max(t_p80[None, :] - ext_vals, axis=1) > 25.0))
                if dark_frac >= 0.04 or float(np.max(t_p80 - t_med)) >= 4.0:
                    light_ext = ext_vals[np.max(t_p80[None, :] - ext_vals, axis=1) <= max(14.0, 3.0 * sig_bg)]
                    if light_ext.shape[0] >= 8:
                        clean_paper_ref = np.median(light_ext, axis=0).astype(np.float32)
                        has_dark_graphic = True
            # Neutralize dark ghost/bleed pixels in a 5-px exterior collar around `tmask` ONLY
            # in the temporary inpaint input so edge ghosts/gradients just outside `bpr` never bleed
            # back into `bpr` during cv2.inpaint (pixels outside `bpr`/`footprint` are never written).
            tile_inp_src = tile_f.copy()
            ext_collar = (cv2.dilate(tmask.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0) & (~tmask)
            if ext_collar.any():
                paper_lum_pre = float(np.mean(clean_paper_ref))
                if paper_lum_pre >= 120.0:
                    collar_thr = max(8.0 if has_dark_graphic else 12.0, 2.5 * sig_bg)
                    ext_ghost = ext_collar & (np.max(clean_paper_ref[None, None, :] - tile_f, axis=2) > collar_thr)
                else:
                    ext_ghost = ext_collar & (np.max(tile_f - clean_paper_ref[None, None, :], axis=2) > max(12.0, 2.5 * sig_bg))
                if ext_ghost.any():
                    tile_inp_src[ext_ghost] = clean_paper_ref
            paper = np.rint(tile_inp_src).clip(0, 255).astype(np.uint8)
            if doc.xref_get_key(bg.xref, "Filter")[1] == "/JPXDecode":
                paper = cv2.medianBlur(paper, 3).reshape(tile_f.shape)
            # Assess the surrounding paper where it actually borders the erased
            # strokes. Unrelated artwork farther out in the tile can have a
            # different colour even on a smooth backing layer.
            adjacent = tile_f[ext_collar] if ext_collar.any() else ext_vals
            tones = np.percentile(adjacent, [5, 95], axis=0)
            if np.abs(tones-clean_paper_ref).max() <= 14 and sig_bg <= 2:
                inpainted_t = _interpolate_scan_paper(paper, tmask, clean_paper_ref).astype(np.float32)
            else:
                holes = tmask.astype(np.uint8)
                if paper.shape[2] == 4:
                    inpainted_t = np.stack([cv2.inpaint(channel, holes, 3, cv2.INPAINT_NS)
                                            for channel in cv2.split(paper)], axis=2)
                else:
                    inpainted_t = cv2.inpaint(paper, holes, 3, cv2.INPAINT_NS)
                inpainted_t = inpainted_t.reshape(tile_f.shape).astype(np.float32)
            # Measure whether `footprint` has a real ghost/bleed deviation from inpainted paper.
            sub_orig_f = tile_f[by0_r:by0_r + bpr.height, bx0_r:bx0_r + bpr.width]
            sub_inp_f = inpainted_t[by0_r:by0_r + bpr.height, bx0_r:bx0_r + bpr.width]
            # When a dark cover illustration extends right up to/under `footprint`, cv2.inpaint can
            # stop short of clean paper inside deep holes; lift genuine deep dark ghosts under
            # erased strokes up to `clean_paper_ref`.
            if has_dark_graphic:
                deep_ghost = footprint & (np.max(clean_paper_ref[None, None, :] - sub_orig_f, axis=2) > max(24.0, 4.0 * sig_bg))
                if deep_ghost.any():
                    sub_inp_f[deep_ghost] = np.maximum(sub_inp_f[deep_ghost], clean_paper_ref[None, :])
            # On edge rows where a darker graphic/gradient sits directly above or below `bpr`,
            # lift ONLY genuine dark ghost pixels directly beneath erased strokes (`proj`) up to
            # clean same-row paper; never brighten clean paper pixels on edge rows.
            if float(np.mean(clean_paper_ref)) >= 120.0 and bpr.height >= 2:
                ghost_edge_thr = max(16.0, 2.5 * sig_bg)
                for edge_row in (0, 1, bpr.height - 2, bpr.height - 1):
                    if 0 <= edge_row < bpr.height and footprint[edge_row].any():
                        t_row = by0_r + edge_row
                        fp_cols = np.flatnonzero(footprint[edge_row])
                        c_lo = max(0, bx0_r + int(fp_cols[0]) - 14)
                        c_hi = min(tile_f.shape[1], bx0_r + int(fp_cols[-1]) + 15)
                        local_clean = ~tmask[t_row, c_lo:c_hi]
                        if int(local_clean.sum()) >= 4:
                            row_clean = tile_f[t_row, c_lo:c_hi][local_clean]
                            if has_dark_graphic:
                                row_light = row_clean[
                                    np.max(clean_paper_ref[None, :] - row_clean, axis=1) <= max(16.0, 3.0 * sig_bg)
                                ]
                                row_ref = (
                                    np.median(row_light, axis=0).astype(np.float32)
                                    if row_light.shape[0] >= 4
                                    else clean_paper_ref
                                )
                            else:
                                row_ref = np.median(row_clean, axis=0).astype(np.float32)
                            is_dark_ghost = footprint[edge_row] & (np.max(row_ref[None, :] - sub_orig_f[edge_row], axis=1) > ghost_edge_thr)
                            if is_dark_ghost.any():
                                lifted = np.maximum(
                                    sub_inp_f[edge_row, is_dark_ghost],
                                    row_ref[None, :],
                                )
                                # Bilinear interpolation blends an immediately adjacent dark exterior
                                # graphic row across the outer half of row 0 / row h-1. Compensate
                                # strictly under cleared strokes (`proj`) when a sharp dark cliff sits outside.
                                if edge_row in (0, bpr.height - 1):
                                    adj_t_row = t_row - 1 if edge_row == 0 else t_row + 1
                                    if 0 <= adj_t_row < tile_f.shape[0]:
                                        adj_px = tile_f[adj_t_row, bx0_r:bx0_r + bpr.width]
                                        cliff = np.maximum(0.0, row_ref[None, :] - adj_px)
                                        has_cliff = proj[edge_row] & is_dark_ghost & (np.max(cliff, axis=1) > 50.0)
                                        if has_cliff.any():
                                            sub_inp_f[edge_row, is_dark_ghost] = lifted
                                            boost = np.minimum(24.0, 0.25 * cliff[has_cliff])
                                            sub_inp_f[edge_row, has_cliff] = np.minimum(
                                                255.0,
                                                np.maximum(sub_inp_f[edge_row, has_cliff], row_ref[None, :] + boost),
                                            )
                                            continue
                                sub_inp_f[edge_row, is_dark_ghost] = lifted
            # Only clean pixels where the backing actually carries an ink-ward shadow/ghost
            # relative to inpainted paper; never darken clean bright paper pixels (which would
            # create false positive ink-projection residuals against the original paper).
            paper_lum = float(np.mean(t_med))
            if paper_lum >= 120.0:
                ink_ward = np.max(sub_inp_f - sub_orig_f, axis=2)
                cleaned_f = np.maximum(sub_orig_f, sub_inp_f)
            else:
                ink_ward = np.max(sub_orig_f - sub_inp_f, axis=2)
                cleaned_f = np.minimum(sub_orig_f, sub_inp_f)
            if float(np.percentile(ink_ward[footprint], 95)) <= max(2.0, 0.65 * sig_bg):
                continue
            shadow_mask = footprint & (ink_ward > max(1.5, 0.35 * sig_bg))
            if not shadow_mask.any():
                continue
            shadow_mask = (cv2.dilate(shadow_mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & footprint
            filled_sub = np.rint(cleaned_f).clip(0, 255).astype(np.uint8)
            np.copyto(bg_full[bpr.y0:bpr.y1, bpr.x0:bpr.x1], filled_sub, where=shadow_mask[..., None])
            dirty_images[bg.xref] = (bg_full, False)
        else:
            bg_er = erase.erase_region(bg_full, (bpr.x0, bpr.y0, bpr.x1, bpr.y1), seed=seed)
            bg_er_sub = bg_er[bpr.y0:bpr.y1, bpr.x0:bpr.x1]
            want = (bg_er_sub != bg_orig_sub).any(axis=2)
            if bg_quad is not None:
                want &= bg_quad
            if want.any():
                np.copyto(bg_full[bpr.y0:bpr.y1, bpr.x0:bpr.x1], bg_er_sub, where=want[..., None])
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


def _extract_window_ink(
    uimg: _UprightImage,
    sx0: int,
    sy0: int,
    sx1: int,
    sy1: int,
    *,
    seed: int = 0,
    core_box: tuple[int, int, int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray, float]:
    """Extract polarity-agnostic ``(crop, ink_mask, darkness, bg_surface, paper, peak)`` for a window."""
    crop = uimg.crop_upright(sx0, sy0, sx1, sy1)
    n_ch = crop.shape[2]
    cmyk = n_ch == 4
    ch, cw = crop.shape[:2]
    if ch < 3 or cw < 3:
        paper = np.full(n_ch, 0.0 if cmyk else 245.0, np.float32)
        return crop, np.zeros((ch, cw), dtype=bool), np.zeros((ch, cw), dtype=np.float32), None, paper, 0.0

    if uimg.bilevel:
        ink = crop[..., 0] < 128
        paper = np.full(n_ch, 255.0, np.float32)
        dark = ink.astype(np.float32) * 255.0
        return crop, ink, dark, None, paper, 255.0 if ink.any() else 0.0

    bg_surface: np.ndarray | None = None
    is_nonflat = False
    clean_paper: np.ndarray | None = None
    if ch >= 8 and cw >= 8:
        # Sample rows across the full window (always including top/bottom rims) so flat backdrops
        # whose outer rims graze neighbouring lines still find clean inter-line background rows,
        # while gradients, stripes, and photos trigger erase_patch background reconstruction.
        sample_ys = np.unique(
            np.concatenate([
                np.array([0, 1, ch - 2, ch - 1]),
                np.linspace(0, ch - 1, min(ch, 32), dtype=int),
            ])
        )
        clean_row_meds: list[np.ndarray] = []
        clean_row_ys: list[int] = []
        for r_i in sample_ys:
            row_f = crop[int(r_i)].astype(np.float32)
            r_sp = float(np.max(np.percentile(row_f, 85, axis=0) - np.percentile(row_f, 15, axis=0)))
            if r_sp <= 16.0:
                clean_row_meds.append(np.median(row_f, axis=0))
                clean_row_ys.append(int(r_i))
        if len(clean_row_meds) >= 2:
            rm_arr = np.stack(clean_row_meds, axis=0)
            row_med_spread = float(np.max(rm_arr.max(axis=0) - rm_arr.min(axis=0)))
            if row_med_spread > 16.0:
                is_nonflat = True
            else:
                # Verify a single narrow band didn't hide a top-to-bottom shift when both rims are clean.
                top_rim = crop[0].astype(np.float32)
                bot_rim = crop[-1].astype(np.float32)
                top_sp = float(np.max(np.percentile(top_rim, 85, axis=0) - np.percentile(top_rim, 15, axis=0)))
                bot_sp = float(np.max(np.percentile(bot_rim, 85, axis=0) - np.percentile(bot_rim, 15, axis=0)))
                if top_sp <= 16.0 and bot_sp <= 16.0:
                    tb_shift = float(np.max(np.abs(np.median(top_rim, axis=0) - np.median(bot_rim, axis=0))))
                    if tb_shift > 16.0:
                        is_nonflat = True
                if not is_nonflat:
                    clean_paper = np.median(rm_arr, axis=0).astype(np.float32)
        elif len(clean_row_meds) == 1:
            clean_paper = clean_row_meds[0].astype(np.float32)
        else:
            # Zero clean rows across the entire window: photo, vertical stripes, or horizontal gradient.
            is_nonflat = True

    if is_nonflat:
        if uimg.axis_aligned and uimg.upright is not None:
            ep = erase.erase_patch(
                np.ascontiguousarray(uimg.upright),
                (sx0, sy0, sx1, sy1),
                protect_lines=True,
                seed=seed,
            )
            bg_surface = ep.astype(np.float32)
        else:
            ep = erase.erase_patch(
                np.ascontiguousarray(crop),
                (0, 0, cw, ch),
                protect_lines=True,
                seed=seed,
            )
            bg_surface = ep.astype(np.float32)
        paper = np.median(bg_surface.reshape(-1, n_ch), axis=0).astype(np.float32)
        dark = np.max(np.abs(crop.astype(np.float32) - bg_surface), axis=2)
    else:
        if clean_paper is not None:
            paper = clean_paper
        elif ch >= 6:
            top_rim = crop[0].astype(np.float32)
            bot_rim = crop[-1].astype(np.float32)
            top_sp = float(np.max(np.percentile(top_rim, 85, axis=0) - np.percentile(top_rim, 15, axis=0)))
            bot_sp = float(np.max(np.percentile(bot_rim, 85, axis=0) - np.percentile(bot_rim, 15, axis=0)))
            if top_sp <= 16.0 and bot_sp <= 16.0:
                paper = np.median(np.concatenate((top_rim, bot_rim), axis=0), axis=0).astype(np.float32)
            elif top_sp <= bot_sp:
                paper = np.median(top_rim, axis=0).astype(np.float32)
            else:
                paper = np.median(bot_rim, axis=0).astype(np.float32)
        else:
            paper = _estimate_paper(crop, cmyk)
        dark = _ink_darkness(crop, paper, cmyk)

    nz = np.array([], dtype=np.float32)
    if core_box is not None:
        cx0, cy0, cx1, cy1 = core_box
        cx0, cy0 = max(0, cx0), max(0, cy0)
        cx1, cy1 = min(cw, cx1), min(ch, cy1)
        if cx1 > cx0 and cy1 > cy0:
            sub_d = dark[cy0:cy1, cx0:cx1]
            nz = sub_d[sub_d > 12.0]
    if nz.size < 4:
        nz = dark[dark > 12.0]
    if nz.size < 4:
        return crop, np.zeros((ch, cw), dtype=bool), dark, bg_surface, paper, 0.0
    peak = float(np.percentile(nz, 92))
    if peak < 20.0:
        return crop, np.zeros((ch, cw), dtype=bool), dark, bg_surface, paper, peak
    thr = max(18.0, min(80.0, 0.25 * peak))
    return crop, dark > thr, dark, bg_surface, paper, peak


def _suppress_window_rules(ink: np.ndarray, lh_px: float) -> np.ndarray:
    """Suppress full-span thin horizontal/vertical table rules before glyph CC analysis."""
    sh, sw = ink.shape
    out = ink
    max_rule_t = max(4, int(round(0.16 * lh_px)))
    if sw >= max(24, int(round(2.2 * lh_px))):
        r_hits = out.mean(axis=1) >= 0.80
        if r_hits.any() and not r_hits.all():
            edges = np.flatnonzero(np.diff(np.r_[False, r_hits, False]))
            copied = False
            for a, b in edges.reshape(-1, 2):
                if b - a <= max_rule_t:
                    if not copied:
                        out = out.copy()
                        copied = True
                    out[a:b, :] = False
    if sh >= max(20, int(round(1.6 * lh_px))):
        c_hits = out.mean(axis=0) >= 0.85
        if c_hits.any() and not c_hits.all():
            edges = np.flatnonzero(np.diff(np.r_[False, c_hits, False]))
            copied = False
            for a, b in edges.reshape(-1, 2):
                if b - a <= max_rule_t:
                    if not copied:
                        out = out.copy()
                        copied = True
                    out[:, a:b] = False
    return out


def _extract_glyph_ccs(
    ink: np.ndarray,
    sx0: int,
    sy0: int,
    lh_px: float,
    *,
    drop_outer_y_bleed: bool = True,
) -> tuple[np.ndarray, list[tuple[int, int, int, int, int, int]]]:
    """Return ``(labels, [(cid, x0, y0, x1, y1, area), ...])`` in upright image coords."""
    clean_ink = _suppress_window_rules(ink, lh_px)
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(clean_ink.astype(np.uint8), connectivity=8)
    sh, sw = clean_ink.shape
    min_area = 1 if lh_px < 14.0 else 2
    comps: list[tuple[int, int, int, int, int, int]] = []
    for k in range(1, n_cc):
        area = int(stats[k, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        cl = int(stats[k, cv2.CC_STAT_LEFT])
        ct = int(stats[k, cv2.CC_STAT_TOP])
        cw = int(stats[k, cv2.CC_STAT_WIDTH])
        ch = int(stats[k, cv2.CC_STAT_HEIGHT])
        # Reject horizontal rules, vertical borders, solid bars, and hollow enclosing frames.
        if cw >= max(int(0.80 * sw), int(round(2.2 * lh_px))) and ch <= max(4, int(round(0.18 * lh_px))):
            continue
        if ch >= sh - 1 and cw <= max(8, int(round(0.32 * lh_px))):
            continue
        if ch >= int(round(1.65 * lh_px)) and cw <= max(8, int(round(0.32 * lh_px))) and ch >= 3.0 * cw:
            continue
        if cw >= max(16, int(round(2.2 * lh_px))) and area >= 0.78 * cw * ch:
            continue
        if cw >= max(int(round(1.5 * lh_px)), int(round(1.1 * ch))) and ch >= 0.75 * lh_px and area < 0.14 * cw * ch:
            continue
        if drop_outer_y_bleed and sh >= int(round(1.35 * lh_px)):
            if (ct <= 0 or ct + ch >= sh) and ch < 0.65 * lh_px:
                continue
        comps.append((k, sx0 + cl, sy0 + ct, sx0 + cl + cw, sy0 + ct + ch, area))
    return labels, comps


def _group_vertical_units(
    comps: list[tuple[int, int, int, int, int, int]],
    lh_px: float,
) -> list[tuple[int, int, int, int, int, tuple[int, ...]]]:
    """Merge vertically stacked strokes (Hangul jamo, i/j dots, detached top ticks) into units."""
    if not comps:
        return []
    speck_area = max(14, int(round(0.012 * lh_px * lh_px)))
    ordered = sorted(comps, key=lambda c: -c[5])
    # Each unit: [x0, y0, x1, y1, area, [cids], core_y0, core_y1, is_substantial]
    # Small specks/dots attach strictly to a substantial core within 0.18 * lh_px and never
    # update core_y0/core_y1, preventing dust ladders from chaining into an adjacent line/glyph.
    units: list[list[Any]] = []
    for cid, bx0, by0, bx1, by1, barea in ordered:
        bw, bh = bx1 - bx0, by1 - by0
        bcx = 0.5 * (bx0 + bx1)
        is_speck = (max(bw, bh) <= 0.22 * lh_px) and (barea < speck_area)
        best_i = -1
        best_gap = 10**9
        for i, u in enumerate(units):
            px0, py0, px1, py1 = u[0], u[1], u[2], u[3]
            pw, ph = px1 - px0, py1 - py0
            if is_speck and not u[8]:
                continue
            ov_x = min(px1, bx1) - max(px0, bx0)
            is_tick = (
                (bw <= 0.65 * lh_px and bh <= 0.35 * lh_px and px0 - 1 <= bcx <= px1 + 1)
                or (pw <= 0.65 * lh_px and ph <= 0.35 * lh_px and bx0 - 1 <= 0.5 * (px0 + px1) <= bx1 + 1)
            )
            if not is_tick and ov_x < max(1, int(round(0.30 * min(pw, bw)))):
                continue
            if is_speck:
                vgap = max(by0 - u[7], u[6] - by1, 0)
                if vgap > max(3, int(round(0.18 * lh_px))):
                    continue
            else:
                vgap = max(by0 - py1, py0 - by1, 0)
                if vgap > max(3, int(round(0.24 * lh_px))):
                    continue
            comb_w = max(px1, bx1) - min(px0, bx0)
            comb_h = max(py1, by1) - min(py0, by0)
            if comb_h > max(int(round(1.30 * lh_px)), int(round(1.22 * max(comb_w, 10)))):
                continue
            if comb_w > max(int(round(1.32 * lh_px)), max(pw, bw) + 4):
                continue
            if vgap < best_gap:
                best_gap = vgap
                best_i = i
        if best_i >= 0:
            u = units[best_i]
            u[0] = min(u[0], bx0)
            u[1] = min(u[1], by0)
            u[2] = max(u[2], bx1)
            u[3] = max(u[3], by1)
            u[4] += barea
            u[5].append(cid)
            if not is_speck:
                u[6] = min(u[6], by0)
                u[7] = max(u[7], by1)
                u[8] = True
        else:
            units.append([bx0, by0, bx1, by1, barea, [cid], by0, by1, not is_speck])

    # Second pass: merge any 3-tier vertical stacks (e.g. top tick + middle + bottom batchim).
    changed = True
    while changed and len(units) > 1:
        changed = False
        units.sort(key=lambda u: -u[4])
        merged: list[list[Any]] = []
        for u in units:
            bx0, by0, bx1, by1, barea, bcids, bcy0, bcy1, bsub = u
            bw, bh = bx1 - bx0, by1 - by0
            bcx = 0.5 * (bx0 + bx1)
            best_i = -1
            best_gap = 10**9
            for i, m in enumerate(merged):
                px0, py0, px1, py1 = m[0], m[1], m[2], m[3]
                pw, ph = px1 - px0, py1 - py0
                if not bsub and not m[8]:
                    continue
                ov_x = min(px1, bx1) - max(px0, bx0)
                is_tick = (
                    (bw <= 0.65 * lh_px and bh <= 0.35 * lh_px and px0 - 1 <= bcx <= px1 + 1)
                    or (pw <= 0.65 * lh_px and ph <= 0.35 * lh_px and bx0 - 1 <= 0.5 * (px0 + px1) <= bx1 + 1)
                )
                if not is_tick and ov_x < max(1, int(round(0.32 * min(pw, bw)))):
                    continue
                if not bsub:
                    vgap = max(by0 - m[7], m[6] - by1, 0)
                    if vgap > max(3, int(round(0.18 * lh_px))):
                        continue
                else:
                    vgap = max(by0 - py1, py0 - by1, 0)
                    if vgap > max(3, int(round(0.20 * lh_px))):
                        continue
                comb_w = max(px1, bx1) - min(px0, bx0)
                comb_h = max(py1, by1) - min(py0, by0)
                if comb_h > max(int(round(1.28 * lh_px)), int(round(1.20 * max(comb_w, 10)))):
                    continue
                if comb_w > max(int(round(1.30 * lh_px)), max(pw, bw) + 4):
                    continue
                if vgap < best_gap:
                    best_gap = vgap
                    best_i = i
            if best_i >= 0:
                m = merged[best_i]
                m[0] = min(m[0], bx0)
                m[1] = min(m[1], by0)
                m[2] = max(m[2], bx1)
                m[3] = max(m[3], by1)
                m[4] += barea
                m[5].extend(bcids)
                if bsub:
                    m[6] = min(m[6], bcy0)
                    m[7] = max(m[7], bcy1)
                    m[8] = True
                changed = True
            else:
                merged.append(u)
        units = merged

    return [(int(u[0]), int(u[1]), int(u[2]), int(u[3]), int(u[4]), tuple(u[5])) for u in units]


def _cluster_horizontal_lines(
    units: list[tuple[int, int, int, int, int, tuple[int, ...]]],
    lh_px: float,
) -> list[tuple[int, int, list[tuple[int, int, int, int, int, tuple[int, ...]]]]]:
    """Cluster vertical glyph units into distinct horizontal text lines ``(y0, y1, units)``."""
    if not units:
        return []
    # Seed line bands from substantial units first so tiny punctuation/ticks attach cleanly.
    ordered = sorted(units, key=lambda u: (0.5 * (u[1] + u[3]), -(u[3] - u[1])))
    lines: list[list[Any]] = []  # [ly0, ly1, [units]]
    row_gap_lim = max(3, int(round(0.18 * lh_px)))
    for u in ordered:
        uy0, uy1 = u[1], u[3]
        uh = max(1, uy1 - uy0)
        best_i = -1
        best_score = -1.0
        for i, ln in enumerate(lines):
            ly0, ly1 = ln[0], ln[1]
            lh_cur = max(1, ly1 - ly0)
            ov_y = min(uy1, ly1) - max(uy0, ly0)
            vgap = max(uy0 - ly1, ly0 - uy1, 0)
            comb_h = max(uy1, ly1) - min(uy0, ly0)
            if ov_y >= 0.22 * min(uh, lh_cur) and comb_h <= int(round(1.55 * max(lh_px, lh_cur))):
                sc = ov_y / max(1, min(uh, lh_cur))
                if sc > best_score:
                    best_score = sc
                    best_i = i
            elif vgap < row_gap_lim and comb_h <= int(round(1.26 * lh_px)):
                sc = 0.20 / (1.0 + vgap)
                if sc > best_score:
                    best_score = sc
                    best_i = i
        if best_i >= 0:
            ln = lines[best_i]
            ln[0] = min(ln[0], uy0)
            ln[1] = max(ln[1], uy1)
            ln[2].append(u)
        else:
            lines.append([uy0, uy1, [u]])
    return [(int(ln[0]), int(ln[1]), ln[2]) for ln in lines]


def _segment_line_words_and_syllables(
    line_units: list[tuple[int, int, int, int, int, tuple[int, ...]]],
    labels: np.ndarray,
    sx0: int,
    sy0: int,
    lh_px: float,
    *,
    cjk_hint: bool = False,
    cjk_x_ranges: list[tuple[float, float]] | None = None,
) -> tuple[list[_OpticalWord], float, float, float]:
    """Segment one horizontal line's components into optical words (split by >= 0.25 em empty columns)
    and whole syllables/glyphs. Returns ``(words, line_ink_h, line_med_syl_w, line_full_bot)``."""
    if not line_units:
        return [], lh_px, 0.0, float(sy0)
    tall_hs = [u[3] - u[1] for u in line_units if (u[3] - u[1]) >= max(4, int(round(0.35 * lh_px)))]
    if tall_hs:
        line_ink_h = float(np.percentile(tall_hs, 92)) if len(tall_hs) >= 7 else float(max(tall_hs))
    else:
        line_ink_h = max(4.0, float(max(u[3] - u[1] for u in line_units)))

    if cjk_hint:
        em_px = max(line_ink_h / 0.86, 0.88 * lh_px)
    else:
        aspect_vals = [(u[2] - u[0]) / max(1.0, float(u[3] - u[1])) for u in line_units if (u[3] - u[1]) >= 0.65 * line_ink_h]
        is_square = bool(aspect_vals) and float(np.median(aspect_vals)) >= 0.80
        em_px = max(line_ink_h / (0.86 if is_square else 0.76), 0.85 * lh_px)

    word_gap_px = max(3, int(round(0.25 * em_px)))

    kept_ids = [cid for u in line_units for cid in u[5]]
    line_mask = np.isin(labels, kept_ids)
    col_has = line_mask.any(axis=0)
    if not col_has.any():
        return [], line_ink_h, 0.0, float(sy0)

    # Find maximal x-runs separated by empty-column runs of length >= word_gap_px.
    edges = np.flatnonzero(np.diff(np.r_[False, col_has, False])).reshape(-1, 2)
    word_intervals: list[tuple[int, int]] = []
    cur_a, cur_b = int(edges[0, 0]), int(edges[0, 1])
    for a, b in edges[1:]:
        a_i, b_i = int(a), int(b)
        if a_i - cur_b >= word_gap_px:
            word_intervals.append((sx0 + cur_a, sx0 + cur_b))
            cur_a, cur_b = a_i, b_i
        else:
            cur_b = b_i
    word_intervals.append((sx0 + cur_a, sx0 + cur_b))

    words: list[_OpticalWord] = []
    cjk_syl_ws: list[float] = []
    all_syl_ws: list[float] = []
    full_bots: list[float] = []

    for wx0, wx1 in word_intervals:
        w_units = sorted(
            [u for u in line_units if u[2] > wx0 and u[0] < wx1],
            key=lambda u: (u[0], u[1]),
        )
        if not w_units:
            continue
        # Enable side-by-side Hangul jamo merging (ㄱ+ㅐ, ㄷ+ㅐ, ㅊㅓ+ㅣ) strictly on CJK regions,
        # never on ASCII/numeric characters like "2026." or "42,000,000" or digits in "2026년".
        pad_r = 0.45 * lh_px
        if cjk_x_ranges is not None:
            word_has_cjk = any(
                min(float(wx1), rx1 + pad_r) > max(float(wx0), rx0 - pad_r)
                for rx0, rx1 in cjk_x_ranges
            )
        else:
            word_has_cjk = cjk_hint
        if word_has_cjk and len(w_units) > 1:
            syl_list: list[list[Any]] = [
                [u[0], u[1], u[2], u[3], list(u[5])] for u in w_units
            ]
            max_jamo_gap = max(2, int(round(0.14 * line_ink_h)))
            max_syl_w = int(round(1.12 * line_ink_h))
            partial_w_lim = 0.76 * line_ink_h
            i = 0
            while i + 1 < len(syl_list):
                a, b = syl_list[i], syl_list[i + 1]
                aw, ah = a[2] - a[0], a[3] - a[1]
                bw, bh = b[2] - b[0], b[3] - b[1]
                gap = b[0] - a[2]
                comb_w = max(a[2], b[2]) - min(a[0], b[0])
                pair_mid = 0.5 * (min(a[0], b[0]) + max(a[2], b[2]))
                pair_is_cjk = (
                    True
                    if cjk_x_ranges is None
                    else any(rx0 - pad_r <= pair_mid <= rx1 + pad_r for rx0, rx1 in cjk_x_ranges)
                )
                # Never glue tiny baseline punctuation ('.', ',') onto an adjacent glyph.
                is_tiny_punct = (
                    (bw < 0.30 * line_ink_h and bh < 0.35 * line_ink_h)
                    or (aw < 0.30 * line_ink_h and ah < 0.35 * line_ink_h)
                )
                if (
                    pair_is_cjk
                    and not is_tiny_punct
                    and gap <= max_jamo_gap
                    and comb_w <= max_syl_w
                    and (aw < partial_w_lim or bw < partial_w_lim)
                ):
                    a[0] = min(a[0], b[0])
                    a[1] = min(a[1], b[1])
                    a[2] = max(a[2], b[2])
                    a[3] = max(a[3], b[3])
                    a[4].extend(b[4])
                    syl_list.pop(i + 1)
                else:
                    i += 1
            syllables = tuple(
                _OpticalSyllable(int(s[0]), int(s[1]), int(s[2]), int(s[3]), tuple(s[4]))
                for s in syl_list
            )
        else:
            syllables = tuple(
                _OpticalSyllable(int(u[0]), int(u[1]), int(u[2]), int(u[3]), u[5])
                for u in w_units
            )
        ow_x0 = min(s.x0 for s in syllables)
        ow_y0 = min(s.y0 for s in syllables)
        ow_x1 = max(s.x1 for s in syllables)
        ow_y1 = max(s.y1 for s in syllables)
        words.append(_OpticalWord(ow_x0, ow_y0, ow_x1, ow_y1, syllables))
        for s in syllables:
            if s.h >= 0.55 * line_ink_h:
                all_syl_ws.append(float(s.w))
                s_mid = 0.5 * (s.x0 + s.x1)
                s_is_cjk = (
                    word_has_cjk
                    if cjk_x_ranges is None
                    else any(rx0 - pad_r <= s_mid <= rx1 + pad_r for rx0, rx1 in cjk_x_ranges)
                )
                if s_is_cjk and s.w >= 0.65 * line_ink_h:
                    cjk_syl_ws.append(float(s.w))
            if s.h >= 0.85 * line_ink_h:
                full_bots.append(float(s.y1))

    med_syl_w = (
        float(np.median(cjk_syl_ws))
        if cjk_syl_ws
        else (float(np.median(all_syl_ws)) if all_syl_ws else 0.0)
    )
    full_bot = (
        float(np.median(full_bots))
        if full_bots
        else float(np.median([w.y1 for w in words]))
    )
    return words, line_ink_h, med_syl_w, full_bot


def _segment_optical_syllable(
    uimg: _UprightImage,
    syl: _OpticalSyllable,
    win_sx0: int,
    win_sy0: int,
    win_labels: np.ndarray,
    win_crop: np.ndarray,
    win_darkness: np.ndarray,
    win_bg_surface: np.ndarray | None,
    win_paper: np.ndarray,
) -> _SegmentedGlyph | None:
    """Build a soft-alpha ``_SegmentedGlyph`` directly from a whole segmented ``_OpticalSyllable``."""
    wh, ww = win_labels.shape[:2]
    n_ch = win_crop.shape[2]
    pad = max(3, int(round(0.18 * max(syl.w, syl.h, 8))))
    rx0 = max(0, syl.x0 - win_sx0 - pad)
    ry0 = max(0, syl.y0 - win_sy0 - pad)
    rx1 = min(ww, syl.x1 - win_sx0 + pad)
    ry1 = min(wh, syl.y1 - win_sy0 + pad)
    if rx1 - rx0 < 2 or ry1 - ry0 < 2:
        return None

    sub_labels = win_labels[ry0:ry1, rx0:rx1]
    kept = np.isin(sub_labels, syl.comp_ids)
    if not kept.any():
        return None
    ys, xs = np.nonzero(kept)
    cy0, cy1 = int(ys.min()), int(ys.max()) + 1
    cx0, cx1 = int(xs.min()), int(xs.max()) + 1
    px0 = win_sx0 + rx0
    py0 = win_sy0 + ry0

    if uimg.bilevel:
        alpha = kept[cy0:cy1, cx0:cx1].astype(np.float32)
        return _SegmentedGlyph(
            alpha=alpha,
            gx0=px0 + cx0,
            gy0=py0 + cy0,
            core_x0=px0 + cx0,
            core_y0=py0 + cy0,
            core_x1=px0 + cx1,
            core_y1=py0 + cy1,
            ink_color=np.zeros(n_ch, np.float32),
            paper_color=np.full(n_ch, 255.0, np.float32),
        )

    other = (sub_labels > 0) & ~kept
    dil_r = 1 if (cy1 - cy0) < 24 else 2
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dil_r + 1, 2 * dil_r + 1))
    support = cv2.dilate(kept.astype(np.uint8), kernel) > 0
    if other.any():
        dist_kept = cv2.distanceTransform((~kept).astype(np.uint8), cv2.DIST_L2, 3)
        dist_other = cv2.distanceTransform((~other).astype(np.uint8), cv2.DIST_L2, 3)
        support &= dist_kept <= dist_other

    sub_crop_f = win_crop[ry0:ry1, rx0:rx1].astype(np.float32)
    sub_dark = win_darkness[ry0:ry1, rx0:rx1]
    all_ink = sub_labels > 0
    all_dil = cv2.dilate(all_ink.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    clean = ~all_dil

    sub_bg = win_bg_surface[ry0:ry1, rx0:rx1] if win_bg_surface is not None else None
    if sub_bg is not None:
        src_paper = np.median(sub_bg[support], axis=0).astype(np.float32) if support.any() else win_paper
    elif int(clean.sum()) >= 12:
        src_paper = np.median(sub_crop_f[clean], axis=0).astype(np.float32)
    else:
        src_paper = win_paper

    src_ink = _sample_core_ink(sub_crop_f, sub_dark, kept)
    if sub_bg is not None:
        vec_field = src_ink[None, None, :] - sub_bg
        denom_field = np.sum(vec_field * vec_field, axis=2)
        if float(np.median(denom_field[kept])) < 16.0:
            return None
        proj = np.sum((sub_crop_f - sub_bg) * vec_field, axis=2) / np.maximum(denom_field, 16.0)
    else:
        vec = src_ink - src_paper
        denom = float(np.dot(vec, vec))
        if denom < 16.0:
            return None
        proj = np.tensordot(sub_crop_f - src_paper[None, None, :], vec, axes=([2], [0])) / denom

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
    sy0_a, sy1_a = int(ays.min()), int(ays.max()) + 1
    sx0_a, sx1_a = int(axs.min()), int(axs.max()) + 1
    return _SegmentedGlyph(
        alpha=alpha_full[sy0_a:sy1_a, sx0_a:sx1_a].copy(),
        gx0=px0 + sx0_a,
        gy0=py0 + sy0_a,
        core_x0=px0 + cx0,
        core_y0=py0 + cy0,
        core_x1=px0 + cx1,
        core_y1=py0 + cy1,
        ink_color=src_ink,
        paper_color=src_paper,
    )


def _column_word_hint(uimg: _UprightImage, bounds: tuple[int, int, int, int],
                      text: str, quarter_turn: int) -> tuple[int, int, int, int]:
    """Locate the centred printed column inside a noisy, oversized OCR box."""
    l, y, r, b = bounds
    height = b-y
    if height <= 0 or r <= l or not uimg.axis_aligned:
        return bounds
    t, bottom = max(0, y-height), min(uimg.upright.shape[0], b+height)
    crop = uimg.upright[t:bottom,l:r]
    paper = _estimate_paper(crop, crop.shape[-1] == 4)
    depth = np.abs(crop-paper).max(axis=2)
    contrast = depth[depth > 16.]
    if not contrast.size:
        return bounds
    core = depth >= max(16., .45*np.percentile(contrast, 95))
    width = r-l
    counts = core[:,round(.2*width):round(.85*width)].sum(axis=1)
    # Sample the interior of the word, avoiding a table rule at either edge.
    # Bridge gaps inside a syllable up to a tenth of the column thickness.
    occupied = (counts > .03*width).astype(np.uint8)[:,None]
    bridge = 2*round(.05*height)+1
    occupied = cv2.morphologyEx(occupied, cv2.MORPH_CLOSE, np.ones((bridge, 1), np.uint8))
    bands = np.flatnonzero(np.diff(np.pad(occupied.ravel(), 1))).reshape(-1, 2)
    if len(bands) < 2:
        return bounds
    centre = (y+b)/2-t
    selected = [(a,z) for a,z in bands if a <= centre <= z]
    if not selected:
        return bounds
    a,z = selected[0]
    _, labels, stats, _ = cv2.connectedComponentsWithStats(core.astype(np.uint8))
    ids = np.unique(labels[a:z])
    # A rule crossing several columns stays fixed. Recover whole connected
    # syllable parts from the optical row, including their ink at either edge.
    fringe = math.ceil(.15*(z-a))
    body = [i for i in ids if i and a-fringe <= stats[i,1] and stats[i,1]+stats[i,3] <= z+fringe]
    if not body:
        return bounds
    mask = np.isin(labels, body)
    x0, y0, x1, y1 = scan_move._bounds(mask)
    row = mask[y0:y1,x0:x1]
    cells = scan_synth.column_cells(row)
    if not cells or scan_synth._column_labels(row, cells, text, quarter_turn*90) is None:
        return bounds
    return l+x0, t+y0, l+x1, t+y1


def _struck_word_slots(uimg: _UprightImage, bounds: tuple[int, int, int, int],
                       text: str) -> _LocatedWordInk | None:
    """Find the complete word when a measured cancellation stroke split an OCR selection."""
    x, y, r, b = bounds
    h = b-y
    if not uimg.axis_aligned or h <= 0 or not text or not text.isascii() or not text.isalpha():
        return None
    l, t = max(0, x-7*h), max(0, y-2*h)
    crop = uimg.upright[t:b+2*h,l:r+4*h]
    paper = _estimate_paper(crop, crop.shape[-1] == 4)
    depth = np.abs(crop-paper).max(axis=2)
    contrast = depth[depth > 16.]
    if not contrast.size:
        return None
    peak = np.percentile(contrast, 95)
    core = depth > max(16., .35*peak)
    mark = scan_move._diagonal_strike(core, (x-l, y-t, r-l, b-t))
    if mark is None:
        # The OCR box can stop at the first crossing on either edge.
        for left, right in ((max(0,x-l-2*h), r-l), (x-l, min(core.shape[1],r-l+2*h))):
            mark = scan_move._diagonal_strike(core, (left, y-t, right, b-t))
            if mark is not None:
                break
    if mark is None:
        return None
    top, bot = y-t, b-t
    body = (core & ~mark)[top:bot]
    runs = np.flatnonzero(np.diff(np.pad(body.sum(axis=0)>1, 1))).reshape(-1,2)
    candidates = []
    for start in range(len(runs)-len(text)+1):
        end = start+len(text)
        word = runs[start:end]
        gaps = word[1:, 0]-word[:-1, 1]
        if not gaps.size or (gaps > .48*h).any():
            continue
        space = np.median(gaps)+1
        if start and word[0,0]-runs[start-1,1] <= space:
            continue
        if end < len(runs) and runs[end,0]-word[-1,1] <= space:
            continue
        first, last = l+word[0,0], l+word[-1,1]
        overlap = max(0, min(r, last)-max(x, first))
        if overlap >= .5*min(last-first, r-x):
            candidates.append(word)
    if len(candidates) != 1:
        return None
    word = candidates[0]
    _, labels, stats, _ = cv2.connectedComponentsWithStats(body.astype(np.uint8))
    syllables = []
    for left, end in word:
        ids = np.unique(labels[:,left:end])
        ids = ids[ids>0]
        if not len(ids):
            return None
        parts = stats[ids]
        left, a = parts[:,:2].min(axis=0)
        end, z = (parts[:,:2]+parts[:,2:4]).max(axis=0)
        syllables.append(_OpticalSyllable(int(l+left),int(y+a),int(l+end),int(y+z),tuple(ids)))
    sx, sr = syllables[0].x0, syllables[-1].x1
    sy, sb = min(p.y0 for p in syllables), max(p.y1 for p in syllables)
    if not mark[top:bot,sx-l:sr-l].any() or sr <= sx or sb <= sy:
        return None
    return _LocatedWordInk(sx,sy,sr,sb,sx,sy,sr,sb,sx,sy,sr,sb,True,False,
                           tuple(syllables),float(np.median([p.w for p in syllables])),
                           sb-sy,sb,None,None,l,y,labels,crop[top:bot],depth[top:bot],None,paper,float(peak),True)


def _recognized_word_slots(uimg: _UprightImage, bounds: tuple[int, int, int, int],
                           text: str) -> _LocatedWordInk | None:
    """Register a recognized horizontal word only if its ink separates into that many letters."""
    if not uimg.axis_aligned or not text:
        return None
    x, y, right, bottom = bounds
    w, h = right-x, bottom-y
    if min(w, h) <= 0 or w*h > 500_000:
        return None
    crop = uimg.upright[y:bottom,x:right]
    paper = _estimate_paper(crop, crop.shape[2] == 4)
    depth = np.abs(crop-paper).max(axis=2)
    contrast = depth[depth > 12.]
    if not len(contrast):
        return None
    peak = float(np.percentile(contrast, 95))
    mask = (depth >= max(16., .5*peak)).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    printed_top = 0
    if len(stats) > 2:
        # A pen mark can touch one printed character from above. Restrict
        # registration to the row shared by the remaining full-height glyphs.
        aligned = [p for p in stats[1:] if .35*h <= p[3] < .75*h and
                   p[1]+p[3] >= h-2 and p[4] >= .04*h*h]
        if len(aligned) >= max(3, len(text)-1) and np.ptp([p[1] for p in aligned]) <= 2:
            printed_top = min(p[1] for p in aligned)
            mask[:printed_top] = 0
            _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if len(stats)-1 < len(text):
        # Register touching glyphs from the common baseline and narrow joint.
        aligned = [part for part in stats[1:] if .40*h <= part[3] <= h and part[4] >= .04*h*h]
        if len(aligned) < 2 or len(aligned) != len(text)-1:
            return None
        # Ascenders and x-height letters share a baseline, with different tops.
        # The narrow joint supplies OCR slots only. Source ownership below is
        # always measured again from the complete, uncut native components.
        typical_h = float(np.median([part[3] for part in aligned]))
        if np.ptp([part[1]+part[3] for part in aligned]) > max(1., .12*typical_h):
            return None
        top = min(part[1] for part in aligned)
        typical = float(np.median([part[2] for part in aligned]))
        touching = [part for part in aligned if part[2] > 1.7*typical]
        if len(touching) != 1:
            return None
        left, _, width, _, _ = touching[0]
        margin = max(2, round(.6*typical))
        if width <= 2*margin:
            return None
        projection = mask[top:, left:left+width].sum(axis=0)
        cut = margin + int(np.argmin(projection[margin:width-margin]))
        if projection[cut] > .09*(h-top):
            return None
        printed_top = top
        mask[:top] = 0
        mask[top:, left+cut] = 0
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    # Ignore scanner dust when locating gutters. A detached dot above an i
    # belongs to its stem and is restored from the same column below.
    bodies = stats[1:]
    eligible = (bodies[:, 3] >= max(3., .24*h)) & (bodies[:, 4] >= .035*h*h)
    if not eligible.any():
        return None
    columns = np.zeros(w, dtype=bool)
    for left, _, width, _, _ in bodies[eligible]:
        columns[left:left+width] = True
    runs = np.flatnonzero(np.diff(np.pad(columns, 1))).reshape(-1, 2)
    groups = []
    if len(runs) == len(text):
        for char, (left, end) in zip(text, runs):
            belongs = (bodies[:, 0] >= left) & (bodies[:, 0]+bodies[:, 2] <= end)
            belongs &= eligible | (bodies[:, 4] >= max(1., .012*h*h))
            groups.append(np.flatnonzero(belongs) + 1)
    elif eligible.sum() == len(text):
        # Sloping strokes can overlap the next digit's x interval while
        # remaining disconnected. Require a common baseline and distinct centres.
        ids = sorted(np.flatnonzero(eligible)+1, key=lambda i: stats[i, 0])
        parts = stats[ids]
        if np.ptp(parts[:, 1]+parts[:, 3]) > .18*np.median(parts[:, 3]):
            return None
        if any(a[0]+a[2]-b[0] > .4*min(a[2], b[2]) for a,b in zip(parts, parts[1:])):
            return None
        groups = [[i] for i in ids]
    else:
        return None
    syllables = []
    for ids in groups:
        parts = stats[ids]
        left = int(parts[:, 0].min())
        end = int((parts[:, 0]+parts[:, 2]).max())
        top = int(parts[:, 1].min())
        base = int((parts[:, 1]+parts[:, 3]).max())
        syllables.append(_OpticalSyllable(x+left, y+top, x+end, y+base, tuple(ids)))
    top = min(s.y0 for s in syllables)
    base = max(s.y1 for s in syllables)
    if base-top < .50*h or syllables[-1].x1-syllables[0].x0 < .72*w:
        return None
    if base-top < .75*h and syllables[0].x0-x > .2*h and right-syllables[-1].x1 > .2*h:
        return None
    # The click, including antialiasing at its edges, bounds the erase.
    return _LocatedWordInk(syllables[0].x0, top, syllables[-1].x1, base,
                           x, y+printed_top, right, bottom, x, y+printed_top, right, bottom, False, False,
                           tuple(syllables), float(np.median([s.w for s in syllables])),
                           base-top, base, None, None, x, y, labels, crop, depth, None, paper, peak)


def _locate_target_word_ink(
    uimg: _UprightImage,
    ux0: int,
    uy0: int,
    ux1: int,
    uy1: int,
    *,
    page_chars: list[_CharBox] | None = None,
    orig_in_rect: list[tuple[int, _CharBox]] | None = None,
    new_text: str = "",
    raw_px_bounds: tuple[int, int, int, int] | None = None,
    allow_bilevel_snap: bool = True,
    seed: int = 0,
) -> _LocatedWordInk | None:
    """Locate the target word's real ink in a window expanded +-40% H / +-20% V (up to +-6.5 pt)
    around ``(ux0, uy0, ux1, uy1)``, bounded by >= 0.25 em inter-word gaps and inter-line gaps,
    and snap to whole syllables/glyphs without touching neighbours."""
    if not uimg.axis_aligned or uimg.upright is None:
        return None
    img_w, img_h = uimg.upright_size()
    rw, rh = ux1 - ux0, uy1 - uy0
    if rw < 4 or rh < 6:
        return None

    lh_px = float(rh)
    # Expand search window +-40% H / +-20% V around hidden/OCR box, allowing up to +-6.5 pt
    # drift on smaller body lines (capped <= 10 pt H / <= 8 pt V on giant display titles)
    # while remaining strictly bounded by inter-word & inter-line gaps.
    max_drift_x = max(6, int(round(min(10.0 * uimg.sx, max(0.40 * lh_px, min(0.60 * lh_px, 6.5 * uimg.sx))))))
    max_drift_y = max(4, int(round(min(8.0 * uimg.sy, max(0.20 * lh_px, min(0.55 * lh_px, 6.5 * uimg.sy))))))
    read_pad_x = max_drift_x + max(12, int(round(0.65 * lh_px)))
    read_pad_y = max_drift_y + max(6, int(round(0.25 * lh_px)))

    sx0 = max(0, ux0 - read_pad_x)
    sy0 = max(0, uy0 - read_pad_y)
    sx1 = min(img_w, ux1 + read_pad_x)
    sy1 = min(img_h, uy1 + read_pad_y)
    if sx1 - sx0 < 4 or sy1 - sy0 < 4:
        return None

    core_box = (
        max(0, ux0 - max_drift_x - sx0),
        max(0, uy0 - max_drift_y - sy0),
        min(sx1 - sx0, ux1 + max_drift_x - sx0),
        min(sy1 - sy0, uy1 + max_drift_y - sy0),
    )
    crop, ink, dark, bg_surface, paper, peak = _extract_window_ink(
        uimg, sx0, sy0, sx1, sy1, seed=seed, core_box=core_box,
    )
    if not ink.any() or peak < 20.0:
        return None

    labels, comps = _extract_glyph_ccs(ink, sx0, sy0, lh_px, drop_outer_y_bleed=True)
    if not comps:
        return None

    units = _group_vertical_units(comps, lh_px)
    if not units:
        return None

    lines = _cluster_horizontal_lines(units, lh_px)
    if not lines:
        return None

    # Score candidate horizontal lines by ink area overlapping [ux0, uy0, ux1, uy1] first,
    # then expanded drift window [ux0-max_drift_x..ux1+max_drift_x, uy0-max_drift_y..uy1+max_drift_y].
    box_cy = 0.5 * (uy0 + uy1)
    line_cands: list[tuple[int, float, float, float, int]] = []
    for li, (ly0, ly1, lunits) in enumerate(lines):
        if ly0 > uy1 + max_drift_y or ly1 < uy0 - max_drift_y:
            continue
        direct_area = 0.0
        drift_area = 0.0
        for u in lunits:
            ov_dx = max(0, min(u[2], ux1) - max(u[0], ux0))
            ov_dy = max(0, min(u[3], uy1) - max(u[1], uy0))
            if ov_dx > 0 and ov_dy > 0:
                direct_area += float(ov_dx * ov_dy)
            ov_ex = max(0, min(u[2], ux1 + max_drift_x) - max(u[0], ux0 - max_drift_x))
            ov_ey = max(0, min(u[3], uy1 + max_drift_y) - max(u[1], uy0 - max_drift_y))
            if ov_ex > 0 and ov_ey > 0:
                drift_area += float(ov_ex * ov_ey)
        if direct_area <= 0.0 and drift_area <= 0.0:
            continue
        lcy = 0.5 * (ly0 + ly1)
        height_ok = 1 if (ly1 - ly0) <= max(16.0, 1.65 * lh_px) else 0
        line_cands.append((height_ok, direct_area, drift_area, -abs(lcy - box_cy), li))

    if not line_cands:
        return None
    max_da = max(c[1] for c in line_cands)
    # Prefer matching-height lines ONLY among lines that carry meaningful direct ink (>= 35% of max),
    # so a 1-dot dust line never beats a tall headline whose cluster grabbed a stray speck.
    best_line_idx = max(
        line_cands,
        key=lambda c: (c[0] if c[1] >= max(1.0, 0.35 * max_da) else 0, c[1], c[2], c[3]),
    )[4]

    tgt_ly0, tgt_ly1, tgt_units = lines[best_line_idx]
    tgt_lh = max(1, tgt_ly1 - tgt_ly0)
    # Track vertical neighbours (other lines overlapping our horizontal window) so AA collar never spills.
    # Ignore isolated tiny scanner dust specks (< 35% of target line height) so edge noise inside the
    # user selection never blocks erasure.
    above_line_y1: int | None = None
    below_line_y0: int | None = None
    for li, (ly0, ly1, lunits) in enumerate(lines):
        if li == best_line_idx:
            continue
        if (
            (ly1 - ly0) < max(4, int(round(0.35 * tgt_lh)))
            and len(lunits) <= 2
            and max((u[2] - u[0] for u in lunits), default=0) < 0.8 * lh_px
        ):
            continue
        if not any(u[2] > ux0 - max_drift_x and u[0] < ux1 + max_drift_x for u in lunits):
            continue
        if ly1 <= tgt_ly0:
            above_line_y1 = ly1 if above_line_y1 is None else max(above_line_y1, ly1)
        elif ly0 >= tgt_ly1:
            below_line_y0 = ly0 if below_line_y0 is None else min(below_line_y0, ly0)

    cjk_hint = any(_is_cjk(c) for c in new_text) or (
        bool(orig_in_rect) and any(_is_cjk(cb.char) for _, cb in orig_in_rect)
    )
    cjk_x_ranges: list[tuple[float, float]] | None = None
    if page_chars:
        if orig_in_rect:
            ref_lid = orig_in_rect[0][1].line_id
            line_cbs = [cb for cb in page_chars if cb.line_id == ref_lid]
        else:
            line_cbs = []
            for cb in page_chars:
                cx0_u, cy0_u, cx1_u, cy1_u = uimg.disp_to_upright(cb.bbox_disp)
                if cy1_u > tgt_ly0 - max_drift_y and cy0_u < tgt_ly1 + max_drift_y and cx1_u > sx0 and cx0_u < sx1:
                    line_cbs.append(cb)
        if line_cbs:
            cjk_x_ranges = [
                (uimg.disp_to_upright(cb.bbox_disp)[0], uimg.disp_to_upright(cb.bbox_disp)[2])
                for cb in line_cbs
                if _is_cjk(cb.char)
            ]
    opt_words, line_ink_h, line_med_syl_w, line_full_bot = _segment_line_words_and_syllables(
        tgt_units, labels, sx0, sy0, lh_px, cjk_hint=cjk_hint, cjk_x_ranges=cjk_x_ranges,
    )
    if not opt_words:
        return None

    # Select optical word(s) corresponding to [ux0, ux1].
    selected_words: list[_OpticalWord] = []
    for ow in opt_words:
        ov_x = max(0, min(ow.x1, ux1) - max(ow.x0, ux0))
        if ov_x <= 0:
            continue
        ov_frac_w = ov_x / max(1.0, float(ow.w))
        wc = 0.5 * (ow.x0 + ow.x1)
        # Never grab tiny neighbouring punctuation barely grazed by a drifted edge.
        if ow.w < 0.35 * lh_px and not (ux0 <= wc <= ux1) and ov_frac_w < 0.65:
            continue
        if (
            ov_frac_w >= 0.42
            or (ux0 <= wc <= ux1)
            or (ow.x0 >= ux0 - max_drift_x and ow.x1 <= ux1 + max_drift_x and ov_x >= 0.30 * min(ow.w, rw))
        ):
            selected_words.append(ow)

    # Extreme drift on a narrow 1-char word where [ux0, ux1] missed the glyph completely:
    # pick the single nearest optical word strictly inside the drift window.
    if not selected_words:
        box_cx = 0.5 * (ux0 + ux1)
        near_cands = [
            ow for ow in opt_words
            if ow.x0 >= ux0 - max_drift_x and ow.x1 <= ux1 + max_drift_x
        ]
        if near_cands:
            selected_words = [min(near_cands, key=lambda ow: abs(0.5 * (ow.x0 + ow.x1) - box_cx))]
        else:
            # Fallback: any word overlapping [ux0, ux1] at all (e.g. substring inside a long unspaced word).
            ov_cands = [ow for ow in opt_words if min(ow.x1, ux1) > max(ow.x0, ux0)]
            if not ov_cands:
                return None
            selected_words = [max(ov_cands, key=lambda ow: min(ow.x1, ux1) - max(ow.x0, ux0))]

    # Resolve whole-word vs intentional substring selection.
    orig_ids = {idx_c for idx_c, _ in (orig_in_rect or ())}
    unselected_same_line: list[tuple[float, float]] = []
    if page_chars and orig_in_rect:
        ref_lid = orig_in_rect[0][1].line_id
        for idx_c, cb in enumerate(page_chars):
            if idx_c in orig_ids or cb.line_id != ref_lid:
                continue
            cx0_u, _, cx1_u, _ = uimg.disp_to_upright(cb.bbox_disp)
            unselected_same_line.append((cx0_u, cx1_u))

    chosen_syls: list[_OpticalSyllable] = []
    for ow in selected_words:
        whole_word_count_match = (
            len(selected_words) == 1
            and bool(orig_in_rect)
            and len(ow.syllables) == len(orig_in_rect)
            and not any(
                ux_a >= ow.x0 - 2 and ux_b <= ow.x1 + 2 and (ux_b <= ux0 + 2 or ux_a >= ux1 - 2)
                for ux_a, ux_b in unselected_same_line
            )
        )
        protrudes_far = (
            ow.x0 < ux0 - int(round(1.6 * max_drift_x))
            or ow.x1 > ux1 + int(round(1.6 * max_drift_x))
            or (
                (ow.x0 < ux0 - max_drift_x or ow.x1 > ux1 + max_drift_x)
                and (
                    ow.w > 1.35 * max(1, rw)
                    or any(
                        min(float(ow.x1), ux_b) - max(float(ow.x0), ux_a) >= 0.45 * max(1.0, ux_b - ux_a)
                        for ux_a, ux_b in unselected_same_line
                    )
                )
            )
        )
        if not whole_word_count_match and protrudes_far:
            # Much wider optical word (e.g. substring "2026" inside "2026년"): snap to overlapping whole syllables.
            sub_syls = [
                s for s in ow.syllables
                if (
                    max(0, min(s.x1, ux1) - max(s.x0, ux0)) >= 0.30 * max(1, s.w)
                    or (
                        max(0, min(s.x1, ux1) - max(s.x0, ux0)) >= 0.20 * max(1, s.w)
                        and s.x0 >= ux0 - max_drift_x
                        and s.x1 <= ux1 + max_drift_x
                    )
                )
            ]
            chosen_syls.extend(sub_syls if sub_syls else list(ow.syllables))
            continue

        # Guard against accidentally swallowing an intentionally unselected trailing/leading glyph
        # (e.g. selecting "2026" inside aligned "2026.") when the selection is cleanly aligned.
        cuts_x0 = any(s.x0 < ux0 < s.x1 for s in ow.syllables)
        cuts_x1 = any(s.x0 < ux1 < s.x1 for s in ow.syllables)
        if (
            not cuts_x0
            and not cuts_x1
            and orig_in_rect
            and unselected_same_line
            and len(ow.syllables) > len(orig_in_rect)
        ):
            filtered_syls: list[_OpticalSyllable] = []
            for s in ow.syllables:
                ov_in = max(0, min(s.x1, ux1) - max(s.x0, ux0))
                if ov_in >= 0.50 * max(1, s.w):
                    filtered_syls.append(s)
                    continue
                claimed_outside = any(
                    max(0.0, min(float(s.x1), ux_b) - max(float(s.x0), ux_a)) >= 0.65 * max(1.0, float(s.w))
                    for ux_a, ux_b in unselected_same_line
                )
                if not claimed_outside:
                    filtered_syls.append(s)
            chosen_syls.extend(filtered_syls if filtered_syls else list(ow.syllables))
        else:
            chosen_syls.extend(ow.syllables)

    # Also recover individual syllables that sit >= 65% inside [ux0, ux1] inside an unselected
    # neighbouring optical word (e.g. '16)' where wide inter-digit gap merged '6' with ')' outside ux1).
    selected_word_set = set(selected_words)
    chosen_syl_seen = set(chosen_syls)
    for ow in opt_words:
        if ow in selected_word_set or min(ow.x1, ux1) <= max(ow.x0, ux0):
            continue
        for s in ow.syllables:
            if s in chosen_syl_seen:
                continue
            ov_s = max(0, min(s.x1, ux1) - max(s.x0, ux0))
            if ov_s < 0.65 * max(1, s.w):
                continue
            if any(
                max(0.0, min(float(s.x1), ux_b) - max(float(s.x0), ux_a)) >= 0.65 * max(1.0, float(s.w))
                for ux_a, ux_b in unselected_same_line
            ):
                continue
            chosen_syls.append(s)
            chosen_syl_seen.add(s)

    if not chosen_syls:
        return None

    chosen_syls.sort(key=lambda s: s.x0)

    # Clean floating salt-and-pepper dust specks and outlier tall border/frame/barcode bars
    # out of `chosen_syls` so noisy scans never blow up `ink_y0..ink_y1`, erase bounds, or metrics.
    if len(chosen_syls) >= 2:
        sel_h_chk = max(float(rh), 10.0)
        pre_span_w = max(1, max(s.x1 for s in chosen_syls) - min(s.x0 for s in chosen_syls))
        # Compute robust median glyph height from real glyph-sized syllables (immune both to
        # dozens of tiny dust speckles AND to an oversized sel_h that includes a vertical border bar).
        non_tiny_all = [s for s in chosen_syls if s.h >= max(5, int(round(0.35 * sel_h_chk))) or s.w >= max(5, int(round(0.35 * sel_h_chk)))]
        if len(non_tiny_all) < 2:
            non_tiny_all = [s for s in chosen_syls if s.h >= max(4, int(round(0.20 * sel_h_chk))) or s.w >= max(4, int(round(0.20 * sel_h_chk)))]
        in_range = [s for s in non_tiny_all if float(s.h) <= 1.45 * sel_h_chk]
        ref_pool = non_tiny_all if len(non_tiny_all) >= 3 else in_range
        if len(ref_pool) >= 2:
            med_main_h = float(np.median([float(s.h) for s in ref_pool]))
            # Anchor main vertical band to syllables near med_main_h (ignoring tall border bars).
            body_syls = [s for s in ref_pool if 0.45 * med_main_h <= float(s.h) <= 1.45 * med_main_h] or ref_pool
            main_y0 = min(s.y0 for s in body_syls)
            main_y1 = max(s.y1 for s in body_syls)
            cleaned_syls: list[_OpticalSyllable] = []
            for s in chosen_syls:
                # 1. Drop tiny floating dust specks & short off-band noise fragments above/below the glyph band.
                is_tiny = s.h <= max(4, int(round(0.22 * med_main_h))) and s.w <= max(4, int(round(0.22 * med_main_h)))
                is_off_smudge = s.h <= max(6, int(round(0.45 * med_main_h))) and ((s.y1 < main_y0 - 2) or (s.y0 > main_y1 + 2))
                off_band = (s.y1 < main_y0 - 1) or (s.y0 > main_y1 + 1)
                if (is_tiny and (off_band or s.x1 <= ux0 or s.x0 >= ux1)) or is_off_smudge:
                    over_stem = any(
                        m is not s
                        and m.h >= 0.40 * med_main_h
                        and m.w <= 0.55 * med_main_h
                        and max(0, min(s.x1, m.x1) - max(s.x0, m.x0)) >= 0.5 * max(1, s.w)
                        and 0 <= m.y0 - s.y1 <= max(4, int(round(0.35 * med_main_h)))
                        for m in body_syls
                    )
                    if not over_stem:
                        continue
                # 2. Drop outlier tall border/frame/barcode bars (either thin vertical bars, or
                #    > 2.05x median height at an edge / extending outside [uy0, uy1]), while NEVER
                #    dropping a wide small-caps/drop-cap initial letter like 'Q' in 'QUERIES'.
                is_thin_bar = float(s.w) <= 0.35 * float(max(1, s.h))
                if (float(s.h) > 2.05 * med_main_h or (is_thin_bar and float(s.h) > 1.55 * med_main_h)) and (
                    s.x0 <= ux0 + 2
                    or s.x1 >= ux1 - 2
                    or s.y0 < uy0 - max(4, int(round(0.22 * sel_h_chk)))
                    or s.y1 > uy1 + max(4, int(round(0.22 * sel_h_chk)))
                ):
                    continue
                cleaned_syls.append(s)
            if cleaned_syls:
                post_span_w = max(s.x1 for s in cleaned_syls) - min(s.x0 for s in cleaned_syls)
                if post_span_w >= 0.50 * min(pre_span_w, rw):
                    chosen_syls = cleaned_syls
                elif not orig_in_rect and any(float(s.h) > 1.65 * sel_h_chk for s in chosen_syls):
                    # Majority of the word is fused with a tall frame/border -> keep caller's box cleanly.
                    return None

    ink_x0 = min(s.x0 for s in chosen_syls)
    ink_y0 = min(s.y0 for s in chosen_syls)
    ink_x1 = max(s.x1 for s in chosen_syls)
    ink_y1 = max(s.y1 for s in chosen_syls)

    # Guard against adjacent-line/handwriting/frame ink merged into `chosen_syls` that blows up
    # vertical height far beyond the user's box (e.g. handwriting below 'RICHARD' or stamp border).
    if not orig_in_rect and len(chosen_syls) >= 2 and (ink_y1 - ink_y0) > max(18, int(round(1.55 * rh))):
        in_band_syls = [
            s for s in chosen_syls
            if (
                max(0, min(s.y1, uy1 + 2) - max(s.y0, uy0 - 2)) >= 0.45 * max(1, min(s.h, rh))
                and not (s.h > 1.75 * float(max(1, rh)) and len(chosen_syls) >= 5)
            )
        ]
        if in_band_syls and len(in_band_syls) < len(chosen_syls):
            chosen_syls = in_band_syls
            ink_x0 = min(s.x0 for s in chosen_syls)
            ink_y0 = min(s.y0 for s in chosen_syls)
            ink_x1 = max(s.x1 for s in chosen_syls)
            ink_y1 = max(s.y1 for s in chosen_syls)
    if not orig_in_rect and len(chosen_syls) == 1 and (ink_y1 - ink_y0) > max(18, int(round(1.65 * rh))):
        return None

    # Locate nearest unselected neighbour on the same line (left and right) to bound AA padding.
    chosen_set = set(chosen_syls)
    all_line_syls = [s for ow in opt_words for s in ow.syllables if s not in chosen_set]
    left_nbs = [s.x1 for s in all_line_syls if s.x1 <= ink_x0]
    right_nbs = [s.x0 for s in all_line_syls if s.x0 >= ink_x1]
    nb_left_x1 = max(left_nbs) if left_nbs else None
    nb_right_x0 = min(right_nbs) if right_nbs else None

    aa_pad = 0 if uimg.bilevel else (1 if line_ink_h < 36.0 else 2)
    erase_x0 = max(0, ink_x0 - aa_pad)
    erase_x1 = min(img_w, ink_x1 + aa_pad)
    erase_y0 = max(0, ink_y0 - aa_pad)
    erase_y1 = min(img_h, ink_y1 + aa_pad)
    # Catch 1-LSB antialiased halo pixels right outside `aa_pad` on smooth/flat backdrops so
    # strict zero-residue checks never see a surviving 1-level fringe row or column.
    if not uimg.bilevel and dark.size > 0:
        max_ext = aa_pad + 2
        while erase_x0 > max(0, ink_x0 - max_ext):
            rx = (erase_x0 - 1) - sx0
            ry0_d, ry1_d = max(0, erase_y0 - sy0), min(dark.shape[0], erase_y1 - sy0)
            if 0 <= rx < dark.shape[1] and ry1_d > ry0_d and float(dark[ry0_d:ry1_d, rx].max()) > 0.5:
                erase_x0 -= 1
            else:
                break
        while erase_x1 < min(img_w, ink_x1 + max_ext):
            rx = erase_x1 - sx0
            ry0_d, ry1_d = max(0, erase_y0 - sy0), min(dark.shape[0], erase_y1 - sy0)
            if 0 <= rx < dark.shape[1] and ry1_d > ry0_d and float(dark[ry0_d:ry1_d, rx].max()) > 0.5:
                erase_x1 += 1
            else:
                break
        while erase_y0 > max(0, ink_y0 - max_ext):
            ry = (erase_y0 - 1) - sy0
            rx0_d, rx1_d = max(0, erase_x0 - sx0), min(dark.shape[1], erase_x1 - sx0)
            if 0 <= ry < dark.shape[0] and rx1_d > rx0_d and float(dark[ry, rx0_d:rx1_d].max()) > 0.5:
                erase_y0 -= 1
            else:
                break
        while erase_y1 < min(img_h, ink_y1 + max_ext):
            ry = erase_y1 - sy0
            rx0_d, rx1_d = max(0, erase_x0 - sx0), min(dark.shape[1], erase_x1 - sx0)
            if 0 <= ry < dark.shape[0] and rx1_d > rx0_d and float(dark[ry, rx0_d:rx1_d].max()) > 0.5:
                erase_y1 += 1
            else:
                break

    # Strictly clamp erase box away from any horizontal or vertical neighbour ink & its AA halo.
    if nb_left_x1 is not None:
        gap_l = ink_x0 - nb_left_x1
        guard_l = max(1, min(3, gap_l // 2)) if gap_l >= 2 else 0
        erase_x0 = max(erase_x0, min(ink_x0, nb_left_x1 + guard_l))
    if nb_right_x0 is not None:
        gap_r = nb_right_x0 - ink_x1
        guard_r = max(1, min(3, gap_r // 2)) if gap_r >= 2 else 0
        erase_x1 = min(erase_x1, max(ink_x1, nb_right_x0 - guard_r))
    if above_line_y1 is not None:
        gap_t = ink_y0 - above_line_y1
        guard_t = max(1, min(3, gap_t // 2)) if gap_t >= 2 else 0
        erase_y0 = max(erase_y0, min(ink_y0, above_line_y1 + guard_t))
    if below_line_y0 is not None:
        gap_b = below_line_y0 - ink_y1
        guard_b = max(1, min(3, gap_b // 2)) if gap_b >= 2 else 0
        erase_y1 = min(erase_y1, max(ink_y1, below_line_y0 - guard_b))

    # Detect whether the input box drifted or intruded into neighbours along each axis independently.
    # Also detect 1-px antialiased fringe leaking outside an ink-grazing edge.
    aa_thr = max(14.0, min(40.0, 0.12 * peak))
    def _has_outer_aa_x(edge_x: int, step: int) -> bool:
        if uimg.bilevel:
            return False
        rx_edge = edge_x - sx0
        ry_a = max(0, ink_y0 - sy0)
        ry_b = min(dark.shape[0], ink_y1 - sy0)
        if not (0 <= rx_edge < dark.shape[1]) or ry_b <= ry_a:
            return False
        rx_out = rx_edge + step
        if not (0 <= rx_out < dark.shape[1]):
            return False
        return bool((dark[ry_a:ry_b, rx_out] > aa_thr).any())

    def _has_outer_aa_y(edge_y: int, step: int) -> bool:
        if uimg.bilevel:
            return False
        ry_edge = edge_y - sy0
        rx_a = max(0, ink_x0 - sx0)
        rx_b = min(dark.shape[1], ink_x1 - sx0)
        if not (0 <= ry_edge < dark.shape[0]) or rx_b <= rx_a:
            return False
        ry_out = ry_edge + step
        if not (0 <= ry_out < dark.shape[0]):
            return False
        return bool((dark[ry_out, rx_a:rx_b] > aa_thr).any())

    aa_leak_l = (ink_x0 == ux0) and _has_outer_aa_x(ux0, -1) and (nb_left_x1 is None or ux0 - 1 > nb_left_x1)
    aa_leak_r = (ink_x1 == ux1) and _has_outer_aa_x(ux1 - 1, 1) and (nb_right_x0 is None or ux1 + 1 < nb_right_x0)
    aa_leak_t = (ink_y0 == uy0) and _has_outer_aa_y(uy0, -1) and (above_line_y1 is None or uy0 - 1 > above_line_y1)
    aa_leak_b = (ink_y1 == uy1) and _has_outer_aa_y(uy1 - 1, 1) and (below_line_y0 is None or uy1 + 1 < below_line_y0)

    if uimg.bilevel and allow_bilevel_snap and raw_px_bounds is not None:
        rx0_raw, ry0_raw, rx1_raw, ry1_raw = raw_px_bounds
        # Snap whenever a connected glyph component extends past the user rect's pixel bounds
        # so 1-2 px of old ink at tight OCR edges never survives as residual old ink.
        drifted_x = (
            (ink_x0 < rx0_raw)
            or (ink_x1 > rx1_raw)
            or (nb_left_x1 is not None and nb_left_x1 >= ux0)
            or (nb_right_x0 is not None and nb_right_x0 <= ux1)
        )
        drifted_y = (
            (ink_y0 < ry0_raw)
            or (ink_y1 > ry1_raw)
            or (above_line_y1 is not None and above_line_y1 >= uy0)
            or (below_line_y0 is not None and below_line_y0 <= uy1)
        )
    else:
        drifted_x = (
            (ink_x0 < ux0)
            or (ink_x1 > ux1)
            or aa_leak_l
            or aa_leak_r
            or (nb_left_x1 is not None and nb_left_x1 >= ux0)
            or (nb_right_x0 is not None and nb_right_x0 <= ux1)
        )
        drifted_y = (
            (ink_y0 < uy0)
            or (ink_y1 > uy1)
            or aa_leak_t
            or aa_leak_b
            or (above_line_y1 is not None and above_line_y1 >= uy0)
            or (below_line_y0 is not None and below_line_y0 <= uy1)
        )

    if drifted_x:
        work_x0, work_x1 = erase_x0, erase_x1
    else:
        work_x0, work_x1 = ux0, ux1
        if raw_px_bounds is not None:
            # Expand up to the strictly-inside-rect pixel edges when ink or faint AA halo sits in
            # the 0.5 pt raster_selection inset (zero pixels outside the user rect are touched).
            pad_in = 0 if (uimg.bilevel and allow_bilevel_snap) else 1
            in_x0 = max(0, raw_px_bounds[0] + pad_in)
            in_x1 = min(img_w, raw_px_bounds[2] - pad_in)
            if in_x0 < work_x0 and erase_x0 < work_x0:
                work_x0 = max(in_x0, erase_x0)
            if in_x1 > work_x1 and erase_x1 > work_x1:
                work_x1 = min(in_x1, erase_x1)
        erase_x0 = max(work_x0, erase_x0)
        erase_x1 = min(work_x1, erase_x1)

    if drifted_y:
        work_y0, work_y1 = erase_y0, erase_y1
        if uimg.bilevel and allow_bilevel_snap and raw_px_bounds is not None:
            # Do not abandon stray top/bottom edge ink pixels strictly inside raw_px_bounds
            # when only the opposite edge drifted; neighbor rows are still trimmed below.
            in_y0 = max(0, raw_px_bounds[1])
            in_y1 = min(img_h, raw_px_bounds[3])
            if in_y0 < work_y0 and (above_line_y1 is None or above_line_y1 < in_y0):
                if (uimg.upright[max(in_y0, work_y0 - 2):work_y0, work_x0:work_x1, 0] < 128).any():
                    work_y0 = in_y0
                    erase_y0 = min(erase_y0, in_y0)
            if in_y1 > work_y1 and (below_line_y0 is None or below_line_y0 > in_y1):
                if (uimg.upright[work_y1:min(in_y1, work_y1 + 2), work_x0:work_x1, 0] < 128).any():
                    work_y1 = in_y1
                    erase_y1 = max(erase_y1, in_y1)
    else:
        work_y0, work_y1 = uy0, uy1
        # When an oversized caller selection sits well above/below the located word across a clean
        # white paper gutter (>= 3 px), tighten work_y0/work_y1 to erase bounds so distant border
        # rules inside the loose selection are never accidentally erased.
        if uimg.bilevel and allow_bilevel_snap and not orig_in_rect:
            if erase_y0 - work_y0 >= 5 and not (uimg.upright[max(work_y0, erase_y0 - 3):erase_y0, work_x0:work_x1, 0] < 128).any():
                work_y0 = erase_y0
            if work_y1 - erase_y1 >= 5 and not (uimg.upright[erase_y1:min(work_y1, erase_y1 + 3), work_x0:work_x1, 0] < 128).any():
                work_y1 = erase_y1
        if raw_px_bounds is not None:
            pad_in = 0 if (uimg.bilevel and allow_bilevel_snap) else 1
            in_y0 = max(0, raw_px_bounds[1] + pad_in)
            in_y1 = min(img_h, raw_px_bounds[3] - pad_in)
            if in_y0 < work_y0 and (
                erase_y0 < work_y0
                or (
                    uimg.bilevel
                    and allow_bilevel_snap
                    and (above_line_y1 is None or above_line_y1 < in_y0)
                    and (uimg.upright[max(in_y0, work_y0 - 2):work_y0, work_x0:work_x1, 0] < 128).any()
                )
            ):
                work_y0 = in_y0 if (uimg.bilevel and allow_bilevel_snap) else max(in_y0, erase_y0)
            if in_y1 > work_y1 and (
                erase_y1 > work_y1
                or (
                    uimg.bilevel
                    and allow_bilevel_snap
                    and (below_line_y0 is None or below_line_y0 > in_y1)
                    and (uimg.upright[work_y1:min(in_y1, work_y1 + 2), work_x0:work_x1, 0] < 128).any()
                )
            ):
                work_y1 = in_y1 if (uimg.bilevel and allow_bilevel_snap) else min(in_y1, erase_y1)
        erase_y0 = max(work_y0, erase_y0)
        erase_y1 = min(work_y1, erase_y1)

    if uimg.is_mask and allow_bilevel_snap:
        # A component clipped by the search window may be absent from the
        # optical line inventory. Keep other body rows off the erase canvas.
        halo = max(1, ink_y1 - ink_y0)
        top, bottom = max(0, work_y0 - halo), min(img_h, work_y1 + halo)
        occupied = (uimg.upright[top:bottom, work_x0:work_x1, 0] < 128).any(axis=1)
        bands = np.flatnonzero(np.diff(np.pad(occupied, 1))).reshape(-1, 2) + top
        for start, end in bands:
            if end - start < max(2, int(round(0.22 * halo))):
                continue
            if start < work_y0 < end < erase_y0 and (start + end) / 2 < work_y0:
                work_y0 = max(erase_y0 - 2, int((end + erase_y0) // 2))
                drifted_y = True
            elif work_y0 <= start < end < erase_y0 - max(2, int(round(0.15 * halo))):
                work_y0 = max(erase_y0 - 2, int((end + erase_y0) // 2))
                drifted_y = True
            if erase_y1 < start < work_y1 < end and (start + end) / 2 > work_y1:
                work_y1 = min(erase_y1 + 2, int((erase_y1 + start) // 2))
                drifted_y = True
            elif erase_y1 + max(2, int(round(0.15 * halo))) < start < end <= work_y1:
                work_y1 = min(erase_y1 + 2, int((erase_y1 + start) // 2))
                drifted_y = True

    if work_x1 <= work_x0 or work_y1 <= work_y0:
        return None

    if uimg.bilevel and not allow_bilevel_snap:
        # Fixed-rect edit (reflow=False) on a lossless 1-bit scan: stay strictly inside the
        # caller's inward selection bounds so zero exterior samples can change.
        work_x0, work_y0, work_x1, work_y1 = ux0, uy0, ux1, uy1
        erase_x0 = max(work_x0, erase_x0)
        erase_x1 = min(work_x1, erase_x1)
        erase_y0 = max(work_y0, erase_y0)
        erase_y1 = min(work_y1, erase_y1)
        drifted_x = drifted_y = False

    return _LocatedWordInk(
        ink_x0=ink_x0,
        ink_y0=ink_y0,
        ink_x1=ink_x1,
        ink_y1=ink_y1,
        erase_x0=erase_x0,
        erase_y0=erase_y0,
        erase_x1=erase_x1,
        erase_y1=erase_y1,
        work_x0=work_x0,
        work_y0=work_y0,
        work_x1=work_x1,
        work_y1=work_y1,
        drifted_x=drifted_x,
        drifted_y=drifted_y,
        syllables=tuple(chosen_syls),
        line_med_syl_w=line_med_syl_w,
        line_ink_h=line_ink_h,
        line_full_bot=line_full_bot,
        neighbor_left_x1=nb_left_x1,
        neighbor_right_x0=nb_right_x0,
        win_sx0=sx0,
        win_sy0=sy0,
        win_labels=labels,
        win_crop=crop,
        win_darkness=dark,
        win_bg_surface=bg_surface,
        win_paper=paper,
        win_peak=peak,
    )


def _build_line_ink_info(
    uimg: _UprightImage,
    line_items: list[tuple[int, _CharBox]],
    *,
    seed: int = 0,
) -> _LineInkInfo | None:
    """Segment a source line's real ink into whole syllables/words and map hidden chars cleanly."""
    if not line_items or not uimg.axis_aligned or uimg.upright is None:
        return None
    img_w, img_h = uimg.upright_size()
    rects_u = [uimg.disp_to_upright(cb.bbox_disp) for _, cb in line_items]
    lx0 = int(math.floor(min(r[0] for r in rects_u)))
    ly0 = int(math.floor(min(r[1] for r in rects_u)))
    lx1 = int(math.ceil(max(r[2] for r in rects_u)))
    ly1 = int(math.ceil(max(r[3] for r in rects_u)))
    box_hs = [r[3] - r[1] for r in rects_u if (r[3] - r[1]) > 1.0]
    if not box_hs:
        return None
    lh_px = float(np.median(box_hs))
    if lh_px < 4.0:
        return None

    pad_x = max(8, int(round(max(0.55 * lh_px, 8.0 * uimg.sx))))
    pad_y = max(6, int(round(max(0.35 * lh_px, 7.0 * uimg.sy))))
    sx0 = max(0, lx0 - pad_x)
    sy0 = max(0, ly0 - pad_y)
    sx1 = min(img_w, lx1 + pad_x)
    sy1 = min(img_h, ly1 + pad_y)
    if sx1 - sx0 < 4 or sy1 - sy0 < 4:
        return None

    crop, ink, dark, bg_surface, paper, peak = _extract_window_ink(
        uimg, sx0, sy0, sx1, sy1, seed=seed,
    )
    if not ink.any() or peak < 20.0:
        return None

    labels, comps = _extract_glyph_ccs(ink, sx0, sy0, lh_px, drop_outer_y_bleed=True)
    if not comps:
        return None
    units = _group_vertical_units(comps, lh_px)
    if not units:
        return None
    lines = _cluster_horizontal_lines(units, lh_px)
    if not lines:
        return None

    # Pick the horizontal line band best overlapping the line's hidden boxes.
    lcy_ref = 0.5 * (ly0 + ly1)
    best_li = -1
    best_sc: tuple[float, float] = (-1.0, -1e9)
    for li, (by0, by1, lunits) in enumerate(lines):
        area_ov = 0.0
        for u in lunits:
            ovx = max(0, min(u[2], lx1 + pad_x // 2) - max(u[0], lx0 - pad_x // 2))
            ovy = max(0, min(u[3], ly1 + pad_y // 2) - max(u[1], ly0 - pad_y // 2))
            area_ov += float(ovx * ovy)
        sc = (area_ov, -abs(0.5 * (by0 + by1) - lcy_ref))
        if sc > best_sc:
            best_sc = sc
            best_li = li
    if best_li < 0:
        return None

    cjk_hint = any(_is_cjk(cb.char) for _, cb in line_items)
    cjk_x_ranges = [
        (r[0], r[2]) for (_, cb), r in zip(line_items, rects_u) if _is_cjk(cb.char)
    ]
    opt_words, line_ink_h, med_syl_w, line_full_bot = _segment_line_words_and_syllables(
        lines[best_li][2], labels, sx0, sy0, lh_px,
        cjk_hint=cjk_hint, cjk_x_ranges=cjk_x_ranges,
    )
    if not opt_words:
        return None

    all_syls = tuple(s for ow in opt_words for s in ow.syllables)
    # Group hidden line chars by word_id (sorted left-to-right).
    by_word: dict[int, list[tuple[int, _CharBox]]] = {}
    for idx_c, cb in line_items:
        by_word.setdefault(cb.word_id, []).append((idx_c, cb))
    hidden_words: list[tuple[int, list[tuple[int, _CharBox]]]] = []
    for wid, items in by_word.items():
        items.sort(key=lambda it: it[1].bbox_disp.x0)
        hidden_words.append((wid, items))
    hidden_words.sort(key=lambda pair: pair[1][0][1].bbox_disp.x0)

    char_to_syl: dict[int, _OpticalSyllable | None] = {}
    word_mapped: dict[int, bool] = {}
    claimed_ow: set[int] = set()
    max_match_drift = max(8.0, max(0.55 * lh_px, 8.0 * uimg.sx))

    # Case A: Match each hidden word (or adjacent group of split hidden words overlapping the
    # same optical word — e.g. when a corrupted narrow Glyphless char box splits '개인정' + '보'
    # inside optical word '개인정보') 1-to-1 against segmented whole optical syllables.
    hw_best_ow: list[int] = []
    hw_group_ow: list[int] = []
    for wid, hitems in hidden_words:
        hx0 = min(uimg.disp_to_upright(cb.bbox_disp)[0] for _, cb in hitems)
        hx1 = max(uimg.disp_to_upright(cb.bbox_disp)[2] for _, cb in hitems)
        hw_w = max(1.0, hx1 - hx0)
        hcx = 0.5 * (hx0 + hx1)
        best_owi = -1
        best_ow_sc = (-1.0, -1e9)
        best_grp_owi = -1
        best_grp_sc = (-1.0, -1e9)
        for owi, ow in enumerate(opt_words):
            ov = max(0.0, min(float(ow.x1), hx1) - max(float(ow.x0), hx0))
            dist = abs(0.5 * (ow.x0 + ow.x1) - hcx)
            if ov <= 0.0 and dist > max_match_drift:
                continue
            sc = (ov, -dist)
            if ov >= 0.45 * hw_w or (ow.x0 - max_match_drift <= hcx <= ow.x1 + max_match_drift):
                if sc > best_grp_sc:
                    best_grp_sc = sc
                    best_grp_owi = owi
            if ow.x0 < hx0 - max_match_drift * 1.5 or ow.x1 > hx1 + max_match_drift * 1.5:
                continue
            if sc > best_ow_sc:
                best_ow_sc = sc
                best_owi = owi
        hw_best_ow.append(best_owi)
        hw_group_ow.append(best_grp_owi)

    # First try grouping consecutive hidden words that point to the exact same optical word.
    owi_to_hw_indices: dict[int, list[int]] = {}
    for hwi, owi in enumerate(hw_group_ow):
        if owi >= 0:
            owi_to_hw_indices.setdefault(owi, []).append(hwi)
    grouped_mapped_hws: set[int] = set()
    for owi, hwi_list in owi_to_hw_indices.items():
        if len(hwi_list) < 2:
            continue
        ow = opt_words[owi]
        combined_items = [it for hwi in hwi_list for it in hidden_words[hwi][1]]
        comb_hx0 = min(uimg.disp_to_upright(cb.bbox_disp)[0] for _, cb in combined_items)
        comb_hx1 = max(uimg.disp_to_upright(cb.bbox_disp)[2] for _, cb in combined_items)
        if (
            len(combined_items) == len(ow.syllables)
            and all(_is_cjk(cb.char) for _, cb in combined_items)
            and ow.x0 >= comb_hx0 - max_match_drift * 1.5
            and ow.x1 <= comb_hx1 + max_match_drift * 1.5
        ):
            claimed_ow.add(owi)
            for hwi in hwi_list:
                grouped_mapped_hws.add(hwi)
                word_mapped[hidden_words[hwi][0]] = True
            for (idx_c, _), syl in zip(combined_items, ow.syllables):
                char_to_syl[idx_c] = syl

    for hwi, (wid, hitems) in enumerate(hidden_words):
        if hwi in grouped_mapped_hws:
            continue
        best_owi = hw_best_ow[hwi]
        if best_owi >= 0 and best_owi not in claimed_ow:
            ow = opt_words[best_owi]
            if len(ow.syllables) == len(hitems):
                claimed_ow.add(best_owi)
                word_mapped[wid] = True
                for (idx_c, _), syl in zip(hitems, ow.syllables):
                    char_to_syl[idx_c] = syl
                continue

        # No 1-to-1 optical-word syllable match: match individual chars ONLY when the hidden char
        # box is whole (not a partial narrow box) and maps unambiguously to a single syllable.
        word_mapped[wid] = False
        cjk_ws = [uimg.disp_to_upright(cb.bbox_disp)[2] - uimg.disp_to_upright(cb.bbox_disp)[0]
                  for _, cb in hitems if _is_cjk(cb.char)]
        word_has_corrupt_cjk_boxes = bool(cjk_ws) and med_syl_w > 0.0 and (
            min(cjk_ws) < 0.70 * med_syl_w or (max(cjk_ws) / max(min(cjk_ws), 1.0) > 1.55)
        )
        for idx_c, cb in hitems:
            cx0_u, _, cx1_u, _ = uimg.disp_to_upright(cb.bbox_disp)
            cw_u = max(1.0, cx1_u - cx0_u)
            if _is_cjk(cb.char) and (word_has_corrupt_cjk_boxes or (med_syl_w > 0.0 and cw_u < 0.70 * med_syl_w)):
                char_to_syl[idx_c] = None
                continue
            # Find unique whole syllable overlapping this char box cleanly.
            ov_syls = [
                (max(0.0, min(float(s.x1), cx1_u) - max(float(s.x0), cx0_u)), s)
                for s in all_syls
            ]
            ov_syls = [(ov, s) for ov, s in ov_syls if ov > 0.0]
            ov_syls.sort(key=lambda p: -p[0])
            if not ov_syls:
                char_to_syl[idx_c] = None
                continue
            top_ov, top_s = ov_syls[0]
            sec_ov = ov_syls[1][0] if len(ov_syls) > 1 else 0.0
            if (
                top_ov >= 0.55 * min(float(top_s.w), cw_u)
                and sec_ov < 0.30 * cw_u
                and (_is_cjk(cb.char) or top_s.w <= max(1.65 * cw_u, 1.05 * line_ink_h))
            ):
                char_to_syl[idx_c] = top_s
            else:
                char_to_syl[idx_c] = None

    # Fallback: if a single-span unspaced line matched globally 1-to-1 with all syllables on the line,
    # recover clean 1-to-1 mapping across the line!
    all_line_sorted = sorted(line_items, key=lambda it: it[1].bbox_disp.x0)
    if (
        len(all_syls) == len(all_line_sorted)
        and any(not word_mapped.get(wid, False) for wid, _ in hidden_words)
        and all(_is_cjk(cb.char) for _, cb in all_line_sorted)
    ):
        for (idx_c, cb), syl in zip(all_line_sorted, all_syls):
            char_to_syl[idx_c] = syl
            word_mapped[cb.word_id] = True

    cjk_mapped_ws = [
        float(char_to_syl[ic].w)
        for ic, cb in line_items
        if _is_cjk(cb.char) and char_to_syl.get(ic) is not None
    ]
    if cjk_mapped_ws:
        med_syl_w = float(np.median(cjk_mapped_ws))

    # Measure full-height CJK height & true baseline on this source line (excluding short open syllables!).
    full_cjk_hs: list[float] = []
    full_cjk_bots: list[float] = []
    lat_bases: list[float] = []
    for idx_c, cb in line_items:
        syl = char_to_syl.get(idx_c)
        if syl is None:
            continue
        if _is_full_height_cjk(cb.char):
            full_cjk_hs.append(float(syl.h))
            full_cjk_bots.append(float(syl.y1))
        elif _is_baseline_anchor(cb.char):
            lat_bases.append(float(syl.y1))

    full_cjk_h = float(np.median(full_cjk_hs)) if full_cjk_hs else line_ink_h
    if lat_bases:
        baseline_px = float(np.median(lat_bases))
    elif full_cjk_bots:
        baseline_px = float(np.median(full_cjk_bots)) - _HANGUL_BELOW_BASELINE * full_cjk_h
    else:
        baseline_px = line_full_bot - (_HANGUL_BELOW_BASELINE * full_cjk_h if cjk_hint else 0.0)

    return _LineInkInfo(
        sx0=sx0,
        sy0=sy0,
        labels=labels,
        crop=crop,
        darkness=dark,
        bg_surface=bg_surface,
        paper=paper,
        words=tuple(opt_words),
        all_syllables=all_syls,
        med_syl_w_px=med_syl_w,
        full_cjk_h_px=full_cjk_h,
        baseline_px=baseline_px,
        line_ink_h=line_ink_h,
        char_to_syllable=char_to_syl,
        word_mapped=word_mapped,
    )


@dataclass(frozen=True)
class _RightCluster:
    """One same-line ink word/cluster to the right of the edited word (ephemeral)."""

    x0: int
    y0: int
    x1: int
    y1: int


@dataclass(frozen=True)
class _RightLineLayout:
    """Free-space and same-line suffix layout to the right of ``orig_ux1`` (ephemeral)."""

    hard_limit_x: int
    direct_free_x: int
    clusters: tuple[_RightCluster, ...]
    band_y0: int
    band_y1: int
    word_gap_px: int


def _extract_clean_gutter_rows(
    uimg: _UprightImage,
    sx0: int,
    y_edge: int,
    sx1: int,
    direction: int,
    max_rows: int,
    target_contrast: float,
) -> tuple[np.ndarray, int, int]:
    """Scan outward from ``y_edge`` (``-1`` up, ``+1`` down), stopping before adjacent-line ink.

    Returns ``(rows_in_image_order, y0, y1)`` with shape ``(R, sx1 - sx0, C)`` float32.
    """
    _, img_h = uimg.upright_size()
    if sx1 <= sx0 or max_rows <= 0:
        return np.empty((0, max(0, sx1 - sx0), uimg.work.shape[2]), dtype=np.float32), y_edge, y_edge
    if direction < 0:
        y0 = max(0, y_edge - max_rows)
        y1 = max(0, min(img_h, y_edge))
        if y1 <= y0:
            return np.empty((0, sx1 - sx0, uimg.work.shape[2]), dtype=np.float32), y0, y1
        raw = uimg.crop_upright(sx0, y0, sx1, y1).astype(np.float32)
        outward = raw[::-1]  # index 0 is closest to the target line
    else:
        y0 = max(0, min(img_h, y_edge))
        y1 = min(img_h, y_edge + max_rows)
        if y1 <= y0:
            return np.empty((0, sx1 - sx0, uimg.work.shape[2]), dtype=np.float32), y0, y1
        raw = uimg.crop_upright(sx0, y0, sx1, y1).astype(np.float32)
        outward = raw

    n_rows, sw = outward.shape[:2]
    if n_rows <= 1 or sw < 4:
        return raw, y0, y1

    spike_thr = max(30.0, min(65.0, 0.30 * target_contrast)) if target_contrast > 25.0 else 34.0

    def _diag_min_diff(row_a: np.ndarray, row_b: np.ndarray) -> np.ndarray:
        best = np.max(np.abs(row_a - row_b), axis=1)
        for sh in (-2, -1, 1, 2):
            if abs(sh) >= sw:
                continue
            d = np.full(sw, 999.0, dtype=np.float32)
            if sh > 0:
                d[sh:] = np.max(np.abs(row_a[sh:] - row_b[:-sh]), axis=1)
                d[:sh] = best[:sh]
            else:
                k = -sh
                d[:-k] = np.max(np.abs(row_a[:-k] - row_b[k:]), axis=1)
                d[-k:] = best[-k:]
            best = np.minimum(best, d)
        return best

    # If the very first row grazes a descender/ascender of the target line while row 1 is cleaner, skip row 0.
    start_idx = 0
    if n_rows >= 3:
        d01 = _diag_min_diff(outward[0], outward[1])
        d12 = _diag_min_diff(outward[1], outward[2])
        s01 = float(np.percentile(d01, 98) - np.percentile(d01, 50))
        s12 = float(np.percentile(d12, 98) - np.percentile(d12, 50))
        if s01 > spike_thr and s12 <= 0.6 * spike_thr:
            start_idx = 1

    keep_end = start_idx + 1
    prev = outward[start_idx]
    for i in range(start_idx + 1, n_rows):
        dd = _diag_min_diff(outward[i], prev)
        spread = float(np.percentile(dd, 98) - np.percentile(dd, 50))
        if spread > spike_thr:
            break
        keep_end = i + 1
        prev = outward[i]

    kept = outward[start_idx:keep_end]
    if direction < 0:
        kept_img = kept[::-1]
        ky0 = y1 - keep_end
        ky1 = y1 - start_idx
        return kept_img, ky0, ky1
    return kept, y0 + start_idx, y0 + keep_end


def _detect_collar_vert_stripes(
    uimg: _UprightImage,
    ux0: int,
    uy0: int,
    ux1: int,
    uy1: int,
    line_h: int,
    target_contrast: float,
) -> tuple[bool, float]:
    """Detect whether the target word's own clean background has repeating vertical stripes."""
    img_w, img_h = uimg.upright_size()
    pad_x = max(24, line_h)
    sx0 = max(0, ux0 - pad_x)
    sx1 = min(img_w, ux1 + pad_x)
    if sx1 - sx0 < 24:
        return False, 0.0
    pad_y = max(6, min(20, line_h // 2))
    strips = []
    if uy0 >= 4:
        g_top, _, _ = _extract_clean_gutter_rows(uimg, sx0, uy0, sx1, -1, pad_y, target_contrast)
        if g_top.shape[0] >= 3:
            strips.append(g_top)
    if uy1 + 4 <= img_h:
        g_bot, _, _ = _extract_clean_gutter_rows(uimg, sx0, uy1, sx1, +1, pad_y, target_contrast)
        if g_bot.shape[0] >= 3:
            strips.append(g_bot)
    if not strips:
        return False, 0.0
    cat = np.concatenate(strips, axis=0)
    col_med = np.median(cat, axis=0)  # (W, C)
    w = col_med.shape[0]
    amp = float(np.max(np.percentile(col_med, 95, axis=0) - np.percentile(col_med, 5, axis=0)))
    if amp < 10.0:
        return False, 0.0
    # Check if col_med is periodic along x (vertical stripes) rather than a monotonic gradient or single step.
    max_lag = min(48, w // 2)
    if max_lag < 4:
        return False, 0.0
    var1 = max(
        float(np.mean(np.max(np.abs(col_med[k:] - col_med[:-k]), axis=1)))
        for k in (1, 2, 3, 4) if k < w
    )
    if var1 < 3.0:
        return False, 0.0
    best_err = 1e9
    for lag in range(3, max_lag + 1):
        err = float(np.mean(np.max(np.abs(col_med[lag:] - col_med[:-lag]), axis=1)))
        if err < best_err:
            best_err = err
    if best_err <= min(5.5, 0.25 * var1):
        return True, amp
    return False, 0.0


def _detect_directional_ray(
    strips: list[np.ndarray],
) -> tuple[int, int] | None:
    """Detect a repeating diagonal stripe direction ``(dx, dy)`` in clean gutter strips."""
    valid = [s for s in strips if s.shape[0] >= 4 and s.shape[1] >= 12]
    if not valid:
        return None
    # A genuine striped background varies broadly across the gutter; a flat panel with a
    # localized tall glyph intruding into one edge has p90 - p10 near zero.
    if max(
        float(np.max(np.percentile(s.reshape(-1, s.shape[2]), 90, axis=0)
                     - np.percentile(s.reshape(-1, s.shape[2]), 10, axis=0)))
        for s in valid
    ) < 6.0:
        return None

    def _shift_err(dx: int, dy: int) -> float | None:
        num = 0.0
        den = 0
        ax, ay = abs(dx), abs(dy)
        for s in valid:
            sh, sw = s.shape[:2]
            if sh <= ay + 1 or sw <= ax + 2:
                continue
            ys0 = slice(0, sh - ay) if dy >= 0 else slice(ay, sh)
            ys1 = slice(ay, sh) if dy >= 0 else slice(0, sh - ay)
            xs0 = slice(0, sw - ax) if dx >= 0 else slice(ax, sw)
            xs1 = slice(ax, sw) if dx >= 0 else slice(0, sw - ax)
            step_x = max(1, (sw - ax) // 128)
            a = s[ys0, xs0][:, ::step_x]
            b = s[ys1, xs1][:, ::step_x]
            d = np.max(np.abs(a - b), axis=2)
            num += float(np.minimum(d, 64.0).sum())
            den += d.size
        return (num / den) if den else None

    best: tuple[float, int, int] | None = None
    for dx, dy in ((1, -1), (1, 1), (2, -1), (1, -2), (2, 1), (1, 2)):
        along = _shift_err(dx, dy)
        perps = [e for k in (1, 2, 4) if (e := _shift_err(-k * dy, k * dx)) is not None]
        perp = max(perps) if perps else None
        if along is None or perp is None or perp < 3.0:
            continue
        if along > min(5.5, 0.25 * perp):
            continue
        ratio = along / perp
        if best is None or ratio < best[0]:
            best = (ratio, dx, dy)
    return (best[1], best[2]) if best is not None else None


def _sanitize_gutter_rows(
    top_row: np.ndarray | None,
    bot_row: np.ndarray | None,
    *,
    anchor_bg: np.ndarray | None,
    has_v_stripes: bool,
    has_diag_ray: bool,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Remove localized tall-element intrusion (e.g. an oversized page number extending
    above ``band_y0`` or below ``band_y1``) from gutter background profiles while keeping
    flat panels, smooth gradients, and periodic stripes intact.
    """
    t_out = top_row.copy() if top_row is not None else None
    b_out = bot_row.copy() if bot_row is not None else None
    if t_out is None and b_out is None:
        return t_out, b_out
    sw = t_out.shape[0] if t_out is not None else b_out.shape[0]
    if sw < 4:
        return t_out, b_out

    # 1. Cross-gutter disagreement repair (works for flat, H/V/diag gradients, and vertical stripes):
    #    a tall element on the same baseline sticks into top_row (or bot_row) while the opposite
    #    gutter stays clean background.
    if t_out is not None and b_out is not None and not has_diag_ray:
        diff_tb = t_out - b_out
        exp_diff = np.median(diff_tb, axis=0)
        disagree = np.max(np.abs(diff_tb - exp_diff[None, :]), axis=1) > 24.0
        if disagree.any() and (~disagree).sum() >= max(4, sw // 10):
            t_clean = t_out[~disagree]
            b_clean = b_out[~disagree]
            if has_v_stripes:
                t_lo, t_hi = np.percentile(t_clean, 5, axis=0), np.percentile(t_clean, 95, axis=0)
                b_lo, b_hi = np.percentile(b_clean, 5, axis=0), np.percentile(b_clean, 95, axis=0)
                t_err = np.max(np.maximum(0.0, np.maximum(t_lo[None, :] - t_out, t_out - t_hi[None, :])), axis=1)
                b_err = np.max(np.maximum(0.0, np.maximum(b_lo[None, :] - b_out, b_out - b_hi[None, :])), axis=1)
            else:
                t_med = np.median(t_clean, axis=0)
                b_med = np.median(b_clean, axis=0)
                t_err = np.max(np.abs(t_out - t_med[None, :]), axis=1)
                b_err = np.max(np.abs(b_out - b_med[None, :]), axis=1)
            fix_t = disagree & (t_err > b_err)
            fix_b = disagree & (b_err >= t_err)
            if fix_t.any():
                t_out[fix_t] = np.clip(b_out[fix_t] + exp_diff[None, :], 0.0, 255.0)
            if fix_b.any():
                b_out[fix_b] = np.clip(t_out[fix_b] - exp_diff[None, :], 0.0, 255.0)

    # 2. Single-row / both-row outlier repair for flat panels and smooth gradients (handles
    #    vertically centered tall elements or footers near the bottom edge with only top_row).
    if not has_v_stripes and not has_diag_ray:
        def _clean_1d(row: np.ndarray) -> np.ndarray:
            n_col = row.shape[0]
            head_med = np.median(row[:min(12, n_col)], axis=0)
            if anchor_bg is not None and float(np.max(np.abs(head_med - anchor_bg))) <= 24.0:
                cur = head_med.astype(np.float32).copy()
            elif anchor_bg is not None:
                cur = anchor_bg.astype(np.float32).copy()
            else:
                cur = head_med.astype(np.float32).copy()
            clean = np.zeros(n_col, dtype=bool)
            for ci in range(n_col):
                if float(np.max(np.abs(row[ci] - cur))) <= 20.0:
                    clean[ci] = True
                    cur = 0.85 * cur + 0.15 * row[ci]
            n_clean = int(clean.sum())
            if n_clean == n_col or n_clean < max(6, int(0.18 * n_col)):
                return row
            xs_all = np.arange(n_col, dtype=np.float64)
            xs_c = xs_all[clean]
            # Fit 1D linear trend per channel on clean columns.
            xm = float(xs_c.mean())
            dx = xs_c - xm
            denom = float(np.dot(dx, dx))
            pred = np.empty_like(row, dtype=np.float32)
            for ch_i in range(row.shape[1]):
                yc = row[clean, ch_i].astype(np.float64)
                ym = float(yc.mean())
                slope = float(np.dot(dx, yc - ym)) / denom if denom > 1e-6 else 0.0
                pred[:, ch_i] = np.clip(ym + slope * (xs_all - xm), 0.0, 255.0).astype(np.float32)
            inlier_err = np.max(np.abs(row[clean] - pred[clean]), axis=1)
            if float(np.percentile(inlier_err, 90)) <= 12.0:
                bad = np.max(np.abs(row - pred), axis=1) > 22.0
                if bad.any():
                    out = row.copy()
                    out[bad] = pred[bad]
                    return out
            # Non-linear gentle background: interpolate linearly across outlier gaps from clean neighbors.
            out = row.copy()
            idx_c = np.flatnonzero(clean)
            for ch_i in range(row.shape[1]):
                out[~clean, ch_i] = np.interp(
                    xs_all[~clean], idx_c.astype(np.float64), row[idx_c, ch_i].astype(np.float64)
                ).astype(np.float32)
            return out

        if t_out is not None:
            t_out = _clean_1d(t_out)
        if b_out is not None:
            b_out = _clean_1d(b_out)

    return t_out, b_out


def _scan_line_right_layout(
    uimg: _UprightImage,
    page: pymupdf.Page,
    ux0: int,
    uy0: int,
    ux1: int,
    uy1: int,
    *,
    orig_ink_x1: int | None = None,
    target_bg: np.ndarray | None = None,
    target_ink_color: np.ndarray | None = None,
    target_contrast: float = 0.0,
    pre_erased_patch: np.ndarray | None = None,
    max_right_disp: float | None = None,
    target_em_px: float | None = None,
    target_full_h_px: float | None = None,
    fixed_boxes: tuple[pymupdf.Rect, ...] = (),
    page_inset: float | None = None,
) -> _RightLineLayout:
    """Inspect the local background and same-line ink to the right of ``ux1``.

    Free space is any region whose pixels match the local background model (flat dark
    panels, light paper, diagonal/horizontal/vertical stripes, or gradients) with no
    ink, stopping at vector/pixel vertical rules, strong panel edges, contrast collapse,
    non-text graphics, separate non-run elements (different size, different colour, or
    large gap, keeping >= 0.6 em safe gap), or the page margin.
    """
    img_w, img_h = uimg.upright_size()
    line_h = max(8, uy1 - uy0)
    em_px = max(float(line_h), float(target_em_px or 0.0))
    ref_full_h = max(float(target_full_h_px or 0.0), float(line_h), 6.0)
    rect_disp = uimg.upright_to_disp_rect(ux0, uy0, ux1, uy1)
    eff_page_margin = (
        min(PAGE_MARGIN_PT, max(6.0, 0.03 * float(page.rect.width)))
        if float(page.rect.width) < 380.0 and float(page.rect.height) > 1.5 * float(page.rect.width)
        else PAGE_MARGIN_PT
    )
    if page_inset is not None:
        eff_page_margin = page_inset
    if uimg.m_d2u.a < 0:  # mirrored view used to inspect preceding words
        margin_right_disp = min(rect_disp.x0, eff_page_margin)
    else:
        margin_right_disp = max(rect_disp.x1, float(page.rect.width) - eff_page_margin)
        if max_right_disp is not None:
            margin_right_disp = min(margin_right_disp, max(rect_disp.x1, float(max_right_disp)))
    margin_x_px, _, _, _ = uimg.disp_to_upright(
        pymupdf.Rect(margin_right_disp, rect_disp.y0, margin_right_disp, rect_disp.y1)
    )
    margin_limit_x = min(img_w - 1, max(ux1, int(math.floor(margin_x_px))))
    limit_x = margin_limit_x
    rule_pad = max(3, int(round(0.16 * line_h)))
    min_gain = max(3, int(round(0.10 * line_h)))
    word_gap = max(4, int(round(0.32 * line_h)))
    safe_gap = max(word_gap, int(math.ceil(0.60 * em_px)) + 2)
    ymid = 0.5 * (uy0 + uy1)
    ref_ink_x1 = ux1 if orig_ink_x1 is None else min(ux1, orig_ink_x1)

    if limit_x <= ux1 + 2:
        return _RightLineLayout(ux1, ux1, (), uy0, uy1, word_gap)

    hard_barrier_hit = False

    for box in fixed_boxes:
        x0, y0, x1, y1 = uimg.disp_to_upright(box)
        if x0 <= ux0 + 2 and x1 >= ux1 - 2:
            continue
        if y0 < uy1 and uy0 < y1 and x1 > ux1:
            limit_x = min(limit_x, max(ux1, math.floor(x0) - safe_gap))
            hard_barrier_hit = True

    # 1. Stop at vector vertical rules if present.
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
                    cand = max(ux1, int(round(px0)) - rule_pad)
                    if cand < limit_x:
                        limit_x = cand
                        hard_barrier_hit = True
    except Exception:  # noqa: BLE001
        pass

    if limit_x <= ux1 + 2:
        return _RightLineLayout(ux1, ux1, (), uy0, uy1, word_gap)

    # 1b. On 1-bit MRC masks, photos/illustrations live in the underlying background image
    #     layer rather than the mask itself; stop before any non-paper visual obstacle.
    if uimg.is_mask and limit_x > ux1 + 4:
        try:
            strip_d = uimg.upright_to_disp_rect(ux1, uy0, limit_x, uy1) & page.rect
            ref_d = uimg.upright_to_disp_rect(ux0, uy0, ux1, uy1) & page.rect
            if not strip_d.is_empty and not ref_d.is_empty and strip_d.width >= 2.0 and strip_d.height >= 2.0:
                sc_p = min(1.5, 400.0 / max(strip_d.width, strip_d.height, 1.0))
                mat_p = pymupdf.Matrix(sc_p, sc_p)
                ref_pix = page.get_pixmap(matrix=mat_p, clip=(ref_d + (-2.0, -2.0, 2.0, 2.0)) & page.rect, alpha=False)
                ref_arr = np.frombuffer(ref_pix.samples, np.uint8).reshape(ref_pix.height, ref_pix.width, 3)
                rim_p = np.concatenate([ref_arr[0], ref_arr[-1], ref_arr[:, 0], ref_arr[:, -1]], axis=0)
                paper_rgb = np.median(rim_p, axis=0).astype(np.float32)
                st_pix = page.get_pixmap(matrix=mat_p, clip=strip_d, alpha=False)
                st_arr = np.frombuffer(st_pix.samples, np.uint8).reshape(st_pix.height, st_pix.width, 3).astype(np.float32)
                if uimg.m_d2u.a < 0:
                    st_arr = st_arr[:, ::-1, :]
                # Exclude ink that lives inside the 1-bit mask itself (pushable text words!);
                # only pixels contrasting in the underlying MRC background layer are photo/graphic obstacles.
                m_strip = uimg.crop_upright(ux1, uy0, limit_x, uy1)
                m_ink_u8 = ((m_strip[..., 0] < 128).astype(np.uint8) * 255)
                m_small = cv2.resize(m_ink_u8, (st_arr.shape[1], st_arr.shape[0]), interpolation=cv2.INTER_AREA) > 10
                m_small = cv2.dilate(m_small.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                col_dev = (np.max(np.abs(st_arr - paper_rgb), axis=2) > 34.0) & (~m_small)
                # Sustained background obstacle (photo/graphic/dark box spanning >= 45% of line band).
                hit_cols = np.flatnonzero(col_dev.mean(axis=0) >= 0.45)
                if hit_cols.size >= 2:
                    # Require >= 2 consecutive obstacle columns so stray scan specks are ignored.
                    runs_h = np.where(np.diff(hit_cols) == 1)[0]
                    if runs_h.size:
                        c0 = int(hit_cols[int(runs_h[0])])
                        obs_x_px = ux1 + int(math.floor(c0 * (limit_x - ux1) / max(st_arr.shape[1], 1)))
                        cand = max(ux1, obs_x_px - safe_gap)
                        if cand < limit_x:
                            limit_x = cand
                            hard_barrier_hit = True
        except Exception:  # noqa: BLE001
            pass

    if limit_x <= ux1 + 2:
        return _RightLineLayout(ux1, ux1, (), uy0, uy1, word_gap)

    # 2. Detect pixel-level vertical cell borders spanning above and below this line
    #    (ignoring repeating vertical stripes already present in the target's collar).
    has_v_stripes, v_stripe_amp = (
        (False, 0.0)
        if uimg.bilevel
        else _detect_collar_vert_stripes(uimg, ux0, uy0, ux1, uy1, line_h, target_contrast)
    )
    ext_y0 = max(0, uy0 - int(round(0.9 * line_h)))
    ext_y1 = min(img_h, uy1 + int(round(0.9 * line_h)))
    if ext_y1 - ext_y0 >= max(16, int(1.4 * line_h)):
        vstrip = uimg.crop_upright(ux1, ext_y0, limit_x, ext_y1)
        mid_rel = int(round(ymid)) - ext_y0
        if uimg.bilevel:
            vink, _, _ = _binarize_upright_crop(vstrip, True)
            vink_w = cv2.dilate(vink.astype(np.uint8), np.ones((1, 3), np.uint8)) > 0
            rule_cols = np.flatnonzero(vink_w.mean(axis=0) >= 0.72)
        else:
            vf = vstrip.astype(np.float32)
            if vf.shape[1] >= 4:
                step_thr = max(36.0, v_stripe_amp + 22.0) if has_v_stripes else 20.0
                step_grad = np.max(np.abs(vf[:, 2:] - vf[:, :-2]), axis=2)
                edge_bin = step_grad >= step_thr
                edge_w = cv2.dilate(edge_bin.astype(np.uint8), np.ones((1, 3), np.uint8)) > 0
                rule_cols = np.flatnonzero(edge_w.mean(axis=0) >= 0.72) + 1
                vink_w = np.pad(edge_w, ((0, 0), (1, 1)))
            else:
                rule_cols = np.array([], dtype=np.int64)
                vink_w = np.zeros(vstrip.shape[:2], dtype=bool)
        if rule_cols.size:
            for c_rel in rule_cols:
                col_ink = vink_w[:, c_rel]
                above = col_ink[:max(1, mid_rel - line_h // 2)].mean() if mid_rel > line_h // 2 else 1.0
                below = col_ink[min(len(col_ink) - 1, mid_rel + line_h // 2):].mean()
                if above >= 0.55 and below >= 0.55:
                    cand = max(ux1, ux1 + int(c_rel) - rule_pad)
                    if cand < limit_x:
                        limit_x = cand
                        hard_barrier_hit = True
                    break

    if limit_x <= ux1 + 2:
        return _RightLineLayout(ux1, ux1, (), uy0, uy1, word_gap)

    # 3. Build clean inter-line gutters above/below [uy0, uy1] and detect panel edges / contrast loss.
    v_pad = max(2, min(14, int(round(0.14 * line_h))))
    band_y0 = max(0, uy0 - v_pad)
    band_y1 = min(img_h, uy1 + v_pad)
    gutter_pad = max(8, min(28, line_h // 2))
    g_top = np.empty((0, limit_x - ux1, uimg.work.shape[2]), dtype=np.float32)
    g_bot = np.empty((0, limit_x - ux1, uimg.work.shape[2]), dtype=np.float32)

    if not uimg.bilevel:
        # Clamp band_y0/band_y1 strictly away from any adjacent-line ink detected via clean gutters.
        g_top_raw, gt_y0, gt_y1 = _extract_clean_gutter_rows(
            uimg, ux1, uy0, limit_x, -1, gutter_pad, target_contrast,
        )
        g_bot_raw, gb_y0, gb_y1 = _extract_clean_gutter_rows(
            uimg, ux1, uy1, limit_x, +1, gutter_pad, target_contrast,
        )
        if g_top_raw.shape[0] >= 1:
            band_y0 = max(band_y0, min(uy0, gt_y0 + 1))
            if gt_y1 - gt_y0 <= 2:
                band_y0 = uy0
        if g_bot_raw.shape[0] >= 1:
            band_y1 = min(band_y1, max(uy1, gb_y1 - 1))
            if gb_y1 - gb_y0 <= 2:
                band_y1 = uy1
        if band_y1 <= band_y0 + 2:
            band_y0, band_y1 = uy0, uy1
        g_top, _, _ = _extract_clean_gutter_rows(
            uimg, ux1, band_y0, limit_x, -1, gutter_pad, target_contrast,
        )
        g_bot, _, _ = _extract_clean_gutter_rows(
            uimg, ux1, band_y1, limit_x, +1, gutter_pad, target_contrast,
        )

        # Panel-edge (strong sustained background shift) & contrast-loss detector.
        sw = limit_x - ux1
        sf_check = uimg.crop_upright(ux1, band_y0, limit_x, band_y1).astype(np.float32)
        bg_parts = [g for g in (g_top, g_bot) if g.shape[0] >= 1]
        bg_col: np.ndarray | None = (
            np.median(np.concatenate(bg_parts, axis=0), axis=0) if bg_parts else None
        )
        t_bg = (
            target_bg.astype(np.float32)
            if target_bg is not None
            else (
                np.median(pre_erased_patch.reshape(-1, sf_check.shape[2]), axis=0).astype(np.float32)
                if pre_erased_patch is not None and pre_erased_patch.size
                else (np.median(bg_col[:min(16, sw)], axis=0).astype(np.float32) if bg_col is not None else None)
            )
        )

        # Check whether target sits inside a tight pill/card whose exterior starts in the gutter.
        tight_card = (
            bg_col is not None
            and t_bg is not None
            and sw >= 8
            and float(np.max(np.abs(np.median(bg_col[:min(12, sw)], axis=0) - t_bg))) >= 35.0
        )

        if tight_card and t_bg is not None and sw >= 10:
            row_diff = np.max(np.abs(sf_check - t_bg[None, None, :]), axis=2)
            col_shift_frac = (row_diff >= 42.0).mean(axis=0)
            col_vstd = sf_check.std(axis=0).max(axis=1)
            solid_ext = (col_shift_frac >= 0.78) & (col_vstd <= 20.0)
            # Require at least 8 consecutive solid exterior columns to distinguish card edge from text ink.
            run_len = 0
            for ci in range(sw):
                if solid_ext[ci]:
                    run_len += 1
                    if run_len >= 8:
                        edge_c = ci - run_len + 1
                        cand = max(ux1, ux1 + edge_c - rule_pad)
                        if cand < limit_x:
                            limit_x = cand
                            hard_barrier_hit = True
                        break
                else:
                    run_len = 0
        elif bg_col is not None and sw >= 16:
            # Sliding left vs right vs far-right background means catch sharp & soft panel edges
            # while ignoring smooth gradients (small local step), periodic stripes (averages out),
            # and tall single-side glyphs (e.g. a big page number sticking into g_top while g_bot stays flat).
            win = max(10, min(24, line_h // 2))
            far_win = max(24, 2 * win)
            bg_pad = np.pad(bg_col, ((win + 1, far_win + 1), (0, 0)), mode="edge")
            csum = np.vstack([np.zeros((1, bg_col.shape[1]), dtype=np.float64), np.cumsum(bg_pad, axis=0, dtype=np.float64)])
            xs_idx = np.arange(sw) + (win + 1)
            left_m = (csum[xs_idx - 1] - csum[xs_idx - win - 1]) / float(win)
            right_m = (csum[xs_idx + win + 1] - csum[xs_idx + 1]) / float(win)
            far_m = (csum[xs_idx + far_win + 1] - csum[xs_idx + 1]) / float(far_win)
            step_mag = np.max(np.abs(right_m - left_m), axis=1)
            far_mag = np.max(np.abs(far_m - left_m), axis=1)
            panel_thresh = max(45.0, v_stripe_amp + 25.0) if has_v_stripes else 45.0
            cand_edges = np.flatnonzero((step_mag >= panel_thresh) & (far_mag >= panel_thresh - 5.0))
            both_gutters = g_top.shape[0] >= 2 and g_bot.shape[0] >= 2
            top_med_pe = np.median(g_top, axis=0) if both_gutters else None
            bot_med_pe = np.median(g_bot, axis=0) if both_gutters else None
            if cand_edges.size:
                for ce in cand_edges:
                    e_i = int(ce)
                    # Ignore col 0..1 where a 1-px grazed edge pixel gets replicated left by mode="edge".
                    if e_i < 2:
                        continue
                    # Never treat a step that lands BACK ON target_bg as a foreign panel edge.
                    if t_bg is not None and float(np.max(np.abs(right_m[e_i] - t_bg))) < 22.0:
                        continue
                    l_a = max(0, e_i - win)
                    r_a = min(sw, e_i + 2)
                    r_b = min(sw, e_i + win + 2)
                    if r_b <= r_a:
                        continue
                    # A true panel edge shifts BOTH top and bottom gutters (when both exist),
                    # whereas a tall glyph on the shared baseline only shifts one gutter.
                    if top_med_pe is not None and bot_med_pe is not None and e_i > l_a:
                        t_step = float(np.max(np.abs(
                            np.median(top_med_pe[r_a:r_b], axis=0) - np.median(top_med_pe[l_a:e_i], axis=0)
                        )))
                        b_step = float(np.max(np.abs(
                            np.median(bot_med_pe[r_a:r_b], axis=0) - np.median(bot_med_pe[l_a:e_i], axis=0)
                        )))
                        if min(t_step, b_step) < 0.65 * panel_thresh:
                            continue
                    lm = left_m[e_i].astype(np.float32)
                    # Confirm the shift spans the text band smoothly across the far window
                    # (solid panel/sidebar, not a tall glyph like "02" with hollow counters and gaps).
                    r_far = min(sw, e_i + far_win)
                    band_win = sf_check[:, r_a:r_far]
                    band_shift = np.max(np.abs(band_win - lm[None, None, :]), axis=2)
                    col_vstd_pe = band_win.std(axis=0).max(axis=1)
                    if float((band_shift >= 30.0).mean()) >= 0.70 and float((col_vstd_pe <= 28.0).mean()) >= 0.72:
                        # Refine to first transition column before `e_i` (checking both gutter and band).
                        e_ref = e_i
                        for back in range(max(0, e_i - win), e_i + 1):
                            if float(np.max(np.abs(bg_col[back] - lm))) >= 18.0:
                                e_ref = back
                                break
                        cand = max(ux1, ux1 + e_ref - rule_pad)
                        if cand < limit_x:
                            limit_x = cand
                            hard_barrier_hit = True
                        break

            # Contrast-loss guard on gradients / tinted panels: use sanitized gutter rows so a tall
            # white element (e.g. "02") averaged with a dark panel never fakes low contrast for grey text.
            if target_ink_color is not None and target_contrast >= 60.0 and limit_x > ux1 + 2:
                sw_cur = limit_x - ux1
                c_top = np.median(g_top[-min(3, g_top.shape[0]):, :sw_cur], axis=0) if g_top.shape[0] else None
                c_bot = np.median(g_bot[:min(3, g_bot.shape[0]), :sw_cur], axis=0) if g_bot.shape[0] else None
                c_top_s, c_bot_s = _sanitize_gutter_rows(
                    c_top, c_bot, anchor_bg=t_bg, has_v_stripes=has_v_stripes, has_diag_ray=False,
                )
                if c_top_s is not None and c_bot_s is not None:
                    c_bg = 0.5 * (c_top_s + c_bot_s)
                elif c_top_s is not None:
                    c_bg = c_top_s
                elif c_bot_s is not None:
                    c_bg = c_bot_s
                else:
                    c_bg = right_m[:sw_cur].astype(np.float32)
                ink_f = target_ink_color.astype(np.float32)
                col_c = np.max(np.abs(c_bg - ink_f[None, :]), axis=1)
                min_c = max(48.0, 0.32 * target_contrast)
                low_c = np.flatnonzero(col_c < min_c)
                # Ignore 1-px grazed-ink edge at col 0..1; require >= 2 consecutive low-contrast columns.
                low_c = low_c[low_c >= 2]
                if low_c.size >= 2:
                    runs_lc = np.where(np.diff(low_c) == 1)[0]
                    if runs_lc.size:
                        cand = max(ux1, ux1 + int(low_c[int(runs_lc[0])]) - rule_pad)
                        if cand < limit_x:
                            limit_x = cand
                            hard_barrier_hit = True

    if limit_x <= ux1 + 2:
        return _RightLineLayout(ux1, ux1, (), band_y0, band_y1, word_gap)

    # Scan slightly past the right page margin (when no harder barrier intervened) so an
    # unshiftable element sitting at the page edge (e.g. a page number "02") still enforces
    # a >= 0.6 em safe gap before its left edge.
    scan_limit_x = (
        limit_x
        if hard_barrier_hit or max_right_disp is not None
        else min(img_w - 1, limit_x + safe_gap + int(round(2.5 * em_px)))
    )

    # 4. Detect real same-line ink inside [band_y0:band_y1, ux1:scan_limit_x] against the local background model.
    strip = uimg.crop_upright(ux1, band_y0, scan_limit_x, band_y1)
    sh, sw, n_ch = strip.shape
    sf = strip.astype(np.float32)
    dev = np.zeros((sh, sw), dtype=np.float32)
    bg_noise = 0.0
    thr_ink = 24.0
    san_top_row: np.ndarray | None = None
    san_bot_row: np.ndarray | None = None
    if uimg.bilevel:
        ink = strip[..., 0] < 128
    else:
        # Re-slice clean gutters to scan_limit_x (and pad horizontally for diagonal ray lookups).
        ray_pad = min(img_w, max(16, int(math.ceil(2.1 * sh)) + 4))
        gx0 = max(0, ux1 - ray_pad)
        gx1 = min(img_w, scan_limit_x + ray_pad)
        off_l = ux1 - gx0
        g_top_p, _, _ = _extract_clean_gutter_rows(uimg, gx0, band_y0, gx1, -1, gutter_pad, target_contrast)
        g_bot_p, _, _ = _extract_clean_gutter_rows(uimg, gx0, band_y1, gx1, +1, gutter_pad, target_contrast)

        g_top_s = g_top_p[:, off_l:off_l + sw] if g_top_p.shape[0] else g_top_p
        g_bot_s = g_bot_p[:, off_l:off_l + sw] if g_bot_p.shape[0] else g_bot_p

        ray = _detect_directional_ray([g_top_p, g_bot_p])

        # Model 1: Vertical linear interpolation between sanitized top & bottom gutters.
        # Exact for flat dark/light panels, H/V/diagonal gradients, and vertical stripes,
        # while preventing tall right-hand elements from disguising themselves as background.
        has_t = g_top_s.shape[0] >= 1
        has_b = g_bot_s.shape[0] >= 1
        raw_top_row = np.median(g_top_s[-min(3, g_top_s.shape[0]):], axis=0) if has_t else None
        raw_bot_row = np.median(g_bot_s[:min(3, g_bot_s.shape[0])], axis=0) if has_b else None
        anchor_bg = (
            target_bg.astype(np.float32)
            if target_bg is not None
            else (
                np.median(pre_erased_patch.reshape(-1, n_ch), axis=0).astype(np.float32)
                if pre_erased_patch is not None and pre_erased_patch.size
                else None
            )
        )
        top_row, bot_row = _sanitize_gutter_rows(
            raw_top_row,
            raw_bot_row,
            anchor_bg=anchor_bg,
            has_v_stripes=has_v_stripes,
            has_diag_ray=(ray is not None),
        )
        san_top_row, san_bot_row = top_row, bot_row
        if top_row is not None and bot_row is not None:
            t_y = ((np.arange(sh, dtype=np.float32) + 0.5) / float(sh + 1.0))[:, None, None]
            pred_v = top_row[None, :, :] * (1.0 - t_y) + bot_row[None, :, :] * t_y
        elif top_row is not None:
            pred_v = np.broadcast_to(top_row[None, :, :], sf.shape)
        elif bot_row is not None:
            pred_v = np.broadcast_to(bot_row[None, :, :], sf.shape)
        elif target_bg is not None:
            pred_v = np.broadcast_to(target_bg.astype(np.float32)[None, None, :], sf.shape)
        else:
            pred_v = np.broadcast_to(_estimate_paper(strip, n_ch == 4)[None, None, :], sf.shape)

        # If target sits inside a tight card/pill whose exterior differs from target_bg, also compare against target_bg.
        dev = np.max(np.abs(sf - pred_v), axis=2)
        if target_bg is not None and (top_row is not None or bot_row is not None):
            ref_chk = top_row if top_row is not None else bot_row
            assert ref_chk is not None
            if float(np.max(np.abs(np.median(ref_chk[:min(12, sw)], axis=0) - target_bg))) >= 30.0:
                dev = np.max(np.abs(sf - target_bg.astype(np.float32)[None, None, :]), axis=2)

        # Model 2: Directional diagonal stripe ray predictor (exact for diagonal stripes & striped margins).
        if ray is not None and (g_top_p.shape[0] >= 1 or g_bot_p.shape[0] >= 1):
            dx_r, dy_r = ray
            top_pad_row = (
                np.median(g_top_p[-min(3, g_top_p.shape[0]):], axis=0) if g_top_p.shape[0] else None
            )
            bot_pad_row = (
                np.median(g_bot_p[:min(3, g_bot_p.shape[0])], axis=0) if g_bot_p.shape[0] else None
            )
            gw_p = gx1 - gx0
            yy_g = np.arange(sh, dtype=np.float32)[:, None]
            xx_g = (np.arange(sw, dtype=np.float32) + float(off_l))[None, :]
            slope = float(dx_r) / float(dy_r)
            xt = np.rint(xx_g + (-1.0 - yy_g) * slope).astype(np.int32)
            xb = np.rint(xx_g + (float(sh) - yy_g) * slope).astype(np.int32)
            ok_t = (top_pad_row is not None) & (xt >= 0) & (xt < gw_p)
            ok_b = (bot_pad_row is not None) & (xb >= 0) & (xb < gw_p)
            xt_c = np.clip(xt, 0, gw_p - 1)
            xb_c = np.clip(xb, 0, gw_p - 1)
            both_r = ok_t & ok_b
            if top_pad_row is not None and bot_pad_row is not None and both_r.any():
                c_t = top_pad_row[xt_c]
                c_b = bot_pad_row[xb_c]
                agree_thr = max(18.0, min(40.0, 0.22 * target_contrast)) if target_contrast > 25.0 else 22.0
                agree = both_r & (np.max(np.abs(c_t - c_b), axis=2) <= agree_thr)
                if agree.any():
                    t_y = ((yy_g + 0.5) / float(sh + 1.0))[..., None]
                    pred_r = c_t * (1.0 - t_y) + c_b * t_y
                    dev_r = np.max(np.abs(sf - pred_r), axis=2)
                    dev = np.where(agree, np.minimum(dev, dev_r), dev)
            elif top_pad_row is not None and ok_t.any():
                dev_r = np.max(np.abs(sf - top_pad_row[xt_c]), axis=2)
                dev = np.where(ok_t, np.minimum(dev, dev_r), dev)
            elif bot_pad_row is not None and ok_b.any():
                dev_r = np.max(np.abs(sf - bot_pad_row[xb_c]), axis=2)
                dev = np.where(ok_b, np.minimum(dev, dev_r), dev)

        # Model 3: Horizontal stripe profile (exact for horizontal bands / ruled shading).
        if pre_erased_patch is not None and pre_erased_patch.shape[0] >= 4 and pre_erased_patch.shape[1] >= 4:
            ep_f = pre_erased_patch.astype(np.float32)
            row_med_ep = np.median(ep_f, axis=1)  # (ep_h, C)
            h_spread = float(np.max(np.percentile(row_med_ep, 95, axis=0) - np.percentile(row_med_ep, 5, axis=0)))
            row_var = float(np.median(np.max(np.percentile(ep_f, 85, axis=1) - np.percentile(ep_f, 15, axis=1), axis=1)))
            if h_spread > 10.0 and row_var < max(8.0, 0.35 * h_spread):
                h_prof = np.empty((sh, n_ch), dtype=np.float32)
                ep_h = ep_f.shape[0]
                for yi in range(sh):
                    abs_y = band_y0 + yi
                    if uy0 <= abs_y < uy0 + ep_h:
                        h_prof[yi] = row_med_ep[abs_y - uy0]
                    else:
                        h_prof[yi] = np.median(sf[yi], axis=0)
                # Track gentle horizontal gradient on top of horizontal stripes via gutter mean offset.
                if top_row is not None or bot_row is not None:
                    g_col = (
                        0.5 * (top_row + bot_row)
                        if (top_row is not None and bot_row is not None)
                        else (top_row if top_row is not None else bot_row)
                    )
                    assert g_col is not None
                    g_base = np.median(g_col[:min(16, sw)], axis=0)
                    pred_h = h_prof[:, None, :] + (g_col - g_base[None, :])[None, :, :]
                else:
                    pred_h = np.broadcast_to(h_prof[:, None, :], sf.shape)
                dev_h = np.max(np.abs(sf - pred_h), axis=2)
                dev = np.minimum(dev, dev_h)

        # Estimate clean background noise floor from gutters so JPEG grain never triggers ink.
        noise_diffs = []
        for g_arr in (g_top_s, g_bot_s):
            if g_arr.shape[0] >= 2 and g_arr.shape[1] >= 4:
                noise_diffs.append(np.abs(np.diff(g_arr, axis=1)).reshape(-1, n_ch))
        if noise_diffs:
            bg_noise = float(np.max(np.median(np.concatenate(noise_diffs, axis=0), axis=0)) / 0.954)
        thr_ink = (
            max(22.0, min(58.0, 0.28 * target_contrast), 4.5 * bg_noise)
            if target_contrast > 25.0
            else max(24.0, 4.5 * bg_noise)
        )
        ink = dev > thr_ink

    # Suppress thin full-span horizontal rules before CC analysis.
    ink = _suppress_window_rules(ink, float(line_h))

    peer_body_heights = {}
    def _cluster_true_bounds(m: list[int]) -> tuple[int, int, int, int]:
        """Measure true connected-component bounds of ``m``, probing above ``band_y0`` and
        below ``band_y1`` when ``m`` touches either edge (e.g. a tall page number "02"
        sharing the baseline of a smaller footer line)."""
        mx0, my0, mx1, my1 = m[0], m[1], m[2], m[3]
        if my0 > band_y0 + 3 and my1 < band_y1 - 3:
            return mx0, my0, mx1, my1
        probe_h = max(16, int(round(1.8 * em_px)))
        h_pad = max(6, int(round(0.5 * em_px)))
        py0 = max(0, band_y0 - probe_h)
        py1 = min(img_h, band_y1 + probe_h)
        px0 = max(ux1, mx0 - h_pad)
        px1 = min(img_w, mx1 + h_pad)
        if py1 <= py0 + 2 or px1 <= px0 + 2:
            return mx0, my0, mx1, my1
        pslice = uimg.crop_upright(px0, py0, px1, py1)
        if uimg.bilevel:
            p_ink = pslice[..., 0] < 128
        else:
            pf = pslice.astype(np.float32)
            rel_x0 = max(0, min(sw - 1, mx0 - ux1))
            rel_x1 = max(rel_x0 + 1, min(sw, mx1 - ux1))
            ys_abs = np.arange(py0, py1, dtype=np.float32)
            if san_top_row is not None and san_bot_row is not None:
                t_c = np.median(san_top_row[rel_x0:rel_x1], axis=0)
                b_c = np.median(san_bot_row[rel_x0:rel_x1], axis=0)
                slope_y = (b_c - t_c) / float(max(1, sh + 1))
                bg_y = np.clip(t_c[None, :] + (ys_abs - float(band_y0 - 1))[:, None] * slope_y[None, :], 0.0, 255.0)
            elif san_top_row is not None:
                t_c = np.median(san_top_row[rel_x0:rel_x1], axis=0)
                bg_y = np.broadcast_to(t_c[None, :], (py1 - py0, n_ch))
            elif san_bot_row is not None:
                b_c = np.median(san_bot_row[rel_x0:rel_x1], axis=0)
                bg_y = np.broadcast_to(b_c[None, :], (py1 - py0, n_ch))
            elif target_bg is not None:
                bg_y = np.broadcast_to(target_bg.astype(np.float32)[None, :], (py1 - py0, n_ch))
            else:
                bg_y = np.broadcast_to(_estimate_paper(pslice, n_ch == 4)[None, :], (py1 - py0, n_ch))
            p_dev = np.max(np.abs(pf - bg_y[:, None, :]), axis=2)
            p_ink = p_dev > thr_ink
        if not p_ink.any():
            return mx0, my0, mx1, my1
        # Suppress thin horizontal rules/underlines in the vertical probe too so an underline
        # never welds a normal word into a 100+ px page-wide component.
        p_ink = _suppress_window_rules(p_ink, float(line_h))
        if not p_ink.any():
            return mx0, my0, mx1, my1
        pn_cc, plabels, pstats, _ = cv2.connectedComponentsWithStats(p_ink.astype(np.uint8), connectivity=8)
        if pn_cc <= 1:
            return mx0, my0, mx1, my1
        sy0_r = max(0, band_y0 - py0)
        sy1_r = min(py1 - py0, band_y1 - py0)
        sx0_r = max(0, mx0 - px0)
        sx1_r = min(px1 - px0, mx1 - px0)
        if sy1_r <= sy0_r or sx1_r <= sx0_r:
            return mx0, my0, mx1, my1
        seed_lbls = np.unique(plabels[sy0_r:sy1_r, sx0_r:sx1_r])
        seed_lbls = seed_lbls[seed_lbls > 0]
        if seed_lbls.size == 0:
            return mx0, my0, mx1, my1
        tx0, ty0, tx1, ty1 = mx0, my0, mx1, my1
        body_heights = []
        for lbl in seed_lbls:
            li = int(lbl)
            cl_p = px0 + int(pstats[li, cv2.CC_STAT_LEFT])
            ct_p = py0 + int(pstats[li, cv2.CC_STAT_TOP])
            cr_p = cl_p + int(pstats[li, cv2.CC_STAT_WIDTH])
            cb_p = ct_p + int(pstats[li, cv2.CC_STAT_HEIGHT])
            if cb_p-ct_p >= .45*ref_full_h:
                body_heights.append(cb_p-ct_p)
            tx0 = min(tx0, cl_p)
            ty0 = min(ty0, ct_p)
            tx1 = max(tx1, cr_p)
            ty1 = max(ty1, cb_p)
        if body_heights:
            peer_body_heights[(mx0, mx1)] = float(np.median(body_heights))
        return tx0, ty0, tx1, ty1

    # 5. Extract same-line shiftable word clusters, stopping at non-text obstacles or
    #    separate non-run elements (different size, different colour, large gap, or margin).
    clusters_list: list[_RightCluster] = []
    if ink.any():
        n_cc, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
        min_h = max(4, int(round(0.28 * line_h)))
        min_area = max(12, int(round(0.05 * line_h * line_h)))
        min_punct_area = max(3, int(round(0.005 * line_h * line_h)))

        major_ccs: list[tuple[int, int, int, int]] = []
        minor_ccs: list[tuple[int, int, int, int, int]] = []
        obstacle_x: int | None = None

        for k in range(1, n_cc):
            area = int(stats[k, cv2.CC_STAT_AREA])
            cl = int(stats[k, cv2.CC_STAT_LEFT])
            ct = int(stats[k, cv2.CC_STAT_TOP])
            cw = int(stats[k, cv2.CC_STAT_WIDTH])
            ch = int(stats[k, cv2.CC_STAT_HEIGHT])
            # Ignore 1-2 px edge slivers grazed right at the ux1 cut boundary.
            if cl == 0 and cw <= 2:
                continue
            # Ignore small fragments sitting completely above uy0 or below uy1 (tips of adjacent lines).
            if ch <= max(5, int(round(0.28 * line_h))) and (band_y0 + ct + ch <= uy0 or band_y0 + ct >= uy1):
                continue
            # Ignore thin full-span underline rules or short horizontal noise streaks.
            if cw >= max(24, int(0.70 * sw)) and ch <= max(4, int(0.20 * line_h)):
                continue
            if ch <= max(3, int(round(0.18 * line_h))) and cw >= max(10, 3 * ch):
                continue
            # Solid non-text graphic/box obstacle (wide solid block or tall vertical graphic).
            fill_r = area / float(max(1, cw * ch))
            if (cw >= max(24, int(round(3.5 * line_h))) and ch >= int(round(0.70 * line_h)) and fill_r >= 0.65):
                obstacle_x = cl if obstacle_x is None else min(obstacle_x, cl)
                continue
            # Check if a band-spanning CC extends way beyond the line (photo/icon/frame/vertical bar).
            if ct <= 1 and ct + ch >= sh - 1 and ch >= int(round(0.92 * sh)):
                px_a = ux1 + cl
                px_b = min(img_w, ux1 + cl + cw)
                extra_above = 0
                extra_below = 0
                probe_h = max(6, int(round(0.45 * line_h)))
                if band_y0 >= probe_h and not uimg.bilevel and target_bg is not None:
                    p_up = uimg.crop_upright(px_a, band_y0 - probe_h, px_b, band_y0).astype(np.float32)
                    if float((np.max(np.abs(p_up - target_bg[None, None, :]), axis=2) > 28.0).mean()) >= 0.35:
                        extra_above = probe_h
                if band_y1 + probe_h <= img_h and not uimg.bilevel and target_bg is not None:
                    p_dn = uimg.crop_upright(px_a, band_y1, px_b, band_y1 + probe_h).astype(np.float32)
                    if float((np.max(np.abs(p_dn - target_bg[None, None, :]), axis=2) > 28.0).mean()) >= 0.35:
                        extra_below = probe_h
                if extra_above + extra_below >= probe_h and (extra_above > 0 or extra_below > 0):
                    obstacle_x = cl if obstacle_x is None else min(obstacle_x, cl)
                    continue

            if ch >= min_h or area >= min_area:
                major_ccs.append((ux1 + cl, band_y0 + ct, ux1 + cl + cw, band_y0 + ct + ch))
            elif area >= min_punct_area:
                minor_ccs.append((ux1 + cl, band_y0 + ct, ux1 + cl + cw, band_y0 + ct + ch, area))

        cc_cap_x = scan_limit_x
        if obstacle_x is not None:
            limit_x = min(limit_x, max(ux1, ux1 + obstacle_x - safe_gap))
            cc_cap_x = min(cc_cap_x, ux1 + obstacle_x)

        # Keep minor CCs (punctuation, Hangul top ticks / bottom jamo bars) only when attached to or near real glyphs;
        # discard isolated scanner dust specks in the open right margin.
        kept_ccs: list[tuple[int, int, int, int]] = [
            b for b in major_ccs if b[0] < cc_cap_x
        ]
        punct_reach = max(6, int(round(0.85 * line_h)))
        y_ok_lo = uy0 - int(round(0.15 * line_h))
        y_ok_hi = uy1 + int(round(0.15 * line_h))
        for mx0, my0, mx1, my1, _ in minor_ccs:
            if mx0 >= cc_cap_x:
                continue
            overlaps_major_x = any(not (mx1 < bx0 - 2 or mx0 > bx1 + 2) for bx0, _, bx1, _ in kept_ccs)
            near_major = any(
                min(abs(mx0 - bx1), abs(bx0 - mx1)) <= punct_reach
                for bx0, _, bx1, _ in kept_ccs
            ) or (mx0 - ref_ink_x1 <= punct_reach)
            in_line_y = my0 >= y_ok_lo and my1 <= y_ok_hi
            if overlaps_major_x or (near_major and in_line_y):
                kept_ccs.append((mx0, my0, mx1, my1))

        if kept_ccs:
            kept_ccs.sort(key=lambda b: b[0])
            merge_gap = max(3, int(round(0.24 * line_h)))
            merged: list[list[int]] = []
            for x0_c, y0_c, x1_c, y1_c in kept_ccs:
                if merged and x0_c <= merged[-1][2] + merge_gap:
                    merged[-1][1] = min(merged[-1][1], y0_c)
                    merged[-1][2] = max(merged[-1][2], x1_c)
                    merged[-1][3] = max(merged[-1][3], y1_c)
                else:
                    merged.append([x0_c, y0_c, x1_c, y1_c])
            # Discard flat horizontal noise/underline fragments that survived minor_ccs promotion.
            merged = [
                m for m in merged
                if not ((m[3] - m[1]) <= max(4, int(round(0.22 * line_h))) and (m[2] - m[0]) >= max(12, 2 * (m[3] - m[1])))
            ]

            # Classify each cluster left-to-right: stop with a >= 0.6 em safe gap before the first
            # separate element (different size, different ink colour, large gap, or crossing limit_x).
            col_gutter = max(int(round(1.8 * em_px)), int(round(14.0 * uimg.sx)))
            col_l2_thr = 58.0 if bg_noise < 2.5 else 82.0
            col_max_thr = 42.0 if bg_noise < 2.5 else 62.0
            core_min_px = max(12, int(round(0.04 * ref_full_h * ref_full_h)))
            same_run: list[list[int]] = []
            prev_x1 = ref_ink_x1
            for m in merged:
                mx0, my0, mx1, my1 = m[0], m[1], m[2], m[3]
                true_x0, true_y0, true_x1, true_y1 = _cluster_true_bounds(m)
                true_h = float(true_y1 - true_y0)
                cl_w = float(mx1 - mx0)
                gap_px = mx0 - prev_x1
                # Account for gentle page scan skew (~0.5 deg) across long lines when checking vertical drift.
                tilt_slack = 0.008 * max(0.0, float(mx0 - ux1))

                is_past_limit = (mx1 > limit_x) or (true_x1 > limit_x)
                is_large_gap = gap_px >= col_gutter
                is_diff_size = (
                    (true_h > 1.58 * ref_full_h)
                    or (
                        true_h > 1.42 * ref_full_h
                        and (
                            uy0 - true_y0 > max(4.0, 0.40 * ref_full_h) + tilt_slack
                            or true_y1 - uy1 > max(4.0, 0.42 * ref_full_h) + tilt_slack
                        )
                    )
                    or (cl_w >= 1.6 * em_px and 0.15 * ref_full_h <= true_h < 0.42 * ref_full_h)
                )
                is_diff_color = False
                if (
                    not (is_past_limit or is_large_gap or is_diff_size)
                    and not uimg.bilevel
                    and target_ink_color is not None
                    and not (cl_w < 0.55 * ref_full_h and true_h < 0.55 * ref_full_h)
                ):
                    ry0_s = max(0, my0 - band_y0)
                    ry1_s = min(sh, my1 - band_y0)
                    rx0_s = max(0, mx0 - ux1)
                    rx1_s = min(sw, mx1 - ux1)
                    if ry1_s > ry0_s and rx1_s > rx0_s:
                        sub_ink = ink[ry0_s:ry1_s, rx0_s:rx1_s]
                        if int(sub_ink.sum()) >= core_min_px:
                            cl_ink = _sample_core_ink(
                                sf[ry0_s:ry1_s, rx0_s:rx1_s],
                                dev[ry0_s:ry1_s, rx0_s:rx1_s],
                                sub_ink,
                            )
                            col_l2 = float(np.linalg.norm(cl_ink - target_ink_color))
                            col_max = float(np.max(np.abs(cl_ink - target_ink_color)))
                            if col_l2 >= col_l2_thr or col_max >= col_max_thr:
                                is_diff_color = True

                # One descender can be taller than the target's entire x-height.
                # A peer word whose other bodies sit on this baseline retains it.
                if (is_diff_size and true_y0 >= uy0 and true_y1 > uy1 and
                        .45*ref_full_h <= peer_body_heights.get((mx0, mx1), true_h) <= ref_full_h):
                    is_diff_size = False
                if (page_inset is None and max_right_disp is None and not hard_barrier_hit
                        and limit_x == margin_limit_x and mx0 < limit_x < true_x1
                        and not (is_large_gap or is_diff_size or is_diff_color)):
                    # The inferred page inset bisects an existing peer. Inspect the
                    # actual margin, including all of its rules and other print.
                    return _scan_line_right_layout(uimg, page, ux0, uy0, ux1, uy1,
                        orig_ink_x1=orig_ink_x1, target_bg=target_bg, target_ink_color=target_ink_color,
                        target_contrast=target_contrast, pre_erased_patch=pre_erased_patch,
                        target_em_px=target_em_px, target_full_h_px=target_full_h_px,
                        fixed_boxes=fixed_boxes, page_inset=word_gap/uimg.sx)
                if is_past_limit or is_large_gap or is_diff_size or is_diff_color:
                    elem_left = min(mx0, true_x0)
                    stop_gap = (
                        safe_gap
                        if (same_run or is_past_limit or is_diff_size or is_diff_color)
                        else word_gap
                    )
                    limit_x = min(limit_x, max(ux1, elem_left - stop_gap))
                    break

                same_run.append(m)
                prev_x1 = mx1

            clusters_list = [
                _RightCluster(x0=m[0], y0=m[1], x1=m[2], y1=m[3])
                for m in same_run
            ]

    if clusters_list:
        direct_free = min(limit_x, max(ux1, clusters_list[0].x0 - word_gap))
    else:
        direct_free = limit_x

    if direct_free <= ux1 + min_gain:
        direct_free = ux1
    if limit_x <= ux1 + min_gain:
        limit_x = ux1
        clusters_list = []
        direct_free = ux1

    # Preserve exact original inter-word gap when shifting mid-line neighbors.
    if clusters_list:
        measured_gap = clusters_list[0].x0 - ref_ink_x1
        eff_gap = int(np.clip(measured_gap, max(4, int(round(0.24 * line_h))), max(12, int(round(0.85 * line_h)))))
    else:
        eff_gap = word_gap

    return _RightLineLayout(
        hard_limit_x=max(ux1, limit_x),
        direct_free_x=max(ux1, direct_free),
        clusters=tuple(clusters_list),
        band_y0=band_y0,
        band_y1=band_y1,
        word_gap_px=eff_gap,
    )


@dataclass(frozen=True)
class _AlignedGrowth:
    """Replacement slot and the signed translation of each neighbouring cluster."""

    align: str
    x0: int
    x1: int
    shifts: tuple[tuple[_RightCluster, int], ...]


def _block_alignments(page: pymupdf.Page, line: pymupdf.Rect, em: float) -> set[str]:
    """Compare nearby lines with different widths for a shared edge or midpoint."""
    rows: list[list[pymupdf.Rect]] = []
    for word in page.get_text("words"):
        box = pymupdf.Rect(word[:4]) * page.rotation_matrix
        dy = (box.y0 + box.y1 - line.y0 - line.y1) / 2
        if .7*em < abs(dy) < 3*em and .5*em <= box.height <= 1.6*em:
            row = next((r for r in rows if abs(r[0].y1-box.y1) < .4*em), None)
            if row is None:
                rows.append([box])
            else:
                row.append(box)
    matches = set()
    for row in rows:
        runs: list[pymupdf.Rect] = []
        for word in sorted(row, key=lambda r: r.x0):
            if runs and word.x0-runs[-1].x1 < 1.8*em:
                runs[-1] |= word
            else:
                runs.append(word)
        for peer in runs:
            if abs(peer.width-line.width) < 1.5*em or min(peer.x1,line.x1) <= max(peer.x0,line.x0):
                continue
            if abs(peer.x1-line.x1) <= .4*em:
                matches.add("right")
            if abs(peer.x0+peer.x1-line.x0-line.x1) <= .8*em:
                matches.add("center")
            if abs(peer.x0-line.x0) <= .4*em:
                matches.add("left")
    return matches


def _block_alignment(page: pymupdf.Page, line: pymupdf.Rect, em: float) -> str | None:
    matches = _block_alignments(page, line, em)
    return matches.pop() if len(matches) == 1 else None


def _aligned_growth(
    uimg: _UprightImage, page: pymupdf.Page, bounds: tuple[int, int, int, int],
    ink_left: int, ink_right: int, width: float, right: _RightLineLayout, align: str,
    *, preserve_run: bool = False, column_gap: int | None = None, **style,
) -> _AlignedGrowth | None:
    """Allocate natural-width growth around the printed run, preserving its word gaps."""
    if uimg.upright is None or (align == "left" and not preserve_run):
        return None
    x0, y0, x1, y1 = bounds
    w = uimg.upright.shape[1]
    extra = math.ceil(width) - (ink_right - ink_left)
    if extra <= 0:
        return None
    mirror = replace(uimg, upright=uimg.upright[:, ::-1],
                     m_d2u=uimg.m_d2u * pymupdf.Matrix(-1, 0, 0, 1, w, 0))
    left = _scan_line_right_layout(mirror, page, w-x1, y0, w-x0, y1,
                                   orig_ink_x1=w-ink_left, **style)
    # A few isolated specks in the preceding margin do not establish a word.
    # Keep them stationary and protected when the far side is bounded.
    if (align == "auto" and right.direct_free_x <= x1 and not right.clusters and left.clusters
            and all(max(c.x1-c.x0, c.y1-c.y0) < .25*(y1-y0) for c in left.clusters)):
        left = replace(left, clusters=(), direct_free_x=left.hard_limit_x)

    def available(side, edge):
        if not side.clusters:
            return max(0, side.direct_free_x-edge-2), 0, []
        first, *rest = side.clusters
        gap = max(0, first.x0-edge-(side.word_gap_px if column_gap is None else column_gap))
        if side.clusters[-1].x1 > side.hard_limit_x:
            # The outer word already reaches the protected gutter beside a
            # separate element. Preserve this stationary run's internal gaps.
            return gap, 0, []
        tail = max(0, side.hard_limit_x-side.clusters[-1].x1-2)
        slack = []
        for a, b in zip(side.clusters, rest):
            width = b.x0-a.x1
            if column_gap is None:
                slack.append(max(0, min(round(.35*width), width-max(4, round(.3*(y1-y0))))))
            else:
                slack.append(max(0, width-column_gap))
        return gap, tail, slack

    left_gap, left_tail, left_slack = available(left, w-ink_left)
    right_gap, right_tail, right_slack = available(right, ink_right)
    left_room = left_gap+left_tail+sum(left_slack)
    right_room = right_gap+right_tail+sum(right_slack)
    line_x0 = w-left.clusters[-1].x1 if left.clusters else ink_left
    line_x1 = right.clusters[-1].x1 if right.clusters else ink_right
    if align == "auto":
        # Infer the line's alignment from BOTH ends of the run, even when the
        # click is on a middle word. A page number is an independent element.
        line = uimg.upright_to_disp_rect(line_x0, y0, line_x1, y1)
        lpad, rpad = line.x0, page.rect.width - line.x1
        em = (y1-y0) / uimg.sy
        block = _block_alignment(page, line, em)
        if block is not None:
            align = block
        elif min(lpad, rpad) > 2*em and abs(lpad-rpad) <= em:
            align = "center"
        elif lpad > max(2*rpad, 3*em) or (
            not left.clusters and right_room < extra and left_room >= extra and (lpad > rpad or left_room > 2 * right_room + y1 - y0)
        ):
            align = "right"
        else:
            align = "left"
    if align == "left":
        # Leading paper can make room for the target. Preceding words on a
        # left-aligned line must remain at their original positions.
        left_room = left_gap
    if column_gap is None and (left_room == 0 or align == "left" and right_room >= extra):
        return None
    if left_room+right_room == 0:
        return None
    grow = min(extra, left_room + right_room)
    toward_left = {"right": grow, "center": (grow+1)//2, "left": 0}[align]
    dl = min(left_room, max(grow-right_room, toward_left))
    dr = grow-dl
    shifts = []
    for sign, side, distance, gap, tail, slack in (
        (-1, left, dl, left_gap, left_tail, left_slack),
        (1, right, dr, right_gap, right_tail, right_slack),
    ):
        step = max(0, distance-gap)
        for i,c in enumerate(side.clusters):
            if step:
                box = _RightCluster(w-c.x1, c.y0, w-c.x0, c.y1) if sign < 0 else c
                shifts.append((box, sign*step))
            if i < len(slack):
                step -= min(slack[i], max(0, step-tail))
    shifts.sort(key=lambda cs: cs[0].x0)
    return _AlignedGrowth(align, ink_left-dl, ink_right+dr, tuple(shifts))


def _free_right_limit_px(
    uimg: _UprightImage,
    page: pymupdf.Page,
    ux0: int,
    uy0: int,
    ux1: int,
    uy1: int,
    *,
    page_chars: list[_CharBox] | None = None,
    target_contrast: float = 0.0,
    target_bg: np.ndarray | None = None,
    target_ink_color: np.ndarray | None = None,
    pre_erased_patch: np.ndarray | None = None,
) -> int:
    """Return the rightmost upright pixel x of free background on the same line (up to ink / border / panel edge / margin)."""
    layout = _scan_line_right_layout(
        uimg,
        page,
        ux0,
        uy0,
        ux1,
        uy1,
        target_bg=target_bg,
        target_ink_color=target_ink_color,
        target_contrast=target_contrast,
        pre_erased_patch=pre_erased_patch,
    )
    return layout.direct_free_x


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
    band_h = max(1, cy1 - cy0)
    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    # Cap min_h by the cropped band height itself so small printed words (e.g. 6-7 pt typewriter
    # lines where cy1 - cy0 < 3.5 * sy) are never misclassified as blank paper.
    min_h = min(max(4, int(round(3.5 * uimg.sy))), max(3, int(round(0.65 * band_h))))
    min_area = min(max(10, int(round(8.0 * uimg.sx * uimg.sy))), max(6, int(round(0.18 * band_h * band_h))))
    ink_frac = float(ink.mean())
    for k in range(1, n_cc):
        area = int(stats[k, cv2.CC_STAT_AREA])
        ch = int(stats[k, cv2.CC_STAT_HEIGHT])
        cw = int(stats[k, cv2.CC_STAT_WIDTH])
        if (ch >= min_h and area >= max(6, min_area // 2)) or (area >= min_area and min(cw, ch) >= 3):
            return False
        if ink_frac >= 0.06 and ch >= 3 and area >= 6:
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
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    keep = (stats[:, cv2.CC_STAT_AREA] >= 6) | (stats[:, cv2.CC_STAT_WIDTH:cv2.CC_STAT_HEIGHT+1].max(axis=1) >= 4)
    keep[0] = False
    clean_ink = keep[labels]
    if not clean_ink.any():
        return ux0, uy0, ux1, uy1

    cy = rh // 2
    # Probe vertical clearance near the click start (not halfway across the page) so a
    # cover graphic or column 80 pt to the right never crushes vertical room at x0.
    probe_w = min(rw, max(int(round(28.0 * uimg.sx)), min(rw // 3, int(round(48.0 * uimg.sx)))))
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
    # Never expand past a trimmed top_rel/bot_rel back into adjacent printed lines.
    sub = clean_ink[top_rel:bot_rel, :]
    col_has = sub.sum(axis=0) >= 2
    right_rel = rw
    min_x_rel = max(2, int(round(2.0 * uimg.sx)))
    for c_i in range(min_x_rel, rw):
        if col_has[c_i]:
            right_rel = max(min_x_rel + 1, c_i - max(2, int(round(0.75 * uimg.sx))))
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


@dataclass
class _BlankFace:
    em: float
    stroke_em: float
    baseline_offset: float
    ink: np.ndarray
    chain: fonts.FontChain | None = None
    mrc_rgb: np.ndarray | None = None
    bilevel_style: _FallbackStyle | None = None
    primary_path: str | None = None
    primary_index: int = 0
    morph_delta: float = 0.0
    cap_h_px: float | None = None
    stroke_ratio: float | None = None


def _vertical_stem_px(mask_bool: np.ndarray) -> float | None:
    """Measure median width (px) of straight vertical strokes spanning >= half glyph ink height."""
    ys = np.nonzero(mask_bool)[0]
    if ys.size < 2:
        return None
    length = max(2, math.ceil((int(ys.max() - ys.min()) + 1) / 2))
    stems = cv2.erode(
        np.pad(mask_bool.astype(np.uint8), ((length, length), (1, 1))),
        np.ones((length, 1), np.uint8),
    )
    edges = np.diff(stems.astype(np.int8), axis=1)
    starts = np.nonzero(edges > 0)[1]
    ends = np.nonzero(edges < 0)[1]
    if starts.size == 0 or starts.size != ends.size:
        return None
    widths = ends - starts
    return float(np.median(widths)) if widths.size else None


def _word_upright(mask: np.ndarray, text: str) -> float | None:
    """Measure straight strokes when ink gutters resolve the individual letters."""
    if not text or not text.isascii():
        return None
    runs = np.flatnonzero(np.diff(np.pad(mask.any(axis=0), 1))).reshape(-1, 2)
    if len(runs) != len(text):
        return None
    widths = [_vertical_stem_px(mask[:, left:right]) for char, (left, right) in zip(text, runs)
              if char in "14BDEFHIKLMNPRTbdhiklmnpr"]
    widths = [width for width in widths if width is not None]
    return float(np.median(widths)) if widths else None


def _blank_weight_class(text: str) -> str:
    """Classify word casing/script for stroke-weight peer grouping."""
    if not text.isascii():
        return _blank_script_kind(text)
    letters = [c for c in text if c.isalnum()]
    if letters and all(c.isdigit() for c in letters):
        return "numerals"
    if text.isupper():
        return "capitals"
    if text.islower():
        return "lowercase"
    return "mixed"


def _strip_blank_borders(mask_bool: np.ndarray, text: str | None = None) -> np.ndarray:
    """Remove disconnected table/cell border frames from a reference word ink mask without eroding glyphs."""
    bh_r, bw_r = mask_bool.shape[:2]
    if bh_r < 6 or bw_r < 6 or int(mask_bool.sum()) < 6:
        return mask_bool
    work = mask_bool.copy()
    tot_init = int(work.sum())
    # 1. Detect a disconnected table/cell border enclosing a horizontal word (e.g. INITIALS,
    #    boxed archive IDs like 157-10002-10150). Require either a full-width top/bottom rule
    #    OR BOTH left and right thin full-height frame sides; never delete a single-sided vertical
    #    letter stroke (e.g. '1' in '+1' or '101', or vertical strokes of Hangul '시').
    can_unrule = text is None or (
        len(text) >= 2 and text.isascii() and all(c.isalnum() or c in "-./" for c in text)
    )
    if can_unrule:
        band = max(1, bh_r // 10)
        top_full = [ry for ry in range(band) if work[ry].all()]
        bot_full = [bh_r - 1 - ry for ry in range(band) if work[bh_r - 1 - ry].all()]
        has_hrule = bool(top_full or bot_full)
        margin = max(1, bh_r // 4)
        has_sides = bool(
            work[0, :margin].any() and work[-1, :margin].any()
            and work[0, -margin:].any() and work[-1, -margin:].any()
        )
        if has_hrule or has_sides:
            n_f, lbl_f, st_f, _ = cv2.connectedComponentsWithStats(work.astype(np.uint8), connectivity=8)
            if n_f > 2:
                edge_labels: set[int] = set()
                for ry in top_full + bot_full:
                    edge_labels.update(int(v) for v in np.unique(lbl_f[ry]) if v > 0)
                if has_sides:
                    side_w_lim = margin if text is not None else max(4, int(0.18 * bh_r))
                    tall = [
                        (k, int(st_f[k, cv2.CC_STAT_LEFT]), int(st_f[k, cv2.CC_STAT_LEFT]) + int(st_f[k, cv2.CC_STAT_WIDTH]))
                        for k in range(1, n_f)
                        if int(st_f[k, cv2.CC_STAT_TOP]) == 0
                        and int(st_f[k, cv2.CC_STAT_HEIGHT]) == bh_r
                        and int(st_f[k, cv2.CC_STAT_WIDTH]) <= side_w_lim
                    ]
                    left_bars = [k for k, _, right in tall if right <= margin]
                    right_bars = [k for k, left, _ in tall if left >= bw_r - margin]
                    if left_bars and right_bars:
                        edge_labels.update(left_bars + right_bars)
                if edge_labels:
                    inner = work & ~np.isin(lbl_f, list(edge_labels))
                    ys_i, xs_i = np.nonzero(inner)
                    if ys_i.size >= max(8, int(0.08 * tot_init)):
                        interior = (slice(int(ys_i.min()), int(ys_i.max()) + 1), slice(int(xs_i.min()), int(xs_i.max()) + 1))
                        clean_interior = bool(np.array_equal(work[interior], inner[interior]))
                        if text is not None:
                            runs_i = np.flatnonzero(np.diff(np.pad(inner.any(axis=0).astype(np.int8), 1))).reshape(-1, 2)
                            if clean_interior and len(runs_i) == len(text):
                                work = inner
                        elif clean_interior:
                            work = inner

    # 2. Strip tiny 1-3 px scanner specks and edge-grazing bleeds from adjacent lines,
    #    plus disconnected full-width horizontal rules when verified clean. Never delete vertical strokes.
    n_cc, lbl, st, _ = cv2.connectedComponentsWithStats(work.astype(np.uint8), connectivity=8)
    if n_cc <= 2:
        return work
    tot = int(work.sum())
    kept = np.zeros_like(work)
    removed_any = False
    for k in range(1, n_cc):
        ka = int(st[k, cv2.CC_STAT_AREA])
        kt = int(st[k, cv2.CC_STAT_TOP])
        kw = int(st[k, cv2.CC_STAT_WIDTH])
        kh = int(st[k, cv2.CC_STAT_HEIGHT])
        # Tiny 1-3 px scanner speck.
        if ka <= 3 and ka < 0.02 * tot:
            removed_any = True
            continue
        # Edge-grazing speck/bleed from an adjacent line.
        if (kt == 0 or kt + kh >= bh_r) and kh <= max(2, int(0.15 * bh_r)) and ka < 0.03 * tot:
            removed_any = True
            continue
        # Horizontal cell rule spanning >= 90% of crop width on extreme top/bottom edge (only for multi-char ASCII).
        if can_unrule and kw >= int(0.90 * bw_r) and kh <= max(3, int(0.18 * bh_r)) and (kt <= 1 or kt + kh >= bh_r - 1):
            removed_any = True
            continue
        kept |= (lbl == k)
    if removed_any and int(kept.sum()) >= max(4, int(0.12 * tot)):
        if text is not None and can_unrule:
            # Guard against dropping an entire character when stripping horizontal bars.
            ys_k, xs_k = np.nonzero(kept)
            if ys_k.size:
                intr = (slice(int(ys_k.min()), int(ys_k.max()) + 1), slice(int(xs_k.min()), int(xs_k.max()) + 1))
                runs_k = np.flatnonzero(np.diff(np.pad(kept.any(axis=0).astype(np.int8), 1))).reshape(-1, 2)
                if len(runs_k) == len(text) and np.array_equal(work[intr], kept[intr]):
                    return kept
            # Fall back to removing only tiny specks/adjacent-line bleeds.
            speck_kept = np.zeros_like(work)
            for k in range(1, n_cc):
                ka = int(st[k, cv2.CC_STAT_AREA])
                kt = int(st[k, cv2.CC_STAT_TOP])
                kh = int(st[k, cv2.CC_STAT_HEIGHT])
                if (ka <= 3 and ka < 0.02 * tot) or (
                    (kt == 0 or kt + kh >= bh_r) and kh <= max(2, int(0.15 * bh_r)) and ka < 0.03 * tot
                ):
                    continue
                speck_kept |= (lbl == k)
            return speck_kept if int(speck_kept.sum()) >= max(4, int(0.12 * tot)) else work
        return kept
    return work


def _blank_peers(ref_ur: pymupdf.Rect, pool: list, rot: pymupdf.Matrix) -> list[tuple[pymupdf.Rect, str]]:
    row = ref_ur * rot
    peers: list[tuple[float, pymupdf.Rect, str]] = []
    for w in pool:
        txt = (w[4] or "").strip() if len(w) >= 5 else ""
        if not txt:
            continue
        r = pymupdf.Rect(w[:4])
        if r.intersects(ref_ur):
            continue
        box = r * rot
        gap = min(abs(box.x0 - row.x1), abs(row.x0 - box.x1))
        if (
            abs(box.y1 - row.y1) < 0.22 * max(row.height, 1.0)
            and 0.8 * row.height <= box.height <= 1.2 * row.height
            and gap < 3.0 * max(row.height, 1.0)
        ):
            peers.append((gap, r, txt))
    peers.sort(key=lambda item: item[0])
    return [(r, t) for _, r, t in peers[:4]]


def _find_blank_reference_line(
    page: pymupdf.Page,
    click_disp: pymupdf.Point,
    *,
    allow_ocr: bool = True,
    dark: bool = False,
) -> tuple[pymupdf.Rect, str, list[tuple[pymupdf.Rect, str]]] | None:
    """Find the reference word and same-line peers using the shared ``ui.blank_scan_words`` + ``ui.blank_reference`` rule."""
    from . import ui as _ui

    raw_words = list(page.get_text("words"))
    rot = page.rotation_matrix
    page_r = page.rect

    # 1. Shared rule: ui.blank_scan_words -> ui.blank_reference.
    try:
        scan_words = _ui.blank_scan_words(page, click_disp, dark=dark, allow_ocr=allow_ocr)
    except Exception as exc:  # noqa: BLE001
        if type(exc).__name__ == "NeedsOCR":
            raise
        scan_words = raw_words

    chosen = _ui.blank_reference(scan_words, click_disp, rot) if scan_words else None
    source_pool = list(scan_words) if scan_words else []

    # 2. Snap a raw text-layer hit to its registered optical word box when available
    #    (matches live_sweep.mjs so product and verifier share the exact same box and peers).
    if chosen is not None and raw_words and not dark:
        try:
            raw_r = pymupdf.Rect(chosen[:4])
            hits = [
                (*(pymupdf.Rect(w["rect"]) * page.derotation_matrix), str(w["text"]))
                for w in _ui._word_targets(page, True, allow_ocr)
                if w.get("text")
            ]
            matches_ref = [w for w in hits if w[4] == chosen[4] and raw_r.intersects(w[:4])]
            if matches_ref:
                chosen = max(matches_ref, key=lambda w: abs(raw_r & pymupdf.Rect(w[:4])))
                source_pool = hits
        except Exception as exc:  # noqa: BLE001
            if type(exc).__name__ == "NeedsOCR":
                raise

    # 3. Sparse cover fallbacks when blank_scan_words found no body-sized word (mirrors live_sweep.mjs).
    if chosen is None and allow_ocr and ocr.available():
        try:
            ocr_words = list(ocr.page_words(page))
        except Exception as exc:  # noqa: BLE001
            if type(exc).__name__ == "NeedsOCR":
                raise
            ocr_words = []
        if ocr_words:
            chosen = _ui.blank_reference(ocr_words, click_disp, rot)
            if chosen is not None:
                source_pool = ocr_words
        if chosen is None:
            try:
                runs = [
                    pymupdf.Rect(w[:4])
                    for w in _ui._ink_words(page)
                    if 4.0 <= (w[3] - w[1]) <= 36.0 and (w[2] - w[0]) >= (w[3] - w[1])
                ]
                for rr in _ui.blank_samples(runs, click_disp):
                    clip_r = (rr + (-6.0, -4.0, 6.0, 4.0)) & page_r
                    if clip_r.is_empty:
                        continue
                    rr_mid = pymupdf.Point(0.5 * (rr.x0 + rr.x1), 0.5 * (rr.y0 + rr.y1))
                    reg_words: list[tuple[float, float, float, float, str]] = []
                    for rw in _ui._region_words(page, clip_r):
                        txt_r = str(rw.get("text") or "").strip()
                        r_disp = pymupdf.Rect(rw["rect"])
                        if (
                            txt_r
                            and any(c.isalnum() for c in txt_r)
                            and rr_mid in r_disp
                            and r_disp.height <= max(18.0, 2.5 * rr.height)
                            and r_disp.width <= max(24.0, 3.0 * rr.width)
                        ):
                            ru = r_disp * page.derotation_matrix
                            reg_words.append((ru.x0, ru.y0, ru.x1, ru.y1, txt_r))
                    if reg_words:
                        chosen = _ui.blank_reference(reg_words, click_disp, rot)
                        if chosen is not None:
                            source_pool = reg_words
                            break
            except Exception as exc:  # noqa: BLE001
                if type(exc).__name__ == "NeedsOCR":
                    raise
        if chosen is None:
            try:
                ocr_144 = list(ocr.page_words(page, dpi=144))
            except Exception as exc:  # noqa: BLE001
                if type(exc).__name__ == "NeedsOCR":
                    raise
                ocr_144 = []
            if ocr_144:
                chosen = _ui.blank_reference(ocr_144, click_disp, rot)
                if chosen is not None:
                    source_pool = ocr_144

    # 3b. Optical ink fallback when OCR was requested but unavailable (e.g. web worker
    #     /api/edit-text no_room fallback where observed_pages is inactive): preserve the
    #     nearest horizontal printed run when no text layer word covers it (e.g. kr-ia-04, ia-book-01).
    if allow_ocr and not ocr.available() and not dark:
        try:
            all_ink = [
                pymupdf.Rect(w[:4])
                for w in _ui._ink_words(page)
                if 4.0 <= (w[3] - w[1]) <= 36.0 and (w[2] - w[0]) >= 0.4 * (w[3] - w[1])
            ]
            body_ink = [r for r in all_ink if r.height >= 6.5]
            ink_boxes = body_ink or all_ink
            near_ink = _ui._blank_sample(ink_boxes, click_disp) if ink_boxes else None
            if near_ink is not None and (
                chosen is None or not near_ink.intersects(pymupdf.Rect(chosen[:4]) * rot)
            ):
                return near_ink * page.derotation_matrix, "", []
        except Exception:  # noqa: BLE001
            pass

    if chosen is None:
        return None
    ref_ur = pymupdf.Rect(chosen[:4])
    ref_txt = str(chosen[4]).strip()
    return ref_ur, ref_txt, _blank_peers(ref_ur, source_pool, rot)


def _find_blank_reference(
    page: pymupdf.Page,
    click_disp: pymupdf.Point,
    *,
    allow_ocr: bool = True,
) -> tuple[pymupdf.Rect, str] | None:
    """Find the nearest same-column horizontal printed word for blank-typing style matching."""
    found = _find_blank_reference_line(page, click_disp, allow_ocr=allow_ocr)
    if found is None:
        return None
    return found[0], found[1]


def _sample_page_dominant_ink(
    page: pymupdf.Page,
    paper_rgb: np.ndarray | None = None,
    *,
    reverse: bool = False,
) -> np.ndarray:
    """Sample the page's dominant dark (or light on dark paper) ink colour from a low-DPI render."""
    fallback = np.array([235.0, 235.0, 235.0] if reverse else [28.0, 28.0, 28.0], np.float32)
    try:
        sc = min(1.0, 480.0 / max(page.rect.width, page.rect.height, 1.0))
        pix = page.get_pixmap(matrix=pymupdf.Matrix(sc, sc), colorspace=pymupdf.csRGB, alpha=False)
        arr = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3).astype(np.float32)
        if arr.size < 12:
            return fallback
        bg = paper_rgb.astype(np.float32) if paper_rgb is not None else np.median(arr.reshape(-1, 3), axis=0)
        bg_lum = float(np.mean(bg))
        lum = arr.mean(axis=2)
        if reverse or bg_lum < 115.0:
            cand = arr[(lum > bg_lum + 45.0) & (np.max(np.abs(arr - bg), axis=2) > 45.0)]
            if cand.shape[0] >= 16:
                clum = cand.mean(axis=1)
                top = cand[clum >= np.percentile(clum, 85)]
                return np.median(top, axis=0).astype(np.float32)
        else:
            cand = arr[(lum < bg_lum - 45.0) & (np.max(np.abs(arr - bg), axis=2) > 45.0)]
            if cand.shape[0] >= 16:
                clum = cand.mean(axis=1)
                dark = cand[clum <= np.percentile(clum, 20)]
                return np.median(dark, axis=0).astype(np.float32)
    except Exception:  # noqa: BLE001
        pass
    return fallback


def _blank_script_kind(text: str) -> str:
    """Classify a word's vertical script profile for blank-typing proportion transfer."""
    if any("가" <= c <= "힣" or _is_cjk(c) for c in text):
        return "hangul"
    if any(c in "gjpqy" for c in text):
        return "descenders"
    if any(c.isupper() or c.isdigit() or c in "bdfhklt" for c in text):
        return "cap"
    return "lower"


def _blank_height_class(char: str) -> str:
    """Group Latin characters that share vertical body height and baseline."""
    if char in "ABCDEFGHIJKLMNOPRSTUVWXYZ0123456789":
        return "cap"
    if char in "acemnorsuvwxz":
        return "x-height"
    if char in "bdhkl":
        return "ascender"
    if char in "gpqy":
        return "descender"
    return char


@dataclass
class _RefGlyphMetrics:
    cap_h: float | None = None
    x_h: float | None = None
    t_h: float | None = None
    asc_h: float | None = None
    t_stroke: float | None = None
    upright_px: float | None = None
    primary_bot_rel: float | None = None
    class_strokes: dict[str, float] = field(default_factory=dict)


def _measure_ref_glyph_classes(
    page: pymupdf.Page,
    uimg: _UprightImage,
    primary_rect: pymupdf.Rect,
    primary_text: str,
    primary_mask: np.ndarray,
    primary_reg_y0: int,
    primary_bounds: pymupdf.Rect,
    primary_h: float,
    primary_sw: float,
    ref_line_words: list[tuple[pymupdf.Rect, str]] | None,
) -> _RefGlyphMetrics:
    """Measure per-class glyph heights, vertical stems, baseline, and peer stroke weights."""
    out = _RefGlyphMetrics()
    cap_hs: list[float] = []
    x_hs: list[float] = []
    t_hs: list[float] = []
    asc_hs: list[float] = []
    t_strokes: list[float] = []
    uprights: list[float] = []
    primary_bots: list[float] = []
    peer_sw_by_cls: dict[str, list[float]] = {}
    all_word_stems: list[float] = [primary_sw]
    uniform_checks: list[bool] = []
    width, height = uimg.upright_size()

    def _collect_word(
        tok_raw: str,
        mask: np.ndarray,
        word_sw: float,
        *,
        is_primary: bool,
        reg_y0: int = 0,
        bnds: pymupdf.Rect | None = None,
    ) -> None:
        tok = tok_raw.strip()
        if not tok:
            return
        wcls = _blank_weight_class(tok)
        if word_sw > 0.0:
            peer_sw_by_cls.setdefault(wcls, []).append(word_sw)
        letters = "".join(tok.split())
        if not letters or not letters.isascii():
            return
        runs = np.flatnonzero(np.diff(np.pad(mask.any(axis=0).astype(np.int8), 1))).reshape(-1, 2)
        if len(runs) != len(letters):
            return
        word_uprights: list[float] = []
        for ch, (l, r) in zip(letters, runs):
            if not ch.isalnum():
                continue
            sub = mask[:, l:r]
            ys = np.flatnonzero(sub.any(axis=1))
            if ys.size < 2:
                continue
            gh = float(ys[-1] + 1 - ys[0])
            gbot = float(ys[-1] + 1)
            cls = _blank_height_class(ch)
            if cls == "cap":
                cap_hs.append(gh)
            elif cls == "x-height":
                x_hs.append(gh)
            elif cls == "ascender":
                asc_hs.append(gh)
            elif ch == "t":
                t_hs.append(gh)
                t_sw = _measure_stroke_width(sub.astype(np.float32) * 255.0, peak=255.0, bilevel=uimg.bilevel)
                if t_sw > 0.0:
                    t_strokes.append(t_sw)
            if is_primary and bnds is not None and cls in ("cap", "x-height", "ascender", "t"):
                primary_bots.append(float(reg_y0) + gbot - 0.5 * (bnds.y0 + bnds.y1))
            if ch in "14BDEFHIKLMNPRTbdhiklmnpr":
                vs = _vertical_stem_px(sub)
                if vs is not None and vs > 0.0:
                    word_uprights.append(vs)
        if word_uprights:
            med_u = float(np.median(word_uprights))
            uprights.append(med_u)
            uniform_checks.append(word_sw > 0.0 and abs(med_u / word_sw - 1.0) <= 0.22)

    _collect_word(
        primary_text, primary_mask, primary_sw,
        is_primary=True, reg_y0=primary_reg_y0, bnds=primary_bounds,
    )

    for ur, txt in (ref_line_words or ())[:4]:
        tok = txt.strip()
        if not tok:
            continue
        b_p = pymupdf.Rect(uimg.disp_to_upright(rect_to_displayed(page, ur)))
        pad_p = 0.0 if uimg.bilevel else (0.15 * b_p.height)
        reg_p = (b_p + (0, -pad_p, 0, pad_p)).irect & pymupdf.IRect(0, 0, width, height)
        if reg_p.is_empty or reg_p.width < 4 or reg_p.height < 4:
            continue
        crop_p = uimg.crop_upright(*reg_p)
        if uimg.bilevel:
            m_p = _strip_blank_borders(crop_p[..., 0] < 128, text=tok)
            if int(m_p.sum()) < 4:
                continue
            rows_p = np.flatnonzero(m_p.any(axis=1))
            if not rows_p.size:
                continue
            h_p = float(rows_p[-1] + 1 - rows_p[0])
            sw_p = _measure_stroke_width(m_p.astype(np.float32) * 255.0, peak=255.0, bilevel=True)
        else:
            _, depth_p, _ = _binarize_upright_crop(crop_p, False)
            nz_p = depth_p[depth_p > 10]
            if nz_p.size < 4:
                continue
            pk_p = float(np.percentile(nz_p, 95))
            raw_p = depth_p >= 0.5 * pk_p
            m_p = _strip_blank_borders(raw_p, text=tok)
            rows_p = np.flatnonzero(m_p.any(axis=1))
            if not rows_p.size:
                continue
            h_p = float(rows_p[-1] + 1 - rows_p[0])
            zm_p = max(1.0, min(6.0, 192.0 / max(h_p, 1.0)))
            d_use = (depth_p * m_p.astype(np.float32)) if not np.array_equal(m_p, raw_p) else depth_p
            sw_p = _measure_stroke_width(cv2.resize(d_use, None, fx=zm_p, fy=zm_p, interpolation=cv2.INTER_LINEAR), pk_p) / zm_p
        # Keep only peers sharing the primary word's vertical scale (within ±8%).
        if primary_h > 0.0 and abs(h_p / primary_h - 1.0) > 0.08:
            continue
        all_word_stems.append(sw_p)
        _collect_word(tok, m_p, sw_p, is_primary=False)

    if cap_hs:
        out.cap_h = float(np.median(cap_hs))
    if x_hs:
        out.x_h = float(np.median(x_hs))
    if t_hs:
        out.t_h = float(np.median(t_hs))
    if asc_hs:
        out.asc_h = float(np.median(asc_hs))
    if t_strokes:
        out.t_stroke = float(np.median(t_strokes))
    if uprights and all(uniform_checks):
        out.upright_px = float(np.median(uprights))
    if primary_bots:
        out.primary_bot_rel = float(np.median(primary_bots))
    for wcls, vals in peer_sw_by_cls.items():
        if vals:
            out.class_strokes[wcls] = float(np.median(vals))
    return out


@dataclass
class _BlankInk:
    text: str | None
    height: float
    bottom: float
    stem: float
    color: np.ndarray
    bodies: list[tuple[str, float, float]]
    square_script: bool = False
    upright: float | None = None


def _blank_pen(mask: np.ndarray) -> float:
    """Measure medial diameters without filling pinholes in worn scan strokes."""
    dist = cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    ridges = dist[(dist > 0) & (dist >= cv2.dilate(dist, np.ones((3, 3), np.uint8)) - .01)]
    if not ridges.size:
        return 0.
    return 2 * float(np.mean(np.clip(ridges, *np.percentile(ridges, [25, 75]))))


def _matched_blank_line(page, uimg, sample, source_text, peers, value, max_width, max_height, family, *, line_style):
    """Set a short line on the image grid, matching each word's body and pen independently."""
    tokens = value.split()
    if not tokens or len(value) > 48 or (source_text is not None and
                                         (not source_text.strip() or len(source_text) > 48)):
        return None
    if max_width < 4 or max_height < 4 or uimg.work.shape[2] == 4:
        return None
    zoom = 12.
    def frozen(obs, label):
        if obs:
            return _BlankInk(label, obs["height"], obs["bottom"], obs["stroke"],
                             np.asarray(obs["color"], np.float32), obs["bodies"], obs["square_script"], obs.get("glyph_upright"))
    source = frozen(line_style["samples"][0], source_text)
    if source is None or source.height < .75 or source.stem <= 0:
        return None
    center = rect_to_displayed(page, pymupdf.Rect(sample))
    center_y = .5 * (center.y0 + center.y1)
    refs = [source]
    for index, (rect, spelling) in enumerate(peers):
        if not spelling:
            continue
        peer = frozen(line_style["samples"][index+1], spelling)
        if (peer and 0 < len(peer.text) <= 48 and abs(peer.height / source.height - 1) <= .08
                and np.linalg.norm(peer.color - source.color) < 30):
            refs.append(peer)
    chain = fonts.resolve("", family)
    path = fonts.nanum_fallback(family)
    assigned, missing = chain._choices((source_text or "") + value)
    if not path or missing or any(selected != path for selected in assigned.values()):
        return None
    em = 128
    font = _load_pil_font(path, em)
    def profile(word):
        height, bottom, stem, _ = _render_probe_metrics(font, word)
        return height, bottom, stem
    exemplars = {r.text for r in refs if r.text}
    body_char = "한" if source.square_script else "H"
    weight_sample = "한글" if source.square_script else "Hn0"
    if source_text is None:
        exemplars.update((body_char, weight_sample))
    profiles = {word: profile(word) for word in sorted(exemplars | set(tokens))}
    if any(height <= 0 or stem <= 0 for height, _, stem in profiles.values()):
        return None
    # At small sizes font hinting changes the relative widths of capitals,
    # numerals and lowercase. Sample that ratio at the measured print scale.
    spans = (s for s in page.get_texttrace() if center.intersects(pymupdf.Rect(s["bbox"])*page.rotation_matrix))
    size = next((s["size"] for s in spans if .5*source.height <= s["size"] <= 3*source.height), None)
    weights_px = {word: metric[2] for word, metric in profiles.items()}
    if size is not None and size*zoom < em:
        small = _load_pil_font(path, max(16, round(size*zoom)))
        for word in weights_px:
            mask = small.getmask(word, mode="L")
            ink = np.asarray(mask, np.uint8).reshape(mask.size[::-1]) >= 128
            if ink.any():
                weights_px[word] = _blank_pen(ink)
    targets = []
    for token in tokens:
        if source_text is None:
            # Scale against the measured body and pen on the printed line.
            # Translate its baseline offset from the line centre to the click.
            cap = source.height
            base = source.bottom
            if source.bodies:
                _, top, base = source.bodies[0]
                cap = base - top
            ph, pb, ps = profiles[token]
            ch, cb, _ = profiles[body_char]
            # Use a mixed upright reference to account for different medial
            # widths in curved numerals and lowercase letters.
            stem = source.stem * ps / profiles[weight_sample][2]
            offset = base-center_y
            # When the sample extends above or below the aligned glyphs,
            # carry the baseline of the body to the centre of the new line.
            if abs(offset-.5*cap) > .16*cap:
                offset = .5*cap
            targets.append((token, cap*ph/ch, offset+(pb-cb)*cap/ch, stem))
            continue
        similar = [r for r in refs if _blank_script_kind(r.text) == _blank_script_kind(token)]
        samples = similar or [source]
        ph, pb, _ = profiles[token]
        h = np.median([r.height for r in samples])
        bottom = np.median([r.bottom for r in samples]) - center_y
        if not similar:
            sh, sb, _ = profiles[source.text]
            bottom += (pb - sb) * h / sh
            h *= ph / sh
        if token.isascii() and token.isalnum():
            bodies = [body for ref in samples for body in ref.bodies]
            groups = [[g for g in bodies if g[0] == _blank_height_class(c)] for c in token]
            if all(groups):
                top = min(np.median([g[1] for g in group]) for group in groups)
                base = max(np.median([g[2] for g in group]) for group in groups)
                if .65 * h <= base - top <= 1.25 * h:
                    h, bottom = base - top, base - center_y
        weights = [r.stem for r in samples if _blank_weight_class(r.text) == _blank_weight_class(token)]
        stem = np.median(weights or [r.stem * weights_px[token] / weights_px[r.text] for r in samples])
        targets.append((token, h, bottom, stem))
    # An inward-rounded image boundary can be a few device pixels shorter
    # than the measured word. Keep the measured pen when fitting that line.
    top = min(bottom-h for _, h, bottom, _ in targets)
    height = max(bottom for _, _, bottom, _ in targets) - top
    fit = min(1., max_height/(height*uimg.sy))
    if .96 <= fit < 1.:
        targets = [(token, h*fit, bottom*fit, stem) for token, h, bottom, stem in targets]
    # Apply morphological weight at a high em, then measure the actual reduced
    # pixels. Low-resolution stencils can gain a full pixel at a rounding boundary.
    advances = [font.getlength(t) * h / profiles[t][0] * uimg.sx for t, h, _, _ in targets]
    gap = max(2, round(.38 * np.median([h for _, h, _, _ in targets]) * uimg.sx))
    natural = sum(advances) + (len(tokens)-1) * gap
    sx = min(1., max_width / max(1., natural))
    if sx < .48 or (sx < 1 and len(value) > 18) or max(h for _, h, _, _ in targets) * uimg.sy > max_height + 1:
        return None
    parts = []
    x = 0
    for (token, h, bottom, stem), advance in zip(targets, advances):
        width, height = max(1, round(advance * sx)), max(1, round(h * uimg.sy))
        if width > 3000 or height > 300 or width * height > 400_000:
            return None
        mask = font.getmask(token, mode="L")
        buf = np.array(mask, np.uint8).reshape(mask.size[::-1])
        if not buf.any():
            return None
        buf = np.pad(buf, 18)
        raw = (buf >= 128).astype(np.uint8)
        distance = cv2.distanceTransform(raw, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - raw, cv2.DIST_L2, 5)
        lo, hi = -min(16., .15 * profiles[token][0]), 16.
        # A very small uniform-weight face can lose a whole device pixel on its
        # straight strokes while still matching the average width of curves.
        upright = source.upright if (size and size*zoom < 64 and source.upright
                                     and abs(source.upright/source.stem-1) <= .22) else None
        best, best_error = None, math.inf
        for iteration in range(7):
            pen = 0. if iteration == 0 else (lo + hi) * .5
            weighted = np.clip(distance + pen + .5, 0., 1.)
            bx, by, bw, bh = cv2.boundingRect((weighted > .1).astype(np.uint8))
            if not bw or not bh:
                lo = pen
                continue
            tile = cv2.resize(weighted[by:by+bh, bx:bx+bw], (width, height), interpolation=cv2.INTER_AREA)
            if uimg.bilevel:
                tile = (tile >= .5).astype(np.float32)
            observed = cv2.resize(tile, (max(2, round(width * zoom / uimg.sx)), max(2, round(height * zoom / uimg.sy))),
                                  interpolation=cv2.INTER_NEAREST if uimg.bilevel else cv2.INTER_LINEAR)
            ink = observed >= max(.1, .5 * float(observed.max()))
            actual = _blank_pen(ink) / zoom
            deviation = actual/stem - 1
            if upright and (width_px := _word_upright(ink, token)):
                straight = width_px/(zoom*upright) - 1
                if abs(straight) > abs(deviation):
                    deviation = straight
            error = abs(deviation)
            if error < best_error:
                best, best_error = tile, error
            if error < .04:
                break
            if deviation < 0:
                lo = pen
            else:
                hi = pen
        if best is None:
            return None
        # Anchor shared letters to their measured bottoms. The last ink in a
        # mixed word may belong to a different glyph from its first capital.
        if (source_text and token.isascii() and token.isalnum()
                and len(source_text) == len(source.bodies) and source_text.isalnum()):
            solid = best >= .5 * best.max()
            runs = np.flatnonzero(np.diff(np.pad(solid.any(axis=0), 1))).reshape(-1, 2)
            anchors = []
            if len(runs) == len(token):
                for ch, (lo, hi) in zip(token, runs):
                    reference = [b[2] for c, b in zip(source_text, source.bodies) if c == ch]
                    if reference:
                        end = np.flatnonzero(solid[:, lo:hi].any(axis=1))[-1] + 1
                        anchors.append(np.median(reference)-center_y + (height-end)/uimg.sy)
            if anchors and abs(np.median(anchors)-bottom) <= .15*h:
                bottom = float(np.median(anchors))
        top = bottom * uimg.sy - height
        parts.append((x, top, token, best))
        x += width + max(1, round(gap * sx))
    top = min(y for _, y, _, _ in parts)
    # Round relative token positions once. The absolute line position is
    # rounded on the destination grid only after adding the click coordinate.
    parts = [(x, round(y-top), token, tile) for x, y, token, tile in parts]
    height = max(y + tile.shape[0] for _, y, _, tile in parts)
    width = max(x + tile.shape[1] for x, _, _, tile in parts)
    if width > max_width or height > max_height:
        return None
    alpha = np.zeros((height, width), np.float32)
    for x, y, _, tile in parts:
        alpha[y:y+tile.shape[0], x:x+tile.shape[1]] = tile
    # Pixel space is grayscale for ordinary one-channel images and for MRC masks.
    ink = source.color if uimg.work.shape[2] == 3 else np.array([source.color @ [.299, .587, .114]], np.float32)
    face = _BlankFace(source.height*uimg.sy/.72, 0., 0., ink, chain=chain, mrc_rgb=source.color)
    return face, (value, alpha, float(top)), parts


def _paint_blank_margin(page, grid, calibrated, margin, anchor_y):
    """Continue a one-bit scan's measured lettering into exposed PDF paper."""
    face, (_, alpha, offset), words = calibrated
    sx, sy = grid.sx, grid.sy
    y0 = min(max(margin.y0, anchor_y + offset / sy), margin.y1 - alpha.shape[0] / sy)
    if y0 < margin.y0 or alpha.shape[1] / sx > margin.width:
        return False
    shape = page.new_shape()
    # Each filled run represents source-resolution ink. A single fill keeps
    # adjacent scan rows joined when a viewer antialiases the page.
    for y, ink in enumerate(alpha >= .5):
        edges = np.flatnonzero(np.diff(np.pad(ink, 1))).reshape(-1, 2)
        for a, b in edges:
            box = pymupdf.Rect(margin.x0 + a/sx, y0 + y/sy, margin.x0 + b/sx, y0 + (y+1)/sy)
            shape.draw_rect(rect_from_displayed(page, box))
    shape.finish(color=None, fill=tuple(float(c) / 255 for c in face.mrc_rgb))
    shape.commit()
    for x, y, spelling, tile in words:
        left, top = margin.x0 + x/sx, y0 + y/sy
        box = pymupdf.Rect(left, top, left + tile.shape[1]/sx, top + tile.shape[0]/sy)
        overlay.insert_hidden_text(page, rect_from_displayed(page, box), spelling)
    return True


def _sample_blank_face(
    page: pymupdf.Page,
    uimg: _UprightImage,
    sample_rect: pymupdf.Rect,
    chain: fonts.FontChain,
    text: str,
    *,
    parent_xref: int | None = None,
    top_p: Placement | None = None,
    exemplar_text: str | None = None,
    font_class: str | None = None,
    blank_paper_rgb: np.ndarray | None = None,
    ref_line_words: list[tuple[pymupdf.Rect, str]] | None = None,
) -> _BlankFace | None:
    """Fit a standard face to the printed word's optical per-class heights, stems, colour, and baseline."""
    rect = pymupdf.Rect(sample_rect)
    rect_disp = rect_to_displayed(page, rect)
    bounds = pymupdf.Rect(uimg.disp_to_upright(rect_disp))
    width, height = uimg.upright_size()
    # Resolve exemplar text first so border exclusion and glyph-class measurement see exact runs.
    if exemplar_text and exemplar_text.strip():
        raw_exemplar = exemplar_text.strip()[:32]
    else:
        words = [(pymupdf.Rect(w[:4]), w[4]) for w in page.get_text("words") if rect.intersects(w[:4])]
        raw_exemplar = max(words, key=lambda w: abs(w[0] & rect) / max(abs(w[0] | rect), 1e-6))[1][:32] if words else "H"
    stripped_ex = raw_exemplar.strip(".,:;!?")
    exemplar = stripped_ex if stripped_ex else raw_exemplar
    has_outer_punct = any(not (c.isalnum() or c in "-./+") for c in raw_exemplar)

    # On 8-bit scans OCR can stop a few samples above descenders; on 1-bit scans keep
    # strictly inside the word box so adjacent tightly leaded lines and dust are excluded.
    pad = 0.0 if uimg.bilevel else (0.15 * bounds.height)
    region = (bounds + (0, -pad, 0, pad)).irect & pymupdf.IRect(0, 0, width, height)
    if region.is_empty:
        return None
    crop = uimg.crop_upright(*region)
    mrc_bg_rgb: np.ndarray | None = None
    if uimg.bilevel:
        ink_mask_b = crop[..., 0] < 128
        if int(ink_mask_b.sum()) < 4:
            # MRC foreground mask can be empty when the reference word lives on the backing image
            # (e.g. kr-ia-03 'N'). Estimate paper rim from a 2 pt halo, then measure ink strictly inside rect_disp.
            clip_fb = rect_disp & page.rect
            clip_halo = (rect_disp + (-2.0, -2.0, 2.0, 2.0)) & page.rect
            if clip_fb.is_empty or clip_halo.is_empty:
                return None
            dpi_fb = max(144.0, min(300.0, float(uimg.sy) * 72.0))
            sc_fb = dpi_fb / 72.0
            pix_h = page.get_pixmap(matrix=pymupdf.Matrix(sc_fb, sc_fb), clip=clip_halo, colorspace=pymupdf.csRGB, alpha=False)
            if pix_h.width < 5 or pix_h.height < 5:
                return None
            arr_h = np.frombuffer(pix_h.samples, np.uint8).reshape(pix_h.height, pix_h.width, 3)
            rim_fb = np.concatenate([arr_h[0], arr_h[-1], arr_h[:, 0], arr_h[:, -1]], axis=0)
            bg_fb = np.median(rim_fb, axis=0).astype(np.float32)
            hx0 = max(0, min(pix_h.width - 1, int(round((clip_fb.x0 - clip_halo.x0) * sc_fb))))
            hy0 = max(0, min(pix_h.height - 1, int(round((clip_fb.y0 - clip_halo.y0) * sc_fb))))
            hx1 = max(hx0 + 1, min(pix_h.width, int(round((clip_fb.x1 - clip_halo.x0) * sc_fb))))
            hy1 = max(hy0 + 1, min(pix_h.height, int(round((clip_fb.y1 - clip_halo.y0) * sc_fb))))
            arr_fb = arr_h[hy0:hy1, hx0:hx1]
            if arr_fb.shape[0] < 3 or arr_fb.shape[1] < 3:
                return None
            diff_fb = np.linalg.norm(arr_fb.astype(np.float32) - bg_fb, axis=2)
            nz_fb = diff_fb[diff_fb > 12.0]
            if nz_fb.size < 4:
                return None
            pk_fb = float(np.percentile(nz_fb, 95))
            raw_fb = diff_fb >= max(12.0, 0.5 * pk_fb)
            det_fb = _strip_blank_borders(raw_fb, text=raw_exemplar)
            rows_fb = np.flatnonzero(det_fb.any(axis=1))
            if not rows_fb.size:
                return None
            scale_to_u = float(uimg.sy) / max(sc_fb, 1e-6)
            ink_height = float(rows_fb[-1] + 1 - rows_fb[0]) * scale_to_u
            zm_fb = max(1.0, min(6.0, 192.0 / max(float(rows_fb[-1] + 1 - rows_fb[0]), 1.0)))
            d_fb = (diff_fb * det_fb.astype(np.float32)) if not np.array_equal(det_fb, raw_fb) else diff_fb
            source_stem = (_measure_stroke_width(cv2.resize(d_fb, None, fx=zm_fb, fy=zm_fb, interpolation=cv2.INTER_LINEAR), pk_fb) / zm_fb) * scale_to_u
            core_fb = det_fb & (diff_fb >= max(12.0, 0.90 * pk_fb))
            if not core_fb.any():
                core_fb = det_fb
            mrc_bg_rgb = np.median(arr_fb[core_fb].astype(np.float32), axis=0).astype(np.float32)
            ink_color = np.zeros(crop.shape[2], np.float32)
            det_mask = cv2.resize(
                det_fb.astype(np.uint8),
                (max(1, region.width), max(1, region.height)),
                interpolation=cv2.INTER_NEAREST,
            ) > 0
            rows = np.flatnonzero(det_mask.any(axis=1))
            if not rows.size:
                rows = np.array([0, max(0, region.height - 1)])
        else:
            ink_mask_b = _strip_blank_borders(ink_mask_b, text=raw_exemplar)
            rows = np.flatnonzero(ink_mask_b.any(axis=1))
            if not rows.size:
                return None
            ink_height = float(rows[-1] + 1 - rows[0])
            ink_color = np.zeros(crop.shape[2], np.float32)
            source_stem = _measure_stroke_width(ink_mask_b.astype(np.float32) * 255.0, peak=255.0, bilevel=True)
            det_mask = ink_mask_b
            # On thin/noisy 1-bit scans (<= 4.0 px), raw nearest-neighbor ridges can overestimate
            # perceived rendered stroke width by ~15-20%; blend with the actual rendered page stroke.
            if source_stem <= 4.0 and parent_xref is None and rect_disp.height >= 4.0:
                try:
                    clip_r = (rect_disp + (-2.0, -2.0, 2.0, 2.0)) & page.rect
                    rd_in = rect_disp & page.rect
                    if not clip_r.is_empty and not rd_in.is_empty:
                        zm_r = min(12.0, max(4.0, 140.0 / max(rd_in.height, 1.0)))
                        pix_r = page.get_pixmap(matrix=pymupdf.Matrix(zm_r, zm_r), clip=clip_r, colorspace=pymupdf.csRGB, alpha=False)
                        arr_r = np.frombuffer(pix_r.samples, np.uint8).reshape(pix_r.height, pix_r.width, 3).astype(np.float32)
                        if arr_r.shape[0] >= 5 and arr_r.shape[1] >= 5:
                            rim_r = np.concatenate([arr_r[0], arr_r[-1], arr_r[:, 0], arr_r[:, -1]], axis=0)
                            bg_r = np.median(rim_r, axis=0)
                            ix0 = max(0, min(pix_r.width - 1, int(round((rd_in.x0 - clip_r.x0) * zm_r))))
                            iy0 = max(0, min(pix_r.height - 1, int(round((rd_in.y0 - clip_r.y0) * zm_r))))
                            ix1 = max(ix0 + 1, min(pix_r.width, int(round((rd_in.x1 - clip_r.x0) * zm_r))))
                            iy1 = max(iy0 + 1, min(pix_r.height, int(round((rd_in.y1 - clip_r.y0) * zm_r))))
                            sub_r = arr_r[iy0:iy1, ix0:ix1]
                            dist_r = np.linalg.norm(sub_r - bg_r, axis=2)
                            nz_r = dist_r[dist_r > 10.0]
                            if nz_r.size >= 8:
                                pk_r = float(np.percentile(nz_r, 95))
                                mk_r = _strip_blank_borders(dist_r >= 0.5 * pk_r, text=raw_exemplar)
                                if int(mk_r.sum()) >= 8:
                                    dt_r = cv2.distanceTransform(np.pad(mk_r.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
                                    rd_m = (dt_r > 0) & (dt_r >= cv2.dilate(dt_r, np.ones((3, 3), np.uint8)) - 0.01)
                                    if rd_m.any():
                                        diams_r = 2.0 * dt_r[rd_m] / zm_r
                                        lo_r, hi_r = np.percentile(diams_r, [25, 75])
                                        rend_sw_px = float(np.mean(np.clip(diams_r, lo_r, hi_r))) * float(uimg.sy)
                                        if 0.60 * source_stem <= rend_sw_px <= 1.15 * source_stem:
                                            source_stem = 0.5 * (source_stem + rend_sw_px)
                except Exception:  # noqa: BLE001
                    pass
    else:
        _, depth, _ = _binarize_upright_crop(crop, False)
        ink = depth[depth > 10]
        if not ink.size:
            return None
        peak = float(np.percentile(ink, 95))
        raw_det = depth >= .5 * peak
        det_mask = _strip_blank_borders(raw_det, text=raw_exemplar)
        rows = np.flatnonzero(det_mask.any(axis=1))
        if not rows.size:
            return None
        ink_height = float(rows[-1] + 1 - rows[0])
        core_sel = det_mask & (depth >= .94 * peak)
        if not core_sel.any():
            core_sel = det_mask
        ink_color = np.median(crop[core_sel], axis=0).astype(np.float32)
        probe_em_tmp = 192
        zoom = max(1., min(6., probe_em_tmp / max(ink_height, 1.0)))
        depth_for_sw = (depth * det_mask.astype(np.float32)) if not np.array_equal(det_mask, raw_det) else depth
        enlarged = cv2.resize(depth_for_sw, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_LINEAR)
        source_stem = _measure_stroke_width(enlarged, peak) / zoom
        # Cross-check against the rendered page pixmap so 8-bit/JPEG resampling agrees with perceived weight.
        if parent_xref is None and rect_disp.height >= 4.0 and ink_height >= 16.0:
            try:
                clip_r = (rect_disp + (-2.0, -2.0, 2.0, 2.0)) & page.rect
                rd_in = rect_disp & page.rect
                if not clip_r.is_empty and not rd_in.is_empty:
                    zm_r = min(10.0, max(4.0, 140.0 / max(rd_in.height, 1.0)))
                    pix_r = page.get_pixmap(matrix=pymupdf.Matrix(zm_r, zm_r), clip=clip_r, colorspace=pymupdf.csRGB, alpha=False)
                    arr_r = np.frombuffer(pix_r.samples, np.uint8).reshape(pix_r.height, pix_r.width, 3).astype(np.float32)
                    if arr_r.shape[0] >= 5 and arr_r.shape[1] >= 5:
                        rim_r = np.concatenate([arr_r[0], arr_r[-1], arr_r[:, 0], arr_r[:, -1]], axis=0)
                        bg_r = np.median(rim_r, axis=0)
                        ix0 = max(0, min(pix_r.width - 1, int(round((rd_in.x0 - clip_r.x0) * zm_r))))
                        iy0 = max(0, min(pix_r.height - 1, int(round((rd_in.y0 - clip_r.y0) * zm_r))))
                        ix1 = max(ix0 + 1, min(pix_r.width, int(round((rd_in.x1 - clip_r.x0) * zm_r))))
                        iy1 = max(iy0 + 1, min(pix_r.height, int(round((rd_in.y1 - clip_r.y0) * zm_r))))
                        sub_r = arr_r[iy0:iy1, ix0:ix1]
                        dist_r = np.linalg.norm(sub_r - bg_r, axis=2)
                        nz_r = dist_r[dist_r > 10.0]
                        if nz_r.size >= 8:
                            pk_r = float(np.percentile(nz_r, 95))
                            mk_r = _strip_blank_borders(dist_r >= 0.5 * pk_r, text=raw_exemplar)
                            if int(mk_r.sum()) >= 8:
                                dt_r = cv2.distanceTransform(np.pad(mk_r.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
                                rd_m = (dt_r > 0) & (dt_r >= cv2.dilate(dt_r, np.ones((3, 3), np.uint8)) - 0.01)
                                if rd_m.any():
                                    diams_r = 2.0 * dt_r[rd_m] / zm_r
                                    lo_r, hi_r = np.percentile(diams_r, [25, 75])
                                    rend_sw_px = float(np.mean(np.clip(diams_r, lo_r, hi_r))) * float(uimg.sy)
                                    if 0.75 * source_stem <= rend_sw_px < source_stem:
                                        source_stem = rend_sw_px
            except Exception:  # noqa: BLE001
                pass

    if ink_height < 2.0 or source_stem <= 0.0:
        return None

    # Measure per-class glyph heights (cap/digit, x-height, 't', ascender), vertical stems,
    # baseline, and same-line peer stroke weights from the reference word and same-style peers.
    ref_glyphs = _measure_ref_glyph_classes(
        page, uimg, rect, raw_exemplar, det_mask, region.y0, bounds, ink_height, source_stem, ref_line_words,
    )

    # Measure optical ink bottom relative to bounds midpoint. When separated glyphs on a clean
    # alphanumeric exemplar are available, their median baseline eliminates 1-2 deg scan skew.
    # Reject punctuation-bearing tokens (e.g. 'Woolf,', '(1)') and broken-digit runs whose
    # per-glyph median height is far below the word's ink height.
    raw_bot_off = float(region.y0 + rows[-1] + 1) - 0.5 * (bounds.y0 + bounds.y1)
    cap_clean = (
        not has_outer_punct
        and ref_glyphs.cap_h is not None
        and 0.85 * ink_height <= ref_glyphs.cap_h <= 1.05 * ink_height
    )
    bot_clean = (
        not has_outer_punct
        and ref_glyphs.primary_bot_rel is not None
        and (ref_glyphs.cap_h is None or ref_glyphs.cap_h >= 0.85 * ink_height)
        and abs(ref_glyphs.primary_bot_rel - raw_bot_off) <= 0.18 * max(ink_height, 1.0)
    )
    if bot_clean and ref_glyphs.primary_bot_rel is not None:
        ref_bot_off = float(np.clip(ref_glyphs.primary_bot_rel, -0.25 * max(bounds.height, ink_height), 0.90 * max(bounds.height, ink_height)))
    elif bounds.height > 1.0 and ink_height < 0.72 * bounds.height:
        ref_bot_off = float(np.clip(raw_bot_off, -0.25 * bounds.height, 0.90 * bounds.height))
    else:
        ref_bot_off = raw_bot_off if abs(raw_bot_off - 0.5 * ink_height) <= 0.20 * max(ink_height, 1.0) else (0.5 * ink_height)

    # Sample actual composited ink colour for MRC pages directly from a rendered halo crop
    # so both dark-on-light (sepia) and light-on-dark (gold/white cover type like oth-ia-05)
    # match the true perceived printed ink rather than a dark foreground backdrop.
    mrc_rgb: np.ndarray | None = mrc_bg_rgb
    if parent_xref is not None and mrc_rgb is None:
        try:
            clip_s = (rect_disp + (-2.0, -2.0, 2.0, 2.0)) & page.rect
            clip_in = rect_disp & page.rect
            if not clip_s.is_empty and not clip_in.is_empty:
                sc_s = 3.0
                pix_s = page.get_pixmap(matrix=pymupdf.Matrix(sc_s, sc_s), clip=clip_s, colorspace=pymupdf.csRGB, alpha=False)
                arr_s = np.frombuffer(pix_s.samples, np.uint8).reshape(pix_s.height, pix_s.width, 3).astype(np.float32)
                if arr_s.shape[0] >= 5 and arr_s.shape[1] >= 5:
                    rim_s = np.concatenate([arr_s[0], arr_s[-1], arr_s[:, 0], arr_s[:, -1]], axis=0)
                    bg_s = np.median(rim_s, axis=0)
                    ix0 = max(0, min(pix_s.width - 1, int(round((clip_in.x0 - clip_s.x0) * sc_s))))
                    iy0 = max(0, min(pix_s.height - 1, int(round((clip_in.y0 - clip_s.y0) * sc_s))))
                    ix1 = max(ix0 + 1, min(pix_s.width, int(round((clip_in.x1 - clip_s.x0) * sc_s))))
                    iy1 = max(iy0 + 1, min(pix_s.height, int(round((clip_in.y1 - clip_s.y0) * sc_s))))
                    sub_s = arr_s[iy0:iy1, ix0:ix1]
                    dist_s = np.linalg.norm(sub_s - bg_s, axis=2)
                    nz_s = dist_s[dist_s > 12.0]
                    if nz_s.size >= 4:
                        pk_s = float(np.percentile(nz_s, 95))
                        core_s = sub_s[dist_s >= 0.90 * pk_s]
                        if core_s.shape[0] >= 2:
                            mrc_rgb = np.median(core_s, axis=0).astype(np.float32)
        except Exception:  # noqa: BLE001
            pass
        if mrc_rgb is None and top_p is not None and page.parent is not None:
            try:
                fg_arr = _source_pixels(page.parent, parent_xref)
                pr_ref = top_p.pixel_rect_for(rect)
                if not pr_ref.is_empty() and fg_arr.ndim == 3 and fg_arr.shape[2] == 3:
                    fg_sub = fg_arr[pr_ref.y0:pr_ref.y1, pr_ref.x0:pr_ref.x1]
                    if fg_sub.size >= 3:
                        dm_fg = cv2.resize(
                            det_mask.astype(np.uint8),
                            (fg_sub.shape[1], fg_sub.shape[0]),
                            interpolation=cv2.INTER_NEAREST,
                        ) > 0
                        fg_pts = fg_sub[dm_fg] if dm_fg.any() else fg_sub.reshape(-1, 3)
                        if fg_pts.shape[0] >= 1:
                            mrc_rgb = np.median(fg_pts.astype(np.float32), axis=0).astype(np.float32)
            except Exception:  # noqa: BLE001
                pass
        if mrc_rgb is None or (
            blank_paper_rgb is not None and float(np.max(np.abs(mrc_rgb - blank_paper_rgb))) < 22.0
        ):
            mrc_rgb = _sample_page_dominant_ink(page, blank_paper_rgb)
    elif not uimg.bilevel and blank_paper_rgb is not None and ink_color.shape == (3,):
        if float(np.max(np.abs(ink_color - blank_paper_rgb))) < 22.0:
            ink_color = _sample_page_dominant_ink(
                page, blank_paper_rgb, reverse=float(np.mean(blank_paper_rgb)) < 115.0,
            )

    spans_p = inspector.text_spans(page)
    if font_class is None:
        dark_p = bool(blank_paper_rgb is not None and float(np.mean(blank_paper_rgb)) < 115.0)
        det_fclass = _detect_font_class(
            det_mask, spans_p, rect,
            stroke_ratio=source_stem / max(ink_height, 1.0), dark_bg=dark_p,
        )
        chain = fonts.resolve("", det_fclass)
    else:
        det_fclass = font_class

    ref_hv_contrast = _measure_hv_contrast(det_mask)

    # Resolve the proportion-transfer profile (honoring any hidden span font family class).
    from . import fields as _fields_prop
    span_fc: str | None = None
    for sp_p in spans_p:
        if sp_p.visibility == "visible" or not pymupdf.Rect(sp_p.bbox).intersects(rect):
            continue
        fn_p = _fields_prop.fix_mojibake(sp_p.font or "")
        if fn_p and "glyphless" not in fn_p.lower():
            span_fc = _fields_prop.font_class(fn_p)
            break
    prop_family = span_fc if span_fc is not None else "sans"
    prop_path = fonts.nanum_fallback(prop_family)

    ex_kind = _blank_script_kind(exemplar)
    probe = text[:32].strip()
    pr_kind = _blank_script_kind(probe)
    probe_em = 192
    prop_face = _load_pil_font(prop_path, probe_em)
    old_h, old_bottom, old_stem, _ = _render_probe_metrics(prop_face, exemplar)
    h_p, bottom_p, stem_p, _ = _render_probe_metrics(prop_face, probe)
    if min(old_h, old_stem, h_p, stem_p) <= 0:
        return None

    # Compute target per-word heights and stroke widths (preferring exact observed glyph classes
    # and same-class line peers so skewed scans and cross-case weight shifts stay within tolerance).
    probe_words = [w for w in probe.split() if any(c.isalnum() for c in w)] or [probe]
    has_cjk_probe = any(_is_cjk(c) for c in probe)

    if ex_kind != pr_kind:
        nominal = ink_height / old_h
        target_h = h_p * nominal
        base_ref_off = raw_bot_off if (ex_kind == "lower" and 0.45 * ink_height <= raw_bot_off <= 0.80 * ink_height) else ref_bot_off
        target_bottom = base_ref_off + (bottom_p - old_bottom) * nominal
    else:
        # When separated cap/digit glyphs were measured cleanly on an alphanumeric exemplar,
        # use max(cap_h, 0.94 * ink_height) to eliminate 1-2 deg scan skew inflation while
        # keeping word-level height inside ±8% when individual glyphs sit slightly below ink_height.
        if (
            not has_cjk_probe
            and cap_clean
            and ref_glyphs.cap_h is not None
            and any(c.isupper() or c.isdigit() for c in probe)
            and not any(c in "gjpqy" for c in probe)
        ):
            target_h = max(ref_glyphs.cap_h, 0.94 * ink_height)
        else:
            target_h = ink_height
        target_bottom = ref_bot_off

    cap_h_probe, _, _, _ = _render_probe_metrics(prop_face, "H")
    cjk_h_probe, _, _, _ = _render_probe_metrics(prop_face, "한")
    if cap_clean and ref_glyphs.cap_h is not None and not has_cjk_probe and 0.85 * target_h <= ref_glyphs.cap_h <= 1.08 * target_h:
        target_cap_px = target_h
    else:
        target_cap_px = target_h * (cap_h_probe / h_p) if cap_h_probe > 0 else target_h
    target_cjk_px = target_h * (cjk_h_probe / h_p) if cjk_h_probe > 0 else target_cap_px / _CJK_TO_CAP

    # Target per-class heights (x-height, 't', ascender) from directly observed source glyphs.
    target_x_px = ref_glyphs.x_h if not has_outer_punct else None
    target_t_px = ref_glyphs.t_h if not has_outer_punct else None
    target_asc_px = ref_glyphs.asc_h if not has_outer_punct else None
    ref_x_ratio: float | None = (
        float(target_x_px / target_cap_px)
        if (target_x_px is not None and target_cap_px > 2.0 and 0.48 <= target_x_px / target_cap_px <= 0.88)
        else None
    )
    ref_t_ratio: float | None = (
        float(target_t_px / target_cap_px)
        if (target_t_px is not None and target_cap_px > 2.0 and 0.65 <= target_t_px / target_cap_px <= 1.10)
        else None
    )

    # Expected stroke width per output word: exact same-class line peer if available, else
    # proportion-adjusted from exemplar (eliminates 'INITIALS'/'other'/'TOP' -> 'Test' bias).
    word_exp_h: dict[str, float] = {}
    word_exp_sw: dict[str, float] = {}
    for w_out in probe_words:
        wh_p, _, wsw_p, _ = _render_probe_metrics(prop_face, w_out)
        if ex_kind != _blank_script_kind(w_out) and wh_p > 0:
            word_exp_h[w_out] = ink_height * (wh_p / old_h)
        elif cap_clean and ref_glyphs.cap_h is not None and w_out.isascii() and any(c.isupper() or c.isdigit() for c in w_out) and not any(c in "gjpqy" for c in w_out):
            word_exp_h[w_out] = target_cap_px
        else:
            word_exp_h[w_out] = target_h
        wcls = _blank_weight_class(w_out)
        if wcls in ref_glyphs.class_strokes:
            word_exp_sw[w_out] = ref_glyphs.class_strokes[wcls]
        elif wsw_p > 0.0:
            word_exp_sw[w_out] = source_stem * (wsw_p / old_stem)
        else:
            word_exp_sw[w_out] = source_stem

    target_stem = float(np.median(list(word_exp_sw.values()))) if word_exp_sw else source_stem

    # Initial candidate from _build_fallback_style.
    style = _build_fallback_style(
        det_fclass,
        target_cap_px,
        target_cjk_px,
        target_x_h_px=target_x_px,
        target_stroke_w_px=target_stem,
        sample_text=probe,
        bilevel=uimg.bilevel,
        target_x_ratio=ref_x_ratio,
        target_t_ratio=ref_t_ratio,
        target_hv_contrast=ref_hv_contrast,
    )

    def _eval_rendered_candidate(
        cand_path: str,
        cand_idx: int,
        cand_size: float,
        sw_val: float,
        morph_val: float,
        *,
        is_bilevel: bool,
    ) -> tuple[float, float, float]:
        """Score actual rendered output words on per-class glyph heights, word strokes, and vertical stems."""
        oversample = 1 if is_bilevel else 3
        sz_px = max(6, int(round(cand_size * oversample)))
        pil_f = _load_pil_font(cand_path, sz_px, index=cand_idx)
        cand_chain = chain if cand_path == chain.primary else fonts.FontChain(tuple(dict.fromkeys((cand_path, *chain.paths))), chain.exact)
        p_cache: dict[tuple[str, float], ImageFont.FreeTypeFont] = {(cand_chain.primary, 1.0): pil_f, (cand_path, 1.0): pil_f}
        max_h_err = 0.0
        max_sw_err = 0.0
        max_vst_err = 0.0
        bot_vals: list[float] = []
        for w_out in probe_words:
            m = _render_blank_line_matte(
                w_out, cand_chain, pil_f, float(sz_px), p_cache,
                bilevel=is_bilevel, sx=uimg.sx, sy=uimg.sy,
                stroke_width=sw_val * oversample, morph_delta=morph_val,
                primary_path=cand_path, primary_index=cand_idx,
            )
            if m is None:
                return 9.9, 0.0, 0.0
            alpha, dy_top, _ = m
            if oversample > 1:
                ah, aw = alpha.shape
                alpha = cv2.resize(
                    alpha, (max(1, round(aw / oversample)), max(1, round(ah / oversample))),
                    interpolation=cv2.INTER_AREA,
                )
                dy_top /= oversample
            mask_w = alpha >= (0.5 if is_bilevel else max(0.25, 0.5 * float(alpha.max())))
            ys_w = np.flatnonzero(mask_w.any(axis=1))
            if ys_w.size < 2:
                return 9.9, 0.0, 0.0
            ren_wh = float(ys_w[-1] + 1 - ys_w[0])
            bot_vals.append(float(dy_top + ys_w[-1] + 1))
            exp_wh = word_exp_h.get(w_out, target_h)
            if exp_wh > 1.0:
                max_h_err = max(max_h_err, abs(ren_wh / exp_wh - 1.0))
            if is_bilevel:
                ren_sw = _measure_stroke_width(mask_w.astype(np.float32) * 255.0, peak=255.0, bilevel=True)
            else:
                zm_e = max(1.0, min(6.0, 192.0 / max(ren_wh, 1.0)))
                pk_e = float(np.percentile(alpha[alpha > 0.05], 95)) if np.any(alpha > 0.05) else 1.0
                ren_sw = _measure_stroke_width(cv2.resize(alpha, None, fx=zm_e, fy=zm_e, interpolation=cv2.INTER_LINEAR), pk_e) / zm_e
            exp_wsw = word_exp_sw.get(w_out, target_stem)
            if exp_wsw > 0.2:
                max_sw_err = max(max_sw_err, abs(ren_sw / exp_wsw - 1.0))
            # Check per-glyph class heights & vertical stems on separated ASCII letters.
            if w_out.isascii():
                runs_w = np.flatnonzero(np.diff(np.pad(mask_w.any(axis=0).astype(np.int8), 1))).reshape(-1, 2)
                if len(runs_w) == len(w_out):
                    w_vsts: list[float] = []
                    for ch_w, (lx, rx) in zip(w_out, runs_w):
                        if not ch_w.isalnum():
                            continue
                        sub_w = mask_w[:, lx:rx]
                        ys_c = np.flatnonzero(sub_w.any(axis=1))
                        if ys_c.size < 2:
                            continue
                        gh_c = float(ys_c[-1] + 1 - ys_c[0])
                        cls_c = _blank_height_class(ch_w)
                        if cls_c == "cap" and target_cap_px > 2.0:
                            max_h_err = max(max_h_err, abs(gh_c / target_cap_px - 1.0))
                        elif cls_c == "x-height" and target_x_px is not None and target_x_px > 2.0:
                            # At tiny pixel x-heights (<= 16 px), 1 px overshoot can exceed 8% after upsampling.
                            x_err = abs(gh_c / target_x_px - 1.0)
                            if target_x_px <= 16.0 and gh_c > target_x_px:
                                x_err += 0.035
                            max_h_err = max(max_h_err, x_err)
                        elif ch_w == "t" and target_t_px is not None and target_t_px > 2.0:
                            max_h_err = max(max_h_err, abs(gh_c / target_t_px - 1.0))
                            if ref_glyphs.t_stroke is not None and ref_glyphs.t_stroke > 0.2:
                                t_sw_c = _measure_stroke_width(sub_w.astype(np.float32) * 255.0, peak=255.0, bilevel=is_bilevel)
                                max_sw_err = max(max_sw_err, abs(t_sw_c / ref_glyphs.t_stroke - 1.0))
                        elif cls_c == "ascender" and target_asc_px is not None and target_asc_px > 2.0:
                            max_h_err = max(max_h_err, abs(gh_c / target_asc_px - 1.0))
                        if ref_glyphs.upright_px is not None and ch_w in "14BDEFHIKLMNPRTbdhiklmnpr":
                            vs_c = _vertical_stem_px(sub_w)
                            if vs_c is not None and vs_c > 0.0:
                                w_vsts.append(vs_c)
                    if ref_glyphs.upright_px is not None and w_vsts:
                        max_vst_err = max(max_vst_err, abs(float(np.median(w_vsts)) / ref_glyphs.upright_px - 1.0))
        norm_h = max_h_err / 0.08
        norm_sw = max_sw_err / 0.20
        norm_vst = max_vst_err / 0.20
        score = max(norm_h, norm_sw, norm_vst) + 0.15 * (norm_h + norm_sw + norm_vst)
        return score, (float(np.median(bot_vals)) if bot_vals else 0.0), max(max_h_err, max_sw_err)

    def _tune_bilevel_candidate(c_path: str, c_idx: int) -> tuple[float, _FallbackStyle, float]:
        """Calibrate size, integer stroke_width, and fractional morph_delta for one bilevel candidate."""
        best_sc = float("inf")
        best_st: _FallbackStyle | None = None
        best_bot = 0.0
        pil0 = _calibrate_pil_font(
            c_path, target_cap_px, target_cjk_h_px=target_cjk_px if has_cjk_probe else None,
            sample_text=probe, index=c_idx, stroke_width=0, bilevel=True,
        )
        sz0 = float(getattr(pil0, "size", max(8, int(round(target_cap_px / 0.72)))))
        # Measure natural word stroke across output words to pick smooth sub-pixel + erosion/dilation brackets.
        nat_sws = [
            _render_probe_metrics(pil0, pw, stroke_width=0, bilevel=True)[2]
            for pw in probe_words[:2]
        ]
        nat_sws = [v for v in nat_sws if v > 0.0]
        sw_nat_lo = min(nat_sws) if nat_sws else 0.0
        sw_nat_hi = max(nat_sws) if nat_sws else 0.0
        exp_lo = min(word_exp_sw.values()) if word_exp_sw else target_stem
        exp_hi = max(word_exp_sw.values()) if word_exp_sw else target_stem
        cand_mods: list[tuple[int, float]] = [(0, 0.0), (0, -0.18), (0, -0.35), (0, 0.18)]
        if sw_nat_lo > 0.0 and target_stem > 0.0:
            if sw_nat_lo < exp_hi * 0.96:
                est_sw = max(0, min(max(1, int(round(0.14 * target_h))), int(round((target_stem - sw_nat_lo) / 1.9))))
                for sw_k in sorted({0, est_sw, max(0, est_sw - 1), min(max(1, int(round(0.14 * target_h))), est_sw + 1)}):
                    if sw_k > 0:
                        cand_mods.append((sw_k, 0.0))
                for m_k in (0.35, 0.55, 0.78):
                    cand_mods.append((0, m_k))
                if est_sw > 0:
                    cand_mods.append((est_sw, -0.30))
                    cand_mods.append((est_sw, 0.30))
            if sw_nat_hi > exp_lo * 1.02:
                for m_k in (-0.50, -0.78, -1.10):
                    cand_mods.append((0, m_k))
                if sw_nat_hi > exp_lo * 1.25:
                    cand_mods.append((0, -1.45))
        c_chain = chain if c_path == chain.primary else fonts.FontChain(tuple(dict.fromkeys((c_path, *chain.paths))), chain.exact)
        for sw_k, m_k in cand_mods:
            pil_k = pil0 if (sw_k == 0 and abs(m_k) < 0.1) else _calibrate_pil_font(
                c_path, target_cap_px, target_cjk_h_px=target_cjk_px if has_cjk_probe else None,
                sample_text=probe, index=c_idx, stroke_width=sw_k, bilevel=True,
            )
            sz_k = float(getattr(pil_k, "size", sz0))
            # Fine-tune integer size to match target_h with (sw_k, m_k) (compensating erosion height loss
            # on thin scans and 1 px x-height quantization on tiny print).
            rh_k, _, _, _ = _render_probe_metrics(pil_k, probe, stroke_width=sw_k, morph_delta=m_k, bilevel=True)
            sz_base = int(round(sz_k))
            sz_cands = [sz_base]
            if rh_k > 2.0 and abs(rh_k - target_h) > max(0.5, 0.02 * target_h):
                adj = max(6, int(round(sz_k * (target_h / rh_k))))
                if adj not in sz_cands:
                    sz_cands.append(adj)
            if m_k < -0.1:
                for extra_sz in (sz_base + 1, sz_base + 2):
                    if extra_sz not in sz_cands:
                        sz_cands.append(extra_sz)
            if target_x_px is not None and target_x_px <= 16.0 and sz_base > 7:
                if (sz_base - 1) not in sz_cands:
                    sz_cands.append(sz_base - 1)
            for sz_try in sz_cands:
                sc, bot_k, _ = _eval_rendered_candidate(c_path, c_idx, float(sz_try), float(sw_k), m_k, is_bilevel=True)
                if sc < best_sc:
                    best_sc = sc
                    best_bot = bot_k
                    pil_try = pil_k if sz_try == int(round(sz_k)) else _load_pil_font(c_path, sz_try, index=c_idx)
                    best_st = _FallbackStyle(
                        chain=c_chain, primary_path=c_path, primary_index=c_idx,
                        primary_pil=pil_try, primary_size=float(sz_try),
                        stroke_width=sw_k, morph_delta=m_k, blur_sigma=0.0,
                        cjk_bot_offset=0.0, latin_bot_offset=bot_k,
                    )
        assert best_st is not None
        return best_sc, best_st, best_bot

    if uimg.bilevel:
        # Fine-tune size of initial _build_fallback_style candidate first.
        ren_h, ren_bot, _, _ = _render_probe_metrics(
            style.primary_pil, probe, stroke_width=style.stroke_width, morph_delta=style.morph_delta, bilevel=True,
        )
        for _ in range(2):
            if ren_h <= 2.0 or abs(ren_h - target_h) < max(0.8, 0.02 * target_h):
                break
            cur_sz = int(getattr(style.primary_pil, "size", 16))
            adj_sz = max(6, int(round(cur_sz * (target_h / ren_h))))
            if adj_sz == cur_sz:
                adj_sz = cur_sz + (1 if ren_h < target_h else -1)
            if adj_sz == cur_sz or adj_sz < 6:
                break
            cand_pil = _load_pil_font(style.primary_path, adj_sz, index=style.primary_index)
            ch_a, cb_a, _, _ = _render_probe_metrics(
                cand_pil, probe, stroke_width=style.stroke_width, morph_delta=style.morph_delta, bilevel=True,
            )
            if ch_a > 2.0 and abs(ch_a - target_h) < abs(ren_h - target_h):
                style = _FallbackStyle(
                    chain=style.chain, primary_path=style.primary_path, primary_index=style.primary_index,
                    primary_pil=cand_pil, primary_size=float(adj_sz),
                    stroke_width=style.stroke_width, morph_delta=style.morph_delta, blur_sigma=0.0,
                    cjk_bot_offset=style.cjk_bot_offset, latin_bot_offset=style.latin_bot_offset,
                )
                ren_h, ren_bot = ch_a, cb_a
            else:
                break

        best_score, best_bot, _ = _eval_rendered_candidate(
            style.primary_path, style.primary_index, style.primary_size,
            float(style.stroke_width), style.morph_delta, is_bilevel=True,
        )
        # Always fine-tune the initial face's smooth morph/size when any error exceeds 25% of tolerance.
        if best_score >= 0.25:
            try:
                sc_init, st_init, bot_init = _tune_bilevel_candidate(style.primary_path, style.primary_index)
                if sc_init < best_score:
                    best_score, style, best_bot = sc_init, st_init, bot_init
            except OSError:
                pass
        # If the tuned initial face still approaches or exceeds tolerance, evaluate top candidate faces.
        if best_score >= 0.45:
            stroke_ratio_t = target_stem / max(target_h, 1.0)
            cand_pool: list[tuple[str, int]] = []
            seen_cp = {(style.primary_path, style.primary_index)}
            for hw, tw in (
                (stroke_ratio_t >= 0.115, stroke_ratio_t <= 0.085),
                (False, False),
            ):
                for cp, ci in _candidate_weight_faces(
                    chain.primary, det_fclass, has_cjk=has_cjk_probe,
                    heavy_wanted=hw, thin_wanted=tw, allow_cross_class=not has_cjk_probe,
                ):
                    if (cp, ci) not in seen_cp:
                        seen_cp.add((cp, ci))
                        cand_pool.append((cp, ci))
            if not has_cjk_probe and len(cand_pool) > 12:
                ranked: list[tuple[float, str, int]] = []
                for cp, ci in cand_pool:
                    sig = _face_signature(cp, ci)
                    if sig is None:
                        continue
                    err = abs(sig.sw_ratio - stroke_ratio_t) * 6.0
                    if ref_x_ratio is not None:
                        err += abs(sig.x_ratio - ref_x_ratio) * 10.0
                    if ref_t_ratio is not None:
                        err += abs(sig.t_ratio - ref_t_ratio) * 10.0
                    err += abs(sig.digit_sw_balance - 1.0) * 3.0
                    ranked.append((err, cp, ci))
                ranked.sort(key=lambda item: item[0])
                eval_list = [(cp, ci) for _, cp, ci in ranked[:12]]
            else:
                eval_list = cand_pool[:12]
            for cp, ci in eval_list:
                try:
                    sc_c, st_c, bot_c = _tune_bilevel_candidate(cp, ci)
                except OSError:
                    continue
                if sc_c < best_score:
                    best_score = sc_c
                    style = st_c
                    best_bot = bot_c
                    if best_score < 0.30:
                        break
        return _BlankFace(
            em=style.primary_size,
            stroke_em=0.0,
            baseline_offset=target_bottom - (best_bot if best_bot != 0.0 else ren_bot),
            ink=ink_color,
            chain=style.chain,
            mrc_rgb=mrc_rgb,
            bilevel_style=style,
            primary_path=style.primary_path,
            primary_index=style.primary_index,
            morph_delta=style.morph_delta,
            cap_h_px=target_cap_px,
            stroke_ratio=target_stem / max(target_h, 1.0),
        )

    # Non-bilevel: for Latin text, use the typeface-matched face at high probe_em; for CJK text,
    # stay on chain.primary when continuous stroke_em interpolation matches weight more cleanly.
    use_path, use_idx, use_chain = (
        (chain.primary, 0, chain)
        if has_cjk_probe
        else (style.primary_path, style.primary_index, style.chain)
    )
    face = _load_pil_font(use_path, probe_em, index=use_idx)
    h, bottom, stem, _ = _render_probe_metrics(face, probe)
    if min(h, stem) <= 0:
        face = _load_pil_font(chain.primary, probe_em)
        h, bottom, stem, _ = _render_probe_metrics(face, probe)
        if min(h, stem) <= 0:
            return None
        use_path, use_idx, use_chain = chain.primary, 0, chain

    ratio = target_stem / target_h
    if use_path != chain.primary and stem / h > ratio * 1.12:
        p_face = _load_pil_font(chain.primary, probe_em)
        ph, pbot, pstem, _ = _render_probe_metrics(p_face, probe)
        if min(ph, pstem) > 0 and pstem / ph <= ratio * 1.08 and (
            ref_hv_contrast is None or ref_hv_contrast < 0.72 or (
                (_face_signature(chain.primary, 0) or _FaceSignature(0.7, 0.9, 1.0, 0.1, 1.0, 0.8, "")).hv_contrast >= 0.62
            )
        ):
            face, h, bottom, stem = p_face, ph, pbot, pstem
            use_path, use_idx, use_chain = chain.primary, 0, chain
    stroke = 0.0
    morph_neg = 0.0
    if stem / h < ratio:
        while stem / h < ratio and stroke < .12 * probe_em:
            nh, nb, ns, _ = _render_probe_metrics(face, probe, stroke_width=int(stroke) + 1)
            if ns / nh >= ratio:
                part = (ratio - stem / h) / max(ns / nh - stem / h, 1e-6)
                h, bottom, stroke = h + part * (nh - h), bottom + part * (nb - bottom), stroke + part
                break
            h, bottom, stem, stroke = nh, nb, ns, stroke + 1
    elif style.morph_delta < -0.05:
        morph_neg = float(style.morph_delta)
    scale = target_h / h
    em_out = probe_em * scale
    sw_em_out = stroke / probe_em
    offset = target_bottom - bottom * scale

    # Verify rendered low/high-DPI output (after oversample->INTER_AREA + blur) and adjust
    # em / stroke_em / morph_delta (and alternate faces if needed) so downsampling never
    # leaves low-DPI height quantization or stroke thickening outside tolerance.
    sc_nb, bot_nb, _ = _eval_rendered_candidate(
        use_path, use_idx, em_out, em_out * sw_em_out, morph_neg, is_bilevel=False,
    )
    if sc_nb >= 0.35:
        best_nb_sc = sc_nb
        best_nb_cfg = (use_path, use_idx, use_chain, em_out, sw_em_out, morph_neg, bot_nb)
        em_tries = (em_out, em_out * 1.03, em_out * 0.97) if (target_h <= 22.0 and sc_nb >= 0.65) else (em_out,)
        for em_t in em_tries:
            for sw_try, m_try in (
                (sw_em_out, morph_neg),
                (0.0, 0.0),
                (0.0, -0.25),
                (0.0, -0.45),
                (0.5 * sw_em_out, 0.0),
                (min(0.08, sw_em_out + 0.015), 0.0),
            ):
                sc_t, bot_t, _ = _eval_rendered_candidate(
                    use_path, use_idx, em_t, em_t * sw_try, m_try, is_bilevel=False,
                )
                if sc_t < best_nb_sc:
                    best_nb_sc = sc_t
                    best_nb_cfg = (use_path, use_idx, use_chain, em_t, sw_try, m_try, bot_t)
        if best_nb_sc >= 0.50 and not has_cjk_probe:
            nb_cands = list(
                _candidate_weight_faces(
                    chain.primary, det_fclass, has_cjk=False,
                    heavy_wanted=(ratio >= 0.115), thin_wanted=(ratio <= 0.085), allow_cross_class=True,
                )[:8]
            )
            if (chain.primary, 0) not in nb_cands:
                nb_cands.insert(0, (chain.primary, 0))
            for cp, ci in nb_cands:
                if (cp, ci) == (use_path, use_idx):
                    continue
                try:
                    cf = _load_pil_font(cp, probe_em, index=ci)
                    ch_c, _, _, _ = _render_probe_metrics(cf, probe)
                except OSError:
                    continue
                if ch_c <= 0:
                    continue
                em_c = probe_em * (target_h / ch_c)
                c_chain = chain if cp == chain.primary else fonts.FontChain(tuple(dict.fromkeys((cp, *chain.paths))), chain.exact)
                em_c_tries = (em_c, em_c * 1.05) if target_h <= 22.0 else (em_c,)
                for em_ct in em_c_tries:
                    for sw_try, m_try in ((0.0, 0.0), (0.0, -0.25), (0.015, 0.0)):
                        sc_t, bot_t, _ = _eval_rendered_candidate(
                            cp, ci, em_ct, em_ct * sw_try, m_try, is_bilevel=False,
                        )
                        if sc_t < best_nb_sc:
                            best_nb_sc = sc_t
                            best_nb_cfg = (cp, ci, c_chain, em_ct, sw_try, m_try, bot_t)
                if best_nb_sc < 0.35:
                    break
        use_path, use_idx, use_chain, em_out, sw_em_out, morph_neg, bot_nb = best_nb_cfg
        if bot_nb != 0.0:
            offset = target_bottom - bot_nb

    return _BlankFace(
        em_out,
        sw_em_out,
        offset,
        ink_color,
        chain=use_chain,
        mrc_rgb=mrc_rgb,
        primary_path=use_path,
        primary_index=use_idx,
        morph_delta=morph_neg,
        cap_h_px=target_cap_px,
        stroke_ratio=ratio,
    )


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
    stroke_width: float = 0.,
    morph_delta: float = 0.,
    primary_path: str | None = None,
    primary_index: int = 0,
) -> tuple[np.ndarray, float, float] | None:
    """Render one single wrapped line into ``(alpha, dy_top, advance_px)``."""
    if not line_text:
        return None
    runs = chain.runs(line_text)
    run_fonts: list[tuple[str, ImageFont.FreeTypeFont, float]] = []
    tot_w = 0.0
    p_path = primary_path or chain.primary
    for run in runs:
        is_primary = run.path == chain.primary or run.path == p_path
        use_path = p_path if is_primary else run.path
        use_idx = primary_index if is_primary else 0
        key = (use_path, run.scale)
        pf = pil_cache.get(key)
        if pf is None:
            pf = primary_pil if (is_primary and abs(run.scale - 1.0) < 1e-4) else _load_pil_font(
                use_path, max(6, int(round(primary_size * run.scale))), index=use_idx,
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
    int_sw = max(0, int(stroke_width))
    for rtxt, pf, rw_f in run_fonts:
        kw_d: dict[str, Any] = {"font": pf, "fill": 255, "anchor": "ls"}
        if int_sw > 0:
            kw_d["stroke_width"] = int_sw
            kw_d["stroke_fill"] = 255
        draw.text((cur_x, oy), rtxt, **kw_d)
        cur_x += rw_f

    alpha = np.asarray(im, np.float32) / 255.0
    eff_morph = morph_delta if abs(morph_delta) > 0.02 else (stroke_width % 1)
    if abs(eff_morph) > 0.02:
        alpha = _apply_morph_weight(alpha, eff_morph, bilevel=bilevel)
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

    m_pixels = dirty_images[mask_xref][0] if mask_xref in dirty_images else _source_pixels(doc, mask_xref)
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


_JPEG_FORM = "<< /Type/XObject /Subtype/Form /BBox[0 0 1 1]"


def _clip_jpeg_samples(doc, crop, mask, page_shape):
    """Paint a lossless crop through exact native sample runs."""
    h, w = page_shape
    l, t, r, b = _crop_box(doc, crop)
    commands = [f"{1/w:.12f} 0 0 {-1/h:.12f} 0 1 cm\n"]
    active = {}
    for y in range(b-t+1):
        runs = set() if y == b-t else set(map(tuple, np.flatnonzero(np.diff(np.pad(mask[y], 1))).reshape(-1, 2)))
        for left, right in sorted(active.keys()-runs):
            top = active.pop((left, right))
            commands.append(f"{l+left} {t+top} {right-left} {y-top} re\n")
        for run in runs-active.keys():
            active[run] = y
    commands.append(f"W n {r-l} 0 0 {t-b} {l} {b} cm /Pixels Do")
    return overlay.new_stream_object(doc, f"{_JPEG_FORM} /Resources<< /XObject<< /Pixels {crop} 0 R >> >> >>",
                                     "".join(commands).encode(), compress=True)


def _remaining_jpeg_clips(doc, form, changed):
    """Keep previously painted samples and their interpolation context outside the edit."""
    refs = doc.xref_get_key(form, "PdfPatchClips")[1]
    surviving = []
    for ref in map(int, re.findall(r"(\d+) 0 R", refs)):
        crop = int(doc.xref_get_key(ref, "Resources/XObject/Pixels")[1].split()[0])
        l, t, r, b = _crop_box(doc, crop)
        clear = changed[t:b, l:r]
        if clear.any():
            # These rectangles are written by _clip_jpeg_samples in stock pixels.
            # Their complement keeps old and new paints disjoint at every zoom.
            mask = np.zeros(clear.shape, bool)
            for x, y, w, h in re.findall(rb"(?m)^(\d+) (\d+) (\d+) (\d+) re$", doc.xref_stream(ref)):
                x, y, w, h = int(x)-l, int(y)-t, int(w), int(h)
                mask[y:y+h, x:x+w] = True
            if (mask & clear).any():
                mask &= ~clear
                if not mask.any():
                    continue
                ref = _clip_jpeg_samples(doc, crop, mask, changed.shape)
        surviving.append(ref)
    return surviving


def _write_jpeg_crop(doc, placement, samples, gate, log, *, legacy_stock=None):
    """Write one cropped lossless surface and reuse untouched crops on other lines."""
    xref = placement.xref
    parts = _jpeg_parts(doc, xref)
    stock, crops = parts or (legacy_stock or xref, [])
    original = _source_pixels(doc, stock)
    previous = _source_pixels(doc, xref)
    changed = np.any(samples != previous, axis=2)
    if not changed.any():
        return None
    h, w, channels = samples.shape
    # A legacy full-page surface has no crop records. Carry forward its actual ink.
    support = changed
    if legacy_stock is not None:
        support = changed | np.any(previous != original, axis=2)
    bounds = pymupdf.IRect(scan_move._bounds(support))
    if gate and gate.plan.permitted.any():
        # Window -> raw is a quarter turn/reflection, including on oblique placements.
        to_raw = pymupdf.Matrix(gate.before.to_page) * ~placement.matrix * pymupdf.Matrix(w, h)
        footprint = pymupdf.Rect(scan_move._bounds(gate.plan.permitted)) * to_raw
        bounds |= pymupdf.IRect(*(round(v) for v in footprint))
    with Image.open(io.BytesIO(doc.extract_image(stock)["image"])) as jpeg:
        mx = 8*max(p[1] for p in jpeg.layer)
        my = 8*max(p[2] for p in jpeg.layer)
    box = pymupdf.IRect(bounds.x0//mx*mx, bounds.y0//my*my,
                        min(w, -(-bounds.x1//mx)*mx), min(h, -(-bounds.y1//my)*my))
    # Repaint intersecting crops as one surface. Disjoint crops retain their
    # image and clip streams even if another line is edited many revisions later.
    keep = list(crops)
    while True:
        overlap = [crop for crop in keep if not (box & pymupdf.IRect(_crop_box(doc, crop))).is_empty]
        if not overlap:
            break
        for crop in overlap:
            box |= pymupdf.IRect(_crop_box(doc, crop))
            keep.remove(crop)
    l, t, r, b = box
    tile = samples[t:b, l:r]
    cs = overlay.colorspace_entry(doc, stock, channels)
    interpolate = 'true' if doc.xref_get_key(stock, "Interpolate")[1] == 'true' else 'false'
    crop = overlay.new_stream_object(doc, f"<< /Type/XObject /Subtype/Image /Width {r-l} /Height {b-t} "
        f"/BitsPerComponent 8 /ColorSpace {cs} /Interpolate {interpolate} "
        f"/PdfPatchBox [{l} {t} {r} {b}] >>", tile.tobytes(), compress=True)
    mask = np.any(tile != original[t:b, l:r], axis=2)
    clips = []
    if parts:
        clips = _remaining_jpeg_clips(doc, xref, changed)
        mask &= changed[t:b, l:r]
    if mask.any():
        clips.append(_clip_jpeg_samples(doc, crop, mask, (h, w)))
    # One logical crop per edited region. Renderer clips may reuse bytes of a
    # prior crop for stationary samples: PDFium interpolates across cell edges
    # even with Interpolate false. No two of these sample masks overlap.
    refs = " ".join(f"{ref} 0 R" for ref in [*keep, crop])
    appearances = " ".join(f"{ref} 0 R" for ref in clips)
    resources = " ".join(f"/C{ref} {ref} 0 R" for ref in clips)
    stream = "/Stock Do\n" + "".join(f"/C{ref} Do\n" for ref in clips)
    form = overlay.new_stream_object(doc, f"{_JPEG_FORM} /PdfPatchStockRef {stock} 0 R /PdfPatchCrops [{refs}] "
        f"/PdfPatchClips [{appearances}] /Resources<< /XObject<< /Stock {stock} 0 R {resources} >> >> >>",
        stream.encode(), compress=True)
    changed_box = PixelRect(*scan_move._bounds(changed))
    local = [changed_box.x0-l, changed_box.y0-t, changed_box.x1-l, changed_box.y1-t]
    log.setdefault("changes", []).append(dict(xref=crop, pixels=local, page_rect=list(placement.page_rect_of(changed_box))))
    return form


def _jpeg_patchable(doc, xref):
    if _jpeg_parts(doc, xref):
        return True
    return ("DCTDecode" in doc.xref_get_key(xref, "Filter")[1]
            and all(doc.xref_get_key(xref, key)[0] == "null" for key in ("Mask", "SMask")))


def _write_repeated_paints(doc, page, dirty, target, log, witnesses, exact, gate, crop_jpeg):
    """Write only the clicked invocation when it shares colour or mask data on this page."""
    drawn = placements(page)
    repeated = {}
    for pl in drawn:
        repeated.setdefault(pl.xref, []).append(pl)
        _, mask = _mrc_mask_info(doc, pl.xref) if pl.xref else (None, None)
        if mask and mask != pl.xref:
            repeated.setdefault(mask, []).append(pl)
    result = ""
    selected = {xref: seq for xref, seq, _ in witnesses}
    surfaces = overlay.jpeg_surfaces(page)
    for seq in sorted({selected[x] for x in dirty if len(repeated.get(x, [])) > 1 and x in selected}):
        top = drawn[seq]
        # Refresh paths after each splice, since offsets and containing Form xrefs change.
        calls = []
        for xref, path in (paint for paint in _logical_paints(page) if paint):
            if xref in surfaces and calls and calls[-1][0] == surfaces[xref][0]:
                calls.pop()
                path = path[:-1]
            calls.append((xref, path))
        index = sum(bool(p.xref) for p in drawn[:seq])
        if index >= len(calls) or calls[index][0] != top.xref:
            raise ScanRefusal("neighbour_risk", {"reason": "paint_occurrence_mismatch"})
        kind, mask = _mrc_mask_info(doc, top.xref)
        if not mask and top.xref in dirty and (top.xref in surfaces or _jpeg_parts(doc, top.xref) or crop_jpeg and _jpeg_patchable(doc, top.xref)):
            samples, _ = dirty.pop(top.xref)
            form = _write_jpeg_crop(doc, top, samples, gate, log, legacy_stock=surfaces.get(top.xref, (None,))[0])
            if form is not None:
                overlay.repoint_image_call(page, calls[index][1], form)
            if top.xref == target.xref:
                result = "flate"
            continue
        new_top = overlay.clone_stream_object(doc, top.xref)
        for xref in dict.fromkeys([top.xref, mask]):
            if xref not in dirty or selected.get(xref) != seq:
                continue
            samples, _ = dirty.pop(xref)
            dest = new_top if xref == top.xref else doc.get_new_xref()
            enc = overlay.reencode_in_place(doc, xref, samples, target_xref=dest, exact_samples=exact)
            if dest != new_top:
                doc.xref_set_key(new_top, "SMask" if kind == "smask" else "Mask", f"{dest} 0 R")
            if xref == target.xref:
                result = enc
            overlay.log_image_changes(doc, dest, target if xref == target.xref else top, [log])
        overlay.repoint_image_call(page, calls[index][1], new_top)
    return result


def _reencode_dirty_images(
    doc: pymupdf.Document,
    page: pymupdf.Page,
    dirty_images: dict[int, tuple[np.ndarray, bool]],
    imgs: list[Placement],
    target_p: Placement,
    log: dict[str, Any],
    *, gate: GateInput | None = None, exact_target: bool = False,
) -> str:
    """Re-encode all modified scan images on ``page``, isolating unstaged JPX streams."""
    exact_samples = bool(gate and gate.plan.moves)
    crop_jpeg = exact_target or exact_samples
    if (exact_target and not exact_samples and target_p.xref in dirty_images
            and "DCTDecode" in doc.xref_get_key(target_p.xref, "Filter")[1]):
        # A nearly blank monochrome page can cost less as one lossless image
        # than a crop and its per-stroke clipping paths. Keep the original
        # sample grid and image invocation in that case. On textured scans
        # the original JPEG alone usually already exceeds the crop budget.
        samples = dirty_images[target_p.xref][0]
        if samples.shape[2] == 1 and gate and gate.plan.permitted.any():
            l, t, r, b = scan_move._bounds(gate.plan.permitted)
            budget = (r-l)*(b-t)
            kind, length = doc.xref_get_key(target_p.xref, "Length")
            if (kind == "int" and int(length) <= budget
                    and len(zlib.compress(np.ascontiguousarray(samples))) <= budget):
                crop_jpeg = False
                exact_samples = True
    witnesses = gate.before.sources if gate else ((target_p.xref, target_p.seq, ()),)
    encoding_used = _write_repeated_paints(doc, page, dirty_images, target_p, log, witnesses, exact_samples, gate, crop_jpeg)
    surfaces = overlay.jpeg_surfaces(page)
    for xref, (pix_arr, _mask_flag) in sorted(dirty_images.items(), key=lambda kv: kv[1][1]):
        pl = target_p if xref == target_p.xref else next(p for p in imgs if p.xref == xref)
        if xref in surfaces or (xref == target_p.xref and (_jpeg_parts(doc, xref) or crop_jpeg and _jpeg_patchable(doc, xref))):
            stock, old = surfaces.get(xref, (None, xref))
            form = _write_jpeg_crop(doc, pl, pix_arr, gate, log, legacy_stock=stock)
            if form is not None and not overlay.repoint_page_image(doc, page, old, form):
                raise ScanRefusal("ambiguous_target", {"reason": "cannot_repoint_surface"})
            if xref == target_p.xref:
                encoding_used = "flate"
            continue
        isolated = _isolate_jpx_reencode(doc, page, xref, pix_arr, dirty_images)
        if isolated is not None:
            dest, enc = isolated
        else:
            dest, enc = overlay.reencode_for_page(doc, page, xref, pix_arr, exact_samples=exact_samples)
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
    sample_rect=None,
    sample_text: str | None = None,
    sample_peers: tuple | list = (),
    line_style: dict | None = None,
    wrap: bool = True,
    allow_ocr: bool = True,
    click_y: float | None = None,
    click_disp: pymupdf.Point | None = None,
) -> dict[str, Any]:
    """Type new text into a blank scan region, wrapping onto multiple lines and scaling down to 85%."""
    text = new_text.strip()
    mode = "fill" if sample_rect is not None else MODE_NAME
    cover = sample_text == ""
    cx0, cy0, cx1, cy1 = (ux0, uy0, ux1, uy1) if cover else _clear_blank_subrect(target_uimg, ux0, uy0, ux1, uy1)
    clear_w = float(max(1, cx1 - cx0))
    clear_h = float(max(1, cy1 - cy0))

    # Sample the actual rendered page paper RGB at the blank click for MRC & contrast checks.
    rect_disp_b = rect_to_displayed(page, rect) & page.rect
    blank_paper_rgb: np.ndarray | None = None
    if not rect_disp_b.is_empty:
        try:
            pb = page.get_pixmap(dpi=72, clip=rect_disp_b, colorspace=pymupdf.csRGB, alpha=False)
            ab = np.frombuffer(pb.samples, np.uint8).reshape(pb.height, pb.width, 3)
            if ab.size >= 3:
                blank_paper_rgb = np.median(ab.reshape(-1, 3), axis=0).astype(np.float32)
        except Exception:  # noqa: BLE001
            pass

    chain = fonts.resolve("", font_class or "sans")
    face: _BlankFace | None = None
    if click_disp is None:
        click_disp = pymupdf.Point(rect_disp_b.x0, 0.5 * (rect_disp_b.y0 + rect_disp_b.y1))
    if line_style is None:
        from . import scanstyle

        revision = scanstyle.revision_id(doc)
        if sample_rect is None:
            line_style = scanstyle.blank_reference(page, click_disp, revision)
        else:
            peers = [(w[:4], w[4]) for w in sample_peers]
            line_style = scanstyle.measure_line_style(page, sample_rect, revision, sample_text, peers)
    sample = line_style["rect"]
    found_ref = (pymupdf.Rect(sample), line_style["text"], line_style["peers"]) if sample else None
    cover = cover or not found_ref or not line_style["samples"][0]
    calibrated = None
    if not cover and found_ref and found_ref[1] != "":
        sample, exemplar, peers = found_ref
        from .fields import font_class as classify_face
        named = next((s["font"] for s in page.get_texttrace() if sample.intersects(s["bbox"]) and s["font"]), "")
        family = font_class or (classify_face(named) if named else "sans")
        calibrated = _matched_blank_line(page, target_uimg, sample, exemplar, peers, text,
                                         clear_w, clear_h, family, line_style=line_style)
    if calibrated and found_ref[1] is None and blank_paper_rgb is not None:
        # On photographic covers an isolated contour can resemble a word.
        # If its pigment disappears into the clicked stock, use the clear
        # paper style for an area with no legible source lettering.
        colors = np.stack((calibrated[0].mrc_rgb, blank_paper_rgb)) / 255.
        light = np.where(colors <= .04045, colors / 12.92, ((colors + .055) / 1.055)**2.4) @ [.2126, .7152, .0722]
        if (light.max() + .05) / (light.min() + .05) < 1.5:
            cover, calibrated = True, None
    if cover:
        paper = blank_paper_rgb if blank_paper_rgb is not None else np.full(3, 255.)
        luminance = np.where(paper / 255. <= .04045, paper / 3294.6, ((paper / 255. + .055) / 1.055)**2.4)
        level = 0. if luminance @ [.2126, .7152, .0722] > .179 else 255.
        rgb = np.full(3, level, np.float32)
        channels = target_uimg.work.shape[2]
        ink = np.array([0., 0., 0., 255. - level], np.float32) if channels == 4 else np.full(channels, level, np.float32)
        em = min(14., clear_h / target_uimg.sy) * target_uimg.sy
        face = _BlankFace(em, 0., .35 * em, ink, chain=chain, mrc_rgb=rgb)
    elif calibrated:
        face = calibrated[0]
    else:
        ink = line_style["samples"][0]
        cap = line_style["class_heights"]["cap"] or ink["height"]
        rgb = np.asarray(ink["color"], np.float32)
        channels = target_uimg.work.shape[2]
        pigment = rgb if channels == 3 else np.asarray([rgb @ [.299,.587,.114]], np.float32)
        if channels == 4:
            pigment = np.r_[255-rgb, 0.].astype(np.float32)
        face = _BlankFace(cap*target_uimg.sy/.72, 0., line_style["baseline_offset"]*target_uimg.sy,
                          pigment, chain=chain, mrc_rgb=rgb)

    has_cjk = any(_is_cjk(c) for c in text)
    n_ch = target_uimg.work.shape[2]
    cmyk = n_ch == 4

    def _fit_blank(
        cur_face: _BlankFace,
        *,
        allow_condense: bool = False,
        allow_wrap_short: bool = False,
        scales: tuple[float, ...] = (1.0, 0.98, 0.96, 0.94, 0.92, 0.89, MIN_SIZE_SCALE),
    ):
        cur_chain = cur_face.chain or chain
        cur_cap, cur_cjk = 0.72 * cur_face.em, 0.86 * cur_face.em
        cur_ink = cur_face.ink
        cur_paper = _estimate_paper(target_uimg.crop_upright(cx0, cy0, cx1, cy1), cmyk)
        cur_base_lh = max(cur_cap * 1.25, cur_cjk * 1.15)
        use_bilevel_style = cur_face is not None and cur_face.bilevel_style is not None
        oversample = 3 if (cur_face is not None and not use_bilevel_style) else 1
        c_lines: list[tuple[str, np.ndarray, float]] | None = None
        c_scale = 1.0
        c_step = cur_base_lh
        c_tot_h = 0.0
        short_h = 0.0
        short_w = 0.0
        for size_scale in scales:
            sc_cap = cur_cap * size_scale
            sc_cjk = cur_cjk * size_scale
            p_path = (cur_face.primary_path if (cur_face is not None and cur_face.primary_path) else cur_chain.primary)
            p_idx = (cur_face.primary_index if cur_face is not None else 0)
            sw_use = 0.0
            morph_use = 0.0
            if use_bilevel_style:
                assert cur_face is not None and cur_face.bilevel_style is not None
                bs = cur_face.bilevel_style
                p_path = bs.primary_path
                p_idx = bs.primary_index
                if abs(size_scale - 1.0) < 1e-4:
                    primary_pil = bs.primary_pil
                else:
                    primary_pil = _load_pil_font(p_path, max(6, int(round(bs.primary_size * size_scale))), index=p_idx)
                sw_use = float(int(round(bs.stroke_width * size_scale)))
                morph_use = bs.morph_delta
            elif cur_face is not None:
                primary_pil = _load_pil_font(p_path, max(6, round(cur_face.em * size_scale * oversample)), index=p_idx)
                sw_use = float(getattr(primary_pil, "size", 12)) * cur_face.stroke_em
                morph_use = float(cur_face.morph_delta)
            else:
                primary_pil = _calibrate_pil_font(
                    cur_chain.primary, sc_cap, target_cjk_h_px=sc_cjk if has_cjk else None,
                    sample_text=text, bilevel=target_uimg.bilevel,
                )
            primary_size = float(getattr(primary_pil, "size", max(8, int(round(sc_cap / 0.72)))))
            pil_cache: dict[tuple[str, float], ImageFont.FreeTypeFont] = {
                (cur_chain.primary, 1.0): primary_pil,
                (p_path, 1.0): primary_pil,
            }
            if allow_condense or not wrap:
                wrapped = [text]
            else:
                wrapped = _wrap_blank_lines(
                    text, max(1.0, clear_w - 2.0) * oversample, cur_chain, primary_pil, primary_size, pil_cache,
                )
                # Keep short blank phrases (e.g. 'Test 42') on a single line rather than splitting
                # across two baselines before 1-line horizontal condensing has been attempted.
                if len(wrapped) >= 2 and len(text) <= 18 and cur_face is not None and not allow_wrap_short:
                    continue
            if not wrapped:
                continue
            rendered: list[tuple[str, np.ndarray, float]] = []
            max_line_w = 0.0
            for ln in wrapped:
                m = _render_blank_line_matte(
                    ln, cur_chain, primary_pil, primary_size, pil_cache,
                    bilevel=target_uimg.bilevel, sx=target_uimg.sx, sy=target_uimg.sy,
                    stroke_width=sw_use, morph_delta=morph_use,
                    primary_path=p_path, primary_index=p_idx,
                )
                if m is not None:
                    alpha, dy_top, _ = m
                    if oversample > 1:
                        ah, aw = alpha.shape
                        alpha = cv2.resize(
                            alpha, (max(1, round(aw / oversample)), max(1, round(ah / oversample))),
                            interpolation=cv2.INTER_AREA,
                        )
                        dy_top /= oversample
                    if allow_condense and float(alpha.shape[1]) > clear_w and float(alpha.shape[0]) <= clear_h + 1e-4:
                        sx_cond = clear_w / max(float(alpha.shape[1]), 1.0)
                        min_sx = 0.42 if size_scale >= 0.96 else 0.48
                        if sx_cond >= min_sx:
                            nw_c = max(1, int(math.floor(clear_w)))
                            ah_c = alpha.shape[0]
                            pre_sw = _measure_stroke_width(alpha, bilevel=target_uimg.bilevel)
                            need_dx = max(0.0, pre_sw * (1.0 - sx_cond))
                            if target_uimg.bilevel:
                                rz = cv2.resize(alpha, (nw_c, ah_c), interpolation=cv2.INTER_LINEAR)
                                thr_c = max(0.16, 0.50 - 0.72 * (1.0 - sx_cond))
                                if sx_cond < 0.86 and nw_c >= 6:
                                    kw_b = max(3, min(7, 2 * int(round(0.5 * need_dx)) + 1))
                                    dil_c = cv2.dilate(rz, np.ones((1, kw_b), np.uint8))
                                    mix_c = min(0.88, 1.75 * (0.86 - sx_cond))
                                    rz = rz * (1.0 - mix_c) + dil_c * mix_c
                                alpha = (rz >= thr_c).astype(np.float32)
                            else:
                                prev_pk = float(alpha.max())
                                alpha = cv2.resize(alpha, (nw_c, ah_c), interpolation=cv2.INTER_AREA)
                                npk = float(alpha.max())
                                if prev_pk >= 0.90 and 0.25 < npk < prev_pk * 0.95:
                                    alpha = np.clip(alpha * (prev_pk / npk), 0.0, 1.0).astype(np.float32)
                                if sx_cond < 0.88 and alpha.shape[1] >= 6:
                                    # Restore vertical stem thickness scaled to actual condensed pixel loss.
                                    rad_x = max(1, min(6, int(math.ceil(0.55 * need_dx))))
                                    kw_g = 2 * rad_x + 1
                                    dil_c = cv2.dilate(alpha, np.ones((1, kw_g), np.uint8))
                                    hb = min(1.0, (0.55 * need_dx) / max(float(rad_x), 1.0))
                                    alpha = np.clip(alpha + hb * (dil_c - alpha), 0.0, 1.0).astype(np.float32)
                    rendered.append((ln, alpha, dy_top))
                    max_line_w = max(max_line_w, float(alpha.shape[1]))
            if not rendered:
                continue
            min_gap = max(2.0, 0.18 * sc_cap)
            line_h_max = max(float(a.shape[0]) for _, a, _ in rendered)
            step_y = max(cur_base_lh * size_scale, line_h_max + min_gap)
            if len(rendered) == 1:
                total_h = float(rendered[0][1].shape[0])
            else:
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
            short_h = max(0.0, total_h - clear_h)
            short_w = max(0.0, max_line_w - clear_w)
            if total_h <= clear_h + 1e-4 and max_line_w <= clear_w + 1e-4:
                c_lines = rendered
                c_scale = size_scale
                c_step = step_y
                c_tot_h = total_h
                break
        return c_lines, c_scale, c_step, c_tot_h, short_h, short_w, cur_chain, cur_cap, cur_cjk, cur_ink, cur_paper

    if calibrated:
        face, line, word_parts = calibrated
        # Preserve the sampled hue on similarly coloured stock while keeping
        # the written strokes distinguishable from the destination paper.
        if blank_paper_rgb is not None and np.max(np.abs(face.mrc_rgb - blank_paper_rgb)) < 32:
            toward = 0. if np.mean(face.mrc_rgb) <= np.mean(blank_paper_rgb) else 255.
            if max(abs(toward - blank_paper_rgb)) < 32:
                toward = 255. - toward
            step = (toward - face.mrc_rgb) / max(1., float(np.max(np.abs(toward - face.mrc_rgb))))
            for _ in range(32):
                if np.max(np.abs(face.mrc_rgb - blank_paper_rgb)) >= 32.:
                    break
                face.mrc_rgb = np.clip(face.mrc_rgb + step, 0., 255.)
            if face.ink.shape == (3,):
                face.ink = face.mrc_rgb
            elif not target_uimg.bilevel:
                face.ink = np.array([face.mrc_rgb @ [.299, .587, .114]], np.float32)
        chosen_lines, chosen_scale = [line], 1.
        chosen_total_h = chosen_step_y = line[1].shape[0]
        last_shortfall_h = last_shortfall_w = 0.
        chain = face.chain
        dst_ink = face.ink
        dst_paper = _estimate_paper(target_uimg.crop_upright(cx0, cy0, cx1, cy1), cmyk)
    elif face is not None and len(text) <= 18:
        # Preserve reference height within -4% first (natural width, then gentle 1-line condensing)
        # before shrinking height further or wrapping a short phrase across two lines.
        full_scales = (1.0, 0.98, 0.96)
        small_scales = (0.94, 0.92, 0.89, MIN_SIZE_SCALE)
        (
            chosen_lines, chosen_scale, chosen_step_y, chosen_total_h,
            last_shortfall_h, last_shortfall_w, chain, cap_h_px, cjk_h_px, dst_ink, dst_paper,
        ) = _fit_blank(face, scales=full_scales)
        if chosen_lines is None:
            (
                chosen_lines, chosen_scale, chosen_step_y, chosen_total_h,
                last_shortfall_h, last_shortfall_w, chain, cap_h_px, cjk_h_px, dst_ink, dst_paper,
            ) = _fit_blank(face, allow_condense=True, scales=full_scales)
        if chosen_lines is None:
            (
                chosen_lines, chosen_scale, chosen_step_y, chosen_total_h,
                last_shortfall_h, last_shortfall_w, chain, cap_h_px, cjk_h_px, dst_ink, dst_paper,
            ) = _fit_blank(face, scales=small_scales)
        if chosen_lines is None:
            (
                chosen_lines, chosen_scale, chosen_step_y, chosen_total_h,
                last_shortfall_h, last_shortfall_w, chain, cap_h_px, cjk_h_px, dst_ink, dst_paper,
            ) = _fit_blank(face, allow_condense=True, scales=small_scales)
        if chosen_lines is None:
            (
                chosen_lines, chosen_scale, chosen_step_y, chosen_total_h,
                last_shortfall_h, last_shortfall_w, chain, cap_h_px, cjk_h_px, dst_ink, dst_paper,
            ) = _fit_blank(face, allow_wrap_short=True)
    else:
        (
            chosen_lines, chosen_scale, chosen_step_y, chosen_total_h,
            last_shortfall_h, last_shortfall_w, chain, cap_h_px, cjk_h_px, dst_ink, dst_paper,
        ) = _fit_blank(face)
        if chosen_lines is None and face is not None:
            (
                chosen_lines, chosen_scale, chosen_step_y, chosen_total_h,
                last_shortfall_h, last_shortfall_w, chain, cap_h_px, cjk_h_px, dst_ink, dst_paper,
            ) = _fit_blank(face, allow_condense=True)
    if chosen_lines is None and line_style and wrap and face is not None:
        # The fixed-box retry can fit the same measured face to a smaller field.
        # Estimate the scale directly when the clicked type is a display heading.
        fitted = min(.84, clear_h / max(1., face.em))
        (chosen_lines, chosen_scale, chosen_step_y, chosen_total_h,
         last_shortfall_h, last_shortfall_w, chain, cap_h_px, cjk_h_px, dst_ink, dst_paper
         ) = _fit_blank(face, allow_condense=True, allow_wrap_short=True,
                        scales=(fitted, .85*fitted, .7*fitted))
    saved_face: _BlankFace | None = face
    mrc_fallback_ink = face.mrc_rgb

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
                if target_uimg.bilevel and found_ref and found_ref[1] and text.isascii():
                    sample, exemplar, peers = found_ref
                    margin = pymupdf.Rect(rect_disp)
                    margin.x1 = margin.x0 + margin_w_pt
                    line = _matched_blank_line(page, target_uimg, sample, exemplar, peers, text,
                                               margin.width * target_uimg.sx, margin.height * target_uimg.sy, family, line_style=line_style)
                    if line and _paint_blank_margin(page, target_uimg, line, margin, click_disp.y):
                        log = provenance.log_entry(page=page_number, rect=rect, mode=mode)
                        log["selections"] = [rect]
                        overlay.write_raster_log(doc, [log])
                        chars = [c for c in text if not c.isspace()]
                        font = os.path.basename(line[0].chain.primary)
                        return dict(page=page_number, rect=list(rect), affected_rect=list(rect), mode=mode,
                                    route=info.route, encoding="vector-margin", align="left", text_source="none",
                                    blank_wrapped=True, wrapped_lines=1, lines=[text], size_scale=1.,
                                    cloned=[], rendered=chars, cloned_count=0, rendered_count=len(chars),
                                    fallback_font=font, overflow=False, extra_width_pt=0.,
                                    characters=[dict(char=c, source="rendered", font=font) for c in chars])
                use_saved_vec = bool(
                    saved_face is not None
                    and saved_face.cap_h_px
                )
                vec_cap_px = saved_face.cap_h_px if use_saved_vec else cap_h_px
                cap_pt = vec_cap_px / max(target_uimg.sy, 1e-6)
                cjk_pt = cjk_h_px / max(target_uimg.sy, 1e-6)
                thin_ascii = bool(
                    text.isascii()
                    and use_saved_vec
                    and saved_face is not None
                    and saved_face.stroke_ratio is not None
                    and saved_face.stroke_ratio < 0.082
                )
                if text.isascii():
                    pm_font = pymupdf.Font("cour" if thin_ascii else "helv")
                    cap_ratio_v = 0.562 if thin_ascii else 0.718
                else:
                    pm_font = fonts.subset_font("korea", text)
                    cap_ratio_v = 0.72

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

                vec_choice: tuple[list[tuple[str, float]], float, float, float, float, float] | None = None
                # An uncovered margin can be narrower than the calibrated face.
                # Fit the same physical cap height and font to the available width.
                natural_em = cjk_pt / .84 if has_cjk else cap_pt / cap_ratio_v
                single_scale = min(MIN_SIZE_SCALE, (margin_w_pt-1) /
                                   max(1., pm_font.text_length(text, fontsize=natural_em)),
                                   margin_h_pt / max(1., cap_pt))
                for size_scale in (1.0, 0.95, 0.90, MIN_SIZE_SCALE, single_scale):
                    sc_cap_pt = cap_pt * size_scale
                    sc_cjk_pt = cjk_pt * size_scale
                    fs_pt = max(5.0, (sc_cjk_pt / 0.84) if has_cjk else (sc_cap_pt / cap_ratio_v))
                    box_h_pt = max(sc_cap_pt * 1.15, fs_pt * 0.95)
                    wrapped_v = _wrap_pt(text, fs_pt, max(4.0, margin_w_pt - 1.0))
                    if not wrapped_v:
                        continue
                    widths_v = [(ln, max(2.0, float(pm_font.text_length(ln, fontsize=fs_pt)))) for ln in wrapped_v]
                    max_wv = max(w for _, w in widths_v)
                    step_v = max(box_h_pt * 1.08, sc_cap_pt * 1.25)
                    tight_v = box_h_pt * 1.02
                    tot_hv = sc_cap_pt if len(widths_v) == 1 else (len(widths_v) - 1) * step_v + box_h_pt
                    if tot_hv > margin_h_pt + 0.5 and len(widths_v) > 1:
                        step_v = tight_v
                        tot_hv = (len(widths_v) - 1) * step_v + box_h_pt
                    if tot_hv <= margin_h_pt + 0.5 and max_wv <= margin_w_pt + 0.5:
                        vec_choice = (widths_v, size_scale, fs_pt, sc_cap_pt, step_v, tot_hv)
                        break

                if vec_choice is not None:
                    widths_v, vec_scale, fs_pt, sc_cap_pt, step_v, tot_hv = vec_choice
                    mid_y_pt = click_disp.y if click_disp is not None else 0.5 * (rect_disp.y0 + rect_disp.y1)
                    if len(widths_v) == 1 and use_saved_vec and saved_face is not None:
                        base_y0 = mid_y_pt + (saved_face.baseline_offset * vec_scale) / max(target_uimg.sy, 1e-6)
                        base_y0 = max(rect_disp.y0 + sc_cap_pt + 0.5, min(rect_disp.y1 - 0.5, base_y0))
                        top_y_pt = base_y0 - sc_cap_pt
                    else:
                        top_y_pt = max(
                            rect_disp.y0 + 0.5,
                            min(rect_disp.y1 - tot_hv - 0.5, mid_y_pt - 0.5 * tot_hv),
                        )
                        base_y0 = top_y_pt + sc_cap_pt
                    placed_v: list[tuple[str, pymupdf.Rect]] = []
                    for idx_v, (ln_txt, ln_w) in enumerate(widths_v):
                        base_i = base_y0 + idx_v * step_v
                        ly0_pt = max(rect_disp.y0, base_i - sc_cap_pt)
                        ly1_pt = min(rect_disp.y1, base_i + 0.20 * sc_cap_pt)
                        lx0_pt = rect_disp.x0
                        lx1_pt = min(rect_disp.x0 + margin_w_pt, lx0_pt + ln_w)
                        origin_v = pymupdf.Point(lx0_pt, base_i) * page.derotation_matrix
                        sx_v = min(1.0, (lx1_pt - lx0_pt) / max(ln_w, 1e-6))
                        overlay.write_upright_text(page, origin_v, ln_txt, pm_font, fs_pt, scale_x=sx_v, render_mode=0)
                        placed_v.append((ln_txt, rect_from_displayed(page, pymupdf.Rect(lx0_pt, ly0_pt, lx1_pt, ly1_pt))))
                    log = provenance.log_entry(page=page_number, rect=rect, mode=mode)
                    log["selections"] = [rect]
                    overlay.write_raster_log(doc, [log])
                    rect_out = [round(float(v), 2) for v in rect]
                    return {
                        "page": page_number,
                        "rect": rect_out,
                        "affected_rect": rect_out,
                        "mode": mode,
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
            "mode": mode,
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
    if face and len(chosen_lines) == 1 and click_y is not None:
        block_top = click_y + face.baseline_offset * chosen_scale + chosen_lines[0][2]
    block_top = max(float(cy0), min(float(cy1) - chosen_total_h, block_top))
    base0 = block_top - chosen_lines[0][2]

    # Composite wrapped lines onto blank paper (no erase_region needed).
    dirty_images: dict[int, tuple[np.ndarray, bool]] = {}
    placed_lines: list[tuple[str, pymupdf.Rect]] = []
    glyphs = []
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
        glyphs.append((ln_text, alpha, cx0+px_rel, cy0+py_rel))
        lx0, ly0 = float(cx0 + px_rel), float(cy0 + py_rel)
        lx1, ly1 = float(min(cx1, cx0 + px_rel + gw)), float(min(cy1, cy0 + py_rel + gh))
        l_disp = target_uimg.upright_to_disp_rect(lx0, ly0, lx1, ly1)
        placed_lines.append((ln_text, rect_from_displayed(page, l_disp)))

    area = pymupdf.Rect(placed_lines[0][1])
    for _, line_box in placed_lines[1:]:
        area |= line_box
    gate = _make_gate(doc, page, target_uimg, rect, (cx0, cy0, cx1, cy1), area, [],
                      "left", text, glyphs, blank=True)
    before_raw_blank = target_uimg.raw.copy() if parent_xref is not None else None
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
        mrc_ink = mrc_fallback_ink
        if mrc_ink is None:
            mrc_ink = _sample_page_dominant_ink(page, blank_paper_rgb)
        raw_painted_blank = (
            (target_uimg.raw[..., 0] != before_raw_blank[..., 0])
            if before_raw_blank is not None
            else None
        )
        _contrast_mrc_foreground(
            doc, page, parent_xref, top_p, paint_rect, dirty_images,
            target_ink=mrc_ink,
            paint_mask_raw=raw_painted_blank,
            mask_placement=target_p,
        )

    log = provenance.log_entry(page=page_number, rect=rect, mode=mode)
    log["selections"] = [rect]
    encoding_used = _reencode_dirty_images(doc, page, dirty_images, imgs, target_p, log, gate=gate)

    hidden = []
    if calibrated:
        for x, y, spelling, tile in word_parts:
            left = cx0 + x
            top = cy0 + py_rel + y
            disp = target_uimg.upright_to_disp_rect(left, top, left + tile.shape[1], top + tile.shape[0])
            hidden.append((spelling, rect_from_displayed(page, disp)))
            overlay.insert_hidden_text(page, hidden[-1][1], spelling)
    else:
        for ln_text, ln_rect in placed_lines:
            if ln_text.strip():
                hidden.append((ln_text.strip(), ln_rect))
                overlay.insert_hidden_text(page, ln_rect, ln_text.strip())
    overlay.write_raster_log(doc, [log])

    rect_out = [round(float(v), 2) for v in rect]
    return {
        "scan_gate": _gate_hidden(gate, hidden, []),
        "page": page_number,
        "rect": rect_out,
        "affected_rect": rect_out,
        "mode": mode,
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
def _align_physical_runs(old, new, parts):
    """Break LCS ties in favour of keeping connected source letters together."""
    matches = scan_synth.alignment(old, new)
    joined = [ids for ids in parts if len(ids) > 1]
    if not joined:
        return matches

    def score(candidate):
        output = {i:j for j,i in candidate.items()}
        intact = sum(len(ids) == 1 and ids[0] in output for ids in parts)
        splits = 0
        for ids in joined:
            indices = [output.get(i) for i in ids]
            if None in indices:
                continue
            if indices[-1]-indices[0]+1 == len(ids):
                intact += len(ids)
            else:
                splits += 1
        return -splits, intact

    best = score(matches)
    unavailable = set()
    for ids in joined:
        start, end = ids[0], ids[-1]+1
        if start < 0 or tuple(range(start,end)) != ids:
            # A printed component includes an unlabelled optical cell.
            unavailable.update(ids)
            continue
        letters = old[start:end]
        if not any(new[j:j+len(letters)] == letters for j in range(len(new)-len(letters)+1)):
            unavailable.update(ids)
            continue
        for j in range(len(new)-len(letters)+1):
            if new[j:j+len(letters)] != letters:
                continue
            # Pin the unbroken component, retaining the longest possible
            # subsequences on both sides of this occurrence.
            prefix = scan_synth.alignment(old[:start], new[:j])
            tail = j+len(letters)
            suffix = scan_synth.alignment(old[end:], new[tail:])
            candidate = {**prefix, **{j+k:i for k,i in enumerate(ids)},
                         **{tail+k:end+i for k,i in suffix.items()}}
            if len(candidate) == len(matches) and score(candidate) > best:
                matches = candidate
                best = score(candidate)
    if unavailable:
        # When a joined source cannot travel, a tied spelling alignment may
        # preserve a different, intact glyph (e.g. H versus joined FT).
        positions = [i for i in range(len(old)) if i not in unavailable]
        candidate = {j:positions[i] for j,i in
                     scan_synth.alignment([old[i] for i in positions], new).items()}
        if len(candidate) == len(matches) and score(candidate) > best:
            matches = candidate
    return matches


def _fit_retained_run(plans, positions, left, right, align, observation, *, fixed_indices=()):
    """Place each intact source run under one translation and reserve its real ink width."""
    fitted = list(positions)
    groups = []
    for i, g in enumerate(plans):
        prev = plans[i-1] if i else None
        if (g.retained and prev and prev.retained and
                g.source_index == prev.source_index+len(scan_synth.graphemes(prev.char))):
            groups[-1].append(i)
        else:
            groups.append([i])
    boxes = []
    for group in groups:
        i = group[0]
        g = plans[i]
        x, y = positions[i]
        width = g.alpha.shape[1] if g.alpha is not None else max(1, round(g.advance_px))
        if g.retained:
            first = g.source_xy[0]
            width = math.ceil(max(plans[j].source_xy[0]+plans[j].core_w-first for j in group))
            if g.source_index in fixed_indices or (i == 0 and g.source_index == 0 and align == "left"):
                x = round(first)
                left = min(left, x)
        boxes.append([x, width])
    minimum = sum(w for _,w in boxes)
    if minimum > right-left:
        fixed = sum(w for group, (_,w) in zip(groups, boxes) if plans[group[0]].retained)
        capacity = right-left-fixed
        free_width = minimum-fixed
        if capacity < sum(1 for g in groups if not plans[g[0]].retained):
            raise ScanRefusal("no_room", {"reason":"intact_letters_exceed_run"})
        for group, box in zip(groups, boxes):
            g = plans[group[0]]
            if g.retained:
                continue
            width = max(1, math.floor(box[1]*capacity/free_width))
            if g.alpha is not None and width < g.alpha.shape[1]:
                old_h, old_w = g.alpha.shape
                ratio = width/old_w
                h = max(1, round(old_h*ratio))
                x, y = fitted[group[0]]
                fitted[group[0]] = x, y+int(np.clip(round(g.dy_top*(ratio-1)), 0, old_h-h))
                g.dy_top *= ratio
                g.core_left = round(g.core_left*ratio)
                g.core_w = max(1, round(g.core_w*ratio))
                g.bearing *= ratio
                g.alpha = cv2.resize(g.alpha, (width,h), interpolation=cv2.INTER_AREA)
            box[1] = width
    edge = left
    for box in boxes:
        box[0] = max(edge, box[0])
        edge = box[0]+box[1]
    edge = right
    for box in reversed(boxes):
        box[0] = min(box[0], edge-box[1])
        edge = box[0]
    for idx, (group, (x, _)) in enumerate(zip(groups, boxes)):
        g = plans[group[0]]
        if not g.retained:
            fitted[group[0]] = x, fitted[group[0]][1]
            continue
        shift = x-round(g.source_xy[0])
        lo = boxes[idx-1][0]+boxes[idx-1][1] if idx else left
        hi = boxes[idx+1][0] if idx+1 < len(boxes) else right
        source_x = round(g.source_xy[0])
        if abs(shift) == 1 and lo <= source_x and source_x+boxes[idx][1] <= hi:
            # Resolving a single rounding sample should leave an original
            # printed component stationary when its whole outline still fits.
            shift = 0
            boxes[idx][0] = source_x
        # A coarse foreground sample must travel whole cells when possible.
        if "fg" in observation.layers:
            step = max(1, round(observation.layer_to_window["fg"][0]))
            aligned = round(shift/step)*step
            start = round(g.source_xy[0])+aligned
            if lo <= start and start+boxes[idx][1] <= hi:
                shift = aligned
        for j in group:
            sx, sy = plans[j].source_xy
            fitted[j] = round(sx)+shift, round(sy)
    return _close_append_joins(plans, groups, fitted, left)


def _close_append_joins(plans, groups, fitted, left):
    """Pull letters drawn after intact source letters to the source's own letter gap.

    An append such as 접수 -> 접수신청서 keeps 접수 as printed. The added letters were placed
    from font advances, whose side bearings could open a visibly wider gap that reads as a
    space. Gaps are measured on actual ink. Only pull left, never overlap, and move the
    following new letters by the same amount. Tight source runs (digits) are left as they are."""
    def ink(g):
        if g.alpha is not None:
            # Any painted sample counts, as in the overlap check (matte > 0).
            cols = np.flatnonzero((g.alpha > 0).any(axis=0))
            if cols.size:
                return int(cols[0]), int(cols[-1]) + 1
        return g.core_left, g.core_left + g.core_w
    gaps = []
    for group in groups:
        for a, b in zip(group, group[1:]):
            ga, gb = plans[a], plans[b]
            if ga.source_xy is None or gb.source_xy is None:
                continue
            gap = (gb.source_xy[0] + ink(gb)[0]) - (ga.source_xy[0] + ink(ga)[1])
            if gap >= 0:
                gaps.append(gap)
    if not gaps:
        return fitted
    # Keep at least two samples of paper so antialiased edges never touch.
    target = max(2., float(np.median(gaps)))
    out = list(fitted)
    for k in range(1, len(groups)):
        p_i, c_i = groups[k-1][-1], groups[k][0]
        prev, cur = plans[p_i], plans[c_i]
        if not prev.retained or cur.retained or cur.alpha is None:
            continue
        delta = (out[c_i][0] + ink(cur)[0]) - (out[p_i][0] + ink(prev)[1] + target)
        if delta < 1:
            continue
        delta = int(math.floor(delta))
        run, closed = [], False
        for group in groups[k:]:
            if plans[group[0]].retained:
                closed = True
                break
            run.extend(group)
        # Letters inserted before more intact letters would only move the gap to their right.
        if closed or out[run[0]][0] - delta < left:
            continue
        for j in run:
            x, y = out[j]
            out[j] = x - delta, y
    return out


@dataclass
class _RepeatedRun:
    start: int
    stop: int
    donors: list
    minimum_shift: int
    maximum_shift: int
    shift: int


def _repeated_run(plans, positions, old, left, right, tail):
    """Find a second occurrence of a registered run in the inserted material."""
    from difflib import SequenceMatcher

    kept = [i for i, g in enumerate(plans) if g.retained is not None]
    if not kept or len(kept) == len(plans) or kept != list(range(kept[0], kept[-1]+1)):
        return None
    donors = [plans[i] for i in kept]
    letters = []
    boundaries = {0: 0}
    for index, g in enumerate(donors, 1):
        if g.source_index != len(letters):
            return None
        letters.extend(scan_synth.graphemes(g.char))
        boundaries[len(letters)] = index
    if letters != old:
        return None
    matches = []
    for lo, hi in ((0, kept[0]), (kept[-1]+1, len(plans))):
        extra = [g.char for g in plans[lo:hi]]
        for a, b, size in SequenceMatcher(None, old, extra, autojunk=False).get_matching_blocks():
            if size < 2:
                continue
            if a not in boundaries or a+size not in boundaries:
                return None  # The occurrence cuts a connected source glyph.
            text = old[a:a+size]
            if sum(old[i:i+size] == text for i in range(len(old)-size+1)) != 1:
                return None
            matches.append((lo+b, lo+b+size, donors[boundaries[a]:boundaries[a+size]]))
    if len(matches) != 1:
        return None
    start, stop, sources = matches[0]
    # Neighbours keep their complete parent footprints and the same tail plan.
    if start:
        previous = plans[start-1]
        if previous.alpha is None:
            return None
        left = max(left, positions[start-1][0]+previous.alpha.shape[1]+1)
    if stop < len(plans):
        right = min(right, positions[stop][0]-1)
    first = min(round(g.source_xy[0]) for g in sources)
    end = max(round(g.source_xy[0])+g.core_w for g in sources)
    low, high = math.ceil(left-first), math.floor(right-end)
    if low > high:
        return None
    shift = min(max(0, low), high)
    if shift and tail is None:
        return None
    return _RepeatedRun(start, stop, sources, low, high, shift)


class _TryRepeatedRun(Exception):
    def __init__(self, gate, run):
        self.gate = gate
        self.run = run


_repeat_mode = ContextVar("scan_repeated_source_run", default=None)


def _run_matches(window, after, run, dx, dy):
    """Compare each copied sample on every native plane of the saved revision."""
    for g in run.donors:
        part = g.retained
        y, x = np.nonzero(part.mask)
        x = x + part.bbox[0] - window.origin[0]
        y = y + part.bbox[1] - window.origin[1]
        for name, original in window.layers.items():
            yy, xx = scan_move.layer_indices(window, name, y, x)
            by, bx = scan_move.layer_indices(window, name, y+dy, x+dx)
            h, w = original.shape[:2]
            if (min(xx.min(), bx.min(), yy.min(), by.min()) < 0 or
                    max(xx.max(), bx.max()) >= w or max(yy.max(), by.max()) >= h):
                return False
            if not np.array_equal(original[yy, xx], after.layers[name][by, bx]):
                return False
    return True


def _checked_repeated_run(fn):
    @wraps(fn)
    def run(doc, *args, **kwargs):
        if _repeat_mode.get() is not None:
            return fn(doc, *args, **kwargs)
        token = _repeat_mode.set("probe")
        try:
            try:
                return fn(doc, *args, **kwargs)
            except _TryRepeatedRun as proposed:
                gate, repeated = proposed.gate, proposed.run
            original_faces = _scan_samples.get()["original_faces"]
            mode = "parent"
            data = doc.tobytes()
            # The parent may have reconstructed an exact run with donor mattes.
            # Leave that drawing alone if it already has one legal translation.
            for alternative in ("parent", "copy"):
                cache = _scan_samples.set({"original_faces": original_faces})
                state = []
                _repeat_mode.set(state if alternative == "copy" else "parent")
                try:
                    with pymupdf.open(stream=data, filetype="pdf") as trial:
                        report = fn(trial, *args, **kwargs)
                        if not report.get("scan_gate") or report.get("status") == "no_room":
                            break
                        if alternative == "parent":
                            after = reopen_window(trial, gate.before)
                            if any(_run_matches(gate.before, after, repeated, dx, dy)
                                   for dx, dy in (scan_move._shift(gate.plan.registration.frame, step)
                                       for step in range(repeated.minimum_shift, repeated.maximum_shift+1))):
                                break
                        elif state:
                            from . import scancheck

                            if any(scancheck.check(item.before, reopen_window(trial, item.before),
                                                   item.plan).failures for item in report["scan_gate"]):
                                break
                            for window, source, vector in state:
                                if not _run_matches(window, reopen_window(trial, window), source, *vector):
                                    break
                            else:
                                mode = "copy"
                except (ValueError, RuntimeError, scan_tail.Unproved, scan_face.InadmissibleFace):
                    break
                finally:
                    _scan_samples.reset(cache)
            _repeat_mode.set([] if mode == "copy" else "parent")
            return fn(doc, *args, **kwargs)
        finally:
            _repeat_mode.reset(token)
    return run


@dataclass
class _TailAttempt:
    plan: scan_tail.Tail | None = None


def _edit_printed_doc(*args, **kwargs):
    attempt = _TailAttempt()
    try:
        result = _plan_printed_doc(*args, **kwargs, attempt=attempt)
    except (ScanRefusal, scan_tail.Unproved):
        if attempt.plan is None:
            raise
        scan_face.retry_without_tail()
    if attempt.plan is not None and result.get("tail") is None:
        # A late fit refusal or an alternative writer cannot certify this plan.
        scan_face.retry_without_tail()
    return result


def _plan_printed_doc(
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
    allow_push: bool = False,
    max_right_disp: float | None = None,
    enforce_room: bool = False,
    allow_blank_wrap: bool = False,
    snap_to_ink: bool = True,
    measure_only: bool = False,
    vertical_upright_cjk: int = 0,
    is_vertical: bool = False,
    restore_rotation: int | None = None,
    source_word: str | None = None,
    attempt: _TailAttempt,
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

    imgs = _clicked_stack(all_placements, rect)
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
                    raw_m = _source_pixels(doc, mx)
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
        allow_blank_wrap and not measure_only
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
        if _redraw_probe.get() is not None:
            raise ScanRefusal("ambiguous_target", {"reason": "rsr_source_cell_unlocated"})
        return _type_blank_in_region(
            doc, page, page_number, rect, new_text,
            info=info, imgs=imgs, top_p=top_p, target_p=target_p,
            target_uimg=target_uimg, parent_xref=parent_xref,
            ux0=ux0, uy0=uy0, ux1=ux1, uy1=uy1, font_class=font_class,
            allow_ocr=use_ocr, click_y=0.5 * (uy0 + uy1),
            click_disp=pymupdf.Point(rect_disp.x0, 0.5 * (rect_disp.y0 + rect_disp.y1)),
        )

    # 1. Discover character boxes on the current page (text layer first, else optional local OCR).
    page_chars = _text_layer_chars(page, spans)
    text_source = "text_layer" if page_chars else "none"
    if use_ocr and not any(c.bbox_disp.intersects(rect_disp) for c in page_chars):
        detected = _ocr_chars(page)
        if detected:
            known = [s.bbox_disp for s in page_chars]
            page_chars.extend(c for c in detected if not any(c.bbox_disp.intersects(b) for b in known))
            text_source = "ocr"

    seed = zlib.crc32(f"{page_number}|{rect.x0:.2f},{rect.y0:.2f},{rect.x1:.2f},{rect.y1:.2f}".encode())
    orig_rect_disp = rect_disp

    # Identify hidden/OCR chars inside the original input selection BEFORE snapping to real ink.
    orig_in_rect: list[tuple[int, _CharBox]] = []
    for idx_c, cb in enumerate(page_chars):
        cx = (cb.bbox_disp.x0 + cb.bbox_disp.x1) * 0.5
        cy = (cb.bbox_disp.y0 + cb.bbox_disp.y1) * 0.5
        if orig_rect_disp.x0 - 0.5 <= cx <= orig_rect_disp.x1 + 0.5 and orig_rect_disp.y0 - 0.5 <= cy <= orig_rect_disp.y1 + 0.5:
            orig_in_rect.append((idx_c, cb))
    orig_in_rect.sort(key=lambda it: it[1].bbox_disp.x0)

    # Never trust hidden-layer word/char boxes for pixel work: locate the target word's real ink
    # via connected components in an expanded window bounded by >= 0.25 em inter-word gaps.
    raw_rx0, raw_ry0, raw_rx1, raw_ry1 = target_uimg.disp_to_upright(rect_disp)
    raw_px_bounds = (
        max(0, int(math.floor(raw_rx0 + 1e-4))),
        max(0, int(math.floor(raw_ry0 + 1e-4))),
        min(img_w, int(math.ceil(raw_rx1 - 1e-4))),
        min(img_h, int(math.ceil(raw_ry1 - 1e-4))),
    )
    # Optical registration depends only on the selected source lettering.
    if vertical_upright_cjk and source_word:
        narrowed = _column_word_hint(target_uimg, raw_px_bounds, source_word, vertical_upright_cjk)
        if narrowed != raw_px_bounds:
            ux0, uy0, ux1, uy1 = raw_px_bounds = narrowed
    registered = (_recognized_word_slots(target_uimg, raw_px_bounds, source_word)
                  if source_word and not is_vertical and not orig_in_rect else None)
    if not registered and source_word and not is_vertical and not orig_in_rect:
        registered = _struck_word_slots(target_uimg, raw_px_bounds, source_word)
    if registered:
        for char, slot in zip(source_word, registered.syllables):
            box = target_uimg.upright_to_disp_rect(slot.x0, slot.y0, slot.x1, slot.y1)
            cb = _CharBox(char, box, box.bl, box.width, False, "ocr", 1., -1, -1)
            orig_in_rect.append((len(page_chars), cb))
            page_chars.append(cb)
    located = registered or (
        _locate_target_word_ink(
            target_uimg,
            ux0,
            uy0,
            ux1,
            uy1,
            page_chars=page_chars,
            orig_in_rect=orig_in_rect,
            new_text=new_text,
            raw_px_bounds=raw_px_bounds,
            allow_bilevel_snap=enforce_room,
            seed=seed,
        )
        if snap_to_ink
        else None
    )
    ink_snapped = bool(located is not None and located.drifted)
    real_ink_rect = rect
    if located is not None:
        ux0, uy0, ux1, uy1 = located.work_x0, located.work_y0, located.work_x1, located.work_y1
        real_ink_rect = rect_from_displayed(
            page,
            target_uimg.upright_to_disp_rect(
                located.erase_x0, located.erase_y0, located.erase_x1, located.erase_y1,
            ),
        )
    elif enforce_room and target_uimg.axis_aligned and raw_px_bounds is not None:
        # When snap_to_ink is disabled (e.g. vertical columns) or rejected (merged frame), expand
        # into the 0.5 pt raster_selection inset ONLY where actual ink sits so perimeter residue
        # is erased without ever letting new glyphs paint into empty paper outside the word box.
        rx0_b = max(0, min(ux0, raw_px_bounds[0]))
        ry0_b = max(0, min(uy0, raw_px_bounds[1]))
        rx1_b = min(img_w, max(ux1, raw_px_bounds[2]))
        ry1_b = min(img_h, max(uy1, raw_px_bounds[3]))
        if target_uimg.bilevel and target_uimg.upright is not None and (rx0_b < ux0 or ry0_b < uy0 or rx1_b > ux1 or ry1_b > uy1):
            raw_b_ink = target_uimg.upright[ry0_b:ry1_b, rx0_b:rx1_b, 0] < 128
            if raw_b_ink.any():
                ys_ri = np.flatnonzero(raw_b_ink.any(axis=1))
                xs_ri = np.flatnonzero(raw_b_ink.any(axis=0))
                ux0 = min(ux0, rx0_b + int(xs_ri[0]))
                ux1 = max(ux1, rx0_b + int(xs_ri[-1]) + 1)
                uy0 = min(uy0, ry0_b + int(ys_ri[0]))
                uy1 = max(uy1, ry0_b + int(ys_ri[-1]) + 1)
        else:
            ux0, uy0, ux1, uy1 = rx0_b, ry0_b, rx1_b, ry1_b
    base_eff_rect = (
        rect_from_displayed(page, target_uimg.upright_to_disp_rect(ux0, uy0, ux1, uy1))
        if ink_snapped
        else rect
    )
    if ink_snapped:
        rect_disp = target_uimg.upright_to_disp_rect(ux0, uy0, ux1, uy1)

    # Pre-reconstruct the target region background once so striped, gradient, and photo backdrops
    # separate cleanly from ink strokes during measurement AND can be reused directly in Step 5.
    pre_erased_patch: np.ndarray | None = None
    before_roi_pre: np.ndarray | None = None
    roi_diff: np.ndarray | None = None
    roi_ink_mask: np.ndarray | None = None
    roi_peak = 0.0
    if target_uimg.axis_aligned and target_uimg.upright is not None:
        before_roi_pre = target_uimg.upright[uy0:uy1, ux0:ux1].copy()
        if target_uimg.bilevel:
            # Measure stroke width & font class directly from 1-bit ink; only strip
            # unbroken edge-aligned underline/cell rules so letter serifs & crossbars stay intact.
            raw_ink_b = before_roi_pre[..., 0] < 128
            clean_ink_b = raw_ink_b
            rh_b, rw_b = raw_ink_b.shape
            if rw_b >= max(24, int(round(2.2 * max(8, rh_b)))):
                r_solid = raw_ink_b.mean(axis=1) >= 0.95
                if r_solid.any() and not r_solid.all():
                    edges_r = np.flatnonzero(np.diff(np.r_[False, r_solid, False]))
                    band_e = max(2, int(round(0.18 * rh_b)))
                    max_t_r = max(4, int(round(0.14 * rh_b)))
                    copied_r = False
                    for ra, rb in edges_r.reshape(-1, 2):
                        if (rb - ra) <= max_t_r and (rb <= band_e or ra >= rh_b - band_e):
                            if not copied_r:
                                clean_ink_b = raw_ink_b.copy()
                                copied_r = True
                            clean_ink_b[ra:rb, :] = False
            if int(clean_ink_b.sum()) >= 8:
                roi_ink_mask = clean_ink_b
                roi_diff = clean_ink_b.astype(np.float32) * 255.0
                roi_peak = 255.0
            elif int(raw_ink_b.sum()) >= 8:
                roi_ink_mask = raw_ink_b
                roi_diff = raw_ink_b.astype(np.float32) * 255.0
                roi_peak = 255.0
        else:
            pre_erased_patch = erase.erase_patch(
                np.ascontiguousarray(target_uimg.upright),
                (ux0, uy0, ux1, uy1),
                protect_lines=True,
                seed=seed,
            )
            roi_diff = np.max(
                np.abs(before_roi_pre.astype(np.float32) - pre_erased_patch.astype(np.float32)),
                axis=2,
            )
            nz_roi = roi_diff[roi_diff > 12.0]
            if nz_roi.size >= 4:
                roi_peak = float(np.percentile(nz_roi, 92))
                if roi_peak >= 20.0:
                    roi_ink_mask = roi_diff > max(18.0, min(85.0, 0.28 * roi_peak))

    target_bg_override = (
        (ux0, uy0, pre_erased_patch.astype(np.float32))
        if pre_erased_patch is not None
        else None
    )

    # Ephemeral segmentation memos for THIS edit only (never leave this call).
    seg_memo: dict[int, _SegmentedGlyph | None] = {}
    line_ink_memo: dict[tuple[int, int], _LineInkInfo | None] = {}
    syl_seg_memo: dict[tuple[int, int, int], _SegmentedGlyph | None] = {}
    span_chars_map: dict[int, list[tuple[int, _CharBox]]] = {}
    line_chars_map: dict[int, list[tuple[int, _CharBox]]] = {}
    for idx_c, cb in enumerate(page_chars):
        span_chars_map.setdefault(cb.span_id, []).append((idx_c, cb))
        line_chars_map.setdefault(cb.line_id, []).append((idx_c, cb))

    def _get_line_ink(line_id: int, src_uimg: _UprightImage) -> _LineInkInfo | None:
        key = (line_id, src_uimg.placement.xref)
        if key not in line_ink_memo:
            litems = [
                (ic, cb_i)
                for ic, cb_i in line_chars_map.get(line_id, [])
                if _uimg_for_point_disp(
                    pymupdf.Point(
                        0.5 * (cb_i.bbox_disp.x0 + cb_i.bbox_disp.x1),
                        0.5 * (cb_i.bbox_disp.y0 + cb_i.bbox_disp.y1),
                    )
                ) is src_uimg
            ]
            line_ink_memo[key] = _build_line_ink_info(src_uimg, litems, seed=seed)
        return line_ink_memo[key]

    def _get_seg(idx_c: int, *, use_target_bg: bool = False) -> tuple[_SegmentedGlyph | None, _UprightImage | None]:
        cb = page_chars[idx_c]
        center = pymupdf.Point((cb.bbox_disp.x0 + cb.bbox_disp.x1) * 0.5, (cb.bbox_disp.y0 + cb.bbox_disp.y1) * 0.5)
        uimg = _uimg_for_point_disp(center)
        if uimg is None:
            return None, None
        if idx_c not in seg_memo:
            bg_ov = target_bg_override if (use_target_bg and uimg is target_uimg) else None
            seg_memo[idx_c] = _segment_glyph(uimg, cb, bg_override=bg_ov)
        return seg_memo[idx_c], uimg

    def _get_whole_seg(idx_c: int) -> tuple[_SegmentedGlyph | None, _UprightImage | None, _LineInkInfo | None]:
        """Segment ``idx_c`` from its real-ink line's whole segmented syllable when possible."""
        cb = page_chars[idx_c]
        center = pymupdf.Point((cb.bbox_disp.x0 + cb.bbox_disp.x1) * 0.5, (cb.bbox_disp.y0 + cb.bbox_disp.y1) * 0.5)
        uimg = _uimg_for_point_disp(center)
        if uimg is None:
            return None, None, None
        if uimg.axis_aligned and uimg.upright is not None:
            linfo = _get_line_ink(cb.line_id, uimg)
            if linfo is not None:
                syl = linfo.char_to_syllable.get(idx_c)
                if syl is not None:
                    skey = (cb.line_id, uimg.placement.xref, idx_c)
                    if skey not in syl_seg_memo:
                        syl_seg_memo[skey] = _segment_optical_syllable(
                            uimg, syl, linfo.sx0, linfo.sy0, linfo.labels,
                            linfo.crop, linfo.darkness, linfo.bg_surface, linfo.paper,
                        )
                    seg = syl_seg_memo[skey]
                    if seg is not None:
                        return seg, uimg, linfo
                if _is_cjk(cb.char):
                    # Reject unmapped/partial CJK hidden boxes rather than slicing half a glyph.
                    return None, uimg, linfo
        seg, uimg = _get_seg(idx_c)
        return seg, uimg, None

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
            items[i + 1][1].word_id == items[i][1].word_id
            and items[i + 1][1].bbox_disp.x0 - items[i][1].bbox_disp.x1 > 0.45 * max(items[i][1].bbox_disp.width, 1.0)
            for i in range(len(items) - 1)
        )
        if has_big_gap:
            last_seg, _, _ = _get_whole_seg(items[-1][0])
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
        full_hangul_bots: list[float] = []
        latin_cap_hs_pt: list[float] = []
        cjk_hs_px: list[float] = []
        full_cjk_hs_px: list[float] = []
        cjk_hs_pt: list[float] = []
        full_cjk_hs_pt: list[float] = []
        for idx_c, cb in items:
            seg, uimg, _ = _get_whole_seg(idx_c)
            if seg is None or uimg is None:
                continue
            if _is_baseline_anchor(cb.char):
                anchors.append(float(seg.core_y1))
            elif _is_cjk(cb.char):
                hangul_bots.append(float(seg.core_y1))
                if _is_full_height_cjk(cb.char):
                    full_hangul_bots.append(float(seg.core_y1))
            if _is_latin_cap(cb.char):
                latin_cap_hs_pt.append(seg.core_h / uimg.sy)
            elif _is_cjk(cb.char):
                cjk_hs_px.append(float(seg.core_h))
                cjk_hs_pt.append(seg.core_h / uimg.sy)
                if _is_full_height_cjk(cb.char):
                    full_cjk_hs_px.append(float(seg.core_h))
                    full_cjk_hs_pt.append(seg.core_h / uimg.sy)

        # Consult same line when span lacks full-height anchors (e.g. standalone punctuation or '보').
        if (not anchors and not full_hangul_bots) or (not latin_cap_hs_pt and not full_cjk_hs_pt):
            if items:
                line_id = items[0][1].line_id
                for idx_c, cb in line_chars_map.get(line_id, []):
                    if cb.span_id == span_id:
                        continue
                    seg, uimg, _ = _get_whole_seg(idx_c)
                    if seg is None or uimg is None:
                        continue
                    if not anchors and _is_baseline_anchor(cb.char):
                        anchors.append(float(seg.core_y1))
                    if not full_hangul_bots and _is_full_height_cjk(cb.char):
                        full_hangul_bots.append(float(seg.core_y1))
                    if not latin_cap_hs_pt and _is_latin_cap(cb.char):
                        latin_cap_hs_pt.append(seg.core_h / uimg.sy)
                    elif not full_cjk_hs_pt and _is_full_height_cjk(cb.char):
                        full_cjk_hs_px.append(float(seg.core_h))
                        full_cjk_hs_pt.append(seg.core_h / uimg.sy)

        use_cjk_bots = full_hangul_bots or hangul_bots
        use_cjk_hs_px = full_cjk_hs_px or cjk_hs_px
        use_cjk_hs_pt = full_cjk_hs_pt or cjk_hs_pt
        if anchors:
            base_px = float(np.median(anchors))
        elif use_cjk_bots:
            ch_med = float(np.median(use_cjk_hs_px)) if use_cjk_hs_px else 0.0
            base_px = float(np.median(use_cjk_bots)) - _HANGUL_BELOW_BASELINE * ch_med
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
        elif use_cjk_hs_pt:
            cap_pt = float(np.median(use_cjk_hs_pt)) * _CJK_TO_CAP
        elif items:
            cap_pt = float(np.median([cb.bbox_disp.height for _, cb in items])) * 0.72
        else:
            cap_pt = (uy1 - uy0) / fallback_uimg.sy * 0.72

        res = (base_px, max(1.0, cap_pt))
        span_metrics_memo[span_id] = res
        return res

    # 2. Analyse original real ink inside the snapped target word BEFORE erasing.
    orig_segs: list[tuple[_CharBox, _SegmentedGlyph | None]] = []
    probe_segments = [] if _redraw_probe.get() is not None else None
    target_anchors: list[float] = []
    target_hangul_bots: list[float] = []
    target_full_hangul_bots: list[float] = []
    target_latin_cap_hs_px: list[float] = []
    target_x_hs_px: list[float] = []
    target_asc_hs_px: list[float] = []
    target_desc_hs_px: list[float] = []
    target_desc_bots_px: list[float] = []
    target_t_hs_px: list[float] = []
    target_cjk_hs_px: list[float] = []
    target_full_cjk_hs_px: list[float] = []
    target_inks: list[np.ndarray] = []
    digit_advs_px: list[float] = []
    gaps_px: list[float] = []
    mixed_tiers_separated = False

    use_located_slots = (
        located is not None
        and len(orig_in_rect) > 0
        and len(located.syllables) == len(orig_in_rect)
    )
    # Also map 1:1 when OCR adds phantom punctuation (e.g. 'TX7Z5-' over handwritten 'TX725')
    # so same-writer glyphs ('X', '7', '5') clone from their true optical components.
    alnum_slot_map: dict[int, int] = {}
    if not use_located_slots and located is not None and len(orig_in_rect) > len(located.syllables) >= 2:
        alnum_pos = [pos_o for pos_o, (_, cb) in enumerate(orig_in_rect) if cb.char.isalnum()]
        if len(alnum_pos) == len(located.syllables):
            alnum_slot_map = {pos_o: si for si, pos_o in enumerate(alnum_pos)}
    prev_seg: _SegmentedGlyph | None = None
    for pos_o, (idx_c, cb) in enumerate(orig_in_rect):
        if use_located_slots and located is not None:
            seg = _segment_optical_syllable(
                target_uimg,
                located.syllables[pos_o],
                located.win_sx0,
                located.win_sy0,
                located.win_labels,
                located.win_crop,
                located.win_darkness,
                located.win_bg_surface,
                located.win_paper,
            )
            uimg: _UprightImage | None = target_uimg
        elif pos_o in alnum_slot_map and located is not None:
            seg = _segment_optical_syllable(
                target_uimg,
                located.syllables[alnum_slot_map[pos_o]],
                located.win_sx0,
                located.win_sy0,
                located.win_labels,
                located.win_crop,
                located.win_darkness,
                located.win_bg_surface,
                located.win_paper,
            )
            uimg = target_uimg
        elif alnum_slot_map:
            seg, uimg = None, target_uimg
        elif ink_snapped and located is not None and located.syllables:
            # Never fall back to drifted hidden char boxes when real ink was localized.
            seg, uimg, _ = _get_whole_seg(idx_c)
        else:
            seg, uimg = _get_seg(idx_c, use_target_bg=True)
        orig_segs.append((cb, seg))
        if probe_segments is not None:
            probe_segments.append((cb.char, seg if uimg is target_uimg else None))
        if seg is not None and uimg is target_uimg:
            in_y_band = (float(uy0) + 0.45 * max(4.0, float(uy1 - uy0)) <= float(seg.core_y1) <= float(uy1) + 4.0)
            if _is_baseline_anchor(cb.char) and in_y_band:
                target_anchors.append(float(seg.core_y1))
            elif _is_cjk(cb.char) and in_y_band:
                target_hangul_bots.append(float(seg.core_y1))
                if _is_full_height_cjk(cb.char):
                    target_full_hangul_bots.append(float(seg.core_y1))
            if _is_latin_cap(cb.char):
                target_latin_cap_hs_px.append(float(seg.core_h))
            elif cb.char in _X_HEIGHT_LATIN:
                target_x_hs_px.append(float(seg.core_h))
            elif cb.char in _ASCENDER_LATIN:
                target_asc_hs_px.append(float(seg.core_h))
            elif cb.char in "gpqy":
                target_desc_hs_px.append(float(seg.core_h))
                target_desc_bots_px.append(float(seg.core_y1))
            elif cb.char == "t":
                target_t_hs_px.append(float(seg.core_h))
            elif _is_cjk(cb.char):
                target_cjk_hs_px.append(float(seg.core_h))
                if _is_full_height_cjk(cb.char):
                    target_full_cjk_hs_px.append(float(seg.core_h))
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

    # Image-only (or unaligned-count drifted) real-ink syllable metrics directly from located syllables.
    has_cjk_new = any(_is_cjk(c) for c in new_text)
    all_cap_or_digit_new = (
        not has_cjk_new
        and any(c.isalnum() for c in new_text)
        and all((not c.isalpha()) or c.isupper() for c in new_text)
    )
    if located is not None and located.syllables and (not orig_in_rect or (ink_snapped and not use_located_slots)):
        prev_loc_s: _SegmentedGlyph | None = None
        loc_segs: list[_SegmentedGlyph] = []
        for syl in located.syllables:
            s_loc = _segment_optical_syllable(
                target_uimg,
                syl,
                located.win_sx0,
                located.win_sy0,
                located.win_labels,
                located.win_crop,
                located.win_darkness,
                located.win_bg_surface,
                located.win_paper,
            )
            if s_loc is None:
                prev_loc_s = None
                continue
            target_inks.append(s_loc.ink_color)
            loc_segs.append(s_loc)
            if prev_loc_s is not None:
                gap = float(s_loc.core_x0 - prev_loc_s.core_x1)
                if 0.0 <= gap <= 0.6 * max(s_loc.core_h, prev_loc_s.core_h, 6.0):
                    gaps_px.append(gap)
            prev_loc_s = s_loc

        if loc_segs:
            if has_cjk_new:
                for s_loc in loc_segs:
                    if s_loc.core_h >= 0.75 * located.line_ink_h:
                        target_cjk_hs_px.append(float(s_loc.core_h))
                        target_hangul_bots.append(float(s_loc.core_y1))
                    if s_loc.core_h >= 0.88 * located.line_ink_h:
                        target_full_cjk_hs_px.append(float(s_loc.core_h))
                        target_full_hangul_bots.append(float(s_loc.core_y1))
            else:
                # Filter out isolated frame/border bars taller than the user selection box
                # when real glyph syllables exist alongside them (e.g. stamp box border).
                sel_h_ref = max(float(uy1 - uy0), 12.0)
                non_border = [s for s in loc_segs if float(s.core_h) <= 1.35 * sel_h_ref]
                usable_segs = non_border if len(non_border) >= 2 else loc_segs
                max_seg_h = max(float(s.core_h) for s in usable_segs)
                non_tiny = [s for s in usable_segs if float(s.core_h) >= max(4.0, 0.45 * max_seg_h)]
                if non_tiny:
                    # Estimate baseline from the upper (non-descender) bottom cluster of syllables so
                    # words with multiple descenders (e.g. 'going') never pull baseline downward.
                    bots = sorted(float(s.core_y1) for s in non_tiny)
                    base_tol = max(2.5, 0.14 * max_seg_h)
                    best_cluster: list[float] = []
                    for b_ref in bots:
                        cl_b = [b for b in bots if abs(b - b_ref) <= base_tol]
                        if len(cl_b) > len(best_cluster) or (
                            len(cl_b) == len(best_cluster) and float(np.median(cl_b)) < float(np.median(best_cluster))
                        ):
                            best_cluster = cl_b
                    # If there is a clear upper cluster with >= 2 syllables separated by a descender drop
                    # (0.14..0.48 * max_seg_h) above a lower cluster, always anchor baseline to the upper cluster,
                    # provided the upper cluster actually sits in the lower half of the word box (not top dust).
                    base_est = float(np.median(best_cluster)) if best_cluster else float(np.median(bots))
                    min_plausible_base = float(uy0) + 0.55 * max(4.0, float(uy1 - uy0))
                    upper_bots = [b for b in bots if min_plausible_base <= b < base_est - max(2.5, 0.14 * max_seg_h)]
                    if len(upper_bots) >= 2:
                        u_med = float(np.median(upper_bots))
                        if 0.14 * max_seg_h <= (base_est - u_med) <= 0.48 * max_seg_h:
                            base_est = u_med
                    if base_est < min_plausible_base:
                        lower_ok = [b for b in bots if b >= min_plausible_base]
                        if lower_ok:
                            base_est = float(np.median(lower_ok))

                    base_aligned = [s for s in non_tiny if abs(float(s.core_y1) - base_est) <= base_tol]
                    if not base_aligned:
                        base_aligned = non_tiny
                    # Record descender syllables sitting distinctly below the detected baseline.
                    desc_thresh = max(2.5, 0.14 * max_seg_h)
                    for s_loc in non_tiny:
                        if float(s_loc.core_y1) > base_est + desc_thresh:
                            drop_d = float(s_loc.core_y1) - base_est
                            if drop_d <= 0.55 * max_seg_h:
                                target_desc_hs_px.append(float(s_loc.core_h))
                                target_desc_bots_px.append(float(s_loc.core_y1))

                    max_base_h = max(float(s.core_h) for s in base_aligned)
                    orig_alnum = [cb.char for _, cb in orig_in_rect if cb.char.isalnum()]
                    all_lower_orig = bool(orig_alnum) and all(c in _X_HEIGHT_LATIN for c in orig_alnum)

                    upper_tier = [s for s in base_aligned if float(s.core_h) >= 0.88 * max_base_h]
                    lower_tier = [s for s in base_aligned if 0.50 * max_base_h <= float(s.core_h) <= 0.84 * max_base_h]
                    med_word_h = float(np.median([float(s.core_h) for s in base_aligned]))

                    if all_lower_orig:
                        for s_loc in base_aligned:
                            target_x_hs_px.append(float(s_loc.core_h))
                            target_anchors.append(float(s_loc.core_y1))
                    elif (
                        upper_tier
                        and lower_tier
                        and 0.55 <= (float(np.median([float(s.core_h) for s in lower_tier])) / max(float(np.median([float(s.core_h) for s in upper_tier])), 1.0)) <= 0.82
                    ):
                        # Mixed-case Latin word (e.g. 'Board', 'Cross', 'Roman', 'which', 'under', 'going'):
                        # keep cap/ascender tier separate from x-height tier so x-height letters
                        # never dilute target_cap_h_px, and feed true per-class heights to calibration.
                        mixed_tiers_separated = True
                        for s_loc in upper_tier:
                            target_latin_cap_hs_px.append(float(s_loc.core_h))
                            target_asc_hs_px.append(float(s_loc.core_h))
                            target_anchors.append(float(s_loc.core_y1))
                        for s_loc in lower_tier:
                            target_x_hs_px.append(float(s_loc.core_h))
                            target_anchors.append(float(s_loc.core_y1))
                    elif (
                        not orig_alnum
                        and not all_cap_or_digit_new
                        and located.line_ink_h <= 1.55 * sel_h_ref
                        and 0.50 * located.line_ink_h <= med_word_h <= 0.82 * located.line_ink_h
                    ):
                        # Uniform lowercase-only word on a line whose cap/ascender height is taller.
                        mixed_tiers_separated = True
                        for s_loc in base_aligned:
                            target_x_hs_px.append(float(s_loc.core_h))
                            target_anchors.append(float(s_loc.core_y1))
                        # Subtract descender drop from line_ink_h when the word carries descenders so
                        # cap height does not equal cap+descender and poke into the line above.
                        desc_drop_est = (
                            max(0.0, float(np.median(target_desc_bots_px)) - base_est)
                            if target_desc_bots_px
                            else 0.0
                        )
                        est_cap_line = float(located.line_ink_h) - desc_drop_est
                        if target_desc_hs_px:
                            est_cap_line = max(est_cap_line, float(np.median(target_desc_hs_px)))
                        if 1.15 * med_word_h <= est_cap_line <= 1.65 * med_word_h:
                            target_latin_cap_hs_px.append(est_cap_line)
                            target_asc_hs_px.append(est_cap_line)
                    elif (
                        len(base_aligned) == 2
                        and not all_cap_or_digit_new
                        and any(c.islower() for c in new_text)
                        and 1.15 * min(float(s.core_h) for s in base_aligned) < max_base_h <= 1.60 * min(float(s.core_h) for s in base_aligned)
                        and max_base_h <= 1.28 * float(max(1.0, orig_rect_disp.height * target_uimg.sy))
                    ):
                        # Two merged optical blobs of distinct height (e.g. 'BAS'+'Is' -> 33 vs 41 px):
                        # anchor cap height to the tall blob instead of averaging them down.
                        mixed_tiers_separated = True
                        for s_loc in base_aligned:
                            if float(s_loc.core_h) >= 0.92 * max_base_h:
                                target_latin_cap_hs_px.append(float(s_loc.core_h))
                                target_asc_hs_px.append(float(s_loc.core_h))
                            else:
                                target_x_hs_px.append(float(s_loc.core_h))
                            target_anchors.append(float(s_loc.core_y1))
                    else:
                        for s_loc in base_aligned:
                            if float(s_loc.core_h) >= 0.72 * max_base_h:
                                target_latin_cap_hs_px.append(float(s_loc.core_h))
                                target_anchors.append(float(s_loc.core_y1))
                        # If a descender was also present (e.g. 'going' where 'i' wasn't in base_aligned
                        # or 'group' where all base_aligned are x-height), detect lowercase x-height vs descender.
                        if target_desc_hs_px and not target_x_hs_px and not all_cap_or_digit_new:
                            desc_med = float(np.median(target_desc_hs_px))
                            if 0.55 * desc_med <= med_word_h <= 0.84 * desc_med:
                                mixed_tiers_separated = True
                                target_latin_cap_hs_px.clear()
                                for s_loc in base_aligned:
                                    target_x_hs_px.append(float(s_loc.core_h))
                                target_latin_cap_hs_px.append(desc_med)
                                target_asc_hs_px.append(desc_med)

    # Also consult up to 8 nearest same-line neighbor chars (segmented as whole real-ink syllables)
    # to stabilize size, stroke width, and font class when the target word is short or stacked-jamo.
    nb_cjk_hs_px: list[float] = []
    nb_full_cjk_hs_px: list[float] = []
    nb_full_hangul_bots: list[float] = []
    nb_lat_cap_hs_px: list[float] = []
    nb_x_hs_px: list[float] = []
    nb_asc_hs_px: list[float] = []
    nb_desc_hs_px: list[float] = []
    nb_t_hs_px: list[float] = []
    probe = _redraw_probe.get()
    forced_index = probe.index if probe is not None else None
    neighbour_segments = []
    nb_stroke_ws: list[float] = []
    target_line_id: int | None = orig_in_rect[0][1].line_id if orig_in_rect else None
    if orig_in_rect:
        orig_ids = {idx_c for idx_c, _ in orig_in_rect}
        ref_line_id = orig_in_rect[0][1].line_id
        ref_box_h = float(np.median([cb.bbox_disp.height for _, cb in orig_in_rect]))
        t_cx = 0.5 * (rect_disp.x0 + rect_disp.x1)
        nb_pool = [
            (abs(0.5 * (cb.bbox_disp.x0 + cb.bbox_disp.x1) - t_cx), idx_c, cb)
            for idx_c, cb in line_chars_map.get(ref_line_id, [])
            if idx_c not in orig_ids
            and 0.72 * ref_box_h <= cb.bbox_disp.height <= 1.32 * ref_box_h
        ]
        nb_pool.sort(key=lambda item: item[0])
        for _, idx_c, cb in nb_pool[:8]:
            seg, uimg, _ = _get_whole_seg(idx_c)
            if seg is None or uimg is not target_uimg:
                continue
            if _is_cjk(cb.char):
                nb_cjk_hs_px.append(float(seg.core_h))
                if _is_full_height_cjk(cb.char):
                    nb_full_cjk_hs_px.append(float(seg.core_h))
                    nb_full_hangul_bots.append(float(seg.core_y1))
            elif _is_latin_cap(cb.char):
                nb_lat_cap_hs_px.append(float(seg.core_h))
            elif cb.char in _X_HEIGHT_LATIN:
                nb_x_hs_px.append(float(seg.core_h))
            elif cb.char in _ASCENDER_LATIN:
                nb_asc_hs_px.append(float(seg.core_h))
            elif cb.char in "gpqy":
                nb_desc_hs_px.append(float(seg.core_h))
            elif cb.char == "t":
                nb_t_hs_px.append(float(seg.core_h))
            sw_nb = _measure_stroke_width(seg.alpha, bilevel=target_uimg.bilevel)
            if sw_nb >= 0.6:
                nb_stroke_ws.append(sw_nb)
                if probe is not None:
                    neighbour_segments.append((seg, sw_nb))

    reg_base, reg_cap, reg_ink, dst_paper = _segment_region_components(
        target_uimg, ux0, uy0, ux1, uy1, bg_crop=pre_erased_patch,
    )
    target_x_h_px: float | None = (
        float(np.median(target_x_hs_px))
        if target_x_hs_px
        else (float(np.median(nb_x_hs_px)) if nb_x_hs_px else None)
    )

    if target_latin_cap_hs_px:
        med_lat = float(np.median(target_latin_cap_hs_px))
        nb_agrees = bool(nb_lat_cap_hs_px) and abs(med_lat - float(np.median(nb_lat_cap_hs_px))) <= 0.18 * med_lat
        # Guard against OCR char boxes polluted by stamp/frame borders above/below the glyphs,
        # but NEVER overwrite a cleanly separated upper/lower mixed-case cap tier with x-height reg_cap.
        orig_sel_h_px = float(max(1.0, orig_rect_disp.height * target_uimg.sy))
        if (
            reg_cap is not None
            and med_lat > 1.35 * reg_cap
            and not nb_agrees
            and (
                med_lat > 1.30 * orig_sel_h_px
                or (
                    not mixed_tiers_separated
                    and not (target_x_hs_px and abs(reg_cap - float(np.median(target_x_hs_px))) <= 0.18 * max(reg_cap, 1.0))
                )
            )
        ):
            med_lat = reg_cap
        target_cap_h_px = med_lat
        cjk_ref_pool = target_full_cjk_hs_px or nb_full_cjk_hs_px or target_cjk_hs_px or nb_cjk_hs_px
        target_cjk_h_px = (
            float(np.median(cjk_ref_pool))
            if cjk_ref_pool
            else target_cap_h_px / _CJK_TO_CAP
        )
    elif target_asc_hs_px and not target_cjk_hs_px:
        # Word with lowercase ascenders (e.g. 'based') and no uppercase letters: anchor cap height
        # to the measured ascender height (or matching neighbor caps) instead of guessing x/0.72.
        asc_med = float(np.median(target_asc_hs_px))
        if nb_lat_cap_hs_px and 0.82 * asc_med <= float(np.median(nb_lat_cap_hs_px)) <= 1.08 * asc_med:
            target_cap_h_px = float(np.median(nb_lat_cap_hs_px))
        else:
            target_cap_h_px = asc_med * 0.97
        cjk_ref_pool = nb_full_cjk_hs_px or nb_cjk_hs_px
        target_cjk_h_px = (
            float(np.median(cjk_ref_pool))
            if cjk_ref_pool
            else target_cap_h_px / _CJK_TO_CAP
        )
    elif target_cjk_hs_px:
        # Prefer full-height Hangul/CJK syllables so short open syllables ('보', '구') do not shrink em size.
        if target_full_cjk_hs_px:
            med_cjk = float(np.median(target_full_cjk_hs_px))
        elif nb_full_cjk_hs_px:
            med_cjk = float(np.median(nb_full_cjk_hs_px))
        else:
            med_cjk = float(max(target_cjk_hs_px))
        nb_ref_pool = nb_full_cjk_hs_px or nb_cjk_hs_px
        nb_agrees = bool(nb_ref_pool) and abs(med_cjk - float(np.median(nb_ref_pool))) <= 0.18 * med_cjk
        if reg_cap is not None and med_cjk > 1.35 * reg_cap and not nb_agrees:
            med_cjk = reg_cap
        target_cjk_h_px = med_cjk
        target_cap_h_px = (
            float(np.median(nb_lat_cap_hs_px))
            if nb_lat_cap_hs_px
            else target_cjk_h_px * _CJK_TO_CAP
        )
    elif target_x_hs_px and nb_lat_cap_hs_px:
        target_cap_h_px = float(np.median(nb_lat_cap_hs_px))
        cjk_ref_pool = nb_full_cjk_hs_px or nb_cjk_hs_px
        target_cjk_h_px = (
            float(np.median(cjk_ref_pool))
            if cjk_ref_pool
            else target_cap_h_px / _CJK_TO_CAP
        )
    elif target_x_hs_px:
        # Lowercase-only Latin word with no cap-height neighbours: convert x-height -> cap-height.
        target_cap_h_px = float(np.median(target_x_hs_px)) / 0.72
        target_cjk_h_px = target_cap_h_px / _CJK_TO_CAP
    elif reg_cap is not None:
        if has_cjk_new:
            target_cjk_h_px = reg_cap
            target_cap_h_px = reg_cap * _CJK_TO_CAP
        else:
            # When located is None on a bilevel scan, a grazed horizontal rule in the top 1-3 rows
            # of roi_ink_mask can inflate reg_cap; measure clean body height excluding edge rule rows.
            cap_use = reg_cap
            if (
                located is None
                and target_uimg.bilevel
                and roi_ink_mask is not None
                and roi_ink_mask.shape[0] >= 12
                and roi_ink_mask.shape[1] >= 16
            ):
                row_cov = roi_ink_mask.mean(axis=1)
                top_r = 0
                while top_r < min(4, roi_ink_mask.shape[0] // 4) and row_cov[top_r] >= 0.65:
                    top_r += 1
                if top_r > 0:
                    sub_ys = np.flatnonzero(roi_ink_mask[top_r:].any(axis=1))
                    if sub_ys.size >= 4:
                        clean_h = float(sub_ys[-1] - sub_ys[0] + 1)
                        if 0.65 * reg_cap <= clean_h < reg_cap - 1.5:
                            cap_use = clean_h
            target_cap_h_px = cap_use
            target_cjk_h_px = cap_use / _CJK_TO_CAP
    elif orig_in_rect:
        target_cap_h_px = float(np.median([cb.bbox_disp.height for _, cb in orig_in_rect])) * target_uimg.sy * 0.72
        target_cjk_h_px = target_cap_h_px / _CJK_TO_CAP
    else:
        target_cap_h_px = max(6.0, 0.68 * (uy1 - uy0))
        target_cjk_h_px = target_cap_h_px / _CJK_TO_CAP

    measured_hangul_bot_px: float | None = None
    hangul_bot_pool = target_full_hangul_bots or nb_full_hangul_bots or target_hangul_bots
    if target_anchors:
        target_baseline_px = float(np.median(target_anchors))
        if hangul_bot_pool:
            measured_hangul_bot_px = float(np.median(hangul_bot_pool))
    elif hangul_bot_pool:
        measured_hangul_bot_px = float(np.median(hangul_bot_pool))
        target_baseline_px = measured_hangul_bot_px - _HANGUL_BELOW_BASELINE * target_cjk_h_px
    elif reg_base is not None:
        if has_cjk_new:
            measured_hangul_bot_px = reg_base
            target_baseline_px = reg_base - _HANGUL_BELOW_BASELINE * target_cjk_h_px
        else:
            target_baseline_px = reg_base
    elif orig_in_rect and orig_in_rect[0][1].has_baseline:
        target_baseline_px = float((orig_in_rect[0][1].origin_disp * target_uimg.m_d2u).y)
    else:
        target_baseline_px = float(uy0) + 0.80 * (uy1 - uy0)

    # When optical localization failed (e.g. underline/frame merged with the word), anchor
    # baseline to actual measured ROI ink bottom instead of sitting in empty paper below ink.
    if (
        located is None
        and not target_anchors
        and not has_cjk_new
        and roi_ink_mask is not None
        and roi_ink_mask.any()
    ):
        roi_ys_b = np.flatnonzero(roi_ink_mask.any(axis=1))
        if roi_ys_b.size >= 4:
            real_ink_bot = float(uy0 + int(roi_ys_b[-1]) + 1)
            if target_baseline_px > real_ink_bot + 0.5:
                target_baseline_px = real_ink_bot

    # For pure all-cap/digit optical words whose individual syllables span varying vertical heights
    # (e.g. hanging '7' in '19871', slanted handwritten '1587'), align target cap height & baseline
    # to the word envelope while NEVER inflating uniform-height printed caps (e.g. 'PFIAB').
    if (
        all_cap_or_digit_new
        and not orig_in_rect
        and located is not None
        and located.syllables
        and located.ink_y1 > located.ink_y0
    ):
        syl_hs_env = [float(s.h) for s in located.syllables if s.h >= 4]
        has_varying_heights = (
            len(syl_hs_env) >= 2
            and max(syl_hs_env) >= 1.15 * float(np.median(syl_hs_env))
        )
        env_h = min(float(located.ink_y1 - located.ink_y0), float(uy1 - uy0))
        if has_varying_heights and env_h > 1.08 * target_cap_h_px and env_h <= 2.30 * max(target_cap_h_px, 6.0):
            target_cap_h_px = max(target_cap_h_px, 0.95 * env_h)
            target_cjk_h_px = target_cap_h_px / _CJK_TO_CAP
            if located.ink_y1 <= uy1 + 2 and located.ink_y1 > target_baseline_px:
                target_baseline_px = max(target_baseline_px, float(located.ink_y1) - 0.02 * env_h)

    target_asc_h_px: float | None = (
        float(np.median(target_asc_hs_px))
        if target_asc_hs_px
        else (float(np.median(nb_asc_hs_px)) if nb_asc_hs_px else None)
    )
    target_desc_h_px: float | None = (
        float(np.median(target_desc_hs_px))
        if target_desc_hs_px
        else (float(np.median(nb_desc_hs_px)) if nb_desc_hs_px else None)
    )
    target_desc_drop_px: float | None = (
        max(1.0, float(np.median([b - target_baseline_px for b in target_desc_bots_px])))
        if target_desc_bots_px
        else None
    )
    target_t_h_px: float | None = (
        float(np.median(target_t_hs_px))
        if target_t_hs_px
        else (float(np.median(nb_t_hs_px)) if nb_t_hs_px else None)
    )
    # Enforce basic typographic invariants so an outlier merged blob (e.g. letter fused with
    # an underline above) can never leave x-height/ascender targets inconsistent with cap height.
    if target_x_h_px is not None and target_x_h_px > 0.90 * target_cap_h_px:
        target_x_h_px = None
    if target_asc_h_px is not None and target_asc_h_px > 1.15 * target_cap_h_px:
        target_asc_h_px = None
    if target_t_h_px is not None and target_t_h_px > 1.05 * target_cap_h_px:
        target_t_h_px = None

    target_cap_h_pt = target_cap_h_px / target_uimg.sy
    target_cjk_h_pt = target_cjk_h_px / target_uimg.sy
    n_ch = target_uimg.work.shape[2]
    cmyk = n_ch == 4

    # Measure stroke width, edge sharpness, font class, and core ink directly from target strokes.
    target_stroke_w_px: float | None = None
    target_blur_sigma: float = 0.0 if target_uimg.bilevel else (
        0.45 * math.sqrt(target_uimg.sx * target_uimg.sy) / (300.0 / 72.0)
    )
    crowded_cap = (target_cap_h_px if not target_uimg.bilevel and not has_cjk_new and target_cap_h_px <= 14.
                   and located is not None and len(located.syllables) == 1
                   and located.ink_x1-located.ink_x0 >= 2.*target_cap_h_px else None)
    roi_core_ink: np.ndarray | None = None
    stroke_on_word = False   # the target stroke was measured on the selected word's own letters
    if roi_ink_mask is not None and roi_diff is not None and before_roi_pre is not None and int(roi_ink_mask.sum()) >= 8:
        target_stroke_w_px = _word_stroke(roi_diff * roi_ink_mask, roi_peak, target_uimg.bilevel,
                                          nb_stroke_ws, crowded_cap)
        stroke_on_word = target_stroke_w_px is not None and crowded_cap is None
        if not target_uimg.bilevel:
            target_blur_sigma = _measure_edge_blur_sigma(roi_diff, roi_peak, target_uimg.sx, target_uimg.sy)
            roi_core_ink = _sample_core_ink(
                before_roi_pre.astype(np.float32), roi_diff, roi_ink_mask, stroke_w_hint=target_stroke_w_px,
            )
    elif nb_stroke_ws:
        target_stroke_w_px = float(np.median(nb_stroke_ws))

    if target_stroke_w_px is None:
        seg_sws = [
            _measure_stroke_width(s.alpha, bilevel=target_uimg.bilevel)
            for _, s in orig_segs
            if s is not None and s.alpha is not None and s.alpha.size >= 16
        ]
        seg_sws = [v for v in seg_sws if v >= 0.6]
        if seg_sws:
            target_stroke_w_px = float(np.median(seg_sws))

    if roi_core_ink is not None:
        dst_ink_color = roi_core_ink
    elif target_inks:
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

    target_contrast = float(np.max(np.abs(dst_ink_color - dst_paper)))
    dark_bg = (
        not target_uimg.bilevel
        and ((255.0 - float(np.mean(dst_paper[:3]))) * (1.0 - float(dst_paper[3]) / 255.0) < 120.0
             if cmyk else float(np.mean(dst_paper)) < 120.0)
    )
    ref_h_for_ratio = target_cjk_h_px if has_cjk_new else target_cap_h_px
    stroke_ratio = (target_stroke_w_px / max(ref_h_for_ratio, 1.0)) if target_stroke_w_px else 0.0
    if font_class is not None:
        detected_fclass = font_class
    elif roi_ink_mask is not None and int(roi_ink_mask.sum()) >= 16:
        detected_fclass = _detect_font_class(
            roi_ink_mask, spans, rect, stroke_ratio=stroke_ratio, dark_bg=dark_bg,
        )
    else:
        detected_fclass = _detect_font_class(
            np.zeros((1, 1), dtype=bool), spans, rect, stroke_ratio=stroke_ratio, dark_bg=dark_bg,
        )

    # Refine lowercase-only cap-height estimate once serif vs sans class is known (e.g. 'assume'->'Xssume').
    if not target_latin_cap_hs_px and not target_asc_hs_px and not target_cjk_hs_px and target_x_hs_px and not nb_lat_cap_hs_px:
        x_div = 0.655 if detected_fclass == "serif" else 0.72
        if detected_fclass == "sans" and orig_in_rect:
            # Check if hidden span font explicitly hints serif (e.g. Times/Serif/Courier) despite noisy stems.
            from . import fields as _fields_chk
            for sp_chk in spans:
                if sp_chk.visibility != "visible" and pymupdf.Rect(sp_chk.bbox).intersects(rect):
                    if _fields_chk.font_class(sp_chk.font or "") == "serif":
                        x_div = 0.66
                        break
        target_cap_h_px = float(np.median(target_x_hs_px)) / x_div
        target_cjk_h_px = target_cap_h_px / _CJK_TO_CAP
        target_cap_h_pt = target_cap_h_px / target_uimg.sy
        target_cjk_h_pt = target_cjk_h_px / target_uimg.sy

    target_hv_contrast: float | None = (
        _measure_hv_contrast(roi_ink_mask)
        if (roi_ink_mask is not None and int(roi_ink_mask.sum()) >= 16)
        else None
    )

    segmentation_failed = (
        (not any(s is not None for _, s in orig_segs))
        and (reg_cap is None)
        and (located is None or not located.syllables)
    )

    # Also measure digit advance from nearby same-height digits if the target had none.
    if not digit_advs_px:
        for cb in page_chars:
            if cb.char.isdigit() and 0.75 * target_cap_h_pt <= cb.bbox_disp.height <= 1.55 * target_cap_h_pt:
                digit_advs_px.append(cb.advance_pt * target_uimg.sx)
    orig_digit_adv_px = float(np.median(digit_advs_px)) if digit_advs_px else None
    orig_gap_px = float(np.median(gaps_px)) if gaps_px else max(2.0, 0.13 * target_cap_h_px)
    est_box_h_pt = float(np.median([cb.bbox_disp.height for _, cb in orig_in_rect])) if orig_in_rect else target_cap_h_pt / 0.72
    target_med_syl_w_px = located.line_med_syl_w if located is not None else 0.0

    # 3. For each character in new_text, look up the nearest whole-syllable same-line/style match
    #    on the current page image (rejecting partial sources < 70% of line median syllable width),
    #    or render a new grapheme in the stock face selected for the line.
    same_slots = (
        len(new_text) > 0
        and len(new_text) == len(orig_segs)
        and (bool(registered) or all(_char_category(a) == _char_category(cb.char) for a, (cb, _) in zip(new_text, orig_segs)))
    )
    target_center = pymupdf.Point((rect_disp.x0 + rect_disp.x1) * 0.5, (rect_disp.y0 + rect_disp.y1) * 0.5)

    # Index page chars by character for fast ephemeral lookup.
    by_char: dict[str, list[int]] = {}
    for idx_c, cb in enumerate(page_chars):
        by_char.setdefault(cb.char, []).append(idx_c)

    old_text = source_word or "".join(cb.char for _, cb in orig_in_rect)
    if probe is not None:
        probe.spelling = old_text
    edit_chars = scan_synth.graphemes(new_text)
    old_chars = scan_synth.graphemes(old_text)
    if is_vertical and enforce_room and old_chars and len(edit_chars) > len(old_chars):
        # The temporary page rotation puts a column's advance along x. Spend
        # its measured gutter before scaling new print beside intact source ink.
        expand_right = allow_push = True
    # Measure on the native grid with room for same-line peers on both sides.
    source_box = (ux0, uy0, ux1, uy1)
    line_h = max(1, uy1-uy0)
    to_page = ~target_uimg.m_d2u * page.derotation_matrix
    area = pymupdf.Rect(ux0-12*line_h, uy0, ux1+12*line_h, uy1)*to_page
    margin = 2*line_h if registered and registered.struck else max(3, line_h//2)
    observation = upright_window(doc, page, rect, margin, area=area)
    to_native = to_page * ~pymupdf.Matrix(observation.to_page)
    hint = _window_boxes(source_box, to_native, observation.shape)
    src_boxes = [_window_boxes(target_uimg.disp_to_upright(cb.bbox_disp), to_native, observation.shape)
                 for _, cb in orig_in_rect]
    labelled = pymupdf.Rect()
    for box in src_boxes:
        labelled |= pymupdf.Rect(box)
    partial = (not source_word and located and len(located.syllables) > len(old_chars)
               and len(src_boxes) == len(old_chars) and 0 < labelled.width < .75*(hint[2]-hint[0]))
    hints = tuple((word, box) for word, box in observation.words if not pymupdf.Rect(box).intersects(hint))
    if old_text:
        hints += ((old_text, tuple(labelled.irect) if partial else hint),)
    registration, metrics = scan_synth.observe(observation, hint, hints,
                                              struck=bool(registered and registered.struck))
    horizontal_metrics = metrics
    if vertical_upright_cjk and registration.frame.advance == "x":
        registration, metrics = _column_body(observation, registration, metrics, hints, vertical_upright_cjk)
    column_pens_swapped = metrics is not horizontal_metrics
    if font_class:
        metrics = replace(metrics, serif=font_class == "serif")
    # Only labelled, optically segmented source bodies can supply a missing
    # class measurement. Unobserved classes derive their size from the stock
    # face's ratios during synthesis, without creating evidence for the gate.
    heights = dict(metrics.class_heights)
    sources = dict(metrics.class_source)
    own_heights: dict[str, list[float]] = {}
    for cb, seg in orig_segs:
        if seg is None:
            continue
        cls = scan_synth.glyph_class(cb.char)
        if cls == "other" or (cls == "cjk" and not _is_full_height_cjk(cb.char)):
            continue
        value = seg.core_y1-target_baseline_px if cls == "desc" else seg.core_h
        if value > 0:
            own_heights.setdefault(cls, []).append(value)
    for cls, values in own_heights.items():
        if heights.get(cls) is None:
            heights[cls], sources[cls] = float(np.median(values)), "own"
    metrics = scan_synth.replacement_metrics(
        replace(metrics, class_heights=heights, class_source=sources), new_text)
    render_metrics = metrics
    square_body = (not old_chars and located and target_full_cjk_hs_px and
                   any(s.h >= .8*target_cjk_h_px and s.w >= .65*s.h for s in located.syllables))
    if has_cjk_new and heights.get("cjk") is None and square_body:
        render_metrics = replace(metrics, class_heights={**heights, "cjk": target_cjk_h_px})
    elif not any(heights.get(k) for k in ("x", "cap", "asc", "digit", "cjk")):
        # An unlabelled image still gives an optical body size. This single
        # scale estimate is a rendering fallback rather than a labelled sample.
        cls = "cjk" if has_cjk_new else "cap"
        height = target_cjk_h_px if has_cjk_new else target_cap_h_px
        render_metrics = replace(metrics, class_heights={**heights, cls: height})
    fallback_basename = None
    baseline_classes = {scan_synth.glyph_class(c) for c in edit_chars}
    if "desc" in baseline_classes:
        baseline_classes.add("x")
    if (not has_cjk_new and old_text and
            (any(metrics.class_source.get(k) == "peer" for k in baseline_classes) or
             registration.confidence.get("capital_band") == "measured")):
        xmid = (hint[0]+hint[2])/2
        point = pymupdf.Point(xmid, metrics.baseline+xmid*math.tan(registration.frame.skew))*~to_native
        target_baseline_px = point.y
    if partial:
        # A clipped or tilted text layer may label only some printed bodies.
        # Keep the unlabelled optical cells in the component partition.
        cells = [_window_boxes((s.x0, s.y0, s.x1, s.y1), to_native, observation.shape)
                 for s in located.syllables]
        source_ids = {}
        for i, (l, _, r, _) in enumerate(src_boxes):
            hits = [j for j, (a, _, b, _) in enumerate(cells) if a <= (l+r)/2 < b]
            if len(hits) == 1:
                j = hits[0]
                source_ids[j] = i if j not in source_ids else -1
        labels = [old_chars[source_ids[j]] if source_ids.get(j, -1) >= 0 else "\ufffd"
                  for j in range(len(cells))]
        optical = scan_synth.source_parts(observation, registration, labels, cells)
        parts = {tuple(source_ids.get(j, -1) for j in group): c for group, c in optical.items()
                 if any(source_ids.get(j, -1) >= 0 for j in group)}
    else:
        parts = scan_synth.source_parts(observation, registration, old_chars, src_boxes)
    held_cell = None
    if probe is None:
        matches = _align_physical_runs(old_chars, edit_chars, parts)
    else:
        held_cell = parts.get((forced_index,))
        if held_cell is None:
            held_cell = _redraw_source_cell(observation, registration, parts, forced_index, old_chars,
                                            probe_segments, located, to_native)
        # Reserve this physical source and replacement occurrence on both sides
        # of the LCS. A repeated letter cannot take its neighbour's ink.
        source = old_chars.copy()
        replacement = edit_chars.copy()
        source[forced_index], replacement[forced_index] = "\0", ""
        matches = _align_physical_runs(source, replacement, parts)
    fixed_indices = set()
    if not enforce_room and len(old_chars) == len(edit_chars) and old_chars:
        # A fixed-width amount may end in repeated digits. Prefer the ink
        # already in the correct cell whenever the same ordered alignment
        # can be realized without moving that occurrence.
        ordered = sorted(matches)
        for k, j in enumerate(ordered):
            low = matches[ordered[k-1]] if k else -1
            high = matches[ordered[k+1]] if k+1 < len(ordered) else len(old_chars)
            if low < j < high and old_chars[j] == edit_chars[j]:
                matches[j] = j
                fixed_indices.add(j)
    out_for = {i:j for j,i in matches.items()}
    retained = {}
    joined = set()
    fused = set()
    for ids, cluster in parts.items():
        output = [out_for.get(i) for i in ids]
        if any(j is None for j in output):
            fused.update(j for j in output if j is not None)
            continue
        if output != list(range(output[0], output[0]+len(output))):
            raise ScanRefusal("inseparable_ink", {"reason": "insertion_inside_joined_letters"})
        box = pymupdf.Rect(cluster.bbox)
        layout = box * ~to_native
        ox, oy = observation.origin
        native = replace(cluster, bbox=(cluster.bbox[0]+ox,cluster.bbox[1]+oy,
                                        cluster.bbox[2]+ox,cluster.bbox[3]+oy))
        retained[output[0]] = _GlyphPlan("".join(edit_chars[j] for j in output), "cloned",
            cluster.mask.astype(np.float32), 0, round(layout.width), layout.y0-target_baseline_px,
            layout.width+orig_gap_px, dst_ink_color, list(box*pymupdf.Matrix(observation.to_page)), 0.,
            retained=native, source_xy=(layout.x0, layout.y0), source_index=ids[0])
        joined.update(output[1:])
    # Keep the source tracking within each uninterrupted retained run.
    for j, g in retained.items():
        end = j+len(scan_synth.graphemes(g.char))
        following = retained.get(end)
        if following and matches[end] == matches[end-1]+1:
            g.advance_px = following.source_xy[0]-g.source_xy[0]

    plans: list[_GlyphPlan | None] = []
    pending_fallback: list[tuple[int, str]] = []
    unretained_points: dict[int, pymupdf.Point] = {}
    claimed_clone_boxes: list[tuple[str, int, int, int, int, int]] = []
    # A word can reuse its own optically segmented letters (including handwriting,
    # single-word edits, and longer edits). They already have the exact writer's size,
    # stroke weight, style, and baseline offset.
    selected_slots: dict[str, list[_SegmentedGlyph]] = {}
    if use_located_slots or bool(alnum_slot_map):
        max_slot_h = 1.48 * max(target_cap_h_px, target_cjk_h_px, 10.0)
        max_slot_w = 2.25 * max(target_cap_h_px, target_cjk_h_px, 12.0)
        for cb, seg in orig_segs:
            if seg is None or seg.core_w < 2 or seg.core_h < 4:
                continue
            if seg.core_h > max_slot_h or seg.core_w > max_slot_w:
                continue
            if _is_cjk(cb.char) and target_med_syl_w_px > 0.0 and not (
                0.65 * target_med_syl_w_px <= seg.core_w <= 1.38 * target_med_syl_w_px
            ):
                continue
            if not _is_cjk(cb.char) and cb.char.isalnum() and cb.char not in "ilIjtfr1":
                if seg.core_w < max(2.5, 0.28 * seg.core_h):
                    continue
            selected_slots.setdefault(cb.char, []).append(seg)
    prefer_slots_first = bool(registered) or (same_slots and use_located_slots) or bool(alnum_slot_map)

    def _plan_from_selected_slot(ch_s: str, ref_p: pymupdf.Point) -> _GlyphPlan | None:
        if ch_s not in selected_slots:
            return None
        ref_x = (ref_p * target_uimg.m_d2u).x
        seg_s = min(selected_slots[ch_s], key=lambda s: abs((s.core_x0 + s.core_x1) / 2 - ref_x))
        box_s = target_uimg.upright_to_disp_rect(seg_s.core_x0, seg_s.core_y0, seg_s.core_x1, seg_s.core_y1)
        claimed_clone_boxes.append((ch_s, target_uimg.placement.xref, seg_s.core_x0, seg_s.core_y0, seg_s.core_x1, seg_s.core_y1))
        adv_slot = float(seg_s.core_w) + orig_gap_px
        if ch_s.isdigit() and orig_digit_adv_px is not None and orig_digit_adv_px >= seg_s.core_w + 1:
            adv_slot = orig_digit_adv_px
        return _GlyphPlan(
            char=ch_s, source="cloned", alpha=seg_s.alpha, core_left=seg_s.core_x0 - seg_s.gx0,
            core_w=seg_s.core_w, dy_top=seg_s.gy0 - target_baseline_px,
            advance_px=adv_slot, ink_color=seg_s.ink_color,
            source_bbox_unrot=list(rect_from_displayed(page, box_s)),
            distance_pt=round(abs((box_s.tl + box_s.br) / 2 - ref_p), 2),
        )

    for pos_i, ch in enumerate(edit_chars):
        if pos_i in joined:
            continue
        if pos_i in retained:
            plans.append(retained[pos_i])
            continue
        if pos_i in fused or pos_i == forced_index:
            pending_fallback.append((len(plans), ch))
            plans.append(None)
            continue
        if pos_i in matches and not ch.isspace():
            # Missing source ownership is not evidence that this letter is new
            # or fused. Do not silently substitute a donor for retained ink.
            raise ScanRefusal("ambiguous_target", {"reason": "retained_grapheme_unlocated"})
        if ch.isspace():
            plans.append(
                _GlyphPlan(
                    char=ch, source="space", alpha=None, core_left=0, core_w=0,
                    dy_top=0.0, advance_px=max(4.0, 0.35 * target_cap_h_px), ink_color=None,
                )
            )
            continue

        if same_slots and orig_segs[pos_i][1] is not None:
            osg = orig_segs[pos_i][1]
            assert osg is not None
            sb = target_uimg.upright_to_disp_rect(osg.core_x0, osg.core_y0, osg.core_x1, osg.core_y1)
            ref_pt = pymupdf.Point((sb.x0 + sb.x1) * 0.5, (sb.y0 + sb.y1) * 0.5)
        elif same_slots:
            sb = orig_segs[pos_i][0].bbox_disp
            ref_pt = pymupdf.Point((sb.x0 + sb.x1) * 0.5, (sb.y0 + sb.y1) * 0.5)
        elif len(new_text) > 1:
            frac = (pos_i + 0.5) / len(new_text)
            ref_pt = pymupdf.Point(rect_disp.x0 + rect_disp.width * frac, target_center.y)
        else:
            ref_pt = target_center

        unretained_points[len(plans)] = ref_pt
        if prefer_slots_first:
            slot_p = _plan_from_selected_slot(ch, ref_pt)
            if slot_p is not None:
                plans.append(slot_p)
                continue

        cands = by_char.get(ch, [])
        # Prefer high-confidence sources, then same-line / nearest Euclidean distance.
        def _cand_key(idx_c: int) -> tuple[int, int, int, float]:
            cb = page_chars[idx_c]
            cx = (cb.bbox_disp.x0 + cb.bbox_disp.x1) * 0.5
            cy = (cb.bbox_disp.y0 + cb.bbox_disp.y1) * 0.5
            dist = math.hypot(cx - ref_pt.x, cy - ref_pt.y)
            low_conf = 1 if cb.confidence < 0.70 else 0
            other_line = 0 if (target_line_id is not None and cb.line_id == target_line_id) else 1
            out_rect = 0 if cb.bbox_disp.intersects(rect_disp) else 1
            return (
                low_conf,
                other_line if (_is_cjk(ch) or ch in selected_slots) else 0,
                out_rect if ch in selected_slots else 0,
                dist,
            )

        chosen_plan: _GlyphPlan | None = None
        for idx_c in sorted(cands, key=_cand_key):
            cb = page_chars[idx_c]
            if (
                not prefer_slots_first
                and target_uimg.bilevel
                and ch in selected_slots
                and not cb.bbox_disp.intersects(rect_disp)
            ):
                chosen_plan = _plan_from_selected_slot(ch, ref_pt)
                if chosen_plan is not None:
                    break
            if cb.confidence < 0.55:
                continue
            if not _is_span_trusted(cb.span_id):
                continue
            # Loose box-height pre-filter for OTHER lines; on the same line, inspect real ink
            # directly so a corrupted narrow/short hidden char box never blocks a valid whole glyph.
            if (target_line_id is None or cb.line_id != target_line_id) and not (
                0.45 * est_box_h_pt <= cb.bbox_disp.height <= 2.1 * max(est_box_h_pt, target_cap_h_pt)
            ):
                continue

            seg, src_uimg, linfo = _get_whole_seg(idx_c)
            if seg is None or src_uimg is None:
                continue

            # Never clone the exact same physical glyph blob for two different characters
            # (happens when drifted OCR boxes on handwriting overlap a neighbouring glyph).
            dup_other = False
            for o_ch, o_xref, ox0, oy0, ox1, oy1 in claimed_clone_boxes:
                if o_ch != ch and o_xref == src_uimg.placement.xref:
                    ix0 = max(seg.core_x0, ox0)
                    iy0 = max(seg.core_y0, oy0)
                    ix1 = min(seg.core_x1, ox1)
                    iy1 = min(seg.core_y1, oy1)
                    if ix1 > ix0 and iy1 > iy0:
                        inter = (ix1 - ix0) * (iy1 - iy0)
                        union = seg.core_w * seg.core_h + (ox1 - ox0) * (oy1 - oy0) - inter
                        if inter / max(union, 1) > 0.50:
                            dup_other = True
                            break
            if dup_other:
                continue

            rx = target_uimg.sx / src_uimg.sx
            ry = target_uimg.sy / src_uimg.sy

            # Reject partial/cut CJK syllables (< 70% of line's median syllable width) or merged blobs.
            if _is_cjk(ch):
                src_med_w = linfo.med_syl_w_px if linfo is not None else 0.0
                if src_med_w > 0.0 and (seg.core_w < 0.70 * src_med_w or seg.core_w > 1.38 * src_med_w):
                    continue
                if target_med_syl_w_px > 0.0 and (
                    seg.core_w * rx < 0.70 * target_med_syl_w_px
                    or seg.core_w * rx > 1.38 * target_med_syl_w_px
                ):
                    continue
                # Fallback guard when line has only 1 syllable: reject partial width < 62% of height.
                if src_med_w <= 0.0 and target_med_syl_w_px <= 0.0 and seg.core_w < 0.62 * max(seg.core_h, 1):
                    continue
            elif ch.isalnum() and ch not in "ilIjtfr1":
                if seg.core_w < max(2.5, 0.30 * seg.core_h):
                    continue

            same_src_line = (target_line_id is not None and cb.line_id == target_line_id)
            src_line_h_pt: float | None = None
            target_line_ref_pt: float | None = None
            if linfo is not None and _is_cjk(ch):
                src_base_px = linfo.baseline_px
                src_full_cjk_pt = linfo.full_cjk_h_px / src_uimg.sy
                src_line_h_pt = src_full_cjk_pt
                target_line_ref_pt = target_cjk_h_pt
                if _is_full_height_cjk(ch):
                    cand_h_pt = seg.core_h / src_uimg.sy
                else:
                    # Short open Hangul syllables ('보', '구', '소') are ~17% shorter than full em:
                    # match their source line's full-height CJK size and sanity-check their own height.
                    cand_h_pt = src_full_cjk_pt
                    own_h_pt = seg.core_h / src_uimg.sy
                    if not (0.65 * target_cjk_h_pt <= own_h_pt <= 1.15 * target_cjk_h_pt):
                        continue
                ref_h_pt = target_cjk_h_pt
            else:
                src_base_px, src_span_cap_pt = _span_baseline_and_cap(cb.span_id, src_uimg)
                src_line_h_pt = src_span_cap_pt
                target_line_ref_pt = target_cap_h_pt
                if _is_cjk(ch):
                    cand_h_pt = (
                        seg.core_h / src_uimg.sy
                        if _is_full_height_cjk(ch)
                        else src_span_cap_pt / _CJK_TO_CAP
                    )
                    ref_h_pt = target_cjk_h_pt
                elif _is_latin_cap(ch):
                    cand_h_pt = seg.core_h / src_uimg.sy
                    ref_h_pt = target_cap_h_pt
                elif ch in _X_HEIGHT_LATIN and target_x_h_px is not None:
                    cand_h_pt = seg.core_h / src_uimg.sy
                    ref_h_pt = target_x_h_px / target_uimg.sy
                elif ch in _X_HEIGHT_LATIN and ch not in "cosuvwxz" and seg.core_h / src_uimg.sy > 0.90 * target_cap_h_pt:
                    # Reject an x-height letter candidate that spans full cap/ascender height
                    # (typically merged with a neighboring ascender or baseline serif bar).
                    continue
                elif ch in _ASCENDER_LATIN and target_asc_h_px is not None:
                    cand_h_pt = seg.core_h / src_uimg.sy
                    ref_h_pt = target_asc_h_px / target_uimg.sy
                elif ch in "gpqy" and target_desc_h_px is not None:
                    cand_h_pt = seg.core_h / src_uimg.sy
                    ref_h_pt = target_desc_h_px / target_uimg.sy
                elif ch == "t" and target_t_h_px is not None:
                    cand_h_pt = seg.core_h / src_uimg.sy
                    ref_h_pt = target_t_h_px / target_uimg.sy
                else:
                    cand_h_pt = src_span_cap_pt
                    ref_h_pt = target_cap_h_pt

            # Reject any clone source whose glyph height OR source line height differs > 5% from target.
            if abs(cand_h_pt - ref_h_pt) / max(ref_h_pt, 1e-6) > HEIGHT_TOLERANCE:
                continue
            if (
                not same_src_line
                and src_line_h_pt is not None
                and target_line_ref_pt is not None
                and abs(src_line_h_pt - target_line_ref_pt) / max(target_line_ref_pt, 1e-6) > HEIGHT_TOLERANCE
            ):
                continue

            # Ensure cloned glyph stroke weight & style are compatible (allow slightly wider
            # single-digit variance since e.g. '5'/'8' vs '1,200'/'2024' naturally differ in loop width).
            if target_stroke_w_px is not None and target_stroke_w_px >= 1.2 and seg.core_h >= 10:
                cand_sw = _measure_stroke_width(seg.alpha, bilevel=src_uimg.bilevel) * math.sqrt(rx * ry)
                sw_tol = 0.32 if ch.isdigit() else (0.28 if same_src_line else 0.18)
                if cand_sw >= 0.6 and abs(cand_sw - target_stroke_w_px) / target_stroke_w_px > sw_tol:
                    continue
            if not same_src_line and not ch.isdigit() and target_hv_contrast is not None and seg.core_h >= 16 and not _is_cjk(ch):
                cand_hv = _measure_hv_contrast(seg.alpha >= 0.5)
                if cand_hv is not None and abs(cand_hv - target_hv_contrast) > 0.30:
                    continue

            alpha = seg.alpha
            if scan_synth.glyph_class(ch) in ("cap", "digit", "x", "asc") and ch[0] not in "jQ":
                # OCR may attach adjacent baselines to the same hidden span.
                # The feet of a baseline letter locate its actual donor baseline.
                src_base_px = seg.core_y1
            dy_top = float(seg.gy0) - src_base_px
            core_left = seg.core_x0 - seg.gx0
            core_w = seg.core_w

            # Rescale ONLY when source and destination image strips have different DPI (>2%).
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
            src_real_disp = src_uimg.upright_to_disp_rect(seg.core_x0, seg.core_y0, seg.core_x1, seg.core_y1)
            unrot_src = rect_from_displayed(page, src_real_disp)
            cx = (src_real_disp.x0 + src_real_disp.x1) * 0.5
            cy = (src_real_disp.y0 + src_real_disp.y1) * 0.5
            dist_pt = math.hypot(cx - ref_pt.x, cy - ref_pt.y)
            chosen_plan = _GlyphPlan(
                char=ch, source="cloned", alpha=alpha, core_left=core_left, core_w=core_w,
                dy_top=dy_top, advance_px=adv_px, ink_color=use_ink,
                source_bbox_unrot=[round(v, 2) for v in unrot_src],
                distance_pt=round(dist_pt, 2),
            )
            claimed_clone_boxes.append((ch, src_uimg.placement.xref, seg.core_x0, seg.core_y0, seg.core_x1, seg.core_y1))
            break

        if chosen_plan is None and not prefer_slots_first:
            chosen_plan = _plan_from_selected_slot(ch, ref_pt)
        if chosen_plan is not None:
            plans.append(chosen_plan)
        else:
            pending_fallback.append((len(plans), ch))
            plans.append(None)

    # A nearby OCR-labelled component can cover more than the requested
    # letter. A donor must independently match the measured class on this line.
    joined_ink = [pymupdf.Rect(part.bbox)*pymupdf.Matrix(observation.to_page)
                  for ids,part in parts.items() if len(ids) > 1]
    for pos, candidate in enumerate(plans):
        if candidate is None or candidate.retained or candidate.source != "cloned" or candidate.alpha is None:
            continue
        ch = candidate.char
        # A labelled crop through a physically joined pair is not an
        # independent donor. Carry the joint intact when retaining the pair.
        if candidate.source_bbox_unrot and any(box.intersects(candidate.source_bbox_unrot) for box in joined_ink):
            plans[pos] = None
            pending_fallback.append((pos, ch))
            continue
        cls = scan_synth.glyph_class(ch)
        target_height = metrics.class_heights.get(cls)
        if not target_height or ch == "t" or (cls == "cjk" and not _is_full_height_cjk(ch)):
            continue
        if cls == "desc" and metrics.class_heights.get("x") and target_height < .8*metrics.class_heights["x"]:
            target_height += metrics.class_heights["x"]
        support = candidate.alpha >= .5
        axis = 0 if vertical_upright_cjk else 1
        extent = np.flatnonzero(support.any(axis=axis))
        size = extent[-1]-extent[0]+1 if extent.size else 0
        if abs(size-target_height) > max(2., .12*target_height):
            plans[pos] = None
            pending_fallback.append((pos, ch))
    redraw = None
    forced_plan = forced_index - sum(j < forced_index for j in joined) if probe is not None else None
    renderer = None
    nominations = None
    switched = []
    for pos, ch in pending_fallback:
        if (pos in unretained_points and ch[0].isalpha() and old_text and target_uimg.axis_aligned
                and (ocr_donors.active.get() or (use_ocr and not measure_only))):
            if nominations is None:
                cell_to_display = pymupdf.Matrix(observation.to_page)*page.rotation_matrix
                source_cells = [(old_chars[ids[0]], pymupdf.Rect(part.bbox)*cell_to_display)
                                for ids, part in parts.items() if len(ids) == 1 and 0 <= ids[0] < len(old_chars)]
                nominations = ocr_donors.Nominations(page, orig_rect_disp, old_text, _uimg_for_point_disp,
                                                     target_uimg, _estimate_paper, _measure_stroke_width,
                                                     source_cells, target_stroke_w_px)
            cls = scan_synth.glyph_class(ch)
            height = metrics.class_heights.get(cls)
            if cls == "cap":
                height = target_cap_h_px
            elif cls == "desc" and height and metrics.class_heights.get("x") and height < .8*metrics.class_heights["x"]:
                height += metrics.class_heights["x"]
            donor = nominations.choose(ch, height, unretained_points[pos])
            if donor:
                word, letter, distance, witness = donor
                base = letter.bottom
                if cls == "desc" or ch[0] in "jQ":
                    feet = [s.bottom for s in word.letters if scan_synth.glyph_class(s.char) in ("cap", "x", "asc")
                            and s.char[0] not in "jQ"]
                    base = float(np.median(feet)) if feet else None
                if base is not None:
                    display_box = word.image.upright_to_disp_rect(*letter.box)
                    dy = letter.box[1]-base
                    if cls == "cjk" and measured_hangul_bot_px is not None:
                        dy += measured_hangul_bot_px-target_baseline_px
                    plans[pos] = _GlyphPlan(ch, "cloned", letter.alpha, letter.core_left, letter.width,
                                            dy, letter.width+orig_gap_px, dst_ink_color,
                                            list(rect_from_displayed(page, display_box)), round(distance, 2),
                                            donor_witness={**witness, "word": word.text, "size_px": letter.height})
                    continue
        if pos == forced_plan:
            depth, _ = scan_synth._depth(observation, registration)
            sv, sh = scan_synth._held_out_stems(depth, registration, held_cell)
            if column_pens_swapped:
                sv, sh = sh, sv
            stroke = _held_out_word_stroke(held_cell, to_native, source_box, roi_diff,
                                           target_uimg.bilevel, neighbour_segments, orig_segs, crowded_cap)
            stock = scan_synth.Renderer(replace(render_metrics, stroke_v=sv, stroke_h=sh), stroke=stroke,
                                        window=observation, registration=registration)
        else:
            if renderer is None:
                renderer = scan_synth.Renderer(render_metrics, stroke=target_stroke_w_px, window=observation,
                                               registration=registration)
                if stroke_on_word and old_text:
                    renderer.stroke_text = old_text
            stock = renderer
        cache = _scan_samples.get()
        if (stock.face_fit is None and not is_vertical and registration.frame.advance == "x"
                and not registration.frame.glyph_rot and cache is not None and not cache.get("original_faces")):
            stock.face_fit = scan_face.choose(stock, observation, registration, old_chars, parts, hints,
                                              held_cell, cache.get((id(doc), "prefix")), cache)
            if stock.edit_has_cjk:
                stock.cjk = stock.face_fit.face
            else:
                stock.latin = stock.face_fit.face
            stock.width_scale = stock.face_fit.width_scale
        raster = stock.render(ch)
        color = np.asarray(metrics.color, np.float32)
        if (color.shape != dst_ink_color.shape or observation.kind == "mrc" or
                segmentation_failed and np.max(np.abs(color-dst_paper)) < .25*target_contrast):
            color = dst_ink_color
        top = raster.top
        if scan_synth.glyph_class(ch) == "cjk" and measured_hangul_bot_px is not None:
            rows = np.flatnonzero((raster.alpha >= .5).any(axis=1))
            if len(rows):
                bottom = rows[-1]
                visible = np.flatnonzero((raster.alpha >= stock.visible_threshold).any(axis=1))
                # A thin terminal can lie between native sample centres.
                # Its entire length can fall below half contrast, although it
                # remains visible at the source scanner's contrast threshold.
                if visible.size and visible[-1]-bottom > max(1., 3*metrics.blur_sigma):
                    bottom = visible[-1]
                top = measured_hangul_bot_px-target_baseline_px-bottom-1
        plans[pos] = _GlyphPlan(ch, "rendered", raster.alpha, 0, raster.alpha.shape[1], top,
                                raster.advance, color, font_name=raster.font, bearing=raster.left)
        if stock.face_fit and raster.font == stock.face_fit.face != stock.original_face:
            switched.append(plans[pos])
        if pos == forced_plan:
            # Track this plan through rotation and any later native slot fitting.
            plans[pos].alpha = raster.alpha.view()
            half = np.percentile(depth[registration.own], 95) / 2
            ink = held_cell.mask & (depth[scan_move._slice(held_cell.bbox)] >= half)
            redraw = _RedrawSample(plans[pos], held_cell, ink)
        fallback_basename = fallback_basename or raster.font

    plans_resolved: list[_GlyphPlan] = [p for p in plans if p is not None]
    plans = plans_resolved  # type: ignore[assignment]

    # Traditional East Asian vertical typesetting (세로쓰기): keep CJK syllables upright
    # inside the rotated vertical column frame rather than lying 90 degrees on their side.
    if vertical_upright_cjk in (1, 3):
        mid_col_y = 0.5 * (uy0 + uy1)
        col_h_lim = max(4, uy1 - uy0)
        for g in plans:
            if g.alpha is not None and g.source == "rendered" and _is_cjk(g.char):
                rot_a = np.ascontiguousarray(np.rot90(g.alpha, k=vertical_upright_cjk))
                if rot_a.shape[0] > col_h_lim:
                    # Keep syllable strictly inside column width [uy0, uy1] so zero pixels spill into neighbours.
                    rot_a = cv2.resize(
                        rot_a, (max(1, round(rot_a.shape[1]*col_h_lim/rot_a.shape[0])), col_h_lim),
                        interpolation=(cv2.INTER_NEAREST if target_uimg.bilevel else cv2.INTER_AREA),
                    )
                    if target_uimg.bilevel:
                        rot_a = (rot_a >= 0.5).astype(np.float32)
                g.alpha = rot_a
                g.core_left = 0
                g.core_w = int(rot_a.shape[1])
                g.dy_top = (mid_col_y - 0.5 * float(rot_a.shape[0])) - target_baseline_px
                g.advance_px = float(rot_a.shape[1]) + max(2.0, 0.16 * target_cjk_h_px)

    # 4. Determine horizontal positions inside [ux0, work_ux1] aligned to original text.
    eff_align = align
    if eff_align == "auto":
        eff_align = "right" if (new_text.strip() and re.fullmatch(r"[\d,.\-]+", new_text.strip())) else "left"

    orig_ux0 = ux0
    orig_ux1 = ux1
    work_ux1 = ux1
    work_uy0 = uy0
    work_uy1 = uy1
    eff_rect = base_eff_rect
    expanded = False
    tail = None
    growth: _AlignedGrowth | None = None
    cluster_shifts: dict[_RightCluster, int] = {}
    moved_clusters: tuple[_RightCluster, ...] = ()
    repl_clip_ux1 = work_ux1
    avail_w = float(work_ux1 - ux0)
    # Measure original ink horizontal span inside [ux0, ux1] for anchoring.
    valid_orig_xs = [(s.core_x0, s.core_x1) for _, s in orig_segs if s is not None]
    if located is not None and located.ink_x1 > located.ink_x0:
        anchor_left = float(max(ux0, located.ink_x0))
        anchor_right = float(min(ux1, located.ink_x1))
    elif valid_orig_xs:
        anchor_left = float(max(ux0, min(a for a, _ in valid_orig_xs)))
        anchor_right = float(min(ux1, max(b for _, b in valid_orig_xs)))
    elif roi_ink_mask is not None and roi_ink_mask.any():
        ink_cols = np.flatnonzero(roi_ink_mask.any(axis=0))
        anchor_left = float(ux0 + int(ink_cols[0]))
        anchor_right = float(ux0 + int(ink_cols[-1]) + 1)
    else:
        pad_edge = min(4.0, 0.05 * avail_w)
        anchor_left = float(ux0) + pad_edge
        anchor_right = float(ux1) - pad_edge
    # Keep left-aligned replacements anchored to the original word's left ink edge
    # when room enforcement is active, rather than sliding left into cell padding.
    anchor_origin_x = float(ux0)
    if (
        enforce_room
        and eff_align == "left"
        and anchor_left > float(ux0) + 1.0
        and (anchor_left - float(ux0)) <= 0.25 * max(1.0, float(orig_ux1 - ux0))
    ):
        anchor_origin_x = anchor_left
        avail_w = float(work_ux1) - anchor_origin_x

    def _expand_work_bounds(
        desired_x1_px: int,
        desired_y0_px: int,
        desired_y1_px: int,
        hard_cap_x: int,
    ) -> tuple[int, int, int, pymupdf.Rect]:
        """Grow ``eff_rect`` and compute inward-safe upright pixel bounds within ``hard_cap_x``."""
        cap_x = min(img_w, max(orig_ux1, hard_cap_x))
        tx1 = min(cap_x, max(orig_ux1, desired_x1_px))
        ty0 = max(0, min(uy0, desired_y0_px))
        ty1 = min(img_h, max(uy1, desired_y1_px))
        cand_disp = target_uimg.upright_to_disp_rect(ux0, ty0, tx1, ty1)
        cand_rect = eff_rect | rect_from_displayed(page, cand_disp)
        _, ry0_c, rx1_c, ry1_c = target_uimg.disp_to_upright(
            rect_to_displayed(page, overlay.raster_selection(target_p, cand_rect))
        )
        if target_uimg.axis_aligned:
            sx1 = min(cap_x, int(math.floor(rx1_c + 1e-4)))
            sy0 = max(ty0, int(math.ceil(ry0_c - 1e-4)))
            sy1 = min(ty1, int(math.floor(ry1_c + 1e-4)))
            # Compensate for overlay.raster_selection's tiny 1-sample inward guard when room allows.
            if sx1 < tx1 or sy0 > ty0 or sy1 < ty1:
                dx_pt = (tx1 - sx1 + 1) / target_uimg.sx if sx1 < tx1 else 0.0
                dy0_pt = (sy0 - ty0 + 1) / target_uimg.sy if sy0 > ty0 else 0.0
                dy1_pt = (ty1 - sy1 + 1) / target_uimg.sy if sy1 < ty1 else 0.0
                max_disp = target_uimg.upright_to_disp_rect(ux0, max(0, ty0 - 2), min(img_w, cap_x + 2), min(img_h, ty1 + 2))
                grown_disp = pymupdf.Rect(
                    cand_disp.x0,
                    max(max_disp.y0, cand_disp.y0 - dy0_pt),
                    min(max_disp.x1, cand_disp.x1 + dx_pt),
                    min(max_disp.y1, cand_disp.y1 + dy1_pt),
                )
                cand_rect = eff_rect | rect_from_displayed(page, grown_disp)
                _, ry0_c, rx1_c, ry1_c = target_uimg.disp_to_upright(
                    rect_to_displayed(page, overlay.raster_selection(target_p, cand_rect))
                )
                sx1 = min(cap_x, int(math.floor(rx1_c + 1e-4)))
                sy0 = max(0, int(math.ceil(ry0_c - 1e-4)))
                sy1 = min(img_h, int(math.floor(ry1_c + 1e-4)))
            sy0 = min(uy0, sy0)
            sy1 = max(uy1, sy1)
        else:
            sx1 = min(cap_x, int(math.ceil(rx1_c - 1e-6)))
            sy0 = ty0
            sy1 = ty1
        return max(orig_ux1, sx1), sy0, sy1, cand_rect

    # Compute each glyph's core-ink position relative to the working canvas.
    overflow = False
    extra_width_pt = 0.0
    used_scale_x = 1.0
    used_size_scale = 1.0
    paste_positions: list[tuple[int, int]] = []  # (paste_x0_rel, paste_y0_rel)

    advs = [g.advance_px for g in plans]
    for i, (g, following) in enumerate(zip(plans, plans[1:])):
        if g.source == following.source == "rendered" and g.alpha is not None:
            # Printed cells may have side bearings smaller than a native scan
            # sample. Keep adjacent visible bodies disjoint after quantization.
            advs[i] = max(advs[i], math.ceil(g.bearing+g.alpha.shape[1]-following.bearing)+1)
    if plans and plans[-1].source != "space" and plans[-1].core_w > 0:
        # There is no following glyph to track after the final ink edge.
        advs[-1] = min(advs[-1], float(plans[-1].core_w) + 1.0)
    if retained:
        for i, g in enumerate(plans):
            if g.alpha is None:
                continue
            following = plans[i+1] if i+1 < len(plans) else None
            if (following and g.retained and following.retained and
                    following.source_index == g.source_index+len(scan_synth.graphemes(g.char))):
                continue
            # A stock glyph's outline can overhang its nominal advance. The
            # adjoining retained run cannot absorb that overhang by scaling.
            advs[i] = max(advs[i], g.bearing+g.alpha.shape[1])
    total_w = sum(advs)
    if switched:
        face = switched[0].font_name
        metrics = replace(metrics, serif=face in ("tiro", "tibo", "cour", "cobo", "NanumMyeongjo-Regular.ttf"))
    line_observation = _LineObservation(metrics, observation, registration, hints, redraw, tuple(switched))
    if measure_only:
        return dict(width=total_w, ink_left=int(anchor_left), ink_right=int(anchor_right),
                    bounds=(ux0, uy0, ux1, uy1), cap_height=target_cap_h_px,
                    cjk_height=target_cjk_h_px, baseline=target_baseline_px, plans=plans, advances=advs,
                    metrics=line_observation, observation=observation)

    natural_heights = [(g, g.alpha.shape[0]) for g in plans if g.alpha is not None and not g.retained]
    tight_advs = [max(2., av*.65) if g.source == "space" else min(av, g.core_w+.5)
                  for g, av in zip(plans, advs)]
    if total_w > avail_w:
        # Compute minimum tracking from the two painted silhouettes at their
        # actual baseline and bearings. Overhanging corners may share a column
        # while every row of neighbouring ink still has a full sample of paper.
        prev_edges = None
        for i, g in enumerate(plans):
            if g.source != "rendered" or g.alpha is None:
                prev_edges = None
                continue
            core = g.alpha >= .5
            top = round(target_baseline_px+g.dy_top)
            rows = np.flatnonzero(core.any(axis=1))
            left = np.argmax(core, axis=1) + g.bearing
            right = core.shape[1]-np.argmax(core[:, ::-1], axis=1) + g.bearing
            if prev_edges is not None:
                prev_top, prev_rows, prev_right = prev_edges
                shared, a, b = np.intersect1d(prev_rows+prev_top, rows+top, return_indices=True)
                if shared.size:
                    tracking = max(1., (prev_right[prev_rows[a]]-left[rows[b]]).max()+1.)
                    tight_advs[i-1] = min(advs[i-1], tracking)
            prev_edges = top, rows, right

    use_same_slots = same_slots and len(plans) == len(orig_segs) and all(s is not None for _, s in orig_segs)
    if use_same_slots:
        cand_pos: list[tuple[int, int]] = []
        prev_r = -10**9
        collides = False
        for g, (old, orig_s) in zip(plans, orig_segs):
            assert orig_s is not None
            slot_cx = 0.5 * (orig_s.core_x0 + orig_s.core_x1)
            px = int(round(slot_cx - 0.5 * g.core_w - g.core_left)) - ux0
            py = int(round(target_baseline_px + g.dy_top)) - work_uy0
            if g.retained:
                px, py = round(g.source_xy[0])-ux0, round(g.source_xy[1])-work_uy0
            c_l = px + g.core_left
            c_r = c_l + g.core_w
            if c_l < prev_r or c_l < -2 or c_r > (work_ux1 - ux0) + 2:
                collides = True
                break
            prev_r = c_r
            cand_pos.append((px, py))
        if not collides:
            paste_positions = cand_pos
        else:
            use_same_slots = False

    if not use_same_slots:
        # Printed-line fitting order:
        # 1) free background in the direction of alignment, moving same-run neighbours,
        # 2) tighter letter spacing,
        # 3) horizontal condense down to 70 %,
        # 4) size down to 85 % with baseline kept.
        def _resize_plans_preserve_peak(scale_x_eff: float, scale_y_eff: float) -> None:
            for g in plans:
                if g.alpha is None or g.retained or min(scale_x_eff, scale_y_eff) >= .995:
                    continue
                h, w = g.alpha.shape
                factor = min(scale_x_eff, scale_y_eff)
                g.alpha = cv2.resize(g.alpha, (max(1, round(w*factor)), max(1, round(h*factor))),
                                     interpolation=cv2.INTER_AREA)
                if target_uimg.bilevel:
                    g.alpha = (g.alpha >= .5).astype(np.float32)
                g.dy_top *= factor
                g.core_left = round(g.core_left*factor)
                g.core_w = max(1, round(g.core_w*factor))
                g.bearing *= factor

        # Never expand outside [ux0, orig_ux1] or push neighbors when the run already fits
        # in-place (100% scale with tighter tracking, or same-word-length tiny <= 7% metric drift).
        box_w_orig = float(orig_ux1 - ux0)
        loc_char_est = 0
        if located is not None and located.syllables:
            loc_char_est = len(located.syllables)
            if not orig_in_rect and not has_cjk_new:
                # Touching Latin/digit pairs (e.g. 'rc' in 'March', '16') can merge into one wide
                # optical syllable; estimate individual glyphs from width relative to median char width.
                syl_ws = [float(s.w) for s in located.syllables if s.w >= 2]
                med_sw = float(np.median(syl_ws)) if syl_ws else max(4.0, 0.55 * target_cap_h_px)
                unit_w = max(3.5, min(med_sw, 0.68 * max(target_cap_h_px, 6.0)))
                split_est = sum(
                    max(1, int(round(float(s.w) / unit_w))) if float(s.w) > 1.42 * unit_w else 1
                    for s in located.syllables
                )
                loc_char_est = max(loc_char_est, split_est)
        orig_char_count = max(len(orig_in_rect), loc_char_est)
        if has_cjk_new and not orig_in_rect and target_cjk_h_px > 4.0 and orig_ux1 > ux0:
            # Heavy bold CJK glyphs can touch into one connected component on image-only scans;
            # estimate the square-cell syllable count from the snapped ink span.
            orig_char_count = max(orig_char_count, int(round((orig_ux1 - ux0) / (0.98 * target_cjk_h_px))))
        if orig_char_count == 0 or (
            located is not None and located.ink_x1 < orig_ux1 - 0.30 * max(box_w_orig, 1.0)
        ):
            if target_uimg.upright is not None and orig_ux1 > ux0 and uy1 > uy0:
                crop_u = target_uimg.upright[uy0:uy1, ux0:orig_ux1].astype(np.float32)
                bg_c = dst_paper.astype(np.float32)
                if crop_u.ndim == 3 and bg_c.size == crop_u.shape[2]:
                    cdiff = np.linalg.norm(crop_u - bg_c.reshape(1, 1, -1), axis=2)
                    cpeak = float(np.percentile(cdiff, 98))
                    if cpeak > 20.0:
                        col_on = (cdiff >= 0.35 * cpeak).any(axis=0)
                        # Count separated glyph column runs inside the original box.
                        edges = np.flatnonzero(np.diff(np.pad(col_on.astype(np.int8), 1)))
                        orig_char_count = max(orig_char_count, len(edges) // 2)
        same_or_shorter_word = (
            orig_char_count > 0
            and " " not in new_text.strip()
            and len(new_text.strip()) <= orig_char_count
        )
        stay_in_place = False
        if total_w > avail_w and total_w <= box_w_orig and plans:
            anchor_origin_x = float(ux0)
            avail_w = box_w_orig
            stay_in_place = True
        elif not retained and (same_or_shorter_word or (" " not in new_text.strip() and box_w_orig / max(total_w, 1.0) >= 0.85)) and total_w > avail_w and plans:
            inplace_advs = list(tight_advs)
            inplace_tot = sum(inplace_advs)
            if inplace_tot <= box_w_orig and total_w > inplace_tot:
                anchor_origin_x = float(ux0)
                avail_w = box_w_orig
                t_g = (avail_w - inplace_tot) / (total_w - inplace_tot)
                advs = [mn + t_g * (av - mn) for mn, av in zip(inplace_advs, advs)]
                total_w = sum(advs)
                stay_in_place = True

        pending_push: _RightLineLayout | None = None
        keep_word_slot = same_or_shorter_word and (not old_chars or not enforce_room)
        can_use_free_space = expand_right and not (stay_in_place or keep_word_slot) and (eff_align != "right" or enforce_room)

        if total_w > avail_w and plans:
            # Find run ends, hard boundaries and free paper before changing type metrics.
            if can_use_free_space:
                if eff_align == "left" and anchor_left >= float(ux0):
                    anchor_origin_x = anchor_left
                    avail_w = max(1.0, float(work_ux1) - anchor_origin_x)
                has_cjk_ctx = has_cjk_new or any(_is_cjk(cb_o.char) for _, cb_o in orig_in_rect)
                est_em_px = max(
                    float(uy1 - uy0),
                    (float(target_cjk_h_px) / 0.85) if has_cjk_ctx else 0.0,
                    float(target_cap_h_px) / 0.72,
                )
                est_full_h_px = max(
                    float(target_cjk_h_px) if has_cjk_ctx else 0.0,
                    float(target_cap_h_px),
                    float(located.ink_y1 - located.ink_y0) if (located is not None and located.ink_y1 > located.ink_y0) else 0.0,
                )
                if retained:
                    # A clipped selection can contain only the x-height of a
                    # retained ascender. Its measured type height distinguishes
                    # ordinary same-line neighbours from oversized elements.
                    retained_heights = [metrics.class_heights.get(scan_synth.glyph_class(g.char))
                                        for g in plans if g.retained and len(g.char) == 1]
                    est_full_h_px = max([est_full_h_px, *[v for v in retained_heights if v]])
                fixed_boxes_clean = []
                for s in spans:
                    if s.visibility != "visible" or not s.text.strip():
                        continue
                    sb = pymupdf.Rect(s.bbox) * page.rotation_matrix
                    if sb.width > 0.65 * page.rect.width and sb.height > 0.50 * page.rect.height:
                        continue
                    fixed_boxes_clean.append(sb)
                style = dict(target_bg=dst_paper, target_ink_color=dst_ink_color,
                             target_contrast=target_contrast, target_em_px=est_em_px,
                             target_full_h_px=est_full_h_px,
                             fixed_boxes=tuple(fixed_boxes_clean))
                right_layout = _scan_line_right_layout(
                    target_uimg, page, ux0, uy0, orig_ux1, uy1,
                    orig_ink_x1=int(anchor_right), pre_erased_patch=pre_erased_patch,
                    max_right_disp=max_right_disp, **style,
                )
                if allow_push and (retained or not same_or_shorter_word):
                    # Vertical Hangul peers may have a whole blank cell between
                    # words. Spend that paper while keeping at least one measured
                    # stem width between rigid neighbours and their full bodies.
                    column_gap = (max(1, math.ceil(max(metrics.stroke_h, metrics.stroke_v)))
                                  if vertical_upright_cjk else None)
                    growth = _aligned_growth(target_uimg, page, (ux0, uy0, ux1, uy1),
                                             int(anchor_left), int(anchor_right), total_w,
                                             right_layout, align, preserve_run=bool(retained),
                                             column_gap=column_gap, **style)
                    if (not scan_face.tail_disabled() and not is_vertical and enforce_room and old_chars
                            and len(edit_chars) > len(old_chars) and align in ("auto", "left")
                            and (growth is None or growth.align == "left")):
                        # Measurement only reads the source. A discarded proposal
                        # leaves the parent's already-measured growth untouched.
                        try:
                            tail, tail_shifts = _registered_tail(doc, page, target_uimg, rect,
                                (ux0, uy0, orig_ux1, uy1), anchor_left, anchor_right, total_w,
                                line_observation, right_layout, nominations, len(old_chars), len(edit_chars))
                        except (ScanRefusal, scan_tail.Unproved):
                            tail = None
                        if tail is not None:
                            attempt.plan = tail
                            growth = _AlignedGrowth("left", int(anchor_left), int(anchor_left)+math.ceil(total_w),
                                                    tail_shifts)
                min_gain_px = max(3, int(round(0.10 * max(8, uy1 - uy0))))
                direct_limit = right_layout.direct_free_x
                if growth is not None:
                    eff_align = growth.align
                    avail_w = growth.x1 - growth.x0
                    cluster_shifts = dict(growth.shifts)
                    moved_clusters = tuple(cluster_shifts)
                    # Work coordinates include moved ink and its AA fringe.
                    # Erasure below is restricted to source coordinates.
                    ux0 = min(orig_ux0, growth.x0, *(c.x0+min(0, dx)-2 for c, dx in growth.shifts))
                    work_ux1 = max(orig_ux1, growth.x1, *(c.x1+max(0, dx)+2 for c, dx in growth.shifts))
                    work_uy0 = min([uy0] + [c.y0-2 for c in moved_clusters])
                    work_uy1 = max([uy1] + [c.y1+2 for c in moved_clusters])
                    ux0, work_ux1 = max(0, ux0), min(img_w, work_ux1)
                    work_uy0, work_uy1 = max(0, work_uy0), min(img_h, work_uy1)
                    repl_clip_ux1 = growth.x1
                    if tail is not None:
                        # Use the actual space up to the first translated word.
                        first, shift = growth.shifts[0]
                        repl_clip_ux1 = max(repl_clip_ux1, first.x0 + shift - tail.floor)
                    eff_rect |= rect_from_displayed(page, target_uimg.upright_to_disp_rect(
                        ux0, work_uy0, work_ux1, work_uy1))
                    expanded = True
                elif (not right_layout.clusters) or (
                    direct_limit > orig_ux1 + 1
                    and int(math.ceil(anchor_origin_x + total_w)) + 2 <= direct_limit
                ):
                    if direct_limit > orig_ux1 + 1:
                        desired_ux1 = min(direct_limit, int(math.ceil(anchor_origin_x + total_w)) + 2)
                        sx1, sy0, sy1, cand_rect = _expand_work_bounds(desired_ux1, uy0, uy1, direct_limit)
                        if sx1 > orig_ux1:
                            work_ux1 = sx1
                            work_uy0 = sy0
                            work_uy1 = sy1
                            repl_clip_ux1 = work_ux1
                            eff_rect = cand_rect
                            expanded = True
                            avail_w = float(work_ux1) - anchor_origin_x
                            if eff_align == "right":
                                anchor_right = float(work_ux1) - min(4.0, 0.05 * avail_w)
                elif (
                    allow_push
                    and (retained or not same_or_shorter_word)
                    and right_layout.clusters
                    and eff_align != "right"
                ):
                    # Mid-line word: push right-hand same-line clusters into free space before condensing.
                    # Only activate inter-word gap compression if trailing free space alone cannot avoid NoRoom.
                    first_nb_x0 = right_layout.clusters[0].x0
                    last_nb_x1 = right_layout.clusters[-1].x1
                    tail_free_px = max(0, right_layout.hard_limit_x - last_nb_x1 - 2)
                    gap_slack_px = 0
                    if enforce_room:
                        max_tail_avail = float(first_nb_x0 + tail_free_px - right_layout.word_gap_px) - anchor_origin_x
                        eff_avail_tail = max(avail_w, max_tail_avail) if tail_free_px > min_gain_px else avail_w
                        min_est = sum(
                            max(2.0, av * 0.65) if g.source == "space"
                            else (
                                min(av, float(g.core_w) + max(0.5, 0.70 * (av - float(g.core_w))))
                                if has_cjk_new
                                else min(av, float(g.core_w) + 0.5)
                            )
                            for g, av in zip(plans, advs)
                        )
                        min_w_est = MIN_CONDENSE_X if expand_right else 0.50
                        min_s_est = MIN_SIZE_SCALE if expand_right else 0.65
                        floor_est = max(min_w_est * min_s_est, min_scale_x or 0.0)
                        if (
                            (not has_cjk_new and eff_avail_tail < min_est * min_w_est)
                            or eff_avail_tail < min_est * floor_est
                        ):
                            min_wgap_p = max(4, int(round(0.30 * max(8, uy1 - uy0))))
                            gap_slack_px = sum(
                                max(0, min(
                                    (right_layout.clusters[i + 1].x0 - right_layout.clusters[i].x1) - min_wgap_p,
                                    int(round(0.35 * max(0, right_layout.clusters[i + 1].x0 - right_layout.clusters[i].x1))),
                                ))
                                for i in range(len(right_layout.clusters) - 1)
                            )
                    total_push_px = tail_free_px + gap_slack_px
                    if total_push_px > min_gain_px:
                        max_repl_right = first_nb_x0 + total_push_px - right_layout.word_gap_px
                        max_repl_avail = float(max_repl_right) - anchor_origin_x
                        if max_repl_avail > avail_w + 1.0:
                            pending_push = right_layout
                            avail_w = max_repl_avail
                    elif direct_limit > orig_ux1 + 1:
                        # Neighbor is blocked, but use any clean gap before it.
                        desired_ux1 = min(direct_limit, int(math.ceil(anchor_origin_x + total_w)) + 2)
                        sx1, sy0, sy1, cand_rect = _expand_work_bounds(desired_ux1, uy0, uy1, direct_limit)
                        if sx1 > orig_ux1:
                            work_ux1 = sx1
                            work_uy0 = sy0
                            work_uy1 = sy1
                            repl_clip_ux1 = work_ux1
                            eff_rect = cand_rect
                            expanded = True
                            avail_w = float(work_ux1) - anchor_origin_x

            if total_w > avail_w:
                # Stage 2: tighten inter-character spacing while keeping legible glyph separation.
                min_advs = tight_advs
                if enforce_room and ((growth is None and pending_push is None) or same_or_shorter_word):
                    # Keep the existing tracking for a fixed slot, unless spending tracking
                    # down to core_w + 0.5 avoids shrinking vertical glyph height (size_scale < 1.0).
                    keep_advs = [
                        max(2.0, av * 0.65) if g.source == "space"
                        else min(av, g.core_w + max(0.5, 0.70 * (av - g.core_w)))
                        for g, av in zip(plans, advs)
                    ]
                    min_w_chk = MIN_CONDENSE_X if expand_right else 0.50
                    if has_cjk_new or avail_w / max(sum(keep_advs), 1.0) >= min_w_chk:
                        min_advs = keep_advs
                min_tot = sum(min_advs)
                if min_tot <= avail_w and total_w > min_tot:
                    t = (avail_w - min_tot) / (total_w - min_tot)
                    advs = [mn + t * (av - mn) for mn, av in zip(min_advs, advs)]
                    total_w = sum(advs)
                else:
                    raw_ratio = avail_w / max(min_tot, 1.0)
                    if enforce_room:
                        # Vertical selections have fixed geometry and retain their
                        # established extended fitting range. Horizontal lines
                        # spend both margins before reaching the 70% / 85% floors.
                        min_width = MIN_CONDENSE_X if expand_right else .50
                        min_size = MIN_SIZE_SCALE if expand_right else .65
                        floor_ratio = max(min_width * min_size, min_scale_x or 0.)
                        if raw_ratio < floor_ratio and plans[-1].alpha is not None:
                            # There is no following glyph to separate. Spend
                            # only the tracking beyond the last painted pixel.
                            last = plans[-1]
                            painted_end = last.alpha.shape[1] - last.core_left
                            if painted_end < min_advs[-1]:
                                min_advs[-1] = painted_end
                                min_tot = sum(min_advs)
                                raw_ratio = avail_w / max(min_tot, 1.)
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
                                    f"({int(round(min_width * 100))}% condense + "
                                    f"{int(round(min_size * 100))}% size); "
                                    "use a shorter replacement."
                                ),
                            }
                        # Stage 3: horizontal condense down to min_width at full height before shrinking size.
                        used_size_scale = min(1., max(min_size, raw_ratio / min_width))
                        used_scale_x = min(1., max(min_width, raw_ratio / used_size_scale))
                        eff_scale_x = used_scale_x * used_size_scale
                        advs = [mn * eff_scale_x for mn in min_advs]
                        _resize_plans_preserve_peak(eff_scale_x, used_size_scale)
                        total_w = sum(advs)
                    else:
                        if stay_in_place and raw_ratio >= 0.96:
                            overflow = False
                            extra_width_pt = 0.0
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
                        # Follow the same condense >= 70% -> size >= 85% cascade before deeper condense.
                        if raw_ratio >= MIN_CONDENSE_X:
                            used_scale_x = min(1.0, raw_ratio)
                            used_size_scale = 1.0
                        elif raw_ratio >= MIN_CONDENSE_X * MIN_SIZE_SCALE:
                            used_scale_x = MIN_CONDENSE_X
                            used_size_scale = max(MIN_SIZE_SCALE, min(1.0, raw_ratio / MIN_CONDENSE_X))
                        else:
                            used_size_scale = MIN_SIZE_SCALE
                            used_scale_x = max(0.35, min(MIN_CONDENSE_X, raw_ratio / MIN_SIZE_SCALE))
                        eff_scale_x = used_scale_x * used_size_scale
                        advs = [mn * eff_scale_x for mn in min_advs]
                        _resize_plans_preserve_peak(eff_scale_x, used_size_scale)
                        total_w = sum(advs)

        vert_gap_filled = False
        if (vertical_upright_cjk in (1, 3) or is_vertical) and len(plans) >= 2:
            # Vertical columns (both 세로쓰기 CJK and rotated vertical labels) fill their
            # original vertical ink span top-to-bottom across [anchor_left, anchor_right].
            col_span = max(0.0, anchor_right - anchor_left)
            ink_span = sum(float(g.core_w) for g in plans)
            nat_span = sum(advs[:-1]) + float(plans[-1].core_w)
            if nat_span < col_span and col_span > 0.0 and col_span <= 6.0 * max(nat_span, 1.0):
                gap_fill = (col_span - ink_span) / float(len(plans) - 1)
                if vertical_upright_cjk == 0:
                    gap_fill = min(1.8 * target_cap_h_px, gap_fill)
                if gap_fill > 0.5:
                    advs = [
                        float(g.core_w) + (gap_fill if idx_a < len(plans) - 1 else 0.0)
                        for idx_a, g in enumerate(plans)
                    ]
                    total_w = sum(advs)
                    vert_gap_filled = True

        if growth is not None:
            x_cur = float(growth.x0)
        elif eff_align == "right":
            x_cur = anchor_right - total_w
        elif eff_align == "center":
            x_cur = ux0 + 0.5 * (avail_w - total_w)
        else:
            x_cur = anchor_origin_x if (pending_push is not None or expanded or stay_in_place) else anchor_left

        # Commit mid-line cluster push using the exact final laid-out replacement width.
        if pending_push is not None:
            first_nb_x0 = pending_push.clusters[0].x0
            last_nb_x1 = pending_push.clusters[-1].x1
            tail_free_px = max(0, pending_push.hard_limit_x - last_nb_x1 - 2)
            min_wgap_c = max(4, int(round(0.30 * max(8, uy1 - uy0))))
            gap_caps = [
                max(0, min(
                    (pending_push.clusters[i + 1].x0 - pending_push.clusters[i].x1) - min_wgap_c,
                    int(round(0.35 * max(0, pending_push.clusters[i + 1].x0 - pending_push.clusters[i].x1))),
                ))
                for i in range(len(pending_push.clusters) - 1)
            ]
            gap_slack_tot = sum(gap_caps)
            needed_shift = int(math.ceil(x_cur + total_w + pending_push.word_gap_px - first_nb_x0))
            if needed_shift > 0:
                tail_shift = min(tail_free_px, needed_shift)
                squeeze_need = min(gap_slack_tot, max(0, needed_shift - tail_shift))
                des_y0 = min(uy0, pending_push.band_y0, *(c.y0 - 2 for c in pending_push.clusters))
                des_y1 = max(uy1, pending_push.band_y1, *(c.y1 + 2 for c in pending_push.clusters))
                des_x1 = min(pending_push.hard_limit_x, max(orig_ux1, last_nb_x1 + tail_shift + 2))
                sx1, sy0, sy1, cand_rect = _expand_work_bounds(des_x1, des_y0, des_y1, pending_push.hard_limit_x)
                # Ensure the rightmost shifted cluster fits strictly inside sx1.
                tail_shift = min(tail_shift, max(0, sx1 - last_nb_x1 - 2))
                squeeze_need = min(gap_slack_tot, max(0, needed_shift - tail_shift))
                total_first_shift = tail_shift + squeeze_need
                if total_first_shift > 0:
                    moved_clusters = pending_push.clusters
                    if squeeze_need > 0 and gap_slack_tot > 0:
                        # Distribute gap compression across right-hand inter-word gaps so every word
                        # stays intact and within sx1 while opening `total_first_shift` px after target.
                        rem = squeeze_need
                        takes = [0] * len(gap_caps)
                        for idx_g, cap_g in enumerate(gap_caps):
                            if rem <= 0 or cap_g <= 0:
                                continue
                            take_g = min(cap_g, int(round(squeeze_need * (cap_g / float(gap_slack_tot)))))
                            take_g = min(take_g, rem)
                            takes[idx_g] = take_g
                            rem -= take_g
                        for idx_g, cap_g in enumerate(gap_caps):
                            if rem <= 0:
                                break
                            add_g = min(cap_g - takes[idx_g], rem)
                            takes[idx_g] += add_g
                            rem -= add_g
                        # Cluster i shifts by tail_shift + sum(takes[i:]).
                        cluster_shifts = {}
                        suffix = 0
                        for idx_c in range(len(moved_clusters) - 1, -1, -1):
                            cluster_shifts[moved_clusters[idx_c]] = tail_shift + suffix
                            if idx_c > 0:
                                suffix += takes[idx_c - 1]
                        total_first_shift = cluster_shifts[moved_clusters[0]]
                    else:
                        cluster_shifts = dict.fromkeys(moved_clusters, tail_shift)
                    work_ux1 = sx1
                    work_uy0 = sy0
                    work_uy1 = sy1
                    eff_rect = cand_rect
                    expanded = True
                    repl_clip_ux1 = min(
                        work_ux1,
                        max(orig_ux1, first_nb_x0 + total_first_shift - max(2, pending_push.word_gap_px // 2)),
                    )
            else:
                # Replacement ended up fitting before first_nb_x0; expand into gap only if needed.
                gap_limit = pending_push.direct_free_x
                if x_cur + total_w > work_ux1 and gap_limit > orig_ux1 + 1:
                    des_x1 = min(gap_limit, int(math.ceil(x_cur + total_w)) + 2)
                    sx1, sy0, sy1, cand_rect = _expand_work_bounds(des_x1, uy0, uy1, gap_limit)
                    if sx1 > orig_ux1:
                        work_ux1 = sx1
                        work_uy0 = sy0
                        work_uy1 = sy1
                        repl_clip_ux1 = work_ux1
                        eff_rect = cand_rect
                        expanded = True

        # Keep the entire laid-out run strictly within [ux0, repl_clip_ux1] whenever it fits.
        if total_w <= float(repl_clip_ux1 - ux0):
            if x_cur < ux0:
                x_cur = float(ux0)
            if x_cur + total_w > repl_clip_ux1:
                x_cur = float(repl_clip_ux1) - total_w

        for g, adv in zip(plans, advs):
            if g.retained or (g.source == "rendered" and not vert_gap_filled):
                px = round(x_cur+g.bearing)-ux0
            elif vert_gap_filled:
                px = int(round(x_cur - g.core_left)) - ux0
            else:
                slot_cx = x_cur + 0.5 * adv
                px = int(round(slot_cx - 0.5 * g.core_w - g.core_left)) - ux0
            py = int(round(target_baseline_px + g.dy_top)) - work_uy0
            # Never let a rendered cap/ascender poke above work_uy0 into a close line/rule above
            # when the original word already has caps/ascenders anchored inside [work_uy0, work_uy1].
            if (
                py < 0
                and g.source == "rendered"
                and g.alpha is not None
                and located is not None
                and target_latin_cap_hs_px
                and not target_desc_hs_px
            ):
                ys_core = np.flatnonzero(g.alpha.max(axis=1) >= 0.5)
                core_y0 = int(ys_core[0]) if ys_core.size else 0
                eff_py = py + core_y0
                if eff_py < 0 and work_uy0 + eff_py < located.ink_y0 and abs(eff_py) <= 2:
                    py = max(0, located.ink_y0 - work_uy0) - core_y0
            paste_positions.append((px, py))
            x_cur += adv

    if retained and enforce_room and target_uimg.axis_aligned:
        # Intact letters already occupy their complete vertical extent, even
        # when the selected OCR box missed the top of an ascender. Include the
        # source extent in the work canvas before seeking additional paper.
        top = max(0, min(work_uy0, *(math.floor(g.source_xy[1]) for g in retained.values())))
        bottom = min(img_h, max(work_uy1, *(math.ceil(g.source_xy[1])+g.alpha.shape[0]
                                           for g in retained.values())))
        if top < work_uy0 or bottom > work_uy1:
            paste_positions = [(x, y+work_uy0-top) for x,y in paste_positions]
            work_uy0, work_uy1 = top, bottom
            eff_rect |= rect_from_displayed(page, target_uimg.upright_to_disp_rect(ux0, top, work_ux1, bottom))

    # Allow clean-paper vertical gutter growth when a replacement glyph's actual bitmap height
    # exceeds (work_uy1 - work_uy0) (e.g. adding a capital 'X' to a lowercase-only word like
    # 'assume'->'Xssume', or a descender / full syllable) so line 7916 never vertically squishes glyphs.
    if (expanded or enforce_room or expand_right) and target_uimg.axis_aligned and target_uimg.upright is not None:
        cur_h = max(1, work_uy1 - work_uy0)
        spans_y = [(py, py+g.alpha.shape[0]) for g, (_,py) in zip(plans, paste_positions)
                   if g.alpha is not None]
        need_top_abs = work_uy0+min((top for top,_ in spans_y), default=0)
        need_bot_abs = work_uy0+max((bot for _,bot in spans_y), default=cur_h)
        if need_top_abs < work_uy0 or need_bot_abs > work_uy1:
            max_vgrow = max(6, int(round(0.55 * cur_h)))
            req_up = min(max_vgrow, max(0, work_uy0 - need_top_abs))
            req_dn = min(max_vgrow, max(0, need_bot_abs - work_uy1))

            def _row_is_clean_paper(ry: int) -> bool:
                if ry < 0 or ry >= img_h:
                    return False
                left, right = ux0, work_ux1
                if old_chars and enforce_room:
                    # Only new ink that actually crosses this end of the
                    # selection needs a gutter. Unrelated ascenders elsewhere
                    # on the same line must not shorten the new capital.
                    crossing = [(ux0+px, ux0+px+g.alpha.shape[1]) for g,(px,py) in zip(plans, paste_positions)
                                if not g.retained and g.alpha is not None and
                                (work_uy0+py < work_uy0 if ry < work_uy0 else
                                 work_uy0+py+g.alpha.shape[0] > work_uy1)]
                    if crossing:
                        left = max(0, min(a for a,_ in crossing)-1)
                        right = min(img_w, max(b for _,b in crossing)+1)
                row_s = target_uimg.upright[ry, left:right]
                if row_s.size == 0:
                    return False
                if old_chars and enforce_room:
                    xx = np.arange(left,right)+.5
                    ys = np.floor(to_native.b*xx+to_native.d*(ry+.5)+to_native.f).astype(int)
                    xs = np.floor(to_native.a*xx+to_native.c*(ry+.5)+to_native.e).astype(int)
                    ok = (xs >= 0) & (ys >= 0) & (xs < observation.shape[1]) & (ys < observation.shape[0])
                    own = np.zeros_like(ok)
                    own[ok] = registration.own[ys[ok],xs[ok]]
                    row_s = row_s[~own]
                    if not row_s.size:
                        return True
                if target_uimg.bilevel:
                    return not bool((row_s[..., 0] < 128).any())
                diff_r = np.linalg.norm(row_s.astype(np.float32) - dst_paper.reshape(1, -1), axis=1)
                return float(diff_r.max()) < max(26.0, 0.22 * max(target_contrast, 40.0))

            # Walk row-by-row into verified clean paper (leaving a 2-px guard from any ink row).
            guard_v = 2
            pad_up = 0
            for d in range(1, req_up + 1):
                if all(_row_is_clean_paper(work_uy0 - d - g) for g in range(guard_v + 1)):
                    pad_up = d
                else:
                    break
            pad_dn = 0
            for d in range(1, req_dn + 1):
                if all(_row_is_clean_paper(work_uy1 - 1 + d + g) for g in range(guard_v + 1)):
                    pad_dn = d
                else:
                    break
            if pad_up > 0 or pad_dn > 0:
                new_y0_cand = max(0, work_uy0 - pad_up)
                new_y1_cand = min(img_h, work_uy1 + pad_dn)
                _, sy0_g, sy1_g, cand_rect_g = _expand_work_bounds(work_ux1, new_y0_cand, new_y1_cand, work_ux1)
                if sy0_g < work_uy0 or sy1_g > work_uy1:
                    dy_shift = work_uy0 - sy0_g
                    work_uy0 = sy0_g
                    work_uy1 = sy1_g
                    eff_rect = cand_rect_g
                    if dy_shift != 0:
                        paste_positions = [(px, py + dy_shift) for px, py in paste_positions]

    # A misregistered OCR baseline or source slot can put an otherwise fitting
    # digit across the edge. Fit the actual bitmap, including its antialiasing.
    repl_start = growth.x0 if growth else ux0
    last_paper = math.floor(raw_rx1+1e-4)-1
    if (not expanded and not is_vertical and target_uimg.axis_aligned and
            anchor_right <= last_paper and repl_start < last_paper <= repl_clip_ux1):
        # Leave the source's final paper sample in place. At non-native
        # render scales it also contributes to the first exterior pixel.
        repl_clip_ux1 = last_paper
    box_w_repl = max(1, repl_clip_ux1 - repl_start)
    box_h_work = max(1, work_uy1 - work_uy0)
    for i, (glyph, (px, py)) in enumerate(zip(plans, paste_positions)):
        if glyph.alpha is None:
            continue
        if glyph.retained:
            continue
        h, w = glyph.alpha.shape
        factor = min(1.0, box_h_work / h, box_w_repl / w)
        if factor < 1:
            w, h = max(1, round(w * factor)), max(1, round(h * factor))
            prev_pk = float(glyph.alpha.max())
            glyph.alpha = cv2.resize(glyph.alpha, (w, h), interpolation=cv2.INTER_AREA)
            if not target_uimg.bilevel:
                new_pk = float(glyph.alpha.max())
                if prev_pk >= 0.90 and 0.25 < new_pk < prev_pk * 0.95:
                    glyph.alpha = np.clip(glyph.alpha * (prev_pk / new_pk), 0.0, 1.0).astype(np.float32)
        paste_positions[i] = (int(np.clip(px, repl_start-ux0, repl_clip_ux1-ux0-w)), int(np.clip(py, 0, box_h_work - h)))

    if retained:
        absolute = [(ux0+px, work_uy0+py) for px,py in paste_positions]
        if moved_clusters:
            shifts = [((c.x0, c.y0, c.x1, c.y1), cluster_shifts[c]) for c in moved_clusters]
            reserve = _make_gate(doc, page, target_uimg, rect, source_box, eff_rect, shifts,
                                 eff_align, new_text, (), metrics=line_observation, tail=tail)
            repl_start, repl_clip_ux1 = _native_slot(reserve, target_uimg, page, source_box,
                                                     repl_start, repl_clip_ux1)
        try:
            fitted = _fit_retained_run(plans, absolute, repl_start, repl_clip_ux1,
                                       eff_align, observation, fixed_indices=fixed_indices)
        except ScanRefusal as exc:
            if tail is not None:
                raise
            if exc.code != "no_room" or not enforce_room or is_vertical:
                raise
            from .scan_writer import full_size_line
            alternative = full_size_line(doc, page_number, rect, new_text, old_text,
                                         layer_rect, font_class, use_ocr)
            if alternative is None:
                raise
            return alternative
        if enforce_room and not is_vertical and any(
            h-g.alpha.shape[0] > max(1., .08*h) for g, h in natural_heights
        ):
            from .scan_writer import full_size_line
            alternative = full_size_line(doc, page_number, rect, new_text, old_text,
                                         layer_rect, font_class, use_ocr)
            if alternative is not None:
                return alternative
            if any(g.alpha.shape[0]+.5 < h*MIN_SIZE_SCALE*MIN_CONDENSE_X for g, h in natural_heights):
                raise ScanRefusal("no_room", {"reason": "intact_letters_exceed_run"})
        paste_positions = [(x-ux0, y-work_uy0) for x,y in fitted]

    # 5. Erase ONLY the original selected printed region (plus old positions of shifted clusters),
    #    then composite replacement glyphs and exact re-composited shifted clusters.
    dirty_images: dict[int, tuple[np.ndarray, bool]] = {}
    mrc_fg_ink: np.ndarray | None = None
    if parent_xref is not None and any(g.alpha is not None for g in plans):
        mrc_fg_ink = _sample_mrc_foreground_ink(
            doc, page, parent_xref, top_p, target_p, target_uimg, orig_ux0, uy0, orig_ux1, uy1,
        )
    raw_painted_full: np.ndarray | None = None
    erase_start_x = located.erase_x0 if growth and located else orig_ux0
    erase_end_x = located.erase_x1 if growth and located else orig_ux1
    def gate_at(positions):
        return _make_gate(doc, page, target_uimg, rect, (erase_start_x, uy0, erase_end_x, uy1), eff_rect,
                      [((c.x0, c.y0, c.x1, c.y1), cluster_shifts[c]) for c in moved_clusters],
                      eff_align, new_text,
                      [(g.char, g.alpha, ux0+px, work_uy0+py) for g, (px, py) in zip(plans, positions) if not g.retained],
                      retained=[(g, ux0+px, work_uy0+py) for g,(px,py) in zip(plans,positions) if g.retained],
                      metrics=line_observation, tail=tail, rim_dust=bool(vertical_upright_cjk and enforce_room and target_uimg.bilevel),
                      paint_clip=(ux0, work_uy0, work_ux1, work_uy1) if target_uimg.axis_aligned else None,
                      fixed_rect=not enforce_room and not (ink_snapped or expanded or moved_clusters),
                      rigid_sides=True)

    try:
        gate = gate_at(paste_positions)
    except ScanRefusal as exc:
        if (exc.detail.get("reason") != "stationary_ink_collision"
                or not retained or not expanded or is_vertical):
            raise
        # Moving retained ink may cover a speck between two printed words.
        # Translate the complete replacement within the allocated paper slack;
        # each candidate must independently pass all native footprint checks.
        edges = [(ux0+x, ux0+x+g.alpha.shape[1]) for g, (x, _) in zip(plans, paste_positions)
                 if g.alpha is not None]
        limit = max(1, math.ceil(.5*(uy1-uy0)))
        left = min(limit, max(0, min(l for l, _ in edges)-repl_start))
        right = min(limit, max(0, repl_clip_ux1-max(r for _, r in edges)))
        for offset in sorted((s for s in range(-left, right+1) if s), key=abs):
            shifted = [(x+offset, y) for x, y in paste_positions]
            try:
                gate = gate_at(shifted)
            except ScanRefusal:
                continue
            paste_positions = shifted
            break
        else:
            if not enforce_room or align != "auto" or not allow_push:
                raise
            # The planned side is occupied. Reinspect the opposite run and
            # its word gaps before the first write to any document layer.
            return _edit_printed_doc(
                doc, page_number, rect, new_text, align="right" if eff_align == "left" else "left",
                use_ocr=use_ocr, font_class=font_class, layer_rect=layer_rect, min_scale_x=min_scale_x,
                expand_right=expand_right, allow_push=allow_push, max_right_disp=max_right_disp,
                enforce_room=enforce_room, allow_blank_wrap=allow_blank_wrap, snap_to_ink=snap_to_ink,
                source_word=source_word)
    repeat = _repeat_mode.get()
    if ((repeat == "probe" or isinstance(repeat, list)) and retained and not probe
            and target_uimg.axis_aligned and not vertical_upright_cjk and not gate.plan.switched_face):
        absolute = [(ux0+x, work_uy0+y) for x, y in paste_positions]
        copy = _repeated_run(plans, absolute, old_chars, repl_start, repl_clip_ux1, tail)
        if copy is not None:
            if repeat == "probe":
                raise _TryRepeatedRun(gate, copy)
            frame = gate.plan.registration.frame
            if tail is not None and tail.placement_slope is not None:
                frame = replace(frame, skew=math.atan(tail.placement_slope))
            vector = scan_move._shift(frame, copy.shift)
            positions = [(round(g.source_xy[0])+vector[0]-ux0, round(g.source_xy[1])+vector[1]-work_uy0)
                         for g in copy.donors]
            plans = plans[:copy.start] + copy.donors + plans[copy.stop:]
            paste_positions = paste_positions[:copy.start] + positions + paste_positions[copy.stop:]
            gate = gate_at(paste_positions)
            repeat.append((gate.before, copy, vector))
    gate = _apply_transplant(doc, page, gate, target_uimg, dirty_images, imgs)
    if gate.before.kind == "mrc" and bgs:
        gate = _restore_mrc_local_paper(doc, page, gate, target_p, imgs, dirty_images, eff_rect)
    if gate.plan.permitted.any():
        footprint = scan_move._bounds(gate.plan.permitted)
        eff_rect |= pymupdf.Rect(footprint) * pymupdf.Matrix(gate.before.to_page)
    if target_uimg.axis_aligned and target_uimg.upright is not None:
        region_f = target_uimg.upright[work_uy0:work_uy1, ux0:work_ux1].astype(np.float32)
        erased_region_u = region_f[..., 0].copy()

        for g, (px, py) in zip(plans, paste_positions):
            if g.retained:
                continue
            _composite_glyph(
                region_f, g, px, py,
                bilevel=target_uimg.bilevel, cmyk=cmyk,
                dst_paper=dst_paper, fallback_ink=dst_ink_color,
            )

        painted_upright = (region_f[..., 0] < 128) & (erased_region_u >= 128)
        out_roi = np.rint(region_f).clip(0, 255).astype(np.uint8)
        target_uimg.upright[work_uy0:work_uy1, ux0:work_ux1] = out_roi
        target_uimg.sync_work_to_raw()
        target_uimg.dirty = True
        dirty_images[target_p.xref] = (target_uimg.raw, target_uimg.is_mask)

        def _upright_bool_to_raw(mask_u: np.ndarray, rx0_u: int, ry0_u: int, rx1_u: int, ry1_u: int) -> np.ndarray:
            raw_full = np.zeros(target_uimg.work.shape[:2], dtype=bool)
            m = target_uimg.m_d2i
            if abs(m.b) < 1e-6 and abs(m.c) < 1e-6:
                v = raw_full
                if m.d < 0:
                    v = v[::-1, :]
                if m.a < 0:
                    v = v[:, ::-1]
            else:
                v = raw_full.swapaxes(0, 1)
                if m.c < 0:
                    v = v[::-1, :]
                if m.b < 0:
                    v = v[:, ::-1]
            v[ry0_u:ry1_u, rx0_u:rx1_u] = mask_u
            return raw_full

        if parent_xref is not None and painted_upright.any():
            raw_painted_full = _upright_bool_to_raw(painted_upright, ux0, work_uy0, work_ux1, work_uy1)

    else:
        # Project replacement mattes only. Peer samples stay in their native grid.
        raw_painted_full = np.zeros(target_uimg.work.shape[:2], bool)
        for glyph, (px, py) in zip(plans, paste_positions):
            if glyph.retained or glyph.alpha is None:
                continue
            matrix = pymupdf.Matrix(1, 0, 0, 1, ux0+px, work_uy0+py) * ~target_uimg.m_d2u * target_uimg.m_d2i
            h, w = glyph.alpha.shape
            l, t, r, b = _window_boxes((0, 0, w, h), matrix, target_uimg.work.shape[:2])
            if r <= l or b <= t:
                continue
            mc = pixel_center_matrix(matrix * pymupdf.Matrix(1, 0, 0, 1, -l, -t))
            alpha = cv2.warpAffine(glyph.alpha, np.array([[mc.a, mc.c, mc.e], [mc.b, mc.d, mc.f]]),
                                   (r-l, b-t), flags=cv2.INTER_NEAREST if target_uimg.bilevel else cv2.INTER_LINEAR)
            canvas = target_uimg.work[t:b, l:r].astype(np.float32)
            _composite_glyph(canvas, replace(glyph, alpha=alpha), 0, 0, bilevel=target_uimg.bilevel,
                             cmyk=cmyk, dst_paper=dst_paper, fallback_ink=dst_ink_color)
            target_uimg.work[t:b, l:r] = np.rint(canvas).clip(0, 255).astype(np.uint8)
            raw_painted_full[t:b, l:r] |= alpha >= .5
        target_uimg.sync_work_to_raw()
        dirty_images[target_p.xref] = (target_uimg.raw, target_uimg.is_mask)

    if parent_xref is not None and any(g.alpha is not None for g in plans):
        _contrast_mrc_foreground(
            doc, page, parent_xref, top_p, eff_rect, dirty_images,
            target_ink=mrc_fg_ink,
            paint_mask_raw=raw_painted_full,
            mask_placement=target_p,
        )

    _protect_transplant(doc, gate, target_uimg, dirty_images)

    # 6. Re-encode modified page image(s) in place (cloning per page if shared;
    #    isolating unstaged JPX streams so untouched exterior pixels never drift).
    log = provenance.log_entry(page=page_number, rect=eff_rect, mode=MODE_NAME)
    log["selections"] = [eff_rect]
    work_rot = page.rotation
    if restore_rotation is not None and work_rot != restore_rotation:
        page.set_rotation(restore_rotation)
    try:
        encoding_used = _reencode_dirty_images(doc, page, dirty_images, imgs, target_p, log,
                                                gate=gate, exact_target=True)
    finally:
        if restore_rotation is not None and page.rotation != work_rot:
            page.set_rotation(work_rot)

    # 7. Sync searchable hidden text layer in stream reading order at exact real ink positions
    #    (emitting one box per word for multi-word replacements, plus shifted boxes for moved words).
    placed_boxes = [
        (ux0 + px, work_uy0 + py, ux0 + px + g.alpha.shape[1], work_uy0 + py + g.alpha.shape[0])
        for g, (px, py) in zip(plans, paste_positions)
        if g.alpha is not None and g.alpha.size > 0
    ]
    if placed_boxes:
        pl_disp = target_uimg.upright_to_disp_rect(
            max(ux0, min(b[0] for b in placed_boxes)),
            max(work_uy0, min(b[1] for b in placed_boxes)),
            min(work_ux1, max(b[2] for b in placed_boxes)),
            min(work_uy1, max(b[3] for b in placed_boxes)),
        )
        placed_ink_rect = rect_from_displayed(page, pl_disp)
        if placed_ink_rect.is_empty or placed_ink_rect.width < 1.0 or placed_ink_rect.height < 1.0:
            placed_ink_rect = eff_rect
    else:
        placed_ink_rect = eff_rect

    # Build per-word exact ink insertions for the replacement run.
    clean_text = new_text.strip()
    repl_insertions: list[tuple[str, pymupdf.Rect]] = []
    if clean_text:
        cur_chars: list[str] = []
        cur_boxes: list[tuple[int, int, int, int]] = []
        for g, (px, py) in zip(plans, paste_positions):
            if g.source == "space":
                if cur_chars and cur_boxes:
                    wd = target_uimg.upright_to_disp_rect(
                        max(ux0, min(b[0] for b in cur_boxes)),
                        max(work_uy0, min(b[1] for b in cur_boxes)),
                        min(work_ux1, max(b[2] for b in cur_boxes)),
                        min(work_uy1, max(b[3] for b in cur_boxes)),
                    )
                    wr = rect_from_displayed(page, wd)
                    if not wr.is_empty and wr.width >= 0.5 and wr.height >= 0.5:
                        repl_insertions.append(("".join(cur_chars), wr))
                cur_chars = []
                cur_boxes = []
            else:
                cur_chars.append(g.char)
                if g.alpha is not None and g.alpha.size > 0:
                    cur_boxes.append((ux0 + px, work_uy0 + py, ux0 + px + g.alpha.shape[1], work_uy0 + py + g.alpha.shape[0]))
        if cur_chars and cur_boxes:
            wd = target_uimg.upright_to_disp_rect(
                max(ux0, min(b[0] for b in cur_boxes)),
                max(work_uy0, min(b[1] for b in cur_boxes)),
                min(work_ux1, max(b[2] for b in cur_boxes)),
                min(work_uy1, max(b[3] for b in cur_boxes)),
            )
            wr = rect_from_displayed(page, wd)
            if not wr.is_empty and wr.width >= 0.5 and wr.height >= 0.5:
                repl_insertions.append(("".join(cur_chars), wr))

    insert_rect = placed_ink_rect if (ink_snapped or expanded) else eff_rect
    if not expanded:
        repl_insertions = [(clean_text, insert_rect)] if clean_text else []
    elif not repl_insertions and clean_text:
        repl_insertions = [(clean_text, insert_rect)]

    # Match and shift same-line hidden text words that moved with `moved_clusters`.
    shifted_redact_rects: list[pymupdf.Rect] = []
    shifted_insertions: list[tuple[str, pymupdf.Rect]] = []
    shifted_sources = []
    if moved_clusters and page_chars:
        orig_char_ids = {idx_c for idx_c, _ in orig_in_rect}
        # Estimate drift between hidden word boxes and real ink so drifted words match accurately.
        drift_dx_pt = 0.0
        drift_dy_pt = 0.0
        if located is not None and orig_in_rect:
            o_u = orig_in_rect[0][1].bbox_disp
            for _, cb_o in orig_in_rect[1:]:
                o_u = o_u | cb_o.bbox_disp
            ink_u_disp = target_uimg.upright_to_disp_rect(
                located.ink_x0, located.ink_y0, located.ink_x1, located.ink_y1,
            )
            drift_dx_pt = float(ink_u_disp.x0 - o_u.x0)
            drift_dy_pt = float(ink_u_disp.y0 - o_u.y0)

        # Group same-line hidden chars by word_id.
        by_word: dict[tuple[int, int], list[_CharBox]] = {}
        for idx_c, cb in enumerate(page_chars):
            if cb.source != "text_layer" or idx_c in orig_char_ids:
                continue
            ov_y = min(orig_rect_disp.y1, cb.bbox_disp.y1) - max(orig_rect_disp.y0, cb.bbox_disp.y0)
            min_h_d = max(1.0, min(orig_rect_disp.height, cb.bbox_disp.height))
            same_line = (target_line_id is not None and cb.line_id == target_line_id) or (ov_y >= 0.30 * min_h_d)
            if not same_line:
                continue
            by_word.setdefault((cb.line_id, cb.word_id), []).append(cb)

        shifted_runs = []
        for dx in set(cluster_shifts.values()):
            group = [c for c in moved_clusters if cluster_shifts[c] == dx]
            if tail is None:
                shifted_runs.append((group[0].x0, group[-1].x1, dx))
            else:
                shifted_runs.extend((c.x0,c.x1,dx) for c in group if dx)
        matched_words = []
        for w_chars in by_word.values():
            w_chars.sort(key=lambda c: c.bbox_disp.x0)
            w_txt = "".join(c.char for c in w_chars).strip()
            if not w_txt:
                continue
            wb = w_chars[0].bbox_disp
            for c_w in w_chars[1:]:
                wb = wb | c_w.bbox_disp
            est_cx = 0.5 * (wb.x0 + wb.x1) + drift_dx_pt
            cx_px, _, _, _ = target_uimg.disp_to_upright(pymupdf.Rect(est_cx, 0, est_cx, 0))
            for first, last, dx in shifted_runs:
                if first - 2 <= cx_px <= last + 2:
                    matched_words.append((wb.x0, w_txt, wb, dx / target_uimg.sx))
                    break
        matched_words.sort(key=lambda item: item[0])
        for _, w_txt, wb, shift_dx_pt in matched_words:
            wb_unrot = rect_from_displayed(page, wb)
            ins_w = min(0.4, wb_unrot.width * 0.1, wb_unrot.height * 0.1)
            shifted_sources.append(wb_unrot)
            shifted_redact_rects.append(wb_unrot + (ins_w, ins_w, -ins_w, -ins_w))
            new_wb_disp = pymupdf.Rect(
                wb.x0 + drift_dx_pt + shift_dx_pt,
                wb.y0 + drift_dy_pt,
                wb.x1 + drift_dx_pt + shift_dx_pt,
                wb.y1 + drift_dy_pt,
            )
            if tail is not None:
                matrix = pymupdf.Matrix(gate.before.to_page)
                # Identify the peer in the source native grid. Use the linear
                # part of its exact placement transform for both coordinates.
                centre = (wb_unrot.tl+wb_unrot.br)/2 * ~matrix + pymupdf.Point(*gate.before.origin)
                idx = min(range(len(tail.words)), key=lambda i:
                          max(tail.words[i].x0-centre.x, centre.x-tail.words[i].x1, 0.))
                dx = tail.shifts[idx]
                dy = round(dx*tail.slope)
                vx, vy = dx*matrix.a+dy*matrix.c, dx*matrix.b+dy*matrix.d
                new_box = wb_unrot + (vx,vy,vx,vy)
            else:
                new_box = _moved_hidden_rect(gate, wb_unrot, rect_from_displayed(page, new_wb_disp))
            shifted_insertions.append((w_txt, new_box))

    translated = []
    if tail is not None and shifted_insertions:
        from .reflow import translate_hidden_words
        translated = list(zip(shifted_sources, [r for _,r in shifted_insertions]))
        translate_hidden_words(page, translated)
        shifted_redact_rects = []
    all_insertions = sorted(repl_insertions + ([] if translated else shifted_insertions),
                            key=lambda item: rect_to_displayed(page, item[1]).x0)
    use_sep_words = (len(all_insertions) > 1) or bool(shifted_insertions)
    if not use_sep_words and layer_rect is not None and all_insertions:
        # If the redacted hidden-layer strip consumes an adjacent span's whitespace OR
        # sits immediately beside a distinct same-line hidden word (e.g. '·' before '정책연구소'),
        # wrap the replacement in word-separating spaces so get_text('words') never glues them.
        lr_check = pymupdf.Rect(layer_rect)
        for sp_h in spans:
            if sp_h.visibility == "visible" or not lr_check.intersects(sp_h.bbox):
                continue
            for ch_h, _, ch_b in sp_h.chars:
                if ch_h.isspace():
                    cb_r = pymupdf.Rect(ch_b)
                    cx_m = 0.5 * (cb_r.x0 + cb_r.x1)
                    cy_m = 0.5 * (cb_r.y0 + cb_r.y1)
                    if (
                        pymupdf.Point(cx_m, cy_m) in lr_check
                        or (lr_check.height <= 1.0 and lr_check.x0 <= cx_m <= lr_check.x1
                            and cb_r.y0 <= 0.5 * (lr_check.y0 + lr_check.y1) <= cb_r.y1)
                    ):
                        use_sep_words = True
                        break
            if use_sep_words:
                break
        if not use_sep_words:
            ins_d0 = rect_to_displayed(page, all_insertions[0][1])
            ins_d1 = rect_to_displayed(page, all_insertions[-1][1])
            ins_cy = 0.5 * (ins_d0.y0 + ins_d0.y1)
            ins_h = max(4.0, ins_d0.height)
            lr_d = rect_to_displayed(page, lr_check)
            for w_h in page.get_text("words"):
                wr = pymupdf.Rect(w_h[:4]) * page.rotation_matrix
                wcx = 0.5 * (wr.x0 + wr.x1)
                wcy = 0.5 * (wr.y0 + wr.y1)
                if abs(wcy - ins_cy) > 0.65 * max(ins_h, wr.height):
                    continue
                # Skip the target word itself (its center lies inside layer_rect or ins_d0).
                if (lr_d.x0 <= wcx <= lr_d.x1) or (ins_d0.x0 <= wcx <= ins_d1.x1):
                    continue
                # Distinct neighboring word very close to (or overlapping edge of) our replacement.
                gap_l = ins_d0.x0 - wr.x1
                gap_r = wr.x0 - ins_d1.x1
                if (-0.35 * ins_h <= gap_l <= 0.45 * ins_h) or (-0.35 * ins_h <= gap_r <= 0.45 * ins_h):
                    use_sep_words = True
                    break
    if layer_rect is not None:
        # OCR word bounds describe ink. A coarse hidden line can lay out its
        # characters at different positions, so remove its matched run separately.
        redact_list = [pymupdf.Rect(layer_rect)] + shifted_redact_rects
        _sync_hidden_text_in_order(page, redact_list, all_insertions, separate_words=use_sep_words)
    elif has_hidden_overlap:
        if orig_in_rect:
            hidden_union = rect_from_displayed(page, orig_in_rect[0][1].bbox_disp)
            for _, cb_h in orig_in_rect[1:]:
                hidden_union |= rect_from_displayed(page, cb_h.bbox_disp)
            # Keep redaction bounded to the originally selected hidden chars.
            h_base = hidden_union if not hidden_union.is_empty else rect
        else:
            h_base = rect
        inset = min(0.4, h_base.width * 0.1, h_base.height * 0.1)
        redact_r = h_base + (inset, inset, -inset, -inset)
        _sync_hidden_text_in_order(page, [redact_r] + shifted_redact_rects, all_insertions, separate_words=use_sep_words)
    elif registered and placed_boxes and len(all_insertions) == 1 and not shifted_insertions:
        # Use the ink extent as the searchable word box. Font ascenders and
        # descenders extend beyond painted letters in the invisible text font.
        word, _ = all_insertions[0]
        bounds = pl_disp | orig_rect_disp
        font = pymupdf.Font("helv")
        size = bounds.height / (font.ascender-font.descender)
        origin = pymupdf.Point(bounds.x0, bounds.y0+size*font.ascender) * page.derotation_matrix
        overlay.write_upright_text(page, origin, word, font, size,
                                   scale_x=bounds.width/font.text_length(word, fontsize=size), render_mode=3)
    elif all_insertions:
        _sync_hidden_text_in_order(page, [], all_insertions, separate_words=use_sep_words)

    # 8. Mandatory provenance log (never records old/new strings; mode is always "edit-printed").
    overlay.write_raster_log(doc, [log])

    cloned_chars = [c for g in plans if g.source == "cloned" for c in scan_synth.graphemes(g.char)]
    rendered_chars = [g.char for g in plans if g.source == "rendered"]
    char_report = []
    for g in plans:
        entry: dict[str, Any] = {"char": g.char, "source": g.source}
        if g.source == "cloned":
            entry["source_bbox"] = g.source_bbox_unrot
            entry["distance_pt"] = g.distance_pt
            if g.donor_witness:
                entry["donor_witness"] = g.donor_witness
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
    out_report["scan_gate"] = _gate_hidden(
        gate, repl_insertions, [pymupdf.Rect(layer_rect)] if layer_rect is not None else
        ([redact_r] if has_hidden_overlap else []),
        [(txt, old, new) for (txt, new), old in zip(shifted_insertions, shifted_sources)])
    registered = gate.plan.registration
    if registered.straddle:
        boundary = sum(np.count_nonzero(c.mask & ~registered.own[scan_move._slice(c.bbox)])
                       for c in registered.clusters if c.kind == "own")
        if boundary:
            out_report["selection_edge_samples_preserved"] = int(boundary)
    if tail is not None:
        out_report["tail"] = tail.report()
        if tail.overrun:
            out_report["warning"] = {"code": "margin_overrun", "overrun_px": tail.overrun}
    if moved_clusters:
        # The move list starts with neighbouring words and ends with source
        # letters repositioned inside the replacement. Report neighbour travel.
        neighbour_count = sum(bool(cluster_shifts[c]) for c in moved_clusters)
        moved_shift_px = max((m.shift[0] for m in gate.plan.moves[:neighbour_count]), key=abs, default=0)
        out_report["clusters_shifted"] = len(moved_clusters)
        out_report["shift_px"] = float(moved_shift_px)
        out_report["shift_pt"] = round(float(moved_shift_px) / target_uimg.sx, 2)
        out_report["hidden_words_shifted"] = len(shifted_insertions)
    if expanded or ink_snapped:
        out_report["affected_rect"] = [round(float(v), 2) for v in eff_rect]
    return out_report


def _sync_hidden_text_in_order(
    page: pymupdf.Page,
    redact_rects: list[pymupdf.Rect],
    insertions: list[tuple[str, pymupdf.Rect]],
    *,
    separate_words: bool = False,
) -> None:
    """Replace hidden OCR text at its original stream position in reading order."""
    clean_ins = [(tok, r) for tok, r in insertions if tok]
    if redact_rects:
        try:
            from . import reflow as _reflow

            _reflow._replace_hidden_run(page, redact_rects, clean_ins, separate_words=separate_words)
            return
        except (ValueError, RuntimeError, KeyError, ZeroDivisionError):
            pass
        overlay.redact_text_only(page, redact_rects)
    for tok, r in clean_ins:
        if separate_words and len(clean_ins) > 1:
            font = pymupdf.Font("helv") if tok.isascii() else fonts.subset_font("korea", tok + " ")
            disp = r * page.rotation_matrix
            tok_len = font.text_length(tok)
            if tok_len > 0:
                sp = disp.width * font.text_length(" ") / tok_len
                r_pad = (disp + (-sp, 0, sp, 0)) * page.derotation_matrix
                overlay.insert_hidden_text(page, r_pad, " " + tok + " ", font=font)
                continue
        overlay.insert_hidden_text(page, r, tok)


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


def _barcode_band(image, x0, x1, top, bottom, height):
    """Find a persistent bar train over the text with quiet stock at both ends."""
    target = image[top:bottom, x0:x1].mean(axis=2)
    if not target.size:
        return None
    low, high = np.percentile(target, [20, 80], axis=1)
    dark = target < ((low+high)/2)[:, None]
    edges = np.count_nonzero(dark[:, 1:] != dark[:, :-1], axis=1)
    striped = (edges >= 12) & (high-low > 45)
    bands = np.flatnonzero(np.diff(np.pad(striped, 1))).reshape(-1, 2)
    for start, end in reversed(bands):
        if end-start < .3*height:
            continue
        section = dark[start:end]
        # Compare complete rows to the middle scanline. Slight tilt can move
        # an edge a sample over the bar height while preserving the train.
        if np.mean(section == section[len(section)//2]) < .9:
            continue
        cutoff = float(np.median((low[start:end]+high[start:end])/2))
        bars = np.median(image[top+start:top+end].mean(axis=2), axis=0) < cutoff
        mid = np.flatnonzero(np.diff(bars[x0:x1]))
        if len(mid) < 12:
            continue
        widths = np.diff(mid)
        module = max(1., float(np.percentile(widths, 20)))
        quiet = max(4*module, 1.5*np.percentile(widths, 90))
        spaces = np.flatnonzero(np.diff(np.pad(~bars, 1))).reshape(-1, 2)
        zones = [(l, r) for l, r in spaces if r-l >= quiet]
        left = max((r for l, r in zones if r <= x0+module), default=None)
        right = min((l for l, r in zones if l >= x1-module), default=None)
        if left is None or right is None:
            continue
        runs = np.diff(np.r_[left, left+np.flatnonzero(np.diff(bars[left:right]))+1, right])
        if runs.max() <= max(4*module+1, quiet):
            return top+end
    return None


def _fit_barcode_label(page: pymupdf.Page, rect: pymupdf.Rect, source: str | None, value: str) -> dict | None:
    """Fit the human-readable digit group below a barcode between its untouched neighbours."""
    if not source or not value.strip():
        return None
    images = [pl for pl in placements(page) if pl.xref and pl.bbox.contains(rect)]
    if not images or not images[-1].axis_aligned:
        return None
    doc, image = page.parent, images[-1]
    spans = [span for span in inspector.text_spans(page) if rect.intersects(span.bbox)]
    if any(span.visibility == "visible" for span in spans):
        return None
    if doc.xref_get_key(image.xref, "SMask")[0] != "null" or doc.xref_get_key(image.xref, "Mask")[0] != "null":
        return None
    uimg = _build_upright_image(doc, page, image)
    if uimg.upright is None or uimg.upright.shape[2] != 3:
        return None
    box = uimg.disp_to_upright(rect * page.rotation_matrix)
    height = box[3] - box[1]
    if height <= 0 or box[2]-box[0] <= 0:
        return None
    ih, iw = uimg.upright.shape[:2]
    x, y = max(0, int(box[0]-2*height)), max(0, int(box[1]-1.4*height))
    right = min(iw, math.ceil(box[2]+2*height))
    bottom = min(ih, math.ceil(box[3]+.65*height))
    tile = uimg.upright[y:bottom, x:right]
    gray = tile.mean(axis=2)
    target = gray[:, max(0, int(box[0]-x)):int(box[2]-x)+1]
    if not target.size:
        return None
    bar_end = _barcode_band(uimg.upright, max(0, int(box[0])), min(iw, math.ceil(box[2])),
                           y, min(ih, int((box[1]+box[3])/2)), height)
    if bar_end is None:
        return None
    end = bar_end-y
    sample = target[end+2:end+max(10, int(height))]
    if not sample.size:
        return None
    low, high = np.percentile(sample, [8, 85])
    cutoff = low + .38*(high-low)
    ink = gray < cutoff
    occupied = (target < cutoff).sum(axis=1) >= 2
    occupied[:end] = False
    runs = np.flatnonzero(np.diff(np.pad(occupied, 1))).reshape(-1, 2)
    rows = [(t, b) for t, b in runs if .35*height <= b-t <= 1.25*height and t-end <= .4*height]
    if len(rows) != 1:
        return None
    top, base = rows[0]
    h = base-top
    if top < 1 or base >= len(gray):
        return None
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink[top:base].astype(np.uint8))
    digits = sorted((p[:4] for p in stats[1:] if p[3] >= .72*h and p[4] >= .04*h*h), key=lambda p: p[0])
    groups = []
    for digit in digits:
        if not groups or digit[0] - (groups[-1][-1][0]+groups[-1][-1][2]) > .42*h:
            groups.append([])
        groups[-1].append(digit)
    center = (box[0]+box[2])/2-x
    group_index = next((n for n, group in enumerate(groups)
                        if group[0][0] <= center <= group[-1][0]+group[-1][2]), -1)
    if not 0 < group_index < len(groups)-1:
        return None
    group = groups[group_index]
    previous = groups[group_index-1][-1]
    prev = previous[0]+previous[2]
    first, last = group[0][0], group[-1][0]+group[-1][2]
    if len(group) == len(source)-1 and len(groups[group_index-1]) == 1 and abs(prev-(box[0]-x)) < .3*h:
        # Regional OCR may join the isolated prefix digit across its wide gutter.
        source = source[1:]
    if len(group) != len(source) or len(group) < 2:
        return None
    gutter = max(2, round(.23*h))
    left, right = prev+gutter, groups[group_index+1][0][0]-gutter
    if min(first-left, right-last) < 3 or right-left < 3*len(value):
        return None
    row = tile[top-1:base+1].astype(np.float32)
    left_paper = np.median(row[:, max(left, first-4):first-1], axis=1)
    right_paper = np.median(row[:, last+1:min(right, last+5)], axis=1)
    if np.max(np.abs(left_paper-right_paper)) > 50:
        return None

    # The bars identify the label's available space. Its letters use the
    # same measured face, source alignment and native mover as other print.
    bounds = (x+first, y+top, x+last, y+base)
    label = rect_from_displayed(page, uimg.upright_to_disp_rect(*bounds))
    run = _edit_printed_doc(doc, page.number+1, label, value, source_word=source,
                            use_ocr=False, measure_only=True)
    width = min(right-left, math.ceil(run["width"]))
    scale = min(1., width/max(1., run["width"]))
    pen = x+int(np.clip(round((first+last-width)/2), left, right-width))
    slots = []
    for g, advance in zip(run["plans"], run["advances"]):
        slots.append((round(pen+g.bearing-g.core_left), round(run["baseline"]+g.dy_top)))
        pen += advance*scale
    positions = _fit_retained_run(run["plans"], slots, x+left, x+right, "center", run["observation"])
    glyphs, retained = [], []
    word = pymupdf.Rect()
    for g,(px,py) in zip(run["plans"], positions):
        if g.alpha is None:
            continue
        if g.retained:
            retained.append((g,px,py))
        else:
            glyphs.append((g.char,g.alpha,px,py))
        word |= rect_from_displayed(page, uimg.upright_to_disp_rect(px,py,px+g.alpha.shape[1],py+g.alpha.shape[0]))
    area = label | word
    gate = _make_gate(doc, page, uimg, rect, bounds, rect | area, [], "center", value, glyphs,
                      retained=retained, metrics=run["metrics"])
    dirty = {}
    gate = _apply_transplant(doc, page, gate, uimg, dirty, images)
    for g,(px,py) in zip(run["plans"], positions):
        if g.retained or g.alpha is None:
            continue
        dest = uimg.upright[py:py+g.alpha.shape[0], px:px+g.alpha.shape[1]]
        paint = dest.astype(np.float32)
        _composite_glyph(paint,g,0,0,bilevel=False,cmyk=False,
                         dst_paper=left_paper.mean(axis=0),fallback_ink=g.ink_color)
        dest[:] = np.rint(paint).astype(np.uint8)
    _protect_transplant(doc, gate, uimg, dirty)
    dirty[image.xref] = (uimg.raw, False)
    log = provenance.log_entry(page=page.number+1, rect=area, mode="edit-printed")
    encoding = _reencode_dirty_images(doc, page, dirty, images, image, log, gate=gate, exact_target=True)
    deletes = [rect] if spans else []
    _sync_hidden_text_in_order(page, deletes, [(value, word)])
    overlay.write_raster_log(doc, [log])
    return dict(page=page.number+1, mode="edit-printed", route="scan_with_text_layer" if spans else "scan_image_only",
                scan_gate=_gate_hidden(gate, [(value, word)], deletes), status="ok", scale_x=float(scale),
                rect=list(rect), affected_rect=list(area | rect), ink_rect=list(word), encoding=encoding)


@_scan_operation
@_checked_repeated_run
def edit_printed_document(
    doc: pymupdf.Document, page: int, rect, new_text: str, *, align: str = "auto",
    ocr: bool = True, font_class: str | None = None, layer_rect=None, reflow: bool = False,
    enforce_room: bool | None = None, source_word: str | None = None,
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
    before = pg.get_displaylist()
    rotation = pg.rotation
    display = rect_to_displayed(pg, r)
    vertical = (
        (display.height >= 1.5 * display.width and len(new_text) >= 3)
        or (display.height > 3.0 * display.width and len(new_text) > 1)
    )
    if reflow and not vertical:
        if source_word:
            label = _fit_barcode_label(pg, r, source_word, new_text)
            if label is not None:
                from . import reflow as line_writer
                line_writer.verify_reflow(before, pg, label, new_text, refresh_images=True,
                                          allow_identity=_redraw_identity(new_text, source_word))
                return label
    vertical_upright_k = 0
    if vertical:
        # The OCR reader straightens tall crops counterclockwise. Work in that
        # same frame so a vertical barcode/column label gets a readable replacement.
        down = True
        has_rot_span = False
        for span in pg.get_texttrace():
            if not r.intersects(span["bbox"]):
                continue
            vector = pymupdf.Point(span["dir"]) * pg.rotation_matrix - pymupdf.Point(0, 0) * pg.rotation_matrix
            if abs(vector.y) > 2 * abs(vector.x):
                down = vector.y > 0
                has_rot_span = True
                break
        if not has_rot_span and any(_is_cjk(c) for c in new_text):
            vertical_upright_k = 1 if down else 3
        pg.set_rotation((rotation + (270 if down else 90)) % 360)
    try:
        if vertical:
            # The vertical slot uses the current fixed-column fitting limits.
            eff_enforce_v = bool(reflow) if enforce_room is None else bool(enforce_room)
            report = _edit_printed_doc(
                doc, page, r, new_text, align=align, use_ocr=ocr,
                font_class=font_class, layer_rect=layer_rect,
                expand_right=False,
                allow_push=False,
                enforce_room=eff_enforce_v,
                snap_to_ink=(vertical_upright_k == 0),
                vertical_upright_cjk=vertical_upright_k,
                is_vertical=True, source_word=source_word,
                restore_rotation=rotation,
            )
        else:
            # A horizontal run can grow toward the available margin on its baseline.
            eff_enforce = bool(reflow) if enforce_room is None else bool(enforce_room)
            report = _edit_printed_doc(
                doc, page, r, new_text, align=align, use_ocr=ocr,
                font_class=font_class, layer_rect=layer_rect,
                expand_right=True,
                allow_push=True,
                enforce_room=eff_enforce,
                allow_blank_wrap=True,
                source_word=source_word,
            )
    finally:
        if pg.rotation != rotation:
            pg.set_rotation(rotation)
    report.setdefault("scan_gate", ())
    if report.get("status") == "no_room":
        return report
    if report.get("affected_rect"):
        from . import reflow as _reflow
        _reflow.verify_reflow(before, doc[page - 1], report, new_text, refresh_images=True,
                              allow_identity=_redraw_identity(new_text, source_word))
    else:
        verify_edit(before, doc[page - 1], r, new_text, refresh_images=True,
                    allow_identity=_redraw_identity(new_text, source_word))
    return report


class _NotScannedSelection(ValueError):
    """The bounded editor spans a region requiring the line-layout writer."""


@_scan_operation
def type_blank_scan_document(
    doc: pymupdf.Document,
    page: int,
    rect,
    new_text: str,
    *,
    font_class: str | None = None,
    sample_rect=None,
    anchor_rect=None,
    sample_text: str | None = None,
    sample_peers: tuple | list = (),
    line_style: dict | None = None,
    wrap: bool = True,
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
        raise _NotScannedSelection(f"selected region is not a scanned image ({info.route})")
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
    r_disp = rect_to_displayed(pg, r)
    anchor_disp = rect_to_displayed(pg, pymupdf.Rect(anchor_rect or r))
    # Near the top/bottom page edge ui.type_blank clamps anchor_rect to pg.rect, shifting
    # its midpoint away from the true click y; recover the symmetrically centered click y from r_disp.
    clamped_y = (
        anchor_rect is not None
        and (anchor_disp.y0 <= pg.rect.y0 + 0.05 or anchor_disp.y1 >= pg.rect.y1 - 0.05)
    )
    click_y_disp = 0.5 * (r_disp.y0 + r_disp.y1) if clamped_y else 0.5 * (anchor_disp.y0 + anchor_disp.y1)
    click_pt = pymupdf.Point(anchor_disp.x0, click_y_disp)
    click_u = target_uimg.disp_to_upright(pymupdf.Rect(click_pt.x, click_pt.y, click_pt.x, click_pt.y))
    report = _type_blank_in_region(
        doc, pg, page, r, new_text,
        info=info, imgs=imgs, top_p=top_p, target_p=target_p,
        target_uimg=target_uimg, parent_xref=parent_xref,
        ux0=ux0, uy0=uy0, ux1=ux1, uy1=uy1, font_class=font_class,
        sample_rect=sample_rect, sample_text=sample_text, sample_peers=sample_peers, click_y=0.5 * (click_u[1] + click_u[3]),
        click_disp=click_pt, line_style=line_style, wrap=wrap,
    )
    report.setdefault("scan_gate", ())
    if report.get("status") != "no_room":
        from . import reflow as _reflow
        _reflow.verify_reflow(before, pg, report, new_text, refresh_images=True)
    return report


@scan_face.verified_writes
@scan_face.checked_edit()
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
            if not 1 <= page <= doc.page_count:
                raise ValueError("page number outside document")
            try:
                with writable_jpx(doc[page-1], rect):
                    report = edit_printed_document(
                        doc, page, rect, new_text, align=align, ocr=ocr, font_class=font_class, reflow=reflow,
                    )
            except ScanRefusal as exc:
                if exc.detail.get("reason") == "missing_stock_glyph" and exc.detail.get("codepoints"):
                    codes = ", ".join(exc.detail["codepoints"])
                    raise ValueError(f"No bundled font covers {codes}") from exc
                raise
            if report.get("status") == "no_room":
                return report
            warns = pdfsec.doc_warnings(doc)
            if warns:
                report["warnings"] = warns
            inputs = report["scan_gate"]
            _direct_gate(doc, report)
            scan_face.readback(inputs, report["scan_gate"])
            overlay.save_incremental(doc)
        os.replace(staged, dst)
    return report
