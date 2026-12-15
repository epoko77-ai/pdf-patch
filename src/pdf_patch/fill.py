"""Type values into detected fields.

- Born-digital pages: vector text in the form's font (or a same-class fallback), sized and
  baseline-aligned to the labels in the same row.
- Scanned pages: the text is rendered, degraded to match the scan (blur, ink tone, grain),
  composited into the page image, and the image is re-encoded in place with matched
  parameters; an invisible text copy keeps the value searchable.
"""

from __future__ import annotations

import io
import math
import os
import zlib
from dataclasses import dataclass, replace

import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFont

from . import fonts, inspector, overlay, provenance, pdfsec
from .fields import Field, detect_fields
from .geometry import (
    Placement,
    displayed_to_pixel_matrix,
    page_box,
    pixel_center_matrix,
    pixel_to_pixel_matrix,
    placements,
    rect_from_displayed,
    rect_to_displayed,
)

CHECK_VALUES = {"v", "x", "o", "1", "y", "yes", "true", "✓", "✔", "체크", "예"}


def is_scanned(page: pymupdf.Page, rect=None) -> bool:
    """Choose the fill medium. A page image can also be a native design's backdrop."""
    pr = page_box(page)
    area = abs(pr)
    if area <= 0:
        return False
    rects = [pymupdf.Rect(i["bbox"]) & pr for i in page.get_image_info()]
    rects = [r for r in rects if not r.is_empty]
    if not rects:
        return False
    if sum(abs(r) for r in rects) < 0.85 * area:
        return False
    spans = inspector.text_spans(page)
    if any(s.visibility == "visible" and s.text.strip() for s in spans):
        if rect is not None and inspector.classify_region(page.parent, page, rect, spans=spans).route == inspector.NATIVE_TEXT:
            return False
        if all(s.visibility == "visible" for s in spans if s.text.strip()):
            return False
    if len(rects) == 1:
        return True
    # Union coverage on a 100x100 grid so stacked small images aren't mistaken for a full-page scan.
    n = 100
    grid = np.zeros((n, n), bool)
    w, h = pr.width or 1.0, pr.height or 1.0
    for r in rects:
        x0, x1 = int(r.x0 / w * n), int(math.ceil(r.x1 / w * n))
        y0, y1 = int(r.y0 / h * n), int(math.ceil(r.y1 / h * n))
        grid[y0:y1, x0:x1] = True
    return float(grid.mean()) >= 0.85


def _norm(s: str) -> str:
    """'성명(법인명)(*)' -> '성명'; drops blanks, '*', ':' and parenthesised notes."""
    import re

    s = re.sub(r"[\(（][^\)）]*[\)）]", "", s or "")
    return re.sub(r"[\s*:※·]", "", s)


def _aliases(x: Field) -> set[str]:
    import re

    out = {x.label, x.context, f"{x.context}.{x.label}", f"{x.context}{x.label}", _norm(x.label), _norm(x.context)}
    out |= set(re.findall(r"[\(（]([^\)）*]+)[\)）]", x.label or ""))  # '법인명' from '성명(법인명)'
    return {a.replace(" ", "") for a in out if a}


def match_values(fields: list[Field], values: dict[str, str]) -> list[tuple[Field, str]]:
    by_id = {f.id: f for f in fields}
    used: set[str] = set()
    out = []
    for key, val in values.items():
        f = by_id.get(key)
        if f is None:
            k = key.replace(" ", "")
            cands = [x for x in fields if x.id not in used and (k in _aliases(x) or _norm(k) in _aliases(x))]
            f = cands[0] if cands else None
        if f is None:
            raise KeyError(f"no field for {key!r}")
        used.add(f.id)
        out.append((f, str(val)))
    return out


# ------------------------------------------------------------------ layout
def layout(f: Field, text: str, font: pymupdf.Font, *, page: pymupdf.Page | None = None) -> tuple[float, pymupdf.Point]:
    """Return size and displayed baseline origin. Raster callers already supply a displayed field."""
    return _layout(f, font.text_length(text, fontsize=1), page)


def _layout(f: Field, width_em: float, page: pymupdf.Page | None) -> tuple[float, pymupdf.Point]:
    r = rect_to_displayed(page, f.rect) if page is not None else pymupdf.Rect(f.rect)
    st = f.style
    size = float(st.get("size_pt") or 10.0)
    if f.kind in ("cell", "underline") and r.height > 4:  # gaps are only as tall as the text
        size = min(size, r.height * 0.85)
    pad = 3.0 if f.kind == "cell" else 1.5
    width = width_em * size
    avail = r.width - 2 * pad
    if width > avail and width > 0:
        size = max(size * avail / width, size * 0.6)
        width = width_em * size
    by = st.get("baseline_y")
    if "baseline_offset" in st:
        by = r.y0 + st["baseline_offset"]
    elif by is not None and page is not None and page.rotation:
        # Older recipes have only an unrotated y, insufficient for a vertical baseline.
        by = (pymupdf.Point(0, by) * page.rotation_matrix).y if page.rotation == 180 else None
    if by is None or not (r.y0 + 0.4 * size <= by <= r.y1 + 1):
        by = r.y0 + (r.height + 0.72 * size) / 2  # vertically centred cap height
    if st.get("size_delta"):
        size = max(1.0, size + st["size_delta"])
        width = width_em * size
    align = st.get("align", "center" if f.kind == "gap" else "left")
    if align == "center":
        x = r.x0 + (r.width - width) / 2
    elif align == "right":
        x = r.x1 - pad - width
    else:
        x = r.x0 + pad + (2.0 if f.kind == "cell" else 0.0)
    return size, pymupdf.Point(x + st.get("dx", 0), by + st.get("dy", 0))


def _color(st: dict) -> tuple[float, float, float]:
    c = st.get("color")
    if isinstance(c, int) and c:
        return ((c >> 16 & 255) / 255, (c >> 8 & 255) / 255, (c & 255) / 255)
    return (0.0, 0.0, 0.0)


# ------------------------------------------------------------------ native
@dataclass
class _Line:
    runs: list[fonts.FontRun]
    faces: dict[str, pymupdf.Font]

    @property
    def width(self) -> float:
        return sum(run.width for run in self.runs)

    def write(self, page: pymupdf.Page, displayed: pymupdf.Point, size: float, *, color=None,
              hidden: bool = False) -> None:
        x, y = displayed
        for run in self.runs:
            origin = pymupdf.Point(x, y) * page.derotation_matrix
            overlay.write_upright_text(page, origin, run.text, self.faces[run.path], size * run.scale,
                                       color=color, render_mode=3 if hidden else 0)
            x += size * run.width


def _line(f: Field, text: str, font_file: str | fonts.FontChain | _Line) -> _Line:
    if isinstance(font_file, _Line):
        return font_file
    if isinstance(font_file, (str, os.PathLike)):
        font_file = os.fspath(font_file)
        try:
            fallback = fonts.resolve("", f.style.get("font_class", "serif")).paths
        except FileNotFoundError:
            fallback = ()
        font_file = fonts.FontChain(tuple(dict.fromkeys((font_file, *fallback))), False)
    runs = font_file.runs(text)
    chars: dict[str, set[str]] = {}
    for run in runs:
        chars.setdefault(run.path, set()).update(run.text)
    return _Line(runs, {path: fonts.subset_font(path, "".join(cs)) for path, cs in chars.items()})


def write_vector(page: pymupdf.Page, f: Field, text: str, font_file: str | fonts.FontChain | _Line) -> dict:
    crop = page.cropbox
    if f.kind == "checkbox":
        if text.strip().lower() not in CHECK_VALUES:
            return {"skipped": "unchecked"}
        r = rect_to_displayed(page, f.rect)
        dx, dy = f.style.get("dx", 0), f.style.get("dy", 0)
        r += (dx, dy, dx, dy)
        if f.style.get("box") == "bracket":  # "[ ]": mark only between the brackets
            r = r + (0.3 * r.width, 0.1 * r.height, -0.25 * r.width, -0.1 * r.height)
        pts = [(r.x0 + 0.2 * r.width, r.y0 + 0.5 * r.height), (r.x0 + 0.42 * r.width, r.y1 - 0.18 * r.height),
               (r.x1 - 0.12 * r.width, r.y0 + 0.12 * r.height)]
        # Shape uses page.transformation_matrix, which omits the crop offset on rotated pages.
        if page.rotation:
            to_pdf = pymupdf.Matrix(1, 0, 0, -1, crop.x0, page.mediabox.y1 - crop.y0)
            to_shape = page.derotation_matrix * to_pdf * page.transformation_matrix
            pts = [pymupdf.Point(pt) * to_shape for pt in pts]
        page.draw_polyline(pts, color=(0, 0, 0), width=max(0.8, r.height * 0.12))
        return {"mode": "vector-check"}
    line = _line(f, text, font_file)
    size, displayed = _layout(f, line.width, page)
    origin = displayed * page.derotation_matrix
    line.write(page, displayed, size, color=_color(f.style))
    return {"mode": "vector", "size": round(size, 2), "origin": [round(origin.x, 2), round(origin.y, 2)]}


# ------------------------------------------------------------------ scanned
def _text_coverage(line: _Line, size_px: float, w: int, h: int, origin_px: tuple[float, float]) -> np.ndarray:
    im = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(im)
    x, y = origin_px
    for run in line.runs:
        face = ImageFont.truetype(io.BytesIO(line.faces[run.path].buffer), max(1, round(size_px * run.scale)))
        draw.text((x, y), run.text, font=face, fill=255, anchor="ls")
        x += size_px * run.width
    return np.asarray(im, np.float32) / 255.0


def _stroke_width(depth: np.ndarray, peak: float) -> float:
    """Mean stroke width at half contrast, in scan pixels (including fractional edges)."""
    import cv2

    enlarged = cv2.resize(depth, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
    mask = np.pad((enlarged > peak / 2).astype(np.uint8), 1)
    if not mask.any():
        return 0.0
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    # Across a stroke the mean distance to its edges is a quarter of its width.
    # Subtract half an enlarged pixel from centre-to-centre distances first.
    return max(0.5, 2 * float(distance[mask != 0].mean()) - 1)


def _label_profile(gray: np.ndarray, em: float, from_left: bool) -> tuple[float, float] | None:
    """Measure the nearest group of printed components, excluding rules and speckles."""
    import cv2

    paper = float(np.percentile(gray, 80))
    otsu, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mark = (gray <= min(otsu, paper - 20)).astype(np.uint8)
    _, ids, stats, _ = cv2.connectedComponentsWithStats(mark)
    boxes = []
    for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
        gap = x if from_left else gray.shape[1] - (x + w)
        clipped = y == 0 or y + h == gray.shape[0]
        # Skewed fax rules can break into little islands along the cell edge.
        divider = gap < 0.15 * em and w < 0.18 * em
        if (clipped or divider or area < max(3, 0.003 * em**2)
                or max(w, h) > 1.65 * em or h > 8 * w or w > 12 * h):
            continue
        boxes.append((gap, y + h / 2, w, i))
    if not boxes:
        return None
    boxes.sort()
    _, cy, _, _ = boxes[0]
    selected = []
    end = boxes[0][0]
    for gap, center, width, i in boxes:
        if gap > end + 1.2 * em:
            break
        if abs(center - cy) <= 0.85 * em:
            selected.append(i)
            end = max(end, gap + width)
    glyphs = np.isin(ids, selected).astype(np.uint8)
    x, y, w, h = cv2.boundingRect(glyphs)
    if h < 0.35 * em or glyphs.sum() < max(8, em * 0.6):
        return None
    # Keep the antialiased shoulders of accepted components for the width estimate.
    glyphs = cv2.dilate(glyphs, np.ones((3, 3), np.uint8))[y:y + h, x:x + w]
    depth = (paper - gray[y:y + h, x:x + w].astype(np.float32)) * glyphs
    peak = float(np.percentile(depth, 98))
    if peak < 25:
        return None
    return paper - peak, _stroke_width(depth, peak)


def _row_ink(page: pymupdf.Page, f: Field, sx: float, sy: float, *, cmyk: bool) -> tuple[float, float] | None:
    """Read the original printed row at image resolution, before any cached fills."""
    r = rect_to_displayed(page, f.rect)
    em = min(36.0, max(4.0, float(f.style.get("size_pt") or 10)))
    # Bound the sample on unusually large fields and high-resolution images.
    top = r.y0 - 0.2 * em
    bottom = min(r.y1 + 0.2 * em, top + 4 * em)
    reach = max(84.0, 8 * em)
    factor = min(1.0, 8 / max(sx, sy))
    matrix = pymupdf.Matrix(sx * factor, sy * factor)
    for x0, x1, from_left in ((r.x0 - reach, r.x0, False), (r.x1, r.x1 + reach, True)):
        clip = pymupdf.Rect(x0, top, x1, bottom) & page.rect
        if clip.is_empty:
            continue
        pix = page.get_pixmap(matrix=matrix, clip=clip, annots=False,
                              colorspace=pymupdf.csCMYK if cmyk else pymupdf.csGRAY)
        if pix.width < 3 or pix.height < 3:
            continue
        samples = np.frombuffer(pix.samples_mv, np.uint8).reshape(pix.height, pix.width, pix.n)
        # The CMYK compositor writes only black. Measure that same separation.
        gray = 255 - samples[..., 3] if cmyk else samples[..., 0]
        profile = _label_profile(gray, em * math.sqrt(sx * sy) * factor, from_left)
        if profile is not None:
            dark, width = profile
            return dark, width / factor
    return None


def _match_ink(a: np.ndarray, paper: float, target: tuple[float, float], bilevel: bool) -> float:
    """Fit fractional stroke spread and the core ink level on the rendered glyphs."""
    import cv2

    dark, width = target
    x, y, w, h = cv2.boundingRect((a > 0.05).astype(np.uint8))
    if not w or not h:
        return dark
    patch = a[max(0, y - 2):y + h + 2, max(0, x - 2):x + w + 2]

    def measure(alpha: np.ndarray) -> tuple[float, float]:
        coverage = (alpha >= 0.5).astype(np.float32) if bilevel else alpha
        peak = float(np.percentile(coverage, 98))
        if peak < 0.05 and coverage.any():  # widely spaced or very sparse text
            peak = float(np.percentile(coverage[coverage > 0], 90))
        return peak, _stroke_width(coverage, peak)

    peak, current = measure(patch)
    if abs(current - width) > 0.08 * width:
        spread = current < width
        morph = cv2.dilate if spread else cv2.erode
        limit = morph(patch, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        best, error = patch, abs(current - width)
        # Search fractional pixels: after fax thresholding, a quarter-pixel
        # step can change a thin stroke from one black column to three.
        low, high = 0.0, 1.0 if spread else 0.65
        strength = high
        for _ in range(7):
            candidate = cv2.addWeighted(patch, 1 - strength, limit, strength, 0)
            candidate_peak, candidate_width = measure(candidate)
            if candidate_peak > 0 and abs(candidate_width - width) < error:
                best, error, peak = candidate, abs(candidate_width - width), candidate_peak
            if (candidate_width < width) == spread:
                low = strength
            else:
                high = strength
            if high == low or error < 0.025 * width:
                break
            strength = (low + high) / 2
        patch[:] = best
    # Solve paper * (1 - alpha) + ink * alpha = target at the measured core.
    contrast = max(0.0, paper - dark) / max(peak, 0.05)
    if not bilevel and contrast > paper > 0:
        np.minimum(patch * (contrast / paper), 1, out=patch)
    return max(0.0, paper - contrast)


def _ensure_cached(
    doc: pymupdf.Document,
    cache: dict,
    xref: int,
    placement: Placement | None,
    *,
    is_mask: bool = False,
) -> dict:
    if xref not in cache:
        _, bpc = doc.xref_get_key(xref, "BitsPerComponent")
        _, imask = doc.xref_get_key(xref, "ImageMask")
        pixels = overlay.decode_pixels(doc, xref)
        cache[xref] = {
            "pixels": pixels,
            "placement": placement,
            "bilevel": bpc == "1" or imask == "true",
            "is_mask": is_mask,
        }
    return cache[xref]


def _check_coverage(w: int, h: int) -> np.ndarray:
    import cv2

    w3, h3 = max(3, w * 3), max(3, h * 3)
    cov = np.zeros((h3, w3), np.float32)
    pts = np.array([(0.2 * w3, 0.5 * h3), (0.42 * w3, 0.82 * h3), (0.88 * w3, 0.12 * h3)], np.int32)
    cv2.polylines(cov, [pts], False, 1.0, thickness=max(2, int(0.12 * h3)), lineType=cv2.LINE_AA)
    return cv2.resize(cov, (w, h), interpolation=cv2.INTER_AREA)


def _mrc_mask_info(doc: pymupdf.Document, xref: int) -> tuple[str | None, int | None]:
    """If image `xref` is an MRC mask or carries an image SMask/Mask, return `(kind, mask_xref)`."""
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


def write_raster(doc: pymupdf.Document, page: pymupdf.Page, f: Field, text: str,
                 font_file: str | fonts.FontChain | _Line, cache: dict, erase: bool = False, *, page_images: list[Placement] | None = None,
                 hidden_font: pymupdf.Font | None = None) -> dict:
    r = pymupdf.Rect(f.rect)
    if page_images is None:
        page_images = placements(page)
    imgs = [p for p in page_images if p.bbox.intersects(r) and p.xref]
    if not imgs:
        return write_vector(page, f, text, font_file) | {"note": "no image under field"}
    p = imgs[-1]

    mask_kind, mask_xref = _mrc_mask_info(doc, p.xref)
    if mask_kind is not None and mask_xref is not None:
        m_entry = _ensure_cached(doc, cache, mask_xref, None, is_mask=(mask_kind in ("smask", "mask")))
        mh, mw = m_entry["pixels"].shape[:2]
        target_p = Placement(xref=mask_xref, width=mw, height=mh, matrix=p.matrix, bbox=p.bbox, seq=p.seq)
        m_entry["placement"] = target_p
        target_xref = mask_xref
        parent_xref = p.xref if mask_kind in ("smask", "mask") else None
        inverted_mask = mask_kind == "smask"
        bgs = [q for q in imgs[:-1] if q.xref not in (target_xref, parent_xref)]
    else:
        _ensure_cached(doc, cache, p.xref, p, is_mask=False)
        target_p = p
        target_xref = p.xref
        parent_xref = None
        inverted_mask = False
        bgs = []

    m_d2i = displayed_to_pixel_matrix(page, target_p)
    if abs(m_d2i.a * m_d2i.d - m_d2i.b * m_d2i.c) < 1e-12:
        return write_vector(page, f, text, font_file) | {"note": "degenerate image transform: vector fallback"}

    full = cache[target_xref]["pixels"]
    pr = overlay.inward_pixels(target_p, r)
    if pr.is_empty():
        return {"skipped": "field outside image"}

    cache[target_xref].setdefault("patches", []).append(pr)
    if erase:  # correct an existing entry / remove guide text: clear ink, keep rules and paper grain
        from .erase import erase_patch

        seed = zlib.crc32(f.id.encode())
        quad_mask = overlay.inward_mask(target_p, r, pr)
        sub = full[pr.y0:pr.y1, pr.x0:pr.x1]
        erased = erase_patch(full, (pr.x0, pr.y0, pr.x1, pr.y1), seed=seed, inverted=inverted_mask)
        if bgs:
            if inverted_mask:
                cleared = (sub[..., 0] >= 128) & (erased[..., 0] < 128)
            else:
                cleared = (sub[..., 0] < 128) & (erased[..., 0] >= 128)
            if quad_mask is not None:
                cleared &= quad_mask
        np.copyto(sub, erased, where=True if quad_mask is None else quad_mask[..., None])
        cache[target_xref]["dirty"] = True

        if mask_kind is not None and bgs:
            import cv2

            for bg in bgs:
                bpr = overlay.inward_pixels(bg, r)
                if bpr.is_empty():
                    continue
                bg_entry = _ensure_cached(doc, cache, bg.xref, bg, is_mask=False)
                bg_full = bg_entry["pixels"]
                bg_orig_sub = bg_full[bpr.y0:bpr.y1, bpr.x0:bpr.x1]
                bg_er_sub = erase_patch(bg_full, (bpr.x0, bpr.y0, bpr.x1, bpr.y1), seed=seed)
                want = (bg_er_sub != bg_orig_sub).any(axis=2)
                if not want.any():
                    continue
                bg_quad = overlay.inward_mask(bg, r, bpr)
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
                    bg_entry.setdefault("patches", []).append(bpr)
                    bg_entry["dirty"] = True

        overlay.swap_hidden_text(page, r, "")  # the old value must not stay searchable either
        if not text.strip():
            return {"mode": "erase"}

    sx = math.hypot(m_d2i.a, m_d2i.b)
    sy = math.hypot(m_d2i.c, m_d2i.d)
    upright = (
        page.rotation == 0
        and abs(m_d2i.b) < 1e-9
        and abs(m_d2i.c) < 1e-9
        and m_d2i.a > 0
        and m_d2i.d > 0
        and math.isclose(sx, sy, rel_tol=0.001)
    )

    r_disp = rect_to_displayed(page, r)
    dx, dy = f.style.get("dx", 0), f.style.get("dy", 0)
    if f.kind == "checkbox":
        if text.strip().lower() not in CHECK_VALUES:
            return {"skipped": "unchecked"}
        size, origin_disp = 0.0, r_disp.bl + (dx, dy)
    else:
        line = _line(f, text, font_file)
        size, origin_disp = _layout(f, line.width, page)
    origin = origin_disp * page.derotation_matrix
    # Move the ink buffer as well as its baseline. Erasure above stays in the original cell.
    if dx or dy or f.style.get("size_delta") or f.style.get("align"):
        r_disp += (dx, dy, dx, dy)
        r_disp &= page.rect
        if r_disp.is_empty:
            return {"skipped": "field outside page"}
        r = rect_from_displayed(page, r_disp)
        pr = overlay.inward_pixels(target_p, r)
        if pr.is_empty():
            return {"skipped": "field outside image"}
        cache[target_xref]["patches"].append(pr)

    if upright:
        if f.kind == "checkbox":
            a = _check_coverage(pr.width, pr.height)
        else:
            ox = (origin.x - target_p.matrix.e) * sx - pr.x0
            oy = (origin.y - target_p.matrix.f) * sy - pr.y0
            a = _text_coverage(line, size * sy, pr.width, pr.height, (ox, oy))
    else:
        import cv2

        s_buf = max(sx, sy)
        rw = max(1, int(math.ceil(r_disp.width * s_buf)))
        rh = max(1, int(math.ceil(r_disp.height * s_buf)))
        if f.kind == "checkbox":
            a_disp = _check_coverage(rw, rh)
        else:
            ox = (origin_disp.x - r_disp.x0) * s_buf
            oy = (origin_disp.y - r_disp.y0) * s_buf
            a_disp = _text_coverage(line, size * s_buf, rw, rh, (ox, oy))
        m_cont = (
            pymupdf.Matrix(1.0 / s_buf, 0, 0, 1.0 / s_buf, r_disp.x0, r_disp.y0)
            * m_d2i
            * pymupdf.Matrix(1, 0, 0, 1, -pr.x0, -pr.y0)
        )
        mc = pixel_center_matrix(m_cont)
        m23 = np.array([[mc.a, mc.c, mc.e], [mc.b, mc.d, mc.f]], dtype=np.float64)
        a = cv2.warpAffine(
            a_disp, m23, (pr.width, pr.height),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0,
        )
        a = np.clip(a, 0.0, 1.0)

    region = full[pr.y0:pr.y1, pr.x0:pr.x1]
    ink = float(f.style.get("ink_gray", 35))
    bits = cache[target_xref]["bilevel"]
    rng = np.random.default_rng(zlib.crc32(f"{f.id}|{text}".encode()))  # deterministic output
    n_ch = full.shape[2]
    foreground_hit = a >= 0.3 if parent_xref is not None else None
    if mask_kind is None and not bits:
        import cv2

        sigma = 0.45 * math.sqrt(sx * sy) / (300 / 72)
        a = cv2.GaussianBlur(a, (0, 0), sigma) if sigma > 0.2 else a
    if mask_kind is None and f.kind != "checkbox" and "ink_darkness" not in f.style:
        target = _row_ink(page, f, sx, sy, cmyk=n_ch == 4)
        if target is not None:
            sample = region[::4, ::4]
            paper = float(np.median(255 - sample[..., 3] if n_ch == 4 else sample))
            ink = _match_ink(a, paper, target, bits)
    if "ink_darkness" in f.style:
        density = f.style["ink_darkness"] / 100
        ink = 255 * (1 - density)
        if density == 0:
            a.fill(0)
            foreground_hit = None
        elif bits or mask_kind in ("mask", "imagemask"):
            # Binary masks express lighter ink through the fraction of black dots.
            a = a * (rng.random(a.shape) < density)
        elif inverted_mask:
            a = a * density
    quad = overlay.inward_mask(target_p, r, pr)
    if quad is not None:
        a *= quad
        if foreground_hit is not None:
            foreground_hit &= quad
    if mask_kind is not None:
        if inverted_mask and not bits:
            region[...] = region + (255 - region) * a[..., None]
        else:
            region[a >= 0.5] = 255 if inverted_mask else 0
        # Ensure foreground image carrying SMask/Mask is dark enough under newly written glyphs.
        if parent_xref is not None and foreground_hit is not None and foreground_hit.any():
            fg_entry = _ensure_cached(doc, cache, parent_xref, p, is_mask=False)
            fg_full = fg_entry["pixels"]
            fpr = overlay.inward_pixels(p, r)
            if not fpr.is_empty():
                if target_p.width == p.width and target_p.height == p.height and fpr == pr:
                    fg_hit = foreground_hit
                else:
                    import cv2

                    m_m2f = (
                        pymupdf.Matrix(1, 0, 0, 1, pr.x0, pr.y0)
                        * pixel_to_pixel_matrix(target_p, p)
                        * pymupdf.Matrix(1, 0, 0, 1, -fpr.x0, -fpr.y0)
                    )
                    mc_f = pixel_center_matrix(m_m2f)
                    m23_f = np.array([[mc_f.a, mc_f.c, mc_f.e], [mc_f.b, mc_f.d, mc_f.f]], dtype=np.float64)
                    fg_hit = cv2.warpAffine(
                        foreground_hit.astype(np.uint8) * 255, m23_f, (fpr.width, fpr.height),
                        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
                    ) > 0
                fg_sub = fg_full[fpr.y0:fpr.y1, fpr.x0:fpr.x1]
                if fg_hit.any():
                    fg_n = fg_sub.shape[2]
                    luma = (255.0 - fg_sub[..., 3]) if fg_n == 4 else fg_sub.mean(axis=2)
                    if float(np.percentile(luma[fg_hit], 75)) > 155.0:
                        import cv2

                        fg_hit_dil = cv2.dilate(fg_hit.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                        fg_ink = 0 if "ink_darkness" in f.style else ink
                        if fg_n == 4:
                            ink_col = np.array([0, 0, 0, int(round(255.0 - fg_ink))], np.uint8)
                        else:
                            ink_col = np.full(fg_n, int(round(fg_ink)), np.uint8)
                        fg_quad = overlay.inward_mask(p, r, fpr)
                        if fg_quad is not None:
                            fg_hit_dil &= fg_quad
                        fg_sub[fg_hit_dil] = ink_col
                        fg_entry.setdefault("patches", []).append(fpr)
                        fg_entry["dirty"] = True
    elif bits:
        region[a >= 0.5] = 0
    elif n_ch == 4:
        target_k = np.clip((255.0 - ink) + rng.normal(0, 3.0, a.shape), 0.0, 255.0)
        lerp_k = region[..., 3] * (1 - a) + target_k * a
        region[..., 3] = np.maximum(region[..., 3], lerp_k).clip(0, 255)
    else:
        target = ink + rng.normal(0, 3.0, a.shape)
        # Composite one channel at a time, keeping the original double-precision
        # noise sequence and rounding while avoiding two floating-point colour images.
        paper_weight = 1 - a
        ink_term = target * a
        for plane in region.transpose(2, 0, 1):
            blended = plane * paper_weight + ink_term
            np.minimum(plane, blended, out=blended)
            plane[...] = blended.clip(0, 255)
    cache[target_xref]["dirty"] = True
    if f.kind != "checkbox" and text.strip():
        if text.isascii() or (hidden_font is not None and all(hidden_font.has_glyph(ord(c)) for c in text)):
            x, y = origin_disp
            text_rect = rect_from_displayed(page, pymupdf.Rect(x, y - .8 * size, x + line.width * size, y + .15 * size))
            overlay.insert_hidden_text(page, text_rect, text, font=None if text.isascii() else hidden_font)
        else:
            line.write(page, origin_disp, size, hidden=True)
    return {"mode": "raster", "size": round(size, 2), "origin": [round(origin.x, 2), round(origin.y, 2)], "ink": ink}


# ------------------------------------------------------------------ driver
def fill(src: str, dst: str, values: dict[str, str], fields: list[Field] | None = None,
         erase: set[str] | None = None, *, ocr: bool = False,
         overrides: dict[str, dict] | None = None) -> list[dict]:
    """Fill `values` ({label or field id: text}); keys in `erase` are cleared first
    (scanned pages: own entries / guide text are erased, rules and paper grain kept).
    An empty value with erase = erase only. Per-field overrides use displayed points for
    size_delta, dx and dy, plus align, font_class and ink_darkness (0–100 percent)."""
    # Field values use the bundled and installed faces only, as in 0.5.1 (see fill_document).
    with fonts.fonts_as_of(0.):
        with pymupdf.open(src) as original:
            entries, erase_ids = _prepare_entries(original, values, fields, erase, ocr, overrides)
        with overlay.open_copy(src, dst, operation=pdfsec.OP_FILL) as doc:
            report, log = _paint_entries(doc, entries, erase_ids)
            overlay.write_raster_log(doc, log)
            overlay.save_incremental(doc)
    return report


def fill_document(doc: pymupdf.Document, values: dict[str, str], fields: list[Field] | None = None,
                  erase: set[str] | None = None, *, ocr: bool = False,
                  overrides: dict[str, dict] | None = None) -> tuple[list[dict], list[dict]]:
    """Paint ordered entries and return their report and pending provenance entries."""
    # Field values use the bundled and installed faces only, never one fetched or supplied
    # for a text edit, as in 0.5.1 (the applicant view draws them the same way).
    with fonts.fonts_as_of(0.):
        entries, erase_ids = _prepare_entries(doc, values, fields, erase, ocr, overrides)
        return _paint_entries(doc, entries, erase_ids)


@dataclass
class _Entry:
    field: Field
    text: str
    chain: fonts.FontChain
    runs: list[fonts.FontRun]


def _prepare_entries(doc: pymupdf.Document, values: dict[str, str], fields: list[Field] | None,
                     erase: set[str] | None, ocr: bool, overrides: dict[str, dict] | None) -> tuple[list[_Entry], set[str]]:
    if fields is None:
        fields = [f for pno in range(doc.page_count) for f in detect_fields(doc, pno, ocr=ocr)]
    values = dict(values)
    for k in erase or ():
        values.setdefault(k, "")
    pairs = match_values(fields, values)
    erase = set(erase or ())
    erase_ids = {f.id for (f, _), k in zip(pairs, values) if k in erase or f.id in erase}
    entries = []
    for f, text in pairs:
        adjust = (overrides or {}).get(f.id, {})
        if adjust:
            st = f.style | adjust
            if st.get("font_class") != f.style.get("font_class"):
                st["font_name"] = ""
            f = replace(f, style=st)
        chain = fonts.resolve(f.style.get("font_name", ""), f.style.get("font_class", "serif"))
        runs = [] if f.kind == "checkbox" else chain.runs(text)
        entries.append(_Entry(f, text, chain, runs))
    return entries, erase_ids


def _paint_entries(doc: pymupdf.Document, entries: list[_Entry], erase_ids: set[str]) -> tuple[list[dict], list[dict]]:
    report, log = [], []
    caches: dict[int, dict] = {}
    page_images: dict[int, list[Placement]] = {}
    # Embed each face once per page with exactly the characters assigned to it.
    glyphs: dict[int, dict[str, set[str]]] = {}
    page_faces: dict[int, dict[str, pymupdf.Font]] = {}
    for entry in entries:
        needed = glyphs.setdefault(entry.field.page, {})
        for run in entry.runs:
            needed.setdefault(run.path, set()).update(run.text)
    last_on_page = {entry.field.page: i for i, entry in enumerate(entries)}
    for i, entry in enumerate(entries):
        f, text = entry.field, entry.text
        page, st = doc[f.page - 1], f.style
        if f.page not in page_faces:
            page_faces[f.page] = {path: fonts.subset_font(path, "".join(cs)) for path, cs in glyphs.pop(f.page).items()}
        line = _Line(entry.runs, page_faces[f.page])
        if is_scanned(page, f.rect):
            if f.page not in page_images:
                page_images[f.page] = placements(page)
            res = write_raster(doc, page, f, text, line, caches.setdefault(f.page, {}),
                               erase=f.id in erase_ids, page_images=page_images[f.page])
        elif not text.strip():
            res = {"skipped": "erase on born-digital pages: use `pdf-patch edit`"}
        else:
            res = write_vector(page, f, text, line)
        report.append({"field": f.id, "label": f.label, "kind": f.kind, "font": os.path.basename(entry.chain.primary),
                       "font_exact": entry.chain.exact, **res})
        log.append(provenance.log_entry(page=f.page, rect=f.rect, mode="erase+fill" if f.id in erase_ids else "fill"))
        selections = [pymupdf.Rect(f.rect)]
        if st.get("dx") or st.get("dy"):
            dx, dy = st.get("dx", 0), st.get("dy", 0)
            selections.append(rect_from_displayed(page, rect_to_displayed(page, f.rect) + (dx, dy, dx, dy)))
        log[-1]["selections"] = selections
        if i != last_on_page[f.page]:
            continue
        del page_faces[f.page]
        if f.page in caches:
            cache = caches.pop(f.page)
            del page_images[f.page]
            # Clone shared parents before re-pointing their masks. Drop each
            # decoded image as soon as its last edit has been encoded.
            for xref in sorted(cache, key=lambda x: cache[x]["is_mask"]):
                entry = cache.pop(xref)
                if entry.get("dirty"):
                    dest, _ = overlay.reencode_for_page(doc, page, xref, entry["pixels"], patches=entry["patches"])
                    overlay.log_image_changes(doc, dest, entry["placement"], [e for e in log if e["page"] == f.page])
                del entry
    return report, log
