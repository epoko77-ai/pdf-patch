"""Type values into detected fields.

- Born-digital pages: vector text in the form's font (or a same-class fallback), sized and
  baseline-aligned to the labels in the same row.
- Scanned pages: the text is rendered, degraded to match the scan (blur, ink tone, grain),
  composited into the page image, and the image is re-encoded in place with matched
  parameters; an invisible text copy keeps the value searchable.
"""

from __future__ import annotations

import math
import os
import zlib
from dataclasses import replace

import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFont

from . import fonts, overlay, provenance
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


def is_scanned(page: pymupdf.Page) -> bool:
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
    r = rect_to_displayed(page, f.rect) if page is not None else pymupdf.Rect(f.rect)
    st = f.style
    size = float(st.get("size_pt") or 10.0)
    if f.kind in ("cell", "underline") and r.height > 4:  # gaps are only as tall as the text
        size = min(size, r.height * 0.85)
    pad = 3.0 if f.kind == "cell" else 1.5
    width = font.text_length(text, fontsize=size)
    avail = r.width - 2 * pad
    if width > avail and width > 0:
        size = max(size * avail / width, size * 0.6)
        width = font.text_length(text, fontsize=size)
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
        width = font.text_length(text, fontsize=size)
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
def write_vector(page: pymupdf.Page, f: Field, text: str, font_file: str) -> dict:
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
    font = fonts.subset_font(font_file, text)
    size, displayed = layout(f, text, font, page=page)
    origin = displayed * page.derotation_matrix
    overlay.write_upright_text(page, origin, text, font, size, color=_color(f.style))
    return {"mode": "vector", "size": round(size, 2), "origin": [round(origin.x, 2), round(origin.y, 2)]}


# ------------------------------------------------------------------ scanned
def _text_coverage(text: str, font_file: str, size_px: float, w: int, h: int, origin_px: tuple[float, float]) -> np.ndarray:
    im = Image.new("L", (w, h), 0)
    ImageDraw.Draw(im).text(origin_px, text, font=ImageFont.truetype(font_file, max(1, round(size_px))), fill=255, anchor="ls")
    return np.asarray(im, np.float32) / 255.0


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


def _quad_mask_in_pr(p: Placement, r: pymupdf.Rect, pr) -> np.ndarray | None:
    """Boolean mask of `r`'s transformed quad inside `pr` for non-axis-aligned placements."""
    if p.axis_aligned:
        return None
    import cv2

    pts = [
        (p.page_to_pixel(pt)[0] - pr.x0, p.page_to_pixel(pt)[1] - pr.y0)
        for pt in (r.tl, r.tr, r.br, r.bl)
    ]
    mask = np.zeros((pr.height, pr.width), np.uint8)
    cv2.fillPoly(mask, [np.rint(pts).astype(np.int32)], 1)
    return mask.astype(bool)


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


def write_raster(doc: pymupdf.Document, page: pymupdf.Page, f: Field, text: str, font_file: str, cache: dict,
                 erase: bool = False, *, page_images: list[Placement] | None = None,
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
    pr = target_p.pixel_rect_for(r)
    if pr.is_empty():
        return {"skipped": "field outside image"}

    if erase:  # correct an existing entry / remove guide text: clear ink, keep rules and paper grain
        from .erase import erase_patch

        seed = zlib.crc32(f.id.encode())
        quad_mask = _quad_mask_in_pr(target_p, r, pr)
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
                bpr = bg.pixel_rect_for(r)
                if bpr.is_empty():
                    continue
                bg_entry = _ensure_cached(doc, cache, bg.xref, bg, is_mask=False)
                bg_full = bg_entry["pixels"]
                bg_orig_sub = bg_full[bpr.y0:bpr.y1, bpr.x0:bpr.x1]
                bg_er_sub = erase_patch(bg_full, (bpr.x0, bpr.y0, bpr.x1, bpr.y1), seed=seed)
                want = (bg_er_sub != bg_orig_sub).any(axis=2)
                if not want.any():
                    continue
                bg_quad = _quad_mask_in_pr(bg, r, bpr)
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
    )

    r_disp = rect_to_displayed(page, r)
    dx, dy = f.style.get("dx", 0), f.style.get("dy", 0)
    text_rect = None
    if f.kind == "checkbox":
        if text.strip().lower() not in CHECK_VALUES:
            return {"skipped": "unchecked"}
        size, origin_disp = 0.0, r_disp.bl + (dx, dy)
    else:
        font = pymupdf.Font(fontfile=font_file)
        size, origin_disp = layout(f, text, font, page=page)
        width = font.text_length(text, fontsize=size)
        x, y = origin_disp
        text_rect = rect_from_displayed(page, pymupdf.Rect(x, y - 0.8 * size, x + width, y + 0.15 * size))
    origin = origin_disp * page.derotation_matrix
    # Move the ink buffer as well as its baseline. Erasure above stays in the original cell.
    if dx or dy or f.style.get("size_delta") or f.style.get("align"):
        r_disp += (dx, dy, dx, dy)
        if text_rect is not None:
            r_disp |= pymupdf.Rect(x - size * .2, y - size * 1.3, x + width + size * .2, y + size * .4)
        r_disp &= page.rect
        if r_disp.is_empty:
            return {"skipped": "field outside page"}
        r = rect_from_displayed(page, r_disp)
        pr = target_p.pixel_rect_for(r)
        if pr.is_empty():
            return {"skipped": "field outside image"}

    if upright:
        if f.kind == "checkbox":
            a = _check_coverage(pr.width, pr.height)
        else:
            ox = (origin.x - target_p.matrix.e) * sx - pr.x0
            oy = (origin.y - target_p.matrix.f) * sy - pr.y0
            a = _text_coverage(text, font_file, size * sy, pr.width, pr.height, (ox, oy))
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
            a_disp = _text_coverage(text, font_file, size * s_buf, rw, rh, (ox, oy))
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
    if mask_kind is not None:
        if inverted_mask and not bits:
            region[...] = region + (255 - region) * a[..., None]
        else:
            region[a >= 0.5] = 255 if inverted_mask else 0
        # Ensure foreground image carrying SMask/Mask is dark enough under newly written glyphs.
        if parent_xref is not None and foreground_hit is not None and foreground_hit.any():
            fg_entry = _ensure_cached(doc, cache, parent_xref, p, is_mask=False)
            fg_full = fg_entry["pixels"]
            fpr = p.pixel_rect_for(r)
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
                        fg_sub[fg_hit_dil] = ink_col
                        fg_entry["dirty"] = True
    elif bits:
        region[a >= 0.5] = 0
    elif n_ch == 4:
        import cv2

        sigma = 0.45 * math.sqrt(sx * sy) / (300 / 72)
        a = cv2.GaussianBlur(a, (0, 0), sigma) if sigma > 0.2 else a
        target_k = np.clip((255.0 - ink) + rng.normal(0, 3.0, a.shape), 0.0, 255.0)
        lerp_k = region[..., 3] * (1 - a) + target_k * a
        region[..., 3] = np.maximum(region[..., 3], lerp_k).clip(0, 255)
    else:
        import cv2

        sigma = 0.45 * math.sqrt(sx * sy) / (300 / 72)  # scanner blur ≈ 0.45 px at 300 dpi
        a = cv2.GaussianBlur(a, (0, 0), sigma) if sigma > 0.2 else a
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
    if text_rect is not None and text.strip():
        overlay.insert_hidden_text(page, text_rect, text, font=None if text.isascii() else hidden_font)
    return {"mode": "raster", "size": round(size, 2), "origin": [round(origin.x, 2), round(origin.y, 2)], "ink": ink}


# ------------------------------------------------------------------ driver
def fill(src: str, dst: str, values: dict[str, str], fields: list[Field] | None = None,
         erase: set[str] | None = None, *, ocr: bool = False,
         overrides: dict[str, dict] | None = None) -> list[dict]:
    """Fill `values` ({label or field id: text}); keys in `erase` are cleared first
    (scanned pages: own entries / guide text are erased, rules and paper grain kept).
    An empty value with erase = erase only. Per-field overrides use displayed points for
    size_delta, dx and dy, plus align, font_class and ink_darkness (0–100 percent)."""
    with overlay.open_copy(src, dst) as doc:
        if fields is None:
            fields = [f for pno in range(doc.page_count) for f in detect_fields(doc, pno, ocr=ocr)]
        erase = set(erase or ())
        for k in erase:
            values.setdefault(k, "")
        pairs = match_values(fields, values)
        erase_ids = {f.id for (f, _), k in zip(pairs, values) if k in erase or f.id in erase}
        report, log = [], []
        caches: dict[int, dict] = {}
        page_images: dict[int, list[Placement]] = {}
        # Reuse one CJK subset per page across the searchable copies of raster
        # entries. Only glyphs actually requested on that page go in the subset.
        cjk_chars: dict[int, set[str]] = {}
        for f, text in pairs:
            if f.kind != "checkbox" and not text.isascii():
                cjk_chars.setdefault(f.page, set()).update(text)
        hidden_fonts: dict[int, pymupdf.Font] = {}
        last_on_page = {f.page: i for i, (f, _) in enumerate(pairs)}
        for i, (f, text) in enumerate(pairs):
            page = doc[f.page - 1]
            adjust = (overrides or {}).get(f.id, {})
            if adjust:
                st = f.style | adjust
                if st.get("font_class") != f.style.get("font_class"):
                    st["font_name"] = ""
                f = replace(f, style=st)
            st = f.style
            font_file, exact = fonts.resolve(st.get("font_name", ""), st.get("font_class", "serif"))
            if is_scanned(page):
                if f.page not in page_images:
                    if f.page in cjk_chars:
                        # Finish fontTools' large temporary allocation before decoding the scan.
                        hidden_fonts[f.page] = fonts.subset_font("korea", "".join(sorted(cjk_chars.pop(f.page))))
                    page_images[f.page] = placements(page)  # resolves xrefs by hashing decoded images
                res = write_raster(doc, page, f, text, font_file, caches.setdefault(f.page, {}),
                                   erase=f.id in erase_ids, page_images=page_images[f.page],
                                   hidden_font=hidden_fonts.get(f.page))
            elif not text.strip():
                res = {"skipped": "erase on born-digital pages: use `pdf-patch edit`"}
            else:
                res = write_vector(page, f, text, font_file)
            report.append({"field": f.id, "label": f.label, "kind": f.kind, "font": os.path.basename(font_file), "font_exact": exact, **res})
            log.append(provenance.log_entry(page=f.page, rect=f.rect, mode="erase+fill" if f.id in erase_ids else "fill"))
            if i == last_on_page[f.page] and f.page in caches:
                cache = caches.pop(f.page)
                del page_images[f.page]
                hidden_fonts.pop(f.page, None)
                # Clone shared parents before re-pointing their masks. Drop each
                # decoded image as soon as its last edit has been encoded.
                for xref in sorted(cache, key=lambda x: cache[x]["is_mask"]):
                    entry = cache.pop(xref)
                    if entry.get("dirty"):
                        overlay.reencode_for_page(doc, page, xref, entry["pixels"])
                    del entry
        provenance.write_log(doc, log)
        overlay.save_incremental(doc)
    return report
