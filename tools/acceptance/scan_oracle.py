"""Source-derived scan acceptance checks (independent of product editing code).

Implements:
- G3: source-pixel vertical column detection and per-glyph cell segmentation.
- G5: source-derived exterior pixel/component/hidden-text invariants and
      selection edge registration checks.
- G7: pixel-corroborated target freezing (single ink row/column band plus
      independent crop OCR agreement).

Never imports or calls product editing code (clone_edit, scanstyle, session,
reflow, ui._*, scan_column, scan_ownership, scan_strike).
"""

from __future__ import annotations

from collections import Counter
import math

import cv2
import numpy as np
import pymupdf as pdf

from pdf_patch import ocr, overlay
from pdf_patch.geometry import PixelRect, placements


def _rim_background(rgb: np.ndarray) -> np.ndarray:
    rim = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
    return np.median(rim, axis=0).astype(np.int16)


def _delta_e2000(rgb1, rgb2) -> float:
    if __package__:
        from .fidelity import delta_e2000
    else:
        from fidelity import delta_e2000
    return delta_e2000(rgb1, rgb2)


def _pdf_oracle_helpers():
    if __package__:
        from .pdf_oracle import SCALE, allowed_box, pixels
    else:
        from pdf_oracle import SCALE, allowed_box, pixels
    return SCALE, allowed_box, pixels


# ---------------------------------------------------------------------------
# G3: Vertical column detection & per-glyph cell segmentation (source pixels)
# ---------------------------------------------------------------------------


def _strip_horizontal_rules(mask: np.ndarray) -> np.ndarray:
    """Remove thin horizontal rules spanning most of a vertical box."""
    h, w = mask.shape
    if w <= 12 or h <= 12:
        return mask
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    clean = mask.copy()
    for cid in range(1, count):
        _, _, cw, ch, _ = stats[cid]
        if cw > 0.70 * w and cw > 3.0 * ch:
            clean[labels == cid] = False
    return clean


def isolate_vertical_column(mask: np.ndarray) -> tuple[slice, slice, np.ndarray] | None:
    """Isolate the primary central vertical ink column inside a binary ink mask."""
    if mask.size == 0 or not mask.any():
        return None
    clean = _strip_horizontal_rules(mask)
    if not clean.any():
        return None
    h, w = clean.shape
    col_occ = clean.any(axis=0)
    runs = np.flatnonzero(np.diff(np.pad(col_occ, 1))).reshape(-1, 2)
    if not len(runs):
        return None
    _, _, stats, _ = cv2.connectedComponentsWithStats(clean.astype(np.uint8))
    comp_ws = [cw for _, _, cw, ch, area in stats[1:] if area >= 4 and cw <= 0.85 * w]
    ref_w = float(np.percentile(comp_ws, 85)) if comp_ws else w / 2.0
    merge_gap = max(2.0, 0.35 * ref_w)
    merged = [list(runs[0])]
    for left, right in runs[1:]:
        if left - merged[-1][1] <= merge_gap:
            merged[-1][1] = int(right)
        else:
            merged.append([int(left), int(right)])
    mid_x = w / 2.0

    def rank(run):
        left, right = run
        ink_area = int(clean[:, left:right].sum())
        dist = 0.0 if left <= mid_x <= right else min(abs(left - mid_x), abs(right - mid_x))
        return (dist > 0.25 * w, -ink_area)

    best_l, best_r = min(merged, key=rank)
    sub = clean[:, best_l:best_r]
    ys = np.flatnonzero(sub.any(axis=1))
    if not ys.size:
        return None
    y0, y1 = int(ys[0]), int(ys[-1]) + 1
    return slice(y0, y1), slice(int(best_l), int(best_r)), sub[y0:y1]


def segment_vertical_cells(col_mask: np.ndarray, expected_n: int | None = None) -> list[tuple[int, int]]:
    """Segment a single vertical column binary mask into stacked glyph (y0, y1) cells."""
    h, w = col_mask.shape
    if h == 0 or w == 0 or not col_mask.any():
        return []
    occ = col_mask.any(axis=1)
    raw = [list(r) for r in np.flatnonzero(np.diff(np.pad(occ, 1))).reshape(-1, 2)]
    min_area = max(2, int(0.02 * w * w))
    runs = [r for r in raw if int(col_mask[r[0]:r[1]].sum()) >= min_area]
    if not runs:
        runs = raw
    # Hierarchically merge vertically separated strokes of the same syllable
    # (e.g. Hangul horizontal vowels / final consonants) without merging
    # two full-sized adjacent cells.
    while len(runs) > 1:
        best_i = None
        best_gap = None
        for i in range(len(runs) - 1):
            a, b = runs[i], runs[i + 1]
            gap = b[0] - a[1]
            merged_h = b[1] - a[0]
            ha, hb = a[1] - a[0], b[1] - b[0]
            if merged_h > 1.25 * w:
                continue
            if ha >= 0.62 * w and hb >= 0.62 * w and gap >= max(1, int(0.05 * w)):
                continue
            if best_gap is None or gap < best_gap:
                best_gap = gap
                best_i = i
        if best_i is None:
            break
        runs[best_i] = [runs[best_i][0], runs[best_i + 1][1]]
        runs.pop(best_i + 1)
    cells = [(int(t), int(b)) for t, b in runs]
    if expected_n is not None and expected_n >= 2 and len(cells) != expected_n:
        # Pitch-guided vertical cell cuts handle tightly packed or touching
        # vertical glyphs (e.g. squashed long outputs).
        pitch = h / expected_n
        row_counts = col_mask.sum(axis=1)
        cuts = [0]
        ok = True
        for k in range(1, expected_n):
            mid = k * pitch
            lo = max(cuts[-1] + 1, int(round(mid - 0.25 * pitch)))
            hi = min(h - 1, int(round(mid + 0.25 * pitch)))
            if lo >= hi:
                ok = False
                break
            window = row_counts[lo:hi + 1]
            zeros = np.flatnonzero(window == 0)
            if zeros.size:
                idx = zeros[int(np.argmin(np.abs((lo + zeros) - mid)))]
            else:
                min_v = window.min()
                cands = np.flatnonzero(window == min_v)
                idx = cands[int(np.argmin(np.abs((lo + cands) - mid)))]
            cuts.append(int(lo + idx))
        if ok and len(cuts) == expected_n:
            cuts.append(h)
            pitch_cells = []
            for t, b in zip(cuts, cuts[1:]):
                ys = np.flatnonzero(col_mask[t:b].any(axis=1))
                if ys.size:
                    pitch_cells.append((int(t + ys[0]), int(t + ys[-1]) + 1))
            if len(pitch_cells) == expected_n:
                return pitch_cells
    return cells


def detect_vertical_column(mask: np.ndarray) -> dict | None:
    """Detect an upright stacked vertical text column purely from source ink pixels."""
    isolated = isolate_vertical_column(mask)
    if isolated is None:
        return None
    row_slice, col_slice, col_mask = isolated
    ch, cw = col_mask.shape
    if cw < 3 or ch < 1.8 * cw:
        return None
    cells = segment_vertical_cells(col_mask)
    if len(cells) < 2:
        return None
    heights = [b - t for t, b in cells]
    med_h = float(np.median(heights))
    # Reject multi-line horizontal blocks where each band is much wider than tall,
    # or narrow vertical rules where bands are abnormally tall/skinny.
    if not (0.40 * cw <= med_h <= 1.50 * cw):
        return None
    return {
        "rows": row_slice,
        "cols": col_slice,
        "col_mask": col_mask,
        "cells": cells,
    }


def detect_vertical_column_on_page(page: pdf.Page, box_unrot: pdf.Rect) -> bool:
    """Convenience helper: detect whether the source box on page holds a vertical column."""
    disp = box_unrot * page.rotation_matrix
    if disp.is_empty or disp.height <= 1.5 * disp.width:
        return False
    zoom = min(8.0, max(2.0, 96.0 / max(1.0, disp.width)))
    zoom = min(zoom, 2000.0 / max(1.0, disp.width, disp.height))
    pix = page.get_pixmap(clip=disp, matrix=pdf.Matrix(zoom, zoom), colorspace=pdf.csRGB, alpha=False)
    rgb = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
    if min(rgb.shape[:2]) < 4:
        return False
    bg = _rim_background(rgb)
    diff = np.abs(rgb.astype(np.int16) - bg).max(axis=2)
    samples = diff[diff > 8]
    if not samples.size:
        return False
    peak = float(np.percentile(samples, 95))
    if peak < 16:
        return False
    mask = diff >= max(10.0, 0.5 * peak)
    return detect_vertical_column(mask) is not None


# ---------------------------------------------------------------------------
# G7 + 79: Pixel-corroborated target freezing (single band + independent crop OCR)
# ---------------------------------------------------------------------------


def _count_horizontal_bands(mask: np.ndarray) -> int:
    """Count distinct printed text row bands inside a binary ink mask."""
    if not mask.any():
        return 0
    total = int(mask.sum())
    occ = mask.any(axis=1)
    raw = [list(r) for r in np.flatnonzero(np.diff(np.pad(occ, 1))).reshape(-1, 2)]
    # Ignore tiny isolated specks (< 1.5% of ink).
    runs = [r for r in raw if int(mask[r[0]:r[1]].sum()) >= max(2, int(0.015 * total))]
    if not runs:
        return 0
    max_h = max(b - t for t, b in runs)
    # Merge diacritics, accents, i-dots, or thin Hangul horizontal strokes
    # separated by small intra-line gaps, while keeping separate printed lines apart.
    merged = [runs[0]]
    for t, b in runs[1:]:
        pt, pb = merged[-1]
        prev_h = pb - pt
        curr_h = b - t
        gap = t - pb
        if (gap <= max(2, int(0.30 * max_h))
                or min(prev_h, curr_h) < 0.30 * max_h and gap <= max(3, int(0.45 * max_h))):
            merged[-1] = [pt, b]
        else:
            merged.append([t, b])
    # Filter remaining tiny dust bands that did not merge.
    substantial = [r for r in merged if (r[1] - r[0]) >= 0.35 * max_h or int(mask[r[0]:r[1]].sum()) >= 0.08 * total]
    return len(substantial)


def _count_vertical_column_bands(mask: np.ndarray) -> int:
    """Count distinct vertical text columns inside a binary ink mask."""
    clean = _strip_horizontal_rules(mask)
    if not clean.any():
        return 0
    total = int(clean.sum())
    occ = clean.any(axis=0)
    raw = [list(r) for r in np.flatnonzero(np.diff(np.pad(occ, 1))).reshape(-1, 2)]
    runs = [r for r in raw if int(clean[:, r[0]:r[1]].sum()) >= max(2, int(0.02 * total))]
    if not runs:
        return 0
    _, _, stats, _ = cv2.connectedComponentsWithStats(clean.astype(np.uint8))
    h, w = clean.shape
    comp_ws = [cw for _, _, cw, ch, area in stats[1:] if area >= 4 and cw <= 0.85 * w]
    ref_w = float(np.percentile(comp_ws, 85)) if comp_ws else w / 2.0
    merge_gap = max(2.0, 0.35 * ref_w)
    merged = [runs[0]]
    for left, right in runs[1:]:
        if left - merged[-1][1] <= merge_gap:
            merged[-1][1] = right
        else:
            merged.append([left, right])
    substantial = [r for r in merged if int(clean[:, r[0]:r[1]].sum()) >= 0.08 * total]
    return len(substantial)


def has_single_ink_band_mask(mask: np.ndarray) -> bool:
    """Pure pixel check: ink forms either one horizontal row or one vertical column."""
    if mask.size == 0 or not mask.any():
        return False
    h, w = mask.shape
    if h > 1.5 * w:
        # Tall box: accept if it is a single clean vertical column of stacked glyphs,
        # or a single tall glyph (1 horizontal band AND 1 vertical column band).
        col_bands = _count_vertical_column_bands(mask)
        if col_bands == 1 and detect_vertical_column(mask) is not None:
            return True
        if col_bands == 1 and _count_horizontal_bands(mask) == 1:
            return True
        return False
    return _count_horizontal_bands(mask) == 1


def has_single_ink_band(page: pdf.Page, box_disp: pdf.Rect) -> bool:
    """Render the pristine target box and verify it holds one ink row or column band."""
    box = box_disp & page.rect
    if box.is_empty or min(box.width, box.height) < 2.0:
        return False
    scale = min(4.0, max(2.0, 48.0 / max(1.0, min(box.width, box.height))))
    scale = min(scale, 1600.0 / max(1.0, box.width, box.height))
    pad = min(4.0, max(1.5, 0.25 * min(box.width, box.height)))
    padded = (box + (-pad, -pad, pad, pad)) & page.rect
    pix = page.get_pixmap(clip=padded, matrix=pdf.Matrix(scale, scale), colorspace=pdf.csRGB, alpha=False)
    rgb = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
    if min(rgb.shape[:2]) < 4:
        return False
    bg = _rim_background(rgb)
    ox, oy = int((padded * scale).irect.x0), int((padded * scale).irect.y0)
    br = (box * scale).irect
    y0, y1 = max(0, int(br.y0) - oy), min(rgb.shape[0], int(br.y1) - oy)
    x0, x1 = max(0, int(br.x0) - ox), min(rgb.shape[1], int(br.x1) - ox)
    inner = rgb[y0:y1, x0:x1]
    if min(inner.shape[:2]) < 3:
        return False
    diff = np.abs(inner.astype(np.int16) - bg).max(axis=2)
    samples = diff[diff > 8]
    if not samples.size:
        return False
    peak = float(np.percentile(samples, 95))
    if peak < 16.0:
        return False
    mask = diff >= max(12.0, 0.40 * peak)
    return has_single_ink_band_mask(mask)


def crop_ocr_words(page: pdf.Page, box_disp: pdf.Rect, *, pad: float | None = None) -> list[tuple[pdf.Rect, str]]:
    """Run independent OCR on a padded, image-only crop with paper-matched margin."""
    box = box_disp & page.rect
    if box.is_empty or min(box.width, box.height) < 1.0:
        return []
    if pad is None:
        pad = min(16.0, max(6.0, 0.5 * min(box.width, box.height)))
    clip = (box + (-pad, -pad, pad, pad)) & page.rect
    if clip.is_empty:
        return []
    scale = min(3.0, max(2.0, 48.0 / max(1.0, min(box.width, box.height))))
    scale = min(scale, 2000.0 / max(1.0, clip.width, clip.height))
    pix = page.get_pixmap(clip=clip, matrix=pdf.Matrix(scale, scale), colorspace=pdf.csRGB, alpha=False)
    arr = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
    if min(arr.shape[:2]) < 2:
        return []
    bg = tuple(float(v) / 255.0 for v in _rim_background(arr))
    margin = 16.0
    w_pt, h_pt = pix.width / scale, pix.height / scale
    with pdf.open() as scratch:
        tile = scratch.new_page(width=w_pt + 2.0 * margin, height=h_pt + 2.0 * margin)
        tile.draw_rect(tile.rect, color=None, fill=bg)
        tile.insert_image(pdf.Rect(margin, margin, margin + w_pt, margin + h_pt), pixmap=pix)
        ox = pix.x / scale - margin
        oy = pix.y / scale - margin
        out = [(pdf.Rect(w[:4]) + (ox, oy, ox, oy), w[4]) for w in ocr.page_words(tile)]
    pdf.TOOLS.store_shrink(100)
    return out


def _geometry_agrees(a: pdf.Rect, b: pdf.Rect) -> bool:
    inter = abs(a & b)
    union = abs(a | b)
    if union <= 0 or inter <= 0:
        return False
    iou = inter / union
    min_area = min(abs(a), abs(b))
    overlap = inter / min_area if min_area > 0 else 0.0
    w_ratio = a.width / max(0.1, b.width)
    h_ratio = a.height / max(0.1, b.height)
    return (iou >= 0.35 or overlap >= 0.50) and (0.65 <= w_ratio <= 1.45) and (0.55 <= h_ratio <= 1.55)


def corroborate_scan_target(page: pdf.Page, box_disp: pdf.Rect, text: str) -> bool:
    """Corroborate a scan candidate via single ink band + independent crop OCR."""
    if not text or not text.strip():
        return False
    if not has_single_ink_band(page, box_disp):
        return False
    if not ocr.available():
        return True
    observed = crop_ocr_words(page, box_disp)
    hits = [(r, t) for r, t in observed if r.intersects(box_disp)]
    for r, t in hits:
        if t == text and _geometry_agrees(r, box_disp):
            return True
    # Vertical columns can split into stacked per-character/sub-word OCR tokens.
    if box_disp.height > 1.5 * box_disp.width and len(hits) >= 2:
        vertical_hits = sorted(
            [(r, t) for r, t in hits if abs(r & box_disp) >= 0.40 * abs(r)],
            key=lambda item: item[0].y0,
        )
        if "".join(t for _, t in vertical_hits) == text:
            union = pdf.Rect()
            for r, _ in vertical_hits:
                union |= r
            if _geometry_agrees(union, box_disp):
                return True
    return False


def optical_page_words(page: pdf.Page) -> list[tuple]:
    """Return optical OCR words in unrotated PDF coordinates (independent of ui._*)."""
    if not ocr.available():
        return []
    words = list(ocr.page_words(page))
    # Flush MuPDF's image store cache so OCR's 200-DPI render does not leave a
    # downscaled JPX mipmap cached only on the source document.
    pdf.TOOLS.store_shrink(100)
    return words


def locate_optical_word(
    page: pdf.Page,
    anchor_unrot: pdf.Rect,
    text: str,
    *,
    page_words: list[tuple] | None = None,
) -> pdf.Rect | None:
    """Locate the actual printed box of a text-layer word via OCR (no ui._*)."""
    if not text or not ocr.available():
        return None
    anchor_disp = anchor_unrot * page.rotation_matrix
    pad = min(24.0, max(10.0, 1.0 * min(anchor_disp.width, anchor_disp.height)))
    search_zone = anchor_disp + (-pad, -pad, pad, pad)

    def _matches_anchor(r: pdf.Rect) -> bool:
        if not r.intersects(search_zone):
            return False
        w_ratio = r.width / max(0.1, anchor_disp.width)
        h_ratio = r.height / max(0.1, anchor_disp.height)
        if 0.65 <= w_ratio <= 1.45 and 0.55 <= h_ratio <= 1.60:
            return True
        # Hidden text layers occasionally store an abnormally tall or slightly
        # truncated box over the real printed word (e.g. ia-book-04 WOOLF).
        inter = r & anchor_disp
        if not inter.is_empty:
            min_area = min(abs(r), abs(anchor_disp))
            if min_area > 0 and abs(inter) / min_area >= 0.45 and 0.50 <= w_ratio <= 1.60:
                return True
        return False

    candidates: list[pdf.Rect] = []
    if page_words is not None:
        for w in page_words:
            if w[4] != text:
                continue
            r = pdf.Rect(w[:4]) * page.rotation_matrix
            if _matches_anchor(r):
                candidates.append(r)
    if not candidates:
        for r, t in crop_ocr_words(page, anchor_disp, pad=pad):
            if t == text and _matches_anchor(r):
                candidates.append(r)
    if not candidates:
        return None
    cx, cy = (anchor_disp.x0 + anchor_disp.x1) / 2, (anchor_disp.y0 + anchor_disp.y1) / 2
    best = min(candidates, key=lambda r: math.hypot((r.x0 + r.x1) / 2 - cx, (r.y0 + r.y1) / 2 - cy))
    return best * page.derotation_matrix


# ---------------------------------------------------------------------------
# G5: Source-derived exterior invariants & selection registration
# ---------------------------------------------------------------------------


def _rot_k(rotation: int) -> int:
    """Number of 90-degree CCW rotations (np.rot90) to align unrotated image to displayed page."""
    return (-(rotation % 360) // 90) % 4


def _display_to_unrot_rect(rect_disp: pdf.Rect, page: pdf.Page) -> pdf.Rect:
    return rect_disp * page.derotation_matrix


def _ink_mask(rgb: np.ndarray, bg: np.ndarray, *, is_bilevel: bool = False) -> np.ndarray:
    """Binary ink mask relative to background colour."""
    if is_bilevel:
        gray = rgb[:, :, 0] if rgb.ndim == 3 else rgb
        bg_val = int(round(float(bg[0]) if np.ndim(bg) else float(bg)))
        return (gray < 128) if bg_val >= 128 else (gray >= 128)
    diff = np.abs(rgb.astype(np.int16) - bg.astype(np.int16)).max(axis=2)
    samples = diff[diff > 10]
    if not samples.size:
        return np.zeros(rgb.shape[:2], dtype=bool)
    peak = float(np.percentile(samples, 95))
    if peak < 16.0:
        return np.zeros(rgb.shape[:2], dtype=bool)
    thr = max(16.0, 0.35 * peak)
    return diff >= thr


def _local_background(rgb: np.ndarray, *, is_bilevel: bool = False) -> np.ndarray:
    if is_bilevel:
        gray = rgb[:, :, 0] if rgb.ndim == 3 else rgb
        val = 255 if int((gray >= 128).sum()) >= int((gray < 128).sum()) else 0
        return np.array([val, val, val], dtype=np.int16)
    return _rim_background(rgb)


def _box_background(
    src_crop: np.ndarray,
    sel_local: tuple[int, int, int, int],
    *,
    is_bilevel: bool = False,
) -> np.ndarray:
    """Estimate local paper colour directly inside the selection box (immune to exterior desk/rules)."""
    sx0, sy0, sx1, sy1 = sel_local
    patch = src_crop[sy0:sy1, sx0:sx1]
    if not patch.size:
        return _local_background(src_crop, is_bilevel=is_bilevel)
    if is_bilevel:
        return _local_background(patch, is_bilevel=True)
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    hi = bw > 0
    lo = ~hi
    if not hi.any() or not lo.any():
        return np.median(patch.reshape(-1, 3), axis=0).round().astype(np.int16)
    hi_n, lo_n = int(hi.sum()), int(lo.sum())
    if abs(hi_n - lo_n) <= 0.10 * patch.shape[0] * patch.shape[1]:
        perim = np.zeros_like(hi)
        perim[0, :] = perim[-1, :] = perim[:, 0] = perim[:, -1] = True
        paper = hi if int((hi & perim).sum()) >= int((lo & perim).sum()) else lo
    else:
        paper = hi if hi_n >= lo_n else lo
    return np.median(patch[paper], axis=0).round().astype(np.int16)


def check_selection_registration(
    src_crop: np.ndarray,
    sel_local: tuple[int, int, int, int],
    *,
    vertical: bool,
    px_per_pt: float,
    is_bilevel: bool = False,
    bg: np.ndarray | None = None,
    diff_crop: np.ndarray | None = None,
) -> list[str]:
    """Detect source components straddling the selection edge or splitting a word in two."""
    sx0, sy0, sx1, sy1 = sel_local
    h, w = src_crop.shape[:2]
    sx0, sy0 = max(0, sx0), max(0, sy0)
    sx1, sy1 = min(w, sx1), min(h, sy1)
    if sx1 <= sx0 or sy1 <= sy0:
        return ["misregistered selection: empty selection rectangle"]
    if bg is None:
        bg = _box_background(src_crop, (sx0, sy0, sx1, sy1), is_bilevel=is_bilevel)
    ink = _ink_mask(src_crop, bg, is_bilevel=is_bilevel)
    if not ink[sy0:sy1, sx0:sx1].any():
        return []
    count, labels, cc_stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    max_cross_protrusion = max(2.0, 2.2 * px_per_pt)
    max_inline_protrusion = max(1.5, 1.2 * px_per_pt)
    speck_area = max(12, int(round(8.0 * px_per_pt * px_per_pt)))
    errors = []

    for cid in range(1, count):
        x, y, cw, ch, area = [int(v) for v in cc_stats[cid]]
        if (area < max(4, int(round(0.80 * px_per_pt * px_per_pt)))
                and max(cw, ch) < max(4, int(round(1.5 * px_per_pt)))):
            continue
        if x + cw <= sx0 or x >= sx1 or y + ch <= sy0 or y >= sy1:
            continue
        comp = labels[y:y + ch, x:x + cw] == cid
        cy, cx = np.nonzero(comp)
        cy += y
        cx += x
        inside = (cx >= sx0) & (cx < sx1) & (cy >= sy0) & (cy < sy1)
        in_px = int(inside.sum())
        out_px = int((~inside).sum())
        if in_px == 0 or out_px == 0:
            continue
        out_frac = out_px / float(area)
        in_frac = in_px / float(area)
        left_out = max(0, sx0 - x)
        right_out = max(0, (x + cw) - sx1)
        top_out = max(0, sy0 - y)
        bot_out = max(0, (y + ch) - sy1)
        inline_out = max(top_out, bot_out) if vertical else max(left_out, right_out)
        cross_out = max(left_out, right_out) if vertical else max(top_out, bot_out)
        touched = True if diff_crop is None else bool(diff_crop[y:y + ch, x:x + cw][comp].any())

        # Tiny untouched fax dust speckles sitting on any selection edge are noise, not misregistration.
        if not touched and area <= speck_area:
            continue
        # An untouched surrounding box frame or table border spanning beyond BOTH inline
        # edges of the word (e.g. a boxed header whose border grazes the OCR rect) is not
        # a cut through a letter when the edit left every pixel of that border intact.
        if not touched and ((y < sy0 and y + ch > sy1) if vertical else (x < sx0 and x + cw > sx1)):
            continue
        # Case 1: Component crosses an inline edge (left/right for horizontal, top/bottom for vertical)
        # with substantial ink on both sides or protrusion beyond tight-box rounding.
        if inline_out > 0 and (
            inline_out > max_inline_protrusion
            or (out_frac >= 0.12 and in_frac >= 0.12 and out_px >= 4)
        ):
            errors.append("selection edge straddles a source ink component")
            break
        # Case 2: Component protrudes outside the cross-line edge (e.g. strike, rule,
        # blotch, or neighboring line intruding into the box). Small ascender/descender
        # tips (<= 2.2 pt, mostly inside) and cross-edge rules left 100% untouched by the
        # edit are tolerated; any touched/damaged cross-edge rule or blotch fails.
        if not touched:
            continue
        if cross_out > max_cross_protrusion and (out_frac >= 0.15 or cross_out > 3.5 * px_per_pt):
            errors.append("selection edge straddles a source ink component")
            break
        if cross_out > 0 and out_px > in_px and out_px >= max(6, int(px_per_pt * px_per_pt)):
            errors.append("selection edge straddles a source ink component")
            break

    # Check for intra-word cut on horizontal words: a letter-sized body immediately outside
    # sx0 or sx1 inside the word's vertical band, separated by only an inter-letter gap
    # (no word space), like "SE|CRET". Inspect the horizontal band directly so a diagonal
    # stroke below the baseline cannot hide an abutting letter.
    if not errors and not vertical:
        inner = ink[sy0:sy1, sx0:sx1]
        in_ys, in_xs = np.nonzero(inner)
        if in_ys.size:
            word_y0 = sy0 + int(in_ys.min())
            word_y1 = sy0 + int(in_ys.max()) + 1
            word_h = max(1, word_y1 - word_y0)
            word_x0 = sx0 + int(in_xs.min())
            word_x1 = sx0 + int(in_xs.max()) + 1
            col_occ = inner.any(axis=0)
            runs = np.flatnonzero(np.diff(np.pad(col_occ, 1))).reshape(-1, 2)
            internal_gaps = [int(b[0] - a[1]) for a, b in zip(runs, runs[1:])]
            if len(runs) >= 2 and internal_gaps:
                med_internal = float(np.median(internal_gaps))
                max_internal = float(max(internal_gaps))
                abut_limit = max(1.0, min(0.22 * word_h, max(med_internal * 1.5, max_internal + 1.0)))
                band = ink[word_y0:word_y1, :]
                min_glyph_h = 0.55 * word_h
                min_glyph_w = max(2.0, 0.15 * word_h)
                min_glyph_area = max(8, int(round(0.08 * word_h * word_h)))
                # Left of selection inside the word's vertical band: require a genuine
                # connected glyph body (not salt-and-pepper dust speckles) abutting sx0.
                if sx0 > 0:
                    lc, _, lst, _ = cv2.connectedComponentsWithStats(
                        band[:, :sx0].astype(np.uint8), connectivity=8,
                    )
                    for cid in range(1, lc):
                        lx, _, lw, lh, larea = [int(v) for v in lst[cid]]
                        gap_l = word_x0 - (lx + lw)
                        if (0 <= gap_l <= abut_limit and lh >= min_glyph_h
                                and lw >= min_glyph_w and larea >= min_glyph_area):
                            errors.append("selection cuts inside a printed word at its left edge")
                            break
                # Right of selection inside the word's vertical band
                if not errors and sx1 < w:
                    rc, _, rst, _ = cv2.connectedComponentsWithStats(
                        band[:, sx1:].astype(np.uint8), connectivity=8,
                    )
                    for cid in range(1, rc):
                        rx, _, rw, rh, rarea = [int(v) for v in rst[cid]]
                        gap_r = (sx1 + rx) - word_x1
                        if (0 <= gap_r <= abut_limit and rh >= min_glyph_h
                                and rw >= min_glyph_w and rarea >= min_glyph_area):
                            errors.append("selection cuts inside a printed word at its right edge")
                            break
    return errors


def _segment_runs(
    ink: np.ndarray,
    *,
    gap_px: int,
    word_size: int,
    vertical: bool,
) -> list[tuple[int, int, int, int, np.ndarray]]:
    """Group exterior ink components into word-level segments by 1D gap along the line axis."""
    if not ink.any():
        return []
    count, labels, cc_stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    comps = []
    for cid in range(1, count):
        x, y, w, h, _ = [int(v) for v in cc_stats[cid]]
        start, end = (y, y + h) if vertical else (x, x + w)
        comps.append((start, end, x, y, w, h, cid))
    comps.sort(key=lambda item: (item[0], item[1]))
    groups: list[list[tuple[int, int, int, int, int, int, int]]] = []
    cur_end = -10**9
    for comp in comps:
        start, end = comp[0], comp[1]
        if not groups or start - cur_end > gap_px:
            groups.append([comp])
            cur_end = end
        else:
            groups[-1].append(comp)
            if end > cur_end:
                cur_end = end
    segments = []
    for grp in groups:
        gx0 = min(c[2] for c in grp)
        gy0 = min(c[3] for c in grp)
        gx1 = max(c[2] + c[4] for c in grp)
        gy1 = max(c[3] + c[5] for c in grp)
        mask = np.zeros((gy1 - gy0, gx1 - gx0), dtype=bool)
        for _, _, x, y, w, h, cid in grp:
            mask[y - gy0:y - gy0 + h, x - gx0:x - gx0 + w] |= (labels[y:y + h, x:x + w] == cid)
        segments.append((gx0, gy0, gx1 - gx0, gy1 - gy0, mask))
    return segments


def _best_translation(
    src_crop: np.ndarray,
    dst_crop: np.ndarray,
    src_diff_bg: np.ndarray,
    dst_diff_bg: np.ndarray,
    seg: tuple[int, int, int, int, np.ndarray],
    *,
    side: str,
    vertical: bool,
    max_cross_shift: int,
) -> tuple[int, int] | None:
    """Find the best integer translation (dx, dy) for a moved segment in the valid direction."""
    x, y, w, h, mask = seg
    H, W = dst_crop.shape[:2]
    if w <= 0 or h <= 0 or w > W or h > H:
        return None
    tmpl = src_diff_bg[y:y + h, x:x + w].astype(np.float32)
    if vertical:
        cx0 = max(0, x - max_cross_shift)
        cx1 = min(W, x + w + max_cross_shift)
        if side == "after":
            cy0, cy1 = y + 1, H
        else:
            cy0, cy1 = 0, min(H, y + h - 1)
    else:
        cy0 = max(0, y - max_cross_shift)
        cy1 = min(H, y + h + max_cross_shift)
        if side == "after":
            cx0, cx1 = x + 1, W
        else:
            cx0, cx1 = 0, min(W, x + w - 1)
    if cy1 - cy0 < h or cx1 - cx0 < w:
        return None
    search = dst_diff_bg[cy0:cy1, cx0:cx1].astype(np.float32)
    if np.std(tmpl) < 1e-3:
        # Constant-intensity template (e.g. tiny dot/bar): use L1 distance.
        res = cv2.matchTemplate(search, tmpl, cv2.TM_SQDIFF)
        _, _, minloc, _ = cv2.minMaxLoc(res)
        dx = (cx0 + minloc[0]) - x
        dy = (cy0 + minloc[1]) - y
        return int(dx), int(dy)
    res = cv2.matchTemplate(search, tmpl, cv2.TM_CCOEFF_NORMED)
    _, maxv, _, maxloc = cv2.minMaxLoc(res)
    if maxv < 0.50:
        return None
    dx = (cx0 + maxloc[0]) - x
    dy = (cy0 + maxloc[1]) - y
    return int(dx), int(dy)


def _verify_segment_match(
    src_crop: np.ndarray,
    dst_crop: np.ndarray,
    src_ink: np.ndarray,
    dst_ink: np.ndarray,
    seg: tuple[int, int, int, int, np.ndarray],
    dx: int,
    dy: int,
    *,
    is_bilevel: bool,
    is_lossless_native: bool,
    is_jpeg: bool,
) -> tuple[bool, str]:
    """Verify every component inside a moved segment reappeared unchanged at (dx, dy)."""
    x, y, w, h, seg_mask = seg
    H, W = dst_crop.shape[:2]
    nx, ny = x + dx, y + dy
    if nx < 0 or ny < 0 or nx + w > W or ny + h > H:
        return False, "moved segment extends outside page"

    # Build a 1px collar around seg_mask (clipped to bbox) so thickening/bleeding is caught too.
    collar = cv2.dilate(seg_mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    # Only enforce background pixels of the collar that were genuinely background in src.
    src_patch_ink = src_ink[y:y + h, x:x + w]
    dst_patch_ink = dst_ink[ny:ny + h, nx:nx + w]
    check_bg = collar & ~src_patch_ink

    src_patch = src_crop[y:y + h, x:x + w]
    dst_patch = dst_crop[ny:ny + h, nx:nx + w]

    if is_bilevel and is_lossless_native:
        # Bilevel 1-bit scans must move bit-for-bit without distortion or clipping.
        fg_mismatch = int(np.count_nonzero(seg_mask & ~dst_patch_ink))
        bg_mismatch = int(np.count_nonzero(check_bg & dst_patch_ink))
        if fg_mismatch or bg_mismatch:
            return False, f"moved bilevel ink altered ({fg_mismatch} missing, {bg_mismatch} added px)"
        return True, ""

    if is_lossless_native:
        # 8-bit lossless Flate single-image scan: require near-exact pixel copy and colour match.
        fg_diff = np.abs(src_patch[seg_mask].astype(np.int16) - dst_patch[seg_mask].astype(np.int16))
        mad = float(fg_diff.mean()) if fg_diff.size else 0.0
        fg_recall = float(np.count_nonzero(seg_mask & dst_patch_ink)) / max(1, int(seg_mask.sum()))
        bg_bleed = float(np.count_nonzero(check_bg & dst_patch_ink)) / max(1, int(seg_mask.sum()))
        if fg_recall < 0.97 or bg_bleed > 0.05 or mad > 4.0:
            return False, f"moved lossless ink altered (recall={fg_recall:.3f}, bleed={bg_bleed:.3f}, mad={mad:.1f})"
        return True, ""

    # Lossy JPEG or multi-layer MRC scan: check per-component shape recall, IoU, and colour (CIEDE2000 < 12).
    count, labels, stats, _ = cv2.connectedComponentsWithStats(seg_mask.astype(np.uint8), connectivity=8)
    for cid in range(1, count):
        cx, cy, cw, ch, area = [int(v) for v in stats[cid]]
        if area < 4:
            continue
        cmask = labels[cy:cy + ch, cx:cx + cw] == cid
        # Exclude sibling components of the same moved segment that share this
        # component's bounding box (e.g. Hangul vowel inside consonant bbox).
        other_src = seg_mask[cy:cy + ch, cx:cx + cw] & ~cmask
        d_sub_ink = dst_patch_ink[cy:cy + ch, cx:cx + cw] & ~other_src
        d_dil = cv2.dilate(d_sub_ink.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        c_dil = cv2.dilate(cmask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        # Allow 1px subpixel rendering rounding on non-native / lossy grids,
        # while strictly rejecting clipped strokes or missing components.
        recall_1px = float(np.count_nonzero(cmask & d_dil)) / float(area)
        prec_1px = float(np.count_nonzero(d_sub_ink & c_dil)) / max(1, int(d_sub_ink.sum()))
        overlap = int(np.count_nonzero(cmask & d_sub_ink))
        union = int(np.count_nonzero(cmask | d_sub_ink))
        iou = overlap / max(1, union)
        if recall_1px < 0.90 or prec_1px < 0.80 or iou < 0.65:
            return False, f"moved component damaged (recall={recall_1px:.2f}, iou={iou:.2f})"
        src_col = np.median(src_patch[cy:cy + ch, cx:cx + cw][cmask], axis=0)
        dst_pixels = dst_patch[cy:cy + ch, cx:cx + cw][cmask & d_dil]
        if not len(dst_pixels):
            return False, "moved component lost ink"
        dst_col = np.median(dst_pixels, axis=0)
        de = _delta_e2000(src_col, dst_col)
        if de >= 12.0:
            return False, f"moved component colour changed (CIEDE2000={de:.1f})"

    # Whole-segment colour & shape guard.
    src_col = np.median(src_patch[seg_mask], axis=0)
    dst_col = np.median(dst_patch[seg_mask], axis=0)
    de = _delta_e2000(src_col, dst_col)
    if de >= 12.0:
        return False, f"moved segment colour changed (CIEDE2000={de:.1f})"
    mad = float(np.abs(src_patch[seg_mask].astype(np.int16) - dst_patch[seg_mask].astype(np.int16)).mean())
    mad_cap = 20.0 if is_jpeg else 32.0
    if mad > mad_cap:
        return False, f"moved segment appearance changed (mad={mad:.1f})"
    return True, ""


def _mcu_snap_mask(mask: np.ndarray, page: pdf.Page, pl, ox: int, oy: int) -> np.ndarray:
    """Snap a native-pixel boolean mask to source JPEG MCU blocks."""
    import io
    from PIL import Image

    with Image.open(io.BytesIO(page.parent.extract_image(pl.xref)["image"])) as im:
        mw = 8 * max(layer[1] for layer in im.layer)
        mh = 8 * max(layer[2] for layer in im.layer)
    out = mask.copy()
    ys, xs = np.nonzero(mask)
    if not xs.size:
        return out
    H, W = mask.shape
    blocks = set(zip(((ys + oy) // mh).tolist(), ((xs + ox) // mw).tolist()))
    for by, bx in blocks:
        y0 = max(0, by * mh - oy)
        y1 = min(H, (by + 1) * mh - oy)
        x0 = max(0, bx * mw - ox)
        x1 = min(W, (bx + 1) * mw - ox)
        out[y0:y1, x0:x1] = True
    return out


def _exterior_text_chars(pg: pdf.Page, exclude_rects: list[pdf.Rect] | None = None) -> list[tuple]:
    """Non-whitespace texttrace glyphs outside any excluded unrotated rectangles."""
    out = []
    for span in pg.get_texttrace():
        for ch, _, (x, y), rect in span["chars"]:
            if 0 <= ch <= 0x10ffff and chr(ch).isspace():
                continue
            r = pdf.Rect(rect)
            c = (r.tl + r.br) / 2
            if exclude_rects and any(c in ex for ex in exclude_rects):
                continue
            out.append((ch, round(x, 1), round(y, 1)))
    out.sort()
    return out


def _chars_in_rect(pg: pdf.Page, box: pdf.Rect, exclude: pdf.Rect | None = None) -> list[tuple[int, float, float]]:
    out = []
    for span in pg.get_texttrace():
        for ch, _, (x, y), rect in span["chars"]:
            if 0 <= ch <= 0x10ffff and chr(ch).isspace():
                continue
            r = pdf.Rect(rect)
            c = (r.tl + r.br) / 2
            if c in box and (exclude is None or c not in exclude):
                out.append((ch, x, y))
    return out


def verify_scan_exterior(
    before: pdf.Page,
    after: pdf.Page,
    selected_unrot: pdf.Rect,
    output_words: list,
    *,
    action: str,
    vertical: bool,
    before_rgb: np.ndarray,
    after_rgb: np.ndarray,
    anchor_unrot: pdf.Rect | None = None,
) -> tuple[pdf.Rect, dict, list[str]]:
    """Verify source-derived scan exterior invariants without any product replay.

    Returns (permitted_unrot, stats, errors):
    - permitted_unrot: the unrotated rectangle covering all verified changed areas
      (so the caller can verify 0 changed pixels anywhere else on the page).
    - stats: diagnostic dict of moved segments, translations, and exterior counts.
    - errors: list of plain-language invariant violations.
    """
    errors: list[str] = []
    stats: dict = {"vertical_column": vertical}
    SCALE, allowed_box, pixels = _pdf_oracle_helpers()
    imgs_before = placements(before)
    imgs_after = placements(after)

    sel_disp = selected_unrot * before.rotation_matrix
    sel_allowed_unrot = allowed_box(before, selected_unrot, imgs_before)
    changed_144 = np.any(before_rgb != after_rgb, axis=2)

    # Replacement word footprint (from localized searchable output on saved page).
    out_unrot = pdf.Rect()
    for w in output_words or ():
        out_unrot |= pdf.Rect(w[:4])
    out_disp = (out_unrot * before.rotation_matrix) if not out_unrot.is_empty else pdf.Rect(sel_disp)

    # Decide whether we can inspect exact native decoded image samples.
    def _near_upright(placement) -> bool:
        m = placement.matrix
        return (
            before.rotation == 0
            and m.a > 0
            and m.d > 0
            and abs(m.b) < 0.05 * m.a
            and abs(m.c) < 0.05 * m.d
        )

    single_image = (
        len(imgs_before) == 1
        and len(imgs_after) == 1
        and imgs_before[0].xref
        and imgs_after[0].xref
        and imgs_before[0].matrix == imgs_after[0].matrix
        and imgs_before[0].width == imgs_after[0].width
        and imgs_before[0].height == imgs_after[0].height
        and (imgs_before[0].axis_aligned or _near_upright(imgs_before[0]))
        and before.rotation == after.rotation
    )
    if single_image:
        b_ops = [e for e in before.get_bboxlog() if e[0] != "ignore-text"]
        a_ops = [e for e in after.get_bboxlog() if e[0] != "ignore-text"]
        if b_ops != a_ops:
            single_image = False

    is_bilevel = False
    is_jpeg = False
    is_lossless_native = False
    pl = imgs_before[0] if single_image else None

    if single_image and pl is not None:
        filt = before.parent.xref_get_key(pl.xref, "Filter")[1]
        is_jpeg = "DCTDecode" in filt
        is_bilevel = before.parent.xref_get_key(pl.xref, "BitsPerComponent")[1] == "1"
        is_lossless_native = not is_jpeg and "JPXDecode" not in filt
        src_full = overlay.decode_pixels(before.parent, pl.xref)
        dst_full = overlay.decode_pixels(after.parent, imgs_after[0].xref)
        if src_full.ndim == 2:
            src_full = np.repeat(src_full[:, :, None], 3, axis=2)
        if dst_full.ndim == 2:
            dst_full = np.repeat(dst_full[:, :, None], 3, axis=2)
        rot_k = _rot_k(before.rotation)
        if rot_k:
            src_full = np.rot90(src_full, rot_k)
            dst_full = np.rot90(dst_full, rot_k)
        if pl.axis_aligned:
            # Map page rect via placement bbox for exact sub-page image offsets
            pl_disp = pl.bbox * before.rotation_matrix
            px_per_pt_x = src_full.shape[1] / max(1e-6, pl_disp.width)
            px_per_pt_y = src_full.shape[0] / max(1e-6, pl_disp.height)
            px_per_pt = (px_per_pt_x + px_per_pt_y) / 2.0

            def disp_to_px(r: pdf.Rect) -> tuple[int, int, int, int]:
                x0 = int(math.floor((r.x0 - pl_disp.x0) * px_per_pt_x))
                y0 = int(math.floor((r.y0 - pl_disp.y0) * px_per_pt_y))
                x1 = int(math.ceil((r.x1 - pl_disp.x0) * px_per_pt_x))
                y1 = int(math.ceil((r.y1 - pl_disp.y0) * px_per_pt_y))
                return (
                    max(0, min(src_full.shape[1], x0)),
                    max(0, min(src_full.shape[0], y0)),
                    max(0, min(src_full.shape[1], x1)),
                    max(0, min(src_full.shape[0], y1)),
                )

            def px_to_disp(x0: int, y0: int, x1: int, y1: int) -> pdf.Rect:
                return pdf.Rect(
                    pl_disp.x0 + x0 / px_per_pt_x,
                    pl_disp.y0 + y0 / px_per_pt_y,
                    pl_disp.x0 + x1 / px_per_pt_x,
                    pl_disp.y0 + y1 / px_per_pt_y,
                )
        else:
            # Slightly deskewed upright single-image scan (before.rotation == 0):
            # map via exact affine placement inverse.
            px_per_pt_x = pl.dpi[0] / 72.0
            px_per_pt_y = pl.dpi[1] / 72.0
            px_per_pt = (px_per_pt_x + px_per_pt_y) / 2.0

            def disp_to_px(r: pdf.Rect) -> tuple[int, int, int, int]:
                pr = pl.pixel_rect_for(r)
                return (pr.x0, pr.y0, pr.x1, pr.y1)

            def px_to_disp(x0: int, y0: int, x1: int, y1: int) -> pdf.Rect:
                return pl.page_rect_of(PixelRect(x0, y0, x1, y1))

        sel_px = disp_to_px(sel_disp)
        out_px = disp_to_px(out_disp)
        diff_full = np.any(src_full != dst_full, axis=2)
        dys, dxs = np.nonzero(diff_full)
        # Registration check on pristine source around selection
        reg_pad = max(8, int(round(12.0 * px_per_pt)))
        rx0 = max(0, sel_px[0] - reg_pad)
        ry0 = max(0, sel_px[1] - reg_pad)
        rx1 = min(src_full.shape[1], sel_px[2] + reg_pad)
        ry1 = min(src_full.shape[0], sel_px[3] + reg_pad)
        reg_errors = check_selection_registration(
            src_full[ry0:ry1, rx0:rx1],
            (sel_px[0] - rx0, sel_px[1] - ry0, sel_px[2] - rx0, sel_px[3] - ry0),
            vertical=vertical,
            px_per_pt=px_per_pt,
            is_bilevel=is_bilevel,
            diff_crop=diff_full[ry0:ry1, rx0:rx1],
        )
        errors.extend(reg_errors)

        # Fast path: if every changed pixel on 144 dpi lies inside sel_allowed, no exterior move occurred.
        outside_sel_144 = changed_144.copy()
        outside_sel_144[pixels(sel_allowed_unrot * before.rotation_matrix, changed_144.shape)] = False
        if not outside_sel_144.any():
            stats["exterior_mode"] = "stationary"
            return sel_allowed_unrot, stats, errors

        if not dxs.size:
            return sel_allowed_unrot, stats, errors

        # Work in a tight crop enclosing selection, output word, and all changed pixels.
        cx0 = max(0, min(int(dxs.min()), sel_px[0], out_px[0]) - reg_pad)
        cy0 = max(0, min(int(dys.min()), sel_px[1], out_px[1]) - reg_pad)
        cx1 = min(src_full.shape[1], max(int(dxs.max()) + 1, sel_px[2], out_px[2]) + reg_pad)
        cy1 = min(src_full.shape[0], max(int(dys.max()) + 1, sel_px[3], out_px[3]) + reg_pad)
        src_crop = src_full[cy0:cy1, cx0:cx1]
        dst_crop = dst_full[cy0:cy1, cx0:cx1]
        diff_crop = diff_full[cy0:cy1, cx0:cx1]
        lsel = (sel_px[0] - cx0, sel_px[1] - cy0, sel_px[2] - cx0, sel_px[3] - cy0)
        lout = (out_px[0] - cx0, out_px[1] - cy0, out_px[2] - cx0, out_px[3] - cy0)
        ox_global, oy_global = cx0, cy0
    else:
        # Multi-layer / MRC scan: render the changed line strip at foreground native DPI.
        fg_dpi = max((max(p.dpi) for p in imgs_before if all(p.dpi)), default=144.0)
        zoom = min(5.0, max(2.0, fg_dpi / 72.0))
        px_per_pt = zoom
        px_per_pt_x = zoom
        px_per_pt_y = zoom

        # First do registration check around sel_disp.
        reg_pad_pt = 12.0
        reg_clip = (sel_disp + (-reg_pad_pt, -reg_pad_pt, reg_pad_pt, reg_pad_pt)) & before.rect
        rpix = before.get_pixmap(clip=reg_clip, matrix=pdf.Matrix(zoom, zoom), colorspace=pdf.csRGB, alpha=False)
        rpix_b = after.get_pixmap(clip=reg_clip, matrix=pdf.Matrix(zoom, zoom), colorspace=pdf.csRGB, alpha=False)
        rarr = np.frombuffer(rpix.samples, np.uint8).reshape(rpix.height, rpix.width, 3)
        rarr_b = np.frombuffer(rpix_b.samples, np.uint8).reshape(rpix_b.height, rpix_b.width, 3)
        rdiff = np.any(rarr != rarr_b, axis=2) if rarr.shape == rarr_b.shape else None
        rox, roy = int((reg_clip * zoom).irect.x0), int((reg_clip * zoom).irect.y0)
        sr = (sel_disp * zoom).irect
        reg_errors = check_selection_registration(
            rarr,
            (int(sr.x0) - rox, int(sr.y0) - roy, int(sr.x1) - rox, int(sr.y1) - roy),
            vertical=vertical,
            px_per_pt=zoom,
            is_bilevel=False,
            diff_crop=rdiff,
        )
        errors.extend(reg_errors)

        outside_sel_144 = changed_144.copy()
        outside_sel_144[pixels(sel_allowed_unrot * before.rotation_matrix, changed_144.shape)] = False
        if not outside_sel_144.any():
            stats["exterior_mode"] = "stationary"
            return sel_allowed_unrot, stats, errors

        dys144, dxs144 = np.nonzero(changed_144)
        diff_rect = pdf.Rect(
            float(dxs144.min()) / SCALE,
            float(dys144.min()) / SCALE,
            float(dxs144.max() + 1) / SCALE,
            float(dys144.max() + 1) / SCALE,
        )
        clip = ((diff_rect | sel_disp | out_disp) + (-12.0, -12.0, 12.0, 12.0)) & before.rect
        # Cap zoom so strip stays bounded in memory.
        if clip.width * zoom * clip.height * zoom > 6_000_000:
            zoom = min(zoom, math.sqrt(6_000_000 / max(1.0, clip.width * clip.height)))
            px_per_pt = px_per_pt_x = px_per_pt_y = zoom
        pa_z = before.get_pixmap(clip=clip, matrix=pdf.Matrix(zoom, zoom), colorspace=pdf.csRGB, alpha=False)
        pb_z = after.get_pixmap(clip=clip, matrix=pdf.Matrix(zoom, zoom), colorspace=pdf.csRGB, alpha=False)
        src_crop = np.frombuffer(pa_z.samples, np.uint8).reshape(pa_z.height, pa_z.width, 3)
        dst_crop = np.frombuffer(pb_z.samples, np.uint8).reshape(pb_z.height, pb_z.width, 3)
        diff_crop = np.any(src_crop != dst_crop, axis=2)
        ox_global, oy_global = int((clip * zoom).irect.x0), int((clip * zoom).irect.y0)

        def disp_to_crop(r: pdf.Rect) -> tuple[int, int, int, int]:
            ir = (r * zoom).irect
            return (
                max(0, min(src_crop.shape[1], int(ir.x0) - ox_global)),
                max(0, min(src_crop.shape[0], int(ir.y0) - oy_global)),
                max(0, min(src_crop.shape[1], int(ir.x1) - ox_global)),
                max(0, min(src_crop.shape[0], int(ir.y1) - oy_global)),
            )

        def px_to_disp(x0: int, y0: int, x1: int, y1: int) -> pdf.Rect:
            return pdf.Rect(x0 / zoom, y0 / zoom, x1 / zoom, y1 / zoom)

        lsel = disp_to_crop(sel_disp)
        lout = disp_to_crop(out_disp)

    # Now analyze src_crop vs dst_crop with pure source-derived invariants.
    H, W = src_crop.shape[:2]
    lsx0, lsy0, lsx1, lsy1 = lsel
    lox0, loy0, lox1, loy1 = lout
    # Estimate paper colour directly inside the selection box so a dark border/desk
    # outside a white sticker does not invert paper vs ink.
    bg = _box_background(src_crop, lsel, is_bilevel=is_bilevel)
    src_ink = _ink_mask(src_crop, bg, is_bilevel=is_bilevel)
    dst_ink = _ink_mask(dst_crop, bg, is_bilevel=is_bilevel)
    src_diff_bg = np.abs(src_crop.astype(np.int16) - bg).max(axis=2)
    dst_diff_bg = np.abs(dst_crop.astype(np.int16) - bg).max(axis=2)

    # Line band: the cross-line extent of the edited line (source ink inside selection
    # plus same-line neighbors whose vertical/horizontal center falls inside selection).
    sel_ink_ys, sel_ink_xs = np.nonzero(src_ink[lsy0:lsy1, lsx0:lsx1])
    if sel_ink_ys.size:
        band_y0 = lsy0 + int(sel_ink_ys.min())
        band_y1 = lsy0 + int(sel_ink_ys.max()) + 1
        band_x0 = lsx0 + int(sel_ink_xs.min())
        band_x1 = lsx0 + int(sel_ink_xs.max()) + 1
    else:
        band_y0, band_y1, band_x0, band_x1 = lsy0, lsy1, lsx0, lsx1
    word_size = max(4, (band_x1 - band_x0) if vertical else (band_y1 - band_y0))

    # Build source exterior ink mask: exclude the selection box AND any connected
    # component of src_ink that is predominantly inside lsel (so a 1px antialiased rim
    # or ascender tip of a selected-word glyph is not chopped into a fake exterior word).
    ext_ink = src_ink.copy()
    ext_ink[lsy0:lsy1, lsx0:lsx1] = False
    sc_cnt, sc_lab, sc_st, _ = cv2.connectedComponentsWithStats(src_ink.astype(np.uint8), connectivity=8)
    for cid in range(1, sc_cnt):
        x, y, cw, ch, area = [int(v) for v in sc_st[cid]]
        if x + cw <= lsx0 or x >= lsx1 or y + ch <= lsy0 or y >= lsy1:
            continue
        cmask = sc_lab[y:y + ch, x:x + cw] == cid
        ix0, ix1 = max(x, lsx0), min(x + cw, lsx1)
        iy0, iy1 = max(y, lsy0), min(y + ch, lsy1)
        in_px = int(cmask[iy0 - y:iy1 - y, ix0 - x:ix1 - x].sum())
        if in_px >= area - in_px:
            ext_ink[y:y + ch, x:x + cw][cmask] = False

    # Check every connected component in ext_ink that intersects changed pixels.
    # Components strictly outside the same line band MUST NOT change!
    # Line corridor in cross-line axis: allow full ascenders/descenders on the same line
    # (up to 0.75 * word_size beyond selection's ink band), bounded strictly before
    # any separate text line above/below.
    cross_pad = max(3, int(round(0.80 * word_size)))
    if vertical:
        line_lo = max(0, min(band_x0, lsx0) - cross_pad)
        line_hi = min(W, max(band_x1, lsx1) + cross_pad)
    else:
        line_lo = max(0, min(band_y0, lsy0) - cross_pad)
        line_hi = min(H, max(band_y1, lsy1) + cross_pad)

    # Precompute replacement footprint mask R (selection union clamped output + small paint fringe)
    # so tiny isolated fax dust specks inside the replacement box are not miscounted as non-line ink.
    rep_mask = np.zeros((H, W), dtype=bool)
    rep_mask[lsy0:lsy1, lsx0:lsx1] = True
    if lox1 > lox0 and loy1 > loy0:
        if vertical:
            rx0_o = max(line_lo, lox0)
            rx1_o = min(line_hi, lox1)
            rep_mask[loy0:loy1, rx0_o:rx1_o] = True
        else:
            ry0_o = max(line_lo, loy0)
            ry1_o = min(line_hi, loy1)
            rep_mask[ry0_o:ry1_o, lox0:lox1] = True
    rep_pad = max(1, int(round(0.75 * px_per_pt)))
    rep_mask = cv2.dilate(rep_mask.astype(np.uint8), np.ones((2 * rep_pad + 1, 2 * rep_pad + 1), np.uint8)).astype(bool)

    # Separate ext_ink into same-line (before / after selection) vs non-line!
    same_line_mask = np.zeros_like(ext_ink)
    non_line_changed = 0
    count, labels, cc_stats, _ = cv2.connectedComponentsWithStats(ext_ink.astype(np.uint8), connectivity=8)
    min_non_line_area = max(3, int(round(0.20 * px_per_pt * px_per_pt)))
    stationary_speck_area = max(6, int(round(0.45 * px_per_pt * px_per_pt)))
    for cid in range(1, count):
        x, y, cw, ch, area = [int(v) for v in cc_stats[cid]]
        cmask = labels[y:y + ch, x:x + cw] == cid
        comp_changed = bool(diff_crop[y:y + ch, x:x + cw][cmask].any())
        if vertical:
            center_c = x + cw / 2.0
            core_ov = max(0, min(x + cw, band_x1) - max(x, band_x0))
            in_line = (line_lo <= center_c <= line_hi) and (cw <= 2.2 * word_size)
            on_side = (y + ch <= lsy0) or (y >= lsy1)
            comp_cross = cw
        else:
            center_c = y + ch / 2.0
            core_ov = max(0, min(y + ch, band_y1) - max(y, band_y0))
            in_line = (
                (line_lo <= center_c <= line_hi)
                and (min(y + ch, band_y1 + max(2, int(0.45 * word_size))) > max(y, band_y0 - max(2, int(0.45 * word_size))))
                and (ch <= 2.6 * word_size)
                and not (cw > 6.0 * word_size and ch <= max(3, int(0.25 * word_size)))
            )
            on_side = (x + cw <= lsx0) or (x >= lsx1)
            comp_cross = ch
        if in_line and on_side:
            # Stationary components from neighboring lines (mostly outside the edited
            # line's core band, 0 changed px) and isolated 1-2px untouched dust dots
            # did not move and must not be merged into moving words on this line.
            if not comp_changed and (
                core_ov < 0.50 * comp_cross
                or area <= 2
                or (core_ov == 0 and area <= stationary_speck_area)
            ):
                continue
            same_line_mask[y:y + ch, x:x + cw] |= cmask
        elif area >= min_non_line_area:
            # Tiny isolated fax specks sitting strictly inside the replacement's 0.75pt
            # baseline margin (not touching any rule/letter) are paper noise, not exterior ink.
            if area <= stationary_speck_area and bool(rep_mask[y:y + ch, x:x + cw][cmask].all()):
                continue
            # Non-line component (other line, rule, barcode bar, stamp, border): must stay intact!
            if comp_changed:
                if is_lossless_native:
                    non_line_changed += int(np.count_nonzero(diff_crop[y:y + ch, x:x + cw] & cmask))
                else:
                    sub_delta = np.abs(
                        src_crop[y:y + ch, x:x + cw][cmask].astype(np.int16)
                        - dst_crop[y:y + ch, x:x + cw][cmask].astype(np.int16)
                    ).max(axis=1)
                    if (sub_delta > 20).any() or (cmask & ~dst_ink[y:y + ch, x:x + cw]).sum() > 0.15 * area:
                        non_line_changed += int(np.count_nonzero(sub_delta > 20))
    if non_line_changed > 0:
        errors.append(f"source ink outside the edited line changed ({non_line_changed} px)")

    # Group same-line exterior components on each side ("before" / "after") into word segments.
    gap_px = max(3, int(round(0.32 * word_size)))
    max_cross_shift = 0 if (is_bilevel and is_lossless_native) else (1 if is_lossless_native else max(1, int(round(0.4 * px_per_pt))))

    moved_records = []
    vacated_mask = np.zeros((H, W), dtype=bool)
    dest_mask = np.zeros((H, W), dtype=bool)
    moved_unrot_boxes: list[pdf.Rect] = []
    moved_segment_info: list[dict] = []

    sides = (
        [("before", slice(0, lsy0), slice(0, W)), ("after", slice(lsy1, H), slice(0, W))]
        if vertical
        else [("before", slice(0, H), slice(0, lsx0)), ("after", slice(0, H), slice(lsx1, W))]
    )

    for side, ys, xs in sides:
        sub_ink = same_line_mask[ys, xs]
        if not sub_ink.any():
            continue
        segs = _segment_runs(sub_ink, gap_px=gap_px, word_size=word_size, vertical=vertical)
        # Offset segment coords back to crop coordinates.
        ox_s, oy_s = xs.start or 0, ys.start or 0
        crop_segs = [(x + ox_s, y + oy_s, w, h, m) for x, y, w, h, m in segs]
        if side == "before":
            # Order closest-to-selection first (right-to-left for horizontal, bottom-to-top for vertical).
            crop_segs.reverse()

        prev_shift_mag = None
        for seg in crop_segs:
            x, y, w, h, smask = seg
            seg_diff = diff_crop[y:y + h, x:x + w] & smask
            if not seg_diff.any():
                continue
            # Ignore isolated 1-2px dust specks when computing word-order monotonicity;
            # they still remain checked by unexplained_exterior_px if not translated.
            if int(smask.sum()) < max(3, int(round(0.15 * px_per_pt * px_per_pt))):
                continue
            # On JPEG/MRC, a stationary segment near an edited MCU can have tiny codec ringing
            # without actually moving. Check stationary match first!
            if not is_lossless_native:
                ok_stat, _ = _verify_segment_match(
                    src_crop, dst_crop, src_ink, dst_ink, seg, 0, 0,
                    is_bilevel=is_bilevel, is_lossless_native=False, is_jpeg=is_jpeg,
                )
                if ok_stat:
                    # Only treat as stationary if its pixels actually stayed near-identical.
                    stat_mad = float(np.abs(
                        src_crop[y:y + h, x:x + w][smask].astype(np.int16)
                        - dst_crop[y:y + h, x:x + w][smask].astype(np.int16)
                    ).mean())
                    if stat_mad <= 8.0:
                        continue

            trans = _best_translation(
                src_crop, dst_crop, src_diff_bg, dst_diff_bg, seg,
                side=side, vertical=vertical, max_cross_shift=max_cross_shift,
            )
            if trans is None:
                errors.append(f"moved source word ({side}) did not reappear intact on the same line")
                continue
            dx, dy = trans
            shift_along = dy if vertical else dx
            shift_cross = dx if vertical else dy
            # Direction invariant: "after" shifts positive, "before" shifts negative.
            if (side == "after" and shift_along <= 0) or (side == "before" and shift_along >= 0):
                errors.append(f"source word ({side}) moved in invalid direction ({dx}, {dy})")
                continue
            if abs(shift_cross) > max_cross_shift:
                errors.append(f"moved source word ({side}) drifted off baseline ({dx}, {dy})")
                continue
            # Monotonic non-crossing shift magnitudes along each side.
            mag = abs(shift_along)
            if prev_shift_mag is not None and mag > prev_shift_mag + (1 if not is_lossless_native else 0):
                errors.append(f"moved source words ({side}) shifted non-monotonically")
            prev_shift_mag = mag

            ok, reason = _verify_segment_match(
                src_crop, dst_crop, src_ink, dst_ink, seg, dx, dy,
                is_bilevel=is_bilevel, is_lossless_native=is_lossless_native, is_jpeg=is_jpeg,
            )
            if not ok:
                errors.append(f"exterior component invariant failed ({side}): {reason}")
                continue

            # Record verified moved segment footprint.
            # On bilevel 1-bit scans there is no antialiased halo; use exact smask.
            # On 8-bit antialiased scans, include only halo pixels that ALSO moved rigidly.
            if is_bilevel and is_lossless_native:
                vacated_mask[y:y + h, x:x + w] |= smask
                dest_mask[y + dy:y + dy + h, x + dx:x + dx + w] |= smask
            else:
                halo_r = max(1, min(3, int(round(0.75 * px_per_pt))))
                hy0, hy1 = max(0, y - halo_r), min(H, y + h + halo_r)
                hx0, hx1 = max(0, x - halo_r), min(W, x + w + halo_r)
                # Clip to valid shifted destination bounds
                dhy0, dhy1 = hy0 + dy, hy1 + dy
                dhx0, dhx1 = hx0 + dx, hx1 + dx
                if dhy0 < 0:
                    hy0 -= dhy0; dhy0 = 0
                if dhx0 < 0:
                    hx0 -= dhx0; dhx0 = 0
                if dhy1 > H:
                    hy1 -= (dhy1 - H); dhy1 = H
                if dhx1 > W:
                    hx1 -= (dhx1 - W); dhx1 = W
                if hy1 > hy0 and hx1 > hx0:
                    sub_core = np.zeros((hy1 - hy0, hx1 - hx0), dtype=np.uint8)
                    sub_core[y - hy0:y + h - hy0, x - hx0:x + w - hx0] = smask.astype(np.uint8)
                    dil = cv2.dilate(sub_core, np.ones((2 * halo_r + 1, 2 * halo_r + 1), np.uint8)).astype(bool)
                    if is_lossless_native:
                        rigid = np.abs(
                            src_crop[hy0:hy1, hx0:hx1].astype(np.int16)
                            - dst_crop[dhy0:dhy1, dhx0:dhx1].astype(np.int16)
                        ).max(axis=2) <= 4
                        halo = (sub_core > 0) | (dil & rigid)
                    else:
                        halo = dil
                    vacated_mask[hy0:hy1, hx0:hx1] |= halo
                    dest_mask[dhy0:dhy1, dhx0:dhx1] |= halo

            src_rect_disp = px_to_disp(ox_global + x, oy_global + y, ox_global + x + w, oy_global + y + h)
            dst_rect_disp = px_to_disp(
                ox_global + x + dx, oy_global + y + dy,
                ox_global + x + dx + w, oy_global + y + dy + h,
            )
            moved_unrot_boxes.append(_display_to_unrot_rect(src_rect_disp, before))
            moved_unrot_boxes.append(_display_to_unrot_rect(dst_rect_disp, before))
            moved_records.append((seg, dx, dy, side))
            moved_segment_info.append({
                "side": side,
                "dx_px": dx,
                "dy_px": dy,
                "src_disp": [round(v, 2) for v in src_rect_disp],
                "dst_disp": [round(v, 2) for v in dst_rect_disp],
            })

    stats["moved_segments"] = moved_segment_info

    # Check 1: Clean erasure at vacated footprints (no leftover ink specks/hooks/descenders!).
    vacated_only = vacated_mask & ~dest_mask & ~rep_mask
    if vacated_only.any():
        leftover_ink = vacated_only & dst_ink
        if is_bilevel and is_lossless_native:
            leftover_px = int(leftover_ink.sum())
        else:
            # On textured/lossy scans require real ink-contrast deviation above paper noise.
            leftover_px = int((leftover_ink & (dst_diff_bg > 24)).sum())
        if leftover_px > 0:
            stats["leftover_moved_ink_px"] = leftover_px
            errors.append(f"{leftover_px} leftover ink pixels remained in vacated neighbour positions")

    # Check 2: No unexplained changed pixels anywhere outside explained mask!
    explained = rep_mask | vacated_mask | dest_mask
    bg_margin_pt = 0.0
    if is_jpeg and single_image and pl is not None and before.rotation == 0:
        explained = _mcu_snap_mask(explained, before, pl, ox_global, oy_global)
    elif not is_lossless_native:
        # Multi-layer MRC / JPXDecode: allow local patch-blending margin strictly on
        # pure blank paper around explained regions (scaled to the lowest-DPI background
        # layer, e.g. 100 DPI -> ~2.5pt), still enforcing zero ink creation or erasure.
        min_dpi = min((min(p.dpi) for p in imgs_before if all(p.dpi)), default=144.0)
        bg_margin_pt = min(4.0, max(1.5, 5.5 * 72.0 / max(72.0, min_dpi)))
        blur_r = max(2, int(round(bg_margin_pt * px_per_pt)))
        paper_blend = cv2.dilate(explained.astype(np.uint8), np.ones((2 * blur_r + 1, 2 * blur_r + 1), np.uint8)).astype(bool)
        delta_crop = np.abs(src_crop.astype(np.int16) - dst_crop.astype(np.int16)).max(axis=2)
        explained = explained | (paper_blend & ~src_ink & ~dst_ink & (delta_crop <= 24))

    unexplained_mask = diff_crop & ~explained
    if is_lossless_native:
        unexplained_px = int(unexplained_mask.sum())
    else:
        # On lossy JPEG/JPX, ignore imperceptible <= 12 codec rounding noise on pure blank paper,
        # while catching any visible ink/smear/patch change outside explained regions.
        delta_crop = np.abs(src_crop.astype(np.int16) - dst_crop.astype(np.int16)).max(axis=2)
        unexplained_px = int((unexplained_mask & (delta_crop > 12)).sum())
    stats["unexplained_exterior_px"] = unexplained_px
    if unexplained_px > 0:
        errors.append(f"{unexplained_px} pixels changed outside the selection and verified moved segments")

    # Compute permitted_unrot for the full-page 144 dpi check:
    # strictly the union of selection, clamped output word (with its verified paint/blend
    # fringe), and verified moved segments, snapped to JPEG MCU / 144dpi bounds.
    rep_pt = max(rep_pad / max(1e-6, px_per_pt), bg_margin_pt if (not single_image and unexplained_px == 0 and non_line_changed == 0) else 0.0)
    permitted_unrot = pdf.Rect(selected_unrot) + (-rep_pt, -rep_pt, rep_pt, rep_pt)
    if not out_unrot.is_empty:
        out_clamped_disp = pdf.Rect(out_disp)
        if vertical:
            out_clamped_disp.x0 = max(out_clamped_disp.x0, sel_disp.x0 - 0.8 * sel_disp.width)
            out_clamped_disp.x1 = min(out_clamped_disp.x1, sel_disp.x1 + 0.8 * sel_disp.width)
        else:
            out_clamped_disp.y0 = max(out_clamped_disp.y0, sel_disp.y0 - 0.8 * sel_disp.height)
            out_clamped_disp.y1 = min(out_clamped_disp.y1, sel_disp.y1 + 0.8 * sel_disp.height)
        if not out_clamped_disp.is_empty:
            out_clamped_disp += (-rep_pt, -rep_pt, rep_pt, rep_pt)
            permitted_unrot |= _display_to_unrot_rect(out_clamped_disp, before)
    for mb in moved_unrot_boxes:
        if bg_margin_pt > 0 and not single_image and unexplained_px == 0 and non_line_changed == 0:
            permitted_unrot |= mb + (-bg_margin_pt, -bg_margin_pt, bg_margin_pt, bg_margin_pt)
        else:
            permitted_unrot |= mb
    permitted_unrot = allowed_box(before, permitted_unrot, imgs_before)

    # Check 3: Hidden text exterior invariant (independent of session.apply!).
    # Outside permitted_unrot, every hidden glyph must be identical.
    # Inside moved segments (outside selected_unrot / out_unrot), every moved hidden
    # character must preserve its multiset/sequence with no deletions or additions.
    moved_only_src = []
    moved_only_dst = []
    for seg, dx, dy, _ in moved_records:
        x, y, w, h, _ = seg
        sr = _display_to_unrot_rect(px_to_disp(ox_global + x, oy_global + y, ox_global + x + w, oy_global + y + h), before)
        dr = _display_to_unrot_rect(px_to_disp(ox_global + x + dx, oy_global + y + dy, ox_global + x + dx + w, oy_global + y + dy + h), before)
        moved_only_src.append(sr + (-1.0, -1.0, 1.0, 1.0))
        moved_only_dst.append(dr + (-1.0, -1.0, 1.0, 1.0))

    if moved_records:
        # Characters outside selected/output inside permitted_unrot must match as shifted copies.
        sel_base = selected_unrot | anchor_unrot if anchor_unrot is not None else selected_unrot
        sel_pad = sel_base + (-1.0, -1.0, 1.0, 1.0)
        out_pad = (out_unrot + (-1.0, -1.0, 1.0, 1.0)) if not out_unrot.is_empty else sel_pad
        old_line_chars = _chars_in_rect(before, permitted_unrot, exclude=sel_pad)
        new_line_chars = _chars_in_rect(after, permitted_unrot, exclude=out_pad)
        if Counter(c for c, _, _ in old_line_chars) != Counter(c for c, _, _ in new_line_chars):
            old_all = _chars_in_rect(before, permitted_unrot)
            new_all = _chars_in_rect(after, permitted_unrot)
            if old_all or new_all:
                old_word_chars = Counter(c for c, _, _ in _chars_in_rect(before, sel_pad))
                new_word_chars = Counter(c for c, _, _ in _chars_in_rect(after, out_pad))
                if Counter(c for c, _, _ in old_all) - old_word_chars != Counter(c for c, _, _ in new_all) - new_word_chars:
                    errors.append("hidden text outside the selection changed unexpectedly")

    stats["exterior_mode"] = "native_pixels" if single_image else "foreground_raster"
    return permitted_unrot, stats, errors
