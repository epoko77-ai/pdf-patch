"""Scan writer dispatch (R40, owned by implementer A).

Moved verbatim from session.py (``_calibrated_scan_word`` and the ``edit_printed`` writer cascade) so that the
choice of scan writer lives with the writer core and session.py only stages, gates and publishes.
``_hidden_strip_chars`` and ``_flat_dark_scan`` are copies of the session helpers of the same name (session.py
keeps its own copies for its other callers).
"""
from __future__ import annotations

import numpy as np
import pymupdf

from . import clone_edit, inspector, reflow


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


def _calibrated_scan_word(page: pymupdf.Page, op, layer_rect) -> dict | None:
    """Use a measured scan line for stationary JPEG edits or type on a flat dark panel."""
    if op.scope != "word" or not op.value.strip():
        return None
    box = pymupdf.Rect(op.rect) * page.rotation_matrix
    images = page.get_images()
    if box.width < box.height or len(images) != 1 or images[0][1] or images[0][4] != 8:
        return None
    local = clone_edit.needs_local_scan_edit(page, op.rect)
    if not local and images[0][8] != "DCTDecode":
        return None
    if local and layer_rect is not None:
        original = _hidden_strip_chars(page, pymupdf.Rect(layer_rect))
        retained = len(op.value) == len(original) and any(a == b for a, b in zip(original, op.value))
        if len(op.value) > len(original) or retained:
            # Retain surviving glyphs and let the clone engine bound any
            # suffix push against independent lettering on the same baseline.
            return None
    if not local and layer_rect is None and op.line_style:
        source = op.line_style.get("text") or ""
        samples = op.line_style.get("samples") or []
        if (len(source) == len(op.value) >= 3 and source.isascii() and source.isalnum()
                and sum(a != b for a, b in zip(source, op.value)) == 1 and samples
                and samples[0]["stroke"] >= .15*samples[0]["height"]):
            # Retain heavy ornamental print when only one letter changes.
            # A whole-word font approximation discards its original outlines.
            return None
    try:
        plan = reflow.plan_scan_line_shift(page, op.rect, op.value, use_ocr=False, layer_rect=layer_rect)
    except (ValueError, RuntimeError, NotImplementedError):
        return None
    if not plan.ok or plan.font_scale != 1:
        return None
    if local:
        if layer_rect is None or any(s.visibility == "visible" for s in inspector.text_spans(page)):
            return None
        if not _flat_dark_scan(page, plan.affected_rect_unrot, printed=True):
            return None
    elif plan.shift_px or plan.clusters:
        return None
    before = page.get_displaylist()
    result = reflow.apply_scan_line_shift(page.parent, plan, layer_rect=layer_rect)
    reflow.verify_reflow(before, page, result, op.value, refresh_images=True)
    return result


def edit_scan(doc: pymupdf.Document, op, layer_rect, spelling: str | None) -> dict:
    """Edit printed text on a scan for one ``edit_printed`` operation; returns the writer report."""
    page = doc[op.page-1]
    edit_rect = op.rect
    box = pymupdf.Rect(edit_rect) * page.rotation_matrix
    result = _calibrated_scan_word(page, op, layer_rect)
    if result is None and op.scope == "word" and layer_rect is not None and box.width >= box.height:
        # The optical word and the hidden text strip have distinct
        # bounds. Preserve the neighbouring print whenever it fits.
        result = clone_edit.edit_printed_document(
            doc, op.page, edit_rect, op.value, ocr=False, layer_rect=layer_rect,
            enforce_room=True)
        if result.get("status") == "no_room" and not clone_edit.needs_local_scan_edit(page, edit_rect):
            before = page.get_displaylist()
            result = reflow.edit_scan_document(doc, op.page, edit_rect, op.value, use_ocr=False,
                                               layer_rect=layer_rect, min_scale_x=clone_edit.MIN_CONDENSE_X,
                                               spelling=spelling)
            if result.get("status") != "no_room":
                reflow.verify_reflow(before, page, result, op.value, refresh_images=True)
    elif result is None:
        result = clone_edit.edit_printed_document(
            doc, op.page, edit_rect, op.value, ocr=False, layer_rect=layer_rect,
            reflow=op.scope == "word", source_word=spelling)
    return result
