"""Dispatch a scan edit from the properties of the selected placement and run."""
from __future__ import annotations

import pymupdf

from . import clone_edit, reflow


def _calibrated_scan_word(page: pymupdf.Page, op, layer_rect) -> dict | None:
    """Use the stationary JPEG fitter on a uniform, light writing surface."""
    if op.scope != "word" or not op.value.strip():
        return None
    box = pymupdf.Rect(op.rect) * page.rotation_matrix
    imgs = clone_edit._clicked_stack(clone_edit.placements(page), op.rect)
    if not imgs or box.width < box.height:
        return None
    _, target, _, _, _, is_mask, _ = clone_edit._resolve_scan_placement(page.parent, imgs)
    stock = clone_edit._jpeg_parts(page.parent, target.xref)
    xref = stock[0] if stock else target.xref
    if (is_mask or clone_edit.needs_local_scan_edit(page, op.rect)
            or "DCTDecode" not in page.parent.xref_get_key(xref, "Filter")[1]):
        return None
    try:
        plan = reflow.plan_scan_line_shift(page, op.rect, op.value, use_ocr=False, layer_rect=layer_rect)
    except clone_edit.ScanRefusal:
        raise
    except (ValueError, RuntimeError, NotImplementedError):
        return None
    if not plan.ok or plan.font_scale != 1:
        return None
    if plan.shift_px or plan.clusters:
        return None
    before = page.get_displaylist()
    result = reflow.apply_scan_line_shift(page.parent, plan, layer_rect=layer_rect)
    reflow.verify_reflow(before, page, result, op.value, refresh_images=True)
    return result


@clone_edit._scan_operation
def edit_scan(doc: pymupdf.Document, op, layer_rect, spelling: str | None) -> dict:
    """Edit printed text on a scan for one ``edit_printed`` operation; returns the writer report."""
    page = doc[op.page-1]
    edit_rect = op.rect
    result = _calibrated_scan_word(page, op, layer_rect)
    if result is not None:
        return result
    preflight_failed = False
    if op.scope == "word" and not clone_edit.needs_local_scan_edit(page, edit_rect):
        try:
            plan = reflow.plan_scan_line_shift(page, edit_rect, op.value, use_ocr=False, layer_rect=layer_rect,
                                               min_scale_x=clone_edit.MIN_CONDENSE_X, spelling=spelling)
        except clone_edit.ScanRefusal:
            raise
        except ValueError:
            preflight_failed = True
            plan = None
        if plan is not None and plan.ok and plan.right_bound_kind == "cell_rule" and plan.font_scale < 1:
            before = page.get_displaylist()
            report = reflow.apply_scan_line_shift(doc, plan, layer_rect=layer_rect)
            reflow.verify_reflow(before, page, report, op.value, refresh_images=True)
            return report
    try:
        return clone_edit.edit_printed_document(doc, op.page, edit_rect, op.value, ocr=False,
                                                layer_rect=layer_rect, reflow=op.scope == "word",
                                                source_word=spelling)
    except clone_edit.ScanRefusal:
        raise
    except ValueError as exc:
        if preflight_failed or str(exc) == "hidden text selection does not match the printed run":
            raise clone_edit.ScanRefusal("ambiguous_target", {"reason": "selection_mismatch"}) from exc
        raise
