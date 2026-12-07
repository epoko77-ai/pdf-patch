"""Dispatch a scan edit from the properties of the selected placement and run."""
from __future__ import annotations

import pymupdf

from . import clone_edit, ocr_donors, reflow


def full_size_line(doc, page_number, rect, value, source_word, layer_rect, font_class, use_ocr):
    """Preflight a complete line move before condensing a retained word."""
    page = doc[page_number-1]
    if clone_edit.needs_local_scan_edit(page, rect):
        return None
    try:
        plan = reflow.plan_scan_line_shift(page, rect, value, use_ocr=use_ocr,
                                           layer_rect=layer_rect, font_class=font_class,
                                           min_scale_x=1., spelling=source_word)
        if not plan.ok or plan.font_scale < 1. or plan.scale_x < 1.:
            return None
        # A proposed word box can still collide with a connected source stroke.
        # Exercise the native compositor and read back the trial before touching
        # the caller's incremental revision, which may contain earlier edits.
        with pymupdf.open(stream=doc.tobytes(), filetype="pdf") as trial:
            before = trial[page_number-1].get_displaylist()
            result = reflow.apply_scan_line_shift(trial, plan, layer_rect=layer_rect)
            reflow.verify_reflow(before, trial[page_number-1], result, value, refresh_images=True,
                                 allow_identity=clone_edit._redraw_identity(value, source_word))
            clone_edit._direct_gate(trial, result)
            if result["scan_gate"]["failures"]:
                return None
    except ValueError:
        return None
    return reflow.apply_scan_line_shift(doc, plan, layer_rect=layer_rect)


@clone_edit._scan_operation
@ocr_donors.at_apply
def edit_scan(doc: pymupdf.Document, op, layer_rect, spelling: str | None, *, force_redraw: tuple[int, ...] = ()) -> dict:
    """Edit one printed run. Tests can request a stock redraw of one replacement grapheme."""
    if not force_redraw and clone_edit._redraw_probe.get() is None:
        return _edit_scan(doc, op, layer_rect, spelling)
    probe = None
    if force_redraw:
        if len(force_redraw) != 1:
            raise ValueError("force_redraw requires one printed grapheme index")
        k, = force_redraw
        chars = clone_edit.scan_synth.graphemes(op.value)
        if type(k) is not int or not 0 <= k < len(chars) or chars[k].isspace():
            raise ValueError("force_redraw requires an index of a printed replacement grapheme")
        probe = clone_edit._RedrawProbe(doc, k)
    token = clone_edit._redraw_probe.set(probe)
    try:
        report = _edit_scan(doc, op, layer_rect, spelling)
        if probe is not None and report.get("status") != "no_room":
            if probe.payload is None:
                raise clone_edit.ScanRefusal("ambiguous_target", {"reason": "rsr_source_cell_unlocated"})
            report["rsr"] = probe.payload
        return report
    finally:
        clone_edit._redraw_probe.reset(token)


def _edit_scan(doc, op, layer_rect, spelling):
    page = doc[op.page-1]
    edit_rect = op.rect
    preflight_failed = False
    if op.scope == "word" and not clone_edit.needs_local_scan_edit(page, edit_rect):
        try:
            plan = reflow.plan_scan_line_shift(page, edit_rect, op.value, use_ocr=False, layer_rect=layer_rect,
                                               min_scale_x=clone_edit.MIN_CONDENSE_X, spelling=spelling, ruled_only=True)
        except clone_edit.ScanRefusal:
            raise
        except ValueError:
            preflight_failed = True
            plan = None
        if plan is not None and plan.ok and plan.right_bound_kind == "cell_rule" and (plan.font_scale < 1 or plan.retained_room):
            before = page.get_displaylist()
            report = reflow.apply_scan_line_shift(doc, plan, layer_rect=layer_rect)
            reflow.verify_reflow(before, page, report, op.value, refresh_images=True,
                                 allow_identity=clone_edit._redraw_identity(op.value, spelling))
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
