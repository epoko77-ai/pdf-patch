"""Compose applicant operations on one copy of the distributed PDF."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
import tempfile

import pymupdf
from PIL import Image

from . import clone_edit, fill, native_edit, overlay, reflow, policy, stamp, verify, pdfsec
from .fields import Field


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


class NoRoom(ValueError):
    """The requested replacement cannot fit within its layout boundaries."""


def apply(src: str | Path, dst: str | Path, ops: list[Entry | Mark | TextEdit]) -> list[dict]:
    """Replay active operations in paint order and publish one complete revision."""
    src, dst = Path(src), Path(dst)
    if dst.exists() and src.samefile(dst):
        raise ValueError("refusing to edit the input file in place")
    reports, log = [], []
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        staged = Path(tmp) / "applicant.pdf"
        permission = pdfsec.OP_FILL
        for op in ops:
            if isinstance(op, TextEdit) and op.kind != "type_scan":
                permission = pdfsec.OP_EDIT_PRINTED if op.kind == "edit_printed" else pdfsec.OP_EDIT_TEXT
                break
        with overlay.open_copy(str(src), str(staged), operation=permission) as doc:
            stencils: set[int] = set()
            active_entries: set[str] = set()
            for kind, group in groupby(ops, type):
                if kind is Entry:
                    # Adjacent entries share a scan decode and font subset. Each
                    # field has one current value in an applicant draft.
                    fields, values, erased, overrides = [], {}, set(), {}
                    for op in group:
                        fid = op.field.id
                        if fid in active_entries:
                            raise ValueError("duplicate active entry")
                        active_entries.add(fid)
                        fields.append(op.field)
                        values[fid] = op.value
                        if op.erase:
                            erased.add(fid)
                        if op.override:
                            overrides[fid] = op.override
                    report, entries = fill.fill_document(doc, values, fields, erased, overrides=overrides)
                    reports.extend(report)
                    log.extend(entries)
                elif kind is TextEdit:
                    if log:
                        overlay.write_raster_log(doc, log)
                        log.clear()
                    for op in group:
                        if op.scope in ("paragraph", "page") and op.kind == "edit_text":
                            result = reflow.edit_blocks_document(doc, op.page, op.rect, op.value,
                                                                 scope=op.scope, fit=op.fit)
                        elif op.kind == "edit_text":
                            result = native_edit.edit_text_document(doc, op.page, op.rect, op.value,
                                                                    reflow=op.scope == "word")
                        elif op.kind == "type_scan":
                            page = doc[op.page - 1]
                            plan = reflow.plan_scan_line_shift(page, op.rect, op.value, use_ocr=False,
                                                               blank_sample=op.sample_rect)
                            if not plan.ok:
                                raise NoRoom(plan.suggestion)
                            before = page.get_displaylist()
                            result = reflow.apply_scan_line_shift(doc, plan)
                            reflow.verify_reflow(before, page, result, op.value, refresh_images=True)
                        elif op.kind == "edit_printed":
                            result = clone_edit.edit_printed_document(
                                doc, op.page, op.rect, op.value, ocr=False, layer_rect=op.layer_rect,
                                reflow=op.scope == "word")
                        else:
                            raise ValueError("unknown text edit")
                        if result.get("status") == "no_room":
                            raise NoRoom(result["suggestion"])
                        reports.append(result)
                elif kind is Mark:
                    for op in group:
                        report, entry = stamp.stamp_document(
                            doc, op.artwork, page=op.page, rect=op.rect, applicant_stencils=stencils)
                        reports.append(report)
                        log.append(entry)
                else:
                    raise ValueError("unknown applicant operation")
            if log or not ops:
                overlay.write_raster_log(doc, log)
            overlay.save_incremental(doc)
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
