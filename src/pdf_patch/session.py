"""Compose applicant operations on one copy of the distributed PDF."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import groupby
from pathlib import Path
import tempfile

import numpy as np
import pymupdf
from PIL import Image

from . import clone_edit, fill, native_edit, overlay, reflow, policy, stamp, verify, pdfsec
from .fields import Field
from .geometry import PixelRect, placements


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
    regions: set[PixelRect] = field(default_factory=set)

    def finish(self, doc: pymupdf.Document) -> None:
        # Both images use the original Do's CTM and full sample grid. A mask
        # also avoids renderer-dependent resampling of a clipped subimage.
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
        doc.xref_set_key(self.form, "Resources/XObject/PdfPatchOriginal", f"{self.original} 0 R")
        doc.update_stream(self.form, _JPX_PAINT)


def _jpx_source(doc: pymupdf.Document, image: tuple, scan_edit: bool) -> tuple[int, int, int] | None:
    """Identify an opaque JPX or reopen a unit-square Form written by finish()."""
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
        return owner, int(ref.split()[0]), smask
    elif scan_edit and encoding == "JPXDecode" and not smask:
        if (doc.xref_get_key(xref, "Mask")[0] == "null"
                and doc.xref_get_key(xref, "SMaskInData")[1] in ("null", "0")
                and doc.xref_get_key(xref, "ImageMask")[1] != "true"):
            return xref, xref, 0
    return None


def _stage_jpx(doc: pymupdf.Document, ops: list[Entry | Mark | TextEdit]) -> list[_JpxWrite]:
    """Give the ordinary scan writer a private image at the original paint position."""
    targets = {}
    for op in ops:
        if isinstance(op, Entry):
            targets.setdefault(op.field.page, []).append((op.field.rect, False))
        elif isinstance(op, Mark):
            targets.setdefault(op.page, []).append((op.rect, False))
        elif isinstance(op, TextEdit) and op.kind in ("edit_printed", "type_scan"):
            targets.setdefault(op.page, []).append((op.rect, True))
    writes = []
    for number, selections in targets.items():
        page = doc[number - 1]
        images = {i[0]: i for i in page.get_images(full=True) if i[8] == "JPXDecode" or i[7] == "PdfPatchPixels"}
        if not images:
            continue
        drawn = placements(page)
        staged = set()
        for rect, scan_edit in selections:
            box = pymupdf.Rect(rect)
            top = next((p for p in reversed(drawn) if p.bbox.intersects(box)), None)
            if not top or top.xref in staged or top.xref not in images:
                continue
            source = _jpx_source(doc, images[top.xref], scan_edit)
            if source is None:
                continue
            owner, original, prior_mask = source
            pixels = overlay.clone_stream_object(doc, top.xref)
            if prior_mask:
                doc.xref_set_key(pixels, "SMask", "null")
            form = overlay.new_stream_object(doc,
                "<< /Type/XObject /Subtype/Form /BBox[0 0 1 1] "
                f"/Resources<< /XObject<< /PdfPatchPixels {pixels} 0 R >> >> >>", b"/PdfPatchPixels Do")
            if not overlay.repoint_page_image(doc, page, owner, form):
                raise ValueError("could not isolate the JPEG 2000 scan")
            staged.add(top.xref)
            writes.append(_JpxWrite(form, original, pixels, top.width, top.height, prior_mask))
    return writes


def _record_jpx_write(doc: pymupdf.Document, writes: list[_JpxWrite]) -> None:
    # changed_region describes the most recent write. Keep separate clips for
    # successive operations, including stamps and groups of adjacent fields.
    for write in writes:
        write.regions.update(overlay.changed_region(write.image, doc=doc))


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
            jpx = _stage_jpx(doc, ops)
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
                    _record_jpx_write(doc, jpx)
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
                                                               blank_sample=op.sample_rect, blank_bounds=op.blank_bounds)
                            if not plan.ok:
                                raise NoRoom(plan.suggestion, extra_width_pt=plan.overflow_pt)
                            before = page.get_displaylist()
                            result = reflow.apply_scan_line_shift(doc, plan)
                            reflow.verify_reflow(before, page, result, op.value, refresh_images=True)
                        elif op.kind == "edit_printed":
                            page = doc[op.page-1]
                            box = pymupdf.Rect(op.rect) * page.rotation_matrix
                            if op.scope == "word" and op.layer_rect is not None and box.width >= box.height:
                                # This selection identifies a substring of an OCR show.
                                # Preserve its reading order along with the neighbouring ink.
                                before = page.get_displaylist()
                                result = reflow.edit_scan_document(doc, op.page, op.rect, op.value, use_ocr=False,
                                                                   layer_rect=op.layer_rect, min_scale_x=.8)
                                reflow.verify_reflow(before, page, result, op.value, refresh_images=True)
                            else:
                                result = clone_edit.edit_printed_document(
                                    doc, op.page, op.rect, op.value, ocr=False, layer_rect=op.layer_rect,
                                    reflow=op.scope == "word")
                        else:
                            raise ValueError("unknown text edit")
                        if result.get("status") == "no_room":
                            raise NoRoom(result["suggestion"], extra_width_pt=result.get("extra_width_pt", 0.),
                                         extra_height_pt=result.get("extra_height_pt", 0.))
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
