"""Compose applicant operations on one copy of the distributed PDF."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import groupby
import math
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
    mask_key: str | None = None
    orig_mask: int = 0
    mask_work: int = 0
    regions: set[PixelRect] = field(default_factory=set)
    mask_regions: set[PixelRect] = field(default_factory=set)

    def finish(self, doc: pymupdf.Document) -> None:
        # Both images use the original Do's CTM and full sample grid. A mask
        # also avoids renderer-dependent resampling of a clipped subimage.
        if self.mask_key is not None and self.orig_mask and self.mask_work:
            if not self.regions and not self.mask_regions:
                doc.xref_set_key(self.form, "Resources/XObject/PdfPatchOriginal", f"{self.original} 0 R")
                doc.update_stream(self.form, b"/PdfPatchOriginal Do\n")
                return
            m_pixels = overlay.decode_pixels(doc, self.mask_work)
            mh, mw = m_pixels.shape[:2]
            is_stencil = self.mask_key == "Mask" and doc.xref_get_key(self.orig_mask, "ImageMask")[1] == "true"
            transparent_val = 255 if is_stencil else 0
            region_mask = np.zeros((mh, mw), dtype=bool)
            for r in self.regions:
                mx0 = max(0, int(math.floor(r.x0 * mw / max(self.width, 1))) - 1)
                my0 = max(0, int(math.floor(r.y0 * mh / max(self.height, 1))) - 1)
                mx1 = min(mw, int(math.ceil(r.x1 * mw / max(self.width, 1))) + 1)
                my1 = min(mh, int(math.ceil(r.y1 * mh / max(self.height, 1))) + 1)
                if mx1 > mx0 and my1 > my0:
                    region_mask[my0:my1, mx0:mx1] = True
            for mr in self.mask_regions:
                mx0 = max(0, mr.x0)
                my0 = max(0, mr.y0)
                mx1 = min(mw, mr.x1)
                my1 = min(mh, mr.y1)
                if mx1 > mx0 and my1 > my0:
                    region_mask[my0:my1, mx0:mx1] = True
            m_patch = np.full_like(m_pixels, transparent_val)
            m_patch[region_mask] = m_pixels[region_mask]
            overlay.reencode_in_place(doc, self.orig_mask, m_patch, target_xref=self.mask_work)
            doc.xref_set_key(self.image, self.mask_key, f"{self.mask_work} 0 R")

            orig_ref = self.original
            m_orig_src = overlay.decode_pixels(doc, self.orig_mask)
            if bool((np.any(m_orig_src != transparent_val, axis=2) & region_mask).any()):
                orig_ref = overlay.clone_stream_object(doc, self.original)
                m_orig = m_orig_src.copy()
                m_orig[region_mask] = transparent_val
                m_orig_xref = overlay.clone_stream_object(doc, self.orig_mask)
                overlay.reencode_in_place(doc, self.orig_mask, m_orig, target_xref=m_orig_xref)
                doc.xref_set_key(orig_ref, self.mask_key, f"{m_orig_xref} 0 R")
            doc.xref_set_key(self.form, "Resources/XObject/PdfPatchOriginal", f"{orig_ref} 0 R")
            doc.update_stream(self.form, _JPX_PAINT)
            return

        if not self.regions and not self.prior_mask:
            doc.xref_set_key(self.form, "Resources/XObject/PdfPatchOriginal", f"{self.original} 0 R")
            doc.update_stream(self.form, b"/PdfPatchOriginal Do\n")
            return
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


def _jpx_source(
    doc: pymupdf.Document, image: tuple, scan_edit: bool
) -> tuple[int, int, int, str | None, int] | None:
    """Identify an opaque or masked JPX or reopen a unit-square Form written by finish()."""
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
        return owner, int(ref.split()[0]), smask, None, 0
    elif scan_edit and encoding == "JPXDecode":
        if (doc.xref_get_key(xref, "SMaskInData")[1] not in ("null", "0")
                or doc.xref_get_key(xref, "ImageMask")[1] == "true"):
            return None
        sm_kind, sm_val = doc.xref_get_key(xref, "SMask")
        mk_kind, mk_val = doc.xref_get_key(xref, "Mask")
        if sm_kind == "null" and mk_kind == "null":
            return xref, xref, 0, None, 0
        if sm_kind == "xref" and mk_kind == "null":
            return xref, xref, 0, "SMask", int(sm_val.split()[0])
        if mk_kind == "xref" and sm_kind == "null":
            return xref, xref, 0, "Mask", int(mk_val.split()[0])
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
        staged_owners = set()
        for rect, scan_edit in selections:
            box = pymupdf.Rect(rect)
            hits = [p for p in reversed(drawn) if p.bbox.intersects(box)]
            if not scan_edit:
                hits = hits[:1]
            for pl in hits:
                if pl.xref in staged or pl.xref not in images:
                    continue
                if images[pl.xref][9] in staged_owners:
                    continue
                source = _jpx_source(doc, images[pl.xref], scan_edit)
                if source is None:
                    continue
                owner, original, prior_mask, mask_key, orig_mask = source
                pixels = overlay.clone_stream_object(doc, pl.xref)
                mask_work = 0
                if prior_mask:
                    doc.xref_set_key(pixels, "SMask", "null")
                elif mask_key and orig_mask:
                    mask_work = overlay.clone_stream_object(doc, orig_mask)
                    doc.xref_set_key(pixels, mask_key, f"{mask_work} 0 R")
                form = overlay.new_stream_object(doc,
                    "<< /Type/XObject /Subtype/Form /BBox[0 0 1 1] "
                    f"/Resources<< /XObject<< /PdfPatchPixels {pixels} 0 R >> >> >>", b"/PdfPatchPixels Do")
                if not overlay.repoint_page_image(doc, page, owner, form):
                    raise ValueError("could not isolate the JPEG 2000 scan")
                staged.add(pl.xref)
                staged.add(original)
                if owner != pl.xref:
                    staged_owners.add(owner)
                writes.append(_JpxWrite(
                    form, original, pixels, pl.width, pl.height, prior_mask,
                    mask_key=mask_key, orig_mask=orig_mask, mask_work=mask_work,
                ))
    return writes


def _record_jpx_write(doc: pymupdf.Document, writes: list[_JpxWrite]) -> None:
    # changed_region describes the most recent write. Keep separate clips for
    # successive operations, including stamps and groups of adjacent fields.
    for write in writes:
        write.regions.update(overlay.changed_region(write.image, doc=doc))
        if write.mask_work:
            write.mask_regions.update(overlay.changed_region(write.mask_work, doc=doc))


def _align_hidden_word_rect(
    page: pymupdf.Page, rect: list[float], layer_rect: list[float] | None
) -> list[float]:
    """Snap a single-word scan selection to its exact matching PDF hidden-layer word box.

    Prevents 1-3 pt vertical discrepancies between full-page OCR boxes and the PDF's own
    hidden-layer word box from planning a different suffix-shift band on the scan line,
    while leaving true sub-word optical slices of coarse multi-word PDF lines untouched.
    """
    if layer_rect is None:
        return rect
    r = pymupdf.Rect(rect)
    lr = pymupdf.Rect(layer_rect)
    if r.is_empty or lr.is_empty:
        return rect
    center = (lr.tl + lr.br) / 2
    best: tuple[float, pymupdf.Rect] | None = None
    for w in page.get_text("words"):
        wr = pymupdf.Rect(w[:4])
        if wr.is_empty or not wr.contains(center):
            continue
        ov_x = max(0.0, min(r.x1, wr.x1) - max(r.x0, wr.x0))
        union_x = max(r.x1, wr.x1) - min(r.x0, wr.x0)
        h_iou = ov_x / max(union_x, 1e-6)
        if (
            h_iou >= 0.75
            and abs(r.y0 - wr.y0) <= max(4.0, 0.5 * wr.height)
            and abs(r.y1 - wr.y1) <= max(4.0, 0.5 * wr.height)
        ):
            if best is None or h_iou > best[0]:
                best = (h_iou, wr)
    return list(best[1]) if best is not None else rect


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
                            edit_rect = (
                                _align_hidden_word_rect(page, op.rect, op.layer_rect)
                                if op.scope == "word" and op.layer_rect is not None
                                else op.rect
                            )
                            box = pymupdf.Rect(edit_rect) * page.rotation_matrix
                            if op.scope == "word" and op.layer_rect is not None and box.width >= box.height:
                                # This selection identifies a substring of an OCR show.
                                # Preserve its reading order along with the neighbouring ink.
                                before = page.get_displaylist()
                                result = reflow.edit_scan_document(doc, op.page, edit_rect, op.value, use_ocr=False,
                                                                   layer_rect=op.layer_rect, min_scale_x=.8)
                                if result.get("status") == "no_room":
                                    # Line shift refused at 80% scale: fit strictly inside edit_rect
                                    # via clone_edit's extended spacing/condense/size chain.
                                    result = clone_edit.edit_printed_document(
                                        doc, op.page, edit_rect, op.value, ocr=False, layer_rect=op.layer_rect,
                                        reflow=False, enforce_room=True)
                                else:
                                    reflow.verify_reflow(before, page, result, op.value, refresh_images=True)
                            else:
                                result = clone_edit.edit_printed_document(
                                    doc, op.page, edit_rect, op.value, ocr=False, layer_rect=op.layer_rect,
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
