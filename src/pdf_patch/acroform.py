"""Export detected blanks as editable PDF text fields and checkboxes."""

from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
from math import isfinite
from pathlib import Path

import pymupdf
from pymupdf import mupdf

from . import fonts, overlay, provenance, pdfsec
from .fields import Field, detect_fields, is_unit_token
from .geometry import rect_to_displayed


def _array(owner: mupdf.PdfObj, key: str) -> mupdf.PdfObj:
    """Give the owner its own array before appending to possibly shared references."""
    array = owner.pdf_dict_gets(key)
    if array.pdf_is_null():
        return owner.pdf_dict_put_array(mupdf.pdf_new_name(key), 1)
    if not array.pdf_is_array():
        raise ValueError(f"invalid PDF /{key} array")
    if array.pdf_is_indirect():
        array = array.pdf_copy_array()
        owner.pdf_dict_puts(key, array)
    return array


def _field_name(field: Field, used: set[str]) -> str:
    label, context = field.label.strip(), field.context.strip()
    if context and context != label and (is_unit_token(label) or label in used):
        label = f"{context} {label}".strip()
    # A period separates components of a hierarchical PDF field name.
    base = " ".join((label or context or field.id).split()).replace(".", "．") or "Field"
    name = base
    index = 1
    while name in used:
        index += 1
        name = f"{base} ({index})"
    used.add(name)
    return name


def _form_font(pdf: mupdf.PdfDocument, acro: mupdf.PdfObj) -> tuple[str, int]:
    """Embed a single input repertoire for all future values, including rare names."""
    source = Path(__file__).parent / "assets" / "fonts" / "NanumGothic-Regular.ttf"
    ranges = (range(0x20, 0x7F), range(0x3131, 0x318F), range(0xAC00, 0xD7A4))
    chars = "".join(chr(c) for block in ranges for c in block) + "₩·“”‘’–—"
    digest = sha256(source.read_bytes() + chars.encode()).digest()
    tag = "".join(chr(65 + n % 26) for n in digest[:6])
    base = f"{tag}+NanumGothic"
    alias = "PPNanum"
    index = 1
    while not (existing := acro.pdf_dict_getp(f"DR/Font/{alias}")).pdf_is_null():
        if existing.pdf_is_indirect() and existing.pdf_dict_gets("BaseFont").pdf_to_name() == base:
            return alias, existing.pdf_to_num()
        index += 1
        alias = f"PPNanum{index}"
    font = fonts.subset_font(str(source), chars)
    ref = mupdf.pdf_add_cid_font(pdf, font.this)
    descendant = ref.pdf_dict_gets("DescendantFonts").pdf_array_get(0)
    ps_name = mupdf.pdf_new_name(base)
    ref.pdf_dict_puts("BaseFont", ps_name)
    descendant.pdf_dict_puts("BaseFont", ps_name)
    descendant.pdf_dict_gets("FontDescriptor").pdf_dict_puts("FontName", ps_name)
    acro.pdf_dict_putp(f"DR/Font/{alias}", ref)
    if acro.pdf_dict_gets("DA").pdf_is_null():
        acro.pdf_dict_puts("DA", mupdf.pdf_new_text_string(f"/{alias} 10 Tf 0 g"))
    return alias, ref.pdf_to_num()


def _appearance(doc: pymupdf.Document, width: float, height: float, rotation: int,
                content: bytes, resources: str = "<<>>") -> int:
    # /MK/R is counterclockwise in PDF user space. The page's /Rotate is clockwise.
    matrix = {0: "1 0 0 1", 90: "0 1 -1 0", 180: "-1 0 0 -1", 270: "0 -1 1 0"}[rotation]
    obj = (f"<</Type /XObject /Subtype /Form /BBox [0 0 {width:.6f} {height:.6f}] "
           f"/Matrix [{matrix} 0 0] /Resources {resources}>>")
    return overlay.new_stream_object(doc, obj, content)


def _widget(doc: pymupdf.Document, page: pymupdf.Page, field: Field, name: str,
            to_pdf: mupdf.FzMatrix, font: tuple[str, int] | None) -> int:
    """Write a merged field/widget directly so PyMuPDF does not replace the /DA font."""
    displayed = rect_to_displayed(page, field.rect)
    rect = mupdf.fz_transform_rect(mupdf.FzRect(*displayed), to_pdf)
    rotation = page.rotation
    if field.kind == "checkbox":
        off = _appearance(doc, 1, 1, rotation, b"q Q")
        on = _appearance(doc, 1, 1, rotation, b"q 0 G 0.1 w 1 J 1 j .15 .5 m .42 .2 l .87 .84 l S Q")
        attrs = f"/FT /Btn /V /Off /AS /Off /AP <</N <</Off {off} 0 R /Yes {on} 0 R>>>>"
    else:
        assert font is not None
        alias, font_xref = font
        size_pt = field.style.get("size_pt")
        size = 10.0 if size_pt is None else float(size_pt)
        if not isfinite(size) or size < 0:
            raise ValueError(f"invalid font size for {field.id!r}")
        align = field.style.get("align") or ("center" if field.kind == "gap" else "left")
        quadding = {"center": 1, "right": 2}.get(align, 0)
        # A short padded table row is usually a single entry, even with small type.
        multiline = displayed.height >= max(32, 2.5 * size)
        flags = pymupdf.PDF_TX_FIELD_IS_MULTILINE if multiline else 0
        units = to_pdf.fz_matrix_expansion()
        resources = f"<</Font <</{alias} {font_xref} 0 R>>>>"
        ap = _appearance(doc, displayed.width * units, displayed.height * units, rotation,
                         b"/Tx BMC q Q EMC", resources)
        attrs = (f"/FT /Tx /Ff {flags} /Q {quadding} /DA (/{alias} {size * units:.6f} Tf 0 g) "
                 f"/AP <</N {ap} 0 R>>")
    # Use PDF text strings even when labels contain parentheses, backslashes or Korean.
    xref = doc.get_new_xref()
    doc.update_object(xref, f"<</Type /Annot /Subtype /Widget /P {page.xref} 0 R /F 4 "
                      f"/Rect [{rect.x0:.6f} {rect.y0:.6f} {rect.x1:.6f} {rect.y1:.6f}] "
                      f"/Border [0 0 0] /MK <</R {rotation}>> /T {pymupdf.get_pdf_str(name)} "
                      f"/TU {pymupdf.get_pdf_str(field.label)} {attrs}>>")
    return xref


def make_fillable(src: str, dst: str, fields: list[Field] | None = None, *, ocr: bool = False) -> dict:
    """Append blank AcroForm widgets and return created/skipped counts and field records.

    Existing widgets at the requested rectangles keep their names, types and values.
    """
    created, skipped, log = [], [], []
    with overlay.open_copy(src, dst, operation=pdfsec.OP_ANNOTATE) as doc:
        if fields is None:
            fields = [f for pno in range(doc.page_count) for f in detect_fields(doc, pno, ocr=ocr)]
        pages = defaultdict(list)
        for field in fields:
            if not 1 <= field.page <= doc.page_count:
                raise ValueError(f"page out of range for {field.id!r}")
            if field.kind not in ("cell", "gap", "underline", "free", "checkbox"):
                raise ValueError(f"unknown field kind {field.kind!r}")
            rect = pymupdf.Rect(field.rect)
            if rect.is_empty or rect.is_infinite or not all(map(isfinite, field.rect)):
                raise ValueError(f"invalid field rectangle for {field.id!r}")
            pages[field.page].append(field)

        pdf = mupdf.pdf_document_from_fz_document(doc.this)
        root = pdf.pdf_trailer().pdf_dict_gets("Root")
        acro = root.pdf_dict_gets("AcroForm")
        roots = acro.pdf_dict_gets("Fields")
        used = {roots.pdf_array_get(i).pdf_dict_gets("T").pdf_to_text_string()
                for i in range(roots.pdf_array_len())}
        font = None
        for pno, group in pages.items():
            page = doc[pno - 1]
            obj = pdf.pdf_lookup_page_obj(pno - 1)
            # This transform includes /Rotate, the actual crop origin and /UserUnit.
            ctm = mupdf.FzMatrix()
            mupdf.pdf_page_obj_transform(obj, mupdf.FzRect(), ctm)
            to_pdf = ctm.fz_invert_matrix()
            existing = [(w.rect, w.field_name) for w in page.widgets()]
            for field in group:
                match = next((name for rect, name in existing
                              if max(abs(a - b) for a, b in zip(rect, field.rect)) < 0.1), None)
                if match is not None:
                    skipped.append({"id": field.id, "page": pno, "name": match})
                    continue
                if acro.pdf_is_null():
                    acro = mupdf.pdf_add_new_dict(pdf, 4)
                    root.pdf_dict_puts("AcroForm", acro)
                if acro.pdf_dict_gets("NeedAppearances").pdf_is_null():
                    acro.pdf_dict_puts("NeedAppearances", mupdf.PDF_FALSE)
                if font is None and field.kind != "checkbox":
                    font = _form_font(pdf, acro)
                name = _field_name(field, used)
                xref = _widget(doc, page, field, name, to_pdf, font)
                widget = mupdf.pdf_new_indirect(pdf, xref, 0)
                _array(acro, "Fields").pdf_array_push(widget)
                _array(obj, "Annots").pdf_array_push(widget)
                existing.append((pymupdf.Rect(field.rect), name))
                created.append({"id": field.id, "page": pno, "kind": field.kind, "name": name})
                log.append(provenance.log_entry(page=pno, rect=field.rect, mode="make-fillable"))
        if log:
            provenance.write_log(doc, log)
        overlay.save_incremental(doc)
    return {"created": len(created), "skipped": len(skipped), "fields": created, "existing": skipped}
