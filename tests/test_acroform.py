"""Interoperability tests for exported AcroForms, including real form-fill events."""

from contextlib import closing
from io import BytesIO
from pathlib import Path

import numpy as np
import pymupdf as pdf
import pypdfium2 as pdfium
import pypdfium2.raw as raw
import pytest
from fontTools.ttLib import TTFont
from PIL import Image

from pdf_patch import acroform
from pdf_patch.fields import Field, detect_fields


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
@pytest.mark.parametrize("variant", ["form01-native", "form02-scan-jpeg300", "form03-scan-ccitt200",
                                     "form04-scan-jpeg300-ocr"])
def test_export_detected(forms_dir, tmp_path, variant, rotation):
    form, kind = variant.split("-", 1)
    name = f"{form}-rot{rotation}-{kind}" if rotation else variant
    src, dst = forms_dir / f"{name}.pdf", tmp_path / "export.pdf"
    with pdf.open(src) as original:
        fields = detect_fields(original, 0)
        background = original[0].get_pixmap().samples
        original_fonts = {row[0]: original.xref_object(row[0]) for row in original[0].get_fonts()}
    report = acroform.make_fillable(str(src), str(dst))
    assert dst.read_bytes().startswith(src.read_bytes())
    assert report["created"] == len(fields) == 13
    with pdf.open(dst) as doc:
        page = doc[0]
        widgets = list(page.widgets())
        assert {w.field_name for w in widgets} == {r["name"] for r in report["fields"]}
        assert len({w.field_name for w in widgets}) == len(widgets)
        for w, f, row in zip(widgets, fields, report["fields"], strict=True):
            assert w.field_name == row["name"]
            assert (w.field_label or "") == f.label
            assert tuple(w.rect) == pytest.approx(f.rect, abs=.002)
            assert w.field_type_string == ("CheckBox" if f.kind == "checkbox" else "Text")
            if f.kind == "checkbox":
                assert set(w.button_states()["normal"]) == {"Off", "Yes"}
            else:
                assert w.text_fontsize == pytest.approx(f.style.get("size_pt", 10))
        assert widgets[0].field_name == (fields[0].label or fields[0].id)
        assert doc.xref_get_key(doc.pdf_catalog(), "AcroForm/NeedAppearances") == ("bool", "false")
        assert doc.get_xml_metadata().count("<pdfpatch:mode>make-fillable</pdfpatch:mode>") == len(widgets)
        assert "성명" not in doc.get_xml_metadata()
        assert page.get_pixmap().samples == background
        assert {x: doc.xref_object(x) for x in original_fonts} == original_fonts


def _edit_in_pdfium(path, value):
    with closing(pdfium.PdfDocument(path)) as doc:
        doc.init_forms()
        with closing(doc[0]) as page:
            annot = raw.FPDFPage_GetAnnot(page, 0)
            try:
                assert raw.FORM_SetFocusedAnnot(doc.formenv, annot)
                for ch in value:
                    assert raw.FORM_OnChar(doc.formenv, page, ord(ch), 0)
                assert raw.FORM_ForceToKillFocus(doc.formenv)
            finally:
                raw.FPDFPage_CloseAnnot(annot)
        stream = BytesIO()
        doc.save(stream)
        return stream.getvalue()


def _pdfium_gray(data, scale):
    with closing(pdfium.PdfDocument(data)) as doc:
        doc.init_forms()
        with closing(doc[0]) as page, closing(page.render(scale=scale, grayscale=True)) as bitmap:
            return bitmap.to_numpy().squeeze().copy()


def _glyph_mask(image, left, top, right, bottom):
    glyph = image[top:bottom, left:right] < 150
    ys, xs = np.nonzero(glyph)
    assert xs.size > 50
    bounds = glyph[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return np.array(Image.fromarray(bounds).resize((32, 32)))


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
@pytest.mark.parametrize("editor", ["mupdf", "pdfium"])
def test_edit_and_render_korean(tmp_path, rotation, editor):
    src, dst = tmp_path / "blank.pdf", tmp_path / "form.pdf"
    displayed = pdf.Rect(35, 50, 245, 80)
    size, scale = 16, 3
    value = "홍길동똠힣홍"
    with pdf.open() as doc:
        page = doc.new_page(width=450, height=350)
        page.set_mediabox((10, 20, 460, 370))
        page.set_cropbox((45, 30, 415, 320))
        page.set_rotation(rotation)
        field = Field("f", 1, "free", list(displayed * page.derotation_matrix), "성명",
                      style={"size_pt": size, "align": "right"})
        doc.save(src)
    acroform.make_fillable(str(src), str(dst), [field])
    if editor == "pdfium":
        filled = _edit_in_pdfium(dst, value)
    else:
        with pdf.open(dst) as doc:
            page = doc[0]
            widget, = page.widgets()
            widget.field_value = value
            widget.update()
            filled = doc.tobytes()
    with pdf.open(stream=filled) as doc:
        page = doc[0]
        widget, = page.widgets()
        assert widget.field_value == value
        assert tuple(widget.rect) == pytest.approx(field.rect)
        assert not widget.field_flags & pdf.PDF_TX_FIELD_IS_MULTILINE
        assert page.get_text().strip() == value
        chars = [c for span in page.get_texttrace() for c in span["chars"]]
        assert all(c[1] > 0 for c in chars)
        origins = [pdf.Point(c[2]) * page.rotation_matrix for c in chars]
        # Right-aligned text remains upright even with both page boxes offset.
        assert origins[-1].x + size == pytest.approx(displayed.x1, abs=4)
        assert np.ptp([pt.y for pt in origins]) < .01
        pix = page.get_pixmap(matrix=pdf.Matrix(scale, scale), colorspace=pdf.csGRAY)
        mupdf_image = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
    for image in (mupdf_image, _pdfium_gray(filled, scale)):
        ys, xs = np.nonzero(image < 150)
        assert displayed.contains(pdf.Rect(xs.min(), ys.min(), xs.max() + 1, ys.max() + 1) / scale)
        masks = [_glyph_mask(image, round(pt.x * scale), int(displayed.y0 * scale),
                             round((pt.x + size) * scale), int(displayed.y1 * scale)) for pt in origins]
        # Confirm separate glyph shapes and a repeat of the first syllable. Boxes for
        # missing glyphs would pass a simple changed-pixel or field-value assertion.
        assert np.mean(masks[0] != masks[-1]) < .12
        for i, a in enumerate(masks[:-1]):
            for b in masks[i + 1:-1]:
                assert np.mean(a != b) > .13


def test_append_to_existing_form(tmp_path):
    src, dst, again = (tmp_path / f"{name}.pdf" for name in ("original", "export", "extended"))
    with pdf.open() as doc:
        page = doc.new_page()
        old = pdf.Widget()
        old.field_type = pdf.PDF_WIDGET_TYPE_TEXT
        old.field_name, old.field_value = "Name", "original"
        old.rect = pdf.Rect(30, 30, 150, 50)
        page.add_widget(old)
        # Both the AcroForm and individual arrays/dictionaries can be indirect.
        for owner, path in [(page.xref, "Annots"), (doc.pdf_catalog(), "AcroForm/Fields"),
                            (doc.pdf_catalog(), "AcroForm")]:
            obj = doc.get_new_xref()
            doc.update_object(obj, doc.xref_get_key(owner, path)[1])
            doc.xref_set_key(owner, path, f"{obj} 0 R")
        acro = int(doc.xref_get_key(doc.pdf_catalog(), "AcroForm")[1].split()[0])
        old_font = page.insert_font()
        dr = doc.get_new_xref()
        doc.update_object(dr, f"<</Font <</PPNanum {old_font} 0 R /Helv {old_font} 0 R>>>>")
        doc.xref_set_key(acro, "DR", f"{dr} 0 R")
        doc.xref_set_key(acro, "DA", "(/Helv 9 Tf 0 g)")
        doc.xref_set_key(acro, "NeedAppearances", "true")
        doc.new_page()
        doc.save(src)
    label = "이름.성명 (한글) \\"
    fields = [
        Field("a", 1, "cell", [30, 30, 150, 50], "Name"),
        Field("b", 1, "gap", [30, 80, 150, 105], "Name", style={"size_pt": None}),
        Field("c", 2, "free", [40, 60, 260, 130], label, style={"size_pt": 12, "align": "center"}),
        Field("d", 2, "checkbox", [35, 150, 50, 165], label),
    ]
    report = acroform.make_fillable(str(src), str(dst), fields)
    assert (report["created"], report["skipped"]) == (3, 1)
    assert dst.read_bytes().startswith(src.read_bytes())
    with pdf.open(dst) as doc:
        p1, p2 = doc[0], doc[1]
        old, gap = p1.widgets()
        tall, check = p2.widgets()
        assert old.field_value == "original" and gap.field_name == "Name (2)"
        assert gap.text_fontsize == 10
        assert tall.field_name != check.field_name and tall.field_label == check.field_label == label
        assert "." not in tall.field_name
        assert tall.field_flags & pdf.PDF_TX_FIELD_IS_MULTILINE
        assert tall.text_font == "PPNanum2" and tall.text_fontsize == 12
        assert doc.xref_get_key(tall.xref, "Q") == doc.xref_get_key(gap.xref, "Q") == ("int", "1")
        assert doc.xref_get_key(acro, "DA") == ("string", "/Helv 9 Tf 0 g")
        assert doc.xref_get_key(acro, "NeedAppearances") == ("bool", "true")
        assert doc.xref_get_key(dr, "Font/PPNanum") == ("xref", f"{old_font} 0 R")
        font_ref = doc.xref_get_key(acro, "DR/Font/PPNanum2")
        ap = int(doc.xref_get_key(tall.xref, "AP/N")[1].split()[0])
        assert doc.xref_get_key(ap, "Resources/Font/PPNanum2") == font_ref
        buf = doc.extract_font(int(font_ref[1].split()[0]))[3]
        source = Path(acroform.__file__).parent / "assets/fonts/NanumGothic-Regular.ttf"
        with TTFont(BytesIO(buf)) as subset, TTFont(source) as original:
            cmap = subset.getBestCmap()
            assert set(range(0xAC00, 0xD7A4)) <= cmap.keys() < original.getBestCmap().keys()
            assert len(buf) < source.stat().st_size
        check.field_value = check.on_state()
        check.update()
        assert doc.xref_get_key(check.xref, "AS") == ("name", "/Yes")
        assert min(p2.get_pixmap(clip=check.rect, colorspace=pdf.csGRAY).samples) < 100
    fields.append(Field("e", 2, "underline", [40, 190, 190, 207], context="연락처"))
    report = acroform.make_fillable(str(dst), str(again), fields)
    assert report["created"] == 1 and report["skipped"] == 4
    assert report["fields"][0]["name"] == "연락처"
    with pdf.open(again) as doc:
        assert doc.xref_get_key(acro, "DR/Font/PPNanum2") == font_ref
        assert "PPNanum3" not in doc.FormFonts


def test_empty_and_ocr_forwarding(tmp_path, monkeypatch):
    src, dst = tmp_path / "blank.pdf", tmp_path / "export.pdf"
    with pdf.open() as doc:
        doc.new_page()
        doc.save(src)
    calls = []

    def detect(doc, pno, *, ocr):
        calls.append((pno, ocr))
        return []

    monkeypatch.setattr(acroform, "detect_fields", detect)
    for fields in ([], None):
        assert acroform.make_fillable(str(src), str(dst), fields, ocr=True)["created"] == 0
        assert dst.read_bytes().startswith(src.read_bytes())
        with pdf.open(dst) as doc:
            assert not doc.is_form_pdf
    assert calls == [(0, True)]


def test_shared_arrays_and_checkbox_reexport(tmp_path):
    src, dst, again = (tmp_path / f"{s}.pdf" for s in ("blank", "export", "again"))
    with pdf.open() as doc:
        doc.new_page()
        doc.new_page()
        shared = doc.get_new_xref()
        doc.update_object(shared, "[]")
        for page in doc:
            doc.xref_set_key(page.xref, "Annots", f"{shared} 0 R")
        doc.xref_set_key(doc.pdf_catalog(), "AcroForm", f"<</Fields {shared} 0 R>>")
        doc.save(src)
    check = Field("a", 2, "checkbox", [40, 80, 52, 92], "동의")
    acroform.make_fillable(str(src), str(dst), [check])
    # An upstream detector can reclassify a logged checkbox as a text field.
    candidate = Field("b", 2, "cell", check.rect)
    report = acroform.make_fillable(str(dst), str(again), [candidate])
    assert report["created"] == 0 and report["skipped"] == 1
    with pdf.open(again) as doc:
        assert doc.is_form_pdf == 1
        assert not list(doc[0].widgets())
        page = doc[1]
        widget, = page.widgets()
        assert widget.field_type == pdf.PDF_WIDGET_TYPE_CHECKBOX
        assert not doc.FormFonts
