"""Fields are stored in extraction coordinates but read and filled in display order."""

import json
import shutil
from io import BytesIO

import numpy as np
import pymupdf as pdf
import pytest
from PIL import Image

from pdf_patch.fields import Field, detect_fields
from pdf_patch.fill import fill
from pdf_patch.fonts import subset_font
from pdf_patch.ui import SCALE, Session


def displayed_span(page, text):
    for block in page.get_text("dict", flags=0)["blocks"]:
        for line in block["lines"]:
            for span in line["spans"]:
                if span["text"] == text:
                    rotate = page.rotation_matrix
                    direction = pdf.Point(line["dir"]) * rotate - pdf.Point(0, 0) * rotate
                    assert tuple(direction) == pytest.approx((1, 0), abs=1e-4)
                    return pdf.Point(span["origin"]) * rotate, pdf.Rect(span["bbox"]) * rotate
    pytest.fail(f"missing extracted span {text!r}")


def rendered(page):
    pix = page.get_pixmap(matrix=pdf.Matrix(2, 2), colorspace=pdf.csGRAY)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width).astype(np.int16)


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
@pytest.mark.parametrize("variant", ["form01-native", "form02-scan-jpeg300", "form03-scan-ccitt200", "form04-scan-jpeg300-ocr"])
def test_detect_and_fill(forms_dir, tmp_path, variant, rotation):
    form, kind = variant.split("-", 1)
    name = f"{form}-rot{rotation}-{kind}" if rotation else variant
    src, dst = forms_dir / f"{name}.pdf", tmp_path / "filled.pdf"
    truth = json.loads((forms_dir / f"{name}.fields.json").read_text(encoding="utf-8"))
    upright = json.loads((forms_dir / f"{variant}.fields.json").read_text(encoding="utf-8"))
    with pdf.open(src) as doc:
        page = doc[0]
        assert page.rotation == rotation
        fields = detect_fields(doc, 0)
        for f, t, u in zip(fields, truth, upright, strict=True):
            assert (f.id, f.kind) == (t["id"], t["kind"])
            box, expected = pdf.Rect(f.rect), pdf.Rect(t["rect"])
            assert abs(box & expected) >= 0.9 * min(abs(box), abs(expected))
            assert tuple(expected * page.rotation_matrix) == pytest.approx(u["rect"], abs=0.02)
        if kind == "native" or kind.endswith("-ocr"):
            assert fields[0].label == "성명"
            amount = next(f for f in fields if f.label == "원")
            assert amount.context == "신청금액"
        before = rendered(page)

    cell = fields[0]
    check = next(f for f in fields if f.kind == "checkbox")
    amount = next(f for f in fields if f.kind == "gap")
    value, number = "홍길동37", "7,531"
    report = fill(str(src), str(dst), {cell.id: value, check.id: "v", amount.id: number}, fields=fields)
    assert dst.read_bytes().startswith(src.read_bytes())
    with pdf.open(dst) as doc:
        page = doc[0]
        assert page.rotation == rotation
        origin, bbox = displayed_span(page, value)
        entry = pdf.Rect(cell.rect) * page.rotation_matrix
        assert entry.contains(bbox)
        assert origin.x == pytest.approx(entry.x0 + 5, abs=0.1)
        assert origin.y == pytest.approx(138.8, abs=1.5)  # printed name baseline, including scan skew
        reported = pdf.Point(report[0]["origin"]) * page.rotation_matrix
        assert tuple(reported) == pytest.approx(tuple(origin), abs=0.4)
        _, amount_box = displayed_span(page, number)
        gap = pdf.Rect(amount.rect) * page.rotation_matrix
        assert (amount_box.x0 + amount_box.x1) / 2 == pytest.approx((gap.x0 + gap.x1) / 2, abs=0.5)

        # Check the visible raster as well as the searchable layer. Re-encoding
        # JPEG can change low-order levels elsewhere on the page.
        changed = abs(rendered(page) - before) > 40
        for f in (cell, check, amount):
            r = ((pdf.Rect(f.rect) * page.rotation_matrix + (-1, -1, 1, 1)) * 2).irect
            region = changed[r.y0:r.y1, r.x0:r.x1]
            assert region.sum() > 8
            region[:] = False
        assert not changed.any()


@pytest.mark.parametrize("rotation", [90, 180, 270])
def test_date_gap_at_bottom_of_rotated_crop(tmp_path, korean_font, rotation):
    src, dst = tmp_path / "date.pdf", tmp_path / "filled.pdf"
    with pdf.open() as upright, pdf.open() as doc:
        template = upright.new_page(width=160, height=300)
        template.insert_font(fontname="Date", fontbuffer=subset_font(korean_font, "년월").buffer)
        template.insert_text((20, 280), "년", fontname="Date", fontsize=12)
        template.insert_text((70, 280), "월", fontname="Date", fontsize=12)
        year, month = template.get_text("words")
        expected = (year[2] + 2, year[1], month[0] - 2, month[3])
        w, h = (300, 160) if rotation % 180 else (160, 300)
        page = doc.new_page(width=w + 60, height=h + 60)
        page.set_cropbox((17, 31, 17 + w, 31 + h))
        page.show_pdf_page(page.rect, upright, 0, rotate=rotation)
        page.set_rotation(rotation)
        doc.save(src)

    with pdf.open(src) as doc:
        gap, = detect_fields(doc, 0)
        assert (gap.kind, gap.label) == ("gap", "월")
        box = pdf.Rect(gap.rect) * doc[0].rotation_matrix
        assert tuple(box) == pytest.approx(expected, abs=.02)
    fill(str(src), str(dst), {gap.id: "12"}, fields=[gap])
    with pdf.open(dst) as doc:
        origin, _ = displayed_span(doc[0], "12")
        assert origin.y == pytest.approx(280, abs=.02)


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_search_matches_ink_on_offset_scan(tmp_path, korean_font, rotation):
    src, dst = tmp_path / "scan.pdf", tmp_path / "filled.pdf"
    with pdf.open() as doc:
        page = doc.new_page(width=320, height=430)
        page.set_cropbox((17, 11, 301, 399))
        stream = BytesIO()
        Image.new("L", (568, 776), 245).save(stream, "PNG")
        page.insert_image(page.rect, stream=stream.getvalue())
        page.set_rotation(rotation)
        cell = pdf.Rect(60, 60, 200, 80) * page.derotation_matrix
        field = Field("p1-f01", 1, "cell", list(cell), style={"size_pt": 12})
        doc.save(src)

    value = "SAMPLE37"
    report, = fill(str(src), str(dst), {field.id: value}, fields=[field])
    assert report["mode"] == "raster" and dst.read_bytes().startswith(src.read_bytes())
    with pdf.open(dst) as doc:
        page = doc[0]
        assert page.rotation == rotation
        assert page.get_texttrace()[0]["type"] == 3
        origin, _ = displayed_span(page, value)
        assert tuple(origin) == pytest.approx((65, 74.32), abs=0.4)
        hit, = page.search_for(value)
        hit *= page.rotation_matrix
        ys, xs = np.nonzero(rendered(page) < 120)
        ink = pdf.Rect(xs.min(), ys.min(), xs.max() + 1, ys.max() + 1) / 2
        assert hit.x0 == pytest.approx(ink.x0, abs=2)
        assert abs(hit & ink) >= 0.9 * abs(ink)  # Search boxes include font bearings.


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_ui_click_and_bracket_on_offset_crop(tmp_path, korean_font, rotation):
    src, dst = tmp_path / "신청서.pdf", tmp_path / "saved.pdf"
    with pdf.open() as label, pdf.open() as doc:
        p = label.new_page(width=176, height=200)
        p.draw_rect((15, 20, 155, 50))
        p.insert_text((20, 41), "[   ] Yes", fontsize=12)
        p = doc.new_page(width=300, height=300)
        p.set_mediabox((10, 20, 310, 320))
        w, h = (200, 176) if rotation % 180 else (176, 200)
        p.set_cropbox((44, 18, 44 + w, 18 + h))
        p.show_pdf_page(p.rect, label, 0, rotate=rotation)
        p.set_rotation(rotation)
        # A page may leave its last cm active. It must not transform the new text.
        content = p.get_contents()[-1]
        doc.update_stream(content, doc.xref_stream(content) + b"\n0 1 -1 0 80 0 cm\n")
        doc.save(src)

    session = Session(str(src), str(dst))
    try:
        info = session.info()
        with Image.open(BytesIO(session.render(1))) as preview:
            assert info["sizes"] == [(176, 200)]
            assert preview.size == (176 * SCALE, 200 * SCALE)
        check, = info["fields"]
        assert check["label"] == "Yes" and check["style"]["box"] == "bracket"
        assert check["display_rect"] == pytest.approx((20, 28.1, 36.68, 44.59), abs=0.02)
        x, y = 73, 40
        free = session.add_free(1, x, y)
        x0, y0, x1, y1 = free["display_rect"]
        assert x0 == pytest.approx(x, abs=0.01) and y0 < y < y1 and x1 > x0 + 70
        assert free["style"]["font_name"] == "Helvetica"
        edge = session.add_free(1, 174, 198)
        assert pdf.Rect(edge["display_rect"]).contains((174, 198))
        session.set_value(free["id"], "Cho37")
        session.set_value(check["id"], "v")
        session.save()
    finally:
        shutil.rmtree(session.tmpdir)

    recipe = json.loads(dst.with_suffix(".pdf.pdfpatch.json").read_text(encoding="utf-8"))
    assert recipe["source"] == str(src)
    with pdf.open(dst) as doc:
        p = doc[0]
        for displayed, stored in zip((check, free), recipe["fields"], strict=True):
            assert tuple(pdf.Rect(displayed["display_rect"]) * p.derotation_matrix) == pytest.approx(stored["rect"], abs=0.01)
            assert stored["rect"] == displayed["rect"]
        origin, _ = displayed_span(p, "Cho37")
        assert tuple(origin) == pytest.approx((x + 1.5, y + 0.35 * 12), abs=0.02)
        # A check has a short descending stroke followed by a longer ascending one.
        first, second = p.get_drawings()[-1]["items"]
        start, knee, end = [pt * p.rotation_matrix for pt in (first[1], first[2], second[2])]
        assert 23.3 < start.x < knee.x < end.x < 33.4  # between the two bracket glyphs
        assert end.y < start.y < knee.y
