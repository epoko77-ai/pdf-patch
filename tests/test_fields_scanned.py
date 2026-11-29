"""Regression cases for faint rules, faxed tables and unrotated field coordinates."""

import sys
from io import BytesIO
from pathlib import Path
from types import ModuleType

import cv2
import numpy as np
import pymupdf
import pytest
from PIL import Image, ImageDraw

from pdf_patch.fields import detect_fields, infer_style_at
from pdf_patch.fill import fill


def scan(image, *, rotation=0):
    width, height = image.size
    stream = BytesIO()
    image.save(stream, "PNG")
    doc = pymupdf.open()
    page = doc.new_page(width=width / 3 + 20, height=height / 3 + 20)
    frame = pymupdf.Rect(10, 10, 10 + width / 3, 10 + height / 3)
    page.insert_image(frame, stream=stream.getvalue())
    page.set_cropbox(frame)
    page.set_rotation(rotation)
    return doc


@pytest.mark.parametrize("tilt, rotation", [(-0.8, 0), (0.6, 90)])
def test_faint_grid_returns_to_scan_coordinates(tilt, rotation):
    width, height = 960, 720
    paper = np.linspace(238, 251, width, dtype=np.uint8)
    gray = np.tile(paper, (height, 1))
    # The middle column divider stops at the first horizontal rule.
    for y in (120, 210, 300):
        cv2.line(gray, (90, y), (870, y), 202, 2)
    for x, bottom in ((90, 300), (450, 210), (870, 300)):
        cv2.line(gray, (x, 120), (x, bottom), 202, 2)
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), tilt, 1)
    raster = cv2.warpAffine(gray, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)

    with scan(Image.fromarray(raster), rotation=rotation) as doc:
        fields = detect_fields(doc, 0)
    assert [f.kind for f in fields] == ["cell"] * 3
    for f, (left, top, right, bottom) in zip(fields, ((90, 120, 450, 210), (450, 120, 870, 210), (90, 210, 870, 300))):
        corners = np.array([[left, top], [right, top], [left, bottom], [right, bottom]])
        mapped = (corners @ matrix[:, :2].T + matrix[:, 2]) / 3
        np.testing.assert_allclose(f.rect, [*mapped.min(0), *mapped.max(0)], atol=1.3)


def test_fax_grid_with_only_intersection_dots():
    image = Image.new("1", (900, 630), 1)
    draw = ImageDraw.Draw(image)
    for y in (150, 330):
        draw.line((75, y, 825, y), fill=0, width=3)
    for y in (210, 270):
        for x in (225, 375, 525, 675):
            draw.rectangle((x - 1, y - 1, x + 1, y + 1), fill=0)

    with scan(image) as doc:
        fields = detect_fields(doc, 0)
    assert len(fields) == 15
    for f, (top, left) in zip(fields, ((y, x) for y in (50, 70, 90) for x in (25, 75, 125, 175, 225))):
        assert f.kind == "cell"
        np.testing.assert_allclose(f.rect, (left, top, left + 50, top + 20), atol=1.2)


def test_fax_repeated_labels_between_open_rules():
    gray = np.full((630, 990), 255, np.uint8)
    for y in (100, 350):
        cv2.line(gray, (70, y), (920, y), 0, 2)
    for y in (147, 216, 285):
        for x, label in ((135, "Name"), (555, "Phone")):
            cv2.putText(gray, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.85, 0, 2)
    with scan(Image.fromarray(gray).convert("1")) as doc:
        fields = detect_fields(doc, 0)
    assert len(fields) == 6
    for f, (y, x) in zip(fields, ((y, x) for y in (147, 216, 285) for x in (300, 750))):
        assert f.kind == "cell"
        assert pymupdf.Rect(f.rect).contains((x / 3, (y - 8) / 3))


def test_fax_lone_label_beside_writing_space():
    gray = np.full((650, 990), 255, np.uint8)
    for y in (100, 250, 400):
        cv2.line(gray, (70, y), (920, y), 0, 2)
    cv2.putText(gray, "Details", (85, 186), cv2.FONT_HERSHEY_SIMPLEX, 0.85, 0, 2)
    cv2.putText(gray, "Heading", (445, 333), cv2.FONT_HERSHEY_SIMPLEX, 0.85, 0, 2)
    with scan(Image.fromarray(gray).convert("1")) as doc:
        fields = detect_fields(doc, 0)
    assert [f.kind for f in fields] == ["cell"]
    assert pymupdf.Rect(fields[0].rect).contains((180, 55))


def test_long_standalone_underline():
    image = Image.new("L", (960, 720), 244)
    ImageDraw.Draw(image).line((85, 320, 880, 320), fill=128, width=2)
    with scan(image) as doc:
        fields = detect_fields(doc, 0)
    assert [f.kind for f in fields] == ["underline"]
    np.testing.assert_allclose(fields[0].rect, (85/3, 320/3-15, 880/3, 320/3), atol=1)


def test_local_ocr_fields_and_fill(monkeypatch, tmp_path):
    image = Image.new("L", (900, 600), 255)
    ImageDraw.Draw(image).rectangle((60, 60, 780, 150), outline=0, width=3)
    words = [
        (27, 28, 52, 39, "성명"),
        (20, 67, 52, 77, "신청일"), (89, 67, 99, 77, "년"),
        (130, 67, 140, 77, "월"), (171, 67, 181, 77, "일"),
        (20, 98, 51, 108, "신청인"), (134, 98, 183, 108, "(서명 또는 인)"),
        (20, 130, 24, 140, "["), (34, 130, 61, 140, "]동의"),
        (95, 130, 131, 140, "［ ］거절"), (150, 130, 179, 140, "[가]"),
    ]
    calls = []
    module = ModuleType("pdf_patch.ocr")

    def page_words(page):
        calls.append(page.number)
        return [(*w, 0, i, 0) for i, w in enumerate(words)]

    module.page_words = page_words
    monkeypatch.setitem(sys.modules, module.__name__, module)
    src, dst = tmp_path / "scan.pdf", tmp_path / "filled.pdf"
    with scan(image) as doc:
        doc.save(src)
        assert all(not f.label for f in detect_fields(doc, 0))
        assert not calls
        found = detect_fields(doc, 0, ocr=True)
    assert calls == [0]
    assert [(f.kind, f.label) for f in found] == [
        ("cell", "성명"), ("gap", "년"), ("gap", "월"), ("gap", "일"),
        ("gap", "신청인"), ("checkbox", "동의"), ("checkbox", "거절"),
    ]
    assert found[0].context == "성명" and found[1].context == "신청일"
    assert all(f.style.get("box") == "bracket" for f in found[-2:])
    assert len(fill(str(src), str(dst), {"성명": "홍길동"}, ocr=True)) == 1
    assert calls == [0, 0] and dst.read_bytes().startswith(src.read_bytes())
    with pymupdf.open(dst) as doc:
        assert "홍길동" in doc[0].get_text()


def test_ocr_module_optional_and_existing_text_preferred(monkeypatch):
    with scan(Image.new("L", (300, 300), 255)) as doc:
        monkeypatch.setitem(sys.modules, "pdf_patch.ocr", None)
        assert detect_fields(doc, 0, ocr=True) == detect_fields(doc, 0)
        module = ModuleType("pdf_patch.ocr")
        module.page_words = lambda page: pytest.fail("called OCR despite existing text")
        monkeypatch.setitem(sys.modules, module.__name__, module)
        doc[0].insert_text((20, 30), "layer", render_mode=3)
        assert detect_fields(doc, 0, ocr=True) == detect_fields(doc, 0)
    with pymupdf.open() as doc:
        page = doc.new_page(width=100, height=100)
        stream = BytesIO()
        Image.new("L", (50, 100), 255).save(stream, "PNG")
        # Two copies of a half-page image still cover only half the page.
        xref = page.insert_image((0, 0, 50, 100), stream=stream.getvalue())
        page.insert_image((0, 0, 50, 100), xref=xref)
        assert detect_fields(doc, 0, ocr=True) == []


def test_fax_merged_entry_row_and_heading():
    src = Path(__file__).resolve().parents[1] / "corpus/scanned-forms/kr-form-01-ccitt200.pdf"
    if not src.is_file():
        pytest.skip("kr-form-01 fax missing from local corpus")
    with pymupdf.open(src) as doc:
        cells = [pymupdf.Rect(f.rect) for f in detect_fields(doc, 0) if f.kind == "cell"]
    # 위임대상사업 has one writing area spanning both former entry columns.
    assert any(box.contains((160, 458)) and box.contains((512, 460)) for box in cells)
    assert not any(box.intersects((57, 540, 535, 556)) for box in cells)


def test_type3_label_styles_detected_and_free_fields():
    src = Path(__file__).resolve().parents[1] / "corpus/raw/kr-form-01/kr-form-01.pdf"
    if not src.is_file():
        pytest.skip("kr-form-01 missing from local corpus")
    with pymupdf.open(src) as doc:
        page = doc[0]
        title = next(s for s in page.get_texttrace() if s["font"] == "T4")
        assert title["type"] == 3
        # Put a blank beside the actual Hancom title so it supplies the style.
        page.draw_rect((416, 78, 535, 101))
        point = pymupdf.Point(429, 91)
        cell = next(f for f in detect_fields(doc, 0) if pymupdf.Rect(f.rect).contains(point))
        free = infer_style_at(doc, 0, point, "free")
        for f in (cell, free):
            assert f.style["source"] == "text" and f.style["font_name"] == "T4"
            assert f.style["size_pt"] == pytest.approx(title["size"], abs=.01)
