"""Item 15 controls. All input and output PDFs are built in pytest's temp directory."""

from pathlib import Path

import numpy as np
import pymupdf as pdf
import pytest

from pdf_patch import fields, fonts, overlay
from fixtures import make
from pdf_oracle import BLANK_TEXT, plan, verify


@pytest.fixture(scope="module", params=[3, 4], ids=["scan", "vector"])
def trial(request, tmp_path_factory):
    number = request.param
    src = tmp_path_factory.mktemp("blank-source") / "source.pdf"
    if number == 3:
        with pdf.open() as doc, pdf.open() as lettering:
            page = doc.new_page(width=595, height=400)
            printed = lettering.new_page(width=595, height=400)
            make.install(printed, "위임장")
            make.write(printed, (361, 96), "위임장", size=16)
            page.insert_image(page.rect, pixmap=printed.get_pixmap(matrix=pdf.Matrix(2, 2)))
            doc.new_page().insert_text((45, 100), "control page")
            make.save(doc, src)
    else:
        make.plain_document(src)
    spec = plan(src, number, 15)["edit"]
    x, y = spec["at"]
    target = {"page": 1, "checklist": 15, "fixture": number, "key": "blank",
              "rect": [x, y - 11, min(x + 220, 595), y + 11]}
    return src, target, (x, y)


def download(src: Path, dst: Path, number: int, click: tuple, fault: str) -> None:
    with overlay.open_copy(str(src), str(dst)) as doc:
        page = doc[0]
        scan = number == 3
        size = (16 if scan else 11) * {"small": .6, "large": 1.35}.get(fault, 1.)
        x, y = click
        origin = (x + (28 if fault == "displaced" else 1), y + size * .35)
        if (scan and fault != "vector on scan") or fault == "raster on native":
            with pdf.open() as lettering:
                sheet = lettering.new_page(width=page.rect.width, height=page.rect.height)
                make.install(sheet, BLANK_TEXT)
                make.write(sheet, origin, BLANK_TEXT, size=size)
                pix = sheet.get_pixmap(matrix=pdf.Matrix(2, 2))
                if scan:
                    image = page.get_images()[0][0]
                    pixels = overlay.decode_pixels(doc, image)
                    ink = np.frombuffer(pix.samples, np.uint8).reshape(pixels.shape)
                    overlay.reencode_in_place(doc, image, np.minimum(pixels, ink))
                else:
                    # Rasterize the existing page AND the addition, preserving the search layer.
                    background = page.get_pixmap(matrix=pdf.Matrix(2, 2))
                    raster = np.minimum(np.frombuffer(background.samples, np.uint8), np.frombuffer(pix.samples, np.uint8))
                    page.insert_image(page.rect, pixmap=pdf.Pixmap(pdf.csRGB, pix.width, pix.height, raster.tobytes(), False))
        if fault != "missing layer":
            hidden = (scan and fault != "vector on scan") or fault in ("raster on native", "invisible")
            text = "2025. 11. 30. 확인" if fault == "wrong date" else BLANK_TEXT
            face = make.FACE if scan else make.FACE.with_name("NanumMyeongjo-Regular.ttf")
            page.insert_font(fontname="Addition", fontbuffer=fonts.subset_font(face, text).buffer)
            if not scan:
                source = next(s for s in page.get_texttrace()
                              if "바랍니다." in "".join(chr(c[0]) for c in s["chars"]))
                origin = (origin[0], source["chars"][0][2][1])
            at = (x, y + 52) if fault == "distant layer" else origin
            page.insert_text(at, text, fontsize=size, fontname="Addition", render_mode=3 if hidden else 0)
        if fault == "exterior":
            page.draw_rect((x - 1.5, y, x - 1, y + .5), color=None, fill=(0, 0, 0))
        if fault == "extra layer":
            doc[-1].insert_text((90, 55), "unrelated search hit", render_mode=3)
        overlay.save_incremental(doc)


@pytest.mark.parametrize("fault,expected", [
    ("", None), ("small", "±20%"), ("large", "±20%"), ("displaced", "displaced from click"),
    ("wrong date", "not searchable"), ("exterior", "outside targets"), ("extra layer", "searchable text changed"),
])
def test_blank_download(trial, tmp_path, fault, expected):
    src, target, click = trial
    dst = tmp_path / "edited.pdf"
    download(src, dst, target["fixture"], click, fault)
    result = verify(src, dst, [target], tmp_path)
    assert result["prefix"] and result["revisions"] == [1, 2]
    if expected:
        assert any(expected in e for e in result["errors"]), result
    else:
        assert result["errors"] == []
        assert all(p["outside_changed_px"] == 0 for p in result["pages"])
        assert .8 <= result["targets"][0]["blank"]["height_ratio"] <= 1.2


def test_paint_and_search_layer(trial, tmp_path):
    src, target, click = trial
    cases = ([("vector on scan", "original raster untouched"), ("missing layer", "not searchable"),
              ("distant layer", "not searchable")] if target["fixture"] == 3 else
             [("raster on native", "visible vector text"), ("invisible", "insufficient visible ink")])
    for fault, expected in cases:
        dst = tmp_path / (fault + ".pdf")
        download(src, dst, target["fixture"], click, fault)
        result = verify(src, dst, [target], tmp_path)
        assert any(expected in e for e in result["errors"]), result


def test_site_must_be_empty_and_outside_all_detected_fields(trial, tmp_path, monkeypatch):
    src, target, (x, y) = trial
    occupied = tmp_path / "occupied.pdf"
    with overlay.open_copy(str(src), str(occupied)) as doc:
        doc[0].draw_rect((x + 8, y, x + 10, y + 2), fill=(0, 0, 0))
        overlay.save_incremental(doc)
    with pytest.raises(ValueError, match="empty paper"):
        plan(occupied, target["fixture"], 15)

    office = fields.Field("office", 1, "cell", [x - 4, y - 4, x + 4, y + 4], purpose="office")
    monkeypatch.setattr(fields, "detect_fields", lambda doc, page, *, signatures: [office])
    with pytest.raises(ValueError, match="detected field"):
        plan(src, target["fixture"], 15)
