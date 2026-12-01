"""Poster regressions built in memory or in pytest's temporary directory."""
from contextlib import closing
from pathlib import Path
import runpy

import numpy as np
import pymupdf as pdf
import pytest

from pdf_patch import clone_edit, erase, fill, inspector, native_edit, overlay, ui


@pytest.fixture
def fixtures():
    script = Path(__file__).resolve().parents[1] / "tools/acceptance/fixtures/make_design.py"
    return runpy.run_path(str(script))


def test_striped_poster_native_word_and_blank_routes(tmp_path, fixtures):
    src = tmp_path / "poster.pdf"
    fixtures["native"](src, 0, None)
    with closing(ui.Session(str(src))) as session:
        assert session.info()["scanned_pages"] == []
        words = session.word_targets(1)
        target, = [w for w in words if w["text"] == "개인정보"]
        r = pdf.Rect(target["rect"])
        with pdf.open(src) as doc:
            pg = doc[0]
            char = pg.get_texttrace()[1]["chars"][0]
            point = (pdf.Rect(char[3]).tl + pdf.Rect(char[3]).br) / 2
            probe = pdf.Rect(point.x-1, point.y-1, point.x+1, point.y+1)
            assert inspector.classify_region(doc, pg, probe).route == inspector.NATIVE_TEXT
            assert not fill.is_scanned(pg, probe)
            with pytest.raises(ValueError, match="native visible text"):
                clone_edit.edit_printed_document(doc, 1, r, "보안정보", reflow=True)
            before = pg.get_pixmap(matrix=pdf.Matrix(2, 2))
            image = pg.get_images()[0][0]
            original = doc.xref_stream_raw(image)
        with pytest.raises(ui.UIError):
            session.type_blank(dict(page=1, x=point.x, y=point.y, value="X"))
        session.correct_text(dict(page=1, rect=list(r), value="보안정보"))
        assert session.preview and Path(session.preview).read_bytes().startswith(src.read_bytes())
        with pdf.open(session.preview) as doc:
            pg = doc[0]
            assert doc.xref_stream_raw(image) == original
            assert "보안정보 유출 대응" in pg.get_text()
            after = pg.get_pixmap(matrix=pdf.Matrix(2, 2))
            a, b = [np.frombuffer(p.samples, np.uint8).reshape(p.height, p.width, 3) for p in (before, after)]
            diff = np.any(a != b, axis=2)
            roi = (r * pdf.Matrix(2, 2)).irect
            assert diff[roi.y0:roi.y1, roi.x0:roi.x1].sum() > 100
            diff[roi.y0:roi.y1, roi.x0:roi.x1] = False
            assert not diff.any()
            ink = [s for s in pg.get_texttrace() if any(c[0] == ord("보") for c in s["chars"])]
            assert ink and all(s["color"] == (1, 1, 1) for s in ink)
        session.type_blank(dict(page=1, x=300, y=274, value="새 글"))
        assert session.report[-1]["mode"] == "vector"
        with pdf.open(session.preview) as doc:
            assert doc.xref_stream_raw(image) == original


@pytest.mark.parametrize("period", [7, 17, 23])
@pytest.mark.parametrize("paper,ink", [((15, 34, 55), (248, 217, 152)), ((162, 139, 118), (27, 56, 11))])
def test_recover_stripes_on_gradient(period, paper, ink):
    y, x = np.mgrid[:155, :310]
    blank = (np.array(paper) + 19*((x+y) % period < 4)[..., None] + (x//20)[..., None]).astype(np.uint8)
    original = blank.copy()
    for xx in range(110, 200, 9):
        original[66:83, xx:xx+3] = ink
    np.testing.assert_array_equal(erase.erase_region(original, (104, 58, 211, 90)), blank)


def test_white_ink_clone_on_stripes(tmp_path):
    from PIL import Image, ImageDraw, ImageFont

    src, dst = tmp_path / "raster.pdf", tmp_path / "edit.pdf"
    y, x = np.mgrid[:160, :360]
    blank = (np.array([15, 23, 48]) + 16*((x+y) % 13 < 4)[..., None]).astype(np.uint8)
    image = Image.fromarray(blank)
    face = Path(fill.__file__).parent / "assets/fonts/NanumGothic-Regular.ttf"
    ImageDraw.Draw(image).text((50, 70), "OLD", font=ImageFont.truetype(str(face), 26), fill=(250, 234, 188))
    r = pdf.Rect(48, 61, 113, 106)
    with pdf.open() as doc:
        pg = doc.new_page(width=360, height=160)
        pg.insert_image(pg.rect, pixmap=pdf.Pixmap(pdf.csRGB, 360, 160, image.tobytes(), False))
        overlay.insert_hidden_text(pg, r, "OLD")
        doc.save(src)
    clone_edit.edit_printed(str(src), str(dst), 1, r, "NEW", reflow=True, ocr=False)
    with pdf.open(dst) as doc:
        pg = doc[0]
        pixels = overlay.decode_pixels(doc, pg.get_images()[0][0])
        assert pg.search_for("NEW") and not pg.search_for("OLD")
        exterior = np.ones(blank.shape[:2], bool)
        exterior[61:106, 48:113] = False
        np.testing.assert_array_equal(pixels[exterior], np.asarray(image)[exterior])
        # Light replacement ink must actually be drawn at previously dark samples.
        new_ink = (np.asarray(image)[..., 0] < 60) & (pixels[..., 0] > 180)
        assert new_ink.sum() > 16
        assert ((pixels[..., 0] > 230) & (pixels[..., 2] < 210)).sum() > 15


def test_outline_refusal_leaves_no_edit(tmp_path, fixtures):
    src = tmp_path / "outlines.pdf"
    fixtures["outlines"](src)
    with closing(ui.Session(str(src))) as session:
        targets = session.word_targets(1)
        assert targets and all(t["outline"] for t in targets)
        box = pdf.Rect(targets[0]["rect"])
        pt = (box.tl + box.br) / 2
        with pytest.raises(ui.UIError):
            session.type_blank(dict(page=1, x=pt.x, y=pt.y, value="확인"))
        assert not session.info()["can_undo"]
        assert Path(session.preview).read_bytes() == src.read_bytes()


def test_real_vector_contours_over_an_image_never_reach_the_scan_eraser(tmp_path, fixtures):
    src = tmp_path / "contours.pdf"
    fixtures["outlines"](src)
    with pdf.open(src) as doc:
        pg = doc[0]
        pixels = np.full((200, 400, 3), 190, np.uint8)
        pg.insert_image(pg.rect, pixmap=pdf.Pixmap(pdf.csRGB, 400, 200, pixels.tobytes(), False), overlay=False)
        box = inspector.outline_boxes(pg)[0]
        point = (box.tl + box.br) / 2
        probe = pdf.Rect(point.x-1, point.y-1, point.x+1, point.y+1)
        assert inspector.classify_region(doc, pg, probe).route == inspector.VECTOR_OUTLINES
        assert any(t.get("outline") for t in ui._word_targets(pg, True, False))
        with pytest.raises(ValueError, match="vector_outlines"):
            clone_edit.edit_printed_document(doc, 1, box, "X", ocr=False)


def test_mixed_page_checks_raster_ink_at_a_missed_native_click(tmp_path):
    """A background can contain both flattened lettering and a native caption."""
    from PIL import Image, ImageDraw

    src = tmp_path / "mixed.pdf"
    image = Image.new("RGB", (240, 120), (24, 32, 40))
    ImageDraw.Draw(image).text((55, 60), "OLD", fill="white", font_size=20)
    with pdf.open() as doc:
        pg = doc.new_page(width=240, height=120)
        pg.insert_image(pg.rect, pixmap=pdf.Pixmap(pdf.csRGB, *image.size, image.tobytes(), False))
        pg.insert_text((25, 40), "Native caption", color=(1, 1, 1))
        doc.save(src)
    with closing(ui.Session(str(src))) as session:
        assert session.info()["backdrop_pages"] == [1]
        assert session.has_ink(1, [55, 65, 62, 75])
        assert not session.has_ink(1, [110, 61, 115, 66])
        assert session.word_targets(1)[0]["text"] == "Native"


def test_transparent_overlay_and_partially_covered_span():
    with pdf.open() as doc:
        pg = doc.new_page(width=240, height=120)
        pg.insert_text((20, 60), "ABCD", fontsize=30)
        word, = pg.get_texttrace()
        left = pdf.Rect(word["chars"][0][3])
        right = pdf.Rect(word["chars"][-1][3])
        mask = np.zeros((120, 240, 1), dtype=np.uint8)
        mask[:, :int(left.x1)+1] = 255
        soft = overlay.make_image_xobject(doc, mask, colorspace="/DeviceGray")
        foreground = overlay.make_image_xobject(doc, np.full((120, 240, 3), 25, np.uint8), colorspace="/DeviceRGB")
        doc.xref_set_key(foreground, "SMask", f"{soft} 0 R")
        pg.insert_image(pg.rect, xref=foreground)
        assert inspector.classify_region(doc, pg, left + (2, 2, -2, -2)).route == inspector.SCAN_WITH_TEXT_LAYER
        assert inspector.classify_region(doc, pg, right + (2, 2, -2, -2)).route == inspector.NATIVE_TEXT


def test_native_caption_in_front_of_covered_old_text(tmp_path):
    src, dst = tmp_path / "layers.pdf", tmp_path / "edited.pdf"
    with pdf.open() as doc:
        pg = doc.new_page(width=300, height=120)
        pg.insert_text((20, 70), "draft", fontsize=26)
        pixels = np.full((120, 300, 3), 30, np.uint8)
        pg.insert_image(pg.rect, pixmap=pdf.Pixmap(pdf.csRGB, 300, 120, pixels.tobytes(), False))
        pg.insert_text((20, 70), "FINAL", fontsize=26, color=(1, 1, 1))
        rect, = pg.search_for("FINAL")
        words = ui._word_targets(pg, True, False)
        assert [w["text"] for w in words if w.get("native")] == ["FINAL"]
        doc.save(src)
    native_edit.edit_text(str(src), str(dst), 1, rect, "READY", reflow=True)
    with pdf.open(dst) as doc:
        assert doc[0].search_for("draft") and doc[0].search_for("READY")
        assert not doc[0].search_for("FINAL")


def test_cropped_header_does_not_make_an_image_page_native():
    with pdf.open() as doc:
        pg = doc.new_page(width=210, height=220)
        pg.insert_text((20, 15), "Printed header", fontsize=12)
        pixels = np.full((160, 180, 3), 90, np.uint8)
        pg.insert_image(pdf.Rect(15, 35, 195, 195), pixmap=pdf.Pixmap(pdf.csRGB, 180, 160, pixels.tobytes(), False))
        pg.set_cropbox(pdf.Rect(0, 16, 210, 220))
        assert pg.get_texttrace()
        assert inspector.classify_region(doc, pg, pg.rect).route == inspector.SCAN_IMAGE_ONLY


def test_dark_scan_blank_has_visible_light_ink(tmp_path):
    src = tmp_path / "dark.pdf"
    pixels = np.full((170, 300, 3), [18, 28, 40], np.uint8)
    with pdf.open() as doc:
        pg = doc.new_page(width=300, height=170)
        pg.insert_image(pg.rect, pixmap=pdf.Pixmap(pdf.csRGB, 300, 170, pixels.tobytes(), False))
        doc.save(src)
    with closing(ui.Session(str(src), defer_ocr=True)) as session:
        session.type_blank(dict(page=1, x=30, y=88, rect=[30, 77, 170, 99], value="Test 42"))
        with pdf.open(session.preview) as doc:
            assert doc[0].search_for("Test 42")
            pix = doc[0].get_pixmap()
            result = np.frombuffer(pix.samples, np.uint8).reshape(pixels.shape)
            assert (result[77:99, 30:170].min(axis=2) > 150).sum() > 12
            changed = np.any(pixels != result, axis=2)
            changed[77:99, 30:170] = False
            assert not changed.any()
