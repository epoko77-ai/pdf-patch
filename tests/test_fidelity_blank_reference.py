"""Blank type must be measured against the printed line and the appropriate glyph bodies."""

from contextlib import ExitStack

import numpy as np
import pymupdf as pdf
import pytest

from acceptance.fidelity import _Render, _unruled_body, compare_fidelity
from pdf_patch import ui


@pytest.mark.parametrize(("face", "source", "value"), [
    ("tiro", "INITIALS", "42"), ("cour", "FAT", "333"), ("helv", "letter", "text"),
])
@pytest.mark.parametrize("fault", ["", "size", "weight"])
@pytest.mark.parametrize("scan", [False, True], ids=["native", "image-only"])
def test_blank_compares_the_new_spelling_in_the_source_face(face, source, value, fault, scan):
    with pdf.open() as a, pdf.open() as b, ExitStack() as stack:
        for doc in (a, b):
            p = doc.new_page(width=200, height=100)
            p.insert_text((10, 35), source, fontsize=18, fontname=face)
        p.insert_text((70, 70), value, fontsize=13 if fault == "size" else 18, fontname=face,
                      render_mode=2 if fault == "weight" else 0, border_width=.12)
        old, = a[0].get_text("words")
        new = p.get_text("words")[-1]
        click = [70, 35+(old[1]+old[3])/2]
        pages = [a[0], p]
        if scan:
            for i, page in enumerate(pages):
                raster = stack.enter_context(pdf.open()).new_page(width=page.rect.width, height=page.rect.height)
                raster.insert_image(raster.rect, pixmap=page.get_pixmap(matrix=pdf.Matrix(5, 5)))
                pages[i] = raster
        stats, errors = compare_fidelity(*pages, old[:4], [new], original_text=source, blank_at=click, scan=scan)
    assert stats["words"][0]["stroke_metric"] == "source face"
    if fault:
        assert ("fidelity: ink height" if fault == "size" else "fidelity: stroke width") in errors
    else:
        assert not errors, stats


@pytest.mark.parametrize("fault", ["", "size", "weight"])
def test_ruled_scan_uses_only_the_disconnected_printed_letters(fault):
    with ExitStack() as stack:
        pages = []
        source_box = pdf.Rect(18, 19, 77, 40)
        for saved in (False, True):
            art = stack.enter_context(pdf.open()).new_page(width=200, height=100)
            art.insert_text((20, 35), "INITIALS", fontsize=14)
            art.draw_rect((5, 19, 95, 40), width=1)
            sheet = stack.enter_context(pdf.open()).new_page(width=200, height=100)
            if saved:
                art.insert_text((110, 75), "42", fontsize=20 if fault == "size" else 14,
                                render_mode=2 if fault == "weight" else 0, border_width=.15)
            sheet.insert_image(sheet.rect, pixmap=art.get_pixmap(matrix=pdf.Matrix(6, 6)))
            pages.append(sheet)
        stats, errors = compare_fidelity(*pages, source_box, [(104, 56, 145, 83, "42")], scan=True,
                                         original_text="INITIALS", blank_at=(110, 69.5))
    metric, = stats["words"]
    assert metric["source_height_pt"] < 12
    if fault:
        assert ("fidelity: ink height" if fault == "size" else "fidelity: stroke width") in errors
    else:
        assert stats["source_face_match"]["face"] == "Helvetica"
        assert metric["stroke_metric"] == "source face"
        assert not errors, stats


def test_cut_off_side_rules_require_a_complete_separated_word():
    ink = np.zeros((38, 100), dtype=bool)
    ink[:, 2:4] = ink[:, 97:99] = True
    ink[9:29, 16:23] = ink[9:29, 70:77] = True
    ink[21:23, 43:51] = True
    assert _unruled_body(ink, "4-2") == (slice(9, 29), slice(16, 77))
    assert _unruled_body(ink, "41-2") is None
    ink[22, :17] = True
    assert _unruled_body(ink, "4-2") is None


@pytest.mark.parametrize("letter", ["I", "l", "1"])
def test_thin_scan_body_beside_faint_bridge(letter):
    with pdf.open() as doc:
        page = doc.new_page(width=40, height=20)
        render = _Render(page, None, page.rect, 1)
        render.rgb = np.full((20, 40, 3), 250, np.uint8)
        render.rgb[3:17, 3:8] = 54
        render.rgb[4:16, 16] = 54
        render.rgb[3:17, 25:32] = 54
        render.rgb[9, 11] = 241       # speck on paper
        render.rgb[9, 17:25] = 241   # faint bridge between the last two bodies
        body = render.measure(page.rect, "R" + letter + "A").bodies[1]
        assert (body.char, body.height, body.bottom) == (letter, 12, 16)
        render.rgb[4:16, 16] = 250
        with pytest.raises(ValueError, match="no visible ink"):
            render.measure(page.rect, "R" + letter + "A")


@pytest.mark.parametrize("fault", ["", "taller t", "heavier t"])
def test_scan_checks_the_short_ascender_even_when_the_word_height_matches(fault):
    with ExitStack() as stack:
        pages = []
        for saved in (False, True):
            art = stack.enter_context(pdf.open()).new_page(width=230, height=110)
            art.insert_text((20, 40), "Title", fontsize=18)
            if saved:
                x = 110.
                for c in "Title":
                    size = 21 if c == "t" and fault == "taller t" else 18
                    art.insert_text((x, 78), c, fontsize=size,
                                    render_mode=2 if c == "t" and fault == "heavier t" else 0,
                                    border_width=.07)
                    x += pdf.get_text_length(c, fontsize=size)
            page = stack.enter_context(pdf.open()).new_page(width=230, height=110)
            page.insert_image(page.rect, pixmap=art.get_pixmap(matrix=pdf.Matrix(6, 6)))
            pages.append(page)
        stats, errors = compare_fidelity(*pages, (18, 22, 65, 45), [(108, 59, 159, 83, "Title")],
                                         scan=True, original_text="Title", blank_at=(110, 71.5))
    if fault:
        failures = [g for g in stats["glyph_failures"] if g["letter"] == "t"]
        assert failures and failures[0]["source_letters"] == ["t"]
        if fault == "taller t":
            assert failures[0]["height_ratio"] > 1.08 and "fidelity: ink height" in errors
        else:
            assert failures[0]["stroke_ratio"] > 1.20 and "fidelity: stroke width" in errors
    else:
        assert not errors, stats


def test_incomplete_pdf_layer_cannot_hide_a_nearer_printed_line(monkeypatch):
    with pdf.open() as scan, pdf.open() as printout:
        art = printout.new_page(width=230, height=300)
        for y, token in [(40, "Local"), (270, "Footer")]:
            art.insert_text((32, y), token, fontsize=14)
        sheet = scan.new_page(width=230, height=300)
        sheet.insert_image(sheet.rect, pixmap=art.get_pixmap(matrix=pdf.Matrix(3, 3)))
        sheet.insert_text((32, 270), "Footer", fontsize=14, render_mode=3)
        monkeypatch.setattr(ui.local_ocr, "available", lambda: True)
        monkeypatch.setattr(ui.local_ocr, "page_words", lambda pg: art.get_text("words"))
        pt = pdf.Point(47, 55)
        words = ui.blank_scan_words(sheet, pt, dark=False, allow_ocr=True)
        assert ui.blank_reference(words, pt)[4] == "Local"


@pytest.mark.parametrize("rotation", [0, 90])
def test_backdrop_style_uses_eligible_column_word(rotation):
    with pdf.open() as doc:
        p = doc.new_page(width=400, height=400)
        p.set_rotation(rotation)
        for point, text, size, font in [((30, 60), "TITLE", 42, "hebo"), ((30, 126), "Body", 15, "tiro"),
                                        ((170, 95), "Aside", 8, "cour")]:
            p.insert_text(pdf.Point(point)*p.derotation_matrix, text, fontsize=size, fontname=font, rotate=rotation)
        pt = pdf.Point(52, 81)
        assert ui.blank_reference(p.get_text("words"), pt, p.rotation_matrix)[4] == "Body"
        style = ui._native_blank_style(p, pt)
        assert style["font_name"] == "Times-Roman"
        assert style["size_pt"] == pytest.approx(15)


def test_rotated_blank_measures_neighbors_on_the_displayed_line():
    with pdf.open() as a, pdf.open() as b:
        for doc in (a, b):
            p = doc.new_page(width=200, height=200)
            p.set_rotation(90)
            for x, y, word in [(20, 40, "Test"), (64, 40, "Next"), (20, 75, "Side")]:
                p.insert_text(pdf.Point(x,y)*p.derotation_matrix, word, fontsize=15, rotate=90)
        p.insert_text(pdf.Point(100,130)*p.derotation_matrix, "Test", fontsize=15, rotate=90)
        src = next(w for w in a[0].get_text("words") if w[4] == "Test")
        dst = p.get_text("words")[-1]
        center = ((pdf.Rect(src[:4]).tl + pdf.Rect(src[:4]).br)/2)*p.rotation_matrix
        stats, errors = compare_fidelity(a[0], p, src[:4], [dst], original_text="Test",
                                         blank_at=(100, center.y+90))
        assert stats["same_line_neighbors"] == 1
        assert not errors, stats


@pytest.mark.parametrize("mark_width, expected", [(1, True), (7, False)])
def test_dust_on_unprinted_paper_is_distinct_from_a_body_sized_mark(monkeypatch, mark_width, expected):
    from acceptance import fidelity

    monkeypatch.setattr(fidelity.ocr, "page_words", lambda *args, **kwargs: [])
    with pdf.open() as doc:
        page = doc.new_page(width=140, height=80)
        page.draw_rect(page.rect, color=None, fill=(.88, .85, .8))
        page.draw_rect((50, 30, 50 + mark_width, 30.8), color=None, fill=(0, 0, 0))
        match, flat = fidelity._regional_reference(page, (75, 40))
        assert match is None
        assert flat is expected


@pytest.mark.parametrize("spelling", ["101", "1O1"])
def test_sideways_folio_uses_transverse_cap_height(spelling):
    from pdf_patch.scanstyle import _printed_blank_ink

    with pdf.open() as doc:
        page = doc.new_page(width=90, height=90)
        page.insert_text((40, 65), spelling, fontsize=14, rotate=90)
        box = pdf.Rect(29, 41, 42, 66)
        zoom = 8
        pix = page.get_pixmap(matrix=pdf.Matrix(zoom, zoom))
        style = _printed_blank_ink(page, box, spelling, zoom, pix)
        sample = _Render(page, None, page.rect, zoom).measure(box, spelling, ruled_reference=True)
        assert 9 <= style["height"] <= 11
        assert abs(style["height"] - sample.height) <= .5
        assert abs(sample.bottom - ((box.y0 + box.y1 + sample.height) / 2)) < .01


def test_hidden_text_over_pictures_or_several_lines_is_disputed():
    with pdf.open() as doc:
        page = doc.new_page(width=160, height=100)
        for left in (10, 40, 70):
            page.draw_rect((left, 24, left+28, 52), width=1)
        assert ui._conflicting_scan_target(page, pdf.Rect(9, 16, 99, 60), "UUU", [])
        rows = [(10, y, 120, y+6, "", n) for n, y in enumerate((63, 74, 85))]
        assert ui._conflicting_scan_target(page, pdf.Rect(38, 63, 63, 91), ".,", rows)
        assert not ui._conflicting_scan_target(page, pdf.Rect(38, 63, 42, 69), ".", rows)
