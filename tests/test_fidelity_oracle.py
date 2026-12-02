"""Source-only typography controls for editable text and flattened PDF pages."""
from pathlib import Path

import numpy as np
import pymupdf as pdf
import pytest

from acceptance.fidelity import compare_fidelity, delta_e2000
from pdf_patch import overlay, reflow
from pdf_patch.geometry import placements


def _word(page, text, *, fault=""):
    size, baseline = 20, 50
    color = (1., .88, .54)
    if fault in ("tiny grey", "tiny"):
        size *= .45
    if fault in ("tiny grey", "colour"):
        color = (.35, .35, .35)
    if fault == "baseline":
        baseline += 3
    if fault == "one tiny grey":
        prefix = text[:-1]
        page.insert_text((24, baseline), prefix, fontsize=size, fontname="hebo", color=color)
        x = 24 + pdf.get_text_length(prefix, fontname="hebo", fontsize=size)
        page.insert_text((x, baseline), text[-1], fontsize=size*.45, fontname="hebo", color=(.4,.4,.4))
    else:
        page.insert_text((24, baseline), text, fontsize=size, fontname="hebo", color=color,
                     render_mode=2 if fault == "weight" else 0, border_width=.12,
                     fill=color, stroke_opacity=1)
    page.insert_text((106, 50), "NEAR", fontsize=20, fontname="hebo", color=(1., .88, .54))


def _fixture(path: Path, text, scan, fault):
    with pdf.open() as ink, pdf.open() as output:
        page = ink.new_page(width=210, height=76)
        page.draw_rect(page.rect, color=None, fill=(.025, .05, .10))
        _word(page, text, fault=fault)
        if fault == "stray text":
            page.insert_text((25.4, 48.5), "I", fontsize=3, color=(1.,.88,.54))
        if fault in ("speck", "faint speck"):
            # An old H upright survives in the open left corner of a T.
            color = (.04, .061, .112) if fault == "faint speck" else (1., .88, .54)
            page.draw_rect((25.5, 47, 27.2, 49), color=None, fill=color)
        if scan:
            pg = output.new_page(width=210, height=76)
            pg.insert_image(pg.rect, pixmap=page.get_pixmap(matrix=pdf.Matrix(4, 4)))
            pg.insert_text((24, 50), text, fontsize=20, fontname="hebo", render_mode=3)
            pg.insert_text((106, 50), "NEAR", fontsize=20, fontname="hebo", render_mode=3)
            output.save(path)
        else:
            ink.save(path)


@pytest.mark.parametrize("scan", [False, True], ids=["native", "scan"])
@pytest.mark.parametrize(("fault", "expected"), [
    ("", ()), ("tiny grey", ("ink height", "ink colour", "stroke width")),
    ("colour", ("ink colour",)), ("baseline", ("baseline",)), ("weight", ("stroke width",)),
    ("speck", ("residual old ink",)), ("faint speck", ("residual old ink",)),
    ("stray text", ("residual old ink",)), ("one tiny grey", ("ink height", "ink colour")),
])
def test_rendered_fidelity(tmp_path, scan, fault, expected):
    src, dst = tmp_path/"before.pdf", tmp_path/"after.pdf"
    _fixture(src, "HALL", scan, "")
    _fixture(dst, "TALL", scan, fault)
    with pdf.open(src) as a, pdf.open(dst) as b, pdf.open() as print_plate:
        old, near = a[0].get_text("words")
        new = (*old[:4], "TALL") if fault == "one tiny grey" else b[0].get_text("words")[0]
        # The target's painted glyph mask is made on a clean plate, independently
        # of the downloaded raster. A speck inside its word box stays detectable.
        stencil = None
        if scan:
            page = print_plate.new_page(width=210, height=76)
            page.insert_text((24, 50), "TALL", fontsize=20, fontname="hebo")
            pix = page.get_pixmap(matrix=pdf.Matrix(4, 4), colorspace=pdf.csGRAY)
            stencil = ((np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width) < 255),
                       placements(a[0])[0])
        stats, errors = compare_fidelity(a[0], b[0], old[:4], [new], scan=scan,
                                         original_text="HALL", stencil=stencil)
        assert stats["same_line_neighbors"] == 1
        if expected:
            assert all("fidelity: "+e in errors for e in expected), (errors, stats)
        else:
            assert errors == [] and stats["residual_old_px"] == 0


def test_colour_difference_is_ciede2000():
    # IEC sRGB primaries, converted to D65 Lab.
    assert delta_e2000((255, 0, 0), (0, 255, 0)) == pytest.approx(86.61, abs=.03)
    assert delta_e2000((128, 128, 128), (128, 128, 128)) == 0


@pytest.mark.parametrize(("fault", "error"), [
    ("", None), ("first baseline", "baseline"), ("leading", "baseline"),
    ("skipped row", "baseline"), ("indent", "paragraph alignment"),
    ("one lowered glyph", "baseline"), ("short capitals", "ink height"),
    ("heavy", "stroke width"),
])
def test_rewrapped_paragraph_uses_its_authored_grid(fault, error):
    with pdf.open() as before, pdf.open() as after:
        src = before.new_page(width=280, height=140)
        dst = after.new_page(width=280, height=140)
        for row, line in enumerate(("right away", "much bigger")):
            src.insert_text((20, 38 + 24*row), line, fontsize=16)
        for row, line in enumerate(("FIT", "looks", "slightly bigger")):
            x, y = 20, 38 + 24*row
            if fault == "first baseline" and row == 0:
                y += 3
            if fault == "leading":
                y += 2*row
            if fault == "skipped row" and row:
                y += 24
            if fault == "indent" and row == 1:
                x += 5
            if fault == "one lowered glyph" and row == 0:
                dst.insert_text((x, y), "FI", fontsize=16)
                dst.insert_text((x + pdf.get_text_length("FI", fontsize=16), y+2), "T", fontsize=16)
            else:
                dst.insert_text((x, y), line, fontsize=13 if fault == "short capitals" and row == 0 else 16,
                                render_mode=2 if fault == "heavy" else 0, border_width=.13)
        stats, errors = compare_fidelity(src, dst, (17, 18, 135, 68), dst.get_text("words"), paragraph=True)
        if error:
            assert "fidelity: "+error in errors, (errors, stats)
        else:
            assert errors == []
            assert [row["expected_pt"] for row in stats["line_grid"]] == [38, 62, 86]
            assert all(row["edge_offset_pt"] == 0 for row in stats["line_grid"])


@pytest.mark.parametrize(("fault", "error"), [("", None), ("short", "ink height"), ("bold", "stroke width")])
def test_native_ink_on_textured_paper(fault, error):
    with pdf.open() as before, pdf.open() as after:
        texture = np.full((80, 150, 3), 255, dtype=np.uint8)
        texture[33:37, :] = 0
        paper = pdf.Pixmap(pdf.csRGB, 150, 80, texture.tobytes(), False)
        for doc, word in [(before, "HALL"), (after, "TALL")]:
            page = doc.new_page(width=150, height=80)
            page.insert_image(page.rect, pixmap=paper)
            page.insert_text((22, 48), word, fontname="hebo", fontsize=15 if fault == "short" and doc is after else 20,
                             render_mode=2 if fault == "bold" and doc is after else 0, border_width=.15)
        old, = before[0].get_text("words")
        stats, errors = compare_fidelity(before[0], after[0], old[:4], after[0].get_text("words"), original_text="HALL")
        if error:
            assert "fidelity: "+error in errors, (errors, stats)
        else:
            assert errors == [] and stats["residual_old_px"] == 0


def test_direct_source_selection_on_diagonal_ocr(tmp_path):
    src, dst = tmp_path/"diagonal.pdf", tmp_path/"edited.pdf"
    with pdf.open() as source, pdf.open() as scan:
        pg = source.new_page(width=240, height=160)
        pg.insert_text((25,65), "AUTHOR", fontsize=16)
        pg.insert_text((100,65), "WOOLF", fontsize=16)
        sheet = scan.new_page(width=240, height=160)
        sheet.insert_image(sheet.rect, pixmap=pg.get_pixmap(matrix=pdf.Matrix(3,3)))
        sheet.insert_text((25,65), "AUTHOR", fontsize=16, render_mode=3)
        sheet.insert_text((100,65), "WOOLF", fontsize=16, render_mode=3,
                          morph=(pdf.Point(100,65), pdf.Matrix(-35)))
        scan.save(src)
    with overlay.open_copy(str(src), str(dst)) as doc:
        page = doc[0]
        source = page.search_for("WOOLF")[0]
        plan = reflow.plan_scan_line_shift(page, source, "WAVES", use_ocr=False)
        assert plan.ok and plan.slanted_layer is not None
        assert plan.rect[2] > source.x1 and pdf.Rect(plan.rect).height < source.height
        reflow.apply_scan_line_shift(doc, plan)
        overlay.save_incremental(doc)
    with pdf.open(dst) as saved:
        assert saved[0].get_text().split() == ["AUTHOR", "WAVES"]
