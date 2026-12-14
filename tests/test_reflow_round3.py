"""Regression fixtures for word-processor layout, scan text locality, and target discovery."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pymupdf as pdf
import pytest

from pdf_patch import inspector, overlay, reflow, session, ui


def test_native_tj_displacements_keep_exact_footer_origins():
    with pdf.open() as doc:
        page = doc.new_page(width=240, height=130)
        page.insert_text((17.725, 50), "Doc footer", fontname="helv", fontsize=11)
        box = page.search_for("Doc")[0]
        def suffix():
            return [c for s in page.get_texttrace() for c in s["chars"] if c[2][0] > box.x1+1]
        before = suffix()
        reflow.edit_native_document(doc, 1, box, "Xoc", within_block=True)
        assert page.get_text().split() == ["Xoc", "footer"]
        assert suffix() == before


def test_word_wraps_and_grows_before_compression():
    with pdf.open() as doc:
        page = doc.new_page(width=300, height=230)
        page.insert_text((20, 40), "Seed text for testing\nLast line has words", fontsize=12, lineheight=1.25)
        page.insert_text((20, 80), "Footnote", fontsize=9)
        page.insert_text((182, 40), "Other column", fontsize=10)
        footnote = page.search_for("Footnote")[0]
        other = page.search_for("Other column")[0]
        value = "updated detail before submission"
        report = reflow.edit_native_document(doc, 1, page.search_for("Seed")[0], value, within_block=True)
        assert report["scale_x"] == report["font_scale"] == 1
        assert page.get_text().split() == (value + " text for testing Last line has words Footnote Other column").split()
        assert page.search_for("Other column") == [other]
        assert page.search_for("Footnote")[0].y0 > footnote.y0 + 12


def test_filled_and_stroked_paragraph_preserves_each_glyph_and_both_paints():
    with pdf.open() as doc:
        page = doc.new_page(width=320, height=220)
        page.insert_text((20, 40), "First source sentence\nSecond source line", fontsize=12,
                         render_mode=2, border_width=.04)
        box = reflow.paragraph_targets(page)[0]["rect"]
        value = "Updated details\nfor this request"
        reflow.edit_blocks_document(doc, 1, box, value, scope="paragraph")
        assert [w[4] for w in page.get_text("words")] == value.split()
        paints = {}
        for span in page.get_texttrace():
            for char, gid, origin, rect in span["chars"]:
                if not chr(char).isspace():
                    paints.setdefault((char, gid, origin, rect), set()).add(span["type"])
        assert "".join(chr(c) for c, _, _, _ in paints) == "".join(value.split())
        for (_, _, _, rect), events in paints.items():
            assert events == {0, 1}
            assert min(page.get_pixmap(matrix=pdf.Matrix(3, 3), clip=rect).samples) < 100


def test_automatic_growth_moves_two_lower_blocks_without_distorting_them(tmp_path):
    src, dst = tmp_path / "layout.pdf", tmp_path / "result.pdf"
    with pdf.open() as doc:
        page = doc.new_page(width=310, height=240)
        page.insert_text((18, 30), "Original text here\nSecond line here", fontsize=12)
        page.insert_text((18, 67), "FIRST", fontsize=10, color=(0, .5, 0))
        page.insert_text((18, 101), "SECOND", fontsize=14)
        page.draw_line((150, 5), (150, 230))
        page.insert_text((175, 67), "Other column", fontsize=10)
        target = reflow.paragraph_targets(page)[0]["rect"]
        doc.save(src)
    value = "\n".join(["Edited line"] * 7)
    report, = session.apply(src, dst, [session.TextEdit(1, target, value, "edit_text", scope="paragraph")])
    assert report["blocks_changed"] == 3
    assert report["font_scale"] == report["scale_x"] == 1
    with pdf.open(src) as old, pdf.open(dst) as doc:
        assert dst.read_bytes().startswith(src.read_bytes()) and doc.version_count == old.version_count + 1
        page = doc[0]
        assert page.get_text().split() == value.split() + ["FIRST", "SECOND", "Other", "column"]
        for token in ("FIRST", "SECOND"):
            a, = [pdf.Rect(w[:4]) for w in old[0].get_text("words") if w[4] == token]
            b, = [pdf.Rect(w[:4]) for w in page.get_text("words") if w[4] == token]
            assert b.y0 > a.y0 + 12
            assert (a.x0, a.width, a.height) == pytest.approx((b.x0, b.width, b.height), abs=.001)
        clip = pdf.Rect(149, 0, 310, 240)
        assert old[0].get_pixmap(clip=clip).samples == page.get_pixmap(clip=clip).samples


def test_hidden_edit_retains_exact_origins_in_same_show_and_after_next_line():
    with pdf.open() as doc:
        page = doc.new_page(width=340, height=130)
        page.insert_font(fontname="helv")
        stream = b"BT /helv 11 Tf 3 Tr 17 TL 21.375 98.25 Td (First OLD unchanged) Tj T* (Next line) Tj ET"
        page.set_contents(overlay.new_stream_object(doc, "<<>>", stream))
        def chars():
            return [c for s in page.get_texttrace() if s["type"] == 3 for c in s["chars"]]
        before = chars()
        box = pdf.Rect(before[6][3]) | before[8][3]
        reflow._replace_hidden_run(page, [box], [("NEW", box)])
        after = chars()
        assert "".join(chr(c[0]) for c in after) == "First NEW unchangedNext line"
        assert before[:6] == after[:6] and before[9:] == after[9:]


def test_overlapping_ocr_words_match_the_correct_hidden_baseline():
    with pdf.open() as doc:
        page = doc.new_page(width=150, height=100)
        page.insert_text((20, 40), "United", fontsize=10, render_mode=3)
        page.insert_text((20, 48), "Department", fontsize=10, render_mode=3)
        spans = inspector.text_spans(page)
        token, strip = ui._hidden_run(spans, pdf.Rect(18, 37, 82, 50), "Department", page.rotation_matrix)
        assert token == "Department"
        cy = (strip[1] + strip[3]) / 2
        source = pdf.Rect(spans[1].chars[0][2])
        assert cy == pytest.approx((source.y0+source.y1)/2)


def test_tall_ocr_box_leaves_barcode_pixels_intact(tmp_path):
    src, dst = tmp_path / "scan.pdf", tmp_path / "result.pdf"
    with pdf.open() as original, pdf.open() as scan:
        ink = original.new_page(width=190, height=130)
        for x in range(43, 83, 4):
            ink.draw_rect((x, 25, x+2, 54), color=None, fill=(0, 0, 0))
        ink.insert_text((43, 70), "85890", fontsize=14)
        ink.insert_text((43, 110), "Footer", fontsize=12)
        page = scan.new_page(width=190, height=130)
        page.insert_image(page.rect, pixmap=ink.get_pixmap(matrix=pdf.Matrix(3, 3)))
        bounds = pdf.Rect(42, 52, 86, 73)
        overlay.insert_hidden_text(page, bounds, "85890")
        overlay.insert_hidden_text(page, ink.search_for("Footer")[0], "Footer")
        scan.save(src)
    with overlay.open_copy(str(src), str(dst)) as doc:
        plan = reflow.plan_scan_line_shift(doc[0], bounds, "1859085890", layer_rect=bounds, use_ocr=False)
        assert plan.ok and plan.font_scale >= .9 and plan.scale_x >= .8
        reflow.apply_scan_line_shift(doc, plan)
        overlay.save_incremental(doc)
    with pdf.open(src) as old, pdf.open(dst) as saved:
        assert saved[0].get_text().split() == ["1859085890", "Footer"]
        assert old[0].search_for("Footer") == saved[0].search_for("Footer")
        for clip in [(0, 0, 190, 55), (0, 84, 190, 130)]:
            opts = dict(clip=clip, matrix=pdf.Matrix(3, 3))
            assert old[0].get_pixmap(**opts).samples == saved[0].get_pixmap(**opts).samples


def test_live_target_discovery_distinguishes_empty_pages_and_single_line(tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js unavailable")
    blank, header = tmp_path / "blank.pdf", tmp_path / "header.pdf"
    with pdf.open() as doc:
        for _ in range(6):
            doc.new_page(width=240, height=120)
        doc[0].draw_line((20, 80), (190, 80))
        doc[5].insert_text((20, 50), "Outside sample")
        doc.save(blank)
        doc[1].insert_text((20, 50), "Document identification")
        doc.save(header)
    module = (Path(__file__).resolve().parents[1] / "tools/acceptance/live_sweep.mjs").as_uri()
    script = """const {pdfProbe} = await import(process.argv[1]);
        console.log(JSON.stringify(process.argv.slice(2).map(src => pdfProbe('plan', {src}).actions)));"""
    result = subprocess.run([node, "--input-type=module", "-e", script, module, str(blank), str(header)],
                            env={**os.environ, "PDF_PATCH_PYTHON": sys.executable},
                            capture_output=True, check=True, text=True, encoding="utf-8")
    empty, targets = json.loads(result.stdout)
    assert {a["action"] for a in empty} == {"single", "long"}
    assert all(a["notApplicable"] for a in empty)
    assert {a["action"] for a in targets} == {"single", "long", "paragraph"}
    assert all(a["page"] == 2 and a["old"] for a in targets)
    assert next(a for a in targets if a["action"] == "paragraph")["source_rows"] == 1
