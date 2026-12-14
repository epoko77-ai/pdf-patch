"""Exercise the sweep planner on source PDFs made in pytest's temporary directory."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pymupdf as pdf
import pytest

from pdf_patch import ocr


def scan_page(doc, gray):
    page = doc.new_page(width=210, height=160)
    samples = np.full((160, 210), gray, dtype=np.uint8)
    page.insert_image(page.rect, pixmap=pdf.Pixmap(pdf.csGRAY, 210, 160, samples.tobytes(), False))


def plan(src, monkeypatch):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js unavailable")
    module = Path(__file__).resolve().parents[1] / "tools/acceptance/live_sweep.mjs"
    monkeypatch.setenv("PDF_PATCH_PYTHON", sys.executable)
    script = "const {pdfProbe} = await import(process.argv[1]); console.log(JSON.stringify(pdfProbe('plan', {src:process.argv[2]})));"
    return json.loads(subprocess.check_output([node, "--input-type=module", "-e", script, module.as_uri(), str(src)]))


def test_toned_cover_does_not_displace_white_paper_or_real_words(tmp_path, monkeypatch):
    src = tmp_path / "cover.pdf"
    with pdf.open() as doc:
        scan_page(doc, 75)
        scan_page(doc, 235)
        doc[1].insert_text((45, 70), "Verified word")
        doc.save(src)
    actions = {a["action"]: a for a in plan(src, monkeypatch)["actions"]}
    assert actions["blank"]["source"] == "blank paper"
    assert actions["blank"]["page"] == actions["single"]["page"] == actions["long"]["page"] == 2
    assert actions["single"]["old"] in ("Verified", "word")


def test_overlapping_layer_words_keep_the_word_and_click_its_own_ink(tmp_path, monkeypatch):
    src = tmp_path / "overlapping-words.pdf"
    with pdf.open() as doc:
        scan_page(doc, 235)
        pg = doc[0]
        pg.insert_text((40, 65), "HELLO", fontsize=20)
        pg.insert_text((39, 74), "WORLD", fontsize=20)
        doc.save(src)
        words = {w[4]: pdf.Rect(w[:4]) for w in pg.get_text("words")}
    target = next(a for a in plan(src, monkeypatch)["actions"] if a["action"] == "single")
    own = words.pop(target["old"])
    other, = words.values()
    assert pdf.Rect(target["allowed"]) == own
    assert (own.tl + own.br) / 2 in other
    assert pdf.Point(target["at"]) in own and pdf.Point(target["at"]) not in other


@pytest.mark.xfail(strict=False, reason="Known since R40: with the local OCR engine installed the planner takes the "
                   "printed line box, not the slanted hidden word box. Passes without OCR.")
def test_diagonal_hidden_word_clicks_horizontal_print_without_extending_bounds(tmp_path, monkeypatch):
    src = tmp_path / "slanted-layer.pdf"
    with pdf.open() as printout, pdf.open() as doc:
        printed = printout.new_page(width=220, height=140)
        printed.insert_text((40, 65), "HELLO", fontsize=16)
        page = doc.new_page(width=220, height=140)
        page.insert_image(page.rect, pixmap=printed.get_pixmap(matrix=pdf.Matrix(2, 2)))
        page.insert_text((40, 65), "HELLO", fontsize=16, render_mode=3,
                         morph=(pdf.Point(40, 65), pdf.Matrix(-35)))
        hidden = pdf.Rect(page.get_text("words")[0][:4])
        doc.save(src)
    target = next(a for a in plan(src, monkeypatch)["actions"] if a["action"] == "single")
    assert target["old"] == "HELLO" and pdf.Rect(target["allowed"]) == hidden
    assert (hidden.y0 + hidden.y1) / 2 > 70
    assert 50 < target["at"][1] <= 65 and pdf.Point(target["at"]) in hidden


@pytest.mark.parametrize("gray,source", [(75, "toned blank paper"), (6, "dark blank paper"), (0, None)])
def test_textless_scan_keeps_each_applicable_action(tmp_path, monkeypatch, gray, source):
    src = tmp_path / "uniform.pdf"
    with pdf.open() as doc:
        scan_page(doc, gray)
        doc.save(src)
    actions = {a["action"]: a for a in plan(src, monkeypatch)["actions"]}
    if source:
        assert actions["blank"]["source"] == source
    if ocr.available():
        assert all("notApplicable" in actions[k] for k in ("single", "long"))
        if source is None:
            assert "notApplicable" in actions["blank"]
    else:
        assert "unavailable" in actions["single"]


def test_absent_ocr_cannot_certify_a_textless_page(tmp_path, monkeypatch):
    src = tmp_path / "unread.pdf"
    with pdf.open() as doc:
        scan_page(doc, 75)
        doc.save(src)
    monkeypatch.setenv("PDF_PATCH_OCR_MODELS", str(tmp_path / "missing-models"))
    actions = plan(src, monkeypatch)["actions"]
    assert all("unavailable" in a for a in actions if a["action"] != "blank")


@pytest.mark.parametrize("first", [2, 3])
def test_word_probes_step_past_cover_and_flyleaf(tmp_path, monkeypatch, first):
    src = tmp_path / "preface.pdf"
    with pdf.open() as doc:
        for _ in range(6):
            doc.new_page(width=210, height=160)
        for page, word in [(first, "First"), (5, "Fifth"), (6, "Later")]:
            doc[page-1].insert_text((40, 80), word)
        doc.save(src)
    planned = plan(src, monkeypatch)
    assert [p["page"] for p in planned["pages"]] == [1, 2, 3, 4, 5]
    assert [(a["action"], a["page"], a["old"]) for a in planned["actions"] if a["action"] in ("single", "long")] == [
        ("single", first, "First"), ("long", 5, "Fifth")]
