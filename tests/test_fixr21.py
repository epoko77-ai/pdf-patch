"""Tracked OCR lettering, blank reference selection, and retained sweep evidence."""
from contextlib import closing
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image
import pymupdf as pdf
import pytest

from acceptance.fidelity import blank_reference, stationary_hidden_swap
from pdf_patch import ui


def tracked_scan(path, drift):
    with pdf.open() as printout, pdf.open() as scan:
        pg = printout.new_page(width=320, height=150)
        sheet = scan.new_page(width=320, height=150)
        pg.draw_rect(pg.rect, fill=(.04,)*3, color=None)
        for i, char in enumerate("ROUND"):
            pg.insert_text((65+i*9, 70), char, fontsize=13, fontname="hebo", color=(.67,)*3)
        sheet.insert_image(sheet.rect, pixmap=pg.get_pixmap(matrix=pdf.Matrix(4, 4)))
        for i, char in enumerate("ROUND"):
            sheet.insert_text((65+i*9-drift, 70-drift/3), char+" ", fontsize=13, fontname="hebo", render_mode=3)
        # Trigger the regional grouping used by a deck with a coarse OCR line.
        sheet.insert_text((160, 110), "Neighbour", render_mode=3)
        scan.save(path)


def letter_masks(page, clip):
    pix = page.get_pixmap(clip=clip, dpi=288, colorspace=pdf.csGRAY)
    ink = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width) > 90
    cuts = np.flatnonzero(np.diff(np.pad(ink.any(axis=0), 1))).reshape(-1, 2)
    letters = []
    for left, right in cuts:
        glyph = ink[:, left:right]
        cropped = Image.fromarray(glyph[glyph.any(axis=1)])
        letters.append(np.asarray(cropped.resize((48, 48), Image.Resampling.NEAREST)))
    return letters


@pytest.mark.parametrize("drift", [0, 6])
def test_word_click_preserves_printed_suffix(tmp_path, monkeypatch, drift):
    src = tmp_path/"tracked.pdf"
    tracked_scan(src, drift)
    box = pdf.Rect(65, 60, 111, 71)
    monkeypatch.setattr(ui.local_ocr, "available", lambda: True)
    monkeypatch.setattr(ui.local_ocr, "page_words", lambda page: [(*box, "ROUND", 0, 0, 0)])
    with closing(ui.Session(str(src))) as app:
        hits = [w for w in app.word_targets(1) if (box.tl+box.br)/2 in pdf.Rect(w["rect"])]
        assert [w["text"] for w in hits] == ["ROUND"]
        word, = hits
        app.correct_text(dict(page=1, rect=word["rect"], layer_rect=word["layer_rect"], scope="word", value="XOUND"))
        assert app.report[-1]["cloned_count"] == 4
        assert Path(app.preview).read_bytes().startswith(src.read_bytes())
        with pdf.open(src) as old, pdf.open(app.preview) as saved:
            a, b = old[0], saved[0]
            replacement, = [w for w in b.get_text("words") if w[4] == "XOUND"]
            assert stationary_hidden_swap(a, b, box, "ROUND", replacement)
            old_letters, new_letters = [letter_masks(pg, box + (-3, -3, 3, 3)) for pg in (a, b)]
            assert len(old_letters) == len(new_letters) == 5
            # A one-character drift can still give perfect word-wide colour
            # and weight while visibly spelling XROUN. Check each silhouette.
            for i, actual in enumerate(new_letters[1:], 1):
                difference = [np.count_nonzero(actual != source) for source in old_letters]
                assert difference.index(min(difference)) == i
            b.insert_text((160, 125), "stray", render_mode=3)
            assert not stationary_hidden_swap(a, b, box, "ROUND", replacement)


@pytest.mark.parametrize("rotation", [0, 90])
def test_blank_column_excludes_display_title_and_adjacent_column(rotation):
    with pdf.open() as doc:
        pg = doc.new_page(width=400, height=400)
        pg.set_rotation(rotation)
        displayed = [((5, 20, 390, 213), "BREACH"), ((36, 230, 88, 241), "Body"),
                     ((94, 230, 151, 241), "line"), ((193, 163, 251, 174), "Aside")]
        words = [(*(pdf.Rect(r)*pg.derotation_matrix), t) for r,t in displayed]
        assert blank_reference(words, (120, 169), pg.rotation_matrix)[4] == "line"
        assert blank_reference(words, (166, 236), pg.rotation_matrix)[4] == "line"


@pytest.mark.skipif(sys.platform == "win32", reason="Internal live_sweep.mjs CLI is developed and run on macOS only; "
                    "on Windows it exits 1 without output (12/14 CI). Not a product path.")
def test_target_page_and_200dpi_crops_on_rotated_page(tmp_path, monkeypatch):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js unavailable")
    src, dst = tmp_path/"pages.pdf", tmp_path/"edited.pdf"
    module = Path(__file__).resolve().parents[1]/"tools/acceptance/live_sweep.mjs"
    script = """const {pdfProbe} = await import(process.argv[1]);
        console.log(JSON.stringify(pdfProbe(process.argv[2], JSON.parse(process.argv[3]))));"""
    monkeypatch.setenv("PDF_PATCH_PYTHON", sys.executable)
    def probe(op, **args):
        return json.loads(subprocess.check_output([node, "--input-type=module", "-e", script,
                                                   module.as_uri(), op, json.dumps(args)]))
    with pdf.open() as doc:
        for i in range(6):
            p = doc.new_page(width=200, height=160)
            p.insert_text((30, 70), "FIRST ROUND")
        p.set_rotation(90)
        doc.save(src)
    cli = [node, str(module), "--docs", str(src), "--page", "6", "--dry-run", "--keep-pdfs", "--target"]
    [action] = json.loads(subprocess.check_output([*cli, "ROUND"]))["actions"]
    assert (action["old"], action["value"], action["page"]) == ("ROUND", "XOUND", 6)
    [long] = json.loads(subprocess.check_output([*cli, "ROUND", "--action", "long"]))["actions"]
    assert (long["old"], long["value"], long["page"]) == ("ROUND", "XOUNDROUND", 6)
    missing = subprocess.run([*cli, "absent"], capture_output=True, text=True, encoding="utf-8")
    assert missing.returncode == 1
    assert json.loads(missing.stdout)["actions"][0]["unavailable"]
    # A failed verdict must retain the actual evidence on the rotated device grid.
    shutil.copyfile(src, dst)
    crops = [str(tmp_path/(side+".png")) for side in ("before", "after")]
    report = probe("verify", src=str(src), dest=str(dst), target=action, crops=crops)
    assert report["errors"]
    with pdf.open(src) as doc:
        expected = doc[5].get_pixmap(dpi=200, clip=pdf.Rect(report["allowed_display_pt"]))
        for crop in crops:
            with Image.open(crop) as image:
                assert image.info["dpi"] == pytest.approx((200, 200), abs=.1)
                assert image.size == (expected.width, expected.height)
                assert image.tobytes() == expected.samples
