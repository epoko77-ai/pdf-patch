"""Blank insertion can match a printed row without an OCR engine or prior API calls."""
from contextlib import closing
from pathlib import Path

import numpy as np
import pymupdf
import pytest

from pdf_patch import ui


@pytest.mark.parametrize("rotation", [0, 90])
def test_pixels_survive_immediate_apply_and_replay(tmp_path, monkeypatch, rotation):
    src = tmp_path / "two-columns.pdf"
    with pymupdf.open() as art, pymupdf.open() as scan:
        paper = art.new_page(width=260, height=220)
        paper.insert_text((20, 60), "HHHH", fontsize=20, color=(.1, .2, .5))
        paper.insert_text((116, 85), "Label", fontsize=8)
        paper.draw_line((8, 72), (230, 72), color=(.1,.1,.1))
        page = scan.new_page(width=220 if rotation else 260, height=260 if rotation else 220)
        page.insert_image(page.rect, pixmap=paper.get_pixmap(matrix=pymupdf.Matrix(3,3)), rotate=rotation)
        page.set_rotation(rotation)
        scan.save(src)
    monkeypatch.setattr(ui.local_ocr, "page_words", lambda *a, **k: pytest.fail("cold edit requested OCR"))
    with closing(ui.Session(str(src), allow_ocr=False)) as editor:
        # A prefetch can finish on the server after the browser has sent Enter.
        # The cached OCR spelling must not replace the draft's pixel observation.
        editor._blank_targets[editor.preview, 1] = [
            {"rect": [115, 78, 136, 86], "text": "Label"},
        ]
        editor._blank_words[editor.doc_id, editor.version, 1] = {
            "words": [{"rect": [20, 45, 76, 61], "text": "lateOCR"}],
        }
        assert editor.type_blank(dict(page=1, x=30, y=97, rect=[30,80,170,114],
                                      pixel_reference=None, value="42"))["can_undo"]
        op, = editor.edits.values()
        assert op.sample_text is None
        result = Path(editor.preview).read_bytes()
        assert result.startswith(src.read_bytes())
        with pymupdf.open(stream=result) as saved:
            pg = saved[0]
            assert pg.get_text().strip() == "42"
            box = pymupdf.Rect(pg.get_text("words")[0][:4]) * pg.rotation_matrix
            pix = pg.get_pixmap(clip=box, matrix=pymupdf.Matrix(3,3), alpha=False)
            rgb = np.frombuffer(pix.samples_mv, np.uint8).reshape(pix.height, pix.width, 3)
            core = rgb[rgb[:,:,0] < 85]
            assert len(core) and np.allclose(np.median(core, axis=0), [26,51,128], atol=5)
            rows = np.flatnonzero((rgb[:,:,0] < 140).any(axis=1))
            assert 12 <= (rows[-1]-rows[0]+1)/3 <= 16
            original_pixels = pg.get_pixmap().samples
        recipe = editor.recipe()
    with closing(ui.Session(str(src), allow_ocr=False)) as reopened:
        reopened.load_recipe(recipe)
        with pymupdf.open(reopened.preview) as replay:
            assert replay[0].get_pixmap().samples == original_pixels
