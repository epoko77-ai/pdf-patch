"""Native edit regressions built from PDF text, clipping and font operators."""

from pathlib import Path

import numpy as np
import pymupdf as pdf
import pytest

from pdf_patch import fonts, native_edit, overlay, reflow, session, ui


def raster(page):
    pix = page.get_pixmap(matrix=pdf.Matrix(2, 2))
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)


def assert_exterior(before, after, box):
    changed = (raster(before) != raster(after)).any(axis=2)
    assert changed.any()
    r = (box * 2).irect
    changed[r.y0:r.y1, r.x0:r.x1] = False
    assert not changed.any()


def test_soft_wrap_respects_selected_paragraph_inside_wider_clip(tmp_path):
    src, dst = tmp_path / "source.pdf", tmp_path / "edited.pdf"
    with pdf.open() as doc:
        page = doc.new_page(width=400, height=220)
        page.insert_text((30, 50), "First line of original words\nAnother short line", fontsize=12, lineheight=1.3)
        page.insert_text((30, 87), "Next section", fontsize=13)
        data = b"q 10 120 380 90 re W n\n" + page.read_contents() + b"\nQ"
        page.set_contents(overlay.new_stream_object(doc, "<<>>", data))
        block = reflow.paragraph_targets(page)[0]
        doc.save(src)
    value = "Please review all the updated details before sending it."
    session.apply(src, dst, [session.TextEdit(1, block["rect"], value, "edit_text", scope="paragraph")])
    with pdf.open(src) as old, pdf.open(dst) as saved:
        p = saved[0]
        box = pdf.Rect(block["rect"])
        assert [w[4] for w in p.get_text("words", clip=box)] == value.split()
        assert old[0].search_for("Next section") == p.search_for("Next section")
        assert_exterior(old[0], p, box)
        assert dst.read_bytes().startswith(src.read_bytes()) and saved.version_count == old.version_count + 1


def test_long_word_uses_its_own_block_on_second_page(tmp_path):
    src, dst = tmp_path / "shared.pdf", tmp_path / "changed.pdf"
    with pdf.open() as doc:
        page = doc.new_page(width=520, height=150)
        page.insert_text((30, 50), "Check the data in this application before filing it.")
        page.insert_text((30, 95), "Separate instructions in the next paragraph")
        doc.fullcopy_page(0)
        page = doc[1]
        word = page.search_for("data")[0]
        block = pdf.Rect(reflow.paragraph_targets(page)[0]["rect"])
        doc.save(src)
    session.apply(src, dst, [session.TextEdit(2, list(word), "database", "edit_text", scope="word")])
    with pdf.open(src) as old, pdf.open(dst) as saved:
        assert np.array_equal(raster(old[0]), raster(saved[0]))
        assert_exterior(old[1], saved[1], block)
        assert saved[1].search_for("database")[0].intersects(word)
        assert saved[1].get_text().split() == old[1].get_text().replace("data", "database").split()


def test_erasing_old_black_word_cannot_validate_white_replacement(tmp_path):
    src, dst = tmp_path / "white.pdf", tmp_path / "result.pdf"
    with pdf.open() as doc:
        page = doc.new_page()
        page.insert_text((20, 50), "White", color=(1, 1, 1))
        page.insert_text((55, 50), "black")
        box = pdf.Rect(reflow.paragraph_targets(page)[0]["rect"])
        doc.save(src)
    with pytest.raises(native_edit.EditNotApplied):
        session.apply(src, dst, [session.TextEdit(1, list(box), "New text", "edit_text", scope="paragraph")])
    assert not dst.exists()


def test_filled_and_stroked_word_has_one_search_hit_and_visible_glyphs(tmp_path):
    src, dst = tmp_path / "bold.pdf", tmp_path / "result.pdf"
    with pdf.open() as doc:
        page = doc.new_page(width=200, height=100)
        page.insert_text((30, 50), "Bold text", render_mode=2, border_width=.03)
        box = page.search_for("Bold")[0]
        doc.save(src)
    session.apply(src, dst, [session.TextEdit(1, list(box), "Gold", "edit_text", scope="word")])
    with pdf.open(src) as old, pdf.open(dst) as saved:
        page = saved[0]
        assert page.get_text().split() == ["Gold", "text"]
        assert_exterior(old[0], page, box)
        styles = {}
        for span in page.get_texttrace():
            for u, _, _, r in span["chars"]:
                rect = pdf.Rect(r)
                if (rect.tl + rect.br)/2 in box and not chr(u).isspace():
                    styles.setdefault((u, r), set()).add(span["type"])
        assert "".join(chr(u) for u, _ in styles) == "Gold"
        for (_, r), paints in styles.items():
            assert paints == {0, 1}
            assert min(page.get_pixmap(clip=r, matrix=pdf.Matrix(3, 3)).samples) < 128


def test_tracking_gap_in_korean_compound_keeps_the_source_word():
    face = Path(fonts.__file__).parent / "assets/fonts/NanumGothic-Regular.ttf"
    with pdf.open() as doc:
        page = doc.new_page()
        page.insert_font(fontname="K", fontbuffer=fonts.subset_font(str(face), "대관신청서").buffer)
        page.insert_text((20, 40), "대관신청서", fontname="K", fontsize=14)
        page.insert_text((20, 70), "대관", fontname="K", fontsize=14)
        page.insert_text((52, 70), "신청서", fontname="K", fontsize=14)
        assert any(w[4] == "신청서" for w in ui._positioned_words(page))
        boxes = ui._word_targets(page, scanned=False, allow_ocr=False)
        assert [w["text"] for w in boxes] == ["대관신청서", "대관신청서"]


def test_double_spaced_hanging_paragraph_keeps_its_continuation():
    with pdf.open() as doc:
        page = doc.new_page()
        for x, y, text in [(20, 40, "1) The applicant agrees to"), (32, 61, "provide the details below."),
                           (20, 82, "2) A separate condition.")]:
            page.insert_text((x, y), text, fontsize=10)
        assert [b["text"] for b in reflow.paragraph_targets(page)] == [
            "1) The applicant agrees to provide the details below.", "2) A separate condition."]


def test_broken_cid_prefill_does_not_reclassify_the_page_per_word(monkeypatch):
    with pdf.open() as doc:
        page = doc.new_page(width=180, height=200)
        ref = doc.get_new_xref()
        doc.update_object(ref, "<< /Type /Font /Subtype /Type0 /BaseFont /Broken >>")
        doc.xref_set_key(page.xref, "Resources", f"<< /Font << /Bad {ref} 0 R >> >>")
        data = b"BT /Bad 12 Tf 20 185 Td 15 TL\n" + b"<00300031007F> Tj T*\n" * 10 + b"ET"
        page.set_contents(overlay.new_stream_object(doc, "<<>>", data))
        def unexpected(*args, **kwargs):
            pytest.fail("word prefill requested a new page classification")
        monkeypatch.setattr(ui.inspector, "classify_region", unexpected)
        targets = ui._word_targets(page, scanned=True, allow_ocr=False)
        assert sum(t["text"] == "0" for t in targets) == 10
        assert any(t.get("native") and t["text"] is None for t in targets)
