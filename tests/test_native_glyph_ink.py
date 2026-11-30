"""Native glyph ink and fallback geometry, using only generated documents."""
from contextlib import closing
from pathlib import Path

import numpy as np
from fontTools.ttLib import TTFont
import pypdfium2 as pdfium
import pymupdf as pdf
import pytest

from pdf_patch import fonts, native_edit, overlay, reflow, session


def empty_charproc_form(path):
    with pdf.open() as doc:
        page = doc.new_page(width=180, height=90)
        painted = overlay.new_stream_object(doc, "<<>>", b"600 0 0 0 600 800 d1 100 0 400 700 re f")
        blank = overlay.new_stream_object(doc, "<<>>", b"600 0 0 0 600 800 d1")
        cmap = overlay.new_stream_object(doc, "<<>>", b"begincmap 1 begincodespacerange <00> <ff> "
            b"endcodespacerange 2 beginbfchar <01> <0041> <02> <0058> endbfchar endcmap")
        font = doc.get_new_xref()
        doc.update_object(font, f"""<< /Type /Font /Subtype /Type3 /Name /T1 /FontBBox [0 0 600 800]
            /FontMatrix [.001 0 0 .001 0 0] /FirstChar 1 /LastChar 2 /Widths [600 600]
            /Encoding << /Type /Encoding /Differences [1 /A /X] >> /Resources <<>>
            /ToUnicode {cmap} 0 R /CharProcs << /A {painted} 0 R /X {blank} 0 R >> >>""")
        doc.xref_set_key(page.xref, "Resources", f"<< /Font << /T1 {font} 0 R >> >>")
        page.set_contents(overlay.new_stream_object(doc, "<<>>", b"BT /T1 16 Tf 30 45 Td <010101> Tj ET"))
        box = page.search_for("AAA")[0]
        doc.save(path)
    return box


@pytest.mark.parametrize("scope", ["fixed", "word"])
def test_blank_type3_glyph_in_otherwise_painted_word_uses_installed_face(tmp_path, scope):
    src, dst = tmp_path / "subset.pdf", tmp_path / "edited.pdf"
    box = empty_charproc_form(src)
    session.apply(src, dst, [session.TextEdit(1, list(box), "AXA", "edit_text", scope=scope)])
    with pdf.open(dst) as saved:
        pg = saved[0]
        assert pg.get_text().strip() == "AXA"
        spans = pg.get_texttrace()
        assert all(s["font"] != "T1" for s in spans if any(c[0] == ord("X") for c in s["chars"]))
        target = pg.search_for("X")[0]
        pix = pg.get_pixmap(dpi=300, clip=target)
        assert min(pix.samples) < 128
        assert saved.version_count == 2
    with closing(pdfium.PdfDocument(dst)) as saved, closing(saved[0]) as pg, closing(pg.render(scale=300/72)) as bm:
        r = (target * pdf.Matrix(300/72, 300/72)).irect
        assert np.min(bm.to_numpy()[r.y0:r.y1, r.x0:r.x1]) < 128
    assert dst.read_bytes().startswith(src.read_bytes())


def test_tall_fallback_ascender_fits_digit_footer(tmp_path, monkeypatch):
    # The source subset has only digits. Its replacement face has a tall
    # lowercase ascender that the source sample cannot predict.
    regular = Path(fonts.__file__).parent / "assets/fonts/NanumGothic-Regular.ttf"
    with TTFont(regular) as face:
        glyph = face["glyf"][face.getBestCmap()[ord("l")]]
        for i, (x, y) in enumerate(glyph.coordinates):
            glyph.coordinates[i] = (x, round(1.7*y))
        face.save(tmp_path / regular.name)
    monkeypatch.setenv("PDF_PATCH_FONT_DIRS", str(tmp_path))
    with pdf.open() as doc:
        pg = doc.new_page(width=150, height=100)
        pg.insert_font(fontname="Digits", fontbuffer=fonts.subset_font(regular, "1234567890").buffer)
        pg.insert_text((30, 83), "1234567890", fontsize=11, fontname="Digits")
        box = pdf.Rect(reflow.paragraph_targets(pg)[0]["rect"])
        before = pg.get_pixmap(dpi=300)
        reflow.edit_blocks_document(doc, 1, box, "Please", scope="paragraph")
        assert pg.get_text().strip() == "Please"
        after = pg.get_pixmap(dpi=300)
        def rgb(pix):
            return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
        diff = np.any(rgb(before) != rgb(after), axis=2)
        assert diff.any()
        r = (box * pdf.Matrix(300/72, 300/72)).irect
        assert not diff[:r.y0-1].any()


def test_two_paints_for_one_show_and_two_real_shows_are_distinct():
    with pdf.open() as doc:
        page = doc.new_page(width=160, height=90)
        page.insert_font(fontname="helv")
        stripped = native_edit._InkProof(page)
        style = b"BT /helv 16 Tf 2 Tr 1 0 0 1 20 45 Tm "
        show = style + b"(A) Tj ET"
        ref = overlay.new_stream_object(doc, "<<>>", show)
        page.set_contents(ref)
        assert [s["type"] for s in page.get_texttrace()] == [0, 1]
        stripped.verify(page, [("A", page.rect)])
        doc.update_stream(ref, show + b"\n" + show)
        with pytest.raises(native_edit.EditNotApplied):
            stripped.verify(page, [("A", page.rect)])
