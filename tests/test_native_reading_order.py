"""Generated PDFs exercise source-order writes and the downloaded-page ink oracle."""
from pathlib import Path

import pymupdf as pdf
import pytest

from acceptance.pdf_oracle import native_glyph_ink, replacement_in_order
from pdf_patch import fonts, native_edit, overlay, reflow, session


@pytest.mark.parametrize("scope,value", [
    ("fixed", "관리규정울"), ("word", "관리규정울"), ("word", "관리규정울관리규정"),
    ("paragraph", "기숙사 관리규정울 준수하며 서류를 제출한다"),
])
def test_mixed_hangul_runs_stay_in_the_sentence(tmp_path, scope, value):
    src, dst = tmp_path / "subset.pdf", tmp_path / "corrected.pdf"
    sentence = "기숙사 관리규정을 준수하며 서류를 제출한다"
    regular = Path(fonts.__file__).parent / "assets/fonts/NanumGothic-Regular.ttf"
    with pdf.open() as doc:
        pg = doc.new_page(width=310, height=180)
        pg.insert_font(fontname="F1", fontbuffer=fonts.subset_font(regular, sentence).buffer)
        pg.insert_text((23, 28), "Header")
        pg.insert_text((23, 70), sentence, fontsize=12, fontname="F1")
        pg.insert_text((23, 130), "Footer")
        old = sentence if scope == "paragraph" else "관리규정을"
        if scope == "paragraph":
            box = next(b["rect"] for b in reflow.paragraph_targets(pg) if b["text"] == sentence)
        else:
            box = pg.search_for(old)[0]
        doc.save(src)
    session.apply(src, dst, [session.TextEdit(1, list(box), value, "edit_text", scope=scope)])
    with pdf.open(src) as original, pdf.open(dst) as saved:
        pg = saved[0]
        assert pg.get_text().split() == ["Header", *sentence.replace(old, value).split(), "Footer"]
        assert replacement_in_order(original[0], pg, old, value)
        assert pg.search_for("Footer") == original[0].search_for("Footer")
        if scope == "word" and len(value) > len(old):
            changed = pg.search_for("준수하며")[0]
            assert changed.x0 > original[0].search_for("준수하며")[0].x0 or changed.y0 > box.y1
        assert saved.version_count == original.version_count + 1
        assert dst.read_bytes().startswith(src.read_bytes())


def test_splice_keeps_tj_cursor_line_matrix_and_text_state(tmp_path):
    src, dst = tmp_path / "operators.pdf", tmp_path / "corrected.pdf"
    with pdf.open() as doc:
        pg = doc.new_page(width=290, height=160)
        pg.insert_font(fontname="cour")
        data = (b"q 1.2 0 0 1.1 5 3 cm BT /cour 12 Tf 83 Tz 2 Ts 14 TL 15 110 Td (Header) Tj "
                b"3 0.2 (First ) \" [(OL) -30 (D next)] TJ ( tail) Tj (Footer) ' ET Q")
        pg.set_contents(overlay.new_stream_object(doc, "<<>>", data))
        rect = pg.search_for("OLD")[0]
        doc.save(src)
    native_edit.edit_text(src, dst, 1, rect, "NEW")
    with pdf.open(src) as original, pdf.open(dst) as saved:
        before, after = original[0], saved[0]
        assert after.get_text() == before.get_text().replace("OLD", "NEW")
        for word in ["Header", "First", "next", "tail", "Footer"]:
            assert tuple(after.search_for(word)[0]) == pytest.approx(tuple(before.search_for(word)[0]), abs=.0001)
        for word in ["Header", "Footer"]:
            assert before.get_pixmap(clip=before.search_for(word)[0]).samples == after.get_pixmap(clip=after.search_for(word)[0]).samples


@pytest.mark.parametrize("mode", [0, 1, 2])
def test_native_oracle_requires_ink_from_each_show(mode):
    with pdf.open() as doc:
        pg = doc.new_page(width=160, height=90)
        pg.insert_text((20, 50), "AB", fontname="cour", fontsize=16, render_mode=mode, border_width=.06)
        result = native_glyph_ink(pg, pg.rect, "AB")
        assert "error" not in result and len(result["ink_px"]) == 2 and min(result["ink_px"]) > 0


@pytest.mark.parametrize("defect", ["white", "ignored", "transparent", "clipped", "covered", "double", "two_paints"])
def test_other_ink_cannot_validate_an_invisible_or_extra_glyph(defect):
    with pdf.open() as doc:
        pg = doc.new_page(width=150, height=90)
        pg.insert_font(fontname="cour")
        style = b"BT /cour 16 Tf 1 0 0 1 32 40 Tm "
        show = style + b"(B) Tj ET"
        faulty = {
            "white": b"1 g " + show,
            "ignored": style + b"3 Tr (B) Tj ET",
            "transparent": b"/Clear gs " + show,
            "clipped": b"0 0 4 4 re W n " + show,
            "covered": show,
            "double": show + b" " + show,
            "two_paints": show + b" " + style + b"1 Tr (B) Tj ET",
        }[defect]
        resources = int(doc.xref_get_key(pg.xref, "Resources")[1].split()[0])
        doc.xref_set_key(resources, "ExtGState", "<< /Clear << /ca 0 /CA 0 >> >>")
        data = b"BT /cour 16 Tf 20 40 Td (A) Tj ET q " + faulty + b" Q 32 38 m 43 52 l S"
        pg.set_contents(overlay.new_stream_object(doc, "<<>>", data))
        if defect == "covered":
            # An opaque image with its own contrasting ink covers only B.
            pix = pdf.Pixmap(pdf.csRGB, pdf.IRect(0, 0, 4, 4), False)
            pix.clear_with(250)
            pix.set_pixel(1, 1, (15, 15, 15))
            pg.insert_image(pdf.Rect(31, 29, 46, 56), pixmap=pix)
        assert "error" in native_glyph_ink(pg, pg.rect, "AB")


@pytest.mark.parametrize("name,paint,visible", [("letter", True, True), ("letter", False, False),
                                                  (".notdef", True, False)])
def test_type3_character_code_zero_requires_a_named_painted_charproc(name, paint, visible):
    with pdf.open() as doc:
        pg = doc.new_page(width=150, height=90)
        proc = overlay.new_stream_object(doc, "<<>>", b"600 0 0 0 600 800 d1 " +
                                         (b"60 20 400 720 re f" if paint else b""))
        cmap = overlay.new_stream_object(doc, "<<>>", b"begincmap 1 begincodespacerange <00> <ff> "
            b"endcodespacerange 1 beginbfchar <00> <0042> endbfchar endcmap")
        font = doc.get_new_xref()
        doc.update_object(font, f"""<< /Type /Font /Subtype /Type3 /Name /T1 /FontBBox [0 0 600 800]
            /FontMatrix [.001 0 0 .001 0 0] /FirstChar 0 /LastChar 0 /Widths [600]
            /Encoding << /Type /Encoding /Differences [0 /{name}] >> /Resources <<>>
            /ToUnicode {cmap} 0 R /CharProcs << /{name} {proc} 0 R >> >>""")
        doc.xref_set_key(pg.xref, "Resources", f"<< /Font << /T1 {font} 0 R >> >>")
        stripped = native_edit._InkProof(pg)
        pg.set_contents(overlay.new_stream_object(doc, "<<>>", b"BT /T1 16 Tf 20 50 Td <00> Tj ET"))
        if visible:
            stripped.verify(pg, [("B", pg.rect)])
        else:
            with pytest.raises(native_edit.EditNotApplied):
                stripped.verify(pg, [("B", pg.rect)])
        assert ("error" not in native_glyph_ink(pg, pg.rect, "B")) == visible


def test_extraction_oracle_rejects_visible_word_appended_after_footer():
    with pdf.open() as src, pdf.open() as bad:
        for doc, lines in [(src, [(40, "Old"), (80, "Footer")]), (bad, [(80, "Footer"), (40, "New")])]:
            pg = doc.new_page()
            for y, text in lines:
                pg.insert_text((20, y), text)
        assert not replacement_in_order(src[0], bad[0], "Old", "New")


def test_normalized_fallback_keeps_the_surviving_tj_prefix_and_suffix(tmp_path, monkeypatch):
    src, dst = tmp_path / "fallback.pdf", tmp_path / "saved.pdf"
    with pdf.open() as doc:
        pg = doc.new_page(width=220, height=100)
        pg.insert_font(fontname="cour")
        # The producer resets the cursor before the suffix within the same BT.
        data = (b"BT /cour 12 Tf 2 Tr 20 50 Td (Before ) Tj (Old) Tj "
                b"1 0 0 1 104 50 Tm (After) Tj ET")
        pg.set_contents(overlay.new_stream_object(doc, "<<>>", data))
        rect = pg.search_for("Old")[0]
        doc.save(src)

    def unindexable(*args):
        raise ValueError("source font unavailable for reuse")

    monkeypatch.setattr(native_edit, "_remove", unindexable)
    report = native_edit.edit_text(src, dst, 1, rect, "New")
    with pdf.open(dst) as saved:
        assert report["strategy"] == "installed"
        assert saved[0].get_text().split() == ["Before", "New", "After"]


def test_covering_one_glyph_of_a_single_show_cannot_borrow_sibling_ink():
    with pdf.open() as doc:
        pg = doc.new_page(width=150, height=90)
        pg.insert_text((20, 50), "AB", fontname="cour", fontsize=16)
        box = pg.search_for("B")[0]
        pg.draw_rect(box, fill=(1, 1, 1), color=None)
        pg.draw_line(box.tl, box.br, color=(0, 0, 0))
        proof = native_glyph_ink(pg, pg.rect, "AB")
        assert proof.get("error") == "glyph knockout produced no visible pixels"
        assert proof["ink_px"][0] > 0 and proof["ink_px"][1] == 0
