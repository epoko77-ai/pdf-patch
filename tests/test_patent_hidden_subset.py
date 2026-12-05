"""Patent guardrail 4 verification: hidden-layer font subsets preserve exact stock outlines.

Verifies that ``fonts.subset_font`` on ``"helv"`` (and ``"korea"``) produces glyph outlines
and advances identical to PyMuPDF's stock faces for every included glyph, both in memory and
when extracted from saved ``edit-printed`` PDFs, so the hidden searchable layer can never
contain document-derived glyph outlines (docs/PATENT-NOTES.md).
"""
from __future__ import annotations

import io
from pathlib import Path

import pymupdf
import pytest
from fontTools.cffLib import CFFFontSet
from fontTools.pens.recordingPen import DecomposingRecordingPen, RecordingPen
from fontTools.ttLib import TTFont

from pdf_patch import fonts, overlay, session
from scan_fixtures import build_scan_fixture


def _stock_cff_glyphset(stock_face: pymupdf.Font):
    cff = CFFFontSet()
    cff.decompile(io.BytesIO(stock_face.buffer), None)
    top = cff[0]
    top.decompileAllCharStrings()
    return top.CharStrings, top.charset


def _record_outline(glyph_set, glyph_name: str) -> list:
    pen = DecomposingRecordingPen(glyph_set)
    glyph_set[glyph_name].draw(pen)
    return pen.value


@pytest.mark.parametrize(
    "sample_text",
    [
        "XECRET-25",
        "Group, formed (2024) 1,850/42.",
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789",
    ],
)
def test_helvetica_subset_glyph_outlines_and_metrics_match_stock_face(sample_text: str):
    stock = pymupdf.Font("helv")
    sub_face = fonts.subset_font("helv", sample_text)

    assert (sub_face.ascender, sub_face.descender) == (stock.ascender, stock.descender)
    assert sub_face.text_length(sample_text, fontsize=11.5) == pytest.approx(
        stock.text_length(sample_text, fontsize=11.5), abs=1e-5
    )

    stock_charstrings, stock_charset = _stock_cff_glyphset(stock)
    expected_chars = set(sample_text) | {" "}

    with TTFont(io.BytesIO(sub_face.buffer)) as sub_tt:
        assert "CFF " in sub_tt
        assert sub_tt["head"].unitsPerEm == 1000
        assert sub_tt["hhea"].ascent == round(1000 * stock.ascender)
        assert sub_tt["hhea"].descent == round(1000 * stock.descender)

        sub_glyph_set = sub_tt.getGlyphSet()
        cmap = sub_tt.getBestCmap() or {}
        mapped_chars = {chr(code) for code in cmap}
        assert mapped_chars == {ch for ch in expected_chars if stock.has_glyph(ord(ch))}

        notdef_sub = RecordingPen()
        sub_glyph_set[".notdef"].draw(notdef_sub)
        notdef_stock = RecordingPen()
        stock_charstrings[".notdef"].draw(notdef_stock)
        assert notdef_sub.value == notdef_stock.value

        for code, sub_gname in sorted(cmap.items()):
            stock_gid = stock.has_glyph(code)
            assert stock_gid > 0
            stock_gname = stock_charset[stock_gid]

            sub_pen = RecordingPen()
            sub_glyph_set[sub_gname].draw(sub_pen)
            stock_pen = RecordingPen()
            stock_charstrings[stock_gname].draw(stock_pen)
            assert sub_pen.value == stock_pen.value, f"outline mismatch for U+{code:04X} ({chr(code)!r})"

            adv_units, lsb = sub_tt["hmtx"][sub_gname]
            assert lsb == 0
            assert adv_units == round(1000 * stock.glyph_advance(code))
            assert sub_face.glyph_advance(code) == pytest.approx(stock.glyph_advance(code), abs=1e-6)

        assert set(sub_tt.getGlyphOrder()) == {".notdef"} | set(cmap.values())


def test_korea_subset_glyph_outlines_and_metrics_match_stock_face():
    sample_text = "대한민국 신청서 2026년 (인)"
    stock = pymupdf.Font("korea")
    sub_face = fonts.subset_font("korea", sample_text)

    with TTFont(io.BytesIO(stock.buffer)) as stock_tt, TTFont(io.BytesIO(sub_face.buffer)) as sub_tt:
        assert sub_tt["head"].unitsPerEm == stock_tt["head"].unitsPerEm
        stock_gs = stock_tt.getGlyphSet()
        sub_gs = sub_tt.getGlyphSet()
        stock_cmap = stock_tt.getBestCmap() or {}
        sub_cmap = sub_tt.getBestCmap() or {}

        expected_codes = {ord(ch) for ch in (set(sample_text) | {" "}) if ord(ch) in stock_cmap}
        assert set(sub_cmap.keys()) == expected_codes

        for code, sub_gname in sorted(sub_cmap.items()):
            stock_gname = stock_cmap[code]
            assert _record_outline(sub_gs, sub_gname) == _record_outline(stock_gs, stock_gname)
            assert sub_tt["hmtx"][sub_gname][0] == stock_tt["hmtx"][stock_gname][0]


def _assert_pdf_fonts_match_stock_faces(pdf_path: Path) -> None:
    stock_helv = pymupdf.Font("helv")
    helv_cs, helv_charset = _stock_cff_glyphset(stock_helv)
    stock_kr = TTFont(io.BytesIO(pymupdf.Font("korea").buffer))
    try:
        kr_gs = stock_kr.getGlyphSet()
        kr_cmap = stock_kr.getBestCmap() or {}
        with pymupdf.open(pdf_path) as saved:
            embedded = saved[0].get_fonts(full=True)
            assert embedded
            for f_info in embedded:
                fxref = f_info[0]
                fname, _ext, ftype, fbuf = saved.extract_font(fxref)
                assert ftype != "Type3"
                assert fbuf
                with TTFont(io.BytesIO(fbuf)) as emb_tt:
                    emb_gs = emb_tt.getGlyphSet()
                    emb_cmap = emb_tt.getBestCmap() or {}
                    assert emb_cmap
                    if "Helvetica" in fname:
                        for code, gname in emb_cmap.items():
                            p_emb = RecordingPen()
                            emb_gs[gname].draw(p_emb)
                            p_stk = RecordingPen()
                            helv_cs[helv_charset[stock_helv.has_glyph(code)]].draw(p_stk)
                            assert p_emb.value == p_stk.value
                    else:
                        assert "Droid Sans Fallback" in fname
                        for code, gname in emb_cmap.items():
                            assert _record_outline(emb_gs, gname) == _record_outline(kr_gs, kr_cmap[code])
    finally:
        stock_kr.close()


def test_embedded_hidden_fonts_in_saved_pdf_and_scan_edit_equal_stock_outlines(tmp_path: Path):
    # 1. Direct overlay.insert_hidden_text path.
    src = tmp_path / "base.pdf"
    dst = tmp_path / "with_hidden.pdf"
    with pymupdf.open() as doc:
        doc.new_page(width=300, height=200)
        doc.save(src)

    with overlay.open_copy(str(src), str(dst)) as doc:
        page = doc[0]
        overlay.insert_hidden_text(page, pymupdf.Rect(30, 40, 120, 56), "ORDER-2026")
        overlay.insert_hidden_text(page, pymupdf.Rect(30, 80, 140, 96), "신청서확인")
        overlay.save_incremental(doc)
    _assert_pdf_fonts_match_stock_faces(dst)

    # 2. Public `session.apply` `edit_printed` scan edit path (both ASCII Helvetica and Korean Droid Sans Fallback).
    fx = build_scan_fixture("ccitt", scenario="beside_rule", with_ocr=True)
    scan_src = fx.write(tmp_path / "scan_src.pdf")
    scan_dst = tmp_path / "scan_dst.pdf"
    w_ascii = fx.word("2024", line=0)
    w_kr = fx.word("합계", line=1)
    session.apply(
        scan_src,
        scan_dst,
        [
            session.TextEdit(1, list(w_ascii.rect_pt), "2042", "edit_printed", scope="word"),
            session.TextEdit(1, list(w_kr.rect_pt), "건수", "edit_printed", scope="word"),
        ],
    )
    _assert_pdf_fonts_match_stock_faces(scan_dst)
