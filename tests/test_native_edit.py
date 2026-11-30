"""Native text edits must preserve the old revision and all surrounding page content."""

import io
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pymupdf as pdf
import pytest
from fontTools.ttLib import TTFont
from PIL import ImageFont

from pdf_patch.cli import main
from pdf_patch.fonts import subset_font
from pdf_patch.native_edit import edit_text
from pdf_patch.overlay import new_stream_object

ROOT = Path(__file__).resolve().parents[1]


def _word(page, word):
    return pdf.Rect(next(w[:4] for w in page.get_text("words") if w[4] == word))


def _inside(box, rect):
    return (box & rect).get_area() > .5 * box.get_area()


def _outside_words(page, rect):
    return Counter((w[4], *(round(v, 2) for v in w[:4])) for w in page.get_text("words")
                   if not _inside(pdf.Rect(w[:4]), rect))


def _render(page, zoom):
    pix = page.get_pixmap(matrix=pdf.Matrix(zoom, zoom))
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)


def _check(src, dst, rect, old, new, number=0):
    assert dst.read_bytes().startswith(src.read_bytes())
    with pdf.open(src) as a, pdf.open(dst) as b:
        before, after = a[number], b[number]
        assert "edit-native" in b.get_xml_metadata()
        words = [w[4] for w in after.get_text("words") if _inside(pdf.Rect(w[:4]), rect)]
        assert new in words and old not in words
        assert _outside_words(before, rect) == _outside_words(after, rect)
        for zoom in (1, 2, 3):
            changed = (_render(before, zoom) != _render(after, zoom)).any(axis=2)
            assert changed.any()
            region = ((rect + (-1, -1, 1, 1)) * before.rotation_matrix * zoom).irect
            changed[max(0, region.y0):region.y1, max(0, region.x0):region.x1] = False
            assert not changed.any(), f"{changed.sum()} collateral pixels at {zoom}x"
        for info in before.get_fonts():
            xref = info[0]
            assert a.xref_object(xref) == b.xref_object(xref)
            assert a.extract_font(xref)[3] == b.extract_font(xref)[3]


@pytest.mark.parametrize("old,new,strategy", [
    ("2026년", "2062년", "reuse"), ("2026년", "2025년", "installed"),
    ("생년월일", "신청금액", "reuse"), ("생년월일", "홍길동", "installed"),
])
def test_subset_form(forms_dir, tmp_path, old, new, strategy):
    form = forms_dir / "form01-native.pdf"
    dst = tmp_path / "result.pdf"
    with pdf.open(form) as doc:
        rect = _word(doc[0], old)
    report = edit_text(str(form), str(dst), 1, rect, new)
    assert report["strategy"] == strategy
    _check(form, dst, rect, old, new)
    with pdf.open(dst) as doc:
        assert old not in doc.get_xml_metadata() and new not in doc.get_xml_metadata()
        if strategy == "installed":
            xref = next(f[0] for f in doc[0].get_fonts() if f[4] == report["resource"])
            with TTFont(io.BytesIO(doc.extract_font(xref)[3])) as embedded:
                missing = "5" if new == "2025년" else new
                assert set(embedded.getBestCmap()) == set(map(ord, missing))
                assert embedded["maxp"].numGlyphs < 40


@pytest.mark.parametrize("builtin,family,nanum,blank", [
    ("helv", "Helvetica", "NanumGothic-Regular.ttf", True),
    ("tiro", "Times-Roman", "NanumMyeongjo-Regular.ttf", False),
])
def test_unencodable_installed_font_uses_same_class_nanum(tmp_path, monkeypatch, builtin, family, nanum, blank):
    bundled = ROOT / "src/pdf_patch/assets/fonts"
    installed = tmp_path / "fonts"
    installed.mkdir()
    # Both candidates match the PDF family by filename. One maps 김 to an
    # empty outline, the other has no entry for it in the Unicode cmap.
    new = "김"
    buf = subset_font(str(bundled / nanum), new if blank else "A").buffer
    with TTFont(io.BytesIO(buf)) as tt:
        if blank:
            cmap = tt.getBestCmap()
            tt["glyf"][cmap[ord(new)]] = tt["glyf"][cmap[ord(" ")]]
        tt.save(installed / (family + ".ttf"))
    src, dst = tmp_path / "form.pdf", tmp_path / "edited.pdf"
    with pdf.open() as doc:
        page = doc.new_page(width=200, height=120)
        page.insert_text((30, 65), "OLD", fontname=builtin, fontsize=14)
        rect = _word(page, "OLD")
        doc.save(src)

    monkeypatch.setenv("PDF_PATCH_FONT_DIRS", str(installed))
    error = "installed subset cannot encode" if blank else "installed font lacks U\\+AE40"
    with pytest.raises(ValueError, match=error):
        edit_text(str(src), str(dst), 1, rect, new)
    assert not dst.exists()

    monkeypatch.setenv("PDF_PATCH_FONT_DIRS", os.pathsep.join(map(str, (installed, bundled))))
    report = edit_text(str(src), str(dst), 1, rect, new)
    assert report["strategy"] == "installed" and report["font"] == nanum and not report["font_exact"]
    _check(src, dst, rect, "OLD", new)
    with pdf.open(dst) as doc:
        assert len(doc[0].get_fonts()) == 2  # original and successful fallback


@pytest.mark.parametrize("index,old,new,strategy", [
    (1, "제8호", "제9호", "installed"), (2, "【별지제13호서식】", "【별지제23호서식】", "reuse"),
    (4, "①신청인1)", "①신청인2)", "reuse"), (8, "2026.", "3026.", "reuse"),
    (15, "1.", "2.", "reuse"), (23, "2021~2023년", "3021~2023년", "reuse"),
])
def test_hancom(tmp_path, index, old, new, strategy):
    name = f"kr-form-{index:02d}"
    src = ROOT / "corpus/raw" / name / (name + ".pdf")
    if not src.is_file():
        pytest.skip(f"{name} missing from local corpus")
    with pdf.open(src) as doc:
        rect = _word(doc[0], old)
    dst = tmp_path / "edited.pdf"
    report = edit_text(str(src), str(dst), 1, rect, new)
    assert report["strategy"] == strategy
    _check(src, dst, rect, old, new)


def _sample(tmp_path):
    src = tmp_path / "source.pdf"
    with pdf.open() as doc:
        pg = doc.new_page(width=320, height=240)
        pg.insert_font(fontname="helv")
        pg.set_contents(new_stream_object(doc, "<<>>", (
            b"q 100 0 0 36 32 115 cm BI /W 1 /H 1 /BPC 8 /CS /RGB ID "
            b"\xd0\xf0\xf0 EI Q\n"
            b"q BT /helv 16 Tf .1 .3 .6 rg 77 Tz 1 0 0 1 56 128 Tm (2025) Tj ET Q\n"
            b"q BT /helv 16 Tf 77 Tz 3 Tr 1 0 0 1 56 128 Tm (2025) Tj ET Q\n"
            b"q 1 w 88 118 m 88 147 l S Q\n"
        )))
        pg.insert_text((95, 112), "RIGHT")
        pg.add_redact_annot(pdf.Rect(230, 160, 260, 170), fill=False)
        pg.set_cropbox(pdf.Rect(12, 9, 310, 230))
        pg.set_rotation(90)
        doc.save(src)
    return src


def test_crop_rotation_inline_image_hidden_text_and_pending_redaction(tmp_path):
    src, dst = _sample(tmp_path), tmp_path / "out.pdf"
    with pdf.open(src) as doc:
        pg = doc[0]
        rect = _word(pg, "2025")
        original = pg.get_texttrace()[0]
        prior = _render(pg, 2)
    report = edit_text(str(src), str(dst), 1, rect, "2026")
    assert report["strategy"] == "reuse" and report["scale"] == pytest.approx(77, abs=.001)
    assert report["align"] == "right"
    assert dst.read_bytes().startswith(src.read_bytes())
    with pdf.open(dst) as doc:
        pg = doc[0]
        hidden = [s for s in pg.get_texttrace() if s["type"] == 3]
        assert ["".join(chr(c[0]) for c in s["chars"]) for s in hidden] == ["2025"]
        new = next(s for s in pg.get_texttrace() if "".join(chr(c[0]) for c in s["chars"]) == "2026")
        assert new["color"] == pytest.approx(original["color"])
        assert new["chars"][0][2] == pytest.approx(original["chars"][0][2], abs=.001)
        assert len(list(pg.annots(types=[pdf.PDF_ANNOT_REDACT]))) == 1
        region = ((rect + (-1, -1, 1, 1)) * pg.rotation_matrix * 2).irect
        diff = (prior != _render(pg, 2)).any(axis=2)
        assert diff.any()
        diff[region.y0:region.y1, region.x0:region.x1] = False
        assert not diff.any()


@pytest.mark.parametrize("align", ["left", "right", "center", "auto"])
def test_alignment(tmp_path, align):
    src, dst = tmp_path / "in.pdf", tmp_path / "out.pdf"
    with pdf.open() as doc:
        pg = doc.new_page()
        pg.insert_text((70, 120), "12345", fontsize=12)
        doc.save(src)
        rect = _word(pg, "12345")
    report = edit_text(str(src), str(dst), 1, rect, "42", align=align)
    with pdf.open(dst) as doc:
        new = _word(doc[0], "42")
    effective = "right" if align == "auto" else align
    assert report["align"] == effective and report["scale"] == pytest.approx(100)
    index = {"left": 0, "right": 1, "center": 2}[effective]
    def anchor(r):
        return (r.x0, r.x1, (r.x0 + r.x1) / 2)[index]
    assert anchor(new) == pytest.approx(anchor(rect), abs=.001)
    _check(src, dst, rect, "12345", "42")


def test_cell_border_limits_expansion(tmp_path):
    src, dst = tmp_path / "in.pdf", tmp_path / "out.pdf"
    with pdf.open() as doc:
        pg = doc.new_page()
        pg.insert_text((70, 120), "A", fontsize=12)
        pg.draw_line((88, 100), (88, 130))
        doc.save(src)
    rect = pdf.Rect(68, 100, 170, 124)
    report = edit_text(str(src), str(dst), 1, rect, "AMOUNT")
    assert report["align"] == "left" and report["scale"] == pytest.approx(85)
    assert report["size"] == pytest.approx(12 * .92)
    assert report["overflow"]
    with pdf.open(dst) as doc:
        assert _word(doc[0], "AMOUNT").x1 - 88 == pytest.approx(report["extra_width_pt"], abs=.01)
    _check(src, dst, rect, "A", "AMOUNT")


@pytest.mark.parametrize("room,scale,size_factor", [
    (32, 100, 1), (28.8 * .90, 90, 1), (28.8 * .85 * .96, 85, .96), (18, 85, .92),
])
def test_width_policy_at_next_printed_character(tmp_path, room, scale, size_factor):
    src, dst = tmp_path / "in.pdf", tmp_path / "out.pdf"
    em, x = 12, 70
    # Four Courier letters advance 28.8 pt. The literal trailing space in
    # the source is usable. Keep 0.25 em before the next printed character.
    next_x = x + room + .25 * em
    with pdf.open() as doc:
        pg = doc.new_page()
        pg.insert_text((x, 120), "A ", fontname="cour", fontsize=em)
        pg.insert_text((next_x, 120), "N", fontname="cour", fontsize=em)
        rect = _word(pg, "A")
        doc.save(src)
    report = edit_text(str(src), str(dst), 1, rect, "ABCD")
    assert report["size"] == pytest.approx(em * size_factor, abs=.001)
    assert report["scale"] == pytest.approx(scale, abs=.001)
    with pdf.open(dst) as doc:
        spans = doc[0].get_texttrace()
        assert next(c[2][0] for s in spans for c in s["chars"] if c[0] == ord("N")) == pytest.approx(next_x)
        assert "".join(chr(c[0]) for s in spans for c in s["chars"]).strip() == "ABCD N"
        end = next(c[3][2] for s in spans for c in s["chars"] if c[0] == ord("D"))
        assert end == pytest.approx(x + 28.8 * scale / 100 * size_factor, abs=.001)
        assert report["extra_width_pt"] == pytest.approx(max(0, end + .25 * em - next_x), abs=.001)
        assert report["overflow"] == (room == 18)


def test_hancom_inline_date_uses_whitespace_on_both_sides(tmp_path):
    src, dst = tmp_path / "inline-date.pdf", tmp_path / "date.pdf"
    with pdf.open() as doc:
        pg = doc.new_page()
        # Leave 21 pt for the new date between the two quarter-em margins.
        for x, value in ((40, "L"), (54, "1."), (74.2, "R")):
            pg.insert_text((x, 60), value, fontname="cour", fontsize=12)
        box = _word(pg, "1.")
        doc.save(src)
    report = edit_text(str(src), str(dst), 1, box, "11.")
    assert report["size"] == pytest.approx(12, abs=.02)
    assert 95 < report["scale"] < 100 and not report["overflow"]
    with pdf.open(dst) as doc:
        chars = [c for s in doc[0].get_texttrace() for c in s["chars"]]
        assert "".join(chr(c[0]) for c in chars) == "L11.R"
        new = chars[1:4]
        prev, following = chars[0][3][2], chars[4][3][0]
        for gap in (new[0][3][0] - prev, following - new[-1][3][2]):
            assert gap == pytest.approx(.25 * report["size"], abs=.01)


@pytest.fixture
def type3_title(tmp_path):
    """Anonymous subset with five bold Gothic image-mask CharProcs and no descriptor."""
    path = tmp_path / "title.pdf"
    face = ImageFont.truetype(str(ROOT / "src/pdf_patch/assets/fonts/NanumGothic-Regular.ttf"), 128)
    alphabet = "위임장인서"
    with pdf.open() as doc:
        page = doc.new_page(width=180, height=100)
        procedures = []
        for code, ch in enumerate(alphabet, 1):
            mask, (x, y) = face.getmask2(ch, mode="L", anchor="ls", stroke_width=4, stroke_filled=True)
            w, h = mask.size
            bitmap = np.asarray(mask).reshape(h, w) > 127
            bits = np.packbits(bitmap, axis=1).tobytes().hex()
            stream = (f"128 0 -8 -32 136 144 d1 q {w} 0 0 {h} {x} {-y-h} cm "
                      f"BI /W {w} /H {h} /IM true /BPC 1 /D [1 0] /F /AHx ID {bits}> EI Q")
            ref = new_stream_object(doc, "<<>>", stream.encode())
            procedures.append(f"/g{code} {ref} 0 R")
        mappings = " ".join(f"<{code:02x}><{ord(ch):04x}>" for code, ch in enumerate(alphabet, 1))
        cmap = new_stream_object(doc, "<<>>", ("begincmap 1 begincodespacerange <00> <ff> "
            f"endcodespacerange 5 beginbfchar {mappings} endbfchar endcmap").encode())
        font = doc.get_new_xref()
        doc.update_object(font, f"""<< /Type /Font /Subtype /Type3 /Name /T4
            /FontBBox [-8 -32 136 144] /FontMatrix [.0078125 0 0 .0078125 0 0]
            /Encoding << /Type /Encoding /Differences [1 /g1 /g2 /g3 /g4 /g5] >>
            /FirstChar 1 /LastChar 5 /Widths [128 128 128 128 128]
            /Resources << >> /ToUnicode {cmap} 0 R /CharProcs << {' '.join(procedures)} >> >>""")
        doc.xref_set_key(page.xref, "Resources", f"<< /Font << /T4 {font} 0 R >> >>")
        page.set_contents(new_stream_object(doc, "<<>>", b"BT /T4 16 Tf 32 60 Td [<01> -50 <02> -50 <03>] TJ ET"))
        doc.save(path)
    return path


def test_type3_charproc_paint_is_removed(type3_title, tmp_path):
    src, dst = type3_title, tmp_path / "type3.pdf"
    with pdf.open(src) as doc:
        pg = doc[0]
        rect = pg.search_for("위")[0]
        before = _render(pg, 3)
        # Empty just this CharProc to make an independent reference for removal.
        proc = int(doc.xref_get_key(pg.get_fonts()[0][0], "CharProcs/g1")[1].split()[0])
        doc.update_stream(proc, b"128 0 -8 -32 136 144 d1")
        with pdf.open(stream=doc.tobytes()) as reference:
            erased = _render(reference[0], 3)
        assert np.any(before != erased)
    report = edit_text(str(src), str(dst), 1, rect, "서")
    assert report["strategy"] == "reuse" and report["removed"] == 1
    assert dst.read_bytes().startswith(src.read_bytes())
    with pdf.open(dst) as doc:
        pg = doc[0]
        assert pg.get_text().strip() == "서임장"
        new = pg.get_texttrace()[0]
        assert new["font"] == "T4" and [c[0] for c in new["chars"]] == [ord("서")]
        assert np.any(_render(pg, 3) != erased)
        # Knock out the new CharProc alone and compare with the independently
        # erased source, including both untouched suffix glyphs.
        proc = int(doc.xref_get_key(pg.get_fonts()[0][0], "CharProcs/g5")[1].split()[0])
        doc.update_stream(proc, b"128 0 -8 -32 136 144 d1")
        with pdf.open(stream=doc.tobytes()) as muted:
            np.testing.assert_array_equal(_render(muted[0], 3), erased)


def test_anonymous_bold_title_reuses_two_glyphs_and_weights_the_missing_one(type3_title, tmp_path, monkeypatch):
    from acceptance.pdf_oracle import compare_title

    monkeypatch.setenv("PDF_PATCH_FONT_DIRS", str(ROOT / "src/pdf_patch/assets/fonts"))
    dst = tmp_path / "mixed.pdf"
    with pdf.open(type3_title) as doc:
        rect = doc[0].search_for("위임장")[0]
    report = edit_text(str(type3_title), str(dst), 1, rect, "확인서")
    _check(type3_title, dst, rect, "위임장", "확인서")
    assert set(report["resources"]) == {"T4", "PatchFont1"} and not report["overflow"]
    with pdf.open(dst) as doc:
        pg = doc[0]
        fonts = pg.get_fonts()
        assert len(fonts) == 2
        xref = next(f[0] for f in fonts if f[4] == "PatchFont1")
        with TTFont(io.BytesIO(doc.extract_font(xref)[3])) as subset:
            assert set(subset.getBestCmap()) == {ord("확")}
        trace = pg.get_texttrace()
        assert "".join(chr(c[0]) for s in trace if s["font"] == "T4" for c in s["chars"]) == "인서"
        assert {s["type"] for s in trace if s["font"] != "T4"} == {0, 1}
        assert "Gothic" in report["font"] or "Sans" in report["font"]
        with pdf.open(type3_title) as source:
            _, failures = compare_title(source[0], pg, rect, "위임장", "확인서")
            assert not failures
        mixed = _render(pg, 3)
        rect = _word(pg, "확인서")
    again = tmp_path / "reused.pdf"
    assert edit_text(str(dst), str(again), 1, rect, "확인서")["strategy"] == "reuse"
    with pdf.open(again) as doc:
        np.testing.assert_array_equal(_render(doc[0], 3), mixed)



def _digit_font(page):
    """Use a TrueType descendant for CIDToGIDMap, even on hosts with only CFF form fonts."""
    for xref, ext, _, _, name, encoding in page.get_fonts():
        if name == "san" and ext == "ttf" and encoding == "Identity-H":
            return xref, name, pdf.Font(fontbuffer=page.parent.extract_font(xref)[3])
    font = subset_font("korea", "026년도")
    return page.insert_font(fontname="Digits", fontbuffer=font.buffer), "Digits", font


def test_nonidentity_cid_to_gid(forms_dir, tmp_path):
    form = forms_dir / "form01-native.pdf"
    src, dst = tmp_path / "cid.pdf", tmp_path / "cid-edited.pdf"
    # Two CIDs exchange glyphs. Both the visible outline and extraction require
    # reversing ToUnicode; encoding the trace GID directly would swap 0 and 2.
    with pdf.open(form) as doc:
        pg = doc[0]
        font, name, face = _digit_font(pg)
        if name != "san":
            pg.insert_text((70, 550), "2026년도", fontname=name, fontsize=18)
        zero, two = (face.has_glyph(ord(c)) for c in "02")
        descendant = int(doc.xref_get_key(font, "DescendantFonts")[1][1:].split()[0])
        mapping = np.arange(face.glyph_count, dtype=">u2")
        mapping[zero], mapping[two] = two, zero
        gid_map = new_stream_object(doc, "<<>>", mapping.tobytes(), compress=True)
        doc.xref_set_key(descendant, "CIDToGIDMap", f"{gid_map} 0 R")
        cmap = int(doc.xref_get_key(font, "ToUnicode")[1].split()[0])
        swap = f"2 beginbfchar\n<{zero:04x}><0032>\n<{two:04x}><0030>\nendbfchar\nendcmap"
        data = doc.xref_stream(cmap).replace(b"endcmap", swap.encode("ascii"))
        doc.update_stream(cmap, data)
        doc.save(src)
    with pdf.open(src) as doc:
        rect = _word(doc[0], "0206년도")
    report = edit_text(str(src), str(dst), 1, rect, "2020년도")
    assert report["strategy"] == "reuse"
    _check(src, dst, rect, "0206년도", "2020년도")


def test_cli_and_failed_edits_preserve_existing_output(forms_dir, tmp_path, capsys):
    form = forms_dir / "form01-native.pdf"
    dst = tmp_path / "out.pdf"
    with pdf.open(form) as doc:
        rect = _word(doc[0], "2026년")
    args = ["edit", str(form), "--page", "1", "--rect", *map(str, rect), "--text", "2025년", "-o", str(dst)]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["strategy"] == "installed"
    saved = dst.read_bytes()
    for page, box in [(0, rect), (2, rect), (1, (0, 0, 10, 10))]:
        with pytest.raises(ValueError):
            edit_text(str(form), str(dst), page, box, "123")
        assert dst.read_bytes() == saved
    with pytest.raises(ValueError):
        edit_text(str(form), str(form), 1, rect, "123")


def test_reedit_two_subsets_of_same_face(forms_dir, tmp_path):
    src = forms_dir / "form01-native.pdf"
    for i, (old, new, strategy) in enumerate([
        ("생년월일", "홍길동", "installed"), ("신청금액", "김철수", "installed"),
        ("홍길동", "동길홍", "reuse"), ("김철수", "최수진", "installed"),
    ]):
        dst = tmp_path / f"revision-{i}.pdf"
        with pdf.open(src) as doc:
            rect = _word(doc[0], old)
        assert edit_text(str(src), str(dst), 1, rect, new)["strategy"] == strategy
        _check(src, dst, rect, old, new)
        src = dst


def test_variable_length_encoding(forms_dir, tmp_path):
    form = forms_dir / "form01-native.pdf"
    src, dst = tmp_path / "variable.pdf", tmp_path / "edited.pdf"
    with pdf.open(form) as doc:
        pg = doc[0]
        font, name, face = _digit_font(pg)
        two, zero, six = (face.has_glyph(ord(c)) for c in "206")
        base = (b"/CIDInit /ProcSet findresource begin 12 dict begin begincmap "
                b"/CIDSystemInfo <</Registry(Adobe)/Ordering(Identity)/Supplement 0>> def "
                b"2 begincodespacerange <00><7f> <8100><81ff> endcodespacerange ")
        end = b" endcmap CMapName currentdict /CMap defineresource pop end end"
        cid_map = f"3 begincidchar <41> {two} <8101> {zero} <8102> {six} endcidchar".encode("ascii")
        for key, mapping in [
            ("Encoding", b"/CMapName /Mixed def /CMapType 1 def " + cid_map),
            ("ToUnicode", b"/CMapName /Unicode def /CMapType 2 def "
                          b"3 beginbfchar <41><0032> <8101><0030> <8102><0036> endbfchar"),
        ]:
            ref = new_stream_object(doc, "<<>>", base + mapping + end)
            doc.xref_set_key(font, key, f"{ref} 0 R")
        pg.set_contents(new_stream_object(doc, "<<>>", f"BT /{name} 18 Tf 100 742 Td <418101418102> Tj ET".encode("ascii")))
        doc.save(src)
    with pdf.open(src) as doc:
        rect = _word(doc[0], "2026")
    assert edit_text(str(src), str(dst), 1, rect, "2062")["strategy"] == "reuse"
    _check(src, dst, rect, "2026", "2062")


def test_partial_run_preserves_opacity_and_shared_page(tmp_path):
    src, dst = tmp_path / "two-pages.pdf", tmp_path / "out.pdf"
    with pdf.open() as doc:
        for _ in range(2):
            pg = doc.new_page()
            pg.insert_text((40, 60), "AB2025CD", fontsize=15, fill_opacity=.375, color=(.1, .4, .2))
        doc.save(src, garbage=4)
    with pdf.open(src) as doc:
        a, b = doc[0], doc[1]
        assert a.get_contents() == b.get_contents()
        original = a.get_texttrace()[0]
        rect = pdf.Rect(original["chars"][5][3])
        pix = _render(b, 2)
        all_original = _render(a, 2)
    report = edit_text(str(src), str(dst), 2, rect, "6")
    assert report["removed"] == 1 and report["strategy"] == "reuse"
    with pdf.open(dst) as doc:
        np.testing.assert_array_equal(_render(doc[0], 2), all_original)
        chars = [c for s in doc[1].get_texttrace() for c in s["chars"]]
        assert "".join(chr(c[0]) for c in chars) == "AB2026CD"
        addition = next(s for s in doc[1].get_texttrace() if s["chars"][0][0] == ord("6"))
        assert addition["opacity"] == pytest.approx(original["opacity"])
        assert addition["color"] == pytest.approx(original["color"])
        assert addition["chars"][0][2] == pytest.approx(original["chars"][5][2], abs=.001)
        changes = (pix != _render(doc[1], 2)).any(axis=2)
        region = ((rect + (-1, -1, 1, 1)) * 2).irect
        assert changes.any()
        changes[region.y0:region.y1, region.x0:region.x1] = False
        assert not changes.any()
    assert dst.read_bytes().startswith(src.read_bytes())
