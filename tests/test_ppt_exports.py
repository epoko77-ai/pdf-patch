"""Slide PDFs assembled from PDF operators, independently of the editor and PDF writers."""
from contextlib import closing
import ctypes
import io
import math
import zlib
from pathlib import Path

import numpy as np
import pymupdf as pdf
import pypdfium2 as pdfium
import pytest
from fontTools import subset
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.t2CharStringPen import T2CharStringPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont

from pdf_patch import fonts, reflow, session


class _PDF:
    def __init__(self):
        self.objects = []

    def add(self, data):
        self.objects.append(data.encode() if isinstance(data, str) else data)
        return len(self.objects)

    def stream(self, data, entries=""):
        data = zlib.compress(data)
        return self.add(f"<< {entries} /Length {len(data)} /Filter /FlateDecode >>\nstream\n".encode()
                        + data + b"\nendstream")

    def write(self, path, root, info):
        data = bytearray(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n")
        offsets = [b"0000000000 65535 f \n"]
        for i, obj in enumerate(self.objects, 1):
            offsets.append(f"{len(data):010d} 00000 n \n".encode())
            data.extend(f"{i} 0 obj\n".encode() + obj + b"\nendobj\n")
        xref = len(data)
        data.extend(f"xref\n0 {len(offsets)}\n".encode() + b"".join(offsets))
        data.extend(f"trailer\n<< /Size {len(offsets)} /Root {root} 0 R /Info {info} 0 R >>\n"
                    f"startxref\n{xref}\n%%EOF\n".encode())
        path.write_bytes(data)


@pytest.fixture(scope="module")
def slide_font():
    path = Path(fonts.__file__).parent / "assets/fonts/NanumGothic-Regular.ttf"
    with TTFont(path) as face:
        sub = subset.Subsetter()
        sub.populate(text="Title hereSecondRowKeepOther BADXYZ개인정보 안내신청")
        sub.subset(face)
        cmap = {chr(u): face.getGlyphID(n) for u, n in face.getBestCmap().items()}
        widths = [round(1000 * face["hmtx"][n][0] / face["head"].unitsPerEm) for n in face.getGlyphOrder()]
        stream = io.BytesIO()
        face.save(stream)
        return stream.getvalue(), cmap, widths


def _slide(path, font, kind, *, panel_bottom=15, clip_bottom=50, clip_width=250,
           next_y=87, same_row=False, single_line=False):
    writer = _PDF()
    data, cmap, widths = font
    if kind in ("no-maps", "tofu"):
        with TTFont(io.BytesIO(data)) as tt:
            if kind == "no-maps":
                del tt["cmap"]
            else:
                pen = TTGlyphPen(None)
                for x, y in ((100, 100), (900, 100), (900, 900), (100, 900)):
                    if (x, y) == (100, 100):
                        pen.moveTo((x, y))
                    else:
                        pen.lineTo((x, y))
                pen.closePath()
                glyph = pen.glyph()
                tt["glyf"][".notdef"] = glyph
                tt["glyf"][tt.getBestCmap()[ord("Z")]] = glyph
            buf = io.BytesIO()
            tt.save(buf)
            data = buf.getvalue()
    program = writer.stream(data, f"/Length1 {len(data)}")
    descriptor = writer.add(f"<< /Type /FontDescriptor /FontName /SLIDES+NanumGothic /Flags 32 "
                            f"/FontBBox [-100 -200 1100 1000] /Ascent 900 /Descent -200 "
                            f"/CapHeight 700 /ItalicAngle 0 /StemV 80 /FontFile2 {program} 0 R >>")
    cid = writer.add(f"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /SLIDES+NanumGothic "
                     f"/CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> "
                     f"/CIDToGIDMap /Identity /FontDescriptor {descriptor} 0 R /W [0 [{' '.join(map(str,widths))}]] >>")
    mapping = {g: ord(c) for c, g in cmap.items()}
    if kind == "wrong-cmap":
        # The advertised Unicode is plausible, but the embedded outline belongs to X.
        mapping[cmap["X"]] = ord("Q")
    pairs = "\n".join(f"<{gid:04x}> <{u:04x}>" for gid, u in mapping.items())
    tounicode = writer.stream(f"/CIDInit /ProcSet findresource begin 12 dict begin begincmap "
                              f"/CMapName /SlideUnicode def /CMapType 2 def "
                              f"1 begincodespacerange <0000> <ffff> endcodespacerange "
                              f"{len(mapping)} beginbfchar\n{pairs}\nendbfchar endcmap "
                              f"CMapName currentdict /CMap defineresource pop end end".encode())
    unicode_ref = "" if kind in ("no-tounicode", "no-maps") else f"/ToUnicode {tounicode} 0 R"
    font_ref = writer.add(f"<< /Type /Font /Subtype /Type0 /BaseFont /SLIDES+NanumGothic "
                          f"/Encoding /Identity-H /DescendantFonts [{cid} 0 R] {unicode_ref} >>")
    resources = f"/Font << /F {font_ref} 0 R >> /ExtGState << /A << /ca .79 /CA .79 >> >>"

    def row(value, x, y, size=14):
        glyphs = [f"<{cmap[c]:04x}>" for c in value]
        show = " -25 ".join(glyphs) if kind == "positioned-tj" else "".join(glyphs)
        return f"BT /F {size} Tf 1 0 0 1 {x} {y} Tm [{show}] TJ ET\n"

    title = ("개인정보 안내", "정보 안내") if kind == "korean" else ("Title here", "Second Row")
    text = row(title[0], 36, 165) + row(title[1], 36, 145)
    if single_line:
        text = row("Title", 36, 165)
    if kind == "actual-text":
        text = "".join(f"/Span <</MCID {n} /ActualText ({value})>> BDC\n"
                       + row(value, 36, 165-20*n) + "EMC\n" for n, value in enumerate(title))
    if kind == "marked-form":
        text = "/P <</MCID 0>> BDC\n" + text + "EMC\n"
    if kind == "tracking":
        text = "BT 1.1 Tc ET\n" + text
    if kind == "scaled":
        text = "BT 77 Tz ET\n" + text
    if kind == "clip":
        text = f"28 {clip_bottom} {clip_width} {190-clip_bottom} re W n\n" + text
    if kind == "expired-clip":
        text = "q 28 138 110 50 re W n 0 0 1 1 re f Q\n" + text
    if kind in ("rotation-90", "rotation-30"):
        angle = math.radians(90 if kind == "rotation-90" else 30)
        a, b = math.cos(angle), math.sin(angle)
        dx, dy = (250, 0) if kind == "rotation-90" else (100, -20)
        text = f"{a:.8f} {b:.8f} {-b:.8f} {a:.8f} {dx} {dy} cm\n" + text
    if kind in ("marked-form", "transparency"):
        group = "/Group << /S /Transparency /I true /CS /DeviceRGB >>" if kind == "transparency" else ""
        form = writer.stream(("/A gs\n" + text).encode(),
                             f"/Type /XObject /Subtype /Form /BBox [0 0 320 200] "
                             f"/Resources << {resources} >> {group}")
        resources += f" /XObject << /Box {form} 0 R >>"
        text = "/Box Do\n"

    # A colour image and a filled panel behind three independent text boxes.
    background = "q 320 0 0 200 0 0 cm BI /W 1 /H 1 /BPC 8 /CS /RGB /F /AHx ID 3f4e64> EI Q\n"
    panel = f".1 .2 .3 rg 12 {panel_bottom} 296 {190-panel_bottom} re f\n1 g\n"
    if kind == "no-backdrop":
        background = panel = ""
    contents = writer.stream((background + panel + "q\n" + text + "Q\n" + row("Keep", 36, next_y, 10)
                              + row("Other", 240, next_y if same_row else 37, 12)).encode())
    pages = writer.add("")
    page = writer.add(f"<< /Type /Page /MediaBox [0 0 320 200] /Parent {pages} 0 R "
                      f"/Resources << {resources} >> /Contents {contents} 0 R >>")
    sibling = writer.add(writer.objects[page-1])
    writer.objects[pages-1] = f"<< /Type /Pages /Count 2 /Kids [{page} 0 R {sibling} 0 R] >>".encode()
    root = writer.add(f"<< /Type /Catalog /Pages {pages} 0 R >>")
    producer = {"marked-form": "Keynote", "rotation-30": "Keynote", "scaled": "Google Slides",
                "positioned-tj": "Microsoft PowerPoint for Mac"}.get(kind, "Impress")
    info = writer.add(f"<< /Creator ({producer}) >>")
    writer.write(path, root, info)


def _pixels(page):
    pix = page.get_pixmap(matrix=pdf.Matrix(3, 3), alpha=False)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)


def _assert_glyphs(page, letters):
    """Cross-check extracted Unicode against the glyph ID in the saved outline program."""
    traced = [(chr(c[0]), c[1]) for s in page.get_texttrace() for c in s["chars"]
              if chr(c[0]) in letters and s["type"] == 0 and s["opacity"] > 0]
    resolved = []
    with (closing(pdfium.PdfDocument(page.parent.name)) as doc, closing(doc[0]) as pg,
          closing(pg.get_textpage()) as tp):
        for i in range(tp.count_chars()):
            u = pdfium.raw.FPDFText_GetUnicode(tp, i)
            if chr(u) not in letters:
                continue
            obj = pdfium.raw.FPDFText_GetTextObject(tp, i)
            face = pdfium.raw.FPDFTextObj_GetFont(obj)
            size = ctypes.c_size_t()  # size_t*; c_ulong is 32-bit on Windows
            assert pdfium.raw.FPDFFont_GetFontData(face, None, 0, ctypes.byref(size))
            buf = (ctypes.c_ubyte * size.value)()
            assert pdfium.raw.FPDFFont_GetFontData(face, buf, len(buf), ctypes.byref(size))
            with TTFont(io.BytesIO(bytes(buf))) as tt:
                glyph = tt.getBestCmap()[u]
                gid = tt.getGlyphID(glyph)
                assert gid > 0
                if "glyf" in tt:
                    assert tt["glyf"][glyph].numberOfContours != 0
                    assert tt["glyf"][glyph].compile(tt["glyf"]) != tt["glyf"][".notdef"].compile(tt["glyf"])
                resolved.append((chr(u), gid))
    assert resolved == traced
    return "".join(ch for ch, gid in resolved)


@pytest.mark.parametrize("kind", [
    "positioned-tj", "no-tounicode", "no-maps", "wrong-cmap", "tofu", "marked-form", "tracking",
    "scaled", "clip", "expired-clip", "actual-text", "no-backdrop", "transparency", "rotation-90",
    "rotation-30", "korean",
])
@pytest.mark.parametrize("action", ["single", "long", "paragraph"])
def test_slide_export(tmp_path, slide_font, kind, action):
    src, dst = tmp_path / "slide.pdf", tmp_path / "saved.pdf"
    _slide(src, slide_font, kind)
    with pdf.open(src) as original:
        pg = original[0]
        if action == "paragraph":
            target = reflow.paragraph_targets(pg)[0]
            selected = pdf.Rect(target["rect"])
            assert len(target["text"].split()) >= 2
            value = "신청 확인\n자료 제출\n완료" if kind == "korean" else "QAZY\nBAD\nXYZ"
        else:
            # Pick the first five painted glyphs by position even without ToUnicode.
            count = 4 if kind == "korean" else 5
            chars = [c for s in pg.get_texttrace() for c in s["chars"]][:count]
            selected = pdf.Rect(chars[0][3])
            for c in chars[1:]:
                selected |= c[3]
            if kind == "korean":
                value = "신청" if action == "single" else "신청확인증"
            else:
                value = "QAZ" if action == "single" else "QAZYBAD"
        result, = session.apply(src, dst, [session.TextEdit(1, list(selected), value, "edit_text",
                                                            scope="paragraph" if action == "paragraph" else "word")])
        with pdf.open(dst) as saved:
            assert dst.read_bytes().startswith(src.read_bytes()) and saved.version_count == original.version_count + 1
            assert _assert_glyphs(saved[0], set("".join(value.split()))) == "".join(value.split())
            before = pg.get_texttrace()
            after = saved[0].get_texttrace()
            assert next(s["dir"] for s in after if any(c[0] == ord(value[0]) for c in s["chars"])) == pytest.approx(before[0]["dir"])
            # Every untouched glyph keeps its GID, font, paint and position.
            def untouched(spans, original):
                result = []
                for s in spans:
                    for c in s["chars"]:
                        if chr(c[0]).isspace():
                            continue
                        box = pdf.Rect(c[3])
                        edited = (box.tl+box.br)/2 in selected if original else chr(c[0]) in value
                        if not edited:
                            result.append((s["font"], s["size"], s["color"], s["opacity"], c))
                return result
            assert untouched(before, True) == untouched(after, False)
            changed = (_pixels(pg) != _pixels(saved[0])).any(axis=2)
            assert changed.any()
            # Independently bound the editable area by the source glyphs and the
            # new text. Any moved, substituted or erased neighbouring ink fails.
            for spans, allowed in [(before, selected), (after, None)]:
                for s in spans:
                    for c in s["chars"]:
                        box = pdf.Rect(c[3])
                        if (allowed and (box.tl+box.br)/2 in allowed or
                                allowed is None and chr(c[0]) in value):
                            r = ((box + (-1, -1, 1, 1)) * 3).irect
                            changed[max(0,r.y0):r.y1, max(0,r.x0):r.x1] = False
            assert not changed.any()
            np.testing.assert_array_equal(_pixels(original[1]), _pixels(saved[1]))
            assert not result.get("overflow")


def test_soft_wrapped_slide_preserves_the_two_title_baselines(tmp_path, slide_font):
    src, dst = tmp_path / "slide.pdf", tmp_path / "saved.pdf"
    _slide(src, slide_font, "positioned-tj")
    value = "Title here Second Row Title here"
    with pdf.open(src) as original:
        pg = original[0]
        selected = reflow.paragraph_targets(pg)[0]["rect"]
        session.apply(src, dst, [session.TextEdit(1, selected, value, "edit_text", scope="paragraph")])
        with pdf.open(dst) as saved:
            assert dst.read_bytes().startswith(src.read_bytes())
            assert saved.version_count == original.version_count + 1
            lines = saved[0].get_text().splitlines()
            assert len(lines) == 4 and " ".join(lines[:2]) == value
            assert lines[2:] == ["Keep", "Other"]
            changed = (_pixels(pg) != _pixels(saved[0])).any(axis=2)
            selected_pixels = (pdf.Rect(selected)*3).irect
            changed[selected_pixels.y0:selected_pixels.y1, selected_pixels.x0:selected_pixels.x1] = False
            assert not changed.any()


def test_rewrapped_display_keeps_each_rows_type_and_indent(tmp_path):
    src, dst = tmp_path / "poster.pdf", tmp_path / "edited.pdf"
    with pdf.open() as doc:
        page = doc.new_page(width=340, height=150)
        page.draw_rect(page.rect, fill=(0, 0, 0))
        page.insert_text((30, 35), "STATUS AND NOTES", fontsize=10, color=(.6, .6, .6))
        for y, title in [(48, "Public Notice"), (71, "New deadline")]:
            page.insert_text((32, y), title, fontname="hebo", fontsize=20, color=(1, 1, 1))
        doc.save(src)

    with pdf.open(src) as doc:
        target, = reflow.paragraph_targets(doc[0])
    value = "Updated information about the new deadline for applications"
    session.apply(src, dst, [session.TextEdit(1, target["rect"], value, "edit_text", scope="paragraph")])
    assert dst.read_bytes().startswith(src.read_bytes())
    with pdf.open(dst) as doc:
        assert doc.version_count == 2
        spans = doc[0].get_texttrace()
        rows = {}
        for span in spans:
            for c in span["chars"]:
                if c[0] != ord(" "):
                    rows.setdefault(c[2][1], []).append((c, span))
        assert list(rows) == [35, 48, 71]
        for y, runs in rows.items():
            assert min(c[2][0] for c, _ in runs) == (30 if y == 35 else 32)
            for char, span in runs:
                assert span["font"] == ("Helvetica" if y == 35 else "Helvetica-Bold")
                assert span["color"] == pytest.approx((.6 if y == 35 else 1.,)*3)
                assert pdf.Rect(char[3]).height == pytest.approx(10 if y == 35 else 20)
        assert "".join(doc[0].get_text().split()) == "".join(value.split())


def test_pushing_box_preserves_original_glyph_shapes(tmp_path, slide_font):
    src, dst = tmp_path / "panel.pdf", tmp_path / "pushed.pdf"
    _slide(src, slide_font, "positioned-tj", next_y=119, same_row=True)
    with pdf.open(src) as original:
        pg = original[0]
        selected = reflow.paragraph_targets(pg)[0]["rect"]
        value = "BAD\nXYZ\nBAD\nXYZ"
        result, = session.apply(src, dst, [session.TextEdit(1, selected, value, "edit_text", scope="paragraph")])
        assert result["blocks_changed"] == 2
        assert result["font_scale"] == result["scale_x"] == 1
        with pdf.open(dst) as saved:
            def characters(page, word):
                return next(s for s in page.get_texttrace() if
                            "".join(chr(c[0]) for c in s["chars"]) == word)
            before, after = (characters(page, "Keep") for page in (pg, saved[0]))
            assert before["font"] == after["font"] and before["size"] == after["size"]
            shift = after["chars"][0][2][1] - before["chars"][0][2][1]
            assert shift > 14
            for a, b in zip(before["chars"], after["chars"], strict=True):
                assert a[:2] == b[:2]
                assert b[2] == pytest.approx((a[2][0], a[2][1]+shift), abs=.001)
                assert b[3] == pytest.approx(tuple(pdf.Rect(a[3]) + (0, shift, 0, shift)), abs=.001)
            source = pdf.Rect(before["bbox"]) + (-1, -1, 1, 1)
            translated = source + (0, shift, 0, shift)
            moved = saved[0].get_pixmap(matrix=pdf.Matrix(3, 0, 0, 3, 0, -3*shift), clip=translated)
            original_ink = pg.get_pixmap(matrix=pdf.Matrix(3, 3), clip=source)
            assert original_ink.irect == moved.irect and original_ink.samples == moved.samples
            assert characters(pg, "Other")["chars"] == characters(saved[0], "Other")["chars"]
            np.testing.assert_array_equal(_pixels(pg)[:, 180*3:], _pixels(saved[0])[:, 180*3:])
            assert _assert_glyphs(saved[0], set("BADXYZ")) == "BADXYZBADXYZ"


@pytest.mark.parametrize("kind", ["clip", "positioned-tj"])
@pytest.mark.parametrize("bottom, fits", [(105, True), (118, False)])
def test_uniform_size_floor_at_panel_edge(tmp_path, slide_font, bottom, fits, kind):
    src = tmp_path / "tight.pdf"
    limits = {"clip_bottom": bottom} if kind == "clip" else {"panel_bottom": bottom}
    _slide(src, slide_font, kind, **limits)
    with pdf.open(src) as doc:
        page = doc[0]
        box = reflow.paragraph_targets(page)[0]["rect"]
        result = reflow.edit_blocks_document(doc, 1, box, "\n".join(["BAD"]*6), scope="paragraph")
        if fits:
            assert result["status"] == "ok"
            assert .8 <= result["font_scale"] < .9 and result["scale_x"] == 1
            glyphs = [s for s in page.get_texttrace() if any(chr(c[0]) in "BAD" for c in s["chars"])]
            assert all(s["size"] == pytest.approx(14*result["font_scale"], abs=.001) for s in glyphs)
            assert max(c[3][3] for s in glyphs for c in s["chars"]) <= 200-bottom
        else:
            assert result["status"] == "no_room" and result["extra_height_pt"] > 0
            assert "Title here" in page.get_text()


def test_long_word_inside_narrow_clip(tmp_path, slide_font):
    src, dst = tmp_path / "clip.pdf", tmp_path / "word.pdf"
    _slide(src, slide_font, "clip", clip_width=37, clip_bottom=157, single_line=True)
    with pdf.open(src) as doc:
        rect = reflow.paragraph_targets(doc[0])[0]["rect"]
    session.apply(src, dst, [session.TextEdit(1, rect, "BADXYZ", "edit_text", scope="word")])
    with pdf.open(dst) as saved:
        assert _assert_glyphs(saved[0], set("BADXYZ")) == "BADXYZ"
        boxes = [c[3] for s in saved[0].get_texttrace() for c in s["chars"] if chr(c[0]) in "BADXYZ"]
        assert max(b[2] for b in boxes) <= 65.01


def test_single_line_paragraph_fallback_respects_size_floor(tmp_path, slide_font):
    src, dst = tmp_path / "floor.pdf", tmp_path / "paragraph.pdf"
    _slide(src, slide_font, "clip", clip_width=37, clip_bottom=157, single_line=True)
    with pdf.open(src) as doc:
        rect = reflow.paragraph_targets(doc[0])[0]["rect"]
    with pytest.raises(session.NoRoom):
        session.apply(src, dst, [session.TextEdit(1, rect, "BADXYZ", "edit_text", scope="paragraph")])
    assert not dst.exists()


def test_raw_cff_missing_outline():
    """Equal bounds alone cannot distinguish a real glyph from a duplicate .notdef."""
    builder = FontBuilder(1000, isTTF=False)
    names = [".notdef", "A", "B"]
    builder.setupGlyphOrder(names)
    charstrings = {}
    for name in names:
        pen = T2CharStringPen(1000, None)
        pen.moveTo((0, 0))
        pen.lineTo((800, 0))
        if name != "A":
            pen.lineTo((800, 800))
        pen.lineTo((0, 800))
        pen.closePath()
        charstrings[name] = pen.getCharString()
    builder.setupCFF("Slide", {}, charstrings, {})
    font = pdf.Font(fontbuffer=builder.font.getTableData("CFF "))
    assert not reflow._duplicates_notdef(font.this.m_internal, 1)
    assert reflow._duplicates_notdef(font.this.m_internal, 2)
