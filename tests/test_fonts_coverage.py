"""Public-form repertoire, reversible extraction and visible ink on both fill paths."""

from __future__ import annotations

import io
import lzma
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pymupdf
import pytest
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

from pdf_patch import fonts
from pdf_patch.fields import Field
from pdf_patch.fill import fill

BUNDLE = Path(fonts.__file__).parent / "assets/fonts"
VALUES = ("金哲洙", "㈜한국", "84.95㎡", "José", "Nguyễn Văn A", "①②", "25℃",
          "寧寧寧 隙", "ĐǄ ƕ∼ ☑☐", "a\N{NO-BREAK SPACE}b c")
DPI_SCALE = 6


@lru_cache(maxsize=12)
def _reference(path: str) -> tuple[bytes, set[int], float]:
    """Read the distributed face independently of the code that embeds PDF subsets."""
    data = Path(path).read_bytes()
    if path.endswith(".xz"):
        data = lzma.decompress(data)
    with TTFont(io.BytesIO(data), fontNumber=0) as tt:
        return data, set(tt.getBestCmap()), tt["OS/2"].sxHeight / tt["head"].unitsPerEm


def _form(path: Path, scanned: bool, font_class: str) -> list[Field]:
    fields = []
    with pymupdf.open() as doc:
        page = doc.new_page(width=220, height=34 * len(VALUES) + 10)
        for i, _ in enumerate(VALUES):
            top = 6 + i * 34
            page.insert_text((6, top + 20), str(i + 1), fontsize=10)
            field = Field(str(i), 1, "cell", [30, top, 210, top + 30],
                          style={"font_class": font_class, "size_pt": 16,
                                 "baseline_y": top + 20, "ink_darkness": 100})
            fields.append(field)
            page.draw_rect(field.rect, color=(.7, .7, .7), width=.5)
        if scanned:
            image = page.get_pixmap(matrix=pymupdf.Matrix(DPI_SCALE, DPI_SCALE), colorspace=pymupdf.csGRAY)
            with pymupdf.open() as scan:
                scan.new_page(width=page.rect.width, height=page.rect.height).insert_image(page.rect, pixmap=image)
                scan.save(path, deflate=True)
        else:
            doc.save(path)
    return fields


def _glyph_mask(char: str, face: ImageFont.FreeTypeFont, size: tuple[int, int], baseline: float) -> np.ndarray:
    tile = Image.new("L", size)
    ImageDraw.Draw(tile).text((0, baseline), char, anchor="ls", font=face, fill=255)
    return np.asarray(tile) > 110


def _overlap(a: np.ndarray, b: np.ndarray) -> float:
    return np.count_nonzero(a & b) / max(1, np.count_nonzero(a | b))


@pytest.mark.parametrize("font_class", ["serif", "sans"])
def test_bundled_coverage(monkeypatch, font_class):
    monkeypatch.setenv("PDF_PATCH_FONT_DIRS", str(BUNDLE))
    hanja = "".join(bytes((row, col)).decode("euc_kr") for row in range(0xCA, 0xFE) for col in range(0xA1, 0xFF))
    assert len(set(hanja)) == 4888
    required = hanja + "㈜㉿㎡㎥㎏℃「」『』※…·○●□■☐☑✓∼～"
    for first, stop in [(0xAC00, 0xD7A4), (32, 127), (0xA0, 0x250), (0x1EA0, 0x1EFA),
                        (0x2460, 0x2488), (0x3260, 0x326E)]:
        required += "".join(map(chr, range(first, stop)))
    assert fonts.coverage(required + "\U0010ffff\n", font_class) == {"\U0010ffff", "\n"}
    chain = fonts.resolve("", font_class)
    assert Path(chain.primary).name.startswith("Nanum")
    assert chain.runs("한국")[0].path == chain.primary
    assert "Form" in Path(chain.runs("金")[0].path).name
    if font_class == "sans":
        assert chain.runs("`")[0].path != chain.primary  # Nanum Gothic maps it to an empty outline.


@pytest.mark.parametrize("scanned", [False, True], ids=["native", "scan"])
@pytest.mark.parametrize("font_class", ["serif", "sans"])
def test_fill_mixed_scripts(tmp_path, scanned, font_class):
    src, dst = tmp_path / "form.pdf", tmp_path / "filled.pdf"
    fields = _form(src, scanned, font_class)
    chain = fonts.resolve("", font_class)
    report = fill(str(src), str(dst), dict(zip((f.id for f in fields), VALUES)), fields)
    assert dst.read_bytes().startswith(src.read_bytes())
    with pymupdf.open(dst) as doc:
        page = doc[0]
        pix = page.get_pixmap(matrix=pymupdf.Matrix(DPI_SCALE, DPI_SCALE), colorspace=pymupdf.csGRAY)
        ink = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w) < 145
        for f, value, result in zip(fields, VALUES, report, strict=True):
            assert result["mode"] == ("raster" if scanned else "vector")
            assert page.get_text(clip=f.rect).removesuffix("\n") == value
            spans = [s for s in page.get_texttrace() if s["type"] == (3 if scanned else 0)
                     and pymupdf.Point(s["chars"][0][2]) in pymupdf.Rect(f.rect)]
            chars = [(chr(c[0]), c[1], c[2], span["size"]) for span in spans for c in span["chars"]]
            assert "".join(char for char, *_ in chars) == value
            assert all(gid and abs(y - f.style["baseline_y"]) <= .5 for _, gid, (_, y), _ in chars)
            for i, (char, _, (x, y), pt) in enumerate(chars):
                if char.isspace():
                    continue
                path = next(p for p in chain.paths if ord(char) in _reference(p)[1])
                data, _, xheight = _reference(path)
                assert pt * xheight == pytest.approx(result["size"] * _reference(chain.primary)[2], abs=.05)
                face = ImageFont.truetype(io.BytesIO(data), round(pt * DPI_SCALE))
                x0 = round(x * DPI_SCALE)
                x1 = (round(chars[i + 1][2][0] * DPI_SCALE) if i + 1 < len(chars)
                      else x0 + max(1, round(face.getlength(char))))
                y0 = int(f.rect[1] + 1) * DPI_SCALE
                tile = ink[y0:int(f.rect[3] - 1) * DPI_SCALE, x0:x1]
                dims = (tile.shape[1], tile.shape[0])
                baseline = y * DPI_SCALE - y0
                expected = _glyph_mask(char, face, dims, baseline)
                notdef = _glyph_mask("\U0010ffff", face, dims, baseline)
                assert tile.any() and expected.any(), char
                assert _overlap(tile, expected) > max(.5, _overlap(tile, notdef) + .10), char
                # Compare the actual bottom of the painted outline with the same
                # letter rendered independently at the requested baseline.
                bottom = np.nonzero(tile)[0].max()
                assert abs(bottom - np.nonzero(expected)[0].max()) / DPI_SCALE <= .5, char


@pytest.mark.parametrize("scanned", [False, True], ids=["native", "scan"])
def test_unsupported_rejected_before_publication(tmp_path, scanned):
    src, dst = tmp_path / "form.pdf", tmp_path / "filled.pdf"
    fields = _form(src, scanned, "sans")
    dst.write_bytes(b"previous output")
    with pytest.raises(ValueError, match="U\\+10FFFF"):
        fill(str(src), str(dst), {fields[0].id: "José", fields[1].id: "name\U0010ffff"}, fields)
    assert dst.read_bytes() == b"previous output"


def test_installed_cff_aliases_and_fallback(tmp_path, monkeypatch):
    # A form face uses one outline for two Unicode scalars. Both need their
    # own PDF character code even when the outlines are identical.
    from fontTools.fontBuilder import FontBuilder
    from fontTools.pens.t2CharStringPen import T2CharStringPen

    builder = FontBuilder(1000, isTTF=False)
    builder.setupGlyphOrder([".notdef", "A"])
    builder.setupCharacterMap({ord("A"): "A", ord("Ａ"): "A"})
    builder.setupHorizontalMetrics({name: (600, 0) for name in (".notdef", "A")})
    builder.setupHorizontalHeader(ascent=800, descent=-200)
    builder.setupNameTable({"familyName": "TestAlias", "styleName": "Regular", "psName": "TestAlias"})
    builder.setupOS2()
    pen = T2CharStringPen(600, None)
    blank = pen.getCharString()
    pen.moveTo((100, 0))
    pen.lineTo((300, 500))
    pen.lineTo((500, 0))
    pen.closePath()
    builder.setupCFF("TestAlias", {}, {".notdef": blank, "A": pen.getCharString()}, {})
    builder.setupPost()
    builder.save(tmp_path / "TestAlias.otf")

    monkeypatch.setenv("PDF_PATCH_FONT_DIRS", os.pathsep.join(map(str, [tmp_path, BUNDLE])))
    src, dst = tmp_path / "form.pdf", tmp_path / "filled.pdf"
    field = _form(src, False, "sans")[0]
    field.style["font_name"] = "TestAlias"
    report, = fill(str(src), str(dst), {field.id: "AＡ金"}, [field])
    assert report["font_exact"] and report["font"] == "TestAlias.otf"
    with pymupdf.open(dst) as doc:
        assert doc[0].get_text(clip=field.rect).removesuffix("\n") == "AＡ金"
