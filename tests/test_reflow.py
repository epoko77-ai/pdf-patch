"""Synthetic tests for native text reflow and scanned single-line ink shifting.

All fixtures are generated purely in ``tmp_path``; tests never read ``corpus/``,
``out/``, or any gitignored path, and run in both default and bundled-only font
modes (``PDF_PATCH_FONT_DIRS=src/pdf_patch/assets/fonts``).
"""

from __future__ import annotations

import io
import math
import os
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from uuid import UUID

import numpy as np
import pymupdf
import pytest
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from fontTools.ttLib import TTFont

from pdf_patch import fonts, overlay, reflow
from pdf_patch.geometry import placements, rect_from_displayed, rect_to_displayed


# ------------------------------------------------------------------ fixture helpers
def _render_rgb(page: pymupdf.Page, zoom: float = 2.0) -> np.ndarray:
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csRGB, alpha=False)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3).copy()


def _render_gray(page: pymupdf.Page, zoom: float = 2.0) -> np.ndarray:
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csGRAY, alpha=False)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width).astype(np.int16)


def _korean_font_path(font_class: str = "sans") -> str:
    chain = fonts.resolve("NanumGothic-Regular" if font_class == "sans" else "NanumMyeongjo-Regular", font_class)
    return chain.primary


def _make_korean_paragraph_pdf(
    path: Path,
    *,
    lines: list[str],
    header: str = "장학금 신청 서약서",
    footer: str = "2026년 11월 30일 신청인 서명",
    x0: float = 60.0,
    y0: float = 120.0,
    leading: float = 18.0,
    fontsize: float = 11.0,
    font_class: str = "sans",
    extra_paragraph: list[str] | None = None,
    width: float = 595.0,
    height: float = 420.0,
) -> Path:
    fpath = _korean_font_path(font_class)
    all_text = "".join([header, footer, *lines, *(extra_paragraph or []), " "])
    sub = fonts.subset_font(fpath, all_text)
    with pymupdf.open() as doc:
        pg = doc.new_page(width=width, height=height)
        pg.insert_font(fontname="KorF", fontbuffer=sub.buffer)
        pg.insert_text((x0, 60.0), header, fontname="KorF", fontsize=14.0)
        for i, line in enumerate(lines):
            pg.insert_text((x0, y0 + i * leading), line, fontname="KorF", fontsize=fontsize)
        if extra_paragraph:
            ey = y0 + len(lines) * leading + leading * 0.9
            for j, line in enumerate(extra_paragraph):
                pg.insert_text((x0, ey + j * leading), line, fontname="KorF", fontsize=fontsize)
        footer_y = y0 + (len(lines) + (len(extra_paragraph) + 1 if extra_paragraph else 0)) * leading + 48.0
        pg.insert_text((x0, footer_y), footer, fontname="KorF", fontsize=10.5)
        doc.save(path)
    return path


def _make_table_pdf(
    path: Path,
    *,
    cell_lines: list[str],
    cell_rect: tuple[float, float, float, float] = (140.0, 100.0, 290.0, 140.0),
    right_cell_text: str = "비고란",
    below_cell_text: str = "하단행내용",
    fontsize: float = 11.0,
) -> Path:
    fpath = _korean_font_path("sans")
    all_text = "".join(["항목", right_cell_text, below_cell_text, *cell_lines, " "])
    sub = fonts.subset_font(fpath, all_text)
    cx0, cy0, cx1, cy1 = cell_rect
    with pymupdf.open() as doc:
        pg = doc.new_page(width=520, height=300)
        pg.insert_font(fontname="KorF", fontbuffer=sub.buffer)
        # Outer 3-column x 2-row table
        pg.draw_rect(pymupdf.Rect(50, cy0, 440, cy1 + 40), width=1.0)
        pg.draw_line((cx0, cy0), (cx0, cy1 + 40), width=0.8)
        pg.draw_line((cx1, cy0), (cx1, cy1 + 40), width=0.8)
        pg.draw_line((50, cy1), (440, cy1), width=0.8)

        pg.insert_text((62, cy0 + 22), "항목", fontname="KorF", fontsize=fontsize)
        for i, line in enumerate(cell_lines):
            pg.insert_text((cx0 + 6, cy0 + 20 + i * 16), line, fontname="KorF", fontsize=fontsize)
        pg.insert_text((cx1 + 8, cy0 + 22), right_cell_text, fontname="KorF", fontsize=fontsize)
        pg.insert_text((cx0 + 6, cy1 + 24), below_cell_text, fontname="KorF", fontsize=fontsize)
        doc.save(path)
    return path


def _make_scan_pdf(
    path: Path,
    *,
    words_line: list[tuple[str, float]],
    y_pt: float = 100.0,
    extra_lines: list[tuple[str, float, float]] | None = None,
    right_border_pt: float | None = None,
    top_border_pt: float | None = None,
    bot_border_pt: float | None = None,
    dpi: int = 300,
    encoding: str = "flate",  # "flate" | "jpeg" | "ccitt"
    with_hidden: bool = True,
    rotation: int = 0,
    w_pt: float = 460.0,
    h_pt: float = 260.0,
    fontsize_pt: float = 12.0,
    seed: int = 42,
) -> tuple[Path, dict[str, pymupdf.Rect]]:
    """Build a synthetic scanned PDF with realistic grain, optional table rules, OCR layer, and rotation."""
    fpath = _korean_font_path("sans")
    scale = dpi / 72.0
    W, H = round(w_pt * scale), round(h_pt * scale)
    rng = np.random.default_rng(seed)

    if encoding == "ccitt":
        bg = np.full((H, W), 255, dtype=np.uint8)
    else:
        # Realistic uneven paper + subtle scan grain (zero hard uniform background)
        gx = np.linspace(-4.0, 4.0, W, dtype=np.float32)[None, :]
        gy = np.linspace(-3.0, 3.0, H, dtype=np.float32)[:, None]
        noise = rng.normal(0.0, 2.2, (H, W)).astype(np.float32)
        bg = np.clip(242.0 + gx + gy + noise, 225, 252).astype(np.uint8)

    # Render crisp ink mask on clean canvas, blur slightly, then darken onto paper.
    ink_im = Image.new("L", (W, H), 0)
    draw = ImageDraw.Draw(ink_im)
    pil_font = ImageFont.truetype(fonts._source(fpath), max(12, int(round(fontsize_pt * scale))))

    boxes_disp: dict[str, pymupdf.Rect] = {}
    for txt, x_pt in words_line:
        px, py = int(round(x_pt * scale)), int(round(y_pt * scale))
        bb = draw.textbbox((px, py), txt, font=pil_font, anchor="ls")
        draw.text((px, py), txt, font=pil_font, fill=255, anchor="ls")
        boxes_disp[txt] = pymupdf.Rect(bb[0] / scale, bb[1] / scale, bb[2] / scale, bb[3] / scale)

    extra_boxes: list[tuple[str, pymupdf.Rect]] = []
    for txt, ex_pt, ey_pt in (extra_lines or ()):
        px, py = int(round(ex_pt * scale)), int(round(ey_pt * scale))
        bb = draw.textbbox((px, py), txt, font=pil_font, anchor="ls")
        draw.text((px, py), txt, font=pil_font, fill=255, anchor="ls")
        extra_boxes.append((txt, pymupdf.Rect(bb[0] / scale, bb[1] / scale, bb[2] / scale, bb[3] / scale)))

    # Draw cell borders if requested.
    rule_w = max(2, int(round(1.0 * scale)))
    t_px = int(round((top_border_pt if top_border_pt is not None else y_pt - 24) * scale))
    b_px = int(round((bot_border_pt if bot_border_pt is not None else y_pt + 16) * scale))
    l_px = int(round(24 * scale))
    if right_border_pt is not None:
        r_px = int(round(right_border_pt * scale))
        draw.line([(r_px, max(4, t_px - 30)), (r_px, min(H - 5, b_px + 30))], fill=255, width=rule_w)
    if top_border_pt is not None:
        r_end = int(round((right_border_pt or (w_pt - 24)) * scale))
        draw.line([(l_px, t_px), (r_end, t_px)], fill=255, width=rule_w)
    if bot_border_pt is not None:
        r_end = int(round((right_border_pt or (w_pt - 24)) * scale))
        draw.line([(l_px, b_px), (r_end, b_px)], fill=255, width=rule_w)

    if encoding == "ccitt":
        ink_arr = (np.asarray(ink_im) >= 128)
        gray = np.where(ink_arr, 0, 255).astype(np.uint8)
    else:
        ink_blur = ink_im.filter(ImageFilter.GaussianBlur(0.55))
        a = np.asarray(ink_blur, np.float32) / 255.0
        gray = np.clip(bg.astype(np.float32) * (1.0 - a) + 28.0 * a, 0, 255).astype(np.uint8)

    # Rotate image raw samples counter-clockwise so /Rotate displays it upright.
    if rotation == 90:
        raw_gray = np.rot90(gray, k=1).copy()
        pw, ph = h_pt, w_pt
    elif rotation == 180:
        raw_gray = np.rot90(gray, k=2).copy()
        pw, ph = w_pt, h_pt
    elif rotation == 270:
        raw_gray = np.rot90(gray, k=3).copy()
        pw, ph = h_pt, w_pt
    else:
        raw_gray = gray
        pw, ph = w_pt, h_pt

    with pymupdf.open() as doc:
        page = doc.new_page(width=pw, height=ph)
        if encoding == "ccitt":
            im_h, im_w = raw_gray.shape
            bw = Image.fromarray(raw_gray, "L").point(lambda v: 0 if v > 128 else 255).convert("1")
            tb = io.BytesIO()
            bw.save(tb, "TIFF", compression="group4", tiffinfo={278: im_h})
            tif = Image.open(io.BytesIO(tb.getvalue()))
            off, cnt = tif.tag_v2[273][0], tif.tag_v2[279][0]
            head = f"<< /Type /XObject /Subtype /Image /Width {im_w} /Height {im_h} /ColorSpace /DeviceGray /BitsPerComponent 1 >>"
            xobj = overlay.new_stream_object(
                doc, head, tb.getvalue()[off:off + cnt],
                filter="/CCITTFaxDecode", decode_parms=f"<< /K -1 /Columns {im_w} /Rows {im_h} >>",
            )
        elif encoding == "jpeg":
            xobj = overlay.make_image_xobject(doc, raw_gray[..., None], colorspace="/DeviceGray", encoding="jpeg")
        else:
            xobj = overlay.make_image_xobject(doc, raw_gray[..., None], colorspace="/DeviceGray", encoding="flate")
        overlay.place_image(doc, page, xobj, pymupdf.Matrix(pw, 0, 0, ph, 0, 0))
        page.set_rotation(rotation)

        boxes_unrot: dict[str, pymupdf.Rect] = {}
        for txt, r_d in boxes_disp.items():
            r_u = rect_from_displayed(page, r_d)
            boxes_unrot[txt] = r_u
            if with_hidden:
                overlay.insert_hidden_text(page, r_u, txt)
        for txt, r_d in extra_boxes:
            r_u = rect_from_displayed(page, r_d)
            if with_hidden:
                overlay.insert_hidden_text(page, r_u, txt)
        doc.save(path)
    return path, boxes_unrot


def _assert_no_overlap(words: list[tuple], *, y_tol: float = 4.0) -> None:
    """Assert no two extracted words on the same horizontal reading line overlap."""
    rows: list[list[pymupdf.Rect]] = []
    for w in sorted(words, key=lambda it: ((it[1] + it[3]) * 0.5, it[0])):
        r = pymupdf.Rect(w[:4])
        cy = (r.y0 + r.y1) * 0.5
        if rows and abs(cy - (rows[-1][0].y0 + rows[-1][0].y1) * 0.5) <= y_tol:
            rows[-1].append(r)
        else:
            rows.append([r])
    for row in rows:
        row.sort(key=lambda r: r.x0)
        for a, b in zip(row, row[1:]):
            assert a.x1 <= b.x0 + 0.5, f"overlapping words: {a} vs {b}"


def _assert_xmp_privacy(doc: pymupdf.Document, expected_mode: str, forbidden: Sequence[str]) -> None:
    xmp = doc.get_xml_metadata() or ""
    assert f"<pdfpatch:mode>{expected_mode}</pdfpatch:mode>" in xmp
    for s in forbidden:
        if s:
            assert s not in xmp, f"privacy leak: {s!r} found in XMP"
    xml_start = xmp.find("<x:xmpmeta")
    xml_end = xmp.rfind("</x:xmpmeta>")
    root = ET.fromstring(xmp[xml_start:xml_end + len("</x:xmpmeta>")])
    ns = {"rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#", "p": "urn:pdf-patch:ns:1.0"}
    items = root.findall(".//p:Log/rdf:Seq/rdf:li", ns)
    assert items
    allowed = {f"{{urn:pdf-patch:ns:1.0}}{t}" for t in ("when", "page", "rect", "mode", "tool")}
    for li in items:
        assert {c.tag for c in li} <= allowed


# ------------------------------------------------------------------ 1. Korean multi-line paragraph reflow
def test_korean_paragraph_3x_longer_wraps_and_preserves_exterior(tmp_path):
    """Replace a word in a 3-line Korean paragraph with a 3x longer word (mixed reused+fallback glyphs)."""
    lines = [
        "신청인은 본 장학금의 지급 조건을 성실히 이행할",
        "것을 서약하며 관련 증빙 서류를 기한 내에",
        "제출합니다.",
    ]
    src = _make_korean_paragraph_pdf(tmp_path / "para.pdf", lines=lines)
    dst = tmp_path / "para_reflowed.pdf"

    # Replacement is ~3x longer than "장학금의" (4 -> 12 chars) and includes chars NOT in the original subset ("대", "국", "행", "부").
    old_word = "장학금의"
    new_word = "대한민국행정안전부장학금의"

    with pymupdf.open(src) as doc:
        pg = doc[0]
        target_rect = pg.search_for(old_word)[0]
        line_words, start, end = reflow.extract_line_words(pg, target_rect)
        assert [w.text for w in line_words[start:end]] == [old_word]

        # Plan must be pure/read-only (does not mutate page fonts or contents).
        orig_contents = pg.read_contents()
        orig_fonts = pg.get_fonts()
        plan = reflow.plan_line_reflow(pg, line_words, start, end, new_word)
        assert pg.read_contents() == orig_contents
        assert pg.get_fonts() == orig_fonts

        assert plan.ok and plan.status == "ok"
        assert plan.scale_x == pytest.approx(1.0)
        assert plan.wrapped_lines >= 1
        assert not plan.pulled_left
        # Prefix words ["신청인은", "본"] are NOT in removed_words!
        assert [w.text for w in plan.removed_words[:2]] == ["장학금의", "지급"]
        # All placements stay within [left_margin, right_margin]
        for pw in plan.placements:
            assert pw.x0 >= plan.left_margin - 0.5
            assert pw.x1 <= plan.right_margin + 0.5

        para_box = pymupdf.Rect(plan.affected_rect)
        before_renders = {z: _render_rgb(pg, z) for z in (1, 2)}

    report = reflow.reflow_text(str(src), str(dst), 1, target_rect, new_word)
    assert report["status"] == "ok"
    assert report["wrapped_lines"] >= 1
    assert report["strategy"] == "installed"
    assert not report["overflow"]
    assert dst.read_bytes().startswith(src.read_bytes())

    with pymupdf.open(src) as doc_a, pymupdf.open(dst) as doc_b:
        pa, pb = doc_a[0], doc_b[0]
        _assert_xmp_privacy(doc_b, "edit-native", [old_word, new_word])

        # Original embedded font object & stream are byte-identical; added fallback subset is small.
        for f_info in pa.get_fonts():
            fx = f_info[0]
            assert doc_a.xref_object(fx) == doc_b.xref_object(fx)
            assert doc_a.extract_font(fx)[3] == doc_b.extract_font(fx)[3]
        new_fonts = [f for f in pb.get_fonts() if f[0] not in {x[0] for x in pa.get_fonts()}]
        assert len(new_fonts) == 1
        with TTFont(io.BytesIO(doc_b.extract_font(new_fonts[0][0])[3])) as tt:
            assert tt["maxp"].numGlyphs < 40

        # Reading-order extraction: header -> reflowed paragraph -> footer, no overlaps!
        words_after = pb.get_text("words")
        _assert_no_overlap(words_after)
        word_texts = [w[4] for w in words_after]
        assert new_word in word_texts
        assert old_word not in word_texts
        assert word_texts.index("장학금") < word_texts.index("신청인은") < word_texts.index(new_word)
        assert word_texts.index(new_word) < word_texts.index("지급") < word_texts.index("제출합니다.")
        assert word_texts.index("제출합니다.") < word_texts.index("2026년")

        # Also check plain get_text("text") preserves reading order (not dumped after footer!).
        plain = pb.get_text("text")
        assert plain.index("장학금 신청 서약서") < plain.index("신청인은") < plain.index(new_word)
        assert plain.index(new_word) < plain.index("제출합니다.") < plain.index("2026년 11월 30일")

        # Every word stays inside the detected right margin.
        for w in words_after:
            if 105.0 <= w[1] <= 175.0:
                assert w[2] <= plan.right_margin + 1.0

        # Zero pixel diff outside the paragraph's affected region (header, footer, untouched prefix!).
        for z, before_im in before_renders.items():
            after_im = _render_rgb(pb, z)
            diff = (before_im != after_im).any(axis=2)
            assert diff.any()
            mask = ((para_box + (-2.0, -2.0, 2.0, 2.0)) * z).irect
            diff[max(0, mask.y0):mask.y1, max(0, mask.x0):mask.x1] = False
            assert not diff.any(), f"{diff.sum()} collateral pixels outside paragraph at {z}x"


# ------------------------------------------------------------------ 2. Table cell: condense & no_room
def test_table_cell_condense_and_no_room_never_crosses_rule(tmp_path):
    """Longer text inside a bordered table cell condenses down to 85% or reports no_room."""
    # Cell width is 150 pt (x=140..290); text starts at x=146 -> ~141 pt interior room.
    src = _make_table_pdf(tmp_path / "table.pdf", cell_lines=["홍길동 담당자"])
    dst_cond = tmp_path / "table_condensed.pdf"
    dst_noroom = tmp_path / "table_noroom.pdf"

    with pymupdf.open(src) as doc:
        pg = doc[0]
        rect = pg.search_for("홍길동")[0]
        line_words, start, end = reflow.extract_line_words(pg, rect)
        assert [w.text for w in line_words] == ["홍길동", "담당자"]

        # 2a. Longer replacement that overflows 100% (~152 pt total) but fits condensed in [0.85, 1.0).
        cond_word = "홍길동선임연구책임위원"  # 11 chars + space + 3 chars ~ 152 pt -> needs ~92% scale
        plan_cond = reflow.plan_line_reflow(pg, line_words, start, end, cond_word)
        assert plan_cond.right_bound_kind == "table_rule"
        assert plan_cond.right_margin < 290.0
        assert plan_cond.status == "condensed"
        assert plan_cond.ok
        assert 0.85 <= plan_cond.scale_x < 1.0
        assert plan_cond.wrapped_lines == 0
        for pw in plan_cond.placements:
            assert pw.x1 <= 289.0

        # 2b. Way too long -> even at 85% cannot fit inside the cell -> "no_room" with suggestion!
        huge_word = "대한민국서울특별시종로구세종대로정부서울청사장학금담당자"
        plan_no = reflow.plan_line_reflow(pg, line_words, start, end, huge_word)
        assert plan_no.status == "no_room"
        assert not plan_no.ok
        assert plan_no.overflow_pt > 0.0
        assert plan_no.max_chars > 0
        assert plan_no.suggestion and "85%" in plan_no.suggestion
        with pytest.raises(ValueError, match="no_room"):
            reflow.apply_plan(doc, plan_no)

        before_im = _render_rgb(pg, 2)

    # Apply condensed edit and verify it stays strictly inside cell borders & neighbouring cell untouched.
    rep_cond = reflow.reflow_text(str(src), str(dst_cond), 1, rect, cond_word)
    assert rep_cond["status"] == "condensed"
    assert 0.85 <= rep_cond["scale_x"] < 1.0
    assert dst_cond.read_bytes().startswith(src.read_bytes())

    with pymupdf.open(dst_cond) as doc_b:
        pb = doc_b[0]
        words = pb.get_text("words")
        _assert_no_overlap(words)
        w_new = next(w for w in words if w[4] == cond_word)
        w_tail = next(w for w in words if w[4] == "담당자")
        w_right = next(w for w in words if w[4] == "비고란")
        assert w_new[2] < w_tail[0]
        assert w_tail[2] < 290.0  # NEVER crosses the right cell rule!
        assert w_right[0] > 290.0  # Neighbouring column untouched!

        # Verify zero pixel change outside the edited cell [141, 101, 289, 139].
        after_im = _render_rgb(pb, 2)
        diff = (before_im != after_im).any(axis=2)
        assert diff.any()
        cell_px = (pymupdf.Rect(141, 101, 289, 139) * 2).irect
        diff[cell_px.y0:cell_px.y1, cell_px.x0:cell_px.x1] = False
        assert not diff.any(), f"{diff.sum()} pixels leaked outside table cell"

    # no_room must not create output file.
    rep_no = reflow.reflow_text(str(src), str(dst_noroom), 1, rect, huge_word)
    assert rep_no["status"] == "no_room"
    assert rep_no["overflow"] is True
    assert rep_no["suggestion"]
    assert not dst_noroom.exists()


def test_multiline_cell_wraps_inside_cell_never_crosses_bottom_rule(tmp_path):
    """Multi-line text inside a bordered table cell wraps within the cell and never touches the next row."""
    src = _make_table_pdf(
        tmp_path / "mcell.pdf",
        cell_lines=["신청인은 서류를 제출", "합니다."],
        cell_rect=(140.0, 100.0, 290.0, 150.0),
        below_cell_text="다음행텍스트",
    )
    dst = tmp_path / "mcell_out.pdf"
    with pymupdf.open(src) as doc:
        rect = doc[0].search_for("서류를")[0]
        before_below = doc[0].search_for("다음행텍스트")[0]

    # Uncondensed wrap inside cell: "증빙서류일체들을" stays on line 0, pushing "제출" to line 1.
    rep = reflow.reflow_text(str(src), str(dst), 1, rect, "증빙서류일체들을")
    assert rep["status"] == "ok"
    assert rep["wrapped_lines"] == 1
    with pymupdf.open(dst) as doc:
        pb = doc[0]
        _assert_no_overlap(pb.get_text("words"))
        assert pb.search_for("증빙서류일체들을")
        assert tuple(pb.search_for("다음행텍스트")[0]) == pytest.approx(tuple(before_below), abs=0.01)
        # All wrapped words remain strictly above the bottom cell rule y=150 and left of x=290.
        for tok in ("신청인은", "증빙서류일체들을", "제출", "합니다."):
            r = pb.search_for(tok)[0]
            assert r.x1 < 290.0 and r.y1 < 150.0

    # Even longer replacement wraps AND condenses inside the cell (still never crosses rules).
    dst_cond = tmp_path / "mcell_cond_out.pdf"
    rep_c = reflow.reflow_text(str(src), str(dst_cond), 1, rect, "장학금증빙서류일체를")
    assert rep_c["status"] == "condensed"
    assert 0.85 <= rep_c["scale_x"] < 1.0
    assert rep_c["wrapped_lines"] == 1
    with pymupdf.open(dst_cond) as doc:
        pb = doc[0]
        _assert_no_overlap(pb.get_text("words"))
        for tok in ("신청인은", "장학금증빙서류일체를", "제출", "합니다."):
            r = pb.search_for(tok)[0]
            assert r.x1 < 290.0 and r.y1 < 150.0


# ------------------------------------------------------------------ 3. Shorter replacement closes gap
def test_shorter_replacement_pulls_following_words_left_on_same_line_only(tmp_path):
    """Shorter replacement pulls following words left on the edited line without touching later lines."""
    lines = [
        "신청인은 대한민국장학재단의 지원금을 수령합니다.",
        "두번째 문장은 절대 이동하지 않습니다.",
    ]
    src = _make_korean_paragraph_pdf(tmp_path / "short.pdf", lines=lines)
    dst = tmp_path / "short_out.pdf"

    old_word = "대한민국장학재단의"
    new_word = "본"

    with pymupdf.open(src) as doc:
        pg = doc[0]
        rect = pg.search_for(old_word)[0]
        orig_tail_x0 = pg.search_for("지원금을")[0].x0
        orig_line2_words = [
            (w[4], tuple(round(v, 3) for v in w[:4]))
            for w in pg.get_text("words")
            if 130.0 <= w[1] <= 155.0
        ]
        line_words, start, end = reflow.extract_line_words(pg, rect)
        plan = reflow.plan_line_reflow(pg, line_words, start, end, new_word)
        assert plan.status == "ok"
        assert plan.pulled_left is True
        assert plan.wrapped_lines == 0
        assert plan.affected_lines == [0]

    rep = reflow.reflow_text(str(src), str(dst), 1, rect, new_word)
    assert rep["status"] == "ok"
    assert rep["pulled_left"] is True
    assert rep["wrapped_lines"] == 0
    assert dst.read_bytes().startswith(src.read_bytes())

    with pymupdf.open(dst) as doc:
        pb = doc[0]
        _assert_no_overlap(pb.get_text("words"))
        new_r = pb.search_for(new_word)[0]
        tail_r = pb.search_for("지원금을")[0]
        # Following word pulled significantly left (gap closed!)
        assert tail_r.x0 < orig_tail_x0 - 40.0
        assert 1.5 <= tail_r.x0 - new_r.x1 <= 10.0
        # Line 2 words are 100% untouched at their exact original coordinates!
        after_line2_words = [
            (w[4], tuple(round(v, 3) for v in w[:4]))
            for w in pb.get_text("words")
            if 130.0 <= w[1] <= 155.0
        ]
        assert after_line2_words == orig_line2_words


# ------------------------------------------------------------------ 4. Multi-column & adjacent paragraph isolation
def test_two_column_layout_never_crosses_into_second_column(tmp_path):
    """Reflowing column 1 never crosses into column 2 even without a dividing vertical rule."""
    fpath = _korean_font_path("sans")
    col1 = ["신청자는 관련 서류를", "기한내 제출해야", "합니다."]
    col2 = ["우측 안내사항입니다.", "문의는 담당부서로", "연락바랍니다."]
    sub = fonts.subset_font(fpath, "".join(col1 + col2 + [" "]))
    src = tmp_path / "twocol.pdf"
    dst = tmp_path / "twocol_out.pdf"
    with pymupdf.open() as doc:
        pg = doc.new_page(width=520, height=260)
        pg.insert_font(fontname="KorF", fontbuffer=sub.buffer)
        for i, (l1, l2) in enumerate(zip(col1, col2)):
            pg.insert_text((50, 80 + i * 18), l1, fontname="KorF", fontsize=11)
            pg.insert_text((260, 80 + i * 18), l2, fontname="KorF", fontsize=11)
        doc.save(src)

    with pymupdf.open(src) as doc:
        pg = doc[0]
        rect = pg.search_for("관련")[0]
        col2_before = [(w[4], tuple(round(v, 2) for v in w[:4])) for w in pg.get_text("words") if w[0] >= 250]

    rep = reflow.reflow_text(str(src), str(dst), 1, rect, "필수증빙관련")
    assert rep["ok"] if "ok" in rep else rep["status"] in ("ok", "condensed")
    assert rep["wrapped_lines"] >= 1
    with pymupdf.open(dst) as doc:
        pb = doc[0]
        _assert_no_overlap(pb.get_text("words"))
        # Column 1 never crosses into column 2 (x < 254).
        for w in pb.get_text("words"):
            if w[0] < 240:
                assert w[2] < 255.0
        # Column 2 untouched!
        col2_after = [(w[4], tuple(round(v, 2) for v in w[:4])) for w in pb.get_text("words") if w[0] >= 250]
        assert col2_after == col2_before


def test_paragraph_boundary_does_not_spill_into_next_paragraph(tmp_path):
    """A paragraph with a short last line stops before the following paragraph."""
    p1 = [
        "첫번째 문단의 첫줄입니다.",
        "끝.",
    ]
    p2 = [
        "두번째 문단은 건드리면 안됩니다.",
    ]
    src = _make_korean_paragraph_pdf(tmp_path / "twopara.pdf", lines=p1, extra_paragraph=p2)
    with pymupdf.open(src) as doc:
        pg = doc[0]
        rect = pg.search_for("문단의")[0]
        line_words, start, end = reflow.extract_line_words(pg, rect)
        plan = reflow.plan_line_reflow(pg, line_words, start, end, "매우아주긴첫번째문단의")
        # Paragraph 1 has only 2 lines; Paragraph 2 must NOT be included!
        assert len(plan.paragraph_lines) == 2
        assert all("두번째" not in w.text for ln in plan.paragraph_lines for w in ln)


# ------------------------------------------------------------------ 5. Native rotated pages (90, 180, 270)
@pytest.mark.parametrize("rotation", [90, 180, 270])
def test_rotated_native_paragraph_direct_and_form_xobject(tmp_path, rotation):
    """Reflow works on rotated pages (90/180/270) with both direct streams and show_pdf_page Form XObjects."""
    lines = [
        "신청인은 본 서류를 제출할",
        "것을 서약합니다.",
    ]
    base_src = _make_korean_paragraph_pdf(tmp_path / f"base_{rotation}.pdf", lines=lines, width=420, height=320)
    rot_src = tmp_path / f"rot_{rotation}.pdf"
    rot_dst = tmp_path / f"rot_{rotation}_out.pdf"

    # Build rotated page via show_pdf_page (Form XObject) + /Rotate (same pattern as make_forms.py).
    with pymupdf.open(base_src) as upright, pymupdf.open() as doc:
        w, h = (320, 420) if rotation in (90, 270) else (420, 320)
        pg = doc.new_page(width=w, height=h)
        pg.show_pdf_page(pg.rect, upright, 0, rotate=rotation)
        pg.set_rotation(rotation)
        doc.save(rot_src)

    with pymupdf.open(rot_src) as doc:
        pg = doc[0]
        assert pg.rotation == rotation
        rect = pg.search_for("서류를")[0]
        before_disp = _render_rgb(pg, 2)

    new_word = "장학금증빙서류를"
    rep = reflow.reflow_text(str(rot_src), str(rot_dst), 1, rect, new_word)
    assert rep["status"] in ("ok", "condensed")
    assert rep["wrapped_lines"] >= 1
    assert rot_dst.read_bytes().startswith(rot_src.read_bytes())

    with pymupdf.open(rot_dst) as doc:
        pb = doc[0]
        assert pb.rotation == rotation
        tp = pb.get_textpage(matrix=pb.rotation_matrix, clip=pb.rect)
        disp_words = tp.extractWORDS()
        _assert_no_overlap(disp_words)
        texts = [w[4] for w in disp_words]
        assert new_word in texts and "서류를" not in texts
        assert texts.index("신청인은") < texts.index(new_word) < texts.index("제출할") < texts.index("서약합니다.")
        # Visual sanity: displayed render changed inside paragraph, unchanged in header/footer.
        after_disp = _render_rgb(pb, 2)
        diff = (before_disp != after_disp).any(axis=2)
        assert diff.any()
        # Header (y_disp < 75) and footer (y_disp > 210) untouched!
        assert not diff[:140, :].any()
        assert not diff[430:, :].any()


# ------------------------------------------------------------------ 6. Scan line shift (free space, condense, no_room, OCR sync)
@pytest.mark.parametrize("encoding", ["flate", "jpeg", "ccitt"])
def test_scan_line_shift_with_free_space_and_ocr_sync(tmp_path, encoding):
    """Longer replacement on a scan shifts right-hand ink clusters into free paper space and syncs OCR."""
    src, boxes = _make_scan_pdf(
        tmp_path / f"scan_{encoding}.pdf",
        words_line=[("신청인", 40.0), ("홍길동", 92.0), ("입니다.", 142.0)],
        y_pt=100.0,
        extra_lines=[("하단고정문구", 40.0, 175.0)],
        right_border_pt=380.0,
        top_border_pt=72.0,
        bot_border_pt=120.0,
        encoding=encoding,
        with_hidden=True,
    )
    dst = tmp_path / f"scan_{encoding}_out.pdf"
    rect = boxes["홍길동"]
    new_text = "홍길동선생님"

    with pymupdf.open(src) as doc:
        pg = doc[0]
        plan = reflow.plan_scan_line_shift(pg, rect, new_text, font_class="sans")
        assert plan.ok and plan.status == "ok"
        assert plan.scale_x == pytest.approx(1.0)
        assert plan.shift_px > 50.0  # ~3 extra Hangul chars at 300 dpi
        assert plan.shift_pt > 15.0
        assert len(plan.clusters) >= 1
        assert plan.right_bound_kind == "cell_rule"
        assert any(w[0] == "입니다." for w in plan.shifted_hidden_words)
        before_gray = _render_gray(pg, 2.0)

    rep = reflow.reflow_scan_line(str(src), str(dst), 1, rect, new_text, font_class="sans")
    assert rep["status"] == "ok"
    assert rep["mode"] == "edit-printed"
    assert rep["clusters_shifted"] >= 1
    assert rep["hidden_words_shifted"] >= 1
    assert dst.read_bytes().startswith(src.read_bytes())

    with pymupdf.open(src) as doc_a, pymupdf.open(dst) as doc_b:
        pb = doc_b[0]
        _assert_xmp_privacy(doc_b, "edit-printed", ["홍길동", new_text, "입니다."])

        # Hidden OCR text layer synced in reading order!
        new_hits = pb.search_for(new_text)
        assert new_hits, "replacement text missing from hidden OCR layer"
        tail_hits = pb.search_for("입니다.")
        assert tail_hits, "shifted word missing from hidden OCR layer"
        assert tail_hits[0].x0 > boxes["입니다."].x0 + 12.0  # shifted right!
        assert tail_hits[0].x0 > new_hits[0].x1 - 2.0  # non-overlapping reading order!
        assert pb.search_for("신청인")[0].x0 == pytest.approx(boxes["신청인"].x0, abs=1.0)
        assert pb.search_for("하단고정문구"), "untouched line disappeared"

        # Visual verification: ink appeared at shifted position of "입니다." and lower line untouched!
        after_gray = _render_gray(pb, 2.0)
        # Check shifted destination of "입니다." actually has dark ink pixels (< 140)!
        dst_tail_px = (tail_hits[0] * 2.0).irect
        tail_crop = after_gray[dst_tail_px.y0:dst_tail_px.y1, dst_tail_px.x0:dst_tail_px.x1]
        assert tail_crop.size > 0 and (tail_crop < 140).sum() > 25

        # Check lower untouched line (y > 140 pt -> y_px > 280) and right border rule (x ~ 380 pt) untouched!
        tol = 0 if encoding in ("flate", "ccitt") else 6
        lower_diff = np.abs(after_gray[280:, :] - before_gray[280:, :])
        assert int(lower_diff.max()) <= tol

        # Right cell border at x=380pt (760px at 2x) must remain dark and unbroken!
        border_strip = after_gray[150:230, 757:763]
        assert (border_strip.min(axis=1) < 140).mean() > 0.90


def test_scan_cell_condense_and_no_room_no_wrapping(tmp_path):
    """Scan edits inside a narrow cell condense down to 85% and then report no_room (never wrap)."""
    # Tight cell: right border at x=202pt; "홍길동"(92..126) + "님"(134..146) -> ~50pt free right.
    src, boxes = _make_scan_pdf(
        tmp_path / "scan_tight.pdf",
        words_line=[("성명", 40.0), ("홍길동", 92.0), ("님", 134.0)],
        y_pt=100.0,
        right_border_pt=202.0,
        top_border_pt=72.0,
        bot_border_pt=120.0,
        encoding="flate",
        with_hidden=True,
    )
    dst_cond = tmp_path / "scan_tight_cond.pdf"
    dst_no = tmp_path / "scan_tight_no.pdf"
    rect = boxes["홍길동"]

    with pymupdf.open(src) as doc:
        pg = doc[0]
        # Probe exact width so we trigger condensed (scale_x in [0.85, 1.0)) reliably.
        cond_text = "홍길동선임연구위원"  # ~9 chars (~100pt) vs ~84pt avail -> ~85-95%
        p_cond = reflow.plan_scan_line_shift(pg, rect, cond_text, font_class="sans", align="left")
        # If 9 chars slightly misses [0.85, 1.0) on a host font, pick exact length in [0.85, 0.99].
        for cand in ("홍길동선임연구", "홍길동선임연구원", "홍길동선임연구위원", "홍길동책임연구원님"):
            p = reflow.plan_scan_line_shift(pg, rect, cand, font_class="sans", align="left")
            if p.status == "condensed":
                cond_text, p_cond = cand, p
                break
        assert p_cond.status == "condensed"
        assert p_cond.ok
        assert 0.85 <= p_cond.scale_x < 1.0
        assert p_cond.right_bound_kind == "cell_rule"

        # Very long text -> no_room (scans NEVER wrap!).
        huge = "대한민국행정안전부소속장학금신청인홍길동선생님"
        p_no = reflow.plan_scan_line_shift(pg, rect, huge, font_class="sans", align="left")
        assert p_no.status == "no_room"
        assert not p_no.ok
        assert p_no.overflow_pt > 0.0
        assert p_no.scale_x == .8 and p_no.font_scale == .9 and "80%" in p_no.suggestion
        stricter = reflow.plan_scan_line_shift(pg, rect, huge, font_class="sans", align="left", min_scale_x=.85)
        assert stricter.overflow_pt > p_no.overflow_pt and "85%" in stricter.suggestion
        with pytest.raises(ValueError, match="no_room"):
            reflow.apply_scan_line_shift(doc, p_no)

    rep_c = reflow.reflow_scan_line(str(src), str(dst_cond), 1, rect, cond_text, font_class="sans", align="left")
    assert rep_c["status"] == "condensed"
    assert dst_cond.read_bytes().startswith(src.read_bytes())
    with pymupdf.open(dst_cond) as doc_b:
        pb = doc_b[0]
        # Shifted "님" stays strictly left of right border x=202pt!
        nim = pb.search_for("님")
        assert nim and nim[0].x1 < 202.0

    rep_n = reflow.reflow_scan_line(str(src), str(dst_no), 1, rect, huge, font_class="sans", align="left")
    assert rep_n["status"] == "no_room"
    assert not dst_no.exists()


def test_scan_shorter_replacement_pulls_clusters_left(tmp_path):
    """Shorter replacement on a scan shifts following ink clusters left to close the gap."""
    src, boxes = _make_scan_pdf(
        tmp_path / "scan_short.pdf",
        words_line=[("신청인", 40.0), ("대한민국정부", 92.0), ("귀하", 174.0)],
        y_pt=100.0,
        right_border_pt=360.0,
        encoding="flate",
        with_hidden=True,
    )
    dst = tmp_path / "scan_short_out.pdf"
    rect = boxes["대한민국정부"]

    rep = reflow.reflow_scan_line(str(src), str(dst), 1, rect, "본인", font_class="sans")
    assert rep["status"] == "ok"
    assert rep["shift_px"] < -30.0
    assert rep["clusters_shifted"] >= 1
    with pymupdf.open(dst) as doc:
        pb = doc[0]
        guiha = pb.search_for("귀하")[0]
        assert guiha.x0 < boxes["귀하"].x0 - 20.0


@pytest.mark.parametrize("rotation", [90, 180, 270])
def test_rotated_scan_line_shift(tmp_path, rotation):
    """Scan line shift works accurately on rotated pages (90, 180, 270) with hidden OCR sync."""
    src, boxes = _make_scan_pdf(
        tmp_path / f"scan_rot{rotation}.pdf",
        words_line=[("성명", 40.0), ("홍길동", 86.0), ("서명", 136.0)],
        y_pt=100.0,
        extra_lines=[("고정줄", 40.0, 185.0)],
        right_border_pt=360.0,
        encoding="flate",
        with_hidden=True,
        rotation=rotation,
    )
    dst = tmp_path / f"scan_rot{rotation}_out.pdf"
    rect = boxes["홍길동"]

    with pymupdf.open(src) as doc:
        pg = doc[0]
        assert pg.rotation == rotation
        orig_sig_disp = rect_to_displayed(pg, boxes["서명"])
        before_disp = _render_gray(pg, 2.0)

    rep = reflow.reflow_scan_line(str(src), str(dst), 1, rect, "홍길동대표", font_class="sans")
    assert rep["status"] == "ok"
    assert rep["shift_px"] > 20.0
    assert dst.read_bytes().startswith(src.read_bytes())

    with pymupdf.open(dst) as doc:
        pb = doc[0]
        assert pb.rotation == rotation
        new_hits = pb.search_for("홍길동대표")
        sig_hits = pb.search_for("서명")
        assert new_hits and sig_hits
        new_sig_disp = rect_to_displayed(pb, sig_hits[0])
        assert new_sig_disp.x0 > orig_sig_disp.x0 + 8.0
        # Untouched lower displayed band (y_disp > 150 -> y_px > 300) is bit-identical!
        after_disp = _render_gray(pb, 2.0)
        assert int(np.abs(after_disp[300:, :] - before_disp[300:, :]).max()) == 0


# ------------------------------------------------------------------ 7. API ergonomics & guardrails
def test_plan_line_reflow_accepts_pymupdf_tuples_and_custom_metrics(tmp_path):
    """plan_line_reflow works directly with page.get_text('words') tuples and callable/dict font_metrics."""
    src = _make_korean_paragraph_pdf(
        tmp_path / "api.pdf",
        lines=["Hello world sample text", "second line end."],
        header="Title",
        footer="Footer",
    )
    with pymupdf.open(src) as doc:
        pg = doc[0]
        raw_words = [w for w in pg.get_text("words") if 105.0 <= w[1] <= 125.0]
        raw_words.sort(key=lambda w: w[0])
        assert [w[4] for w in raw_words] == ["Hello", "world", "sample", "text"]

        # Callable font_metrics
        p1 = reflow.plan_line_reflow(pg, raw_words, 1, 2, "wonderful", lambda s: len(s) * 6.0)
        assert p1.ok and p1.wrapped_lines == 1
        # Dict font_metrics
        p2 = reflow.plan_line_reflow(pg, raw_words, 1, 2, "hi", {"size": 11.0, "space_width": 3.5})
        assert p2.ok and p2.pulled_left

    # Refuses in-place edits.
    with pytest.raises(ValueError, match="in place"):
        reflow.reflow_text(str(src), str(src), 1, (60, 108, 100, 125), "Hi")
    with pytest.raises(ValueError, match="in place"):
        reflow.reflow_scan_line(str(src), str(src), 1, (60, 108, 100, 125), "Hi")


def test_scan_path_patent_guardrails(tmp_path):
    """Scan line shift obeys docs/PATENT-NOTES.md: no fontTools in module globals, no Type3, standard hidden fonts only."""
    assert "fontTools" not in reflow.__dict__
    src, boxes = _make_scan_pdf(
        tmp_path / "guard.pdf",
        words_line=[("신청인", 40.0), ("홍길동", 92.0), ("서명", 142.0)],
        encoding="flate",
        with_hidden=True,
    )
    dst = tmp_path / "guard_out.pdf"
    rep = reflow.reflow_scan_line(str(src), str(dst), 1, boxes["홍길동"], "홍길동선생님", font_class="sans")
    assert rep["status"] == "ok"
    with pymupdf.open(dst) as doc:
        assert doc.embfile_count() == 0
        for x in range(1, doc.xref_length()):
            _, st = doc.xref_get_key(x, "Subtype")
            assert st != "/Type3"


def test_direct_stream_rotated_cropped_native_reflow(tmp_path):
    """Direct page content stream with rotated Tm and non-zero cropbox reflows cleanly in reading order."""
    fpath = _korean_font_path("sans")
    lines = ["신청인은 본 서류를 제출할", "것을 서약합니다."]
    sub = fonts.subset_font(fpath, "".join(lines) + " ")
    src = tmp_path / "direct_rot90.pdf"
    dst = tmp_path / "direct_rot90_out.pdf"

    with pymupdf.open() as doc:
        # Page rotated 90 deg with non-zero cropbox; text emitted directly into page Contents via write_upright_text.
        pg = doc.new_page(width=360, height=460)
        pg.set_cropbox((15, 20, 335, 440))  # unrot 320 x 420 -> displayed 420 x 320
        pg.set_rotation(90)
        for i, line in enumerate(lines):
            origin_unrot = pymupdf.Point(50.0, 100.0 + i * 18.0) * pg.derotation_matrix
            overlay.write_upright_text(pg, origin_unrot, line, sub, 11.0)
        doc.save(src)

    with pymupdf.open(src) as doc:
        pg = doc[0]
        rect = pg.search_for("서류를")[0]
    rep = reflow.reflow_text(str(src), str(dst), 1, rect, "필수증빙서류를")
    assert rep["status"] in ("ok", "condensed")
    assert rep["wrapped_lines"] >= 1
    assert dst.read_bytes().startswith(src.read_bytes())
    with pymupdf.open(dst) as doc:
        pb = doc[0]
        assert pb.rotation == 90
        tp = pb.get_textpage(matrix=pb.rotation_matrix, clip=pb.rect)
        words = tp.extractWORDS()
        _assert_no_overlap(words)
        texts = [w[4] for w in words]
        assert "필수증빙서류를" in texts and "서류를" not in texts
        assert texts.index("신청인은") < texts.index("필수증빙서류를") < texts.index("제출할") < texts.index("서약합니다.")


def test_scan_image_only_without_ocr_layer_shifts_ink(tmp_path):
    """Pure pixel-only scan (no hidden text layer) shifts right-hand ink clusters cleanly."""
    src, boxes = _make_scan_pdf(
        tmp_path / "imgonly.pdf",
        words_line=[("신청인", 40.0), ("홍길동", 92.0), ("서명", 142.0)],
        y_pt=100.0,
        right_border_pt=360.0,
        encoding="flate",
        with_hidden=False,
    )
    dst = tmp_path / "imgonly_out.pdf"
    with pymupdf.open(src) as doc:
        before_gray = _render_gray(doc[0], 2.0)

    rep = reflow.reflow_scan_line(str(src), str(dst), 1, boxes["홍길동"], "홍길동대표님", font_class="sans", use_ocr=False)
    assert rep["status"] == "ok"
    assert rep["clusters_shifted"] >= 1
    assert rep["shift_px"] > 50.0
    assert dst.read_bytes().startswith(src.read_bytes())
    with pymupdf.open(dst) as doc:
        pb = doc[0]
        assert pb.search_for("홍길동대표님")
        after_gray = _render_gray(pb, 2.0)
        # Shifted "서명" ink appears to the right of its original x1 (~170 pt -> 340 px at 2x).
        shifted_x0 = int((boxes["서명"].x0 + rep["shift_pt"]) * 2.0)
        shifted_x1 = int((boxes["서명"].x1 + rep["shift_pt"]) * 2.0)
        band = after_gray[175:210, shifted_x0:shifted_x1]
        assert band.size > 0 and (band < 140).sum() > 25
        # Untouched lower paper is bit-identical.
        assert int(np.abs(after_gray[260:, :] - before_gray[260:, :]).max()) == 0


def test_multiword_replacement_wraps_cleanly_and_document_hooks_work(tmp_path):
    """Multi-word replacement wraps cleanly; edit_native_document / edit_scan_document leave doc untouched on no_room."""
    src = _make_korean_paragraph_pdf(
        tmp_path / "multiword.pdf",
        lines=[
            "신청인은 본 서류를 기한내에 제출할",
            "것을 성실히 서약합니다.",
        ],
    )
    dst = tmp_path / "multiword_out.pdf"
    with pymupdf.open(src) as doc:
        rect = doc[0].search_for("서류를")[0]
    rep = reflow.reflow_text(str(src), str(dst), 1, rect, "관련 증빙 서류 일체를")
    assert rep["status"] in ("ok", "condensed")
    assert rep["wrapped_lines"] == 1
    with pymupdf.open(dst) as doc:
        words = doc[0].get_text("words")
        _assert_no_overlap(words)
        texts = [w[4] for w in words]
        for tok in ("신청인은", "본", "관련", "증빙", "서류", "일체를", "기한내에", "제출할", "것을", "성실히", "서약합니다."):
            assert tok in texts

    # Verify edit_native_document leaves doc unmodified on no_room.
    tbl = _make_table_pdf(tmp_path / "hook_tbl.pdf", cell_lines=["홍길동"])
    with pymupdf.open(tbl) as doc:
        before_bytes = doc[0].read_contents()
        r_cell = doc[0].search_for("홍길동")[0]
        res = reflow.edit_native_document(doc, 1, r_cell, "대한민국서울특별시종로구세종대로정부청사장학금신청인홍길동")
        assert res["status"] == "no_room"
        assert res["overflow"] is True
        assert res["suggestion"]
        assert doc[0].read_contents() == before_bytes

    # Verify edit_scan_document leaves doc unmodified on no_room.
    scan_src, sboxes = _make_scan_pdf(
        tmp_path / "hook_scan.pdf",
        words_line=[("성명", 40.0), ("홍길동", 92.0)],
        right_border_pt=165.0,
        encoding="flate",
    )
    with pymupdf.open(scan_src) as doc:
        pl = placements(doc[0])[-1]
        before_px = overlay.decode_pixels(doc, pl.xref)
        res_s = reflow.edit_scan_document(doc, 1, sboxes["홍길동"], "대한민국서울특별시정부청사장학금신청인", font_class="sans")
        assert res_s["status"] == "no_room"
        assert res_s["overflow"] is True
        assert res_s["suggestion"]
        np.testing.assert_array_equal(overlay.decode_pixels(doc, pl.xref), before_px)


def test_single_bt_block_preserves_reading_order_and_footer_pixels(tmp_path):
    """Header + 3-line Korean paragraph + Footer inside ONE single BT..ET block keeps reading order and pixels."""
    fpath = _korean_font_path("sans")
    header = "SingleBT Header"
    lines = [
        "신청인은 본 서류의 지급 조건을 성실히 이행할",
        "것을 서약하며 관련 증빙을 기한 내에",
        "제출합니다.",
    ]
    footer = "2026년 11월 30일 서명"
    sub = fonts.subset_font(fpath, "".join([header, footer, *lines, " "]))
    src = tmp_path / "single_bt.pdf"
    dst = tmp_path / "single_bt_out.pdf"

    # Build a single BT..ET stream with Td/T* using the embedded subset font's GIDs.
    with pymupdf.open() as doc:
        pg = doc.new_page(width=520, height=360)
        pg.insert_font(fontname="KorF", fontbuffer=sub.buffer)
        font_obj = reflow._Font.load(pg, pg.get_fonts()[0])
        cmap = font_obj.codes("".join(set("".join([header, footer, *lines, " "]))), [])

        def enc(s: str) -> str:
            return "<" + b"".join(font_obj.encoded(cmap[ch]) for ch in s).hex() + ">"

        ops = [
            "BT",
            "/KorF 13 Tf",
            "60 300 Td",
            f"{enc(header)} Tj",
            "/KorF 11 Tf",
            "18 TL",
            "0 -55 Td",
            f"{enc(lines[0])} Tj",
            f"{enc(lines[1])} '",
            f"{enc(lines[2])} '",
            "/KorF 10 Tf",
            "0 -60 Td",
            f"{enc(footer)} Tj",
            "ET",
        ]
        pg.set_contents(overlay.new_stream_object(doc, "<<>>", "\n".join(ops).encode("ascii")))
        doc.save(src)

    with pymupdf.open(src) as doc:
        pg = doc[0]
        rect = pg.search_for("서류의")[0]
        before_im = _render_rgb(pg, 2)

    new_word = "대한민국행정안전부서류의"
    rep = reflow.reflow_text(str(src), str(dst), 1, rect, new_word)
    assert rep["status"] == "ok"
    assert rep["wrapped_lines"] >= 1
    assert dst.read_bytes().startswith(src.read_bytes())

    with pymupdf.open(dst) as doc:
        pb = doc[0]
        _assert_no_overlap(pb.get_text("words"))
        plain = pb.get_text("text")
        assert plain.index(header) < plain.index("신청인은") < plain.index(new_word)
        assert plain.index(new_word) < plain.index("제출합니다.") < plain.index(footer)
        # Header (y_disp < 85 -> 170px) and Footer (y_disp > 210 -> 420px) are bit-identical!
        after_im = _render_rgb(pb, 2)
        assert not (before_im[:165, :] != after_im[:165, :]).any()
        assert not (before_im[415:, :] != after_im[415:, :]).any()


def test_direct_font_dict_and_verify_reflow_hook(tmp_path):
    """Direct (xref 0) Type1 font dict reflows cleanly and verify_reflow validates wrapped edits and no_room."""
    src = tmp_path / "direct_t1.pdf"
    dst = tmp_path / "direct_t1_out.pdf"
    with pymupdf.open() as doc:
        pg = doc.new_page(width=300, height=180)
        doc.xref_set_key(
            pg.xref,
            "Resources",
            "<< /Font << /F << /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >> >> >>",
        )
        stream = b"BT /F 11 Tf 40 120 Td (Alpha old beta gamma) Tj 0 -16 Td (end.) Tj ET"
        pg.set_contents(overlay.new_stream_object(doc, "<<>>", stream))
        doc.save(src)

    with pymupdf.open(src) as doc:
        pg = doc[0]
        before = pg.get_displaylist()
        rect = pg.search_for("old")[0]
        rep = reflow.edit_native_document(doc, 1, rect, "extended multi word")
        assert rep["status"] in ("ok", "condensed")
        assert rep["wrapped_lines"] == 1
        assert reflow.verify_reflow(before, pg, rep, "extended multi word") is True
        overlay.save_incremental(doc) if False else doc.save(dst)

    with pymupdf.open(dst) as doc:
        words = doc[0].get_text("words")
        _assert_no_overlap(words)
        texts = [w[4] for w in words]
        assert texts == ["Alpha", "extended", "multi", "word", "beta", "gamma", "end."]

    # verify_reflow returns False cleanly on no_room report.
    with pymupdf.open(src) as doc:
        pg = doc[0]
        before = pg.get_displaylist()
        assert reflow.verify_reflow(before, pg, {"status": "no_room"}, "anything") is False


def test_coloured_paragraph_preserves_color_and_size(tmp_path):
    """Reflowed replacement and wrapped words preserve non-black RGB colour and original font size."""
    fpath = _korean_font_path("sans")
    lines = ["신청인은 본 서류를 기한 내에 제출할", "것을 서약합니다."]
    sub = fonts.subset_font(fpath, "".join(lines) + " ")
    src = tmp_path / "color.pdf"
    dst = tmp_path / "color_out.pdf"
    navy = (0.1, 0.25, 0.65)
    with pymupdf.open() as doc:
        pg = doc.new_page(width=420, height=240)
        pg.insert_font(fontname="KorF", fontbuffer=sub.buffer)
        for i, ln in enumerate(lines):
            pg.insert_text((50, 90 + i * 18), ln, fontname="KorF", fontsize=11.5, color=navy)
        doc.save(src)

    with pymupdf.open(src) as doc:
        rect = doc[0].search_for("서류를")[0]
    rep = reflow.reflow_text(str(src), str(dst), 1, rect, "증빙서류일체를")
    assert rep["status"] == "ok" and rep["wrapped_lines"] == 1

    with pymupdf.open(dst) as doc:
        spans = doc[0].get_texttrace()
        assert spans
        for sp in spans:
            assert sp["color"] == pytest.approx(navy, abs=0.01)
            assert sp["size"] == pytest.approx(11.5, abs=0.1)


def _make_synthetic_win_sans(dst: Path, chars: str) -> Path:
    """Create a minimal Windows-like 1000-em 'Malgun Gothic' TTF in ``dst`` from bundled FormSansKR."""
    bundled = Path(fonts.__file__).resolve().parent / "assets" / "fonts"
    sub = fonts.subset_font(str(bundled / "FormSansKR.ttf.xz"), chars + " ")
    with TTFont(io.BytesIO(sub.buffer)) as tt:
        cmap = tt.getBestCmap() or {}
        hmtx = tt["hmtx"].metrics
        for cp, gname in cmap.items():
            if 0xAC00 <= cp <= 0xD7AF:
                _, lsb = hmtx[gname]
                hmtx[gname] = (1000, lsb)
        for rec in tt["name"].names:
            if rec.nameID in (1, 4, 16):
                rec.string = "Malgun Gothic"
            elif rec.nameID == 6:
                rec.string = "MalgunGothic"
        tt.save(dst)
    return dst


def test_df_subset_prefix_does_not_fail_or_change_size(tmp_path, monkeypatch):
    """A DF-prefixed random subset tag must not trigger FreeType tricky-font failure or alter font size."""
    bundled = Path(fonts.__file__).resolve().parent / "assets" / "fonts"
    monkeypatch.setenv("PDF_PATCH_FONT_DIRS", str(bundled))
    fonts._index.cache_clear()

    fpath = str(bundled / "NanumGothic-Regular.ttf")
    lines = ["신청인은 본 서류를 기한 내에 제출할", "것을 서약합니다."]
    sub = fonts.subset_font(fpath, "".join(lines) + " ")
    src = tmp_path / "df_color.pdf"
    dst = tmp_path / "df_color_out.pdf"
    navy = (0.1, 0.25, 0.65)
    with pymupdf.open() as doc:
        pg = doc.new_page(width=420, height=240)
        pg.insert_font(fontname="KorF", fontbuffer=sub.buffer)
        for i, ln in enumerate(lines):
            pg.insert_text((50, 90 + i * 18), ln, fontname="KorF", fontsize=11.5, color=navy)
        doc.save(src)

    # Force uuid4() to produce bytes whose base-26 tag starts with "DF" (b"\x03\x05").
    monkeypatch.setattr(reflow, "uuid4", lambda: UUID(bytes=b"\x03\x05\x00\x00\x00\x00" + b"\x01" * 10))
    with pymupdf.open(src) as doc:
        rect = doc[0].search_for("서류를")[0]
    rep = reflow.reflow_text(str(src), str(dst), 1, rect, "증빙서류일체를")
    assert rep["status"] == "ok" and rep["wrapped_lines"] == 1
    assert rep["font"] == "NanumGothic-Regular.ttf" and rep["font_exact"] is True

    with pymupdf.open(dst) as doc:
        spans = doc[0].get_texttrace()
        assert spans
        for sp in spans:
            assert sp["color"] == pytest.approx(navy, abs=0.01)
            assert sp["size"] == pytest.approx(11.5, abs=0.05)


def _stream_tf_sizes(page: pymupdf.Page) -> list[float]:
    """Return every ``Tf`` font size emitted in ``page``'s content stream."""
    raw = page.read_contents().decode("latin1", "replace")
    return [float(m) for m in re.findall(r"/[^\s/\[\]()<>]+\s+([+-]?\d+(?:\.\d+)?)\s+Tf\b", raw)]


def test_coloured_paragraph_preserves_size_across_windows_like_font_sets(tmp_path, monkeypatch):
    """Line reflow and whole-paragraph rewrite keep original Tf and span size across Windows-like and fallback font sets."""
    bundled = Path(fonts.__file__).resolve().parent / "assets" / "fonts"
    lines = ["신청인은 본 서류를 기한 내에 제출할", "것을 서약합니다."]
    new_word = "증빙서류일체를"
    para_rewrite = "신청인은 관련 증빙서류 일체를 기한 내에 제출할 것을 엄숙히 서약합니다."
    all_chars = "".join([*lines, new_word, para_rewrite, " "])

    win_dir = tmp_path / "win_fonts"
    win_dir.mkdir()
    malgun = _make_synthetic_win_sans(win_dir / "malgun.ttf", all_chars)

    formsans_dir = tmp_path / "formsans_only"
    formsans_dir.mkdir()
    shutil.copy(bundled / "FormSansKR.ttf.xz", formsans_dir / "FormSansKR.ttf.xz")

    navy = (0.1, 0.25, 0.65)
    cases = [
        ("nanum_in_win_plus_bundled", str(bundled / "NanumGothic-Regular.ttf"), f"{bundled}{os.pathsep}{win_dir}"),
        ("nanum_in_win_first", str(bundled / "NanumGothic-Regular.ttf"), f"{win_dir}{os.pathsep}{bundled}"),
        ("nanum_with_malgun_only_1000em", str(bundled / "NanumGothic-Regular.ttf"), str(win_dir)),
        ("nanum_with_formsans_only_920em", str(bundled / "NanumGothic-Regular.ttf"), str(formsans_dir)),
        ("malgun_with_bundled_940em", str(malgun), str(bundled)),
    ]

    for label, src_font, font_dirs in cases:
        sub = fonts.subset_font(src_font, "".join(lines) + " ")
        src = tmp_path / f"{label}.pdf"
        dst = tmp_path / f"{label}_out.pdf"
        with pymupdf.open() as doc:
            pg = doc.new_page(width=420, height=240)
            pg.insert_font(fontname="KorF", fontbuffer=sub.buffer)
            for i, ln in enumerate(lines):
                pg.insert_text((50, 90 + i * 18), ln, fontname="KorF", fontsize=11.5, color=navy)
            doc.save(src)

        monkeypatch.setenv("PDF_PATCH_FONT_DIRS", font_dirs)
        fonts._index.cache_clear()

        with pymupdf.open(src) as doc:
            rect = doc[0].search_for("서류를")[0]
            block_rect = reflow.paragraph_targets(doc[0])[0]["rect"]

        # 1. Line reflow preserving color, Tf size, and span size.
        rep = reflow.reflow_text(str(src), str(dst), 1, rect, new_word)
        assert rep["status"] == "ok", f"{label}: {rep}"
        with pymupdf.open(dst) as doc:
            _assert_no_overlap(doc[0].get_text("words"))
            tfs = _stream_tf_sizes(doc[0])
            assert tfs and all(s == pytest.approx(11.5, abs=0.01) for s in tfs), f"{label}: Tf={tfs}"
            spans = doc[0].get_texttrace()
            assert spans
            for sp in spans:
                assert sp["color"] == pytest.approx(navy, abs=0.01), label
                assert sp["size"] == pytest.approx(11.5, abs=0.05), f"{label}: got {sp['size']}"

        # 2. Whole-paragraph rewrite preserving color, Tf size, and span size.
        with pymupdf.open(src) as doc:
            rep_p = reflow.edit_blocks_document(doc, 1, block_rect, para_rewrite, scope="paragraph")
            assert rep_p["status"] == "ok" and rep_p["font_scale"] == pytest.approx(1.0), f"{label}: {rep_p}"
            _assert_no_overlap(doc[0].get_text("words"))
            tfs_p = _stream_tf_sizes(doc[0])
            assert tfs_p and all(s == pytest.approx(11.5, abs=0.01) for s in tfs_p), f"{label} para: Tf={tfs_p}"
            spans_p = doc[0].get_texttrace()
            assert spans_p
            for sp in spans_p:
                assert sp["color"] == pytest.approx(navy, abs=0.01), label
                assert sp["size"] == pytest.approx(11.5, abs=0.05), f"{label} para: got {sp['size']}"


def _make_bold_type3_title_pdf(path: Path, *, scale_y: float = 0.88, fontsize: float = 16.0) -> Path:
    """Build a synthetic anonymous bold Type 3 Hangul title PDF (reproducing Hancom title acceptance item 1)."""
    bundled = Path(fonts.__file__).resolve().parent / "assets" / "fonts"
    face = ImageFont.truetype(str(bundled / "NanumGothic-Regular.ttf"), 128)
    alphabet = "위임장인서"
    with pymupdf.open() as doc:
        page = doc.new_page(width=220, height=110)
        procedures = []
        for code, ch in enumerate(alphabet, 1):
            mask, (x, y) = face.getmask2(ch, mode="L", anchor="ls", stroke_width=4, stroke_filled=True)
            w, h = mask.size
            scaled_h = max(1, int(round(h * scale_y)))
            scaled_y = int(round(y * scale_y))
            resized = mask.resize((w, scaled_h), Image.Resampling.BILINEAR)
            bitmap = np.asarray(resized).reshape(scaled_h, w) > 127
            bits = np.packbits(bitmap, axis=1).tobytes().hex()
            stream = (
                f"128 0 -8 -32 136 144 d1 q {w} 0 0 {scaled_h} {x} {-scaled_y - scaled_h} cm "
                f"BI /W {w} /H {scaled_h} /IM true /BPC 1 /D [1 0] /F /AHx ID {bits}> EI Q"
            )
            ref = overlay.new_stream_object(doc, "<<>>", stream.encode())
            procedures.append(f"/g{code} {ref} 0 R")
        mappings = " ".join(f"<{code:02x}><{ord(ch):04x}>" for code, ch in enumerate(alphabet, 1))
        cmap = overlay.new_stream_object(
            doc,
            "<<>>",
            (
                "begincmap 1 begincodespacerange <00> <ff> "
                f"endcodespacerange 5 beginbfchar {mappings} endbfchar endcmap"
            ).encode(),
        )
        font_xref = doc.get_new_xref()
        doc.update_object(
            font_xref,
            f"""<< /Type /Font /Subtype /Type3 /Name /T4
            /FontBBox [-8 -32 136 144] /FontMatrix [.0078125 0 0 .0078125 0 0]
            /Encoding << /Type /Encoding /Differences [1 /g1 /g2 /g3 /g4 /g5] >>
            /FirstChar 1 /LastChar 5 /Widths [128 128 128 128 128]
            /Resources << >> /ToUnicode {cmap} 0 R /CharProcs << {' '.join(procedures)} >> >>""",
        )
        doc.xref_set_key(page.xref, "Resources", f"<< /Font << /T4 {font_xref} 0 R >> >>")
        page.set_contents(
            overlay.new_stream_object(
                doc, "<<>>", f"BT /T4 {fontsize:g} Tf 40 60 Td [<01> -40 <02> -40 <03>] TJ ET".encode()
            )
        )
        doc.save(path)
    return path


def test_bold_type3_title_reflow_matches_glyph_ink_and_keeps_tf_size(tmp_path, monkeypatch):
    """Hancom-like Type 3 bold title edit fits ink height/weight via Tm+stroke while keeping Tf and span size constant."""
    from acceptance.pdf_oracle import compare_title

    bundled = Path(fonts.__file__).resolve().parent / "assets" / "fonts"
    src = _make_bold_type3_title_pdf(tmp_path / "t3_title.pdf", scale_y=0.88, fontsize=16.0)
    win_dir = tmp_path / "win_title"
    win_dir.mkdir()
    _make_synthetic_win_sans(win_dir / "malgun.ttf", "위임장확인서신 ")

    # Test bundled-only, default host, and Malgun-only font directories.
    font_modes: list[tuple[str, str | None]] = [
        ("bundled", str(bundled)),
        ("default", None),
        ("malgun_only", str(win_dir)),
    ]
    for mode_label, font_dirs in font_modes:
        if font_dirs is None:
            monkeypatch.delenv("PDF_PATCH_FONT_DIRS", raising=False)
        else:
            monkeypatch.setenv("PDF_PATCH_FONT_DIRS", font_dirs)
        fonts._index.cache_clear()

        dst = tmp_path / f"t3_title_{mode_label}.pdf"
        with pymupdf.open(src) as doc:
            rect = doc[0].search_for("위임장")[0]

        rep = reflow.reflow_text(str(src), str(dst), 1, rect, "확인서")
        assert rep["status"] == "ok", f"{mode_label}: {rep}"
        assert set(rep["resources"]) == {"T4", "PatchFont1"}, f"{mode_label}: {rep}"
        assert dst.read_bytes().startswith(src.read_bytes())

        with pymupdf.open(src) as doc_a, pymupdf.open(dst) as doc_b:
            pa, pb = doc_a[0], doc_b[0]
            # Exact acceptance item 1 oracle: face class, stem width (0.85..1.15),
            # ink height (0.95..1.05), baseline (±0.5 pt), zero width overflow.
            metrics, failures = compare_title(pa, pb, rect, "위임장", "확인서")
            assert not failures, f"{mode_label}: {failures} ({metrics['after']})"
            assert 0.95 <= metrics["after"]["glyphs"][0]["height_ratio"] <= 1.05

            # Tf size in the content stream AND trace span size remain exactly 16.0 pt.
            tfs = _stream_tf_sizes(pb)
            assert tfs and all(s == pytest.approx(16.0, abs=0.01) for s in tfs), f"{mode_label}: Tf={tfs}"
            spans = pb.get_texttrace()
            for sp in spans:
                assert sp["size"] == pytest.approx(16.0, abs=0.05), f"{mode_label}: span size={sp['size']}"

            # Vertical scale fit is carried in Tm (not Tf): verify a non-unit vertical Tm exists for '확'.
            raw = pb.read_contents().decode("latin1", "replace")
            tm_dy = [
                float(m.group(1))
                for m in re.finditer(r"\b1\s+0\s+0\s+([0-9.]+)\s+[0-9.-]+\s+[0-9.-]+\s+Tm\b", raw)
            ]
            assert any(0.65 <= dy < 0.98 for dy in tm_dy), f"{mode_label}: expected vertical fit in Tm, got {tm_dy}"

            # Bundled and Malgun-only regular faces must apply stroke weight emulation (type 1 paint).
            if mode_label in ("bundled", "malgun_only"):
                patch_types = {sp["type"] for sp in spans if sp["font"] != "T4"}
                assert patch_types == {0, 1}, f"{mode_label}: expected fill+stroke, got {patch_types}"

        # Re-editing the edited title keeps Tf/size consistent and passes compare_title.
        dst2 = tmp_path / f"t3_title_{mode_label}_2nd.pdf"
        with pymupdf.open(dst) as doc:
            rect2 = pymupdf.Rect(next(w[:4] for w in doc[0].get_text("words") if w[4] == "확인서"))
        rep2 = reflow.reflow_text(str(dst), str(dst2), 1, rect2, "신인서")
        assert rep2["status"] == "ok", f"{mode_label} 2nd: {rep2}"
        with pymupdf.open(src) as doc_a, pymupdf.open(dst2) as doc_b:
            _, failures2 = compare_title(doc_a[0], doc_b[0], rect, "위임장", "신인서")
            assert not failures2, f"{mode_label} 2nd: {failures2}"
            for sp in doc_b[0].get_texttrace():
                assert sp["size"] == pytest.approx(16.0, abs=0.05), f"{mode_label} 2nd: size={sp['size']}"


def test_whole_page_nbsp_font_oracle_and_fit_clamping(tmp_path):
    """Whole-page multi-block edit without ASCII space keeps block font/size/leading; fit clamps stay bounded."""
    # 1. Verify _fit_face and _fit_syllable clamp scales to [0.65, 1.5], stroke to [0.0, 0.16], and keep sx=1.0.
    tiny = fonts.Ink(top=-0.20, bottom=0.0, vertical=0.05, horizontal=0.05, advance=0.50, gap_y=0.05)
    huge = fonts.Ink(top=-0.95, bottom=0.05, vertical=0.45, horizontal=0.45, advance=1.20, gap_y=0.20)
    fit_up, _ = reflow._fit_face({"가": huge}, {"가": tiny})
    fit_dn, _ = reflow._fit_face({"가": tiny}, {"가": huge})
    assert fit_up.x == pytest.approx(1.0) and fit_up.y == pytest.approx(1.5) and fit_up.stroke == pytest.approx(0.16)
    assert fit_dn.x == pytest.approx(1.0) and fit_dn.y == pytest.approx(0.65) and fit_dn.stroke == pytest.approx(0.0)
    syl_up = reflow._fit_syllable(fit_up, [huge], tiny, 1000)
    syl_dn = reflow._fit_syllable(fit_dn, [tiny], huge, 1000)
    assert syl_up.x == pytest.approx(1.0) and 0.65 <= syl_up.y <= 1.5 and 0.0 <= syl_up.stroke <= 0.16
    assert syl_dn.x == pytest.approx(1.0) and 0.65 <= syl_dn.y <= 1.5 and 0.0 <= syl_dn.stroke <= 0.16

    # 2. Reproduce acceptance item 13: multi-block Korean document whose embedded font has NBSP (\xa0)
    #    but lacks ASCII space (' '), forcing Helvetica space emission during whole-page rewrite.
    bundled = Path(fonts.__file__).resolve().parent / "assets" / "fonts"
    fpath = str(bundled / "NanumMyeongjo-Regular.ttf")
    blocks_src = [
        "2026년도\xa0정보화\xa0사업\xa0안내",
        "1.\xa0추진\xa0배경:\xa0행정\xa0문서의\xa0디지털\xa0전환을\xa0위해\xa0시스템을\xa0개편합니다.",
        "2.\xa0사업\xa0기간:\xa02026년\xa04월\xa01일부터\xa02026년\xa012월\xa031일까지입니다.",
        "3.\xa0담당\xa0부서:\xa0정보화담당관실\xa0담당자\xa0홍길동\xa0주무관.",
        "4.\xa0문의\xa0사항은\xa0위\xa0담당\xa0부서로\xa0연락하여\xa0주시기\xa0바랍니다.",
    ]
    extra_text = "신청인은 새 안내 자료에서 접수 일정과 변경 내용을 확인할 수 있습니다. 김민수 문의하실 때에는 접수 번호를 함께 알려 주시기 바랍니다."
    # Subset WITHOUT ASCII space (' ') to force the Helvetica space path (just like 4-plain-document.pdf).
    from fontTools import subset as ft_subset

    chars_no_ascii_space = "".join(sorted({c for c in "".join(blocks_src) + extra_text if c != " "}))
    with TTFont(fpath, fontNumber=0, recalcTimestamp=False) as tt:
        opts = ft_subset.Options()
        opts.hinting = False
        sub = ft_subset.Subsetter(opts)
        sub.populate(unicodes=[ord(c) for c in chars_no_ascii_space])
        sub.subset(tt)
        buf = io.BytesIO()
        tt.save(buf)
    font_bytes = buf.getvalue()

    src = tmp_path / "plain_nbsp.pdf"
    with pymupdf.open() as doc:
        pg = doc.new_page(width=595, height=400)
        pg.insert_font(fontname="NM", fontbuffer=font_bytes)
        pg.insert_text((72, 80), blocks_src[0], fontname="NM", fontsize=16.0)
        y = 125.0
        for btxt in blocks_src[1:]:
            pg.insert_text((72, y), btxt, fontname="NM", fontsize=11.0)
            y += 28.0
        doc.save(src)

    with pymupdf.open(src) as doc:
        pg = doc[0]
        targets = reflow.paragraph_targets(pg)
        assert len(targets) == 5
        initial = "\n\n".join(t["text"] for t in targets)
        edited = (
            initial
            .replace("개편합니다.", "개편합니다. 신청인은 새 안내 자료에서 접수 일정과 변경 내용을 확인할 수 있습니다.")
            .replace("홍길동", "김민수")
            .replace("주무관.", "주무관. 문의하실 때에는 접수 번호를 함께 알려 주시기 바랍니다.")
        )
        region = pymupdf.Rect(targets[1]["rect"]) | pymupdf.Rect(targets[-1]["rect"])
        rep = reflow.edit_blocks_document(doc, 1, region, edited, scope="page")
        assert rep["status"] == "ok" and rep["font_scale"] == pytest.approx(1.0)

        # Verify layout_oracle-equivalent block invariants: every word belongs solely to
        # NanumMyeongjo (no Helvetica space encroaching on word boxes) and keeps 11 pt vertical height.
        raw = pg.get_text("dict", flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES)
        span_map = {
            (b["number"], li): line["spans"]
            for b in raw["blocks"]
            if b["type"] == 0
            for li, line in enumerate(b["lines"])
        }
        words = pg.get_text("words")
        _assert_no_overlap(words)
        body_words = [w for w in words if w[1] > 100.0]
        assert body_words
        for w in body_words:
            wr = pymupdf.Rect(w[:4])
            hits = [s for s in span_map[w[5], w[6]] if (pymupdf.Rect(s["bbox"]) & wr).width > 0.01]
            assert hits
            for s in hits:
                clean_font = re.sub(r"^[A-Z]{6}\+|[- ]?Regular$", "", s["font"])
                assert clean_font == "NanumMyeongjo", f"word {w[4]!r} hit wrong font {s['font']!r}"
                assert abs(pymupdf.Rect(s["bbox"]).height - 11.0) <= 0.5
        tfs = [s for s in _stream_tf_sizes(pg) if s < 14.0]
        assert tfs and all(s == pytest.approx(11.0, abs=0.01) for s in tfs)


def test_rotated_substitute_glyph_vertical_tm_matches_mupdf_and_pdfium(tmp_path, monkeypatch):
    """Vertical Tm fit on a 90-degree rotated page preserves Tf, trace size, and renders cleanly in MuPDF + PDFium."""
    pdfium = pytest.importorskip("pypdfium2")
    bundled = Path(fonts.__file__).resolve().parent / "assets" / "fonts"
    win_dir = tmp_path / "rot_win"
    win_dir.mkdir()
    _make_synthetic_win_sans(win_dir / "malgun.ttf", "신청인은 본 서류를 제출할 증빙서류일체를 ")

    sub = fonts.subset_font(str(bundled / "NanumGothic-Regular.ttf"), "신청인은 본 서류를 제출할 ")
    src = tmp_path / "rot90_fit.pdf"
    dst = tmp_path / "rot90_fit_out.pdf"
    with pymupdf.open() as doc:
        pg = doc.new_page(width=320, height=420)
        pg.set_rotation(90)
        origin = pymupdf.Point(50.0, 100.0) * pg.derotation_matrix
        overlay.write_upright_text(pg, origin, "신청인은 본 서류를 제출할", sub, 12.0)
        doc.save(src)

    monkeypatch.setenv("PDF_PATCH_FONT_DIRS", str(win_dir))
    fonts._index.cache_clear()

    with pymupdf.open(src) as doc:
        rect = doc[0].search_for("서류를")[0]
    rep = reflow.reflow_text(str(src), str(dst), 1, rect, "증빙서류일체를")
    assert rep["status"] == "ok" and dst.read_bytes().startswith(src.read_bytes())

    with pymupdf.open(dst) as doc:
        pg = doc[0]
        assert pg.rotation == 90
        tfs = _stream_tf_sizes(pg)
        assert tfs and all(s == pytest.approx(12.0, abs=0.01) for s in tfs)
        for sp in pg.get_texttrace():
            assert sp["size"] == pytest.approx(12.0, abs=0.05)
        tp = pg.get_textpage(matrix=pg.rotation_matrix, clip=pg.rect)
        words = tp.extractWORDS()
        _assert_no_overlap(words)
        assert [w[4] for w in words] == ["신청인은", "본", "증빙서류일체를", "제출할"]
        assert (np.frombuffer(pg.get_pixmap(matrix=pymupdf.Matrix(2, 2), colorspace=pymupdf.csGRAY).samples, np.uint8) < 180).any()

    with pdfium.PdfDocument(dst) as pdoc:
        txt = pdoc[0].get_textpage().get_text_bounded()
        assert "증빙서류일체를" in txt and "제출할" in txt
        rendered = np.asarray(pdoc[0].render(scale=2).to_pil().convert("L"))
        assert (rendered < 180).any()
