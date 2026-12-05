"""Pure synthetic unit tests for tools/acceptance/scan_oracle.py and G3/G4/G5/G7.

Never reads out/, corpus/raw, or any gitignored path.
"""

from __future__ import annotations

import ast
import io
from pathlib import Path
from unittest import mock

import numpy as np
import pymupdf as pdf
from PIL import Image, ImageDraw, ImageFont

from pdf_patch import fonts

import fidelity
import scan_oracle
from pdf_oracle import raster

FORBIDDEN_PRODUCT_IMPORTS = {
    "pdf_patch.clone_edit",
    "pdf_patch.scanstyle",
    "pdf_patch.session",
    "pdf_patch.reflow",
    "pdf_patch.ui",
    "pdf_patch.scan_column",
    "pdf_patch.scan_ownership",
    "pdf_patch.scan_strike",
}


def _sans_font(size: int) -> ImageFont.FreeTypeFont:
    path = fonts.nanum_fallback("sans")
    assert path, "NanumGothic fallback font must exist in assets"
    return ImageFont.truetype(path, size)


def _image_pdf(arr: np.ndarray, *, width_pt: float = 400.0, height_pt: float = 200.0,
               bilevel: bool = False, hidden_words: list[tuple[str, float, float, float]] | None = None) -> bytes:
    """Wrap a synthetic raster array into a single-image PDF with optional invisible text."""
    mode = "1" if bilevel else "RGB"
    img = Image.fromarray((arr[:, :, 0] > 127) if (bilevel and arr.ndim == 3) else arr)
    if bilevel:
        img = img.convert("1")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    with pdf.open() as doc:
        pg = doc.new_page(width=width_pt, height=height_pt)
        pg.insert_image(pg.rect, stream=buf.getvalue())
        if hidden_words:
            for text, x, y, size in hidden_words:
                pg.insert_text(pdf.Point(x, y), text, fontsize=size, render_mode=3)
        return doc.tobytes()


def _draw_text_canvas(
    width_px: int,
    height_px: int,
    items: list[tuple[str, int, int, int, tuple[int, int, int]]],
    *,
    bg: tuple[int, int, int] = (255, 255, 255),
    bilevel: bool = False,
) -> np.ndarray:
    im = Image.new("RGB", (width_px, height_px), bg)
    draw = ImageDraw.Draw(im)
    for text, x, y, size, color in items:
        draw.text((x, y), text, fill=color, font=_sans_font(size))
    arr = np.asarray(im)
    if bilevel:
        gray = np.where(arr.mean(axis=2) < 180, 0, 255).astype(np.uint8)
        return np.repeat(gray[:, :, None], 3, axis=2)
    return arr


# ---------------------------------------------------------------------------
# Architectural rule: oracle independence from product editing code
# ---------------------------------------------------------------------------


def test_scan_oracle_imports_no_product_editing_modules():
    src = (Path(__file__).parent / "scan_oracle.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            imported.add(mod)
            for alias in node.names:
                imported.add(f"{mod}.{alias.name}" if mod else alias.name)
    bad = {m for m in imported if any(m == f or m.startswith(f + ".") for f in FORBIDDEN_PRODUCT_IMPORTS)}
    assert not bad, f"scan_oracle.py imported forbidden product modules: {sorted(bad)}"


def test_live_sweep_has_no_scan_layout_product_replay():
    src = (Path(__file__).parent / "live_sweep.mjs").read_text(encoding="utf-8")
    for forbidden in ("scan_layout", "source_word_edit", "plan_scan_line_shift", "ui._region_words", "ui._word_targets", "ui._hidden_run"):
        assert forbidden not in src, f"live_sweep.mjs still references forbidden product helper {forbidden!r}"


# ---------------------------------------------------------------------------
# G5: Source-derived exterior invariants & selection registration
# ---------------------------------------------------------------------------


def test_g5_clean_bilevel_horizontal_shift_passes():
    # Two words on one line; edit word 1 ("group" -> "Xroupgroup") and shift word 2 ("formed") intact right by +70px.
    W, H = 800, 300
    w_pt, h_pt = 400.0, 150.0  # 2 px/pt = 144 dpi
    src_arr = _draw_text_canvas(W, H, [("group", 80, 100, 36, (0, 0, 0)), ("formed", 260, 100, 36, (0, 0, 0))], bilevel=True)
    # Build dst by cleanly clearing word 1, drawing replacement, and copying word 2 bit-for-bit shifted +110px.
    dst_arr = src_arr.copy()
    # Find tight bboxes of word 1 and word 2
    ink = src_arr[:, :, 0] < 128
    w1_ys, w1_xs = np.nonzero(ink[:, :220])
    w2_ys, w2_xs = np.nonzero(ink[:, 230:])
    w2_x0, w2_x1 = 230 + int(w2_xs.min()), 230 + int(w2_xs.max()) + 1
    w2_y0, w2_y1 = int(w2_ys.min()), int(w2_ys.max()) + 1
    sel_unrot = pdf.Rect(int(w1_xs.min()) / 2.0, int(w1_ys.min()) / 2.0, (int(w1_xs.max()) + 1) / 2.0, (int(w1_ys.max()) + 1) / 2.0)

    # Clear word 1 and word 2, paste word 2 shifted +110px, paint replacement in word 1 + vacated gap
    dst_arr[int(w1_ys.min()):int(w1_ys.max()) + 1, int(w1_xs.min()):int(w1_xs.max()) + 1] = 255
    patch_w2 = src_arr[w2_y0:w2_y1, w2_x0:w2_x1].copy()
    dst_arr[w2_y0:w2_y1, w2_x0:w2_x1] = 255
    dst_arr[w2_y0:w2_y1, w2_x0 + 110:w2_x1 + 110] = patch_w2
    rep = _draw_text_canvas(W, H, [("Xroupgroup", 80, 100, 36, (0, 0, 0))], bilevel=True)
    rep_ink = rep[:, :, 0] < 128
    ry, rx = np.nonzero(rep_ink)
    dst_arr[rep_ink] = 0
    out_word = (int(rx.min()) / 2.0, int(ry.min()) / 2.0, (int(rx.max()) + 1) / 2.0, (int(ry.max()) + 1) / 2.0, "Xroupgroup", 0, 0, 0)

    b_src = _image_pdf(src_arr, width_pt=w_pt, height_pt=h_pt, bilevel=True)
    b_dst = _image_pdf(dst_arr, width_pt=w_pt, height_pt=h_pt, bilevel=True)
    with pdf.open(stream=b_src, filetype="pdf") as da, pdf.open(stream=b_dst, filetype="pdf") as db:
        pa, pb = da[0], db[0]
        allowed, stats, errs = scan_oracle.verify_scan_exterior(
            pa, pb, sel_unrot, [out_word],
            action="long", vertical=False,
            before_rgb=raster(pa), after_rgb=raster(pb),
        )
    assert errs == [], f"clean bilevel shift should pass, got: {errs}"
    assert len(stats["moved_segments"]) == 1
    assert stats["moved_segments"][0]["dx_px"] == 110
    assert stats["moved_segments"][0]["dy_px"] == 0
    assert not allowed.is_empty


def test_g5_clipped_moved_word_fails_like_formed_to_tormed():
    # Synthetic regression for 248/251: shift "formed" intact EXCEPT shave the top 6px of "f" ("tormed").
    W, H = 800, 300
    w_pt, h_pt = 400.0, 150.0
    src_arr = _draw_text_canvas(W, H, [("group", 80, 100, 36, (0, 0, 0)), ("formed", 260, 100, 36, (0, 0, 0))], bilevel=True)
    dst_arr = src_arr.copy()
    ink = src_arr[:, :, 0] < 128
    w1_ys, w1_xs = np.nonzero(ink[:, :220])
    w2_ys, w2_xs = np.nonzero(ink[:, 230:])
    w2_x0, w2_x1 = 230 + int(w2_xs.min()), 230 + int(w2_xs.max()) + 1
    w2_y0, w2_y1 = int(w2_ys.min()), int(w2_ys.max()) + 1
    sel_unrot = pdf.Rect(int(w1_xs.min()) / 2.0, int(w1_ys.min()) / 2.0, (int(w1_xs.max()) + 1) / 2.0, (int(w1_ys.max()) + 1) / 2.0)

    dst_arr[int(w1_ys.min()):int(w1_ys.max()) + 1, int(w1_xs.min()):int(w1_xs.max()) + 1] = 255
    patch_w2 = src_arr[w2_y0:w2_y1, w2_x0:w2_x1].copy()
    patch_w2[:6, :20] = 255  # Chop the hook off 'f' -> 'tormed'
    dst_arr[w2_y0:w2_y1, w2_x0:w2_x1] = 255
    dst_arr[w2_y0:w2_y1, w2_x0 + 110:w2_x1 + 110] = patch_w2
    rep = _draw_text_canvas(W, H, [("Xroupgroup", 80, 100, 36, (0, 0, 0))], bilevel=True)
    rep_ink = rep[:, :, 0] < 128
    ry, rx = np.nonzero(rep_ink)
    dst_arr[rep_ink] = 0
    out_word = (int(rx.min()) / 2.0, int(ry.min()) / 2.0, (int(rx.max()) + 1) / 2.0, (int(ry.max()) + 1) / 2.0, "Xroupgroup", 0, 0, 0)

    b_src = _image_pdf(src_arr, width_pt=w_pt, height_pt=h_pt, bilevel=True)
    b_dst = _image_pdf(dst_arr, width_pt=w_pt, height_pt=h_pt, bilevel=True)
    with pdf.open(stream=b_src, filetype="pdf") as da, pdf.open(stream=b_dst, filetype="pdf") as db:
        pa, pb = da[0], db[0]
        _, _, errs = scan_oracle.verify_scan_exterior(
            pa, pb, sel_unrot, [out_word],
            action="long", vertical=False,
            before_rgb=raster(pa), after_rgb=raster(pb),
        )
    assert any("moved bilevel ink altered" in e for e in errs), f"expected clipped moved ink failure, got: {errs}"


def test_g5_intra_word_cut_fails_like_se_cret():
    # Synthetic regression for 286 ("SECRET" with selection covering only "CRET").
    arr = _draw_text_canvas(500, 160, [("SECRET", 100, 50, 48, (0, 0, 0))], bilevel=True)
    ink = arr[:, :, 0] < 128
    cols = np.flatnonzero(ink.any(axis=0))
    rows = np.flatnonzero(ink.any(axis=1))
    # Find gap between 'E' and 'C' (after the 2nd letter)
    runs = np.flatnonzero(np.diff(np.pad(ink.any(axis=0), 1))).reshape(-1, 2)
    assert len(runs) >= 4
    sel_x0 = int(runs[2][0]) - 1
    sel_local = (sel_x0, int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1)
    errs = scan_oracle.check_selection_registration(arr, sel_local, vertical=False, px_per_pt=2.0, is_bilevel=True)
    assert any("cuts inside a printed word" in e for e in errs), f"expected intra-word cut error, got: {errs}"


def test_g5_straddling_strike_and_erased_neighbor_fail():
    # Synthetic regression for 284/287: strike line straddling selection edge + erased neighbor "Top".
    arr = _draw_text_canvas(600, 180, [("Top", 80, 60, 40, (0, 0, 0)), ("Secret", 190, 60, 40, (0, 0, 0))], bilevel=True)
    # Draw continuous strike bar crossing across both "Top" and "Secret"
    arr[78:83, 70:360] = 0
    ink = arr[:, :, 0] < 128
    sel_local = (188, 55, 345, 110)
    errs = scan_oracle.check_selection_registration(arr, sel_local, vertical=False, px_per_pt=2.0, is_bilevel=True)
    assert any("straddles a source ink component" in e for e in errs), f"expected straddle error, got: {errs}"


def test_g5_non_line_ink_erasure_and_color_shift_fail():
    # Non-line horizontal rule clipped by 12px must fail.
    W, H = 600, 240
    w_pt, h_pt = 300.0, 120.0
    src_arr = _draw_text_canvas(W, H, [("under", 100, 90, 36, (0, 0, 0))], bilevel=True)
    src_arr[60:64, 40:560] = 0  # Horizontal rule above line
    dst_arr = src_arr.copy()
    ink = src_arr[80:, :, 0] < 128
    wy, wx = np.nonzero(ink)
    sel_unrot = pdf.Rect(int(wx.min()) / 2.0, (80 + int(wy.min())) / 2.0, (int(wx.max()) + 1) / 2.0, (80 + int(wy.max()) + 1) / 2.0)
    dst_arr[80 + int(wy.min()):80 + int(wy.max()) + 1, int(wx.min()):int(wx.max()) + 1] = 255
    rep = _draw_text_canvas(W, H, [("Xnder", 100, 90, 36, (0, 0, 0))], bilevel=True)
    dst_arr[rep[:, :, 0] < 128] = 0
    # Damage 12 pixels of the horizontal rule above the line
    dst_arr[60:64, 120:123] = 255
    out_word = (sel_unrot.x0, sel_unrot.y0, sel_unrot.x1, sel_unrot.y1, "Xnder", 0, 0, 0)
    b_src = _image_pdf(src_arr, width_pt=w_pt, height_pt=h_pt, bilevel=True)
    b_dst = _image_pdf(dst_arr, width_pt=w_pt, height_pt=h_pt, bilevel=True)
    with pdf.open(stream=b_src, filetype="pdf") as da, pdf.open(stream=b_dst, filetype="pdf") as db:
        pa, pb = da[0], db[0]
        _, _, errs = scan_oracle.verify_scan_exterior(
            pa, pb, sel_unrot, [out_word],
            action="single", vertical=False,
            before_rgb=raster(pa), after_rgb=raster(pb),
        )
    assert any("source ink outside the edited line changed" in e for e in errs), f"expected non-line error, got: {errs}"


# ---------------------------------------------------------------------------
# G4: Height-class calibration (group -> Xroupgroup)
# ---------------------------------------------------------------------------


def test_g4_height_class_kind_and_calibration():
    assert fidelity._kind("group") == "descenders"
    assert fidelity._kind("Xroupgroup") == "cap_descenders"
    assert fidelity._kind("range") == "descenders"
    assert fidelity._kind("Xange") == "cap_descenders"
    assert fidelity._kind("under") == "cap"
    assert fidelity._kind("가나다") == "hangul"
    assert fidelity._kind("公共") == "hangul"

    # Build a synthetic scan with "group" at 24pt in NanumGothic.
    # A properly sized "Xroupgroup" at the SAME 24pt em size must PASS height,
    # whereas an undersized "Xroupgroup" shrunk to match "group"'s pixel height must FAIL!
    W, H = 700, 200
    w_pt, h_pt = 350.0, 100.0
    src_arr = _draw_text_canvas(W, H, [("group", 40, 60, 48, (20, 20, 20))])
    s_ink = src_arr.mean(axis=2) < 200
    sy, sx = np.nonzero(s_ink)
    src_box = pdf.Rect(int(sx.min()) / 2.0, int(sy.min()) / 2.0, (int(sx.max()) + 1) / 2.0, (int(sy.max()) + 1) / 2.0)

    # Good output: same font size (48px), naturally ~1.26x taller because 'X' adds cap height.
    good_arr = _draw_text_canvas(W, H, [("Xroupgroup", 40, 60, 48, (20, 20, 20))])
    gy, gx = np.nonzero(good_arr.mean(axis=2) < 200)
    good_word = (int(gx.min()) / 2.0, int(gy.min()) / 2.0, (int(gx.max()) + 1) / 2.0, (int(gy.max()) + 1) / 2.0, "Xroupgroup", 0, 0, 0)

    # Bad output: shrunk font size (38px) so pixel height matches "group" (missing cap proportion!).
    bad_arr = _draw_text_canvas(W, H, [("Xroupgroup", 40, 70, 38, (20, 20, 20))])
    by, bx = np.nonzero(bad_arr.mean(axis=2) < 200)
    bad_word = (int(bx.min()) / 2.0, int(by.min()) / 2.0, (int(bx.max()) + 1) / 2.0, (int(by.max()) + 1) / 2.0, "Xroupgroup", 0, 0, 0)

    b_src = _image_pdf(src_arr, width_pt=w_pt, height_pt=h_pt)
    b_good = _image_pdf(good_arr, width_pt=w_pt, height_pt=h_pt)
    b_bad = _image_pdf(bad_arr, width_pt=w_pt, height_pt=h_pt)
    with pdf.open(stream=b_src, filetype="pdf") as da, pdf.open(stream=b_good, filetype="pdf") as dg, pdf.open(stream=b_bad, filetype="pdf") as db:
        st_good, err_good = fidelity.compare_fidelity(da[0], dg[0], src_box, [good_word], scan=True, original_text="group")
        st_bad, err_bad = fidelity.compare_fidelity(da[0], db[0], src_box, [bad_word], scan=True, original_text="group")
    assert "fidelity: ink height" not in err_good, f"same-em cap+descender replacement must pass height: {st_good} {err_good}"
    assert "fidelity: ink height" in err_bad, f"undersized replacement lacking cap height must fail: {st_bad} {err_bad}"


# ---------------------------------------------------------------------------
# G3: Vertical column detection & per-glyph cell metrics
# ---------------------------------------------------------------------------


def _draw_vertical_column(chars: str, *, size: int = 36, pitch: int = 44, x: int = 60, y0: int = 30,
                          width_px: int = 200, height_px: int = 560) -> np.ndarray:
    items = [(ch, x, y0 + i * pitch, size, (0, 0, 0)) for i, ch in enumerate(chars)]
    return _draw_text_canvas(width_px, height_px, items, bilevel=True)


def test_g3_vertical_column_detection_and_longer_column_metrics():
    # 5-syllable source vertical column -> 10-syllable longer column at SAME cell size must PASS;
    # 10-syllable squashed column packed into the 5-syllable slot must FAIL ink height!
    src_arr = _draw_vertical_column("있었읍니다", size=36, pitch=44, y0=40, width_px=200, height_px=600)
    s_ink = src_arr[:, :, 0] < 128
    vcol = scan_oracle.detect_vertical_column(s_ink)
    assert vcol is not None
    assert len(vcol["cells"]) == 5

    sy, sx = np.nonzero(s_ink)
    src_box = pdf.Rect(int(sx.min()) / 2.0, int(sy.min()) / 2.0, (int(sx.max()) + 1) / 2.0, (int(sy.max()) + 1) / 2.0)

    # Good longer column: 10 syllables at the SAME size=36, twice the column length!
    good_arr = _draw_vertical_column("가었읍니다있었읍니다", size=36, pitch=44, y0=40, width_px=200, height_px=600)
    gy, gx = np.nonzero(good_arr[:, :, 0] < 128)
    good_word = (int(gx.min()) / 2.0, int(gy.min()) / 2.0, (int(gx.max()) + 1) / 2.0, (int(gy.max()) + 1) / 2.0, "가었읍니다있었읍니다", 0, 0, 0)

    # Bad squashed column: 10 syllables squashed to size=22 inside the 5-syllable slot!
    bad_arr = _draw_vertical_column("가었읍니다있었읍니다", size=22, pitch=23, y0=40, width_px=200, height_px=600)
    by, bx = np.nonzero(bad_arr[:, :, 0] < 128)
    bad_word = (int(bx.min()) / 2.0, int(by.min()) / 2.0, (int(bx.max()) + 1) / 2.0, (int(by.max()) + 1) / 2.0, "가었읍니다있었읍니다", 0, 0, 0)

    b_src = _image_pdf(src_arr, width_pt=100.0, height_pt=300.0, bilevel=True)
    b_good = _image_pdf(good_arr, width_pt=100.0, height_pt=300.0, bilevel=True)
    b_bad = _image_pdf(bad_arr, width_pt=100.0, height_pt=300.0, bilevel=True)
    with pdf.open(stream=b_src, filetype="pdf") as da, pdf.open(stream=b_good, filetype="pdf") as dg, pdf.open(stream=b_bad, filetype="pdf") as db:
        st_good, err_good = fidelity.compare_fidelity(da[0], dg[0], src_box, [good_word], scan=True, original_text="있었읍니다")
        st_bad, err_bad = fidelity.compare_fidelity(da[0], db[0], src_box, [bad_word], scan=True, original_text="있었읍니다")

    assert "vertical_column" in st_good
    assert "fidelity: ink height" not in err_good, f"correct longer vertical column must pass height: {st_good} {err_good}"
    assert "fidelity: baseline" not in err_good, f"centered longer vertical column must pass baseline: {st_good} {err_good}"
    assert "fidelity: ink height" in err_bad, f"squashed vertical column must fail height: {st_bad} {err_bad}"


def test_g3_single_tall_letter_is_not_a_vertical_column():
    arr = _draw_text_canvas(120, 160, [("V", 35, 30, 80, (0, 0, 0))], bilevel=True)
    ink = arr[:, :, 0] < 128
    assert scan_oracle.detect_vertical_column(ink) is None


# ---------------------------------------------------------------------------
# G7 + 79: Single-band pixel check & independent OCR target corroboration
# ---------------------------------------------------------------------------


def test_g7_single_ink_band_rejects_multiline_and_multicolumn_boxes():
    # Single horizontal text row -> accepted.
    single_row = np.zeros((40, 120), dtype=bool)
    single_row[10:28, 10:110] = True
    assert scan_oracle.has_single_ink_band_mask(single_row) is True

    # Five printed lines stacked inside one tall garbage box (like kr-ia-04 ".,") -> rejected!
    five_lines = np.zeros((140, 80), dtype=bool)
    for y in (8, 34, 60, 86, 112):
        five_lines[y:y + 14, 6:74] = True
    assert scan_oracle.has_single_ink_band_mask(five_lines) is False

    # Single vertical column of 4 square glyphs -> accepted!
    vcol = np.zeros((160, 40), dtype=bool)
    for y in (8, 46, 84, 122):
        vcol[y:y + 28, 8:32] = True
    assert scan_oracle.has_single_ink_band_mask(vcol) is True

    # Two side-by-side vertical columns in one box -> rejected!
    two_cols = np.zeros((160, 90), dtype=bool)
    for y in (8, 46, 84, 122):
        two_cols[y:y + 28, 6:34] = True
        two_cols[y:y + 28, 54:82] = True
    assert scan_oracle.has_single_ink_band_mask(two_cols) is False


def test_g7_corroborate_scan_target_checks_pixels_and_second_reader():
    arr = _draw_text_canvas(400, 200, [("HELLO", 60, 70, 40, (0, 0, 0))], bilevel=True)
    ink = arr[:, :, 0] < 128
    ys, xs = np.nonzero(ink)
    box_disp = pdf.Rect(int(xs.min()) / 2.0, int(ys.min()) / 2.0, (int(xs.max()) + 1) / 2.0, (int(ys.max()) + 1) / 2.0)
    raw = _image_pdf(arr, width_pt=200.0, height_pt=100.0, bilevel=True)
    with pdf.open(stream=raw, filetype="pdf") as doc:
        pg = doc[0]
        # Matching crop OCR confirms target.
        with mock.patch.object(scan_oracle, "crop_ocr_words", return_value=[(box_disp, "HELLO")]):
            assert scan_oracle.corroborate_scan_target(pg, box_disp, "HELLO") is True
        # Disagreed crop OCR (like "11" misread over "二、") rejects target!
        with mock.patch.object(scan_oracle, "crop_ocr_words", return_value=[(box_disp, "二、")]):
            assert scan_oracle.corroborate_scan_target(pg, box_disp, "11") is False
        # Truncated box covering only right half (like "CRET" of "SECRET") rejected when OCR reads full word!
        half_box = pdf.Rect(box_disp.x0 + 0.45 * box_disp.width, box_disp.y0, box_disp.x1, box_disp.y1)
        with mock.patch.object(scan_oracle, "crop_ocr_words", return_value=[(box_disp, "HELLO")]):
            assert scan_oracle.corroborate_scan_target(pg, half_box, "LLO") is False
