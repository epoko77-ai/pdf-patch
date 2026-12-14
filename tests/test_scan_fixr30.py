"""Synthetic regression tests for Task FIXR30 (scan single & long word edits)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pymupdf
import pytest
from PIL import Image, ImageDraw

from pdf_patch import clone_edit, fonts, geometry, overlay

ROOT = Path(__file__).resolve().parents[1]
BUNDLED_FONT_DIR = str(ROOT / "src" / "pdf_patch" / "assets" / "fonts")
SCAN_JS = ROOT / "src" / "pdf_patch" / "ui_static" / "scan.js"


def _make_bilevel_scan_pdf(dst: Path, arr_u8: np.ndarray, *, dpi: int = 300) -> None:
    """Create a 1-page synthetic 1-bit scanned PDF from a uint8 grayscale array (0=ink, 255=paper)."""
    h, w = arr_u8.shape
    pt_w, pt_h = w * 72.0 / dpi, h * 72.0 / dpi
    im = Image.fromarray((arr_u8 >= 128).astype(np.uint8) * 255, mode="L").convert("1")
    buf_path = dst.with_suffix(".png")
    im.save(buf_path)
    doc = pymupdf.open()
    page = doc.new_page(width=pt_w, height=pt_h)
    page.insert_image(pymupdf.Rect(0, 0, pt_w, pt_h), filename=str(buf_path))
    doc.save(str(dst))
    doc.close()
    buf_path.unlink(missing_ok=True)


def _make_rgb_scan_pdf(dst: Path, arr_rgb: np.ndarray, *, dpi: int = 200) -> None:
    """Create a 1-page synthetic RGB scanned PDF from an HxWx3 uint8 array."""
    h, w, _ = arr_rgb.shape
    pt_w, pt_h = w * 72.0 / dpi, h * 72.0 / dpi
    buf_path = dst.with_suffix(".png")
    Image.fromarray(arr_rgb, mode="RGB").save(buf_path)
    doc = pymupdf.open()
    page = doc.new_page(width=pt_w, height=pt_h)
    page.insert_image(pymupdf.Rect(0, 0, pt_w, pt_h), filename=str(buf_path))
    doc.save(str(dst))
    doc.close()
    buf_path.unlink(missing_ok=True)


def _run_node(script: str) -> dict:
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available")
    proc = subprocess.run(
        [node, "--input-type=module", "-e", script],
        cwd=ROOT,
        capture_output=True,
        text=True, encoding="utf-8",
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, f"node failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    return json.loads(proc.stdout)


def test_height_tolerance_rejects_over_5pct_cross_line_clones(tmp_path: Path):
    """Same-page clone sources whose height differs > 5% from the target line must be rejected."""
    assert clone_edit.HEIGHT_TOLERANCE == pytest.approx(0.05)

    dpi = 300
    w_px, h_px = int(420 * dpi / 72), int(260 * dpi / 72)
    img = np.full((h_px, w_px), 255, dtype=np.uint8)
    pil = Image.fromarray(img, mode="L")
    draw = ImageDraw.Draw(pil)
    font_path = fonts.resolve("", "sans").primary
    f_small = clone_edit._load_pil_font(font_path, 48)
    f_larger = clone_edit._load_pil_font(font_path, 58)  # ~20% taller — must NOT be cloned onto line 1

    # Line 1 (target): "ALPHA" at 48 px; Line 2: "XEROX" at 58 px (contains 'X', > 5% taller).
    draw.text((120, 120), "ALPHA", fill=0, font=f_small)
    draw.text((120, 320), "XEROX", fill=0, font=f_larger)

    arr = np.asarray(pil)
    ys1, xs1 = np.where(arr[100:220, :] < 128)
    ys2, xs2 = np.where(arr[300:440, :] < 128)
    r1 = pymupdf.Rect(xs1.min() * 72 / dpi, (100 + ys1.min()) * 72 / dpi,
                      (xs1.max() + 1) * 72 / dpi, (100 + ys1.max() + 1) * 72 / dpi)
    r2 = pymupdf.Rect(xs2.min() * 72 / dpi, (300 + ys2.min()) * 72 / dpi,
                      (xs2.max() + 1) * 72 / dpi, (300 + ys2.max() + 1) * 72 / dpi)

    src = tmp_path / "two_sizes.pdf"
    _make_bilevel_scan_pdf(src, arr, dpi=dpi)
    with pymupdf.open(str(src)) as doc:
        pg = doc[0]
        overlay.insert_hidden_text(pg, r1, "ALPHA")
        overlay.insert_hidden_text(pg, r2, "XEROX")
        doc.save(str(tmp_path / "two_sizes_layer.pdf"))

    out = tmp_path / "two_sizes_edited.pdf"
    doc = overlay.open_copy(tmp_path / "two_sizes_layer.pdf", out)
    try:
        rep = clone_edit.edit_printed_document(doc, 1, r1, "XLPHA", ocr=False, reflow=True)
        overlay.save_incremental(doc)
    finally:
        doc.close()

    # 'X' on line 2 is ~20% taller (> 5% tolerance), so 'X' must NOT be cloned from line 2.
    x_entry = next(c for c in rep["characters"] if c["char"] == "X")
    assert x_entry["source"] == "rendered", f"expected oversized 'X' to be rejected & rendered, got {x_entry}"

    # Verify hidden text layer carries the new word at the edited spot and drops the old word.
    with pymupdf.open(str(out)) as check_doc:
        words = check_doc[0].get_text("words")
        at_r1 = [w[4] for w in words if pymupdf.Rect(w[:4]).intersects(r1 + (-4, -4, 4, 4))]
        assert "XLPHA" in at_r1, f"new word missing from hidden text layer: {words}"
        assert "ALPHA" not in at_r1, f"old word still present in hidden text layer: {words}"


@pytest.mark.parametrize("bundled_only", [False, True])
def test_per_glyph_class_calibration_matches_targets(monkeypatch, bundled_only: bool):
    """Rendered fallback glyphs must calibrate cap, x-height, ascender, descender, and 't' independently."""
    if bundled_only:
        monkeypatch.setenv("PDF_PATCH_FONT_DIRS", BUNDLED_FONT_DIR)
        fonts._index.cache_clear()
    try:
        assert clone_edit._glyph_height_class("X") == "cap"
        assert clone_edit._glyph_height_class("5") == "cap"
        assert clone_edit._glyph_height_class("a") == "x"
        assert clone_edit._glyph_height_class("o") == "x"
        assert clone_edit._glyph_height_class("d") == "asc"
        assert clone_edit._glyph_height_class("p") == "desc"
        assert clone_edit._glyph_height_class("t") == "t"

        font_path = fonts.resolve("", "sans").primary
        pil_font = clone_edit._load_pil_font(font_path, 48)
        cache: dict = {}

        # Request deliberately distinct class heights (e.g. tall x-height relative to cap).
        cases = [
            ("X", 40.0, None),
            ("a", 30.0, None),
            ("o", 30.0, None),
            ("d", 42.0, None),
            ("p", 38.0, 9.0),
            ("t", 35.0, None),
        ]
        for ch, tgt_h, tgt_drop in cases:
            plan = clone_edit._render_fallback_glyph(
                ch, pil_font, os.path.basename(font_path),
                bilevel=False, sx=300.0 / 72.0, sy=300.0 / 72.0,
                ink_color=np.array([20.0, 20.0, 20.0], dtype=np.float32),
                digit_adv_px=None,
                target_h_px=tgt_h, target_drop_px=tgt_drop,
                font_path=font_path, font_index=0,
                class_font_cache=cache,
            )
            assert plan.alpha is not None and plan.alpha.size > 0
            ys = np.flatnonzero((plan.alpha >= 0.35 * float(plan.alpha.max())).any(axis=1))
            got_h = float(ys[-1] - ys[0] + 1)
            want_h = tgt_h * (1.032 if ch == "o" else 1.0)
            assert abs(got_h - want_h) / want_h <= 0.06, (
                f"bundled={bundled_only} ch={ch!r}: got_h={got_h:.1f} vs want_h={want_h:.1f}"
            )
            if tgt_drop is not None:
                got_bot = plan.dy_top + float(ys[-1] + 1)
                assert abs(got_bot - tgt_drop) <= 2.5, (
                    f"descender {ch!r} drop mismatch: got {got_bot:.1f} vs {tgt_drop:.1f}"
                )
    finally:
        fonts._index.cache_clear()


def test_measure_stroke_width_ignores_dust_specks():
    """Isolated 1-2 px salt-and-pepper specks must not bias _measure_stroke_width downward."""
    canvas = np.zeros((48, 120), dtype=np.uint8)
    # Draw clean 4-px thick vertical stems.
    for x0 in (15, 45, 75, 100):
        canvas[6:42, x0:x0 + 4] = 255
    sw_clean = clone_edit._measure_stroke_width(canvas.astype(np.float32), peak=255.0, bilevel=True)

    noisy = canvas.copy()
    # Sprinkle 40 isolated 1-px dust specks across empty space.
    for k in range(40):
        noisy[2 + (k * 7) % 44, 2 + (k * 13) % 116] = 255
    sw_noisy_bi = clone_edit._measure_stroke_width(noisy.astype(np.float32), peak=255.0, bilevel=True)
    sw_noisy_gray = clone_edit._measure_stroke_width(noisy.astype(np.float32), peak=255.0, bilevel=False)

    assert abs(sw_noisy_bi - sw_clean) <= 0.35, f"bilevel stroke drifted with dust: {sw_clean:.2f} -> {sw_noisy_bi:.2f}"
    assert abs(sw_noisy_gray - sw_clean) <= 0.50, f"gray stroke drifted with dust: {sw_clean:.2f} -> {sw_noisy_gray:.2f}"


def test_locate_target_word_ink_recovers_inside_syllable_and_protects_distant_rule(tmp_path: Path):
    """_locate_target_word_ink must recover syllables >= 65% inside [ux0, ux1] and not erase distant border rules."""
    dpi = 300
    w_px, h_px = 600, 300
    arr = np.full((h_px, w_px), 255, dtype=np.uint8)
    pil = Image.fromarray(arr, mode="L")
    draw = ImageDraw.Draw(pil)
    f = clone_edit._load_pil_font(fonts.resolve("", "sans").primary, 36)
    # Draw '1', a wide 16-px gap, '6', and tight ')' + trailing text outside the selection right edge.
    draw.text((100, 100), "1", fill=0, font=f)
    draw.text((138, 100), "6", fill=0, font=f)
    draw.text((160, 100), ")ABC", fill=0, font=f)
    arr = np.asarray(pil).copy()
    # Add a full-width horizontal form border rule 18 px below the digits (inside an oversized loose selection).
    arr[156:159, 0:w_px] = 0

    src = tmp_path / "split_digit_rule.pdf"
    _make_bilevel_scan_pdf(src, arr, dpi=dpi)
    with pymupdf.open(str(src)) as doc:
        pg = doc[0]
        pl = geometry.placements(pg)[0]
        uimg = clone_edit._build_upright_image(doc, pg, pl)
        # Tight horizontal box around '1' and '6' (excluding ')ABC'), loose vertically down to y=160 (over rule).
        ys6, xs6 = np.where(arr[95:142, 134:159] < 128)
        ux0, uy0, ux1, uy1 = 96, 86, 134 + int(xs6.max()) + 2, 160
        loc = clone_edit._locate_target_word_ink(
            uimg, ux0, uy0, ux1, uy1, raw_px_bounds=(ux0, uy0, ux1, uy1),
        )
        assert loc is not None
        # Must include BOTH '1' and '6', and NOT extend into ')ABC'.
        assert loc.ink_x1 >= 134 + int(xs6.max()), f"dropped '6' inside [ux0, ux1]: {loc.ink_x0}..{loc.ink_x1}"
        assert loc.ink_x1 <= ux1 + 2, f"swallowed ')' outside ux1: {loc.ink_x1} > {ux1}"
        # Must tighten work_y1 above the clean white gutter so the rule at y=156..159 is untouched.
        assert loc.work_y1 < 155, f"work_y1={loc.work_y1} would erase distant rule at y=156..159"


def test_is_blank_scan_region_does_not_misclassify_small_printed_word(tmp_path: Path):
    """A small crisp printed word inside a taller selection box must not be classified as blank."""
    dpi = 300
    arr = np.full((300, 600), 255, dtype=np.uint8)
    pil = Image.fromarray(arr, mode="L")
    draw = ImageDraw.Draw(pil)
    f = clone_edit._load_pil_font(fonts.resolve("", "sans").primary, 22)
    draw.text((120, 120), "Titto", fill=0, font=f)
    src = tmp_path / "small_word.pdf"
    _make_bilevel_scan_pdf(src, np.asarray(pil), dpi=dpi)
    with pymupdf.open(str(src)) as doc:
        pg = doc[0]
        pl = geometry.placements(pg)[0]
        uimg = clone_edit._build_upright_image(doc, pg, pl)
        # Tight horizontal / taller vertical selection around a crisp ~16-px printed word.
        arr_np = np.asarray(pil)
        wy, wx = np.where(arr_np < 128)
        assert not clone_edit._is_blank_scan_region(
            uimg, int(wx.min()) - 4, int(wy.min()) - 10, int(wx.max()) + 5, int(wy.max()) + 10,
        )
        # Truly empty white region must still be detected as blank.
        assert clone_edit._is_blank_scan_region(uimg, 300, 95, 450, 160)


def test_fixed_boxes_ignores_fullpage_whitespace_and_gap_compression_fits_long_word(tmp_path: Path):
    """Whitespace full-page spans must not block expansion, and gentle gap compression fits tight lines."""
    dpi = 300
    w_px, h_px = int(612 * dpi / 72), int(200 * dpi / 72)
    arr = np.full((h_px, w_px), 255, dtype=np.uint8)
    pil = Image.fromarray(arr, mode="L")
    draw = ImageDraw.Draw(pil)
    f = clone_edit._load_pil_font(fonts.resolve("", "sans").primary, 34)
    # Build a multi-word line ending just before a vertical column border, with generous word gaps.
    words_line = [("under", 220), ("the", 355), ("new", 445), ("rule", 545), ("set", 640), ("for", 725), ("all", 805)]
    for txt, x in words_line:
        draw.text((x, 120), txt, fill=0, font=f)
    arr = np.asarray(pil).copy()
    # Hard vertical column border just past "all".
    ys_all, xs_all = np.where(arr[110:175, 800:900] < 128)
    border_x = 800 + int(xs_all.max()) + 12
    arr[40:260, border_x:border_x + 4] = 0

    # Target rect on "under"
    ys_u, xs_u = np.where(arr[110:175, 215:345] < 128)
    r_under = pymupdf.Rect(
        (215 + xs_u.min()) * 72 / dpi, (110 + ys_u.min()) * 72 / dpi,
        (215 + xs_u.max() + 1) * 72 / dpi, (110 + ys_u.max() + 1) * 72 / dpi,
    )
    src = tmp_path / "tight_col.pdf"
    _make_bilevel_scan_pdf(src, arr, dpi=dpi)
    out = tmp_path / "tight_col_out.pdf"
    doc = overlay.open_copy(src, out)
    try:
        # Insert a benign full-page whitespace span to ensure fixed_boxes ignores it.
        pg = doc[0]
        overlay.insert_hidden_text(pg, pg.rect, "   ")
        rep = clone_edit.edit_printed_document(doc, 1, r_under, "Xnderunder", ocr=False, reflow=True)
        overlay.save_incremental(doc)
    finally:
        doc.close()

    assert rep.get("status") != "no_room", f"expected gentle gap compression to fit, got {rep}"
    assert rep.get("size_scale", 1.0) >= 0.92
    # Verify the vertical column border at border_x was NOT crossed or erased.
    with pymupdf.open(str(out)) as check_doc:
        pl = geometry.placements(check_doc[0])[0]
        after_arr = overlay.decode_pixels(check_doc, pl.xref)
        border_slice = after_arr[40:260, border_x:border_x + 4, 0]
        assert int((border_slice < 128).sum()) >= int(0.95 * border_slice.size), "column border was damaged"


def test_mrc_background_ghost_erased_without_exterior_leakage(tmp_path: Path):
    """_erase_mrc_backgrounds must clear edge ghosts beneath cleared strokes while leaving exterior pixels untouched."""
    # Build a synthetic MRC PDF: low-res 3x coarser RGB backdrop + high-res 1-bit SMask foreground.
    pt_w, pt_h = 300.0, 200.0
    bg_w, bg_h = 300, 200
    fg_w, fg_h = 900, 600

    # Backdrop: bright paper [220,220,220] with a darker photo gradient above y=58 (rows 0..57).
    bg = np.full((bg_h, bg_w, 3), 220, dtype=np.uint8)
    for y in range(60):
        val = int(120 + (y / 60.0) * 80)
        bg[y, :, :] = val
    # Place a dark ghost shadow inside target word rect [80..180, 60..90] touching the very top row y=60.
    bg[60:86, 95:165, :] = np.minimum(bg[60:86, 95:165, :], 135)

    # Foreground: dark ink [25, 25, 25] with 1-bit SMask drawing "TEST" at high-res [285..495, 180..258].
    fg = np.full((fg_h, fg_w, 3), 25, dtype=np.uint8)
    mask_im = Image.new("L", (fg_w, fg_h), 0)
    mdraw = ImageDraw.Draw(mask_im)
    f = clone_edit._load_pil_font(fonts.resolve("", "sans").primary, 72)
    mdraw.text((290, 180), "TEST", fill=255, font=f)
    smask = (np.asarray(mask_im) >= 128).astype(np.uint8) * 255

    src = tmp_path / "mrc_ghost.pdf"
    doc = pymupdf.open()
    pg = doc.new_page(width=pt_w, height=pt_h)
    bg_png = tmp_path / "bg.png"
    Image.fromarray(bg, mode="RGB").save(bg_png)
    pg.insert_image(pymupdf.Rect(0, 0, pt_w, pt_h), filename=str(bg_png))
    # Embed foreground RGB with 1-bit SMask.
    fg_rgba = np.dstack([fg, smask])
    fg_png = tmp_path / "fg.png"
    Image.fromarray(fg_rgba, mode="RGBA").save(fg_png)
    pg.insert_image(pymupdf.Rect(0, 0, pt_w, pt_h), filename=str(fg_png))
    # Convert SMask to 1-bit so it behaves like a real MRC foreground mask.
    pls = geometry.placements(pg)
    fg_xref = pls[-1].xref
    _, sm_ref = doc.xref_get_key(fg_xref, "SMask")
    sm_xref = int(sm_ref.split()[0])
    packed = np.packbits((smask > 0).astype(np.uint8), axis=1).tobytes()
    doc.update_stream(sm_xref, packed)
    doc.xref_set_key(sm_xref, "BitsPerComponent", "1")
    doc.xref_set_key(sm_xref, "ColorSpace", "/DeviceGray")
    doc.xref_set_key(sm_xref, "Width", str(fg_w))
    doc.xref_set_key(sm_xref, "Height", str(fg_h))
    rect = pymupdf.Rect(80.0, 60.0, 180.0, 90.0)
    overlay.insert_hidden_text(pg, rect, "TEST")
    doc.save(str(src))
    doc.close()

    out = tmp_path / "mrc_ghost_out.pdf"
    doc = overlay.open_copy(src, out)
    try:
        clone_edit.edit_printed_document(doc, 1, rect, "XEST", ocr=False, reflow=False)
        overlay.save_incremental(doc)
    finally:
        doc.close()

    with pymupdf.open(str(src)) as d1, pymupdf.open(str(out)) as d2:
        bg_after = overlay.decode_pixels(d2, pls[0].xref)
        # Exterior pixels strictly outside `rect` (e.g. y < 60, y >= 91, x < 80, x >= 181) must be 100% unchanged!
        ext_mask = np.ones((bg_h, bg_w), dtype=bool)
        ext_mask[60:91, 80:181] = False
        assert np.array_equal(bg_after[ext_mask], bg[ext_mask]), "MRC background write leaked outside rect"
        # Ghost at top row y=60 under erased 'T' (x=95..115) must be cleaned up close to paper (~200+).
        cleaned_top = bg_after[60:64, 96:115].mean()
        assert cleaned_top >= 185.0, f"top-edge MRC ghost survived: mean={cleaned_top:.1f}"


def test_scan_js_slab_height_and_cross_blowup_guards():
    """scan.js cappedReadRect and pickRecognizedWord must handle tall vertical/gazette slabs without over-expanding normal slabs."""
    out = _run_node(f"""
import {{ cappedReadRect, pickRecognizedWord }} from {json.dumps(SCAN_JS.as_uri())};
const pageSmall = [497, 708];
const pageBig = [767, 1088];

// Medium horizontal slab (w=390, h=35): stays at compact 110 pt slab read height, NOT 195 pt.
const rMed = cappedReadRect([321, 595], [35, 584, 425, 619], [], pageSmall);
// Giant gazette slab (w=638, h=56): gets expanded 195 pt read height.
const rGiant = cappedReadRect([526, 436], [90, 418, 728, 474], [], pageBig);
// Tall vertical CJK column (w=14, h=190): gets up to 220 pt read height.
const rVert = cappedReadRect([229, 406], [222, 311, 236, 501], [], pageBig);

// crossBlowup guard for 60 < ih <= 100: oversized horizontal OCR box (bh=130 vs ih=75) gets clamped back to init_rect.
const picked = pickRecognizedWord(
  [{{ text: "X734", rect: [90, 180, 210, 310] }}],
  [140, 240],
  [110, 205, 170, 280],
  pageBig,
);

process.stdout.write(JSON.stringify({{
  medH: rMed[3] - rMed[1],
  giantH: rGiant[3] - rGiant[1],
  vertH: rVert[3] - rVert[1],
  pickedRect: picked.rect,
}}));
""")
    assert out["medH"] <= 110.5, f"medium slab over-expanded: {out['medH']}"
    assert out["giantH"] >= 185.0, f"giant gazette slab under-expanded: {out['giantH']}"
    assert out["vertH"] >= 195.0, f"vertical column clipped too short: {out['vertH']}"
    # Cross-blowup clamp should keep picked height near init_rect (75 pt + 2 pt pad), not 130 pt.
    ph = out["pickedRect"][3] - out["pickedRect"][1]
    assert ph <= 80.0, f"crossBlowup failed to clamp 60<ih<=100 box: {out['pickedRect']}"


@pytest.mark.parametrize("replacement", ["HATS", "HATS AGAIN"])
def test_click_and_saved_metrics_for_scan_corrections(tmp_path, replacement):
    from contextlib import closing
    from pdf_patch import ui

    src = tmp_path / "target.pdf"
    with pymupdf.open() as art, pymupdf.open() as scan:
        drawn = art.new_page(width=250, height=120)
        drawn.insert_text((22, 48), "HALL", fontsize=15)
        word = drawn.get_text("words")[0]
        page = scan.new_page(width=250, height=120)
        page.insert_image(page.rect, pixmap=drawn.get_pixmap(matrix=pymupdf.Matrix(3, 3)))
        overlay.insert_hidden_text(page, word[:4], word[4])
        scan.save(src)
    with closing(ui.Session(str(src), allow_ocr=False)) as editor:
        click = dict(page=1, rect=list(word[:4]), text="HALL")
        frozen = editor.line_style(click)
        response = editor.correct_text(dict(**click, scope="word", value=replacement, line_style=frozen))
        metrics = response["line_metrics"]
        assert metrics["source"] == frozen
        assert [s["text"] for s in metrics["saved"]] == replacement.split()
        assert metrics["saved_revision"] != frozen["source_revision"]
        for saved in metrics["saved"]:
            assert saved["samples"][0]["height"] > 0
            assert saved["samples"][0]["stroke"] > 0
            assert saved["source_revision"] == metrics["saved_revision"]
        assert len(metrics["baseline_error_pt"]) == len(replacement.split())
        assert isinstance(metrics["residual_old_px"], int)
