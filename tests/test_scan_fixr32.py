"""Synthetic regression tests for Task FIXR32 (scan residual old ink on single/long edits)."""
from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pymupdf
from PIL import Image, ImageDraw

from pdf_patch import clone_edit, erase, fonts, ocr, overlay
from pdf_patch.geometry import placements

ROOT = Path(__file__).resolve().parents[1]
BUNDLED_FONT_DIR = str(ROOT / "src" / "pdf_patch" / "assets" / "fonts")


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


def _make_jpeg_scan_pdf(dst: Path, arr_rgb: np.ndarray, *, dpi: int = 96, quality: int = 80) -> None:
    """Create a 1-page synthetic /DCTDecode RGB scanned PDF from an HxWx3 uint8 array."""
    h, w, _ = arr_rgb.shape
    pt_w, pt_h = w * 72.0 / dpi, h * 72.0 / dpi
    buf_path = dst.with_suffix(".jpg")
    Image.fromarray(arr_rgb, mode="RGB").save(buf_path, format="JPEG", quality=quality)
    doc = pymupdf.open()
    page = doc.new_page(width=pt_w, height=pt_h)
    page.insert_image(pymupdf.Rect(0, 0, pt_w, pt_h), filename=str(buf_path))
    doc.save(str(dst))
    doc.close()
    buf_path.unlink(missing_ok=True)


def _make_mrc_pdf(dst: Path, fg_rgb: np.ndarray, mask_u8: np.ndarray, bg_rgb: np.ndarray, *, dpi: int = 300) -> None:
    """Create a synthetic MRC PDF: low-res RGB backdrop + high-res 1-bit /Mask foreground."""
    mh, mw = mask_u8.shape
    pt_w, pt_h = mw * 72.0 / dpi, mh * 72.0 / dpi
    doc = pymupdf.open()
    page = doc.new_page(width=pt_w, height=pt_h)

    bg_path = dst.with_suffix(".bg.png")
    Image.fromarray(bg_rgb, mode="RGB").save(bg_path)
    page.insert_image(pymupdf.Rect(0, 0, pt_w, pt_h), filename=str(bg_path))
    bg_path.unlink(missing_ok=True)

    # Build a 1-bit /ImageMask XObject (1 = masked/transparent, 0 = painted) and /Mask on foreground.
    mask_bits = np.packbits(mask_u8 >= 128, axis=1).tobytes()
    mask_desc = f"<< /Type /XObject /Subtype /Image /Width {mw} /Height {mh} /ImageMask true /BitsPerComponent 1 >>"
    mask_xref = overlay.new_stream_object(doc, mask_desc, mask_bits, compress=True)

    fh, fw, _ = fg_rgb.shape
    fg_desc = (
        f"<< /Type /XObject /Subtype /Image /Width {fw} /Height {fh} "
        f"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Mask {mask_xref} 0 R >>"
    )
    fg_xref = overlay.new_stream_object(doc, fg_desc, np.ascontiguousarray(fg_rgb).tobytes(), compress=True)
    overlay.place_image(doc, page, fg_xref, pymupdf.Matrix(pt_w, 0, 0, pt_h, 0, 0))
    doc.save(str(dst))
    doc.close()


def test_prefer_hinted_bundled_excludes_unhinted_form_faces_for_word_edits(monkeypatch, tmp_path: Path):
    """Single/long scan edits in bundled-only mode prefer hinted Nanum faces over unhinted Form* faces."""
    monkeypatch.setenv("PDF_PATCH_FONT_DIRS", BUNDLED_FONT_DIR)
    fonts._index.cache_clear()
    clone_edit._face_signature.cache_clear()
    try:
        primary = fonts.resolve("", "sans").primary
        default_names = {os.path.basename(p).lower() for p, _ in clone_edit._candidate_weight_faces(
            primary, "sans", has_cjk=False, heavy_wanted=False,
        )}
        hinted_names = {os.path.basename(p).lower() for p, _ in clone_edit._candidate_weight_faces(
            primary, "sans", has_cjk=False, heavy_wanted=False, prefer_hinted_bundled=True,
        )}
        # Default (used by blank typing) keeps Form* candidates; prefer_hinted_bundled excludes them.
        assert any("formsanskr" in n for n in default_names)
        assert not any("formsanskr" in n or "formserifkr" in n for n in hinted_names)

        # End-to-end single-word edit in bundled-only mode never selects unhinted FormSansKR/FormSerifKR.
        dpi = 200
        img = np.full((260, 420), 255, dtype=np.uint8)
        pil = Image.fromarray(img, mode="L")
        f_ng = clone_edit._load_pil_font(primary, 32)
        ImageDraw.Draw(pil).text((80, 100), "ALPHA", fill=0, font=f_ng)
        arr = np.asarray(pil)
        ys, xs = np.where(arr < 128)
        rect = pymupdf.Rect(xs.min() * 72 / dpi, ys.min() * 72 / dpi,
                            (xs.max() + 1) * 72 / dpi, (ys.max() + 1) * 72 / dpi)
        src = tmp_path / "bundled_hinted.pdf"
        dst = tmp_path / "bundled_hinted_out.pdf"
        _make_bilevel_scan_pdf(src, arr, dpi=dpi)
        rep = clone_edit.edit_printed(str(src), str(dst), 1, rect, "XLPHA", ocr=False, reflow=True)
        fb = (rep.get("fallback_font") or "").lower()
        assert fb in ("nanumgothic-regular.ttf", "nanummyeongjo-regular.ttf")
    finally:
        monkeypatch.delenv("PDF_PATCH_FONT_DIRS", raising=False)
        fonts._index.cache_clear()
        clone_edit._face_signature.cache_clear()


def test_erase_dense_clipped_white_columns_avoids_dark_grain_blotches():
    """Dense multi-column scans on clipped-white paper erase cleanly to 255 without dark grain patches."""
    rng = np.random.default_rng(7)
    h, w = 260, 260
    pil = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(pil)
    f_ng = clone_edit._load_pil_font(fonts.resolve("", "sans").primary, 15)
    sample_chars = "가나다라마바사아자차카타파하의하여이대한국민정부공보"
    # Draw densely packed vertical Hangul columns (simulating 96 dpi historical newspaper columns)
    # with gray anti-aliased / JPEG-ringing skirts [225..248] right beside clipped-white 255 paper.
    for ci, cx in enumerate(range(10, w - 16, 18)):
        for ri, cy in enumerate(range(8, h - 18, 17)):
            ch = sample_chars[(ci * 7 + ri * 3) % len(sample_chars)]
            draw.text((cx, cy), ch, fill=(18, 18, 18), font=f_ng)
    img = np.asarray(pil).copy()
    # Add faint JPEG-like compression ringing only around ink strokes (keeping clean paper at 255).
    ink_dil = np.zeros((h, w), dtype=bool)
    raw_ink = img[..., 0] < 180
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            ink_dil[max(0, dy):h + min(0, dy), max(0, dx):w + min(0, dx)] |= raw_ink[
                max(0, -dy):h + min(0, -dy), max(0, -dx):w + min(0, -dx)
            ]
    ring_mask = ink_dil & (~raw_ink)
    ring_vals = rng.integers(230, 249, size=(h, w, 1), dtype=np.uint8)
    img = np.where(ring_mask[..., None], ring_vals, img)

    target_box = (116, 20, 134, 224)
    patched = erase.erase_patch(img, target_box, protect_lines=True, seed=0)
    # Clipped-white dense column must erase cleanly without 235..246 dark blotches.
    assert int(patched.min()) >= 252
    assert float(np.mean(patched >= 254)) >= 0.99


def test_erase_paper_grain_rejects_unmasked_outlier_donor_blocks():
    """On genuinely grainy paper, _paper_grain retains texture while rejecting outlier dark-speck donors."""
    rng = np.random.default_rng(42)
    h, w = 160, 160
    base = np.full((h, w, 3), 220.0, dtype=np.float32)
    grain = rng.normal(0.0, 2.5, size=(h, w, 1)).astype(np.float32)
    a = np.clip(base + grain, 0, 255)
    # Plant dark unmasked specks in several exterior 8x8 blocks.
    for by in range(0, h, 16):
        for bx in range(0, w, 16):
            if not (48 <= by < 112 and 48 <= bx < 112):
                a[by + 3, bx + 3] = 140.0
    mask = np.zeros((h, w), dtype=bool)
    mask[56:104, 56:104] = True
    out = erase._paper_grain(a, base, mask, np.random.default_rng(0))
    erased = out[56:104, 56:104, 0]
    # Real paper grain preserved (non-constant), yet no -80 dark outlier speck was stamped inside mask.
    assert float(erased.std()) >= 0.8
    assert float(erased.min()) >= 205.0


def test_mrc_background_edge_cliff_and_deep_ghost_cleaned_without_exterior_bleed(tmp_path: Path):
    """MRC dark-graphic edge-row and interior deep shadows lift cleanly to paper inside the box."""
    dpi = 300
    mw, mh = 600, 420
    bw, bh = 200, 140  # 3x coarser MRC backdrop

    bg = np.full((bh, bw, 3), [216, 214, 212], dtype=np.uint8)
    # Dark cover graphic extending across top rows down to y=42 and under the left portion of the word.
    bg[:44, :95] = [120, 118, 116]
    bg[44:62, 55:78] = [80, 77, 72]  # deep dark graphic/ghost directly under the word

    fg = np.full((bh, bw, 3), [35, 35, 35], dtype=np.uint8)
    mask_im = Image.new("L", (mw, mh), 255)  # 255 = transparent, 0 = painted foreground
    f_ng = clone_edit._load_pil_font(fonts.resolve("", "sans").primary, 52)
    ImageDraw.Draw(mask_im).text((150, 126), "TEST", fill=0, font=f_ng)
    mask_arr = np.asarray(mask_im)
    ys, xs = np.where(mask_arr < 128)
    rect = pymupdf.Rect(xs.min() * 72 / dpi, ys.min() * 72 / dpi,
                        (xs.max() + 1) * 72 / dpi, (ys.max() + 1) * 72 / dpi)

    src = tmp_path / "mrc_cliff.pdf"
    dst = tmp_path / "mrc_cliff_out.pdf"
    _make_mrc_pdf(src, fg, mask_arr, bg, dpi=dpi)

    clone_edit.edit_printed(str(src), str(dst), 1, rect, "XEST", ocr=False, reflow=True)
    with pymupdf.open(str(src)) as od, pymupdf.open(str(dst)) as nd:
        bg_pl = placements(od[0])[0]
        bg_o = overlay.decode_pixels(od, bg_pl.xref)
        bg_n = overlay.decode_pixels(nd, bg_pl.xref)
        bpr = bg_pl.pixel_rect_for(rect)
        # No exterior pixels outside bpr were modified.
        diff = np.any(bg_o != bg_n, axis=2)
        diff[bpr.y0:bpr.y1, bpr.x0:bpr.x1] = False
        assert not diff.any()
        # Deep ghost pixels inside bpr directly under cleared 'T' strokes were lifted near paper (>= 205).
        lifted_patch = bg_n[bpr.y0:bpr.y0 + 10, bpr.x0:bpr.x0 + 15, 0]
        assert int(lifted_patch.max()) >= 208


def test_vertical_jpeg_restores_rotation_for_reencode_and_fills_full_span(tmp_path: Path):
    """Vertical edits restore page.rotation during raster serialization and fill full original vertical span."""
    dpi = 96
    w, h = 240, 360
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    pil = Image.fromarray(img, mode="RGB")
    draw = ImageDraw.Draw(pil)
    f_ng = clone_edit._load_pil_font(fonts.resolve("", "sans").primary, 18)
    # Draw an 8-syllable vertical CJK column from y=40 to y=260.
    col_chars = "가나다라마바사아"
    for idx, ch in enumerate(col_chars):
        draw.text((100, 40 + idx * 26), ch, fill=(20, 20, 20), font=f_ng)
    arr = np.asarray(pil)
    ys, xs = np.where(arr[..., 0] < 180)
    rect = pymupdf.Rect(xs.min() * 72 / dpi, ys.min() * 72 / dpi,
                        (xs.max() + 1) * 72 / dpi, (ys.max() + 1) * 72 / dpi)
    orig_span_px = int(ys.max() - ys.min() + 1)

    src = tmp_path / "vert_jpeg.pdf"
    _make_jpeg_scan_pdf(src, arr, dpi=dpi, quality=85)

    observed_rotations: list[int] = []
    orig_reencode = clone_edit._reencode_dirty_images

    def spy_reencode(doc, *args, **kwargs):
        observed_rotations.append(doc[0].rotation)
        return orig_reencode(doc, *args, **kwargs)

    with pymupdf.open(str(src)) as doc, patch.object(clone_edit, "_reencode_dirty_images", spy_reencode):
        # Replace 8-char column with 4-char column: should span full original vertical height!
        pl = placements(doc[0])[0]
        before = doc[0].get_pixmap(dpi=dpi).samples
        clone_edit.edit_printed_document(doc, 1, rect, "사나다라", ocr=False, reflow=True)
        assert observed_rotations and all(r == 0 for r in observed_rotations)
        pix = doc[0].get_pixmap(dpi=dpi)
        assert pix.samples != before
        after = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
        pr = pl.pixel_rect_for(rect)
        new_ys = np.where(after[pr.y0:pr.y1, pr.x0:pr.x1, 0] < 180)[0]
        assert new_ys.size > 0
        new_span_px = int(new_ys.max() - new_ys.min() + 1)
        assert new_span_px >= 0.92 * orig_span_px


def test_vertical_bilevel_ink_only_raw_bounds_and_rim_speck_cleanup(tmp_path: Path):
    """Vertical bilevel CJK edits never paint into empty raw-bound padding and clear 1x1 rim specks."""
    dpi = 300
    w, h = 420, 720
    img = np.full((h, w), 255, dtype=np.uint8)
    pil = Image.fromarray(img, mode="L")
    draw = ImageDraw.Draw(pil)
    f_ng = clone_edit._load_pil_font(fonts.resolve("", "sans").primary, 32)
    for idx, ch in enumerate("가나다라"):
        draw.text((160, 120 + idx * 42), ch, fill=0, font=f_ng)
    arr = np.asarray(pil).copy()
    ys, xs = np.where(arr < 128)
    ix0, iy0, ix1, iy1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    # Plant a 1x1 isolated dust speck 1 px left of the selection left edge, plus a multi-px neighbor 6 px away.
    speck_x, speck_y = ix0 - 1, (iy0 + iy1) // 2
    arr[speck_y, speck_x] = 0
    arr[iy0 + 10:iy0 + 30, ix0 - 10:ix0 - 6] = 0  # genuine neighbor ink must stay untouched

    # Selection starts at ix0 + 0.45 px (sub-pixel inward from ix0) and has 2 px empty bottom margin.
    rect = pymupdf.Rect(
        (ix0 + 0.45) * 72 / dpi, iy0 * 72 / dpi,
        ix1 * 72 / dpi, (iy1 + 2) * 72 / dpi,
    )
    src = tmp_path / "vert_bilevel.pdf"
    dst = tmp_path / "vert_bilevel_out.pdf"
    _make_bilevel_scan_pdf(src, arr, dpi=dpi)
    clone_edit.edit_printed(str(src), str(dst), 1, rect, "사나다라", ocr=False, reflow=True)
    with pymupdf.open(str(dst)) as doc:
        after = overlay.decode_pixels(doc, placements(doc[0])[0].xref)[..., 0]
        # 1x1 rim speck cleared; genuine neighbor untouched; empty bottom margin beyond iy1 untouched.
        assert int(after[speck_y, speck_x]) == 255
        assert bool((after[iy0 + 10:iy0 + 30, ix0 - 10:ix0 - 6] < 128).all())
        assert bool((after[iy1 + 1:iy1 + 6, ix0:ix1] >= 128).all())


def test_ocr_vertical_refinement_excludes_side_rule_crumb_and_region_uses_pix_origin(tmp_path: Path):
    """Vertical OCR ink refinement never re-absorbs a 1-px side rule crumb; region_words uses pix.x/y."""
    img = np.full((160, 120, 3), 255, dtype=np.uint8)
    # Three vertical glyph blocks at x=40..68, y=20..120.
    img[22:42, 42:66] = 0
    img[54:78, 40:68] = 0
    img[90:114, 42:66] = 0
    # 1-px-wide broken vertical border dash 4 px to the right (x=72, y=58..66).
    img[58:66, 72:73] = 0
    quad = [[36.0, 16.0], [74.0, 16.0], [74.0, 118.0], [36.0, 118.0]]
    split = [(36.0, 16.0, 74.0, 118.0, "101")]
    refined = ocr._refine_word_boxes_to_ink(img, quad, split)
    assert len(refined) == 1
    rx0, ry0, rx1, ry1, tok = refined[0]
    assert tok == "101"
    # Side rule crumb at x=72 must NOT widen the refined box past the glyph body at x=68.
    assert rx1 <= 69.0

    # Verify ocr.region_words passes integer pix.x / pix.y (not fractional disp.x0 * scale).
    doc = pymupdf.open()
    page = doc.new_page(width=300, height=300)
    captured: list[tuple[float, float]] = []

    def fake_rec(arr, **kwargs):
        return None, [[[20.0, 20.0], [60.0, 20.0], [60.0, 40.0], [20.0, 40.0]]], ["ABC"], [None]

    def spy_extract(pg, arr, boxes, txts, wr, *, scale, offset_x_px, offset_y_px, clip_disp=None):
        captured.append((offset_x_px, offset_y_px))
        return []

    rect = pymupdf.Rect(49.58, 17.37, 249.58, 134.39)
    with patch.object(ocr, "_recognize_array", fake_rec), patch.object(ocr, "_extract_words_from_detections", spy_extract):
        ocr.region_words(page, rect, max_px=480)
    doc.close()
    assert len(captured) == 1
    scale = min(200.0 / 72.0, 480.0 / max(rect.width, rect.height))
    pad = max(16, int(round(12.0 * scale)))
    # Offset must be exact integer pix.x - pad, NOT fractional disp.x0 * scale - pad (118.992 -> 118).
    assert captured[0][0] == float(int(rect.x0 * scale)) - pad
    assert captured[0][1] == float(int(rect.y0 * scale)) - pad


def test_cap_top_clamp_ignores_faint_aa_fringe_rows(monkeypatch, tmp_path: Path):
    """Low-DPI cap glyph with faint AA top fringe rows must not be pushed down below baseline."""
    monkeypatch.setenv("PDF_PATCH_FONT_DIRS", BUNDLED_FONT_DIR)
    fonts._index.cache_clear()
    clone_edit._face_signature.cache_clear()
    try:
        dpi = 72
        img = np.full((140, 220, 3), 255, dtype=np.uint8)
        pil = Image.fromarray(img, mode="RGB")
        f_ng = clone_edit._load_pil_font(fonts.resolve("", "sans").primary, 14)
        ImageDraw.Draw(pil).text((40, 60), "March", fill=(10, 10, 10), font=f_ng, stroke_width=1)
        arr = np.asarray(pil)
        ys, xs = np.where(arr[..., 0] < 180)
        orig_bot = int(ys.max())
        rect = pymupdf.Rect(xs.min() * 72 / dpi, ys.min() * 72 / dpi,
                            (xs.max() + 1) * 72 / dpi, (ys.max() + 1) * 72 / dpi)
        src = tmp_path / "lowdpi_cap.pdf"
        dst = tmp_path / "lowdpi_cap_out.pdf"
        _make_jpeg_scan_pdf(src, arr, dpi=dpi, quality=92)
        clone_edit.edit_printed(str(src), str(dst), 1, rect, "Xarch", ocr=False, reflow=True)
        with pymupdf.open(str(dst)) as doc:
            pix = doc[0].get_pixmap(dpi=dpi)
            after = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[..., 0]
        new_ys = np.where(after[ys.min() - 4:ys.max() + 6, xs.min() - 2:xs.max() + 4] < 180)[0] + (ys.min() - 4)
        assert new_ys.size > 0
        # Baseline bottom of replacement 'Xarch' must stay aligned within 1 px of original 'March'.
        assert abs(int(new_ys.max()) - orig_bot) <= 1
    finally:
        monkeypatch.delenv("PDF_PATCH_FONT_DIRS", raising=False)
        fonts._index.cache_clear()
        clone_edit._face_signature.cache_clear()
