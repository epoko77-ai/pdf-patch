"""Unit tests for R44 U35 local paper restoration on colour MRC and RGB scans (per cause group)."""
from __future__ import annotations

import os

for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "OPENCV_NUM_THREADS",
    "OPENCV_FOR_THREADS_NUM",
):
    os.environ[_k] = "1"

import io
from pathlib import Path

import cv2

cv2.setNumThreads(1)

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pymupdf as pdf
import pytest

from pdf_patch import clone_edit, erase, overlay, session


def _font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(io.BytesIO(pdf.Font("helv").buffer), size)


def _make_colour_jpx_mrc(
    path: Path,
    bg_rgb: np.ndarray,
    fg_rgb: np.ndarray,
    mask_ink: np.ndarray,
    words: list[tuple[str, pdf.Rect]],
    *,
    page_size: tuple[float, float],
    use_smask: bool = True,
) -> tuple[int, int]:
    """Write a 2-layer colour JPX MRC scan PDF and return ``(bg_xref, fg_xref)``."""
    pw, ph = page_size
    mh, mw = mask_ink.shape
    with pdf.open() as doc:
        page = doc.new_page(width=pw, height=ph)
        bg_buf = io.BytesIO()
        Image.fromarray(bg_rgb, mode="RGB").save(bg_buf, "JPEG2000", irreversible=False)
        page.insert_image(page.rect, stream=bg_buf.getvalue())
        bg_xref = page.get_images()[0][0]

        fg_buf = io.BytesIO()
        Image.fromarray(fg_rgb, mode="RGB").save(fg_buf, "JPEG2000", irreversible=False)
        page.insert_image(page.rect, stream=fg_buf.getvalue())
        fg_xref = page.get_images()[-1][0]

        if use_smask:
            packed = np.packbits(mask_ink.astype(np.uint8), axis=1).tobytes()
            m_xref = overlay.new_stream_object(
                doc,
                f"<< /Type /XObject /Subtype /Image /Width {mw} /Height {mh} "
                "/ColorSpace /DeviceGray /BitsPerComponent 1 >>",
                packed,
                compress=True,
            )
            doc.xref_set_key(fg_xref, "SMask", f"{m_xref} 0 R")
        else:
            packed = np.packbits((~mask_ink).astype(np.uint8), axis=1).tobytes()
            m_xref = overlay.new_stream_object(
                doc,
                f"<< /Type /XObject /Subtype /Image /Width {mw} /Height {mh} "
                "/ImageMask true /BitsPerComponent 1 >>",
                packed,
                compress=True,
            )
            doc.xref_set_key(fg_xref, "Mask", f"{m_xref} 0 R")

        for text, rect in words:
            overlay.insert_hidden_text(page, rect, text)
        doc.save(path)
    return bg_xref, fg_xref


def test_g1_mrc_moves_clean_vacated_hole_fill_and_bleed_next_to_dark_graphic(tmp_path: Path):
    """Cause G1 (14 rows): when peer or retained letters move (`gate.plan.moves` non-empty),
    vacated MRC background hole-fills and chromatic bleeds are replaced with local paper without
    pulling dark cover artwork into the writing band.
    """
    pw, ph = 240.0, 96.0
    bw, bh = 240, 96
    mw, mh = 720, 288  # 3x foreground mask over 1x JPX background
    face = _font(48)

    # 1(a). Bright MRC encoder hole-fill (+34 levels) under "MARK" with moving peer "PLAN".
    mask_im = Image.new("L", (mw, mh), 0)
    draw = ImageDraw.Draw(mask_im)
    words_pt: list[tuple[str, pdf.Rect]] = []
    for x_px, tok in ((48, "MARK"), (240, "PLAN")):
        body = Image.new("L", (mw, mh), 0)
        ImageDraw.Draw(body).text((x_px, 180), tok, font=face, anchor="ls", fill=255)
        mask_im.paste(255, mask=body)
        bx0, by0, bx1, by1 = body.getbbox()
        words_pt.append((tok, pdf.Rect(bx0 / 3.0, by0 / 3.0, bx1 / 3.0, by1 / 3.0)))
    mask_ink = np.asarray(mask_im) >= 128

    paper_rgb = np.array([196, 174, 122], dtype=np.uint8)
    bg = np.broadcast_to(paper_rgb, (bh, bw, 3)).copy()
    mask_coarse = cv2.resize(mask_ink.astype(np.uint8), (bw, bh), interpolation=cv2.INTER_AREA) > 0
    bg[mask_coarse] = np.array([230, 208, 156], dtype=np.uint8)  # bright pale MRC encoder hole-fill
    fg = np.broadcast_to(np.array([28, 24, 20], dtype=np.uint8), (mh, mw, 3)).copy()

    src_a = tmp_path / "g1_holefill.pdf"
    out_a = tmp_path / "g1_holefill_out.pdf"
    _make_colour_jpx_mrc(src_a, bg, fg, mask_ink, words_pt, page_size=(pw, ph), use_smask=True)

    r_mark = list(words_pt[0][1])
    rep_a = session.apply(
        src_a,
        out_a,
        [session.TextEdit(1, r_mark, "XARKMARK", "edit_printed", layer_rect=r_mark)],
    )
    assert rep_a[0]["clusters_shifted"] >= 1

    with pdf.open(src_a) as d0, pdf.open(out_a) as d1:
        pix0 = d0[0].get_pixmap(dpi=216, colorspace=pdf.csRGB, alpha=False)
        pix1 = d1[0].get_pixmap(dpi=216, colorspace=pdf.csRGB, alpha=False)
        arr0 = np.frombuffer(pix0.samples, np.uint8).reshape(pix0.height, pix0.width, 3)
        arr1 = np.frombuffer(pix1.samples, np.uint8).reshape(pix1.height, pix1.width, 3)

    # Vacated pixels (dark ink in arr0, now bright paper in arr1) must match paper_rgb (~[196,174,122]), not [230,208,156]!
    was_ink = arr0.mean(axis=2) < 90
    now_paper = arr1.mean(axis=2) > 135
    vacated_px = arr1[was_ink & now_paper].astype(np.float32)
    assert vacated_px.shape[0] >= 50
    assert float(np.max(np.abs(vacated_px.mean(axis=0) - paper_rgb.astype(np.float32)))) <= 4.0

    # 1(b). Chromatic pink bleed under vacated glyph right below a dark cover-photo band (retained shift).
    mask_im2 = Image.new("L", (mw, mh), 0)
    body2 = Image.new("L", (mw, mh), 0)
    ImageDraw.Draw(body2).text((72, 198), "FROM", font=face, anchor="ls", fill=255)
    mask_im2.paste(255, mask=body2)
    bx0, by0, bx1, by1 = body2.getbbox()
    r_from = pdf.Rect(bx0 / 3.0, by0 / 3.0, bx1 / 3.0, by1 / 3.0)
    mask_ink2 = np.asarray(mask_im2) >= 128

    bg2 = np.full((bh, bw, 3), 216, dtype=np.uint8)
    # Dark cover graphic band immediately above the text line (y = 0 .. int(by0/3) - 2)
    bg2[: max(1, int(by0 // 3) - 1), :, :] = 82
    mc2 = cv2.resize(mask_ink2.astype(np.uint8), (bw, bh), interpolation=cv2.INTER_AREA) > 0
    bg2[mc2] = np.array([212, 168, 176], dtype=np.uint8)  # magenta/pink bleed under strokes
    fg2 = np.broadcast_to(np.array([150, 58, 72], dtype=np.uint8), (mh, mw, 3)).copy()

    src_b = tmp_path / "g1_bleed.pdf"
    out_b = tmp_path / "g1_bleed_out.pdf"
    _make_colour_jpx_mrc(src_b, bg2, fg2, mask_ink2, [("FROM", r_from)], page_size=(pw, ph), use_smask=False)
    session.apply(
        src_b,
        out_b,
        [session.TextEdit(1, list(r_from), "XOM", "edit_printed", layer_rect=list(r_from))],
    )
    with pdf.open(src_b) as d0, pdf.open(out_b) as d1:
        p0 = d0[0].get_pixmap(dpi=216, colorspace=pdf.csRGB, alpha=False)
        p1 = d1[0].get_pixmap(dpi=216, colorspace=pdf.csRGB, alpha=False)
        a0 = np.frombuffer(p0.samples, np.uint8).reshape(p0.height, p0.width, 3)
        a1 = np.frombuffer(p1.samples, np.uint8).reshape(p1.height, p1.width, 3)
    vac2 = a1[(a0[:, :, 1] < 110) & (a1[:, :, 1] > 180)].astype(np.float32)
    assert vac2.shape[0] >= 40
    # Neither pink bleed (G=168) nor dark cover graphic (82) may contaminate the refilled white paper (~216)!
    assert float(np.max(np.abs(vac2.mean(axis=0) - 216.0))) <= 5.0


def test_g2_stationary_mrc_gradient_and_dark_stock_preserve_clean_paper(tmp_path: Path):
    """Cause G2 (9 rows, including all 6 ONLY-fail rows): stationary MRC edits follow 2D paper
    gradients smoothly under vacated ink without one-sided brightening/darkening of untouched
    clean paper (`p2p_zone`), on both light shaded stickers and medium-dark (`lum < 120`) stock.
    """
    pw, ph = 200.0, 90.0
    bw, bh = 200, 90
    mw, mh = 600, 270
    face = _font(50)

    for tag, base_rgb, gx, gy, ghost_delta in (
        ("light_grad", np.array([138.0, 132.0, 114.0]), 26.0, 14.0, -28.0),
        ("brown_dark", np.array([126.0, 94.0, 52.0]), 12.0, 8.0, -22.0),
    ):
        yy, xx = np.mgrid[0:bh, 0:bw]
        grad = (
            base_rgb[None, None, :]
            + (xx[:, :, None] / float(bw)) * gx
            + (yy[:, :, None] / float(bh)) * gy
        )
        bg = np.rint(grad).clip(0, 255).astype(np.uint8)

        mask_im = Image.new("L", (mw, mh), 0)
        ImageDraw.Draw(mask_im).text((90, 180), "984", font=face, anchor="ls", fill=255)
        bx0, by0, bx1, by1 = mask_im.getbbox()
        rect = pdf.Rect(bx0 / 3.0 - 4.0, by0 / 3.0 - 4.0, bx1 / 3.0 + 4.0, by1 / 3.0 + 4.0)
        mask_ink = np.asarray(mask_im) >= 128

        mc = cv2.resize(mask_ink.astype(np.uint8), (bw, bh), interpolation=cv2.INTER_AREA) > 0
        bg_with_ghost = bg.copy()
        bg_with_ghost[mc] = np.clip(bg[mc].astype(np.float32) + ghost_delta, 0, 255).astype(np.uint8)
        fg = np.full((mh, mw, 3), 20, dtype=np.uint8)

        src = tmp_path / f"g2_{tag}.pdf"
        out = tmp_path / f"g2_{tag}_out.pdf"
        _make_colour_jpx_mrc(src, bg_with_ghost, fg, mask_ink, [("984", rect)], page_size=(pw, ph))
        session.apply(src, out, [session.TextEdit(1, list(rect), "X84", "edit_printed", layer_rect=list(rect))])

        with pdf.open(src) as d0, pdf.open(out) as d1:
            p0 = d0[0].get_pixmap(dpi=216, colorspace=pdf.csRGB, alpha=False)
            p1 = d1[0].get_pixmap(dpi=216, colorspace=pdf.csRGB, alpha=False)
            a0 = np.frombuffer(p0.samples, np.uint8).reshape(p0.height, p0.width, 3)
            a1 = np.frombuffer(p1.samples, np.uint8).reshape(p1.height, p1.width, 3)

        src_ink = a0.mean(axis=2) < 50
        dst_ink = a1.mean(axis=2) < 50
        k = np.ones((7, 7), np.uint8)
        clean_p2p = ~(cv2.dilate(src_ink.astype(np.uint8), k) > 0) & ~(cv2.dilate(dst_ink.astype(np.uint8), k) > 0)
        # Untouched clean paper everywhere (inside and outside rect) must not drift (> 1.5 mean / > 2 p99)!
        p2p_diff = np.abs(a1[clean_p2p].astype(np.float32) - a0[clean_p2p].astype(np.float32))
        assert float(np.percentile(p2p_diff, 99)) <= 2.0, f"{tag}: clean p2p paper distorted"

        # Vacated '9' pixels must match the true underlying smooth gradient `bg` (upsampled to 216 dpi)!
        bg_true_hi = cv2.resize(bg, (p1.width, p1.height), interpolation=cv2.INTER_LINEAR)
        vac = src_ink & (~(cv2.dilate(dst_ink.astype(np.uint8), k) > 0))
        assert int(vac.sum()) >= 30
        err_vs_true_grad = np.abs(a1[vac].astype(np.float32) - bg_true_hi[vac].astype(np.float32)).mean(axis=0)
        assert float(err_vs_true_grad.max()) <= 3.0, f"{tag}: vacated paper missed gradient ({err_vs_true_grad})"

        if tag == "light_grad":
            # Vertically clipped OCR box (`ink_snapped=True`, like ia-book-01 #4) still fills the top of vacated '9'.
            clipped_rect = pdf.Rect(rect.x0, rect.y0 + 0.30 * rect.height, rect.x1, rect.y1)
            out_clip = tmp_path / "g2_clipped_out.pdf"
            session.apply(src, out_clip, [session.TextEdit(1, list(clipped_rect), "X84", "edit_printed")])
            with pdf.open(out_clip) as dc:
                pc = dc[0].get_pixmap(dpi=216, colorspace=pdf.csRGB, alpha=False)
                ac = np.frombuffer(pc.samples, np.uint8).reshape(pc.height, pc.width, 3)
            dst_ink_c = ac.mean(axis=2) < 50
            vac_c = src_ink & (~(cv2.dilate(dst_ink_c.astype(np.uint8), k) > 0))
            assert int(vac_c.sum()) >= 30
            err_clip = np.abs(ac[vac_c].astype(np.float32) - bg_true_hi[vac_c].astype(np.float32)).mean(axis=0)
            assert float(err_clip.max()) <= 3.0, f"clipped OCR box left top ghost: {err_clip}"


def test_g3_moving_mrc_backing_halo_clamped_on_shaded_band(tmp_path: Path):
    """Cause G3 (2 rows): when retained letters shift on a shaded writing band darker than upper/lower
    margins, `_move_backing` cannot brighten untouched clean paper outside the 1-cell stroke halo.
    """
    pw, ph = 220.0, 110.0
    bw, bh = 220, 110
    mw, mh = 660, 330
    face = _font(48)

    # Shaded cream band [236, 231, 198] across y_bg=32..78, brighter [254, 251, 217] at top/bottom margins
    yy = np.arange(bh, dtype=np.float32)[:, None, None]
    shade = np.exp(-0.5 * ((yy - 55.0) / 14.0) ** 2)
    margin_c = np.array([254.0, 251.0, 217.0])[None, None, :]
    band_c = np.array([236.0, 231.0, 198.0])[None, None, :]
    bg = np.rint(margin_c * (1.0 - shade) + band_c * shade).clip(0, 255).astype(np.uint8)
    bg = np.broadcast_to(bg, (bh, bw, 3)).copy()

    mask_im = Image.new("L", (mw, mh), 0)
    ImageDraw.Draw(mask_im).text((90, 195), "Being", font=face, anchor="ls", fill=255)
    bx0, by0, bx1, by1 = mask_im.getbbox()
    rect = pdf.Rect(bx0 / 3.0, by0 / 3.0, bx1 / 3.0, by1 / 3.0)
    mask_ink = np.asarray(mask_im) >= 128

    mc = cv2.resize(mask_ink.astype(np.uint8), (bw, bh), interpolation=cv2.INTER_AREA) > 0
    bg_src = bg.copy()
    bg_src[mc] = np.clip(bg[mc].astype(np.int16) - 35, 0, 255).astype(np.uint8)
    fg = np.full((mh, mw, 3), 28, dtype=np.uint8)

    src = tmp_path / "g3_band.pdf"
    out = tmp_path / "g3_band_out.pdf"
    _make_colour_jpx_mrc(src, bg_src, fg, mask_ink, [("Being", rect)], page_size=(pw, ph))
    session.apply(src, out, [session.TextEdit(1, list(rect), "Xeing", "edit_printed", layer_rect=list(rect))])

    with pdf.open(src) as d0, pdf.open(out) as d1:
        p0 = d0[0].get_pixmap(dpi=216, colorspace=pdf.csRGB, alpha=False)
        p1 = d1[0].get_pixmap(dpi=216, colorspace=pdf.csRGB, alpha=False)
        a0 = np.frombuffer(p0.samples, np.uint8).reshape(p0.height, p0.width, 3)
        a1 = np.frombuffer(p1.samples, np.uint8).reshape(p1.height, p1.width, 3)

    src_ink = a0.mean(axis=2) < 90
    dst_ink = a1.mean(axis=2) < 90
    k = np.ones((9, 9), np.uint8)
    clean_p2p = ~(cv2.dilate(src_ink.astype(np.uint8), k) > 0) & ~(cv2.dilate(dst_ink.astype(np.uint8), k) > 0)
    assert float(np.percentile(np.abs(a1[clean_p2p].astype(np.float32) - a0[clean_p2p].astype(np.float32)), 99)) <= 2.0


def test_g4_clean_mrc_stock_is_noop_and_harmonic_helper_tracks_rgb_gradient(tmp_path: Path):
    """Cause G4 & Protection: already-clean MRC background stock incurs zero bg writes (preserving
    original JPX bg XObject), and `erase.harmonic_paper_fill` tracks 2D colour gradients smoothly.
    """
    # 1. Pure 2D harmonic fill on an RGB linear gradient has < 0.5 level error across an interior hole.
    yy, xx = np.mgrid[0:64, 0:96]
    true_paper = np.stack([180.0 + 0.4 * xx, 165.0 - 0.3 * yy, 130.0 + 0.25 * xx + 0.2 * yy], axis=-1)
    tile = np.rint(true_paper).astype(np.uint8)
    hole = np.zeros((64, 96), dtype=bool)
    hole[20:44, 30:66] = True
    corrupted = tile.copy()
    corrupted[hole] = np.array([45, 38, 32], dtype=np.uint8)
    restored = erase.harmonic_paper_fill(corrupted, hole)
    assert float(np.max(np.abs(restored[hole] - true_paper[hole]).mean(axis=0))) < 0.6

    # 2. Clean grainy MRC JPX stock with no ghost under strokes leaves bg XObject unstaged (0 writes).
    pw, ph = 180.0, 80.0
    bw, bh = 180, 80
    mw, mh = 540, 240
    rng = np.random.default_rng(7)
    grain = rng.integers(-2, 3, size=(bh, bw, 1))
    clean_bg = np.clip(212 + np.repeat(grain, 3, axis=2), 0, 255).astype(np.uint8)
    mask_im = Image.new("L", (mw, mh), 0)
    ImageDraw.Draw(mask_im).text((72, 160), "M", font=_font(44), anchor="ls", fill=255)
    bx0, by0, bx1, by1 = mask_im.getbbox()
    rect = pdf.Rect(bx0 / 3.0, by0 / 3.0, bx1 / 3.0, by1 / 3.0)
    mask_ink = np.asarray(mask_im) >= 128
    fg = np.full((mh, mw, 3), 24, dtype=np.uint8)

    src = tmp_path / "clean_mrc.pdf"
    out = tmp_path / "clean_mrc_out.pdf"
    bg_xref, _ = _make_colour_jpx_mrc(src, clean_bg, fg, mask_ink, [("M", rect)], page_size=(pw, ph))
    session.apply(src, out, [session.TextEdit(1, list(rect), "X", "edit_printed", layer_rect=list(rect))])

    with pdf.open(out) as saved:
        # Clean bg JPX had zero writes, so its Form wrapper emits "/PdfPatchOriginal Do" with no patch SMask.
        staged_for_bg = [
            info for info in saved[0].get_images(full=True)
            if info[7] == "PdfPatchPixels" and info[9]
            and saved.xref_get_key(info[9], "Resources/XObject/PdfPatchOriginal")[1].startswith(f"{bg_xref} ")
        ]
        assert len(staged_for_bg) == 1
        assert staged_for_bg[0][1] == 0
        assert saved.xref_stream(staged_for_bg[0][9]).strip() == b"/PdfPatchOriginal Do"


def test_fallback_keeps_parent_output_without_refusal_on_helper_error(tmp_path: Path, monkeypatch):
    """U35 rule 3: if local paper reconstruction cannot be met, keep parent output with zero refusal."""
    pw, ph = 180.0, 80.0
    bw, bh = 180, 80
    mw, mh = 540, 240
    bg = np.full((bh, bw, 3), 225, dtype=np.uint8)
    mask_im = Image.new("L", (mw, mh), 0)
    ImageDraw.Draw(mask_im).text((60, 160), "SAFE", font=_font(44), anchor="ls", fill=255)
    bx0, by0, bx1, by1 = mask_im.getbbox()
    rect = pdf.Rect(bx0 / 3.0, by0 / 3.0, bx1 / 3.0, by1 / 3.0)
    mask_ink = np.asarray(mask_im) >= 128
    mc = cv2.resize(mask_ink.astype(np.uint8), (bw, bh), interpolation=cv2.INTER_AREA) > 0
    bg[mc] = 150
    fg = np.full((mh, mw, 3), 25, dtype=np.uint8)

    src = tmp_path / "fb.pdf"
    out = tmp_path / "fb_out.pdf"
    _make_colour_jpx_mrc(src, bg, fg, mask_ink, [("SAFE", rect)], page_size=(pw, ph))

    def broken_harmonic(*_args, **_kwargs):
        raise RuntimeError("simulated solver failure")

    monkeypatch.setattr(erase, "harmonic_paper_fill", broken_harmonic)
    rep = session.apply(src, out, [session.TextEdit(1, list(rect), "XAFE", "edit_printed", layer_rect=list(rect))])
    assert out.is_file()
    assert rep[0].get("status", "ok") == "ok"
    with pdf.open(out) as saved:
        assert "XAFE" in [w[4] for w in saved[0].get_text("words")]
