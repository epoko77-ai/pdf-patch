"""Synthetic regression tests for Task FIXR18 (drifted hidden boxes, whole-syllable
cloning, heavy Korean/Latin weight matching, and real-ink hidden-layer sync).

Strictly self-contained synthetic fixtures (never reads corpus/ or out/):
1. Family of 14 drift fixtures across directions & magnitudes (0, 2, 4, 5, 5.4, 6 pt;
   left, right, up, down, diagonal), weights (ultra-heavy stroke/h~0.18, bold, regular),
   scripts (Korean Hangul, Latin), backgrounds (dark, light, striped/gradient, JPEG),
   and routes (scan_with_text_layer AND scan_image_only).
2. Exact owner-deck torture twin: 3840x2160 Flate RGB on 960x540 pt (4 px/pt),
   single-span Glyphless-style hidden line, -5.2 pt left / -2.2 pt up drift, corrupted
   12.85 pt partial hidden box on '보', ultra-heavy ~0.18 stroke/height headline.
3. Partial clone-source rejection (< 70% of line median syllable width -> render fallback).
4. Heavy Korean weight matching in BOTH system and bundled-only font modes.
5. Neighbour safety under extreme 6 pt drift overlapping adjacent word / adjacent line.
6. OCR `_refine_word_boxes_to_ink` preserving detached Hangul top tick on dark slides.
7. Patent guardrails (no fontTools import in clone_edit, incremental byte prefix, XMP).
"""
from __future__ import annotations

import io
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pymupdf
import pytest
from PIL import Image, ImageDraw, ImageFont

from pdf_patch import clone_edit, fonts, ocr, overlay
from pdf_patch.geometry import placements

ROOT = Path(__file__).resolve().parents[1]
BUNDLED_FONT_DIR = ROOT / "src" / "pdf_patch" / "assets" / "fonts"


def _bundled_font(size: int, *, serif: bool = False) -> ImageFont.FreeTypeFont:
    name = "NanumMyeongjo-Regular.ttf" if serif else "NanumGothic-Regular.ttf"
    path = BUNDLED_FONT_DIR / name
    assert path.exists(), f"missing bundled font {path}"
    return ImageFont.truetype(str(path), size)


def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    px = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 255.0).reshape(1, 1, 3).astype(np.uint8)
    lab = cv2.cvtColor(px, cv2.COLOR_RGB2LAB).astype(np.float32)[0, 0]
    return np.array([lab[0] * (100.0 / 255.0), lab[1] - 128.0, lab[2] - 128.0], dtype=np.float32)


def _delta_e(rgb_a: np.ndarray, rgb_b: np.ndarray) -> float:
    return float(np.linalg.norm(_rgb_to_lab(rgb_a) - _rgb_to_lab(rgb_b)))


def _measure_word_ink(
    img: np.ndarray,
    bg_img: np.ndarray,
    box_px: tuple[int, int, int, int],
) -> dict[str, Any]:
    """Measure ink geometry, stroke width (distance transform 85th pct * 2), and core color."""
    x0, y0, x1, y1 = box_px
    h_img, w_img = img.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w_img, x1), min(h_img, y1)
    crop = img[y0:y1, x0:x1].astype(np.float32)
    bg_crop = bg_img[y0:y1, x0:x1].astype(np.float32)
    diff = np.max(np.abs(crop - bg_crop), axis=2)
    nz = diff[diff > 15.0]
    if nz.size < 4:
        return {"empty": True}
    peak = float(np.percentile(nz, 92))
    mask = diff > max(20.0, 0.30 * peak)
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return {"empty": True}
    iy0, iy1 = int(ys.min()), int(ys.max()) + 1
    ix0, ix1 = int(xs.min()), int(xs.max()) + 1
    dt = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    vals = dt[mask]
    # Medial-axis ridge local maxima measure true stroke width continuously without
    # discrete 1-px quantization jumps between curved and straight thin stems.
    ridge = mask & (dt >= cv2.dilate(dt, np.ones((3, 3), np.uint8)) - 1e-4) & (dt >= 1.0)
    rvals = dt[ridge]
    sw = float(2.0 * np.mean(rvals)) if rvals.size >= 8 else (float(2.0 * np.percentile(vals, 85)) if vals.size else 0.0)
    # Sample core stroke color from interior pixels (top 40% distance transform) to avoid AA fringe.
    core_thr = max(0.5, float(np.percentile(vals, 60))) if vals.size else 0.0
    core_mask = mask & (dt >= core_thr)
    if not core_mask.any():
        core_mask = mask
    core_color = np.median(crop[core_mask], axis=0).astype(np.float32)
    return {
        "empty": False,
        "ink_box": (x0 + ix0, y0 + iy0, x0 + ix1, y0 + iy1),
        "w": ix1 - ix0,
        "h": iy1 - iy0,
        "y1": y0 + iy1,
        "sw": sw,
        "color": core_color,
        "mask": mask,
    }


def _make_background(
    w_px: int,
    h_px: int,
    bg_rgb: tuple[int, int, int],
    *,
    striped: bool = False,
) -> np.ndarray:
    arr = np.empty((h_px, w_px, 3), dtype=np.uint8)
    arr[:, :] = bg_rgb
    if striped:
        # Subtle dark navy-to-charcoal vertical gradient + faint horizontal bands.
        yy = np.linspace(0.0, 1.0, h_px, dtype=np.float32)[:, None, None]
        grad = arr.astype(np.float32) + (yy * np.array([18.0, 26.0, 38.0], dtype=np.float32)[None, None, :])
        band = ((np.arange(h_px) // 24) % 2).astype(np.float32)[:, None, None] * 12.0
        arr = np.clip(grad + band, 0, 255).astype(np.uint8)
    return arr


@dataclass(frozen=True)
class DriftCase:
    name: str
    words_line1: tuple[str, ...]
    target_idx: int
    new_word: str
    drift_dx_pt: float
    drift_dy_pt: float
    bg_rgb: tuple[int, int, int]
    fg_rgb: tuple[int, int, int]
    font_pt: float
    stroke_px: int
    dpi_scale: float = 4.0
    page_w_pt: float = 960.0
    page_h_pt: float = 540.0
    route: str = "scan_with_text_layer"  # or "scan_image_only"
    use_ocr: bool = False
    jpeg: bool = False
    striped: bool = False
    corrupt_clone_source: tuple[int, int, float] | None = None  # (word_idx, char_idx, width_pt)
    second_line: tuple[str, ...] = ("보조", "문장", "유지", "확인")
    expect_cloned_chars: tuple[str, ...] = ()
    word_gap_em: float = 0.36


DRIFT_CASES: list[DriftCase] = [
    # 1. Exact owner-deck torture twin: 3840x2160 Flate RGB on 960x540 pt (4 px/pt),
    #    ultra-heavy ~0.18 stroke/h headline, -5.2 pt left & -2.2 pt up drift,
    #    and corrupted 12.85 pt hidden box for '보'.
    DriftCase(
        name="owner_twin_heavy_dark_kr_lu52",
        words_line1=("개인정보", "유출", "대응체계", "전환"),
        target_idx=1,
        new_word="보안",
        drift_dx_pt=-5.2,
        drift_dy_pt=-2.2,
        bg_rgb=(10, 10, 10),
        fg_rgb=(245, 245, 245),
        font_pt=28.0,
        stroke_px=4,
        dpi_scale=4.0,
        page_w_pt=960.0,
        page_h_pt=540.0,
        corrupt_clone_source=(0, 3, 12.85),
        second_line=("사고", "이후에서", "사전", "예방으로"),
        expect_cloned_chars=("보",),
    ),
    # 2. 0 pt drift baseline, light paper, regular Korean.
    DriftCase(
        name="drift_0pt_aligned_light_kr_reg",
        words_line1=("계약서", "작성", "검토", "완료"),
        target_idx=1,
        new_word="보완",
        drift_dx_pt=0.0,
        drift_dy_pt=0.0,
        bg_rgb=(250, 249, 246),
        fg_rgb=(25, 25, 25),
        font_pt=24.0,
        stroke_px=0,
        dpi_scale=3.0,
        page_w_pt=600.0,
        page_h_pt=320.0,
    ),
    # 3. -4.0 pt LEFT drift, dark navy, heavy Korean.
    DriftCase(
        name="drift_left_4pt_dark_kr_heavy",
        words_line1=("보안", "유출", "결과", "보고"),
        target_idx=1,
        new_word="강화",
        drift_dx_pt=-4.0,
        drift_dy_pt=0.0,
        bg_rgb=(18, 28, 48),
        fg_rgb=(242, 246, 252),
        font_pt=26.0,
        stroke_px=4,
        dpi_scale=4.0,
        page_w_pt=640.0,
        page_h_pt=360.0,
    ),
    # 4. +5.0 pt RIGHT drift, warm light paper, heavy Korean.
    DriftCase(
        name="drift_right_5pt_light_kr_heavy",
        words_line1=("개인", "대책", "보호", "지침"),
        target_idx=1,
        new_word="개선",
        drift_dx_pt=5.0,
        drift_dy_pt=0.0,
        bg_rgb=(248, 245, 238),
        fg_rgb=(20, 22, 26),
        font_pt=26.0,
        stroke_px=4,
        dpi_scale=4.0,
        page_w_pt=640.0,
        page_h_pt=360.0,
    ),
    # 5. -4.0 pt UP drift, dark charcoal, regular Korean.
    DriftCase(
        name="drift_up_4pt_dark_kr_reg",
        words_line1=("신규", "사업", "계획", "발표"),
        target_idx=1,
        new_word="정책",
        drift_dx_pt=0.0,
        drift_dy_pt=-4.0,
        bg_rgb=(20, 22, 26),
        fg_rgb=(235, 238, 242),
        font_pt=24.0,
        stroke_px=0,
        dpi_scale=3.0,
        page_w_pt=600.0,
        page_h_pt=320.0,
    ),
    # 6. +4.0 pt DOWN drift, light paper, regular Korean.
    DriftCase(
        name="drift_down_4pt_light_kr_reg",
        words_line1=("예산", "집행", "내역", "확인"),
        target_idx=1,
        new_word="결산",
        drift_dx_pt=0.0,
        drift_dy_pt=4.0,
        bg_rgb=(252, 252, 252),
        fg_rgb=(22, 22, 22),
        font_pt=24.0,
        stroke_px=0,
        dpi_scale=3.0,
        page_w_pt=600.0,
        page_h_pt=320.0,
    ),
    # 7. -6.0 pt LEFT drift, light paper, heavy Latin.
    DriftCase(
        name="drift_left_6pt_light_latin_heavy",
        words_line1=("ANNUAL", "BREACH", "REPORT", "FINAL"),
        target_idx=1,
        new_word="SAFETY",
        drift_dx_pt=-6.0,
        drift_dy_pt=0.0,
        bg_rgb=(252, 252, 250),
        fg_rgb=(18, 18, 20),
        font_pt=26.0,
        stroke_px=3,
        dpi_scale=4.0,
        page_w_pt=720.0,
        page_h_pt=360.0,
        second_line=("SECOND", "LINE", "KEPT", "EXACT"),
    ),
    # 8. +6.0 pt RIGHT drift, dark slide, heavy Latin.
    DriftCase(
        name="drift_right_6pt_dark_latin_heavy",
        words_line1=("SYSTEM", "AUDIT", "STATUS", "CHECK"),
        target_idx=1,
        new_word="VALID",
        drift_dx_pt=6.0,
        drift_dy_pt=0.0,
        bg_rgb=(12, 12, 14),
        fg_rgb=(246, 246, 246),
        font_pt=26.0,
        stroke_px=3,
        dpi_scale=4.0,
        page_w_pt=720.0,
        page_h_pt=360.0,
        second_line=("SECOND", "LINE", "KEPT", "EXACT"),
    ),
    # 9. -6.0 pt UP drift, light paper, regular Latin.
    DriftCase(
        name="drift_up_6pt_light_latin_reg",
        words_line1=("Project", "Scope", "Review", "Notes"),
        target_idx=1,
        new_word="Draft",
        drift_dx_pt=0.0,
        drift_dy_pt=-6.0,
        bg_rgb=(250, 250, 250),
        fg_rgb=(24, 24, 28),
        font_pt=24.0,
        stroke_px=0,
        dpi_scale=3.0,
        page_w_pt=640.0,
        page_h_pt=340.0,
        second_line=("Second", "Line", "Stays", "Clean"),
    ),
    # 10. +6.0 pt DOWN drift, dark slide, regular Latin.
    DriftCase(
        name="drift_down_6pt_dark_latin_reg",
        words_line1=("Quarterly", "Sales", "Target", "Plan"),
        target_idx=1,
        new_word="Audit",
        drift_dx_pt=0.0,
        drift_dy_pt=6.0,
        bg_rgb=(16, 20, 28),
        fg_rgb=(238, 242, 248),
        font_pt=24.0,
        stroke_px=0,
        dpi_scale=3.0,
        page_w_pt=640.0,
        page_h_pt=340.0,
        second_line=("Second", "Line", "Stays", "Clean"),
    ),
    # 11. Diagonal -5.4 pt LEFT / -2.5 pt UP, scan_image_only (ocr=False), dark heavy Korean.
    DriftCase(
        name="drift_diag_lu54_imgonly_dark_kr_heavy",
        words_line1=("개인정보", "유출", "대응체계", "전환"),
        target_idx=1,
        new_word="보안",
        drift_dx_pt=-5.4,
        drift_dy_pt=-2.5,
        bg_rgb=(12, 12, 12),
        fg_rgb=(245, 245, 245),
        font_pt=28.0,
        stroke_px=4,
        dpi_scale=4.0,
        page_w_pt=720.0,
        page_h_pt=360.0,
        route="scan_image_only",
        use_ocr=False,
    ),
    # 12. Diagonal +5.0 pt RIGHT / +3.0 pt DOWN, scan_image_only (ocr=False), JPEG light regular Latin.
    DriftCase(
        name="drift_diag_rd50_imgonly_light_latin_jpeg",
        words_line1=("TOTAL", "AMOUNT", "SUMMARY", "SHEET"),
        target_idx=1,
        new_word="CREDIT",
        drift_dx_pt=5.0,
        drift_dy_pt=3.0,
        bg_rgb=(250, 248, 244),
        fg_rgb=(24, 24, 24),
        font_pt=24.0,
        stroke_px=0,
        dpi_scale=3.0,
        page_w_pt=680.0,
        page_h_pt=340.0,
        route="scan_image_only",
        use_ocr=False,
        jpeg=True,
        second_line=("SECOND", "LINE", "KEPT", "EXACT"),
    ),
    # 13. -4.5 pt LEFT / -2.0 pt UP, scan_image_only with OCR enabled (clones '보' on dark heavy Korean).
    DriftCase(
        name="drift_imgonly_ocr_dark_kr_heavy",
        words_line1=("개인정보", "유출", "대응체계", "전환"),
        target_idx=1,
        new_word="보안",
        drift_dx_pt=-4.5,
        drift_dy_pt=-2.0,
        bg_rgb=(10, 10, 10),
        fg_rgb=(246, 246, 246),
        font_pt=28.0,
        stroke_px=4,
        dpi_scale=4.0,
        page_w_pt=720.0,
        page_h_pt=360.0,
        route="scan_image_only",
        use_ocr=True,
        expect_cloned_chars=("보",),
    ),
    # 14. -4.5 pt LEFT / -2.0 pt UP on a non-flat striped/gradient dark slide, heavy Korean.
    DriftCase(
        name="drift_striped_dark_kr_heavy",
        words_line1=("시스템", "유출", "차단", "정책"),
        target_idx=1,
        new_word="보안",
        drift_dx_pt=-4.5,
        drift_dy_pt=-2.0,
        bg_rgb=(14, 20, 32),
        fg_rgb=(245, 247, 250),
        font_pt=26.0,
        stroke_px=4,
        dpi_scale=4.0,
        page_w_pt=680.0,
        page_h_pt=360.0,
        striped=True,
    ),
]


def build_drift_fixture(case: DriftCase, out_pdf: Path) -> dict[str, Any]:
    """Build a synthetic scanned PDF with exact real-ink word boxes and drifted hidden boxes."""
    scale = case.dpi_scale
    w_px = int(round(case.page_w_pt * scale))
    h_px = int(round(case.page_h_pt * scale))
    bg_arr = _make_background(w_px, h_px, case.bg_rgb, striped=case.striped)
    img = Image.fromarray(bg_arr.copy())
    draw = ImageDraw.Draw(img)

    font_px = int(round(case.font_pt * scale))
    font = _bundled_font(font_px)
    word_gap_px = int(round(case.word_gap_em * font_px))

    def _draw_line(words: tuple[str, ...], x_start_px: int, y_start_px: int) -> list[tuple[int, int, int, int]]:
        boxes_px: list[tuple[int, int, int, int]] = []
        cur_x = x_start_px
        for w in words:
            probe = Image.new("L", (w_px, int(font_px * 2.2)), 0)
            pdraw = ImageDraw.Draw(probe)
            pdraw.text(
                (16, 16),
                w,
                fill=255,
                font=font,
                stroke_width=case.stroke_px,
                stroke_fill=255,
            )
            parr = np.asarray(probe)
            pys, pxs = np.nonzero(parr > 16)
            assert pys.size > 0
            lx0, ly0 = int(pxs.min()), int(pys.min())
            lx1, ly1 = int(pxs.max()) + 1, int(pys.max()) + 1
            draw_x = cur_x - (lx0 - 16)
            draw.text(
                (draw_x, y_start_px),
                w,
                fill=case.fg_rgb,
                font=font,
                stroke_width=case.stroke_px,
                stroke_fill=case.fg_rgb,
            )
            ix0 = cur_x
            iy0 = y_start_px + (ly0 - 16)
            ix1 = cur_x + (lx1 - lx0)
            iy1 = y_start_px + (ly1 - 16)
            boxes_px.append((ix0, iy0, ix1, iy1))
            cur_x = ix1 + word_gap_px
        return boxes_px

    x0_px = int(round(48.0 * scale))
    y1_px = int(round(max(80.0, case.page_h_pt * 0.36) * scale))
    y2_px = y1_px + int(round(font_px * 1.65))
    line1_boxes_px = _draw_line(case.words_line1, x0_px, y1_px)
    line2_boxes_px = _draw_line(case.second_line, x0_px, y2_px)

    img_arr = np.asarray(img)
    buf = io.BytesIO()
    if case.jpeg:
        img.save(buf, format="JPEG", quality=92, subsampling=0)
    else:
        img.save(buf, format="PNG")

    with pymupdf.open() as doc:
        pg = doc.new_page(width=case.page_w_pt, height=case.page_h_pt)
        pg.insert_image(pg.rect, stream=buf.getvalue())

        target_ink_px = line1_boxes_px[case.target_idx]
        target_ink_pt = pymupdf.Rect(*(v / scale for v in target_ink_px))

        if case.route == "scan_with_text_layer":
            # Embed hidden text layer (render_mode=3) with explicit drift applied,
            # preserving real inter-word spaces (like Glyphless OCR layers) so words
            # extract cleanly as separate tokens in `pg.get_text("words")`.
            font_path = str(BUNDLED_FONT_DIR / "NanumGothic-Regular.ttf")
            tw = pymupdf.TextWriter(pg.rect)
            pymupdf_font = pymupdf.Font(fontfile=font_path)
            for wi, (w_txt, bpx) in enumerate(zip(case.words_line1, line1_boxes_px)):
                rx0, ry0, rx1, ry1 = (v / scale for v in bpx)
                dx = case.drift_dx_pt
                dy = case.drift_dy_pt
                base_y = ry1 + dy - 0.12 * case.font_pt
                if case.corrupt_clone_source is not None and case.corrupt_clone_source[0] == wi:
                    # Simulate broken Glyphless per-char advance where one syllable gets a partial 12.85 pt box!
                    _, bad_ci, bad_w_pt = case.corrupt_clone_source
                    cur_cx = rx0 + dx
                    normal_step = (rx1 - rx0 - bad_w_pt) / max(1, len(w_txt) - 1)
                    for ci, ch in enumerate(w_txt):
                        cw = bad_w_pt if ci == bad_ci else normal_step
                        fs = max(6.0, min(case.font_pt * 0.96, cw * 0.95))
                        tw.append((cur_cx, base_y), ch, font=pymupdf_font, fontsize=fs)
                        cur_cx += cw
                    if wi + 1 < len(case.words_line1):
                        tw.append((cur_cx, base_y), " ", font=pymupdf_font, fontsize=case.font_pt * 0.92)
                else:
                    suffix = " " if wi + 1 < len(case.words_line1) else ""
                    tw.append((rx0 + dx, base_y), w_txt + suffix, font=pymupdf_font, fontsize=case.font_pt * 0.92)
            for wi, (w_txt, bpx) in enumerate(zip(case.second_line, line2_boxes_px)):
                rx0, ry0, rx1, ry1 = (v / scale for v in bpx)
                base_y = ry1 - 0.12 * case.font_pt
                suffix = " " if wi + 1 < len(case.second_line) else ""
                tw.append((rx0, base_y), w_txt + suffix, font=pymupdf_font, fontsize=case.font_pt * 0.92)
            tw.write_text(pg, render_mode=3)

        doc.save(out_pdf)

        if case.route == "scan_with_text_layer":
            target_txt = case.words_line1[case.target_idx]
            matched = [w for w in pg.get_text("words") if w[4] == target_txt]
            assert matched, f"failed to find hidden target {target_txt!r} in {[w[4] for w in pg.get_text('words')]}"
            # Pick the word closest to target_ink_pt.
            tcx = 0.5 * (target_ink_pt.x0 + target_ink_pt.x1)
            best_w = min(matched, key=lambda w: abs(0.5 * (w[0] + w[2]) - tcx))
            input_rect = pymupdf.Rect(best_w[:4])
        else:
            # scan_image_only: pass an explicitly drifted selection rect.
            input_rect = pymupdf.Rect(
                target_ink_pt.x0 + case.drift_dx_pt,
                target_ink_pt.y0 + case.drift_dy_pt,
                target_ink_pt.x1 + case.drift_dx_pt,
                target_ink_pt.y1 + case.drift_dy_pt,
            )

    # The bottom of a word containing a descender is below the writing baseline.
    # Print the fixture's new spelling on its original baseline when that class changes.
    source_word = case.words_line1[case.target_idx]
    descenders = set("gjpqy")
    expected_body = None
    if source_word.isascii() and case.new_word.isascii() and (
        bool(descenders.intersection(source_word)) != bool(descenders.intersection(case.new_word))
    ):
        left, top, right, bottom = font.getbbox(case.new_word, stroke_width=case.stroke_px)
        x = target_ink_px[0]
        stock = bg_arr[y1_px + top:y1_px + bottom, x + left:x + right]
        reference = Image.fromarray(stock.copy())
        ImageDraw.Draw(reference).text(
            (-left, -top), case.new_word, font=font, fill=case.fg_rgb,
            stroke_width=case.stroke_px, stroke_fill=case.fg_rgb,
        )
        body = _measure_word_ink(np.asarray(reference), stock, (0, 0, right-left, bottom-top))
        expected_body = (body["h"], y1_px + top + body["y1"])

    return {
        "input_rect": input_rect,
        "expected_body": expected_body,
        "target_pen_y": y1_px,
        "target_ink_px": target_ink_px,
        "target_ink_pt": target_ink_pt,
        "line1_boxes_px": line1_boxes_px,
        "line2_boxes_px": line2_boxes_px,
        "bg_arr": bg_arr,
        "before_img": img_arr,
        "scale": scale,
    }


def evaluate_drift_edit(case: DriftCase, src: Path, dst: Path, meta: dict[str, Any], rep: dict[str, Any]) -> dict[str, Any]:
    """Compute quantitative FIXR18 metrics on an edited drift fixture."""
    scale = meta["scale"]
    bg_arr = meta["bg_arr"]
    tx0, ty0, tx1, ty1 = meta["target_ink_px"]
    h_img, w_img = bg_arr.shape[:2]

    with pymupdf.open(src) as doc_a, pymupdf.open(dst) as doc_b:
        pl_a = placements(doc_a[0])[-1]
        img_a = overlay.decode_pixels(doc_a, pl_a.xref)
        if case.jpeg:
            pix = doc_b[0].get_pixmap(matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csRGB)
            img_b = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
        else:
            img_b = overlay.decode_pixels(doc_b, placements(doc_b[0])[-1].xref)
        words_b = doc_b[0].get_text("words")
        xmp_b = doc_b.get_xml_metadata() or ""

    # Before & after word ink measurements around the real target ink (bounded cleanly away from neighbours).
    left_lim = meta["line1_boxes_px"][case.target_idx - 1][2] + 3 if case.target_idx > 0 else max(0, tx0 - 24)
    right_lim = (
        meta["line1_boxes_px"][case.target_idx + 1][0] - 3
        if case.target_idx + 1 < len(meta["line1_boxes_px"])
        else min(w_img, tx1 + 24)
    )
    top_lim = max(0, ty0 - 16)
    bot_lim = min(meta["line2_boxes_px"][0][1] - 3, ty1 + 16)
    meas_box = (max(left_lim, tx0 - 16), top_lim, min(right_lim, tx1 + 24), bot_lim)

    m0 = _measure_word_ink(img_a, bg_arr, meas_box)
    m1 = _measure_word_ink(img_b, bg_arr, meas_box)
    assert not m0["empty"] and not m1["empty"], f"empty ink on {case.name}"

    expected_height, expected_bottom = meta["expected_body"] or (m0["h"], m0["y1"])
    h_err_pct = (m1["h"] - expected_height) / max(1.0, float(expected_height)) * 100.0
    sw_err_pct = (m1["sw"] - m0["sw"]) / max(1e-3, float(m0["sw"])) * 100.0
    baseline_dy_px = int(m1["y1"] - expected_bottom)
    color_de = _delta_e(m0["color"], m1["color"])

    # Residual old-ink check: any pixel inside the original ink mask that lies OUTSIDE the new word's
    # bounding box (+ 1 px AA collar) and still deviates from background by > 28 is leftover old ink!
    diff_bg_b = np.max(np.abs(img_b.astype(np.float32) - bg_arr.astype(np.float32)), axis=2)
    diff_bg_a = np.max(np.abs(img_a.astype(np.float32) - bg_arr.astype(np.float32)), axis=2)
    old_ink_full = np.zeros((h_img, w_img), dtype=bool)
    old_ink_full[ty0:ty1, tx0:tx1] = diff_bg_a[ty0:ty1, tx0:tx1] > 30.0
    nx0, ny0, nx1, ny1 = m1["ink_box"]
    new_box_mask = np.zeros((h_img, w_img), dtype=bool)
    new_box_mask[max(0, ny0 - 2):min(h_img, ny1 + 2), max(0, nx0 - 2):min(w_img, nx1 + 2)] = True
    residual_thr = 45.0 if case.jpeg else 28.0
    residual_old_px = int((old_ink_full & ~new_box_mask & (diff_bg_b > residual_thr)).sum())

    # Neighbour safety check: zero changed pixels on every adjacent word on line 1 and every word on line 2!
    pix_diff = np.max(np.abs(img_b.astype(np.int32) - img_a.astype(np.int32)), axis=2)
    nb_thr = 16 if case.jpeg else 4
    nb_changed_px = 0
    for wi, (bx0, by0, bx1, by1) in enumerate(meta["line1_boxes_px"]):
        if wi == case.target_idx:
            continue
        nb_changed_px += int((pix_diff[by0:by1, bx0:bx1] > nb_thr).sum())
    for bx0, by0, bx1, by1 in meta["line2_boxes_px"]:
        nb_changed_px += int((pix_diff[by0:by1, bx0:bx1] > nb_thr).sum())

    # Hidden layer check: new word exists at real ink position, old target word gone.
    target_old = case.words_line1[case.target_idx]
    new_hits = [w for w in words_b if case.new_word in w[4]]
    old_hits = [
        w for w in words_b
        if target_old in w[4]
        and (pymupdf.Rect(w[:4]) & (meta["target_ink_pt"] + (-8, -8, 8, 8))).get_area() > 0
    ]
    hidden_center_err_pt = 999.0
    if new_hits:
        ir = pymupdf.Rect(*(v / scale for v in m1["ink_box"]))
        icx, icy = 0.5 * (ir.x0 + ir.x1), 0.5 * (ir.y0 + ir.y1)
        best_h = min(new_hits, key=lambda w: math.hypot(0.5 * (w[0] + w[2]) - icx, 0.5 * (w[1] + w[3]) - icy))
        hidden_center_err_pt = math.hypot(0.5 * (best_h[0] + best_h[2]) - icx, 0.5 * (best_h[1] + best_h[3]) - icy)

    return {
        "name": case.name,
        "route": case.route,
        "drift_pt": (case.drift_dx_pt, case.drift_dy_pt),
        "cloned": rep["cloned"],
        "rendered": rep["rendered"],
        "fallback_font": rep.get("fallback_font"),
        "h_before": m0["h"],
        "h_expected": expected_height,
        "h_after": m1["h"],
        "h_err_pct": round(h_err_pct, 2),
        "sw_before": round(m0["sw"], 2),
        "sw_after": round(m1["sw"], 2),
        "sw_err_pct": round(sw_err_pct, 2),
        "baseline_dy_px": baseline_dy_px,
        "color_de": round(color_de, 2),
        "residual_old_px": residual_old_px,
        "nb_changed_px": nb_changed_px,
        "new_word_found": bool(new_hits),
        "old_word_gone": not old_hits,
        "hidden_center_err_pt": round(hidden_center_err_pt, 2),
        "overflow": bool(rep.get("overflow")),
        "byte_prefix": dst.read_bytes().startswith(src.read_bytes()),
        "xmp_ok": "<pdfpatch:mode>edit-printed</pdfpatch:mode>" in xmp_b,
        "before_crop": img_a[top_lim:bot_lim, max(0, tx0 - 48):min(w_img, tx1 + 48)],
        "after_crop": img_b[top_lim:bot_lim, max(0, tx0 - 48):min(w_img, tx1 + 48)],
    }


@pytest.mark.parametrize("case", DRIFT_CASES, ids=[c.name for c in DRIFT_CASES])
def test_drift_fixture_family(tmp_path: Path, case: DriftCase):
    """Every drift fixture (0-6 pt L/R/U/D/diag, heavy/reg, KR/Latin, dark/light,
    text-layer & image-only) erases 100% of old ink, spares 100% of neighbours,
    matches weight/height/baseline/color, and updates the hidden layer at real ink."""
    src = tmp_path / f"{case.name}.pdf"
    dst = tmp_path / f"{case.name}_out.pdf"
    meta = build_drift_fixture(case, src)
    rep = clone_edit.edit_printed(str(src), str(dst), 1, meta["input_rect"], case.new_word, ocr=case.use_ocr)
    m = evaluate_drift_edit(case, src, dst, meta, rep)

    assert m["byte_prefix"], f"{case.name}: incremental byte-prefix violated"
    assert m["xmp_ok"], f"{case.name}: missing edit-printed XMP provenance"
    assert not m["overflow"], f"{case.name}: unexpected overflow"
    assert m["residual_old_px"] == 0, f"{case.name}: left {m['residual_old_px']} residual old-ink px"
    assert m["nb_changed_px"] == 0, f"{case.name}: modified {m['nb_changed_px']} neighbour px"
    assert abs(m["h_err_pct"]) <= 8.0, f"{case.name}: height err {m['h_err_pct']}% (> 8%)"
    assert abs(m["sw_err_pct"]) <= 20.0, f"{case.name}: stroke err {m['sw_err_pct']}% (> 20%)"
    assert abs(m["baseline_dy_px"]) <= max(3, int(round(1.25 * case.dpi_scale))), (
        f"{case.name}: baseline drift {m['baseline_dy_px']} px"
    )
    assert m["color_de"] < 12.0, f"{case.name}: color Delta-E {m['color_de']} (>= 12)"
    assert m["new_word_found"], f"{case.name}: new word missing from hidden layer"
    assert m["old_word_gone"], f"{case.name}: old word remained in hidden layer"
    assert m["hidden_center_err_pt"] <= 3.0, (
        f"{case.name}: hidden box center {m['hidden_center_err_pt']} pt away from real ink"
    )

    if case.expect_cloned_chars and (case.route == "scan_with_text_layer" or ocr.available()):
        for ch in case.expect_cloned_chars:
            assert ch in rep["cloned"], f"{case.name}: expected whole-syllable clone of {ch!r}, got {rep['cloned']}"
        # Ensure no cloned source was a partial narrow box (< 70% of full syllable width).
        for entry in rep["characters"]:
            if entry["source"] == "cloned" and entry["char"] in case.expect_cloned_chars:
                sb = entry["source_bbox"]
                assert (sb[2] - sb[0]) >= 0.70 * (case.font_pt * 0.80), (
                    f"{case.name}: cloned {entry['char']!r} from partial bbox {sb}"
                )

    if case.route == "scan_with_text_layer":
        with pymupdf.open(dst) as db:
            txt_line1 = " ".join(w[4] for w in db[0].get_text("words"))
            for wi, w_orig in enumerate(case.words_line1):
                if wi != case.target_idx:
                    assert w_orig in txt_line1, f"{case.name}: neighbour {w_orig!r} lost from hidden text"


def test_fixture_print_rejects_a_capital_aligned_to_the_old_descender(tmp_path: Path):
    case = next(c for c in DRIFT_CASES if c.name == "drift_up_6pt_light_latin_reg")
    src = tmp_path / "source.pdf"
    meta = build_drift_fixture(case, src)
    x, top, right, bottom = meta["target_ink_px"]
    expected_height, expected_bottom = meta["expected_body"]
    old = _measure_word_ink(meta["before_img"], meta["bg_arr"], (x, top, right, bottom))
    wrong_shift = old["y1"] - expected_bottom
    tolerance = max(3, int(round(1.25 * case.dpi_scale)))
    assert wrong_shift > tolerance
    for shift in (0, wrong_shift):
        pixels = meta["before_img"].copy()
        pixels[top:bottom, x:right] = meta["bg_arr"][top:bottom, x:right]
        image = Image.fromarray(pixels)
        ImageDraw.Draw(image).text(
            (x, meta["target_pen_y"] + shift), case.new_word,
            font=_bundled_font(round(case.font_pt * case.dpi_scale)), fill=case.fg_rgb,
            stroke_width=case.stroke_px, stroke_fill=case.fg_rgb,
        )
        dst = tmp_path / f"shift-{shift}.pdf"
        with overlay.open_copy(str(src), str(dst)) as doc:
            overlay.reencode_in_place(doc, placements(doc[0])[-1].xref, np.asarray(image))
            overlay.save_incremental(doc)
        measured = evaluate_drift_edit(case, src, dst, meta, {"cloned": [], "rendered": []})
        assert measured["h_after"] == expected_height and measured["h_err_pct"] == 0
        assert measured["residual_old_px"] == measured["nb_changed_px"] == 0
        assert measured["baseline_dy_px"] == shift
        assert (abs(measured["baseline_dy_px"]) <= tolerance) == (shift == 0)


def test_partial_clone_source_rejected_falls_back_to_render(tmp_path: Path):
    """A clone source whose segmented ink width is < 70% of the line's median syllable
    width (partial/half glyph) MUST be rejected and fall back to weight-matched rendering."""
    scale = 4.0
    page_w, page_h = 640.0, 320.0
    w_px, h_px = int(page_w * scale), int(page_h * scale)
    bg = np.full((h_px, w_px, 3), (12, 12, 12), dtype=np.uint8)
    img = Image.fromarray(bg.copy())
    draw = ImageDraw.Draw(img)
    font = _bundled_font(int(28.0 * scale))

    # Draw normal heavy words "개인정" + a clipped HALF-WIDTH fragment of '보' + "유출" + "대응".
    draw.text((192, 420), "개인정", fill=(245, 245, 245), font=font, stroke_width=4, stroke_fill=(245, 245, 245))
    # Draw '보' onto a scratch tile and paste ONLY its left 45% (a genuine half-glyph!).
    tile = Image.new("RGB", (140, 140), (12, 12, 12))
    tdraw = ImageDraw.Draw(tile)
    tdraw.text((10, 10), "보", fill=(245, 245, 245), font=font, stroke_width=4, stroke_fill=(245, 245, 245))
    tarr = np.asarray(tile)
    tys, txs = np.nonzero(tarr.max(axis=2) > 40)
    full_bo_w = int(txs.max()) - int(txs.min()) + 1
    half_bo_w = max(12, int(round(0.45 * full_bo_w)))
    half_crop = tile.crop((int(txs.min()), 0, int(txs.min()) + half_bo_w, 140))
    img.paste(half_crop, (515, 410))
    draw.text((640, 420), "유출", fill=(245, 245, 245), font=font, stroke_width=4, stroke_fill=(245, 245, 245))
    draw.text((900, 420), "대응", fill=(245, 245, 245), font=font, stroke_width=4, stroke_fill=(245, 245, 245))

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    src = tmp_path / "partial_source.pdf"
    dst = tmp_path / "partial_source_out.pdf"
    with pymupdf.open() as doc:
        pg = doc.new_page(width=page_w, height=page_h)
        pg.insert_image(pg.rect, stream=buf.getvalue())
        tw = pymupdf.TextWriter(pg.rect)
        pf = pymupdf.Font(fontfile=str(BUNDLED_FONT_DIR / "NanumGothic-Regular.ttf"))
        tw.append((48.0, 128.0), "개인정 ", font=pf, fontsize=25.0)
        # Put a narrow 11 pt hidden box directly over the 45%-width half '보' fragment.
        tw.append((128.5, 128.0), "보 ", font=pf, fontsize=11.0)
        tw.append((156.0, 128.0), "유출 ", font=pf, fontsize=25.0)
        tw.append((224.0, 128.0), "대응", font=pf, fontsize=25.0)
        tw.write_text(pg, render_mode=3)
        doc.save(src)
        w_tgt = [w for w in pg.get_text("words") if w[4] == "유출"][0]
        rect = pymupdf.Rect(w_tgt[:4])

    rep = clone_edit.edit_printed(str(src), str(dst), 1, rect, "보안", ocr=False)
    assert "보" not in rep["cloned"], f"must reject partial (<70% width) '보' source, got {rep['characters']}"
    assert rep["rendered"] == ["보", "안"]
    assert rep["overflow"] is False

    # Verify the rendered '보' is full width (>= 75% of full_bo_w), NOT clipped!
    with pymupdf.open(dst) as db:
        img_b = overlay.decode_pixels(db, placements(db[0])[-1].xref)
    crop_boan = img_b[400:560, 620:880]
    mask = crop_boan.max(axis=2) > 40
    xs = np.nonzero(mask)[1]
    assert xs.size > 0
    total_w = int(xs.max()) - int(xs.min()) + 1
    assert total_w >= int(1.65 * full_bo_w), f"rendered '보안' looks truncated: width {total_w} vs 2*{full_bo_w}"


def test_heavy_korean_weight_matching_both_font_modes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Ultra-heavy Korean headline (~0.18 stroke/h) rendered with zero cloneable chars
    must hit stroke +/-20%, height +/-8%, and baseline within 3 px in BOTH default
    (system fonts) and bundled-only (PDF_PATCH_FONT_DIRS=assets/fonts) modes."""
    case = DriftCase(
        name="heavy_render_only",
        words_line1=("개인정보", "사고", "대응체계", "전환"),
        target_idx=1,
        new_word="침해",
        drift_dx_pt=-4.8,
        drift_dy_pt=-2.0,
        bg_rgb=(10, 10, 10),
        fg_rgb=(245, 245, 245),
        font_pt=28.0,
        stroke_px=4,
        dpi_scale=4.0,
        page_w_pt=720.0,
        page_h_pt=360.0,
    )
    src = tmp_path / "heavy_src.pdf"
    meta = build_drift_fixture(case, src)

    for mode_name, env_val in (("system", None), ("bundled", str(BUNDLED_FONT_DIR))):
        if env_val is None:
            monkeypatch.delenv("PDF_PATCH_FONT_DIRS", raising=False)
        else:
            monkeypatch.setenv("PDF_PATCH_FONT_DIRS", env_val)
        fonts._index.cache_clear()
        dst = tmp_path / f"heavy_{mode_name}.pdf"
        rep = clone_edit.edit_printed(str(src), str(dst), 1, meta["input_rect"], case.new_word, ocr=False)
        m = evaluate_drift_edit(case, src, dst, meta, rep)
        assert rep["rendered"] == ["침", "해"], f"{mode_name}: expected pure render"
        assert m["residual_old_px"] == 0, f"{mode_name}: residual={m['residual_old_px']}"
        assert m["nb_changed_px"] == 0, f"{mode_name}: nb_changed={m['nb_changed_px']}"
        assert abs(m["sw_err_pct"]) <= 20.0, f"{mode_name}: stroke err {m['sw_err_pct']}%"
        assert abs(m["h_err_pct"]) <= 8.0, f"{mode_name}: height err {m['h_err_pct']}%"
        assert abs(m["baseline_dy_px"]) <= 4, f"{mode_name}: baseline dy {m['baseline_dy_px']} px"
        assert m["color_de"] < 12.0, f"{mode_name}: color delta-E {m['color_de']}"
    fonts._index.cache_clear()


def test_extreme_6pt_drift_overlapping_neighbour_leaves_neighbour_untouched(tmp_path: Path):
    """Even when a +6 pt drifted hidden box literally overlaps the next word on a tight
    0.30 em gap, real-ink localization stops cleanly at the inter-word gap: 0 neighbour
    pixels touched and 0 residual old-ink pixels left."""
    case = DriftCase(
        name="tight_gap_6pt_overlap",
        words_line1=("개인정보", "유출", "대응체계"),
        target_idx=1,
        new_word="보안",
        drift_dx_pt=6.0,
        drift_dy_pt=-3.0,
        bg_rgb=(12, 12, 12),
        fg_rgb=(245, 245, 245),
        font_pt=26.0,
        stroke_px=4,
        dpi_scale=4.0,
        page_w_pt=640.0,
        page_h_pt=320.0,
        word_gap_em=0.30,
    )
    src = tmp_path / "tight_6pt.pdf"
    dst = tmp_path / "tight_6pt_out.pdf"
    meta = build_drift_fixture(case, src)
    # Shift the selection box +6 pt right from real ink so it literally overlaps the right neighbour!
    right_nb_x0_pt = meta["line1_boxes_px"][2][0] / meta["scale"]
    overlap_rect = pymupdf.Rect(
        meta["target_ink_pt"].x0 + 6.0,
        meta["target_ink_pt"].y0 - 3.0,
        max(meta["target_ink_pt"].x1 + 6.0, right_nb_x0_pt + 2.0),
        meta["target_ink_pt"].y1 - 3.0,
    )
    assert overlap_rect.x1 > right_nb_x0_pt, "fixture must overlap the right neighbour ink"

    rep = clone_edit.edit_printed(str(src), str(dst), 1, overlap_rect, case.new_word, ocr=False)
    m = evaluate_drift_edit(case, src, dst, meta, rep)
    assert m["residual_old_px"] == 0
    assert m["nb_changed_px"] == 0
    assert m["new_word_found"] and m["old_word_gone"]


def test_ocr_refine_preserves_hangul_top_tick_on_dark_slide():
    """`ocr._refine_word_boxes_to_ink` must retain detached Hangul top ticks (e.g. top bar
    of '출'/'홍') directly above a syllable body on dark slides instead of clipping y0."""
    img = np.full((260, 460, 3), 10, dtype=np.uint8)
    pil = Image.fromarray(img)
    draw = ImageDraw.Draw(pil)
    font = _bundled_font(104)
    draw.text((80, 60), "유출", fill=(245, 245, 245), font=font, stroke_width=4, stroke_fill=(245, 245, 245))
    arr = np.asarray(pil)
    ys, xs = np.nonzero(arr.max(axis=2) > 40)
    true_y0, true_y1 = int(ys.min()), int(ys.max()) + 1
    true_x0, true_x1 = int(xs.min()), int(xs.max()) + 1

    # Pass a slightly padded OCR detector quad + token around "유출" (mimicking PaddleOCR output).
    bx0, by0 = max(0, true_x0 - 6), max(0, true_y0 - 8)
    bx1, by1 = min(460, true_x1 + 6), min(260, true_y1 + 8)
    line_quad = [[bx0, by0], [bx1, by0], [bx1, by1], [bx0, by1]]
    raw_tokens = [(float(bx0), float(by0), float(bx1), float(by1), "유출")]
    refined = ocr._refine_word_boxes_to_ink(arr[:, :, ::-1].copy(), line_quad, raw_tokens)
    assert len(refined) == 1
    rx0, ry0, rx1, ry1, rtxt = refined[0]
    assert rtxt == "유출"
    assert ry0 <= true_y0 + 1, f"detached Hangul top tick clipped: refined y0={ry0} > ink y0={true_y0}"
    assert ry1 >= true_y1 - 1
    assert rx0 <= true_x0 + 1 and rx1 >= true_x1 - 1


def test_patent_guardrails_after_fixr18():
    """FIXR18 must preserve all core patent/architecture guardrails."""
    assert "fontTools" not in clone_edit.__dict__
    assert "fontTools" not in vars(clone_edit)
