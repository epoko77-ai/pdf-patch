"""Synthetic regression and matrix suite for FIXR16 (dark slide & any-polarity scan edits).

Covers 14 synthetic image-only + invisible OCR PDF fixtures across:
- Backgrounds: near-black, navy, colored (burgundy, teal), diagonal stripes,
  vertical/horizontal gradients, procedural dark photos, and light paper scans.
- Inks: white, off-white, yellow, light grey, and black.
- Sizes: display (64–72 pt), headline (24–30 pt), and body (13–14 pt).
- Weights: regular, bold, and heavy display (tested in both system and bundled font modes).
- Scripts: Korean (Hangul) and Latin.
- Encodings: Flate (lossless) and JPEG DCT (16-px MCU locality).

Plus long-text same-line cascade tests on dark slides and polarity-agnostic OCR unit tests.
All fixtures are generated purely synthetically in tmp_path (never reading corpus/ or out/).
"""

from __future__ import annotations

import importlib.util
import math
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pymupdf
import pytest
from PIL import Image, ImageDraw, ImageFont

from pdf_patch import clone_edit, fonts, ocr, overlay

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ScanFixtureSpec:
    fid: str
    bg_kind: str
    ink_rgb: tuple[int, int, int]
    size_pt: float
    bold: bool
    script: str  # "ko" | "latin"
    encoding: str  # "flate" | "jpeg"
    line_words: tuple[str, ...]
    target_index: int
    replacement: str
    dpi: int = 216
    heavy: bool = False


FIXTURES: tuple[ScanFixtureSpec, ...] = (
    ScanFixtureSpec(
        fid="01_black_ko_headline_bold",
        bg_kind="black",
        ink_rgb=(255, 255, 255),
        size_pt=28.0,
        bold=True,
        script="ko",
        encoding="flate",
        line_words=("개인정보", "유출", "대응체계"),
        target_index=1,
        replacement="보안",
    ),
    ScanFixtureSpec(
        fid="02_black_ko_body_regular",
        bg_kind="black",
        ink_rgb=(250, 250, 250),
        size_pt=13.0,
        bold=False,
        script="ko",
        encoding="flate",
        line_words=("홍길동", "정책연구소", "선임"),
        target_index=0,
        replacement="김철수",
    ),
    ScanFixtureSpec(
        fid="03_black_latin_display_heavy",
        bg_kind="black",
        ink_rgb=(255, 255, 255),
        size_pt=72.0,
        bold=True,
        heavy=True,
        script="latin",
        encoding="flate",
        line_words=("BREACH",),
        target_index=0,
        replacement="GUARD",
        dpi=144,
    ),
    ScanFixtureSpec(
        fid="04_navy_ko_headline_yellow_bold",
        bg_kind="navy",
        ink_rgb=(252, 214, 54),
        size_pt=26.0,
        bold=True,
        script="ko",
        encoding="flate",
        line_words=("핵심", "보안", "전략"),
        target_index=1,
        replacement="방어",
    ),
    ScanFixtureSpec(
        fid="05_navy_latin_body_grey_regular",
        bg_kind="navy",
        ink_rgb=(190, 194, 202),
        size_pt=14.0,
        bold=False,
        script="latin",
        encoding="flate",
        line_words=("STATUS", "ACTIVE", "REPORT"),
        target_index=1,
        replacement="CLOSED",
    ),
    ScanFixtureSpec(
        fid="06_burgundy_ko_headline_white_bold",
        bg_kind="burgundy",
        ink_rgb=(248, 244, 236),
        size_pt=30.0,
        bold=True,
        script="ko",
        encoding="flate",
        line_words=("긴급", "점검", "결과"),
        target_index=1,
        replacement="조치",
    ),
    ScanFixtureSpec(
        fid="07_teal_latin_body_yellow_regular",
        bg_kind="teal",
        ink_rgb=(255, 224, 96),
        size_pt=13.0,
        bold=False,
        script="latin",
        encoding="flate",
        line_words=("TEAM", "ALPHA", "UNIT"),
        target_index=1,
        replacement="DELTA",
    ),
    ScanFixtureSpec(
        fid="08_striped_dark_ko_headline_white_bold",
        bg_kind="striped_dark",
        ink_rgb=(252, 252, 252),
        size_pt=28.0,
        bold=True,
        script="ko",
        encoding="flate",
        line_words=("보안", "체계", "개편"),
        target_index=1,
        replacement="정책",
    ),
    ScanFixtureSpec(
        fid="09_gradient_dark_latin_display_white_bold",
        bg_kind="gradient_v",
        ink_rgb=(255, 255, 255),
        size_pt=64.0,
        bold=True,
        script="latin",
        encoding="flate",
        line_words=("SHIELD",),
        target_index=0,
        replacement="SECURE",
        dpi=144,
    ),
    ScanFixtureSpec(
        fid="10_gradient_dark_ko_body_yellow_regular",
        bg_kind="gradient_h",
        ink_rgb=(250, 210, 58),
        size_pt=14.0,
        bold=False,
        script="ko",
        encoding="flate",
        line_words=("세부", "이행", "계획"),
        target_index=1,
        replacement="추진",
    ),
    ScanFixtureSpec(
        fid="11_photo_dark_ko_headline_white_bold",
        bg_kind="photo_night",
        ink_rgb=(255, 255, 255),
        size_pt=28.0,
        bold=True,
        script="ko",
        encoding="flate",
        line_words=("현장", "안전", "수칙"),
        target_index=1,
        replacement="보안",
    ),
    ScanFixtureSpec(
        fid="12_photo_dark_latin_headline_yellow_bold_jpeg",
        bg_kind="photo_warm",
        ink_rgb=(252, 216, 64),
        size_pt=26.0,
        bold=True,
        script="latin",
        encoding="jpeg",
        line_words=("NIGHT", "SHIFT"),
        target_index=1,
        replacement="WATCH",
    ),
    ScanFixtureSpec(
        fid="13_light_paper_ko_body_black_regular_jpeg",
        bg_kind="light_paper",
        ink_rgb=(24, 24, 26),
        size_pt=13.0,
        bold=False,
        script="ko",
        encoding="jpeg",
        line_words=("신청인", "홍길동", "확인"),
        target_index=1,
        replacement="김철수",
    ),
    ScanFixtureSpec(
        fid="14_light_paper_latin_headline_black_bold",
        bg_kind="light_paper_clean",
        ink_rgb=(18, 18, 20),
        size_pt=24.0,
        bold=True,
        script="latin",
        encoding="flate",
        line_words=("FINAL", "REPORT"),
        target_index=1,
        replacement="REVIEW",
    ),
)


def _make_background(kind: str, w: int, h: int) -> np.ndarray:
    """Create a deterministic synthetic RGB background image."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if kind == "black":
        bg = np.full((h, w, 3), (9, 9, 10), dtype=np.uint8)
    elif kind == "navy":
        bg = np.full((h, w, 3), (14, 24, 58), dtype=np.uint8)
    elif kind == "burgundy":
        bg = np.full((h, w, 3), (88, 18, 34), dtype=np.uint8)
    elif kind == "teal":
        bg = np.full((h, w, 3), (14, 72, 78), dtype=np.uint8)
    elif kind == "striped_dark":
        stripe = (((xx.astype(np.int32) + yy.astype(np.int32)) % 36) < 8)[..., None]
        bg = np.where(stripe, np.array([48, 52, 60], np.uint8), np.array([16, 18, 22], np.uint8))
    elif kind == "gradient_v":
        t = (yy / max(h - 1, 1))[..., None]
        c0 = np.array([10.0, 14.0, 32.0], np.float32)
        c1 = np.array([62.0, 22.0, 78.0], np.float32)
        bg = np.rint(c0 * (1.0 - t) + c1 * t).clip(0, 255).astype(np.uint8)
    elif kind == "gradient_h":
        t = (xx / max(w - 1, 1))[..., None]
        c0 = np.array([14.0, 26.0, 50.0], np.float32)
        c1 = np.array([44.0, 66.0, 96.0], np.float32)
        bg = np.rint(c0 * (1.0 - t) + c1 * t).clip(0, 255).astype(np.uint8)
    elif kind == "photo_night":
        # Procedural dark landscape photo: sky gradient + rolling ridges + smooth bokeh clouds.
        rng = np.random.default_rng(1611)
        nx = xx / max(w, 1)
        ny = yy / max(h, 1)
        r = 16.0 + 26.0 * ny + 14.0 * np.sin(5.5 * nx + 2.1 * ny) + 9.0 * np.cos(13.0 * nx - 7.0 * ny)
        g = 24.0 + 30.0 * ny + 16.0 * np.cos(4.2 * nx + 3.7 * ny) + 8.0 * np.sin(11.0 * ny + 5.0 * nx)
        b = 42.0 + 34.0 * (1.0 - ny) + 18.0 * np.sin(6.0 * nx - 3.0 * ny) + 10.0 * np.cos(9.5 * nx + 8.0 * ny)
        # Add smooth low-res textured noise (photographic surface variation).
        small = rng.normal(0.0, 10.0, (max(8, h // 12), max(8, w // 12), 3)).astype(np.float32)
        tex = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
        bg = np.rint(np.stack([r, g, b], axis=2) + tex).clip(6, 118).astype(np.uint8)
    elif kind == "photo_warm":
        rng = np.random.default_rng(1612)
        nx = xx / max(w, 1)
        ny = yy / max(h, 1)
        r = 46.0 + 28.0 * np.sin(4.5 * nx + 3.0 * ny) + 12.0 * np.cos(12.0 * nx + 6.0 * ny)
        g = 30.0 + 20.0 * np.cos(5.0 * nx - 2.5 * ny) + 10.0 * np.sin(10.0 * nx + 9.0 * ny)
        b = 24.0 + 18.0 * np.sin(3.5 * nx + 5.5 * ny) + 8.0 * np.cos(14.0 * ny - 4.0 * nx)
        small = rng.normal(0.0, 9.0, (max(8, h // 10), max(8, w // 10), 3)).astype(np.float32)
        tex = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
        bg = np.rint(np.stack([r, g, b], axis=2) + tex).clip(8, 115).astype(np.uint8)
    elif kind == "light_paper":
        rng = np.random.default_rng(1613)
        noise = rng.normal(0.0, 2.2, (h, w, 3)).astype(np.float32)
        base = np.array([248.0, 246.0, 242.0], np.float32)
        bg = np.rint(base + noise).clip(232, 255).astype(np.uint8)
    elif kind == "light_paper_clean":
        bg = np.full((h, w, 3), (250, 250, 248), dtype=np.uint8)
    else:
        raise ValueError(f"unknown bg_kind: {kind}")
    return bg


def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    arr = np.clip(np.asarray(rgb, dtype=np.float32).reshape(1, 1, 3) / 255.0, 0.0, 1.0)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2Lab)[0, 0]


def _delta_e(rgb_a: np.ndarray, rgb_b: np.ndarray) -> float:
    return float(np.linalg.norm(_rgb_to_lab(rgb_a) - _rgb_to_lab(rgb_b)))


def _measure_word_against_bg(
    img_rgb: np.ndarray,
    bg_rgb: np.ndarray,
    box_px: tuple[int, int, int, int],
) -> dict[str, object]:
    x0, y0, x1, y1 = box_px
    sub = img_rgb[y0:y1, x0:x1].astype(np.float32)
    bg = bg_rgb[y0:y1, x0:x1].astype(np.float32)
    diff = np.max(np.abs(sub - bg), axis=2)
    nz = diff[diff > 18.0]
    assert nz.size >= 8, f"no ink found in box {box_px}"
    peak = float(np.percentile(nz, 92))
    mask = diff > max(22.0, 0.35 * peak)
    ys, xs = np.nonzero(mask)
    assert ys.size >= 8, f"mask empty in box {box_px}"
    sw = clone_edit._measure_stroke_width(diff * mask, peak=peak)
    ink = clone_edit._sample_core_ink(sub, diff, mask, stroke_w_hint=sw)
    return {
        "h": int(ys.max() - ys.min() + 1),
        "w": int(xs.max() - xs.min() + 1),
        "y0": y0 + int(ys.min()),
        "y1": y0 + int(ys.max() + 1),
        "x0": x0 + int(xs.min()),
        "x1": x0 + int(xs.max() + 1),
        "sw": float(sw),
        "ink": ink,
        "peak": peak,
        "mask": mask,
        "diff": diff,
    }


def build_scan_fixture(
    spec: ScanFixtureSpec,
    out_pdf: Path,
) -> dict[str, object]:
    """Generate one synthetic image-only + invisible OCR PDF fixture and return ground-truth metadata."""
    scale = spec.dpi / 72.0
    if spec.size_pt >= 50.0:
        w_pt, h_pt = 640.0, 260.0
    elif spec.size_pt >= 22.0:
        w_pt, h_pt = 520.0, 200.0
    else:
        w_pt, h_pt = 420.0, 150.0
    W, H = int(round(w_pt * scale)), int(round(h_pt * scale))
    # Align JPEG dimensions to 16 px so MCU bounds match cleanly.
    if spec.encoding == "jpeg":
        W = ((W + 15) // 16) * 16
        H = ((H + 15) // 16) * 16
        w_pt = W / scale
        h_pt = H / scale

    bg_clean = _make_background(spec.bg_kind, W, H)
    im = Image.fromarray(bg_clean.copy())
    draw = ImageDraw.Draw(im)

    # Always render fixture text with NanumGothic-Regular + optional stroke_width so fixtures are
    # 100% deterministic across both system and bundled-only font modes.
    sans_chain = fonts.resolve("", "sans")
    size_px = max(12, int(round(spec.size_pt * scale)))
    pil_f = ImageFont.truetype(fonts._source(sans_chain.primary), size_px)
    if spec.heavy:
        draw_sw = max(3, int(round(size_px * 0.055)))
    elif spec.bold:
        draw_sw = max(1, int(round(size_px * 0.028)))
    else:
        draw_sw = 0

    base_y = int(round(H * 0.62))
    cur_x = int(round(W * 0.08))
    word_gap = max(12, int(round(size_px * 0.42)))
    word_boxes_px: list[tuple[int, int, int, int]] = []
    word_rects_pt: list[pymupdf.Rect] = []

    for word in spec.line_words:
        kw = {"font": pil_f, "anchor": "ls"}
        if draw_sw > 0:
            kw["stroke_width"] = draw_sw
        bb = draw.textbbox((cur_x, base_y), word, **kw)
        draw_kw = dict(kw, fill=spec.ink_rgb)
        if draw_sw > 0:
            draw_kw["stroke_fill"] = spec.ink_rgb
        draw.text((cur_x, base_y), word, **draw_kw)
        bx0, by0, bx1, by1 = int(bb[0]), int(bb[1]), int(bb[2]), int(bb[3])
        word_boxes_px.append((bx0, by0, bx1, by1))
        word_rects_pt.append(
            pymupdf.Rect(bx0 / scale, by0 / scale, bx1 / scale, by1 / scale)
        )
        cur_x = bx1 + word_gap

    before_rgb = np.asarray(im, dtype=np.uint8)
    with pymupdf.open() as doc:
        page = doc.new_page(width=w_pt, height=h_pt)
        xobj = overlay.make_image_xobject(
            doc,
            before_rgb,
            colorspace="/DeviceRGB",
            encoding=spec.encoding,
            jpeg={"quality": 92} if spec.encoding == "jpeg" else None,
        )
        overlay.place_image(doc, page, xobj, pymupdf.Matrix(w_pt, 0, 0, h_pt, 0, 0))
        # Embed invisible render-mode-3 OCR layer for every word on the line.
        for word, w_rect in zip(spec.line_words, word_rects_pt):
            overlay.insert_hidden_text(page, w_rect, word, render_mode=3)
        doc.save(out_pdf)

    # Decode exact stored pixels (important for JPEG DCT where input has compression quantization).
    with pymupdf.open(out_pdf) as doc:
        p = clone_edit.placements(doc[0])[0]
        stored_before = overlay.decode_pixels(doc, p.xref)

    return {
        "spec": spec,
        "pdf": out_pdf,
        "scale": scale,
        "w_pt": w_pt,
        "h_pt": h_pt,
        "bg_clean": bg_clean,
        "before_rgb": stored_before,
        "word_boxes_px": word_boxes_px,
        "word_rects_pt": word_rects_pt,
    }


def evaluate_fixture_edit(
    fixture: dict[str, object],
    out_pdf: Path,
) -> dict[str, object]:
    """Run clone_edit.edit_printed on one fixture and return all quantitative metrics."""
    spec: ScanFixtureSpec = fixture["spec"]  # type: ignore[assignment]
    src_pdf: Path = fixture["pdf"]  # type: ignore[assignment]
    scale: float = fixture["scale"]  # type: ignore[assignment]
    bg_clean: np.ndarray = fixture["bg_clean"]  # type: ignore[assignment]
    before_rgb: np.ndarray = fixture["before_rgb"]  # type: ignore[assignment]
    word_boxes_px: list[tuple[int, int, int, int]] = fixture["word_boxes_px"]  # type: ignore[assignment]
    word_rects_pt: list[pymupdf.Rect] = fixture["word_rects_pt"]  # type: ignore[assignment]

    tgt_idx = spec.target_index
    tgt_box_px = word_boxes_px[tgt_idx]
    pad_pt = max(1.5, 0.08 * spec.size_pt)
    tgt_rect = word_rects_pt[tgt_idx] + (-pad_pt, -pad_pt, pad_pt, pad_pt)
    H, W = before_rgb.shape[:2]

    rep = clone_edit.edit_printed(
        str(src_pdf),
        str(out_pdf),
        1,
        tgt_rect,
        spec.replacement,
        ocr=False,
        reflow=False,
    )

    with pymupdf.open(out_pdf) as doc:
        pg = doc[0]
        p = clone_edit.placements(pg)[0]
        if spec.encoding == "jpeg":
            pix = pg.get_pixmap(matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csRGB)
            after_rgb = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
        else:
            after_rgb = overlay.decode_pixels(doc, p.xref)
        page_text = pg.get_text()
        xmp = doc.get_xml_metadata() or ""

    # Measure original & replacement word ink against clean ground-truth background.
    pad_m = max(6, int(round(0.22 * (tgt_box_px[3] - tgt_box_px[1]))))
    aff_rect = pymupdf.Rect(rep.get("affected_rect") or rep["rect"])
    ax0 = max(0, int(math.floor(aff_rect.x0 * scale)))
    ay0 = max(0, int(math.floor(aff_rect.y0 * scale)))
    ax1 = min(W, int(math.ceil(aff_rect.x1 * scale)))
    ay1 = min(H, int(math.ceil(aff_rect.y1 * scale)))

    mx0 = max(0, min(tgt_box_px[0], ax0) - 4)
    my0 = max(0, min(tgt_box_px[1], ay0) - pad_m)
    mx1 = min(W, max(tgt_box_px[2], ax1) + 4)
    my1 = min(H, max(tgt_box_px[3], ay1) + pad_m)
    # Clamp measurement window so it never enters adjacent words.
    if tgt_idx > 0:
        mx0 = max(mx0, word_boxes_px[tgt_idx - 1][2] + 2)
    if tgt_idx + 1 < len(word_boxes_px):
        mx1 = min(mx1, word_boxes_px[tgt_idx + 1][0] - 2)

    mb = _measure_word_against_bg(before_rgb, bg_clean, (mx0, my0, mx1, my1))
    ma = _measure_word_against_bg(after_rgb, bg_clean, (mx0, my0, mx1, my1))

    # Measure neighbor height on the same line when present.
    neighbor_hs: list[int] = []
    for i, nb in enumerate(word_boxes_px):
        if i == tgt_idx:
            continue
        nm = _measure_word_against_bg(
            before_rgb,
            bg_clean,
            (max(0, nb[0] - 2), max(0, nb[1] - 4), min(W, nb[2] + 2), min(H, nb[3] + 4)),
        )
        neighbor_hs.append(int(nm["h"]))

    # Residual old-ink pixel count strictly outside the new glyph mask (2-px AA halo).
    old_mask: np.ndarray = mb["mask"]  # type: ignore[assignment]
    new_mask: np.ndarray = ma["mask"]  # type: ignore[assignment]
    new_dil = cv2.dilate(new_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    check_zone = old_mask & ~new_dil
    sub_after = after_rgb[my0:my1, mx0:mx1].astype(np.float32)
    sub_bg = bg_clean[my0:my1, mx0:mx1].astype(np.float32)
    ink_vec = np.asarray(mb["ink"], dtype=np.float32) - np.median(sub_bg.reshape(-1, 3), axis=0)
    ink_norm = max(float(np.linalg.norm(ink_vec)), 1.0)
    # A pixel is residual old ink only if it differs noticeably from clean bg AND leans toward old ink.
    after_diff_max = np.max(np.abs(sub_after - sub_bg), axis=2)
    proj = np.sum((sub_after - sub_bg) * ink_vec[None, None, :], axis=2) / (ink_norm * ink_norm)
    is_photo = spec.bg_kind.startswith("photo_")
    res_thr = max(48.0, 0.35 * float(mb["peak"])) if is_photo else max(30.0, 0.22 * float(mb["peak"]))
    residual_mask = check_zone & (after_diff_max > res_thr) & (proj > 0.32)
    residual_old_px = int(residual_mask.sum())

    # Outside-MCU pixel locality check: exact 0 changed pixels outside target (or 16-px MCU grid for JPEG).
    if spec.encoding == "jpeg":
        ox0 = (ax0 // 16) * 16
        oy0 = (ay0 // 16) * 16
        ox1 = min(W, ((ax1 + 15) // 16) * 16)
        oy1 = min(H, ((ay1 + 15) // 16) * 16)
    else:
        ox0, oy0, ox1, oy1 = ax0, ay0, ax1, ay1
    outside = np.ones((H, W), dtype=bool)
    outside[oy0:oy1, ox0:ox1] = False
    outside_changed_px = int(np.any(after_rgb != before_rgb, axis=2)[outside].sum())

    height_err_pct = (int(ma["h"]) - int(mb["h"])) / float(mb["h"]) * 100.0
    stroke_err_pct = (float(ma["sw"]) - float(mb["sw"])) / float(mb["sw"]) * 100.0
    baseline_dy_px = int(ma["y1"]) - int(mb["y1"])
    delta_e = _delta_e(ma["ink"], mb["ink"])  # type: ignore[arg-type]

    neighbor_err_pct = None
    if neighbor_hs:
        nb_med = float(np.median(neighbor_hs))
        neighbor_err_pct = (int(ma["h"]) - nb_med) / nb_med * 100.0

    return {
        "fid": spec.fid,
        "bg_kind": spec.bg_kind,
        "encoding": spec.encoding,
        "size_pt": spec.size_pt,
        "bold": spec.bold,
        "script": spec.script,
        "old_word": spec.line_words[tgt_idx],
        "new_word": spec.replacement,
        "orig_h": int(mb["h"]),
        "new_h": int(ma["h"]),
        "height_err_pct": height_err_pct,
        "neighbor_err_pct": neighbor_err_pct,
        "orig_sw": float(mb["sw"]),
        "new_sw": float(ma["sw"]),
        "stroke_err_pct": stroke_err_pct,
        "baseline_dy_px": baseline_dy_px,
        "delta_e": delta_e,
        "orig_ink": np.asarray(mb["ink"]).round(1).tolist(),
        "new_ink": np.asarray(ma["ink"]).round(1).tolist(),
        "residual_old_px": residual_old_px,
        "outside_changed_px": outside_changed_px,
        "new_word_searchable": spec.replacement in page_text,
        "old_word_gone": spec.line_words[tgt_idx] not in page_text,
        "neighbors_intact": all(
            w in page_text for i, w in enumerate(spec.line_words) if i != tgt_idx
        ),
        "byte_prefix_ok": out_pdf.read_bytes().startswith(src_pdf.read_bytes()),
        "xmp_ok": "edit-printed" in xmp,
        "report": rep,
        "before_rgb": before_rgb,
        "after_rgb": after_rgb,
        "crop_box": (
            max(0, min(b[0] for b in word_boxes_px) - 24),
            max(0, min(b[1] for b in word_boxes_px) - 24),
            min(W, max(b[2] for b in word_boxes_px) + 24),
            min(H, max(b[3] for b in word_boxes_px) + 24),
        ),
    }


@pytest.mark.parametrize("spec", FIXTURES, ids=lambda s: s.fid)
def test_fixr16_any_polarity_and_background_matrix(tmp_path: Path, spec: ScanFixtureSpec):
    """Every synthetic dark/colored/gradient/striped/photo/light-paper scan fixture must pass
    strict color (dE < 12), height (+-8%), stroke (+-20%), baseline, zero residual old-ink,
    zero outside-MCU change, hidden-text update, and incremental-save checks."""
    src_pdf = tmp_path / f"{spec.fid}.pdf"
    dst_pdf = tmp_path / f"{spec.fid}_edited.pdf"
    fixture = build_scan_fixture(spec, src_pdf)
    m = evaluate_fixture_edit(fixture, dst_pdf)

    assert m["report"].get("status") != "no_room", m["report"]
    assert m["delta_e"] < 12.0, f"{spec.fid}: ink dE={m['delta_e']:.2f} ({m['orig_ink']} -> {m['new_ink']})"
    assert abs(m["height_err_pct"]) <= 8.0, (
        f"{spec.fid}: height {m['orig_h']} -> {m['new_h']} ({m['height_err_pct']:+.1f}%)"
    )
    if m["neighbor_err_pct"] is not None:
        assert abs(m["neighbor_err_pct"]) <= 8.0, (
            f"{spec.fid}: height vs neighbor ({m['neighbor_err_pct']:+.1f}%)"
        )
    assert abs(m["stroke_err_pct"]) <= 20.0, (
        f"{spec.fid}: stroke {m['orig_sw']:.2f} -> {m['new_sw']:.2f} ({m['stroke_err_pct']:+.1f}%)"
    )
    max_base_dy = max(3, int(round(0.06 * m["orig_h"])))
    assert abs(m["baseline_dy_px"]) <= max_base_dy, (
        f"{spec.fid}: baseline_dy={m['baseline_dy_px']:+d}px (limit +-{max_base_dy}px)"
    )
    assert m["residual_old_px"] == 0, f"{spec.fid}: {m['residual_old_px']} residual old-ink pixels left"
    assert m["outside_changed_px"] == 0, (
        f"{spec.fid}: {m['outside_changed_px']} pixels changed outside MCU-expanded target"
    )
    assert m["new_word_searchable"], f"{spec.fid}: new word {spec.replacement!r} missing from hidden text layer"
    assert m["old_word_gone"], f"{spec.fid}: old word still present in hidden text layer"
    assert m["neighbors_intact"], f"{spec.fid}: neighbor words damaged in hidden text layer"
    assert m["byte_prefix_ok"], f"{spec.fid}: incremental byte prefix broken"
    assert m["xmp_ok"], f"{spec.fid}: XMP edit-printed provenance missing"


def test_fixr16_dark_slide_same_line_long_replacement_cascade(tmp_path: Path):
    """Long replacements on dark slides stay single-line (no wrapping) and follow:
    free space right -> spacing -> condense >= 70% -> size >= 85% without touching neighbors."""
    spec = ScanFixtureSpec(
        fid="dark_cascade",
        bg_kind="black",
        ink_rgb=(255, 255, 255),
        size_pt=26.0,
        bold=True,
        script="ko",
        encoding="flate",
        line_words=("개인정보", "유출", "전환"),
        target_index=2,
        replacement="전환추진",
    )
    src_pdf = tmp_path / "dark_cascade.pdf"
    fixture = build_scan_fixture(spec, src_pdf)
    scale: float = fixture["scale"]  # type: ignore[assignment]
    word_rects: list[pymupdf.Rect] = fixture["word_rects_pt"]  # type: ignore[assignment]
    word_boxes_px: list[tuple[int, int, int, int]] = fixture["word_boxes_px"]  # type: ignore[assignment]
    before_rgb: np.ndarray = fixture["before_rgb"]  # type: ignore[assignment]
    bg_clean: np.ndarray = fixture["bg_clean"]  # type: ignore[assignment]
    H, W = before_rgb.shape[:2]

    # Case A: open dark panel to the right of '전환' -> expands right at 100% width & 100% height!
    dst_open = tmp_path / "dark_open.pdf"
    r_open = word_rects[2] + (-2.0, -2.0, 2.0, 2.0)
    rep_open = clone_edit.edit_printed(
        str(src_pdf), str(dst_open), 1, r_open, "전환추진", ocr=False, reflow=True,
    )
    assert rep_open.get("status") != "no_room"
    assert rep_open["scale_x"] == 1.0
    assert rep_open["size_scale"] == 1.0
    aff_open = pymupdf.Rect(rep_open.get("affected_rect") or rep_open["rect"])
    assert aff_open.x1 > r_open.x1 + 10.0  # expanded into free space right
    with pymupdf.open(dst_open) as doc:
        after_open = overlay.decode_pixels(doc, clone_edit.placements(doc[0])[0].xref)
        assert "전환추진" in doc[0].get_text() and "유출" in doc[0].get_text()
    # Same-line height check (no wrapping into 2 lines!).
    ax0, ay0 = max(0, int(math.floor(aff_open.x0 * scale))), max(0, int(math.floor(aff_open.y0 * scale)))
    ax1, ay1 = min(W, int(math.ceil(aff_open.x1 * scale))), min(H, int(math.ceil(aff_open.y1 * scale)))
    orig_m = _measure_word_against_bg(before_rgb, bg_clean, word_boxes_px[2])
    new_m = _measure_word_against_bg(after_open, bg_clean, (ax0, max(0, ay0 - 6), ax1, min(H, ay1 + 6)))
    assert abs(int(new_m["h"]) - int(orig_m["h"])) / float(orig_m["h"]) <= 0.08
    # Neighbor '유출' untouched.
    nb = word_boxes_px[1]
    np.testing.assert_array_equal(after_open[nb[1]:nb[3], nb[0]:nb[2]], before_rgb[nb[1]:nb[3], nb[0]:nb[2]])

    # Case B1 (open dark panel): mid-line '유출' -> '보안책' pushes '전환' right into free space at 100% scale!
    dst_push = tmp_path / "dark_push.pdf"
    r_mid = word_rects[1] + (-2.0, -2.0, 2.0, 2.0)
    rep_push = clone_edit.edit_printed(
        str(src_pdf), str(dst_push), 1, r_mid, "보안책", ocr=False, reflow=True,
    )
    assert rep_push.get("status") != "no_room"
    assert rep_push["scale_x"] == 1.0
    assert rep_push["size_scale"] == 1.0
    assert rep_push.get("clusters_shifted", 0) >= 1
    with pymupdf.open(dst_push) as doc:
        after_push = overlay.decode_pixels(doc, clone_edit.placements(doc[0])[0].xref)
        txt = doc[0].get_text()
        assert "보안책" in txt and "개인정보" in txt and "전환" in txt and "유출" not in txt
    # Left neighbor '개인정보' stays pixel-identical.
    nb0 = word_boxes_px[0]
    np.testing.assert_array_equal(after_push[nb0[1]:nb0[3], nb0[0]:nb0[2]], before_rgb[nb0[1]:nb0[3], nb0[0]:nb0[2]])

    # Case B2 (genuinely boxed dark panel with bright vertical panel edge right after '전환'):
    # no room to shift -> condense >= 70%, size >= 85%, both neighbors stay pixel-identical!
    boxed_pdf = tmp_path / "dark_boxed.pdf"
    boxed_rgb = before_rgb.copy()
    edge_x = min(W - 1, word_boxes_px[2][2] + 8)
    boxed_rgb[:, edge_x:] = (235, 235, 238)
    # Bound both ends of the run. A right edge alone leaves the prefix free to move left.
    boxed_rgb[:, :max(0, word_boxes_px[0][0] - 8)] = (235, 235, 238)
    with pymupdf.open(src_pdf) as d_box:
        pl_b = clone_edit.placements(d_box[0])[0]
        overlay.reencode_in_place(d_box, pl_b.xref, boxed_rgb)
        d_box.save(boxed_pdf)
    dst_tight = tmp_path / "dark_tight.pdf"
    rep_tight = clone_edit.edit_printed(
        str(boxed_pdf), str(dst_tight), 1, r_mid, "보안책", ocr=False, reflow=True,
    )
    assert rep_tight.get("status") != "no_room"
    assert clone_edit.MIN_CONDENSE_X <= rep_tight["scale_x"] <= 1.0
    assert clone_edit.MIN_SIZE_SCALE <= rep_tight["size_scale"] <= 1.0
    with pymupdf.open(dst_tight) as doc:
        after_tight = overlay.decode_pixels(doc, clone_edit.placements(doc[0])[0].xref)
        txt = doc[0].get_text()
        assert "보안책" in txt and "개인정보" in txt and "전환" in txt and "유출" not in txt
    # Both neighbors ('개인정보' and '전환') and the bright panel past edge_x must be pixel-identical.
    for nb_i in (0, 2):
        nb = word_boxes_px[nb_i]
        np.testing.assert_array_equal(
            after_tight[nb[1]:nb[3], nb[0]:nb[2]],
            boxed_rgb[nb[1]:nb[3], nb[0]:nb[2]],
        )
    np.testing.assert_array_equal(after_tight[:, edge_x:], boxed_rgb[:, edge_x:])


def test_fixr16_ocr_dark_slide_polarity_and_stacked_hangul(monkeypatch):
    """ocr._strip_ink_mask, _refine_word_boxes_to_ink, _fallback_ink_mask, and
    web/ocr_bridge._paper_border_color must handle dark/colored slides cleanly while
    still rejecting blank/low-contrast dark book covers."""
    sans_chain = fonts.resolve("", "sans")
    fnt = ImageFont.truetype(fonts._source(sans_chain.primary), 42)

    # 1. Dark slide with stacked Hangul ('유출') and sibling ('보안'):
    #    _refine_word_boxes_to_ink must preserve BOTH upper and lower Hangul jamo tiers!
    canvas = Image.new("RGB", (460, 120), (10, 10, 12))
    draw = ImageDraw.Draw(canvas)
    bb1 = draw.textbbox((40, 82), "유출", font=fnt, anchor="ls", stroke_width=1)
    draw.text((40, 82), "유출", font=fnt, fill=(255, 255, 255), anchor="ls", stroke_width=1, stroke_fill=(255, 255, 255))
    bb2 = draw.textbbox((160, 82), "보안", font=fnt, anchor="ls", stroke_width=1)
    draw.text((160, 82), "보안", font=fnt, fill=(255, 255, 255), anchor="ls", stroke_width=1, stroke_fill=(255, 255, 255))
    bgr = cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)

    line_quad = np.array(
        [[bb1[0] - 4, bb1[1] - 4], [bb2[2] + 4, bb1[1] - 4], [bb2[2] + 4, bb1[3] + 4], [bb1[0] - 4, bb1[3] + 4]],
        dtype=np.float32,
    )
    # Give slightly loose / shifted initial boxes and verify ink-refinement snaps tightly WITHOUT chopping top jamo.
    tokens = [
        (float(bb1[0] - 8), float(bb1[1] - 4), float(bb1[2] + 6), float(bb1[3] + 4), "유출"),
        (float(bb2[0] - 6), float(bb2[1] - 4), float(bb2[2] + 8), float(bb2[3] + 4), "보안"),
    ]
    refined = ocr._refine_word_boxes_to_ink(bgr, line_quad, tokens)
    assert len(refined) == 2
    r_yu = refined[0]
    assert abs(r_yu[0] - bb1[0]) <= 3.0
    assert abs(r_yu[2] - bb1[2]) <= 3.0
    assert abs(r_yu[1] - bb1[1]) <= 3.0, f"top jamo clipped: refined y0={r_yu[1]} vs true {bb1[1]}"
    assert abs(r_yu[3] - bb1[3]) <= 3.0

    # 2. _fallback_ink_mask detects crisp white-on-dark and yellow-on-navy text,
    #    but returns None on solid black cover and low-contrast dark cloth cover.
    assert ocr._fallback_ink_mask(bgr) is not None
    navy = Image.new("RGB", (260, 80), (14, 24, 58))
    ImageDraw.Draw(navy).text((40, 56), "GUARD", font=fnt, fill=(252, 214, 54), anchor="ls")
    assert ocr._fallback_ink_mask(cv2.cvtColor(np.asarray(navy), cv2.COLOR_RGB2BGR)) is not None

    solid_dark = np.full((80, 200, 3), 12, dtype=np.uint8)
    assert ocr._fallback_ink_mask(solid_dark) is None
    cloth = np.full((120, 240, 3), (34, 31, 29), dtype=np.uint8)
    cloth[40:80, 60:180] = (62, 58, 54)
    assert ocr._fallback_ink_mask(cloth) is None

    # 3. web/ocr_bridge._paper_border_color picks dark median even when white text touches border.
    fake_js = types.ModuleType("js")
    fake_js.run_ocr_model = None
    monkeypatch.setitem(sys.modules, "js", fake_js)
    spec = importlib.util.spec_from_file_location("test_ocr_bridge_fixr16", ROOT / "web" / "ocr_bridge.py")
    assert spec and spec.loader
    bridge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bridge)
    dark_crop = np.full((40, 120, 3), (10, 12, 16), dtype=np.uint8)
    dark_crop[0, :35] = 255  # 12% white text touching top border
    border_col = bridge._paper_border_color(dark_crop)
    assert max(border_col) <= 20, f"expected dark median border, got {border_col}"


def test_fixr16_bundled_font_mode_weight_synthesis(tmp_path: Path, monkeypatch):
    """Even when restricted strictly to bundled Regular-only fonts (PDF_PATCH_FONT_DIRS),
    bold dark-slide Korean and heavy Latin edits must match height (+-8%) and stroke (+-20%)."""
    monkeypatch.setenv("PDF_PATCH_FONT_DIRS", str(ROOT / "src" / "pdf_patch" / "assets" / "fonts"))
    for spec in (FIXTURES[0], FIXTURES[2], FIXTURES[7], FIXTURES[10]):
        src_pdf = tmp_path / f"bundled_{spec.fid}.pdf"
        dst_pdf = tmp_path / f"bundled_{spec.fid}_out.pdf"
        fixture = build_scan_fixture(spec, src_pdf)
        m = evaluate_fixture_edit(fixture, dst_pdf)
        assert m["delta_e"] < 12.0, f"bundled {spec.fid}: dE={m['delta_e']:.2f}"
        assert abs(m["height_err_pct"]) <= 8.0, f"bundled {spec.fid}: dh={m['height_err_pct']:+.1f}%"
        assert abs(m["stroke_err_pct"]) <= 20.0, f"bundled {spec.fid}: dsw={m['stroke_err_pct']:+.1f}%"
        assert m["residual_old_px"] == 0, f"bundled {spec.fid}: residual={m['residual_old_px']}"
        assert m["outside_changed_px"] == 0, f"bundled {spec.fid}: outside={m['outside_changed_px']}"
