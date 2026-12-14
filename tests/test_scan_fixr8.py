"""Synthetic regression tests for FIXR8 (SCAN round 5).

100% synthetic — never reads corpus/ or out/. Covers:
1. ocr.py word splitting (ASCII gaps, ink-confirmed horizontal/vertical splits,
   ink-verified vertical gap guard against skipped syllables) and dust/border/bleed
   filtering + vertical contiguous-syllable closure in _refine_word_boxes_to_ink.
2. web/ocr_bridge.py 1-step CTC spike expansion, low-scale _page_image retry with
   pixel offset mapping, and center-containing box priority under _REGION_MAX_BOXES.
3. clone_edit.py unstaged JPX (opaque MRC background & masked foreground) Form XObject
   isolation, cross-page shared JPX isolation, and dropped-leading-glyph line-shift guard.
4. scan.js & web/worker.js: best-match hit(p), pickRecognizedWord multi-char clamp +
   vertical column fallback, visible inline <progress> during targets() and readRegion()
   within < 1 s in both editions, hover prefetch, and preemptible /api/words?prefetch=1.
"""
from __future__ import annotations

import asyncio
import importlib.util
import io
import json
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pymupdf
import pytest
from PIL import Image, ImageDraw, ImageFont

from pdf_patch import clone_edit, fonts, ocr, overlay, provenance, reflow

ROOT = Path(__file__).resolve().parents[1]


def _pil_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    chain = fonts.resolve("", "sans")
    try:
        return ImageFont.truetype(chain.primary, size)
    except OSError:
        return ImageFont.load_default()


def _make_scan_pdf(path: Path, img: Image.Image, *, page_w: float, page_h: float, fmt: str = "PNG") -> Path:
    buf = io.BytesIO()
    if fmt == "JPEG2000":
        img.save(buf, format="JPEG2000")
    elif fmt == "JPEG":
        img.save(buf, format="JPEG", quality=92)
    else:
        img.save(buf, format="PNG")
    with pymupdf.open() as doc:
        pg = doc.new_page(width=page_w, height=page_h)
        pg.insert_image(pg.rect, stream=buf.getvalue())
        doc.save(str(path))
    return path


def _make_mrc_jpx_pdf(
    path: Path,
    bg_img: Image.Image,
    fg_img: Image.Image,
    mask_arr: np.ndarray,
    *,
    page_w: float,
    page_h: float,
    pages: int = 1,
) -> tuple[Path, int, int, int]:
    """Create a synthetic 2-layer MRC PDF with JPX background + JPX foreground + 1-bit /Mask."""
    bg_buf = io.BytesIO()
    bg_img.save(bg_buf, format="JPEG2000")
    fg_buf = io.BytesIO()
    fg_img.save(fg_buf, format="JPEG2000")

    mh, mw = mask_arr.shape
    # PDF ImageMask=true with /Decode [0 1]: 0 bit paints foreground, 1 bit is transparent.
    bits = np.packbits((mask_arr >= 128).astype(np.uint8), axis=1).tobytes()

    with pymupdf.open() as doc:
        bg_xref = overlay.new_stream_object(
            doc,
            f"<< /Type/XObject /Subtype/Image /Width {bg_img.width} /Height {bg_img.height} "
            "/ColorSpace/DeviceRGB /BitsPerComponent 8 >>",
            bg_buf.getvalue(),
            filter="/JPXDecode",
        )
        mask_xref = overlay.new_stream_object(
            doc,
            f"<< /Type/XObject /Subtype/Image /Width {mw} /Height {mh} "
            "/ImageMask true /BitsPerComponent 1 /Decode [0 1] >>",
            bits,
            compress=True,
        )
        fg_xref = overlay.new_stream_object(
            doc,
            f"<< /Type/XObject /Subtype/Image /Width {fg_img.width} /Height {fg_img.height} "
            f"/ColorSpace/DeviceRGB /BitsPerComponent 8 /Mask {mask_xref} 0 R >>",
            fg_buf.getvalue(),
            filter="/JPXDecode",
        )
        for _ in range(pages):
            pg = doc.new_page(width=page_w, height=page_h)
            doc.xref_set_key(
                pg.xref,
                "Resources",
                f"<< /XObject << /ImBg {bg_xref} 0 R /ImFg {fg_xref} 0 R >> >>",
            )
            content = (
                f"q {page_w:g} 0 0 {page_h:g} 0 0 cm /ImBg Do Q\n"
                f"q {page_w:g} 0 0 {page_h:g} 0 0 cm /ImFg Do Q\n"
            ).encode()
            c_xref = overlay.new_stream_object(doc, "<< >>", content, compress=True)
            doc.xref_set_key(pg.xref, "Contents", f"{c_xref} 0 R")
        doc.save(str(path))
    return path, bg_xref, fg_xref, mask_xref


def _run_node_module(script: str) -> dict:
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True, encoding="utf-8",
        timeout=30,
        check=True,
    )
    return json.loads(proc.stdout)


def _outside_changed_pixels(src: Path, dst: Path, allowed_rect: pymupdf.Rect, *, page_no: int = 1, pad_pt: float = 1.0) -> tuple[int, int]:
    scale = 2.0
    with pymupdf.open(str(src)) as d0, pymupdf.open(str(dst)) as d1:
        p0 = d0[page_no - 1].get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
        p1 = d1[page_no - 1].get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
    a0 = np.frombuffer(p0.samples, np.uint8).reshape(p0.height, p0.width, 3).astype(np.int16)
    a1 = np.frombuffer(p1.samples, np.uint8).reshape(p1.height, p1.width, 3).astype(np.int16)
    diff = np.any(np.abs(a0 - a1) > 12, axis=2)
    r = allowed_rect + (-pad_pt, -pad_pt, pad_pt, pad_pt)
    y0 = max(0, int(np.floor(r.y0 * scale)))
    y1 = min(diff.shape[0], int(np.ceil(r.y1 * scale)))
    x0 = max(0, int(np.floor(r.x0 * scale)))
    x1 = min(diff.shape[1], int(np.ceil(r.x1 * scale)))
    inside = int(diff[y0:y1, x0:x1].sum())
    mask = np.zeros_like(diff)
    mask[y0:y1, x0:x1] = True
    outside = int((diff & ~mask).sum())
    return inside, outside


# ---------------------------------------------------------------------------
# 1. OCR word splitting and ink refinement
# ---------------------------------------------------------------------------

def test_split_line_words_ascii_and_vertical_ink_verified():
    """Horizontal ASCII gaps split unspaced tokens; vertical gaps honor actual blank-paper ink."""
    # Horizontal unspaced ASCII gap >= 0.34 * lh ("BASIS&" -> "BASIS", "&")
    quad_h = [[10, 10], [210, 10], [210, 50], [10, 50]]  # lh = 40 -> 0.34*lh = 13.6
    xs = [(10, 28), (28, 46), (46, 64), (64, 82), (82, 100), (118, 138)]  # S->& gap = 18 >= 13.6
    citems_h = [(ch, 0.95, [[a, 10], [b, 10], [b, 50], [a, 50]]) for ch, (a, b) in zip("BASIS&", xs)]
    toks_h = [t[4] for t in ocr._split_line_words(quad_h, "BASIS&", citems_h)]
    assert toks_h == ["BASIS", "&"]

    # Normal intra-word kerning (< 0.34 * lh) stays joined ("Terms")
    xs_t = [(10, 26), (27, 42), (43, 55), (56, 78), (85, 100)]  # max gap = 7 < 13.6
    citems_t = [(ch, 0.95, [[a, 10], [b, 10], [b, 50], [a, 50]]) for ch, (a, b) in zip("Terms", xs_t)]
    assert [t[4] for t in ocr._split_line_words(quad_h, "Terms", citems_t)] == ["Terms"]

    # Vertical line with a real blank paper gap splits cleanly, while a gap filled with a
    # skipped syllable's ink does NOT falsely split.
    quad_v = [[20, 10], [60, 10], [60, 210], [20, 210]]  # lw = 40 -> v_gap_thresh = 12
    ys = [(10, 35), (37, 62), (90, 115), (117, 142)]  # gap 28 px between char 1 & 2
    citems_v = [(ch, 0.9, [[20, a], [60, a], [60, b], [20, b]]) for ch, (a, b) in zip("아서요족", ys)]

    # Blank paper in [62..90] -> splits into "아서", "요족"
    img_blank_gap = np.full((240, 100, 3), 248, dtype=np.uint8)
    for a, b in ys:
        img_blank_gap[a + 2:b - 2, 26:54] = 20
    toks_v_split = [t[4] for t in ocr._split_line_words(quad_v, "아서요족", citems_v, img_bgr=img_blank_gap)]
    assert toks_v_split == ["아서", "요족"]

    # Ink syllable sitting inside [65..87] (skipped by CTC) -> stays joined!
    img_filled_gap = img_blank_gap.copy()
    img_filled_gap[65:87, 26:54] = 20
    toks_v_join = [t[4] for t in ocr._split_line_words(quad_v, "아서요족", citems_v, img_bgr=img_filled_gap)]
    assert toks_v_join == ["아서요족"]


def test_refine_word_boxes_drops_dotted_border_specks_and_splits_ink_gutters():
    """_refine_word_boxes_to_ink ignores dotted borders, detached rule crumbs, dust specks,
    adjacent vertical column bleed, and performs ink-confirmed horizontal/vertical splits."""
    # 1) Dotted border above 5 letters ("UNDER") must not outvote the letters!
    img1 = np.full((90, 240, 3), 248, dtype=np.uint8)
    for idx in range(5):
        x0 = 30 + idx * 28
        img1[36:60, x0:x0 + 18] = 20
    # Add 25 tiny 2x2 dotted-border pixels above the letters
    for dx in range(25):
        px = 26 + dx * 6
        img1[22:24, px:px + 2] = 20
    # Add a 1-px dust speck below the letters
    img1[74:75, 90:92] = 20
    quad1 = [[24, 20], [176, 20], [176, 76], [24, 76]]
    ref1 = ocr._refine_word_boxes_to_ink(img1, quad1, [(26.0, 20.0, 174.0, 76.0, "UNDER")])
    assert len(ref1) == 1
    rx0, ry0, rx1, ry1, tok = ref1[0]
    assert tok == "UNDER"
    assert abs(rx0 - 30) <= 2 and abs(rx1 - 160) <= 2
    assert abs(ry0 - 36) <= 2 and abs(ry1 - 60) <= 2

    # 2) Detached horizontal rule fragment above a single connected word ("mark")
    img2 = np.full((90, 180, 3), 185, dtype=np.uint8)  # sepia paper
    img2[20:22, 20:160] = 40  # top border rule cleared by rule_rows
    img2[23:27, 45:88] = 40   # detached wide thin crumb
    # Draw connected italic/serif-like strokes spanning x=42..112, y=38..64 (not a full-span underline)
    for sx in (42, 54, 66, 78, 92, 106):
        img2[38:64, sx:sx + 6] = 35
    img2[56:60, 42:78] = 35
    img2[44:48, 72:112] = 35
    quad2 = [[38, 22], [116, 22], [116, 66], [38, 66]]
    ref2 = ocr._refine_word_boxes_to_ink(img2, quad2, [(40.0, 24.0, 114.0, 66.0, "mark")])
    assert len(ref2) == 1
    assert abs(ref2[0][0] - 42) <= 2 and abs(ref2[0][2] - 112) <= 2
    assert abs(ref2[0][1] - 38) <= 2 and abs(ref2[0][3] - 64) <= 2

    # 3) Ink-confirmed horizontal ASCII split ("EXLIBRIS" with 14-px white gutter between X and L)
    img3 = np.full((80, 260, 3), 248, dtype=np.uint8)
    glyph_xs = [(20, 36), (39, 55), (69, 85), (88, 95), (98, 114), (117, 133), (136, 143), (146, 162)]
    for gx0, gx1 in glyph_xs:
        img3[24:50, gx0:gx1] = 20
    quad3 = [[16, 10], [168, 10], [168, 64], [16, 64]]
    ref3 = ocr._refine_word_boxes_to_ink(img3, quad3, [(18.0, 12.0, 166.0, 62.0, "EXLIBRIS")])
    assert [r[4] for r in ref3] == ["EX", "LIBRIS"]
    assert abs(ref3[0][2] - 55) <= 2 and abs(ref3[1][0] - 69) <= 2

    # 4) Vertical token spanning a huge blank-paper gap ("가·생자합") splits cleanly,
    #    and vertical contiguous syllables inside [ly0, ly1] are absorbed without column bleed.
    img4 = np.full((260, 120, 3), 248, dtype=np.uint8)
    img4[20:42, 48:72] = 20  # "가"
    # 30 px blank vertical gap [42..72]
    for sy in (72, 98, 124, 150):
        img4[sy:sy + 22, 48:72] = 20  # "생자합니"
    # Adjacent left column bleed touching sx0
    img4[80:140, 24:36] = 20
    quad4 = [[42, 16], [78, 16], [78, 178], [42, 178]]
    ref4 = ocr._refine_word_boxes_to_ink(img4, quad4, [(44.0, 18.0, 76.0, 174.0, "가·생자합니")])
    assert len(ref4) == 2
    assert ref4[0][3] <= 44 and ref4[1][1] >= 70
    assert ref4[1][0] >= 46  # adjacent left column bleed excluded!

    # Contiguous leading vertical syllables dropped by CTC inside [ly0, ly1] get absorbed
    img5 = np.full((260, 100, 3), 248, dtype=np.uint8)
    for idx_s, sy in enumerate((24, 48, 72, 96, 120, 144)):  # 6 unbroken syllables, 5 px gaps
        dx = (idx_s % 2) * 2
        img5[sy:sy + 19, 36 + dx:58 + dx] = 20
        img5[sy + 5:sy + 14, 41 + dx:53 + dx] = 248
    quad5 = [[32, 20], [64, 20], [64, 170], [32, 170]]
    # Token only covers bottom 4 syllables [72..163], missing top 2 [24..67] inside quad5!
    ref5 = ocr._refine_word_boxes_to_ink(img5, quad5, [(34.0, 72.0, 62.0, 163.0, "하여야다")])
    assert len(ref5) == 1
    assert ref5[0][1] <= 26 and ref5[0][3] >= 161


# ---------------------------------------------------------------------------
# 2. web/ocr_bridge.py CTC spike expansion, low-scale retry, box priority
# ---------------------------------------------------------------------------

def test_web_ocr_bridge_ctc_spike_expansion_and_low_scale_retry(tmp_path: Path):
    """1-step CTC spikes expand around centers (no false Hangul split) and low-scale retry
    re-renders via _page_image with exact pixel offset mapping."""
    img = Image.new("RGB", (500, 300), (248, 248, 248))
    draw = ImageDraw.Draw(img)
    # Corner anchors keep _page_image full-page bounds; center ink represents target word.
    draw.rectangle([10, 10, 30, 28], fill=(25, 25, 25))
    draw.rectangle([470, 272, 490, 290], fill=(25, 25, 25))
    draw.rectangle([210, 130, 290, 170], fill=(25, 25, 25))
    pdf_path = _make_scan_pdf(tmp_path / "lowscale.pdf", img, page_w=250.0, page_h=150.0)

    det_shapes: list[tuple[int, int]] = []

    class FakeOut:
        def __init__(self, arr: np.ndarray):
            self._arr = arr

        def to_py(self) -> bytes:
            return self._arr.tobytes()

    async def fake_run(name, tensor, with_scores=False, with_spans=False):
        if name == "detector":
            _, _, h, w = tensor.shape
            det_shapes.append((w, h))
            prob = np.zeros((h, w), dtype=np.float32)
            # First (high-scale) call misses center; second (low-scale) call detects center!
            if len(det_shapes) == 1:
                prob[8:28, 8:60] = 0.9  # corner box only -> has_center == False
            else:
                cy, cx = h // 2, w // 2
                prob[cy - 10:cy + 10, cx - 28:cx + 28] = 0.9
            return FakeOut(prob)
        n = int(tensor.shape[0])
        total_steps = max(20, int(tensor.shape[3]) // 4)
        return json.dumps([["25X1A", [0.95] * 5, [["2", 0.95, 2, 3], ["5", 0.95, 5, 6], ["X", 0.95, 8, 9], ["1", 0.95, 11, 12], ["A", 0.95, 14, 15]], total_steps] for _ in range(n)])

    fake_js = types.ModuleType("js")
    fake_js.run_ocr_model = fake_run
    fake_js.ocr_should_preempt = lambda: False
    fake_js.report_ocr_progress = lambda *a: None
    prev_js = sys.modules.get("js")
    sys.modules["js"] = fake_js
    try:
        spec = importlib.util.spec_from_file_location("test_ocr_bridge_fixr8", ROOT / "web/ocr_bridge.py")
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # A) 1-step CTC spikes for "사기 방지를" must NOT falsely split "방지를"
        quad = [[60.0, 170.0], [270.0, 170.0], [270.0, 215.0], [60.0, 215.0]]
        spans = [("사", 0.95, 3, 4), ("기", 0.95, 8, 9), (" ", 0.95, 11, 12),
                 ("방", 0.95, 14, 15), ("지", 0.95, 20, 21), ("를", 0.95, 25, 26)]
        citems = mod._char_items_from_spans(quad, spans, 40, 27)
        toks = ocr._split_line_words(quad, "사기 방지를", citems)
        assert [t[4] for t in toks] == ["사기", "방지를"]

        # B) Unspaced ASCII spikes with a genuine 2x pitch word space STILL split cleanly
        quad_en = [[10.0, 10.0], [210.0, 10.0], [210.0, 40.0], [10.0, 40.0]]
        spans_en = [("B", 0.9, 1, 2), ("A", 0.9, 3, 4), ("S", 0.9, 5, 6), ("I", 0.9, 7, 8),
                    ("S", 0.9, 9, 10), ("&", 0.9, 16, 17)]
        citems_en = mod._char_items_from_spans(quad_en, spans_en, 24, 20)
        toks_en = ocr._split_line_words(quad_en, "BASIS&", citems_en)
        assert [t[4] for t in toks_en] == ["BASIS", "&"]

        # C) Low-scale retry triggers on center miss and detects center word
        with pymupdf.open(str(pdf_path)) as doc:
            words = asyncio.run(mod.recognize(doc[0], dpi=200, region=True))
        assert len(det_shapes) == 2
        assert det_shapes[1][0] < det_shapes[0][0]
        assert any(w[4] == "25X1A" and w[0] <= 125 <= w[2] and w[1] <= 75 <= w[3] for w in words)
    finally:
        if prev_js is None:
            sys.modules.pop("js", None)
        else:
            sys.modules["js"] = prev_js


# ---------------------------------------------------------------------------
# 3. clone_edit.py JPX isolation & leading-glyph line-shift guard
# ---------------------------------------------------------------------------

def test_clone_edit_isolates_unstaged_mrc_jpx_and_shared_pages(tmp_path: Path):
    """Editing an MRC JPX scan via clone_edit keeps original JPX bg & fg codestreams byte-identical,
    localizes pixel changes (0 px outside), preserves other shared pages, and keeps incremental prefix."""
    w_pt, h_pt = 300.0, 200.0
    bg_img = Image.new("RGB", (300, 200), (242, 238, 228))
    # Put faint shadow ink under the word in the JPX background so _erase_mrc_backgrounds dirties bg_xref!
    bg_draw = ImageDraw.Draw(bg_img)
    bg_draw.rectangle([38, 68, 122, 92], fill=(160, 155, 145))
    # Bright foreground JPX so clone_edit also darkens fg_xref under newly pasted glyphs!
    fg_img = Image.new("RGB", (300, 200), (210, 205, 200))

    # Draw crisp word "HELLO" into the 1-bit MRC mask (0 = foreground ink, 255 = transparent paper)
    mask_im = Image.new("L", (600, 400), 255)
    mdraw = ImageDraw.Draw(mask_im)
    mdraw.text((80, 140), "HELLO", fill=0, font=_pil_font(34))
    mask_arr = np.asarray(mask_im)
    ys, xs = np.where(mask_arr < 128)
    rect = pymupdf.Rect(
        (float(xs.min()) - 4) / 2.0,
        (float(ys.min()) - 4) / 2.0,
        (float(xs.max()) + 4) / 2.0,
        (float(ys.max()) + 4) / 2.0,
    )

    src, bg_xref, fg_xref, _ = _make_mrc_jpx_pdf(
        tmp_path / "mrc_jpx.pdf", bg_img, fg_img, mask_arr, page_w=w_pt, page_h=h_pt, pages=2,
    )
    with pymupdf.open(str(src)) as d0:
        orig_bg_bytes = d0.xref_stream_raw(bg_xref)
        orig_fg_bytes = d0.xref_stream_raw(fg_xref)

    dst = tmp_path / "mrc_jpx_out.pdf"
    rep = clone_edit.edit_printed(str(src), str(dst), 1, rect, "XELLO", ocr=False, reflow=False)
    assert rep["mode"] == "edit-printed"
    # Incremental byte-prefix preserved!
    assert dst.read_bytes().startswith(src.read_bytes())

    # Original JPX codestreams MUST remain byte-identical (isolated via Form XObject)!
    with pymupdf.open(str(dst)) as d1:
        assert d1.xref_stream_raw(bg_xref) == orig_bg_bytes
        assert d1.xref_stream_raw(fg_xref) == orig_fg_bytes
        # XMP log recorded mode="edit-printed"
        xmp = d1.get_xml_metadata() or ""
        assert "edit-printed" in xmp

    # Page 1: localized pixel change inside rect, 0 px outside!
    in1, out1 = _outside_changed_pixels(src, dst, rect, page_no=1, pad_pt=1.5)
    assert in1 > 30
    assert out1 == 0
    # Page 2 (shared JPX XObjects): 0 changed pixels anywhere on page 2!
    in2, out2 = _outside_changed_pixels(src, dst, pymupdf.Rect(0, 0, 1, 1), page_no=2, pad_pt=0.0)
    assert in2 == 0 and out2 == 0


def test_clone_edit_dropped_leading_glyph_guard_prevents_shift_spill(tmp_path: Path):
    """When a tight vertical selection causes reflow._measure_scan_target_ink to drop a tall narrow
    leading glyph as a vertical rule, edit_printed_document recovers left ink with zero spill."""
    scale = 4.0  # 288 dpi
    w_pt, h_pt = 320.0, 120.0
    img = Image.new("RGB", (int(w_pt * scale), int(h_pt * scale)), (248, 248, 248))
    draw = ImageDraw.Draw(img)
    f = _pil_font(int(10 * scale))
    draw.text((40 * scale, 50 * scale), "STAFF", fill=(20, 20, 20), font=f)
    draw.text((100 * scale, 50 * scale), "REPORT", fill=(20, 20, 20), font=f)

    arr = np.asarray(img).mean(axis=2)
    sub = arr[int(45 * scale):int(68 * scale), int(35 * scale):int(88 * scale)]
    ys, xs = np.where(sub < 180)
    # Tight vertical box whose height equals 'S' height so ch_h >= rh - 1 triggers in reflow!
    tight_rect = pymupdf.Rect(
        (35 * scale + float(xs.min())) / scale,
        (45 * scale + float(ys.min())) / scale,
        (35 * scale + float(xs.max()) + 1) / scale,
        (45 * scale + float(ys.max()) + 1) / scale,
    )
    padded_rect = tight_rect + (0, -0.35, 0, 0.35)
    src = _make_scan_pdf(tmp_path / "tight_staff.pdf", img, page_w=w_pt, page_h=h_pt)

    dst = tmp_path / "tight_staff_out.pdf"
    with overlay.open_copy(str(src), str(dst)) as doc:
        rep = clone_edit.edit_printed_document(doc, 1, tight_rect, "XTAFFSTAFF", ocr=False, reflow=True)
        assert rep.get("status") != "no_room"
        assert rep.get("scale_x") == 1.0 and rep.get("size_scale") == 1.0
        overlay.save_incremental(doc)

    aff = padded_rect | pymupdf.Rect(rep.get("affected_rect") or rep["rect"])
    assert aff.x1 < 100.0, f"expected XTAFFSTAFF to stay strictly before REPORT (x=100), got {aff}"
    inside, outside = _outside_changed_pixels(src, dst, aff, pad_pt=1.5)
    assert inside > 50
    assert outside == 0


# ---------------------------------------------------------------------------
# 4. scan.js & web/worker.js behaviors (Node ESM)
# ---------------------------------------------------------------------------

def test_scan_js_fixr8_hit_progress_clamp_and_prefetch():
    """Verify scan.js best-match hit(p), multi-char pickRecognizedWord clamp + vertical column
    fallback, immediate inline <progress> during targets() and readRegion(), and hover prefetch."""
    scan_uri = (ROOT / "src/pdf_patch/ui_static/scan.js").resolve().as_uri()
    out = _run_node_module(f"""
import * as scan from {json.dumps(scan_uri)};

// 1) pickRecognizedWord keeps full multi-char same-height word ("going") expanding past 'i'
const goingPick = scan.pickRecognizedWord(
  [{{ text: "going", rect: [112.3, 169.2, 146.8, 179.3] }}],
  [130.0, 174.2],
  [126.9, 169.4, 133.1, 178.7],
  {{ size: [612, 792] }},
);

// 2) pickRecognizedWord vertical same-column fallback avoids 36x20 horizontal hammer
const vertPick = scan.pickRecognizedWord(
  [{{ text: "5", rect: [222.1, 546.8, 230.0, 563.0] }}],
  [226.1, 531.4],
  [25.1, 483.7, 420.6, 538.3],
  {{ size: [515, 728] }},
);

// 3) DOM shim verifying best-match hit(p), immediate inline <progress> during cold targets()
//    and readRegion(), and bindPage hover prefetch
class FakeEl {{
  constructor(tag) {{
    this.tagName = tag.toUpperCase();
    this.style = {{}};
    this.children = [];
    this.listeners = {{}};
    this.attrs = {{}};
    this.className = "";
    this.textContent = "";
    this.hidden = false;
    this.isConnected = true;
    this.value = "";
    this.readOnly = false;
    this.scrollWidth = 60;
    this.complete = true;
    this.naturalWidth = 400;
    this.classList = {{ contains: () => false }};
  }}
  append(...els) {{ this.children.push(...els); }}
  remove() {{ this.removed = true; }}
  setAttribute(k, v) {{ this.attrs[k] = v; }}
  removeAttribute(k) {{ delete this.attrs[k]; }}
  closest() {{ return null; }}
  querySelector(sel) {{
    if (this.removed) return null;
    if (sel === "img") return this.children.find(c => !c.removed && c.tagName === "IMG") || null;
    if (sel === ".printed-ocr-progress") {{
      for (const c of this.children) {{
        if (c.removed) continue;
        if (c.className.includes("printed-ocr-progress")) return c;
        const inner = c.querySelector?.(sel);
        if (inner) return inner;
      }}
    }}
    if (sel === "progress") {{
      for (const c of this.children) {{
        if (c.removed) continue;
        if (c.tagName === "PROGRESS") return c;
        const inner = c.querySelector?.(sel);
        if (inner) return inner;
      }}
    }}
    if (sel === ".printed-entry") {{
      for (const c of this.children) {{
        if (c.removed) continue;
        if (c.className.includes("printed-entry")) return c;
        const inner = c.querySelector?.(sel);
        if (inner) return inner;
      }}
    }}
    return null;
  }}
  getBoundingClientRect() {{ return {{ left: 0, top: 0, width: 400, height: 600 }}; }}
  addEventListener(ev, fn) {{ (this.listeners[ev] ||= []).push(fn); }}
  focus() {{}}
  select() {{}}
}}
globalThis.document = {{
  body: new FakeEl("body"),
  activeElement: null,
  createElement: tag => new FakeEl(tag),
  getElementById: () => null,
  addEventListener() {{}},
  removeEventListener() {{}},
}};

// Scenario A: overlapping words in array order (huge box first, small centered word second)
// Hover starts a background read on page 1. Binding a scan alone leaves OCR idle.
const postsA = [];
let resolveWordsA;
const ctrlA = scan.createScan({{
  state: () => ({{ info: {{ doc_id: 1, version: 0, issued: false, scanned_pages: [1], sizes: [[400, 600]] }}, mode: 1 }}),
  transport: () => ({{}}),
  post: async (path, body) => {{
    postsA.push({{ path, body }});
    if (path.startsWith("words")) {{
      return await new Promise(r => {{ resolveWordsA = r; }});
    }}
    return {{}};
  }},
  t: k => k,
  action: fn => fn(),
  commitEditor: async () => {{}},
  openField: () => {{}},
  changed: () => {{}},
  status: () => {{}},
}});
const sheetA = new FakeEl("div");
sheetA.append(new FakeEl("img"));
ctrlA.bindPage(sheetA, 1);
const idleRequests = postsA.length;
sheetA.listeners.pointermove[0]({{ target: sheetA, clientX: 176, clientY: 138, buttons: 0 }});
const prefetchedRoute = postsA[0]?.path;

// Click BEFORE words resolves -> immediate inline editor + visible <progress> must appear!
sheetA.listeners.click[0]({{
  detail: 2, target: sheetA, clientX: 176, clientY: 138, stopPropagation() {{}},
}});
await new Promise(r => setTimeout(r, 15));
const progressDuringWords = !!sheetA.querySelector("progress");
const entryDuringWords = sheetA.querySelector(".printed-entry");
const readOnlyDuringWords = !!entryDuringWords?.readOnly;

// Emit live download progress -> updates inline <progress> value/max
ctrlA.notifyProgress({{ stage: "download", done: 12000000, total: 35000000 }});
const progressBarVal = sheetA.querySelector("progress")?.value;
const progressBarMax = sheetA.querySelector("progress")?.max;

// Resolve words with huge overlapping box FIRST and small "mark" box SECOND
resolveWordsA({{
  words: [
    {{ rect: [124, 116, 275, 138.2], text: "Woolf,Virginia(Stephen)", line: "ocr-1" }},
    {{ rect: [165, 132, 191, 144], text: "mark", line: "ocr-2" }},
  ],
}});
await new Promise(r => setTimeout(r, 25));
const finalEntry = sheetA.querySelector(".printed-entry");
const pickedPrefill = finalEntry?.value;
const progressAfterReady = !!sheetA.querySelector(".printed-ocr-progress");
ctrlA.dispose();

// Scenario B: readRegion loading editor mounts <progress> and removes it on completion
let resolveReg;
const ctrlB = scan.createScan({{
  state: () => ({{ info: {{ doc_id: 2, version: 0, issued: false, scanned_pages: [1], sizes: [[400, 600]] }}, mode: 1 }}),
  transport: () => null,
  post: async (path) => {{
    if (path === "words") return {{ words: [{{ rect: [100, 100, 160, 116], text: null, line: "ink-0" }}] }};
    if (path === "hit") return {{ ink: true }};
    if (path === "read-region") return await new Promise(r => {{ resolveReg = r; }});
    return {{}};
  }},
  t: k => k,
  action: fn => fn(),
  commitEditor: async () => {{}},
  openField: () => {{}},
  changed: () => {{}},
  status: () => {{}},
}});
const sheetB = new FakeEl("div");
ctrlB.bindPage(sheetB, 1);
sheetB.listeners.click[0]({{
  detail: 2, target: sheetB, clientX: 130, clientY: 108, stopPropagation() {{}},
}});
await new Promise(r => setTimeout(r, 20));
const progressDuringReg = !!sheetB.querySelector("progress");
resolveReg({{ words: [{{ rect: [100, 100, 160, 116], text: "HELLO" }}] }});
await new Promise(r => setTimeout(r, 20));
const regValue = sheetB.querySelector(".printed-entry")?.value;
const progressAfterReg = !!sheetB.querySelector(".printed-ocr-progress");
ctrlB.dispose();

process.stdout.write(JSON.stringify({{
  goingRect: goingPick.rect,
  vertPick,
  idleRequests, prefetchedRoute,
  progressDuringWords,
  readOnlyDuringWords,
  progressBarVal,
  progressBarMax,
  pickedPrefill,
  progressAfterReady,
  progressDuringReg,
  regValue,
  progressAfterReg,
}}));
""")
    assert out["goingRect"] == [112.3, 169.2, 146.8, 179.3]
    assert out["vertPick"]["matched"] is True and out["vertPick"]["text"] == "5"
    assert out["idleRequests"] == 0
    assert out["prefetchedRoute"] == "words?prefetch=1&hover=1"
    assert out["progressDuringWords"] is True
    assert out["readOnlyDuringWords"] is True
    assert out["progressBarVal"] == 12000000 and out["progressBarMax"] == 35000000
    assert out["pickedPrefill"] == "mark"
    assert out["progressAfterReady"] is False
    assert out["progressDuringReg"] is True
    assert out["regValue"] == "HELLO"
    assert out["progressAfterReg"] is False


def test_web_worker_js_preempts_words_prefetch_for_interactive_requests():
    """worker.js routes /api/words?prefetch=1 into lowQueue (preempted by interactive /api/words
    or /api/read-region, and dropped with 409 on /api/upload)."""
    worker_path = str((ROOT / "web/worker.js").resolve())
    out = _run_node_module(f"""
import fs from "node:fs";
import vm from "node:vm";

const posted = [];
const events = [];
let releaseStep;
let prefetchRuns = 0;

const context = vm.createContext({{
  console, URL, Response, Request, TextEncoder, TextDecoder, MessageChannel,
  setTimeout, clearTimeout, Uint8Array, Promise, Map, Object, Error, String, JSON,
  location: new URL("https://example.test/v/1/worker.js"),
  postMessage(msg) {{ posted.push(msg); }},
  importScripts() {{}},
  loadPyodide: async () => ({{
    loadPackage: async () => {{}},
    FS: {{ mkdir() {{}} }},
    unpackArchive() {{}},
    runPython: () => async (method, path) => {{
      events.push("start:" + path);
      if (path === "/api/words?prefetch=1") {{
        prefetchRuns++;
        if (prefetchRuns === 1 || prefetchRuns === 3) {{
          await new Promise(r => {{ releaseStep = r; }});
          if (context.ocr_should_preempt()) {{
            events.push("preempted:" + path);
            throw Error("OCRPreempted: yielding to click");
          }}
        }}
      }}
      events.push("done:" + path);
      const body = new TextEncoder().encode(JSON.stringify({{ ok: path }}));
      return {{ status: 200, headers: {{ "Content-Type": "application/json" }}, body }};
    }},
  }}),
}});
vm.runInContext("this.self = this;", context);
new vm.Script(fs.readFileSync({json.dumps(worker_path)}, "utf8"), {{ filename: "worker.js" }}).runInContext(context);

const send = msg => context.onmessage({{ data: msg }});
send({{ id: 1, op: "boot", buffers: {{ "python.zip": new ArrayBuffer(4) }}, wheel: "pymupdf.whl" }});
await new Promise(r => setTimeout(r, 25));

// Interactive /api/words preempts background /api/words?prefetch=1!
send({{ id: 2, op: "request", method: "POST", path: "/api/words?prefetch=1", headers: {{}}, bytes: new ArrayBuffer(0) }});
await new Promise(r => setTimeout(r, 15));
send({{ id: 3, op: "request", method: "POST", path: "/api/words", headers: {{}}, bytes: new ArrayBuffer(0) }});
releaseStep();
await new Promise(r => setTimeout(r, 40));

// Document switch drops in-flight /api/words?prefetch=1 with 409!
send({{ id: 4, op: "request", method: "POST", path: "/api/words?prefetch=1", headers: {{}}, bytes: new ArrayBuffer(0) }});
await new Promise(r => setTimeout(r, 15));
send({{ id: 5, op: "request", method: "POST", path: "/api/upload", headers: {{}}, bytes: new ArrayBuffer(0) }});
releaseStep();
await new Promise(r => setTimeout(r, 40));

process.stdout.write(JSON.stringify({{
  events,
  s2: posted.find(m => m.id === 2)?.status,
  s3: posted.find(m => m.id === 3)?.status,
  s4: posted.find(m => m.id === 4)?.status,
  s5: posted.find(m => m.id === 5)?.status,
}}));
""")
    assert out["s2"] == 200 and out["s3"] == 200
    assert out["s4"] == 409 and out["s5"] == 200
    assert out["events"].index("done:/api/words") < out["events"].index("done:/api/words?prefetch=1")
    assert out["events"].count("preempted:/api/words?prefetch=1") == 2
