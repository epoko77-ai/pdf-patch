"""Synthetic regression tests for FIXR6 (scan round 4):

1. Single-unit whole-word fallback when glyph segmentation fails (merged ornate ink and
   dark-background light ink), plus scan.js non-refusal empty-OCR unlock (`ui.typePrinted`).
2. Reading-order hidden OCR text insertion in clone_edit's direct fixed-edit path
   (`reflow=False`) and document path (`reflow=True`) — replacement text remains between
   preceding and following OCR words rather than being appended at stream end, preserving
   all patent guardrails.
3. Exterior pixel spill fixes:
   - `_refine_word_boxes_to_ink`: tight `[ux0, uy0, ux1, uy1]` ink snapping (no -0.5/+0.5
     outward bloat), broken edge-stroke attachment, cross-axis bleed rejection, and
     text-span underline suppression.
   - `_central_ink_bbox`: localized central ink cluster and border-frame rejection.
   - Small-crop center-miss multi-scale fallback in `ocr.page_words` and `web/ocr_bridge.py`.
   - `clone_edit.edit_printed_document`: minor-growth in-place guard (no unnecessary line
     shift), `allow_right=False` + `max_right_disp` cap when neighbor blocks shift, and
     `_is_blank_scan_region` dark-strip + MRC dark-background guards.
   - `scan.js`: 100x65 `cappedReadRect` (`MAX_SINGLE_READ_W=200`), bloated fallback box
     clamping, oversized non-native `needsInkVerification`, and blank commit `safeRect` inset.
4. Extended condense/size chain (Stage 5a down to 65% size at 70% condense, Stage 5b down
   to 50% condense at 65% size = 32.5% floor, baseline locked; refusal with shortfall below).

All fixtures are generated synthetically in tmp_path (never reading corpus/ or out/).
"""

from __future__ import annotations

import asyncio
import importlib.util
import io
import json
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pymupdf
import pytest
from PIL import Image, ImageDraw, ImageFont

from pdf_patch import clone_edit, fonts, ocr, overlay, provenance

ROOT = Path(__file__).resolve().parents[1]


def _run_node_module(source: str) -> dict:
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    proc = subprocess.run(
        [node, "--input-type=module", "-e", source],
        cwd=ROOT,
        capture_output=True,
        text=True, encoding="utf-8",
        check=True,
        timeout=30,
    )
    return json.loads(proc.stdout)


def _pil_font(size_px: int, font_class: str = "sans") -> ImageFont.FreeTypeFont:
    chain = fonts.resolve("", font_class)
    return ImageFont.truetype(fonts._source(chain.primary), max(8, size_px))


def _make_scan_pdf(
    path: Path,
    img: Image.Image,
    *,
    page_w: float = 400.0,
    page_h: float = 200.0,
    hidden_words: list[tuple[tuple[float, float, float, float], str]] | None = None,
) -> Path:
    doc = pymupdf.open()
    pg = doc.new_page(width=page_w, height=page_h)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    pg.insert_image(pymupdf.Rect(0, 0, page_w, page_h), stream=buf.getvalue())
    if hidden_words:
        for rect_t, word in hidden_words:
            overlay.insert_hidden_text(pg, pymupdf.Rect(rect_t), word)
    doc.save(str(path))
    doc.close()
    return path


def _outside_changed_pixels(
    src: Path,
    dst: Path,
    allowed_rect: pymupdf.Rect,
    *,
    scale: float = 2.0,
    pad_pt: float = 1.0,
) -> tuple[int, int]:
    """Return `(inside_contrast_px, outside_changed_px)` at `scale`."""
    with pymupdf.open(str(src)) as da, pymupdf.open(str(dst)) as db:
        m = pymupdf.Matrix(scale, scale)
        pa = da[0].get_pixmap(matrix=m, colorspace=pymupdf.csRGB, alpha=False)
        pb = db[0].get_pixmap(matrix=m, colorspace=pymupdf.csRGB, alpha=False)
        a = np.frombuffer(pa.samples, np.uint8).reshape(pa.height, pa.width, 3)
        b = np.frombuffer(pb.samples, np.uint8).reshape(pb.height, pb.width, 3)
        diff = np.any(a != b, axis=2)
        ar = allowed_rect + (-pad_pt, -pad_pt, pad_pt, pad_pt)
        y0 = max(0, int(np.floor(ar.y0 * scale)))
        y1 = min(a.shape[0], int(np.ceil(ar.y1 * scale)))
        x0 = max(0, int(np.floor(ar.x0 * scale)))
        x1 = min(a.shape[1], int(np.ceil(ar.x1 * scale)))
        contrast = np.abs(a[y0:y1, x0:x1].astype(np.int16) - b[y0:y1, x0:x1])
        inside = int(np.any(contrast > 16, axis=2).sum())
        diff[y0:y1, x0:x1] = False
        outside = int(diff.sum())
    return inside, outside


# ---------------------------------------------------------------------------
# 1. Single-unit whole-word fallback when glyph segmentation fails
# ---------------------------------------------------------------------------

def test_single_unit_fallback_unsegmentable_and_dark_cover(tmp_path):
    """When glyph segmentation fails (solid fused blob or dark background), clone_edit
    falls back to erasing the word box as one unit and rendering contrasting replacement ink."""
    scale = 2.0
    w_pt, h_pt = 360.0, 160.0
    img = Image.new("RGB", (int(w_pt * scale), int(h_pt * scale)), (248, 248, 248))
    draw = ImageDraw.Draw(img)

    # Case A: Solid fused rectangular ink stamp blob (cannot be segmented into individual glyphs).
    rect_a = pymupdf.Rect(40.0, 30.0, 140.0, 52.0)
    draw.rectangle([86, 68, 272, 98], fill=(22, 22, 22))
    # Nearby neighbor text that must remain untouched.
    font = _pil_font(28)
    draw.text((310, 68), "KEEP", fill=(20, 20, 20), font=font)

    # Case B: Dark cloth cover band with very low-contrast marking (unsegmentable -> auto-contrast light ink).
    rect_b = pymupdf.Rect(40.0, 95.0, 150.0, 118.0)
    draw.rectangle([40, 175, 420, 260], fill=(35, 32, 30))
    draw.rectangle([90, 200, 280, 224], fill=(44, 41, 38))

    src = _make_scan_pdf(tmp_path / "unseg.pdf", img, page_w=w_pt, page_h=h_pt)

    # Case A edit: whole-word fallback on fused ink blob.
    dst_a = tmp_path / "unseg_a.pdf"
    rep_a = clone_edit.edit_printed(str(src), str(dst_a), 1, rect_a, "STAMP", ocr=False, reflow=False)
    assert rep_a.get("status") != "no_room"
    assert rep_a.get("fallback_unit") is True
    assert dst_a.read_bytes().startswith(src.read_bytes())
    inside_a, outside_a = _outside_changed_pixels(src, dst_a, rect_a, pad_pt=1.0)
    assert inside_a > 50
    assert outside_a == 0
    with pymupdf.open(str(dst_a)) as doc:
        words = [w[4] for w in doc[0].get_text("words")]
        assert "STAMP" in words
        xmp = doc.get_xml_metadata() or ""
        assert "edit-printed" in xmp

    # Case B edit: dark background band -> not misrouted as blank wrap, auto-contrasts light ink.
    dst_b = tmp_path / "unseg_b.pdf"
    rep_b = clone_edit.edit_printed(str(src), str(dst_b), 1, rect_b, "COVER", ocr=False, reflow=False)
    assert rep_b.get("status") != "no_room"
    assert rep_b.get("fallback_unit") is True
    inside_b, outside_b = _outside_changed_pixels(src, dst_b, rect_b, pad_pt=1.0)
    assert inside_b > 50
    assert outside_b == 0
    with pymupdf.open(str(dst_b)) as doc:
        pix = doc[0].get_pixmap(matrix=pymupdf.Matrix(2, 2), clip=rect_b, colorspace=pymupdf.csRGB)
        arr = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
        # Auto-contrast light ink should stand out sharply above the ~35 gray cover.
        assert int(arr.max()) - int(arr.min()) >= 100
        assert "COVER" in [w[4] for w in doc[0].get_text("words")]


# ---------------------------------------------------------------------------
# 2. Hidden OCR text written in reading order (direct fixed-edit + document paths)
# ---------------------------------------------------------------------------

def test_clone_edit_writes_hidden_ocr_in_reading_order(tmp_path):
    """Replacing the middle OCR word via clone_edit (both reflow=False and reflow=True)
    keeps hidden OCR text strictly between the preceding and following words in stream order."""
    scale = 2.0
    w_pt, h_pt = 420.0, 140.0
    img = Image.new("RGB", (int(w_pt * scale), int(h_pt * scale)), (250, 250, 250))
    draw = ImageDraw.Draw(img)
    font = _pil_font(28)
    draw.text((60, 100), "ALPHA", fill=(20, 20, 20), font=font)
    draw.text((220, 100), "BRAVO", fill=(20, 20, 20), font=font)
    draw.text((380, 100), "CHARLIE", fill=(20, 20, 20), font=font)

    # Measure tight ink boxes in PDF pt.
    arr = np.asarray(img).mean(axis=2)

    def _box(x0_px: int, x1_px: int) -> tuple[float, float, float, float]:
        sub = arr[90:150, x0_px:x1_px]
        ys, xs = np.where(sub < 180)
        return (
            (x0_px + float(xs.min()) - 2) / scale,
            (90 + float(ys.min()) - 2) / scale,
            (x0_px + float(xs.max()) + 2) / scale,
            (90 + float(ys.max()) + 2) / scale,
        )

    b1 = _box(50, 190)
    b2 = _box(210, 350)
    b3 = _box(370, 560)
    src = _make_scan_pdf(
        tmp_path / "order.pdf",
        img,
        page_w=w_pt,
        page_h=h_pt,
        hidden_words=[(b1, "ALPHA"), (b2, "BRAVO"), (b3, "CHARLIE")],
    )

    for reflow_flag in (False, True):
        dst = tmp_path / f"order_reflow_{int(reflow_flag)}.pdf"
        rep = clone_edit.edit_printed(
            str(src), str(dst), 1, pymupdf.Rect(b2), "XRAVO", ocr=False, reflow=reflow_flag,
        )
        assert rep.get("status") != "no_room"
        assert dst.read_bytes().startswith(src.read_bytes())
        inside, outside = _outside_changed_pixels(src, dst, pymupdf.Rect(b2), pad_pt=1.0)
        assert inside > 20
        assert outside == 0
        with pymupdf.open(str(dst)) as doc:
            pg = doc[0]
            words_stream = [w[4] for w in pg.get_text("words")]
            assert words_stream == ["ALPHA", "XRAVO", "CHARLIE"], (
                f"reflow={reflow_flag}: expected reading order ['ALPHA', 'XRAVO', 'CHARLIE'], got {words_stream}"
            )
            # Patent guardrail: no Type3 fonts, XMP provenance log present.
            assert all(f[1] != "Type3" for f in pg.get_fonts(full=True))
            assert "edit-printed" in (doc.get_xml_metadata() or "")


# ---------------------------------------------------------------------------
# 3. OCR box tightening, central ink localization, multi-scale fallback, & spills
# ---------------------------------------------------------------------------

def test_refine_word_boxes_tight_ink_broken_edge_and_underline():
    """_refine_word_boxes_to_ink snaps tightly to [ux0, uy0, ux1, uy1], attaches a split
    edge stroke, rejects adjacent-line bleed, and suppresses full-span underlines."""
    # Canvas: 240 x 80 px white paper.
    img = np.full((80, 240, 3), 250, dtype=np.uint8)
    # Word 1 ("Marc" + slightly detached right leg of "h") at y=30..44.
    img[30:44, 30:34] = 20
    img[30:44, 42:46] = 20
    img[30:44, 54:58] = 20
    img[34:44, 61:64] = 20  # broken trailing leg of 'h', 3 px past nominal token end x1=59
    # Word 2 ("1950") at y=30..44, x=110..150.
    img[30:44, 110:114] = 20
    img[30:44, 124:128] = 20
    img[30:44, 146:150] = 20
    # Full-span underline across both words at y=47..48 (spanning lx0..lx1 = 26..154).
    img[47:49, 26:154] = 25
    # Adjacent-line bleed touching the top of a padded DBNet box at y=16..19.
    img[16:20, 40:90] = 25

    # Bloated DBNet quad extending vertically from y=18..54.
    quad = [[26.0, 18.0], [154.0, 18.0], [154.0, 54.0], [26.0, 54.0]]
    tokens = [
        (28.0, 18.0, 59.0, 54.0, "March"),
        (108.0, 18.0, 152.0, 54.0, "1950"),
    ]
    refined = ocr._refine_word_boxes_to_ink(img, quad, tokens)
    assert len(refined) == 2
    r0, r1 = refined
    # Exact ink bounds (no -0.5/+0.5 outward bloat), broken edge leg attached (x1=64), underline stripped (y1=44).
    assert r0[0] == pytest.approx(30.0, abs=0.1)
    assert r0[1] == pytest.approx(30.0, abs=0.1)
    assert r0[2] == pytest.approx(64.0, abs=0.1)
    assert r0[3] == pytest.approx(44.0, abs=0.1)
    assert r1[0] == pytest.approx(110.0, abs=0.1)
    assert r1[1] == pytest.approx(30.0, abs=0.1)
    assert r1[2] == pytest.approx(150.0, abs=0.1)
    assert r1[3] == pytest.approx(44.0, abs=0.1)


def test_central_ink_bbox_localizes_and_rejects_frame_borders():
    """_central_ink_bbox returns only the central cluster and rejects boundary-spanning frames."""
    # Case 1: Small word in center + unrelated blotch in far corner -> localized to center.
    ink = np.zeros((120, 200), dtype=bool)
    ink[52:68, 86:114] = True
    ink[4:20, 4:30] = True
    bbox = ocr._central_ink_bbox(ink)
    assert bbox is not None
    x0, y0, x1, y1 = bbox
    assert 80 <= x0 <= 86 and 114 <= x1 <= 120
    assert 48 <= y0 <= 52 and 68 <= y1 <= 72

    # Case 2: Boundary-spanning top dark scanner border -> rejected (returns None).
    border_only = np.zeros((100, 200), dtype=bool)
    border_only[0:18, 0:196] = True
    assert ocr._central_ink_bbox(border_only) is None


def test_ocr_page_words_small_crop_center_miss_low_scale_retry(monkeypatch):
    """When a small crop misses central text at high zoom, page_words retries once at low_scale
    and merges non-overlapping discoveries even when the target is off-center (edge-clipped crop)."""
    doc = pymupdf.open()
    pg = doc.new_page(width=224.0, height=130.0)
    # Paint light paper with dark text marks so percentile(gray, 90) >= 110.
    pg.draw_rect(pg.rect, fill=(0.98, 0.98, 0.98))
    pg.draw_rect(pymupdf.Rect(100, 35, 130, 46), fill=(0.1, 0.1, 0.1))

    seen_widths: list[int] = []

    def fake_recognize(img, *, allow_single_line=False):
        seen_widths.append(int(img.shape[1]))
        h, w = img.shape[:2]
        if len(seen_widths) == 1:
            # First (high-scale) pass detects only a far-left token, missing center.
            quad = [[10.0, 20.0], [50.0, 20.0], [50.0, 36.0], [10.0, 36.0]]
            return object(), [quad], ["LEFT"], [None]
        # Second (low-scale) pass detects the off-center edge-clipped token ("25X1A") cleanly.
        quad = [[0.45 * w, 0.25 * h], [0.60 * w, 0.25 * h], [0.60 * w, 0.36 * h], [0.45 * w, 0.36 * h]]
        return object(), [quad], ["25X1A"], [None]

    monkeypatch.setattr(ocr, "_recognize_array", fake_recognize)
    monkeypatch.setattr(ocr, "_refine_word_boxes_to_ink", lambda img, q, sp: sp)
    words = ocr.page_words(pg)
    doc.close()

    assert len(seen_widths) == 2
    assert seen_widths[1] < seen_widths[0]
    txts = [w[4] for w in words]
    assert "LEFT" in txts
    assert "25X1A" in txts


def test_web_ocr_bridge_low_scale_retry_and_border_guard(monkeypatch):
    """web/ocr_bridge.py retries at _REGION_LOW_DET_LIMIT on center miss and merges
    non-overlapping discoveries, and skips single-line fallback on frame-only borders."""
    prob_calls: list[tuple[int, int]] = []

    async def fake_run_ocr_model(kind, tensor, *args):
        if kind == "detector":
            _, _, h, w = tensor.shape
            prob_calls.append((w, h))
            arr = np.zeros((h, w), dtype=np.float32)
            if len(prob_calls) == 1:
                # High-res pass: box only at top-left, missing center.
                arr[8:24, 8:44] = 0.95
            else:
                # Low-res pass: box at off-center right-upper location.
                arr[int(0.25 * h):int(0.38 * h), int(0.48 * w):int(0.68 * w)] = 0.95
            out = types.SimpleNamespace(to_py=lambda: arr.ravel().tobytes())
            return out
        # Recognizer stub returning one token per batch item.
        n = tensor.shape[0]
        return json.dumps([[f"W{i}", [0.99], None, 0] for i in range(n)])

    fake_js = types.ModuleType("js")
    fake_js.run_ocr_model = fake_run_ocr_model
    monkeypatch.setitem(sys.modules, "js", fake_js)

    spec = importlib.util.spec_from_file_location("test_ocr_bridge_fixr6", ROOT / "web" / "ocr_bridge.py")
    bridge = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(bridge)

    doc = pymupdf.open()
    pg = doc.new_page(width=220.0, height=130.0)
    pg.draw_rect(pg.rect, fill=(0.98, 0.98, 0.98))
    pg.draw_rect(pymupdf.Rect(10, 10, 210, 120), color=(0.1, 0.1, 0.1), width=1)
    words = asyncio.run(bridge.recognize(pg, region=True))
    doc.close()

    assert len(prob_calls) == 2
    assert max(prob_calls[1]) < max(prob_calls[0])
    assert len(words) >= 2


def test_clone_edit_minor_growth_in_place_and_blocked_neighbor_cap(tmp_path):
    """Same-length / minor-growth scan edits stay strictly in-place (zero neighbor shift),
    and blocked-neighbor edits never expand rightward past the target rect."""
    scale = 2.0
    w_pt, h_pt = 420.0, 140.0
    img = Image.new("RGB", (int(w_pt * scale), int(h_pt * scale)), (248, 248, 248))
    draw = ImageDraw.Draw(img)
    font = _pil_font(28)
    draw.text((80, 100), "SECRET", fill=(20, 20, 20), font=font)
    # Place a solid neighbor word right next to SECRET (leaving no margin to expand).
    draw.text((225, 100), "NEXTWORD", fill=(20, 20, 20), font=font)

    arr = np.asarray(img).mean(axis=2)
    sub = arr[90:150, 70:215]
    ys, xs = np.where(sub < 180)
    rect = pymupdf.Rect(
        (70 + float(xs.min()) - 2) / scale,
        (90 + float(ys.min()) - 2) / scale,
        (70 + float(xs.max()) + 2) / scale,
        (90 + float(ys.max()) + 2) / scale,
    )
    src = _make_scan_pdf(tmp_path / "inplace.pdf", img, page_w=w_pt, page_h=h_pt)

    # 1) Same-length edit with reflow=True stays strictly inside rect (0 px spill onto NEXTWORD).
    dst1 = tmp_path / "inplace_same.pdf"
    with overlay.open_copy(str(src), str(dst1)) as doc:
        rep1 = clone_edit.edit_printed_document(doc, 1, rect, "XECRET", ocr=False, reflow=True)
        assert rep1.get("status") != "no_room"
        overlay.save_incremental(doc)
    inside1, outside1 = _outside_changed_pixels(src, dst1, rect, pad_pt=1.0)
    assert inside1 > 30
    assert outside1 == 0

    # The rule immediately after NEXTWORD blocks rightward growth.
    img_tight = Image.new("RGB", (int(w_pt * scale), int(h_pt * scale)), (248, 248, 248))
    d_t = ImageDraw.Draw(img_tight)
    d_t.text((80, 100), "SECRET", fill=(20, 20, 20), font=font)
    secret_end_px = 70 + int(xs.max())
    d_t.text((secret_end_px + 10, 100), "NEXTWORD", fill=(20, 20, 20), font=font)
    arr_t = np.asarray(img_tight).mean(axis=2)
    _, xn_t = np.where(arr_t[90:150, secret_end_px + 6 : 450] < 180)
    nb_end_px = secret_end_px + 6 + int(xn_t.max())
    d_t.rectangle([nb_end_px + 4, 60, nb_end_px + 10, 200], fill=(20, 20, 20))
    src_tight = _make_scan_pdf(tmp_path / "blocked_tight.pdf", img_tight, page_w=w_pt, page_h=h_pt)
    dst_tight = tmp_path / "blocked_tight_out.pdf"
    with overlay.open_copy(str(src_tight), str(dst_tight)) as doc:
        rep_t = clone_edit.edit_printed_document(doc, 1, rect, "XECRETSECRET", ocr=False, reflow=True)
        assert rep_t.get("status") != "no_room"
        assert rep_t.get("clusters_shifted", 0) == 0
        overlay.save_incremental(doc)
    # The suffix stays still. Only the replacement may grow left of its old slot.
    with pymupdf.open(dst_tight) as saved:
        placed, = [pymupdf.Rect(w[:4]) for w in saved[0].get_text("words") if w[4] == "XECRETSECRET"]
    assert clone_edit.PAGE_MARGIN_PT <= placed.x0 < rect.x0 and placed.x1 <= rect.x1+1
    allowed = pymupdf.Rect(placed.x0, rect.y0, rect.x1, rect.y1)
    inside_t, outside_t = _outside_changed_pixels(src_tight, dst_tight, allowed, pad_pt=1.0)
    assert inside_t > 30
    assert outside_t == 0
    with pymupdf.open(str(dst_tight)) as doc:
        words_t = [w for w in doc[0].get_text("words") if w[4] == "XECRETSECRET"]
        assert words_t, "replacement must be readable in text layer"
        cx_t = 0.5 * (words_t[0][0] + words_t[0][2])
        assert rect.x0 <= cx_t <= rect.x1, "replacement center must stay inside target rect"

    # 2b) Partial free space before vertical table border (x=410): FIXR19 uses available free
    # space by pushing NEXTWORD cleanly up to the border before condensing, never touching border.
    img2 = img.copy()
    d2 = ImageDraw.Draw(img2)
    d2.rectangle([410, 60, 416, 200], fill=(20, 20, 20))
    src2 = _make_scan_pdf(tmp_path / "blocked.pdf", img2, page_w=w_pt, page_h=h_pt)
    dst2 = tmp_path / "blocked_out.pdf"
    with overlay.open_copy(str(src2), str(dst2)) as doc:
        rep2 = clone_edit.edit_printed_document(doc, 1, rect, "XECRETSECRET", align="left", ocr=False, reflow=True)
        assert rep2.get("status") != "no_room"
        assert rep2.get("clusters_shifted", 0) >= 1
        assert rep2.get("scale_x", 0.0) >= 0.70
        assert rep2.get("size_scale", 0.0) >= 0.85
        overlay.save_incremental(doc)
    # Everything at/past the vertical table border (x >= 408 px = 204 pt) must stay untouched.
    cell_rect = pymupdf.Rect(rect.x0, rect.y0, 408.0 / scale, rect.y1)
    inside2, outside2 = _outside_changed_pixels(src2, dst2, cell_rect, pad_pt=1.0)
    assert inside2 > 30
    assert outside2 == 0
    with pymupdf.open(str(dst2)) as doc:
        words = [w for w in doc[0].get_text("words") if w[4] == "XECRETSECRET"]
        assert words, "replacement must be readable in text layer"
        assert words[0][2] < 408.0 / scale, "replacement must stay strictly left of table border"


# ---------------------------------------------------------------------------
# 4. Spacing, horizontal condensing and font size after using the available margin
# ---------------------------------------------------------------------------

def test_condense_and_size_chain_stages_and_floor(tmp_path):
    """A blocked run uses its left margin, then condenses to 70% and reduces its size to 85%."""
    scale = 2.0
    w_pt, h_pt = 420.0, 140.0
    img = Image.new("RGB", (int(w_pt * scale), int(h_pt * scale)), (248, 248, 248))
    draw = ImageDraw.Draw(img)
    font = _pil_font(28)
    draw.text((80, 100), "HELLO", fill=(20, 20, 20), font=font)
    # Close vertical border right after HELLO to lock available width strictly to HELLO's box.
    arr = np.asarray(img).mean(axis=2)
    sub = arr[90:150, 70:220]
    ys, xs = np.where(sub < 180)
    x1_ink = 70 + int(xs.max())
    draw.rectangle([x1_ink + 8, 70, x1_ink + 12, 160], fill=(20, 20, 20))

    rect = pymupdf.Rect(
        (70 + float(xs.min()) - 2) / scale,
        (90 + float(ys.min()) - 2) / scale,
        (x1_ink + 2) / scale,
        (90 + float(ys.max()) + 2) / scale,
    )
    src = _make_scan_pdf(tmp_path / "condense.pdf", img, page_w=w_pt, page_h=h_pt)

    # Free paper before the word brings a 13-character edit within the floors.
    dst_fit = tmp_path / "condense_fit.pdf"
    with overlay.open_copy(str(src), str(dst_fit)) as doc:
        rep_fit = clone_edit.edit_printed_document(
            doc, 1, rect, "XELLOHELLOHEL", ocr=False, reflow=True,
        )
        assert rep_fit.get("status") != "no_room"
        assert .85 <= rep_fit["size_scale"] <= 1. and .70 <= rep_fit["scale_x"] < 1.
        overlay.save_incremental(doc)
    with pymupdf.open(dst_fit) as saved:
        placed, = [pymupdf.Rect(w[:4]) for w in saved[0].get_text("words") if w[4] == "XELLOHELLOHEL"]
    assert clone_edit.PAGE_MARGIN_PT <= placed.x0 < rect.x0 and placed.x1 <= rect.x1+1
    allowed = pymupdf.Rect(placed.x0, rect.y0, rect.x1, rect.y1)
    inside, outside = _outside_changed_pixels(src, dst_fit, allowed, pad_pt=1.0)
    assert inside > 30
    assert outside == 0

    # Even the combined space cannot accommodate this replacement at the floors.
    dst_nr = tmp_path / "condense_nr.pdf"
    with overlay.open_copy(str(src), str(dst_nr)) as doc:
        rep_nr = clone_edit.edit_printed_document(
            doc, 1, rect, "XELLOHELLOHELLOHELLOHELLO", ocr=False, reflow=True,
        )
        assert rep_nr.get("status") == "no_room"
        assert rep_nr.get("shortfall_pt", 0) > 0
        assert "70% condense + 85% size" in rep_nr.get("suggestion", "")


# ---------------------------------------------------------------------------
# 5. scan.js FIXR6 behaviors (Node ESM verification)
# ---------------------------------------------------------------------------

def test_scan_js_fixr6_crop_clamp_oversized_hit_and_blank_inset():
    """Verify scan.js cappedReadRect (100x65 / max 200x130), bloated fallback clamp,
    oversized non-native needsInkVerification, and blank commit safeRect inset."""
    scan_uri = (ROOT / "src/pdf_patch/ui_static/scan.js").resolve().as_uri()
    out = _run_node_module(f"""
import * as scan from {json.dumps(scan_uri)};

// 1) cappedReadRect centers around click with 100x65 half-extents (max 200x130) for words and 200x110 for tall slabs
const normalWord = [210, 520, 240, 540];
const readBox = scan.cappedReadRect([226, 531], normalWord, [[40, 520, 380, 540]], [595, 842], {{ whole: false, end: null }});
const wideBlob = [20, 480, 420, 540];
const slabBox = scan.cappedReadRect([226, 531], wideBlob, [[40, 480, 380, 540]], [595, 842], {{ whole: false, end: null }});

// 2) pickRecognizedWord clamps bloated single-line fallback box back to initialRect +/- 1
const initial = [1028, 21, 1094, 26];
const bloated = [{{ rect: [970, 0, 1141, 88], text: "X" }}];
const picked = scan.pickRecognizedWord(bloated, [1061, 23.5], initial, [1141, 823]);

// 3) Oversized non-native OCR box (>36 pt tall) triggers ink verification and resolves to blank when empty
let probedBlank = null;
const ctrl = scan.createScan({{
  state: () => ({{ info: {{ doc_id: 1, version: 0, issued: false, scanned_pages: [1], sizes: [[495, 650]] }}, mode: 1 }}),
  post: async (path, body) => {{
    if (path === "hit") {{ probedBlank = body.rect; return {{ ink: false }}; }}
    if (path === "blank") return {{ ok: true }};
    return {{ words: [] }};
  }},
  t: k => k,
  getLang: () => "ko",
  status: () => {{}},
  action: fn => fn(),
  commitEditor: async () => {{}},
  openField: () => {{}},
  changed: () => {{}},
}});
const tallOcrBox = {{ rect: [60, 80, 180, 160], text: "FAIRBANKS", native: false, layer_rect: [60, 80, 180, 160] }};
const resolved = await ctrl.resolveTarget({{
  page: 1, at: [89, 116], end: null, whole: false,
  words: [tallOcrBox], size: [495, 650], scan: true,
  first: tallOcrBox, selected: [tallOcrBox], scope: "word",
}});

// 4) Blank commit insets y0/y1/x1 (keeping x0 anchored) so subpixel CSS rounding never spills
let blankPayload = null;
const ctrl2 = scan.createScan({{
  state: () => ({{ info: {{ doc_id: 1, version: 0, issued: false, scanned_pages: [1], sizes: [[595, 842]] }}, mode: 1 }}),
  post: async (path, body) => {{
    if (path === "words") return {{ words: [] }};
    if (path === "hit") return {{ ink: false }};
    if (path === "blank") {{ blankPayload = body; return {{ version: 1, edit_overflow: false }}; }}
    return {{}};
  }},
  t: k => k,
  getLang: () => "ko",
  status: () => {{}},
  action: fn => fn(),
  commitEditor: async () => {{}},
  openField: () => {{}},
  changed: () => {{}},
}});

class FakeEl {{
  constructor(tag) {{
    this.tagName = tag.toUpperCase();
    this.style = {{}};
    this.children = [];
    this.listeners = {{}};
    this.className = "";
    this.hidden = false;
    this.isConnected = true;
    this.value = "";
    this.readOnly = false;
    this.scrollWidth = 60;
    this.classList = {{ contains: () => false }};
  }}
  append(...els) {{ this.children.push(...els); }}
  remove() {{ this.isConnected = false; }}
  setAttribute() {{}}
  focus() {{}}
  select() {{}}
  closest() {{ return null; }}
  addEventListener(ev, fn) {{ (this.listeners[ev] ||= []).push(fn); }}
  getBoundingClientRect() {{ return {{ left: 0, top: 0, width: 595, height: 842 }}; }}
}}
globalThis.document = {{
  body: new FakeEl("body"),
  activeElement: null,
  createElement: tag => new FakeEl(tag),
  getElementById: () => null,
  addEventListener: () => {{}},
  removeEventListener: () => {{}},
}};
const sheet = new FakeEl("div");
ctrl2.bindPage(sheet, 1);
sheet.listeners.click[0]({{
  detail: 2, button: 0, buttons: 0, clientX: 120, clientY: 200,
  target: sheet, stopPropagation() {{}},
}});
await new Promise(r => setTimeout(r, 40));
const inp = sheet.children.find(c => c.tagName === "INPUT");
inp.value = "Test 42";
await ctrl2.commit();
ctrl.dispose();
ctrl2.dispose();

process.stdout.write(JSON.stringify({{
  readW: Math.round(readBox[2] - readBox[0]),
  readH: Math.round(readBox[3] - readBox[1]),
  slabW: Math.round(slabBox[2] - slabBox[0]),
  slabH: Math.round(slabBox[3] - slabBox[1]),
  pickedRect: picked.rect,
  probedBlank,
  resolvedScope: resolved.scope,
  blankRect: blankPayload?.rect,
  blankX: blankPayload?.x,
}}));
""")
    assert out["readW"] == 200
    assert out["readH"] == 130
    assert out["slabW"] == 200
    assert out["slabH"] == 110
    assert out["pickedRect"] == [1027, 20, 1095, 27]
    assert out["probedBlank"] is not None
    assert out["resolvedScope"] == "blank"
    assert out["blankRect"] is not None
    # x0 remains anchored at click x; y0/y1/x1 inset cleanly inside blankRect.
    assert out["blankRect"][0] == pytest.approx(out["blankX"], abs=0.01)
    assert out["blankRect"][2] - out["blankRect"][0] < 220.0
