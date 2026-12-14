"""Synthetic regression tests for scan/image-only PDF fixes (FIXR2).

Tests are 100% synthetic and never read files under corpus/ or out/.
"""
from __future__ import annotations

import asyncio
import importlib.util
import json
import shutil
import subprocess
import sys
import threading
import time
import types
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pymupdf
import pytest
from PIL import Image, ImageDraw, ImageFont

from pdf_patch import clone_edit, fonts, ocr, overlay

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")


def _load_font(size: int, *, korean: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates: list[str] = []
    if korean:
        resolved = fonts.resolve("NanumGothic", "sans")[0]
        if resolved:
            candidates.append(resolved)
    else:
        resolved = fonts.resolve("Helvetica", "sans")[0]
        if resolved:
            candidates.append(resolved)
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _make_image_only_pdf(
    dst: Path,
    img_rgb: np.ndarray,
    *,
    page_size: tuple[float, float] = (595.0, 842.0),
) -> Path:
    """Wrap an RGB numpy array into a single-page image-only PDF."""
    buf_path = dst.with_suffix(".png")
    Image.fromarray(img_rgb, mode="RGB").save(buf_path)
    with pymupdf.open() as doc:
        pg = doc.new_page(width=page_size[0], height=page_size[1])
        pg.insert_image(pg.rect, filename=str(buf_path))
        doc.save(str(dst))
    buf_path.unlink(missing_ok=True)
    return dst


def _run_node_module(script: str, payload: dict | None = None) -> dict:
    if not NODE:
        pytest.skip("node not available")
    args = [NODE, "--input-type=module", "-e", script]
    if payload is not None:
        args.append(json.dumps(payload))
    proc = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", cwd=str(ROOT))
    if proc.returncode != 0:
        raise AssertionError(f"Node script failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    return json.loads(proc.stdout) if proc.stdout.strip() else {}


def _import_ocr_bridge():
    spec = importlib.util.spec_from_file_location("test_ocr_bridge", ROOT / "web/ocr_bridge.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Class 1 & 4: ocr.py session caching, preloading, capped regional OCR, guards
# ---------------------------------------------------------------------------


def test_ocr_engine_cached_and_cancellable_preload(tmp_path):
    if not ocr.available():
        pytest.skip("RapidOCR not installed")

    ocr.close_engine()
    assert ocr._ENGINE is None

    # Pre-canceled warm_engine must bail out immediately without loading.
    canceled = threading.Event()
    canceled.set()
    assert ocr.warm_engine(cancel=canceled) is False
    assert ocr._ENGINE is None

    # Background preload loads the engine and caches it, returning a cancel Event.
    cancel_ev = ocr.preload_async()
    assert not cancel_ev.is_set()
    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline:
        if ocr._ENGINE is not None and getattr(ocr._ENGINE, "text_rec", None) is not None:
            break
        time.sleep(0.05)
    assert ocr._ENGINE is not None
    first_engine = ocr._ENGINE

    # Build a synthetic scanned page with crisp English words.
    w, h = 1190, 1684
    canvas = Image.new("RGB", (w, h), (248, 246, 240))
    draw = ImageDraw.Draw(canvas)
    font = _load_font(36)
    draw.text((140, 220), "Terms and Conditions", fill=(20, 20, 20), font=font)
    pdf_path = _make_image_only_pdf(tmp_path / "scan.pdf", np.asarray(canvas))

    # First regional OCR reuses the warmed engine and runs fast (< 2 s).
    with pymupdf.open(pdf_path) as doc:
        pg = doc[0]
        clip = pymupdf.Rect(50, 80, 320, 160)
        t0 = time.perf_counter()
        words1 = ocr.region_words(pg, clip)
        dt1 = time.perf_counter() - t0
        assert ocr._ENGINE is first_engine, "OCR session must stay cached after call"
        assert dt1 < 2.0, f"Warm regional OCR exceeded 2 s budget: {dt1:.2f}s"
        assert any("Terms" in w[4] for w in words1), f"Expected 'Terms' in {words1}"

        # Second call reuses the exact same engine session.
        words2 = ocr.region_words(pg, clip)
        assert ocr._ENGINE is first_engine
        assert words2 == words1

    # Stream-backed PDF cache hit (mirrors ui._region_words crop PDF).
    raw_bytes = pdf_path.read_bytes()
    with pymupdf.open(stream=raw_bytes, filetype="pdf") as sdoc:
        w_a = ocr.page_words(sdoc[0])
        with patch.object(ocr, "_recognize_page", side_effect=AssertionError("expected stream cache hit")):
            w_b = ocr.page_words(sdoc[0])
        assert w_a == w_b

    ocr.cancel_preload()


def test_ocr_region_words_dark_cover_no_hallucination(tmp_path):
    if not ocr.available():
        pytest.skip("RapidOCR not installed")
    # Solid dark book cover (like ia-book-02 p1) must not hallucinate text.
    dark = np.full((842, 595, 3), 10, dtype=np.uint8)
    pdf_path = _make_image_only_pdf(tmp_path / "dark_cover.pdf", dark)
    with pymupdf.open(pdf_path) as doc:
        words = ocr.region_words(doc[0], pymupdf.Rect(50, 50, 250, 180))
        assert words == []


def test_refine_word_boxes_snaps_glyphs_without_absorbing_rule():
    # White canvas 300x50: word1 at x=30..90, word2 at x=125..195, thin underline rule at y=42.
    img = np.full((50, 300, 3), 255, dtype=np.uint8)
    # Draw glyph strokes for word 1 (x=30..88, y=10..36)
    for gx in (30, 46, 62, 78):
        cv2.rectangle(img, (gx, 12), (gx + 10, 35), (20, 20, 20), -1)
    # Draw glyph strokes for word 2 (x=125..185, y=10..36)
    for gx in (125, 141, 157, 173):
        cv2.rectangle(img, (gx, 12), (gx + 10, 35), (20, 20, 20), -1)
    # Draw a long thin horizontal rule across the whole width at y=42..43
    cv2.rectangle(img, (10, 42), (290, 43), (30, 30, 30), -1)

    line_quad = np.array([[28, 10], [190, 10], [190, 45], [28, 45]], dtype=np.float32)
    # Simulated CTC proportional split with left clipping on word 1 (36..88 instead of 30..88)
    tokens = [
        (36.0, 10.0, 88.0, 45.0, "word1"),
        (125.0, 10.0, 179.0, 45.0, "word2"),
    ]
    refined = ocr._refine_word_boxes_to_ink(img, line_quad, tokens)
    assert len(refined) == 2
    x0_1, _, x1_1, _, txt_1 = refined[0]
    x0_2, _, x1_2, _, txt_2 = refined[1]
    assert (txt_1, txt_2) == ("word1", "word2")
    # Word 1 snapped left to include the clipped first glyph (x=30) without absorbing rule (x=10)
    assert 27.0 <= x0_1 <= 32.0, f"word1 left should snap to ~30, got {x0_1}"
    assert 86.0 <= x1_1 <= 92.0, f"word1 right should stay near ~88, got {x1_1}"
    # Word 2 snapped right to include its final glyph (x=183) without absorbing rule (x=290)
    assert 122.0 <= x0_2 <= 127.0, f"word2 left should stay near ~125, got {x0_2}"
    assert 181.0 <= x1_2 <= 187.0, f"word2 right should snap to ~183, got {x1_2}"


# ---------------------------------------------------------------------------
# Class 4: clone_edit.py vertical locality and margin speckle filtering
# ---------------------------------------------------------------------------


def test_clone_edit_vertical_column_stays_local_and_enforces_no_room(tmp_path):
    # Synthetic scanned page (2x resolution: 1190x1684 -> 595x842 pt) with two
    # vertical columns side by side (aspect ratio ~2.7, mimicking kr-assembly).
    scale = 2.0
    w_pt, h_pt = 595.0, 842.0
    img = Image.new("RGB", (int(w_pt * scale), int(h_pt * scale)), (246, 244, 238))
    draw = ImageDraw.Draw(img)
    font = _load_font(26, korean=True)

    # Column 1 (target): 5 stacked characters at x=200..236 px (100..118 pt), y=200..300 px (100..150 pt)
    col1_chars = ["대", "한", "민", "국", "법"]
    for idx, ch in enumerate(col1_chars):
        draw.text((204, 200 + idx * 20), ch, fill=(25, 25, 25), font=font)
    # Column 2 (neighbor right next to it): must stay bit-exact!
    col2_chars = ["국", "회", "의", "원", "회"]
    for idx, ch in enumerate(col2_chars):
        draw.text((264, 200 + idx * 20), ch, fill=(25, 25, 25), font=font)

    src = _make_image_only_pdf(tmp_path / "vertical.pdf", np.asarray(img), page_size=(w_pt, h_pt))
    # Target rect: width=18 pt, height=52 pt -> h/w = 2.89 (tests > 2.0 threshold!)
    target_rect = pymupdf.Rect(100.0, 99.0, 118.0, 151.0)

    # 1) Same-length vertical replacement with reflow=True must stay strictly inside target_rect.
    dst_ok = tmp_path / "vertical_ok.pdf"
    with overlay.open_copy(str(src), str(dst_ok)) as doc:
        rep = clone_edit.edit_printed_document(doc, 1, target_rect, "가한민국법", ocr=False, reflow=True)
        assert rep.get("status") != "no_room"
        overlay.save_incremental(doc)

    with pymupdf.open(src) as d1, pymupdf.open(dst_ok) as d2:
        m = pymupdf.Matrix(2, 2)
        p1 = d1[0].get_pixmap(matrix=m, alpha=False)
        p2 = d2[0].get_pixmap(matrix=m, alpha=False)
        a = np.frombuffer(p1.samples_mv, np.uint8).reshape(p1.height, p1.width, 3)
        b = np.frombuffer(p2.samples_mv, np.uint8).reshape(p2.height, p2.width, 3)
        diff = np.any(a != b, axis=2)
        ir = ((target_rect + (-2, -2, 2, 2)) * m).irect & p2.irect
        inside = int(diff[ir.y0:ir.y1, ir.x0:ir.x1].sum())
        diff[ir.y0:ir.y1, ir.x0:ir.x1] = False
        outside = int(diff.sum())
        assert inside > 20, "expected visible edit inside vertical target"
        assert outside == 0, f"vertical edit leaked {outside} px outside target rect"

    # 2) Doubled-length vertical replacement fits via extended condense/size chain (down to 32.5% floor)
    #    with zero spill, while an extreme 18-char replacement below the floor still returns no_room.
    dst_fit = tmp_path / "vertical_fit.pdf"
    with overlay.open_copy(str(src), str(dst_fit)) as doc:
        rep_fit = clone_edit.edit_printed_document(
            doc, 1, target_rect, "가한민국법대한민법국", ocr=False, reflow=True
        )
        assert rep_fit.get("status") != "no_room"
        overlay.save_incremental(doc)

    dst_nr = tmp_path / "vertical_nr.pdf"
    with overlay.open_copy(str(src), str(dst_nr)) as doc:
        rep_nr = clone_edit.edit_printed_document(
            doc, 1, target_rect, "가한민국법대한민법국가한민국법대한민", ocr=False, reflow=True
        )
        assert rep_nr.get("status") == "no_room"


def test_clone_edit_speckle_margin_vs_real_neighbor(tmp_path):
    scale = 2.0
    w_pt, h_pt = 595.0, 842.0
    font = _load_font(44)

    # Case A: "Terms" with tiny 2x2 scanner dust speckles in the open right margin (including near edge).
    img_a = Image.new("RGB", (int(w_pt * scale), int(h_pt * scale)), (248, 248, 248))
    draw_a = ImageDraw.Draw(img_a)
    draw_a.text((760, 440), "Terms", fill=(20, 20, 20), font=font)
    arr_a = np.asarray(img_a).copy()
    # Add 2x2 px dark dust specks to the right of "Terms" up to the right edge
    for sx, sy in ((960, 462), (1040, 455), (1120, 470), (1178, 465)):
        arr_a[sy:sy + 2, sx:sx + 2] = 30
    src_a = _make_image_only_pdf(tmp_path / "speckles.pdf", arr_a, page_size=(w_pt, h_pt))
    # Tight bounding rect of "Terms" in PDF pt
    gray_a = arr_a[430:510, 750:930].mean(axis=2)
    ys, xs = np.where(gray_a < 180)
    rect_a = pymupdf.Rect(
        (750 + xs.min() - 4) / scale,
        (430 + ys.min() - 4) / scale,
        (750 + xs.max() + 4) / scale,
        (430 + ys.max() + 4) / scale,
    )
    dst_a = tmp_path / "speckles_out.pdf"
    with overlay.open_copy(str(src_a), str(dst_a)) as doc:
        rep_a = clone_edit.edit_printed_document(doc, 1, rect_a, "Xerms", ocr=False, reflow=True)
        assert rep_a.get("status") != "no_room", f"Speckle margin should not trigger no_room: {rep_a}"
        overlay.save_incremental(doc)

    with pymupdf.open(src_a) as d1, pymupdf.open(dst_a) as d2:
        m = pymupdf.Matrix(2, 2)
        p1 = d1[0].get_pixmap(matrix=m, alpha=False)
        p2 = d2[0].get_pixmap(matrix=m, alpha=False)
        a = np.frombuffer(p1.samples_mv, np.uint8).reshape(p1.height, p1.width, 3)
        b = np.frombuffer(p2.samples_mv, np.uint8).reshape(p2.height, p2.width, 3)
        diff = np.any(a != b, axis=2)
        ir = ((rect_a + (-2, -2, 2, 2)) * m).irect & p2.irect
        inside = int(diff[ir.y0:ir.y1, ir.x0:ir.x1].sum())
        diff[ir.y0:ir.y1, ir.x0:ir.x1] = False
        outside = int(diff.sum())
        assert inside > 30
        assert outside == 0, f"Speckles in empty margin should not be shifted (outside={outside} px)"

    # Case B: Real neighbor word "Beta" to the right of "Alpha" must STILL shift when "Alpha" grows.
    img_b = Image.new("RGB", (int(w_pt * scale), int(h_pt * scale)), (248, 248, 248))
    draw_b = ImageDraw.Draw(img_b)
    draw_b.text((160, 440), "Alpha", fill=(20, 20, 20), font=font)
    draw_b.text((310, 440), "Beta", fill=(20, 20, 20), font=font)
    arr_b = np.asarray(img_b)
    gray_b = arr_b[430:510, 150:290].mean(axis=2)
    ys, xs = np.where(gray_b < 180)
    rect_b = pymupdf.Rect(
        (150 + xs.min() - 4) / scale,
        (430 + ys.min() - 4) / scale,
        (150 + xs.max() + 4) / scale,
        (430 + ys.max() + 4) / scale,
    )
    src_b = _make_image_only_pdf(tmp_path / "neighbor.pdf", arr_b, page_size=(w_pt, h_pt))
    dst_b = tmp_path / "neighbor_out.pdf"
    with overlay.open_copy(str(src_b), str(dst_b)) as doc:
        rep_b = clone_edit.edit_printed_document(doc, 1, rect_b, "AlphaLonger", ocr=False, reflow=True)
        assert rep_b.get("status") != "no_room"
        assert rep_b.get("clusters_shifted", 0) >= 1, f"Real neighbor word should shift: {rep_b}"
        overlay.save_incremental(doc)


# ---------------------------------------------------------------------------
# Class 1 & 4: web/ocr_bridge.py padding, capping, dark-cover guard, CTC spans
# ---------------------------------------------------------------------------


def test_web_ocr_bridge_padding_capping_guard_spans_and_cache(tmp_path):
    calls: list[tuple[str, tuple[int, ...], float]] = []
    det_inputs: list[np.ndarray] = []

    class _FakeJsProxy:
        def __init__(self, obj):
            self._obj = obj

        def to_py(self):
            return self._obj

    async def fake_run_ocr_model(name, array, with_scores=False, with_spans=False):
        arr = np.asarray(array)
        calls.append((name, arr.shape, float(arr.mean())))
        if name == "detector":
            det_inputs.append(arr.copy())
            _, _, H, W = arr.shape
            prob = np.zeros((1, 1, H, W), dtype=np.float32)
            # Emit one text box in the center of the strip
            prob[0, 0, H // 4 : (3 * H) // 4, W // 8 : (7 * W) // 8] = 0.9
            return _FakeJsProxy(prob)
        # Recognizer: return JSON-encoded 4-tuple CTC spans when requested
        if with_spans:
            items = [
                ["Hello World", 0.95, [
                    ["H", 0.99, 2, 4], ["e", 0.98, 5, 7], ["l", 0.99, 8, 9], ["l", 0.99, 10, 11], ["o", 0.99, 12, 14],
                    [" ", 0.99, 15, 18],
                    ["W", 0.99, 19, 22], ["o", 0.99, 23, 25], ["r", 0.99, 26, 27], ["l", 0.99, 28, 29], ["d", 0.99, 30, 32],
                ], 40]
                for _ in range(arr.shape[0])
            ]
            return json.dumps(items)
        return json.dumps([["Hello World", 0.95] for _ in range(arr.shape[0])])

    fake_js = types.SimpleNamespace(run_ocr_model=fake_run_ocr_model)
    fake_ffi = types.SimpleNamespace(to_js=lambda x: x)
    with patch.dict(sys.modules, {"js": fake_js, "pyodide": types.SimpleNamespace(ffi=fake_ffi), "pyodide.ffi": fake_ffi}):
        bridge = _import_ocr_bridge()
        bridge._CACHE.clear()

        # 1) Wide aged-paper strip (aspect > 8:1) must pad with paper color, NOT black!
        strip = np.full((24, 300, 3), (220, 210, 190), dtype=np.uint8)
        cv2.rectangle(strip, (40, 6), (120, 18), (25, 25, 25), -1)
        cv2.rectangle(strip, (150, 6), (240, 18), (25, 25, 25), -1)
        strip_pdf = _make_image_only_pdf(tmp_path / "strip.pdf", strip, page_size=(180.0, 14.0))

        with pymupdf.open(strip_pdf) as doc:
            words = asyncio.run(bridge.recognize(doc[0], region=True))
        assert len(det_inputs) == 1
        # Detector input is normalized (img/255 - mean)/std; padded border rows (top 10 px)
        # for paper~(220,210,190) are positive (> +1.0), whereas solid black (0,0,0) is ~ -2.0!
        top_border_mean = float(det_inputs[0][0, :, :8, :].mean())
        assert top_border_mean > 0.5, f"Expected paper-colored padding (>0.5), got {top_border_mean:.2f}"
        # Region detector limit must be capped at <= 640
        assert max(det_inputs[0].shape[2:]) <= 640
        # CTC spans split "Hello World" into two distinct words
        assert [w[4] for w in words] == ["Hello", "World"]
        assert words[0][2] < words[1][0], "Split words should not overlap"

        # 2) Cache hit on identical page
        prev_calls = len(calls)
        with pymupdf.open(strip_pdf) as doc:
            words_cached = asyncio.run(bridge.recognize(doc[0], region=True))
        assert len(calls) == prev_calls, "Expected LRU cache hit in web/ocr_bridge.py"
        assert words_cached == words

        # 3) Dark cover guard: detector returns empty prob map -> region fallback must NOT run on black cover
        async def empty_det_model(name, array, with_scores=False, with_spans=False):
            arr = np.asarray(array)
            if name == "detector":
                return _FakeJsProxy(np.zeros((1, 1, arr.shape[2], arr.shape[3]), dtype=np.float32))
            raise AssertionError("Recognizer must not run on solid dark cover")

        bridge.run_ocr_model = empty_det_model
        bridge._CACHE.clear()
        dark_pdf = _make_image_only_pdf(tmp_path / "dark.pdf", np.full((120, 200, 3), 8, dtype=np.uint8), page_size=(120.0, 72.0))
        with pymupdf.open(dark_pdf) as doc:
            assert asyncio.run(bridge.recognize(doc[0], region=True)) == []


# ---------------------------------------------------------------------------
# Classes 1, 2, 3, 4: scan.js, web/ocr.mjs, web/worker.js via Node
# ---------------------------------------------------------------------------


def test_scan_js_blank_rect_and_style_override():
    scan_uri = (ROOT / "src/pdf_patch/ui_static/scan.js").resolve().as_uri()
    out = _run_node_module(f"""
import * as scan from {json.dumps(scan_uri)};
const size = [595, 728];
const words = [
  // 75 pt vertical column (must be ignored!)
  {{ rect: [40, 640, 56, 715], text: null }},
  // 3.5 pt scanner dust speck (must be ignored!)
  {{ rect: [48, 710, 51, 713.5], text: null }},
  // Real horizontal line nearby (14 pt tall)
  {{ rect: [100, 690, 240, 704], text: null }},
];
// Near bottom margin: y = 716.3 -> availHalf = 11.7 -> symmetric centering!
const bottom = scan.blankRect([49.1, 716.3], words, size);
// Near top margin: y = 12 -> symmetric centering!
const top = scan.blankRect([427.3, 12], words, [497.3, 708.5]);
// Page with ONLY vertical columns -> falls back cleanly to 13 pt default
const vertOnly = scan.blankRect([200, 300], [{{ rect: [180, 250, 196, 330], text: null }}], size);
// Style override sets minHeight="0" and boxSizing="border-box"
const fakeInput = {{ style: {{}} }};
scan.styleBlankInput(fakeInput, bottom, 1000, size[1]);
process.stdout.write(JSON.stringify({{ bottom, top, vertOnly, style: fakeInput.style }}));
""")
    for label, rect, at in (
        ("bottom", out["bottom"], [49.1, 716.3]),
        ("top", out["top"], [427.3, 12.0]),
        ("vertOnly", out["vertOnly"], [200.0, 300.0]),
    ):
        x0, y0, x1, y1 = rect
        assert abs(x0 - at[0]) <= 1e-6, f"{label}: left drifted"
        assert abs((y0 + y1) / 2 - at[1]) <= 1e-6, f"{label}: vertical midpoint drifted ({rect} vs {at})"
        assert (x1 - x0) <= 220.0 + 1e-6, f"{label}: width oversized"
        assert 8.0 <= (y1 - y0) <= 37.0, f"{label}: height out of range ({y1 - y0})"
    assert out["style"]["minHeight"] == "0"
    assert out["style"]["boxSizing"] == "border-box"


def test_scan_js_hittest_rejects_false_ink_box_on_blank_paper():
    scan_uri = (ROOT / "src/pdf_patch/ui_static/scan.js").resolve().as_uri()
    out = _run_node_module(f"""
import * as scan from {json.dumps(scan_uri)};
const hitCalls = [];
const ctrl = scan.createScan({{
  state: () => ({{ info: {{ scanned_pages: [1], sizes: [[595, 842]] }}, mode: 1 }}),
  post: async (path, body) => {{
    hitCalls.push({{ path, body }});
    // Blank paper inside a wide merged ink-* run returns ink: false
    return {{ ink: false }};
  }},
  t: k => k, action: fn => fn(), commitEditor: async () => {{}},
  openField: () => {{}}, changed: () => {{}}, status: () => {{}},
}});
const mergedInk = {{ rect: [59.5, 33.5, 303.1, 52.8], text: null, line: "ink-0", layer_rect: null }};
const resolved = await ctrl.resolveTarget({{
  page: 1, at: [152.8, 34.8], end: null, whole: false,
  words: [mergedInk, {{ rect: [60, 80, 180, 94], text: null }}],
  size: [595, 842], scan: true, first: mergedInk, selected: [mergedInk], scope: "word",
}});
ctrl.dispose();
process.stdout.write(JSON.stringify({{ resolved, hitCalls }}));
""")
    assert out["resolved"]["scope"] == "blank"
    assert len(out["hitCalls"]) == 1
    assert out["hitCalls"][0]["path"] == "hit"
    bx0, by0, bx1, by1 = out["resolved"]["selected"][0]["rect"]
    assert abs(bx0 - 152.8) <= 0.1
    assert abs((by0 + by1) / 2 - 34.8) <= 0.1


def test_scan_js_capped_read_rect_and_pick_word():
    scan_uri = (ROOT / "src/pdf_patch/ui_static/scan.js").resolve().as_uri()
    out = _run_node_module(f"""
import * as scan from {json.dumps(scan_uri)};
const size = [612, 792];
// 1) Tiny 'i' fragment inside 'going' gets >= ±48 pt horizontal context
const tiny = scan.cappedReadRect([200, 150], [198, 144, 202, 156], [], size);
// 2) Giant 450 pt full-line ink slab is capped to <= 200 x 130 pt around click
const slab = scan.cappedReadRect([300, 200], [50, 192, 500, 208], [], size);
// 3) Merged multi-column slab gets vertical ±55 pt context but stays <= 200 x 130 pt
const colSlab = scan.cappedReadRect([150, 350], [50, 335, 350, 375], [], size);
// 4) pickRecognizedWord NEVER snaps to a distant word 25 pt away and shrinks giant slab
const distant = scan.pickRecognizedWord(
  [{{ text: "마", rect: [100, 300, 116, 316] }}],
  [108, 345],
  [50, 280, 350, 420],
  {{ size }},
);
// 5) pickRecognizedWord adopts the tight OCR box when it contains `at`
const exact = scan.pickRecognizedWord(
  [{{ text: "Terms", rect: [386, 224, 445, 255] }}, {{ text: "Other", rect: [480, 224, 530, 255] }}],
  [415, 240],
  [50, 220, 540, 260],
  {{ size }},
);
process.stdout.write(JSON.stringify({{ tiny, slab, colSlab, distant, exact }}));
""")
    assert out["tiny"][2] - out["tiny"][0] >= 96.0
    assert out["slab"][2] - out["slab"][0] <= 200.0 + 1e-6
    assert out["slab"][3] - out["slab"][1] <= 130.0 + 1e-6
    assert out["colSlab"][2] - out["colSlab"][0] <= 200.0 + 1e-6
    assert 108.0 <= (out["colSlab"][3] - out["colSlab"][1]) <= 130.0 + 1e-6
    assert out["distant"]["matched"] is False
    assert out["distant"]["text"] == ""
    assert (out["distant"]["rect"][2] - out["distant"]["rect"][0]) <= 50.0
    assert (out["distant"]["rect"][3] - out["distant"]["rect"][1]) <= 25.0
    assert out["exact"]["matched"] is True
    assert out["exact"]["text"] == "Terms"
    assert out["exact"]["rect"] == [386, 224, 445, 255]


def test_scan_js_inline_progress_stall_reset_and_preload_lifecycle():
    scan_uri = (ROOT / "src/pdf_patch/ui_static/scan.js").resolve().as_uri()
    out = _run_node_module(f"""
import * as scan from {json.dumps(scan_uri)};
const ko23 = scan.formatOcrProgress({{ stage: "download", done: 23e6, total: 35e6 }}, "ko", "글자 읽는 중…");
const en23 = scan.formatOcrProgress({{ stage: "download", done: 23e6, total: 35e6 }}, "en", "Reading text…");
const koInit = scan.formatOcrProgress({{ stage: "init", done: 1, total: 2 }}, "ko", "글자 읽는 중…");

// DOM fallback reader for web/app.mjs #load-meter
const fakeDoc = {{
  getElementById(id) {{
    if (id === "load-meter") return {{ hidden: false }};
    if (id === "load-caption") return {{ textContent: "글자 인식 모델 준비 중 · 23.0 / 35.0 MB" }};
    if (id === "load-progress") return {{ value: 23e6, max: 35e6, hasAttribute: () => true }};
    return null;
  }},
}};
const domProg = scan.readDomOcrProgress(fakeDoc);

// Preload lifecycle + progress-aware stall timeout
const events = [];
let resolveRead;
const ctrl = scan.createScan({{
  state: () => ({{ info: {{ scanned_pages: [1], sizes: [[595, 842]] }}, mode: 1 }}),
  post: (path) => {{
    events.push("post:" + path);
    return new Promise(r => {{ resolveRead = r; }});
  }},
  t: k => ({{ "ui.readingText": "글자 읽는 중…", "ui.typePrinted": "직접 입력", "ui.printedKeys": "완료", "ui.retryRead": "실패" }}[k] || k),
  action: fn => fn(), commitEditor: async () => {{}}, openField: () => {{}}, changed: () => {{}},
  status: msg => events.push("status:" + msg),
  lang: () => "ko",
  transport: () => ({{
    preloadOcr: () => {{ events.push("preload"); return Promise.resolve({{ ready: true }}); }},
    cancelOcrPreload: () => {{ events.push("cancel"); }},
  }}),
  stallTimeoutMs: 120,
  maxWaitMs: 2000,
}});

// Opening scanned PDF triggers preload; opening native PDF cancels preload
ctrl.onDocumentOpen({{ loaded: true, doc_id: 1, scanned_pages: [1], ocr_pages: [1], allow_ocr: true }});
ctrl.onDocumentOpen({{ loaded: true, doc_id: 2, scanned_pages: [], ocr_pages: [], allow_ocr: true }});
ctrl.onDocumentOpen({{ loaded: true, doc_id: 3, scanned_pages: [1], ocr_pages: [1], allow_ocr: true }});

// Active readRegion updates input.placeholder and resets stall timer on progress ticks
const input = {{ placeholder: "", value: "", readOnly: true, select() {{}} }};
const current = {{ rect: [100, 100, 160, 118], original: "", loading: true }};
const p = ctrl.readRegion({{
  page: 1, at: [130, 109], rect: current.rect, contextRects: [], size: [595, 842],
  whole: false, end: null, input, current, isCurrent: () => true,
  onPosition: () => {{}}, onSized: () => {{}},
}});
await new Promise(r => setTimeout(r, 60));
ctrl.notifyProgress({{ stage: "download", done: 23e6, total: 35e6 }});
const phDuringDownload = input.placeholder;
await new Promise(r => setTimeout(r, 80));
// Total elapsed 140ms > stallTimeoutMs(120ms), yet still loading because progress reset the timer!
const stillLoadingAfterProgress = current.loading;
resolveRead({{ words: [{{ text: "신청서", rect: [100, 100, 160, 118] }}] }});
await p;
ctrl.dispose();
process.stdout.write(JSON.stringify({{
  ko23, en23, koInit, domProg, phDuringDownload, stillLoadingAfterProgress,
  finalValue: input.value, finalReadOnly: input.readOnly, events,
}}));
""")
    assert out["ko23"] == "글자 읽는 중… 23/35 MB"
    assert out["en23"] == "Reading text… 23/35 MB"
    assert out["koInit"] == "글자 읽는 중… 모델 준비 중 (1/2)"
    assert out["domProg"] == {"stage": "download", "done": 23e6, "total": 35e6}
    assert out["phDuringDownload"] == "글자 읽는 중… 23/35 MB"
    assert out["stillLoadingAfterProgress"] is True
    assert out["finalValue"] == "신청서"
    assert out["finalReadOnly"] is False
    assert out["events"][:3] == ["preload", "cancel", "preload"]


def test_web_ocr_mjs_spans_progress_and_dispose():
    ocr_uri = (ROOT / "web/ocr.mjs").resolve().as_uri()
    out = _run_node_module(f"""
import {{ createOCR, decode }} from {json.dumps(ocr_uri)};
// Verify decode() with CTC timestep spans: dict = ["", "A", "B", " "]
// Timesteps: [blank, A, A, blank, B, blank] -> A at [1,3), B at [4,5)
const dict = ["", "A", "B", " "];
const T = 6, C = 4;
const data = new Float32Array(T * C);
const seq = [0, 1, 1, 0, 2, 0];
for (let t = 0; t < T; t++) data[t * C + seq[t]] = 0.95;
const [withSpans] = decode({{ dims: [1, T, C], data }}, dict, true, true);
const [legacyScores] = decode({{ dims: [1, T, C], data }}, dict, true, false);
const [legacyPlain] = decode({{ dims: [1, T, C], data }}, dict, false, false);

// Verify createOCR progress events and dispose()
const prog = [];
let released = 0;
const fakeOrt = {{
  env: {{ wasm: {{}} }},
  Tensor: class {{ constructor(t, d, dims) {{ this.type = t; this.data = d; this.dims = dims; }} dispose() {{}} }},
  InferenceSession: {{
    async create() {{
      return {{
        inputNames: ["x"], outputNames: ["y"],
        async run() {{ return {{ y: {{ dims: [1, T, C], data, dispose() {{}} }} }}; }},
        async release() {{ released++; }},
      }};
    }},
  }},
}};
// Build minimal valid ONNX protobuf metadata_props (field 14 -> field 1: "character", field 2: "A\\nB")
function pbBytes(fieldNo, bytes) {{
  return [(fieldNo << 3) | 2, bytes.length, ...bytes];
}}
const enc = s => [...new TextEncoder().encode(s)];
const metaEntry = [...pbBytes(1, enc("character")), ...pbBytes(2, enc("A\\nB"))];
const fakeRecModel = new Uint8Array(pbBytes(14, metaEntry));

const eng = await createOCR(fakeOrt, "https://example.test/runtime/", new Uint8Array([1]), new Uint8Array([2]), fakeRecModel, p => prog.push(p));
const fakeArray = {{
  getBuffer: () => ({{ data: new Float32Array(1), shape: [1, 3, 48, 32], release() {{}} }}),
}};
const runJson = await eng.run("recognizer", fakeArray, true, true);
await eng.dispose();
process.stdout.write(JSON.stringify({{ withSpans, legacyScores, legacyPlain, runParsed: JSON.parse(runJson), prog, released }}));
""")
    text, scores, spans, steps = out["withSpans"]
    assert text == "AB"
    assert scores == [pytest.approx(0.95, abs=1e-4), pytest.approx(0.95, abs=1e-4)]
    assert steps == 6
    assert spans == [["A", pytest.approx(0.95, abs=1e-4), 1, 3], ["B", pytest.approx(0.95, abs=1e-4), 4, 5]]
    assert out["legacyScores"][0] == "AB"
    assert out["legacyScores"][1] == [pytest.approx(0.95, abs=1e-4), pytest.approx(0.95, abs=1e-4)]
    assert out["legacyPlain"] == "AB"
    assert out["runParsed"][0][0] == "AB"
    assert out["runParsed"][0][3] == 6
    assert [p["stage"] for p in out["prog"]] == ["init", "init", "ready"]
    assert out["released"] == 2


def test_web_worker_js_priority_queue_stale_drop_and_preload():
    worker_path = str((ROOT / "web/worker.js").resolve())
    out = _run_node_module(f"""
import fs from "node:fs";
import vm from "node:vm";

const posted = [];
const order = [];
let releaseFirst;
let ocrAssetsGate;

const context = vm.createContext({{
  console, URL, Response, Request, TextEncoder, TextDecoder, MessageChannel,
  setTimeout, clearTimeout, Uint8Array, Promise, Map, Object, Error, String, JSON,
  location: new URL("https://example.test/v/1/worker.js"),
  postMessage(msg) {{
    posted.push(msg);
    if (msg.ocr === "assets") {{
      ocrAssetsGate = () => msg.port.postMessage({{
        buffers: {{
          "runtime/ort-wasm-simd-threaded.wasm": new ArrayBuffer(4),
          "models/PP-OCRv6_det_small.onnx": new ArrayBuffer(4),
          "models/korean_PP-OCRv5_rec_mobile.onnx": new ArrayBuffer(4),
        }},
      }});
    }}
  }},
  importScripts() {{}},
  loadPyodide: async () => ({{
    loadPackage: async () => {{}},
    FS: {{ mkdir() {{}} }},
    unpackArchive() {{}},
    runPython: () => async (method, path) => {{
      order.push(path);
      if (path === "/api/page/1") {{
        await new Promise(r => {{ releaseFirst = r; }});
      }}
      const body = new TextEncoder().encode(JSON.stringify({{ ok: path }}));
      return {{ status: 200, headers: {{ "Content-Type": "application/json" }}, body }};
    }},
  }}),
}});
vm.runInContext("this.self = this;", context);
const src = fs.readFileSync({json.dumps(worker_path)}, "utf8");
new vm.Script(src, {{ filename: "worker.js" }}).runInContext(context);

function send(msg) {{
  context.onmessage({{ data: msg }});
}}

// 1) Boot worker
send({{ id: 1, op: "boot", buffers: {{ "python.zip": new ArrayBuffer(4) }}, wheel: "pymupdf.whl" }});
await new Promise(r => setTimeout(r, 30));

// 2) Start /api/page/1 (holds queue), then enqueue low-priority /api/ocr & /api/thumb/2,
//    then high-priority /api/read-region and /api/download!
send({{ id: 2, op: "request", method: "GET", path: "/api/page/1", headers: {{}}, bytes: new ArrayBuffer(0) }});
await new Promise(r => setTimeout(r, 10));
send({{ id: 3, op: "request", method: "POST", path: "/api/ocr", headers: {{}}, bytes: new ArrayBuffer(0) }});
send({{ id: 4, op: "request", method: "GET", path: "/api/thumb/2", headers: {{}}, bytes: new ArrayBuffer(0) }});
send({{ id: 5, op: "request", method: "POST", path: "/api/read-region", headers: {{}}, bytes: new ArrayBuffer(0) }});
send({{ id: 6, op: "request", method: "GET", path: "/api/download", headers: {{}}, bytes: new ArrayBuffer(0) }});
releaseFirst();
await new Promise(r => setTimeout(r, 30));

// 3) Enqueue /api/page/1 + /api/ocr, then /api/upload -> stale /api/ocr must be dropped with 409!
send({{ id: 7, op: "request", method: "GET", path: "/api/page/1", headers: {{}}, bytes: new ArrayBuffer(0) }});
await new Promise(r => setTimeout(r, 10));
send({{ id: 8, op: "request", method: "POST", path: "/api/ocr", headers: {{}}, bytes: new ArrayBuffer(0) }});
send({{ id: 9, op: "request", method: "POST", path: "/api/upload", headers: {{}}, bytes: new ArrayBuffer(0) }});
releaseFirst();
await new Promise(r => setTimeout(r, 30));

// 4) Background ocr-preload + ocr-cancel runs outside request queue and cancels cleanly before ORT init
send({{ id: 10, op: "ocr-preload" }});
await new Promise(r => setTimeout(r, 10));
send({{ id: 11, op: "ocr-cancel" }});
ocrAssetsGate();
await new Promise(r => setTimeout(r, 30));

const dropped = posted.find(m => m.id === 8);
const preloadReply = posted.find(m => m.id === 10);
process.stdout.write(JSON.stringify({{
  order,
  droppedStatus: dropped?.status,
  preloadReply,
}}));
""")
    # Interactive /api/read-region and /api/download MUST execute BEFORE /api/ocr and /api/thumb/2!
    assert out["order"][:5] == ["/api/page/1", "/api/read-region", "/api/download", "/api/ocr", "/api/thumb/2"]
    # Stale /api/ocr dropped with HTTP 409 on /api/upload without ever executing!
    assert out["droppedStatus"] == 409
    assert out["order"][5:] == ["/api/page/1", "/api/upload"]
    # Background preload canceled cleanly
    assert out["preloadReply"].get("canceled") is True
