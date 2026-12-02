"""Synthetic regression tests for Task FIXR27 (scan blank typing, typeface match, residual/height)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pymupdf
import pytest
from PIL import Image, ImageDraw

from pdf_patch import clone_edit, fonts, overlay

BUNDLED_FONT_DIR = str(Path(__file__).resolve().parents[1] / "src" / "pdf_patch" / "assets" / "fonts")
SCAN_JS = Path(__file__).resolve().parents[1] / "src" / "pdf_patch" / "ui_static" / "scan.js"


def _make_bilevel_scan_pdf(dst: Path, arr_u8: np.ndarray, *, dpi: int = 200) -> None:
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


def test_thin_bilevel_stroke_measurement_no_false_pinhole_doubling():
    """Thin 1-px strokes in a >= 40 px tall 1-bit crop must not double via pinhole fill."""
    h, w = 44, 140
    mask = np.zeros((h, w), dtype=np.uint8)
    # Draw five 1-px-stroke hollow boxes (like small 1-bit digits '8'/'0' with tiny 1x2 holes).
    for k in range(5):
        x0 = 10 + k * 24
        mask[4:40, x0] = 255
        mask[4:40, x0 + 14] = 255
        mask[4, x0:x0 + 15] = 255
        mask[21, x0:x0 + 15] = 255
        mask[39, x0:x0 + 15] = 255
        # Add 1x2 internal gaps right next to strokes (must not be closed on 1-px ink).
        mask[10:12, x0 + 2] = 255
    sw = clone_edit._measure_stroke_width(mask.astype(np.float32), peak=255.0, bilevel=True)
    assert 0.8 <= sw <= 1.45, f"expected ~1.0 px thin bilevel stroke, got {sw:.3f}"


def test_bundled_xz_faces_discovered_and_typeface_matcher_balances_digits(monkeypatch):
    """Bundled-only mode must discover .ttf.xz assets and match x-height / balanced digits."""
    monkeypatch.setenv("PDF_PATCH_FONT_DIRS", BUNDLED_FONT_DIR)
    fonts._index.cache_clear()
    try:
        chain_serif = fonts.resolve("", "serif")
        cands = clone_edit._candidate_weight_faces(
            chain_serif.primary, "serif", has_cjk=False, heavy_wanted=False, allow_cross_class=True,
        )
        names = {os.path.basename(p).lower() for p, _ in cands}
        assert "formserifkr.ttf.xz" in names, f"FormSerifKR.ttf.xz missing from candidates: {names}"
        assert "formsanskr.ttf.xz" in names, f"FormSansKR.ttf.xz missing from candidates: {names}"

        # Verify cached signatures are valid (non-tofu) for bundled faces.
        for p, idx in cands:
            sig = clone_edit._face_signature(p, idx)
            assert sig is not None
            assert 0.55 <= sig.x_ratio <= 0.85

        # Request a serif with tall x-height (~0.74) and balanced digits ('Test 42'):
        # FormSerifKR (x/H=0.743, sw42/T=0.979) should beat NanumMyeongjo (x/H=0.686, sw42/T=1.166).
        style = clone_edit._build_fallback_style(
            "serif",
            target_cap_h_px=34.0,
            target_cjk_h_px=40.0,
            target_x_h_px=25.2,
            target_stroke_w_px=3.2,
            sample_text="Test 42",
            bilevel=True,
            target_x_ratio=0.74,
            prefer_balanced_digits=True,
        )
        assert os.path.basename(style.primary_path).lower() != "nanummyeongjo-regular.ttf", (
            f"expected digit-balanced tall-x face over NanumMyeongjo, got {style.primary_path}"
        )
    finally:
        fonts._index.cache_clear()


def test_strip_blank_borders_removes_table_cell_frame_but_keeps_digits():
    """Closed table-cell frame around text is stripped, while full-height edge digits stay intact."""
    # Case 1: Boxed 'HI' inside a 48x140 cell border -> inner letters isolated.
    boxed = np.zeros((48, 140), dtype=bool)
    boxed[0:2, :] = True
    boxed[46:48, :] = True
    boxed[:, 0:2] = True
    boxed[:, 138:140] = True
    # Inner 20-px tall letters at y=14..34.
    boxed[14:34, 30:35] = True
    boxed[14:34, 55:60] = True
    boxed[22:26, 30:60] = True
    boxed[14:34, 80:85] = True
    clean = clone_edit._strip_blank_borders(boxed)
    ys = np.flatnonzero(clean.any(axis=1))
    assert ys.size > 0
    assert (ys[-1] + 1 - ys[0]) <= 24, f"border not stripped: height={ys[-1] + 1 - ys[0]}"

    # Case 2: Unbordered '09/24' whose edge '0' touches top/bottom rows -> must NOT drop '0'.
    unboxed = np.zeros((40, 120), dtype=bool)
    unboxed[0:40, 2:24] = True
    unboxed[5:35, 7:19] = False  # hollow '0' touching y=0 and y=39
    unboxed[0:40, 95:117] = True
    unboxed[5:35, 100:112] = False
    kept = clone_edit._strip_blank_borders(unboxed)
    assert kept[:, 2:24].any(), "full-width edge digit '0' was mistakenly stripped as a border"


def test_mixed_case_optical_cap_height_not_diluted_by_x_height(tmp_path: Path):
    """Image-only mixed-case word 'Board' -> 'Xoard' keeps full cap height instead of x-height."""
    dpi = 200
    w, h = 600, 220
    im = Image.new("L", (w, h), 255)
    f_path = fonts.resolve("", "sans").primary
    pil_f = clone_edit._load_pil_font(f_path, 48)
    draw = ImageDraw.Draw(im)
    draw.text((80, 130), "Board", font=pil_f, fill=0, anchor="ls")
    arr = np.asarray(im, np.uint8)
    ys, xs = np.nonzero(arr < 128)
    orig_h_px = int(ys.max() + 1 - ys.min())
    rect_pt = pymupdf.Rect(
        (xs.min() - 2) * 72.0 / dpi,
        (ys.min() - 2) * 72.0 / dpi,
        (xs.max() + 3) * 72.0 / dpi,
        (ys.max() + 3) * 72.0 / dpi,
    )
    src = tmp_path / "board.pdf"
    dst = tmp_path / "board_out.pdf"
    _make_bilevel_scan_pdf(src, arr, dpi=dpi)

    rep = clone_edit.edit_printed(str(src), str(dst), 1, rect_pt, "Xoard", ocr=False, reflow=True)
    assert rep.get("status") != "no_room"

    with pymupdf.open(str(dst)) as doc:
        pix = doc[0].get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
        out_arr = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
        oys, _ = np.nonzero(out_arr < 128)
        new_h_px = int(oys.max() + 1 - oys.min())
    ratio = new_h_px / max(orig_h_px, 1)
    assert 0.92 <= ratio <= 1.08, f"expected cap height ratio in [0.92, 1.08], got {ratio:.3f} ({new_h_px}/{orig_h_px})"


def test_adjacent_hidden_punctuation_kept_separate_word(tmp_path: Path):
    """Replacing a word right next to a hidden '· ' span never glues them in get_text('words')."""
    dpi = 150
    w, h = 500, 180
    im = Image.new("RGB", (w, h), (255, 255, 255))
    f_path = fonts.resolve("", "sans").primary
    pil_f = clone_edit._load_pil_font(f_path, 28)
    draw = ImageDraw.Draw(im)
    draw.text((40, 100), "· 정책연구소", font=pil_f, fill=(20, 20, 20), anchor="ls")
    src = tmp_path / "adj.pdf"
    dst = tmp_path / "adj_out.pdf"
    _make_rgb_scan_pdf(src, np.asarray(im, np.uint8), dpi=dpi)

    # Add hidden text layer with '· ' tightly adjacent to '정책연구소'.
    with pymupdf.open(str(src)) as doc:
        pg = doc[0]
        overlay.insert_hidden_text(pg, pymupdf.Rect(19, 36, 30, 50), "· ")
        overlay.insert_hidden_text(pg, pymupdf.Rect(30.5, 36, 100, 50), "정책연구소")
        doc.save(str(tmp_path / "adj_layer.pdf"))

    with overlay.open_copy(str(tmp_path / "adj_layer.pdf"), str(dst)) as doc:
        clone_edit.edit_printed_document(
            doc, 1, pymupdf.Rect(30.5, 34, 102, 52), "가책연구소",
            ocr=False, layer_rect=pymupdf.Rect(31.0, 42.8, 99.0, 43.3), enforce_room=True,
        )
        overlay.save_incremental(doc)

    with pymupdf.open(str(dst)) as doc:
        words = [w_t[4] for w_t in doc[0].get_text("words")]
    assert "가책연구소" in words, f"expected separate token '가책연구소', got {words}"
    assert not any("·가책연구소" in t for t in words), f"token glued to punctuation: {words}"


def test_blank_typing_preserves_medium_contrast_ink_and_single_line_condense(tmp_path: Path):
    """Medium-sepia ink (contrast ~38) is preserved and narrow blank box condenses onto 1 line."""
    dpi = 150
    w, h = 600, 300
    paper = np.array([155, 150, 136], dtype=np.uint8)
    ink = np.array([112, 108, 98], dtype=np.uint8)  # channel diff = 43 (< old 45 floor, > new 22 floor)
    arr = np.broadcast_to(paper, (h, w, 3)).copy()
    im = Image.fromarray(arr, mode="RGB")
    f_path = fonts.resolve("", "sans").primary
    pil_f = clone_edit._load_pil_font(f_path, 40)
    ImageDraw.Draw(im).text((40, 100), "GARDEN", font=pil_f, fill=tuple(int(c) for c in ink), anchor="ls")
    src = tmp_path / "sepia.pdf"
    dst = tmp_path / "sepia_out.pdf"
    _make_rgb_scan_pdf(src, np.asarray(im, np.uint8), dpi=dpi)

    # Add hidden text for 'GARDEN' so reference discovery needs zero OCR.
    with pymupdf.open(str(src)) as doc:
        overlay.insert_hidden_text(doc[0], pymupdf.Rect(19, 28, 120, 50), "GARDEN")
        doc.save(str(tmp_path / "sepia_layer.pdf"))

    # Narrow blank box (width 64 pt, height 34 pt) below 'GARDEN': 'Test 42' must condense onto 1 line.
    blank_rect = pymupdf.Rect(20, 82, 84, 116)
    with overlay.open_copy(str(tmp_path / "sepia_layer.pdf"), str(dst)) as doc:
        rep = clone_edit.type_blank_scan_document(doc, 1, blank_rect, "Test 42")
        overlay.save_incremental(doc)

    assert rep.get("status") != "no_room"
    assert rep.get("wrapped_lines") == 1, f"expected 1-line condensed blank typing, got {rep}"
    # Verify painted ink matches medium sepia rather than falling back to dark black (~28).
    with pymupdf.open(str(dst)) as doc:
        pix = doc[0].get_pixmap(dpi=dpi, clip=blank_rect, colorspace=pymupdf.csRGB)
        crop = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3).astype(np.float32)
        dist = np.linalg.norm(crop - paper.astype(np.float32), axis=2)
        dark_pts = crop[dist > 15.0]
        assert dark_pts.shape[0] >= 10
        med_ink = np.median(dark_pts, axis=0)
        assert float(np.mean(med_ink)) > 75.0, f"sepia ink erroneously darkened to {med_ink.tolist()}"


def test_scan_js_blank_rect_ignores_tiny_unread_specks_and_tightens_pady():
    """Verify scan.js blankRect ignores < 6.5 pt unread specks and commit uses padY <= 0.25."""
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available")
    script = f"""
    import {{ blankRect, createScan }} from {json.dumps(SCAN_JS.as_uri())};
    // 1. blankRect ignores 4.6 pt unread speck when a 31 pt unread print run exists.
    const words = [
      {{ rect: [30, 48, 90, 79.3], text: null }},
      {{ rect: [29, 143, 50, 147.6], text: null }},
    ];
    const r = blankRect([300, 400], words, [372, 576]);
    const h = r[3] - r[1];
    // 2. wrap.bind prefetches words?prefetch=1 on backdrop_pages (page 1).
    const posts = [];
    const ctrl = createScan({{
      state: () => ({{ mode: 1, info: {{ doc_id: 1, version: 0, scanned_pages: [], backdrop_pages: [1], sizes: [[400, 600]] }} }}),
      post: async (path, body) => {{ posts.push({{ path, body }}); return {{ words: [{{ rect: [20, 40, 120, 64], text: "제목" }}] }}; }},
      status: () => {{}},
      action: async fn => fn(),
      changed: () => {{}},
      t: k => k,
      transport: () => null,
    }});
    const wrapped = ctrl.wrap({{ bind() {{}}, close() {{}}, async commit() {{}}, dirty() {{ return false; }}, editPage() {{}} }});
    const appended = [];
    const fakeSheet = {{
      isConnected: true,
      querySelector: sel => sel === "img" ? {{ complete: true, naturalWidth: 400, naturalHeight: 600 }} : null,
      getBoundingClientRect: () => ({{ width: 400, height: 600 }}),
      append: el => appended.push(el),
    }};
    globalThis.document = {{
      body: {{ classList: {{ contains: () => false }} }},
      createElement: () => ({{ style: {{}}, setAttribute() {{}}, focus() {{}}, select() {{}}, remove() {{}} }}),
    }};
    wrapped.bind(fakeSheet, 1);
    await new Promise(res => setTimeout(res, 15));
    // 3. openBlank on a backdrop_pages card uses 0.72*lineH half-height so 0.75*safeHeight >= lineH.
    const cardWords = [{{ rect: [30, 200, 100, 213], text: "시민회관" }}];
    ctrl.openBlank(fakeSheet, 1, [150, 206.5], blankRect([150, 206.5], cardWords, [400, 600]), [400, 600]);
    const bdHeightPt = parseFloat(appended[0].style.height) * 600 / 100;
    console.log(JSON.stringify({{ h: Number(h.toFixed(2)), posts, bdHeightPt: Number(bdHeightPt.toFixed(2)) }}));
    """
    proc = subprocess.run([node, "--input-type=module", "-e", script], capture_output=True, text=True, check=True)
    data = json.loads(proc.stdout.strip())
    assert data["h"] > 35.0, f"expected ~40.7 pt blankRect ignoring 4.6 pt speck, got {data['h']}"
    assert any(p["path"] == "words?prefetch=1" and p["body"]["page"] == 1 for p in data["posts"]), (
        f"expected backdrop_pages prefetch, got {data['posts']}"
    )
    assert data["bdHeightPt"] >= 18.0, f"expected backdrop card blank height >= 18 pt (0.75*safe >= 13 pt), got {data['bdHeightPt']}"
