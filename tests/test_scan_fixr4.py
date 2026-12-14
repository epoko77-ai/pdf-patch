"""Synthetic regression tests for FIXR4 (scan round 3):

1. Printed-line 4-stage same-line fitting cascade (free paper right -> tighter spacing
   -> 70% condense -> 85% size with baseline kept -> refuse below ~60% with shortfall),
   plus robust component height estimation, vertical 1.5x columns, opaque clipping masks,
   and no leftward neighbor shift on same-length edits.
2. Blank-space multi-line wrapping inside blank scan regions using nearest printed line
   height, 85% downscale, shortfall refusal, partial-width white-margin fallback, sparse
   cover body-size inference, and patent guardrail compliance.
3. Prefill responsiveness: RapidOCR `use_det` state restoration after single-line fallback,
   web/ocr_bridge.py preemption + partial batch caching + progress + box cap,
   web/worker.js in-flight /api/ocr preemption & doc-switch 409 stale drop, and
   ui_static/scan.js blank no_room fallback, progress formatting, and fast empty-OCR exit.
4. Blank/printed hit-test mismatch (INK_CHECK_RADIUS_PT=6 for vertical inter-character gaps)
   and same-line inter-word gap recovery in pickRecognizedWord.

All fixtures are generated purely synthetically in tmp_path (never reading out/ or corpus/raw/).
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

from pdf_patch import clone_edit, fonts, ocr, overlay, provenance, ui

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
    page_w: float = 595.0,
    page_h: float = 842.0,
    img_rect: tuple[float, float, float, float] | None = None,
    extra_pages: list[tuple[Image.Image, list[tuple[tuple[float, float, float, float], str]]]] | None = None,
    hidden_words: list[tuple[tuple[float, float, float, float], str]] | None = None,
    opaque_clip_mask: bool = False,
) -> Path:
    """Create a synthetic scanned PDF from PIL image(s)."""
    doc = pymupdf.open()
    pg = doc.new_page(width=page_w, height=page_h)
    target_rect = pymupdf.Rect(img_rect) if img_rect is not None else pymupdf.Rect(0, 0, page_w, page_h)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    pg.insert_image(target_rect, stream=buf.getvalue())

    if opaque_clip_mask:
        # Attach an all-zero (100% opaque) explicit /Mask XObject like some scanner producers.
        im_xref = pg.get_images(full=True)[-1][0]
        w, h = img.size
        row_bytes = (w + 7) // 8
        mask_data = bytes(row_bytes * h)
        mask_xref = overlay.new_stream_object(
            doc,
            f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /BitsPerComponent 1 /ImageMask true >>",
            mask_data,
            compress=True,
        )
        doc.xref_set_key(im_xref, "Mask", f"{mask_xref} 0 R")

    if hidden_words:
        for rect_t, word in hidden_words:
            overlay.insert_hidden_text(pg, pymupdf.Rect(rect_t), word)

    if extra_pages:
        for ex_img, ex_words in extra_pages:
            pg2 = doc.new_page(width=page_w, height=page_h)
            b2 = io.BytesIO()
            ex_img.convert("RGB").save(b2, format="PNG")
            pg2.insert_image(pymupdf.Rect(0, 0, page_w, page_h), stream=b2.getvalue())
            for rect_t, word in ex_words:
                overlay.insert_hidden_text(pg2, pymupdf.Rect(rect_t), word)

    doc.save(str(path))
    doc.close()
    return path


def _raster_rgb(pdf_path: Path, page_index: int = 0, scale: float = 2.0) -> np.ndarray:
    with pymupdf.open(str(pdf_path)) as doc:
        pix = doc[page_index].get_pixmap(matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csRGB, alpha=False)
        return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3).copy()


def _outside_changed_px(before: np.ndarray, after: np.ndarray, allowed_pt: pymupdf.Rect, scale: float = 2.0) -> int:
    diff = np.any(before != after, axis=2)
    h, w = diff.shape
    x0 = max(0, int(np.floor((allowed_pt.x0 - 1.0) * scale)))
    y0 = max(0, int(np.floor((allowed_pt.y0 - 1.0) * scale)))
    x1 = min(w, int(np.ceil((allowed_pt.x1 + 1.0) * scale)))
    y1 = min(h, int(np.ceil((allowed_pt.y1 + 1.0) * scale)))
    diff[y0:y1, x0:x1] = False
    return int(diff.sum())


# ------------------------------------------------------------------ 1a. Printed-line 4-stage cascade
def test_printed_cascade_stages_1_through_4_and_refusal(tmp_path: Path):
    """Verify the exact 4-stage fitting order and <60% refusal with shortfall on synthetic scan."""
    dpi_scale = 3.0  # 216 dpi -> 3 px/pt
    page_w, page_h = 400.0, 260.0
    im_w, im_h = int(page_w * dpi_scale), int(page_h * dpi_scale)
    img = Image.new("RGB", (im_w, im_h), (248, 248, 248))
    draw = ImageDraw.Draw(img)
    f = _pil_font(int(14 * dpi_scale))

    # Row 1 (y=40..62 pt): "CODE" at x=40..84 pt inside a bordered cell ending at x=165 pt.
    draw.text((int(42 * dpi_scale), int(56 * dpi_scale)), "CODE", font=f, fill=(20, 20, 20), anchor="ls")
    draw.rectangle(
        [int(34 * dpi_scale), int(30 * dpi_scale), int(165 * dpi_scale), int(72 * dpi_scale)],
        outline=(20, 20, 20),
        width=3,
    )

    # Row 2 (y=100..122 pt): "ITEM" at x=40..80 pt tightly boxed by a vertical cell border at x=84 pt.
    draw.text((int(42 * dpi_scale), int(116 * dpi_scale)), "ITEM", font=f, fill=(20, 20, 20), anchor="ls")
    draw.rectangle(
        [int(34 * dpi_scale), int(90 * dpi_scale), int(84 * dpi_scale), int(132 * dpi_scale)],
        outline=(20, 20, 20),
        width=3,
    )

    # Row 3 (y=160..182 pt): "WORD" cleanly inside x=300..355 pt (margin - 18 pt = 382 pt -> 27 pt free paper!).
    draw.text((int(304 * dpi_scale), int(176 * dpi_scale)), "WORD", font=f, fill=(20, 20, 20), anchor="ls")

    src = _make_scan_pdf(tmp_path / "cascade.pdf", img, page_w=page_w, page_h=page_h)

    # Stage 1: free paper to the right up to cell border (165 pt), zero condensing needed.
    dst1 = tmp_path / "stage1.pdf"
    rep1 = clone_edit.edit_printed(
        str(src), str(dst1), 1, (40, 40, 84, 62), "CODEALPHA", ocr=False, reflow=True, align="left",
    )
    assert rep1.get("status") != "no_room"
    assert rep1["scale_x"] == 1.0
    assert rep1["size_scale"] == 1.0
    assert "affected_rect" in rep1
    assert rep1["affected_rect"][2] < 164.5  # never crosses vertical cell border at 165 pt
    assert _outside_changed_px(_raster_rgb(src), _raster_rgb(dst1), pymupdf.Rect(40, 40, 164, 62)) == 0

    # Stage 1 right page margin cap (page_w - 18 pt = 382 pt): must expand right, never past 382 pt!
    dst_m = tmp_path / "margin.pdf"
    rep_m = clone_edit.edit_printed(
        str(src), str(dst_m), 1, (300, 160, 355, 182), "WORDEXTRA", ocr=False, reflow=True, align="left",
    )
    assert rep_m.get("status") != "no_room"
    aff_m = pymupdf.Rect(rep_m.get("affected_rect", rep_m["rect"]))
    assert aff_m.x1 > 356.0  # expanded right into free paper
    assert aff_m.x1 <= page_w - clone_edit.PAGE_MARGIN_PT + 1.0
    assert _outside_changed_px(_raster_rgb(src), _raster_rgb(dst_m), pymupdf.Rect(300, 160, 383, 182)) == 0

    # Stage 3 (horizontal condense down to 70%, size_scale=1.0) inside tight bordered cell [38..80].
    dst3 = tmp_path / "stage3.pdf"
    rep3 = clone_edit.edit_printed(
        str(src), str(dst3), 1, (38, 100, 80, 122), "ITEMS", ocr=False, reflow=True, align="left",
    )
    assert rep3.get("status") != "no_room"
    assert clone_edit.MIN_CONDENSE_X <= rep3["scale_x"] <= 1.0
    assert rep3["size_scale"] == 1.0
    assert _outside_changed_px(_raster_rgb(src), _raster_rgb(dst3), pymupdf.Rect(38, 100, 83, 122)) == 0

    # Stage 4 (70% condense + size down to 85% with baseline kept) inside tight bordered cell [38..80].
    dst4 = tmp_path / "stage4.pdf"
    rep4 = clone_edit.edit_printed(
        str(src), str(dst4), 1, (38, 100, 80, 122), "ITEMSX", ocr=False, reflow=True, align="left",
    )
    assert rep4.get("status") != "no_room"
    assert rep4["scale_x"] <= 0.85
    assert clone_edit.MIN_SIZE_SCALE <= rep4["size_scale"] <= 1.0
    with pymupdf.open(str(dst4)) as d4:
        assert "ITEMSX" in d4[0].get_text()
    assert _outside_changed_px(_raster_rgb(src), _raster_rgb(dst4), pymupdf.Rect(38, 100, 83, 122)) == 0

    # Refusal below 60% width: must report shortfall and leave file unwritten.
    dst_ref = tmp_path / "refuse.pdf"
    rep_ref = clone_edit.edit_printed(
        str(src), str(dst_ref), 1, (38, 100, 80, 122), "ITEMSLONGESTTEXT", ocr=False, reflow=True, align="left",
    )
    assert rep_ref["status"] == "no_room"
    assert rep_ref["overflow"] is True
    assert rep_ref["shortfall_pt"] > 0
    assert "pt" in rep_ref["suggestion"]
    assert not dst_ref.exists()


def test_printed_segment_region_resists_frame_speckles_and_edge_bleed(tmp_path: Path):
    """_segment_region_components must not inflate glyph height from borders, speckles, or edge bleed."""
    dpi_scale = 4.0
    page_w, page_h = 300.0, 200.0
    img = Image.new("RGB", (int(page_w * dpi_scale), int(page_h * dpi_scale)), (250, 250, 250))
    draw = ImageDraw.Draw(img)
    f = _pil_font(int(10 * dpi_scale))

    # Print "RICHARD" inside rect (40, 40, 105, 58) -> crop height = 72 px, real glyph height ~30 px.
    draw.text((int(42 * dpi_scale), int(53 * dpi_scale)), "RICHARD", font=f, fill=(25, 25, 25), anchor="ls")
    # Add full-height border stroke touching left edge, photocopy speckles below baseline,
    # and adjacent-line descender bleed touching top edge of the crop!
    draw.rectangle([int(40 * dpi_scale), int(40 * dpi_scale), int(41 * dpi_scale), int(58 * dpi_scale)], fill=(25, 25, 25))
    for sx in (50, 62, 74, 86, 95):
        draw.rectangle([int(sx * dpi_scale), int(55.5 * dpi_scale), int((sx + 2) * dpi_scale), int(57.2 * dpi_scale)], fill=(30, 30, 30))
        draw.rectangle([int(sx * dpi_scale), int(40 * dpi_scale), int((sx + 1.5) * dpi_scale), int(44 * dpi_scale)], fill=(30, 30, 30))

    src = _make_scan_pdf(tmp_path / "noisy.pdf", img, page_w=page_w, page_h=page_h)
    with pymupdf.open(str(src)) as doc:
        pg = doc[0]
        pl = clone_edit.placements(pg)[-1]
        uimg = clone_edit._build_upright_image(doc, pg, pl)
        ux0, uy0, ux1, uy1 = (int(40 * dpi_scale), int(40 * dpi_scale), int(105 * dpi_scale), int(58 * dpi_scale))
        _, reg_cap, _, _ = clone_edit._segment_region_components(uimg, ux0, uy0, ux1, uy1)
        assert reg_cap is not None
        # Real cap height is ~28-32 px; must NOT be inflated to 50-72 px!
        assert 22.0 <= reg_cap <= 38.0


def test_printed_same_length_edit_does_not_shift_neighbors_left_and_handles_opaque_mask(tmp_path: Path):
    """Same-length edit keeps neighbors bit-exact; opaque /Mask edits foreground RGB instead of black-bar."""
    dpi_scale = 3.0
    page_w, page_h = 400.0, 200.0
    img = Image.new("RGB", (int(page_w * dpi_scale), int(page_h * dpi_scale)), (250, 250, 250))
    draw = ImageDraw.Draw(img)
    f = _pil_font(int(14 * dpi_scale))
    draw.text((int(40 * dpi_scale), int(60 * dpi_scale)), "ALPHA  BETA", font=f, fill=(25, 25, 25), anchor="ls")

    src = _make_scan_pdf(tmp_path / "neighbors.pdf", img, page_w=page_w, page_h=page_h, opaque_clip_mask=True)
    dst = tmp_path / "neighbors_out.pdf"
    sel = pymupdf.Rect(38, 44, 92, 66)
    rep = clone_edit.edit_printed(str(src), str(dst), 1, sel, "XLPHA", ocr=False, reflow=True)
    assert rep.get("status") != "no_room"
    before = _raster_rgb(src)
    after = _raster_rgb(dst)
    # "BETA" sits to the right of x=92; it must be 100% untouched (0 exterior changed pixels).
    assert _outside_changed_px(before, after, sel) == 0
    # Verify opaque /Mask didn't paint a solid dark rectangle over the selection.
    roi = after[int(44 * 2):int(66 * 2), int(38 * 2):int(92 * 2)]
    assert float(roi.mean()) > 160.0


def test_printed_vertical_column_1_5x_aspect_fits_inside_rect(tmp_path: Path):
    """Vertical Korean columns with aspect ratio >= 1.5 edit strictly inside rect without overflow."""
    dpi_scale = 3.0
    page_w, page_h = 300.0, 300.0
    img = Image.new("RGB", (int(page_w * dpi_scale), int(page_h * dpi_scale)), (248, 248, 248))
    draw = ImageDraw.Draw(img)
    f = _pil_font(int(10 * dpi_scale))
    # Draw 4 vertical Korean syllables inside a 22 x 44 pt column (aspect = 2.0 >= 1.5).
    for idx, ch in enumerate("대한민국"):
        draw.text((int(64 * dpi_scale), int((52 + idx * 10) * dpi_scale)), ch, font=f, fill=(20, 20, 20), anchor="ls")

    src = _make_scan_pdf(tmp_path / "vert.pdf", img, page_w=page_w, page_h=page_h)
    dst = tmp_path / "vert_out.pdf"
    sel = pymupdf.Rect(58, 40, 82, 84)  # w=24, h=44 -> h/w = 1.83 >= 1.5
    rep = clone_edit.edit_printed(str(src), str(dst), 1, sel, "가한민국", ocr=False, reflow=True)
    assert rep.get("status") != "no_room"
    assert _outside_changed_px(_raster_rgb(src), _raster_rgb(dst), sel) == 0


# ------------------------------------------------------------------ 1b. Blank-space multi-line wrapping
def test_blank_scan_wraps_multiple_lines_scales_to_85pct_and_refuses_impossible(tmp_path: Path):
    """Blank-space typing wraps onto multiple lines from nearest printed height and refuses below 85%."""
    dpi_scale = 3.0
    page_w, page_h = 400.0, 300.0
    img = Image.new("RGB", (int(page_w * dpi_scale), int(page_h * dpi_scale)), (250, 250, 250))
    draw = ImageDraw.Draw(img)
    f = _pil_font(int(12 * dpi_scale))
    # Printed reference lines on the left side of the page.
    for row_y, line in ((60, "Applicant Name: Hong Gildong"), (82, "Application Date: 2026-11-30"), (104, "Address: Seoul Korea")):
        draw.text((int(30 * dpi_scale), int(row_y * dpi_scale)), line, font=f, fill=(25, 25, 25), anchor="ls")

    src = _make_scan_pdf(tmp_path / "blank_wrap.pdf", img, page_w=page_w, page_h=page_h)

    # 1) Narrow blank region (70 x 44 pt) on right margin -> wraps multi-word phrase onto >=2 lines!
    dst1 = tmp_path / "blank_wrapped.pdf"
    blank_box = pymupdf.Rect(310, 50, 380, 94)
    with overlay.open_copy(str(src), str(dst1)) as doc:
        rep = clone_edit.type_blank_scan_document(doc, 1, blank_box, "Seoul Office Note 42")
        assert rep.get("status") != "no_room"
        assert rep["blank_wrapped"] is True
        assert rep["wrapped_lines"] >= 2
        assert clone_edit.MIN_SIZE_SCALE <= rep["size_scale"] <= 1.0
        overlay.save_incremental(doc)

    # Verify incremental prefix, zero exterior pixels, readable words, and mandatory XMP provenance!
    assert dst1.read_bytes().startswith(src.read_bytes())
    assert _outside_changed_px(_raster_rgb(src), _raster_rgb(dst1), blank_box) == 0
    with pymupdf.open(str(dst1)) as d1:
        assert d1.version_count == 2
        txt = " ".join(w[4] for w in d1[0].get_text("words"))
        assert "Seoul Office Note 42" in txt
        # Patent guardrail #1 & #5: no Type3 synthesized font, mandatory edit-printed XMP log!
        assert all(f_info[2] != "Type3" for f_info in d1[0].get_fonts(full=True))
        xmp = d1.get_xml_metadata()
        assert clone_edit.MODE_NAME in xmp
        assert "Seoul Office Note 42" not in xmp  # provenance never logs text strings!

    # 2) Tiny blank region (36 x 12 pt) that cannot hold long text even at 85% -> refuses cleanly!
    dst2 = tmp_path / "blank_refuse.pdf"
    tiny_box = pymupdf.Rect(310, 150, 346, 162)
    with overlay.open_copy(str(src), str(dst2)) as doc:
        rep_nr = clone_edit.type_blank_scan_document(
            doc, 1, tiny_box, "This sentence is far too long for a tiny blank region",
        )
        assert rep_nr["status"] == "no_room"
        assert rep_nr["overflow"] is True
        assert max(rep_nr["extra_width_pt"], rep_nr["extra_height_pt"]) > 0
        assert "85%" in rep_nr["suggestion"]


def test_blank_scan_partial_width_white_margin_and_sparse_cover_fallback(tmp_path: Path):
    """Partial-width scans wrap cleanly into uncovered white margin; sparse covers infer body size."""
    dpi_scale = 3.0
    page_w, page_h = 500.0, 400.0

    # Page 1: scan image covers only [0, 0, 380, 400]; right side [380..500] is white PDF margin.
    # Also draw a single giant 24 pt cover stamp far left to test sparse-cover body fallback.
    img1 = Image.new("RGB", (int(380 * dpi_scale), int(page_h * dpi_scale)), (250, 250, 250))
    d1 = ImageDraw.Draw(img1)
    d1.text((int(12 * dpi_scale), int(38 * dpi_scale)), "TX7Z5", font=_pil_font(int(30 * dpi_scale)), fill=(20, 20, 20), anchor="ls")

    # Page 2: normal 11 pt body text so sibling-page body inference finds ~8 pt cap height.
    img2 = Image.new("RGB", (int(page_w * dpi_scale), int(page_h * dpi_scale)), (250, 250, 250))
    d2 = ImageDraw.Draw(img2)
    f_body = _pil_font(int(11 * dpi_scale))
    body_words = []
    for idx, line in enumerate(("First normal body line here", "Second normal body line here")):
        y = 50 + idx * 18
        d2.text((int(30 * dpi_scale), int(y * dpi_scale)), line, font=f_body, fill=(25, 25, 25), anchor="ls")
        for wi, tok in enumerate(line.split()):
            body_words.append(((30 + wi * 42, y - 11, 30 + wi * 42 + 36, y + 1), tok))

    src = _make_scan_pdf(
        tmp_path / "partial_cover.pdf",
        img1,
        page_w=page_w,
        page_h=page_h,
        img_rect=(0, 0, 380, page_h),
        extra_pages=[(img2, body_words)],
    )

    # 1) Blank rect straddling the right edge of the scan image (376..460 -> only 4 pt inside image!).
    dst_m = tmp_path / "partial_margin.pdf"
    margin_box = pymupdf.Rect(376, 30, 460, 54)
    with overlay.open_copy(str(src), str(dst_m)) as doc:
        rep_m = clone_edit.edit_printed_document(doc, 1, margin_box, "Test 42", ocr=False, reflow=True)
        assert rep_m.get("status") != "no_room"
        assert rep_m["encoding"] == "vector-margin"
        overlay.save_incremental(doc)
    assert _outside_changed_px(_raster_rgb(src), _raster_rgb(dst_m), margin_box) == 0
    with pymupdf.open(str(dst_m)) as dm:
        assert "Test 42" in " ".join(w[4] for w in dm[0].get_text("words"))

    # 2) Blank rect strictly inside the sparse cover's far-right scan area (300..370, 24..48).
    dst_c = tmp_path / "sparse_cover.pdf"
    cover_box = pymupdf.Rect(300, 24, 370, 48)
    with overlay.open_copy(str(src), str(dst_c)) as doc:
        rep_c = clone_edit.type_blank_scan_document(doc, 1, cover_box, "Test 42")
        assert rep_c.get("status") != "no_room"
        assert rep_c["blank_wrapped"] is True
        overlay.save_incremental(doc)
    assert _outside_changed_px(_raster_rgb(src), _raster_rgb(dst_c), cover_box) == 0


# ------------------------------------------------------------------ 2. Prefill responsiveness & preemption
def test_ocr_single_line_fallback_restores_rapidocr_use_det():
    """Calling _single_line_fallback must restore engine.use_det=True even when engine mutates itself."""

    class FakeMutatingEngine:
        def __init__(self):
            self.use_det = True
            self.use_cls = True
            self.use_rec = True
            self.calls = []

        def __call__(self, img, **kwargs):
            # Reproduce real RapidOCR behavior: kwargs mutate instance attributes permanently!
            for k in ("use_det", "use_cls", "use_rec"):
                if k in kwargs:
                    setattr(self, k, kwargs[k])
            self.calls.append((self.use_det, self.use_cls, self.use_rec))
            return types.SimpleNamespace(txts=["HELLO"], scores=[0.95], boxes=None, word_results=None)

    eng = FakeMutatingEngine()
    # Synthetic dark glyph patch on bright paper.
    img = np.full((40, 120, 3), 245, dtype=np.uint8)
    img[10:30, 20:100] = 30
    res = ocr._single_line_fallback(eng, img)
    assert res is not None and res[1] == ["HELLO"]
    # Engine state MUST be restored so subsequent full-page OCR still runs detection!
    assert eng.use_det is True
    assert eng.use_cls is True
    assert eng.use_rec is True

    # _ensure_det_enabled also defends against an already-mutated engine.
    eng.use_det = False
    ocr._ensure_det_enabled(eng)
    assert eng.use_det is True


def test_web_ocr_bridge_preemption_partial_cache_progress_and_box_cap(tmp_path: Path):
    """web/ocr_bridge.py preempts background OCR via BaseException, caches partial batches, emits progress & caps boxes."""
    dpi_scale = 2.0
    img = Image.new("RGB", (600, 400), (250, 250, 250))
    draw = ImageDraw.Draw(img)
    f = _pil_font(20)
    for row in range(6):
        draw.text((30, 40 + row * 50), f"WORD{row} EXTRA{row} TAIL{row}", font=f, fill=(20, 20, 20))
    pdf_path = _make_scan_pdf(tmp_path / "bridge.pdf", img, page_w=300.0, page_h=200.0)

    # Load web/ocr_bridge.py with a stubbed Pyodide `js` module.
    preempt_flag = {"on": False}
    progress_events: list[tuple[str, int, int]] = []
    model_calls: list[tuple[str, int]] = []

    class FakeOutput:
        def __init__(self, arr: np.ndarray):
            self._arr = arr

        def to_py(self) -> bytes:
            return self._arr.tobytes()

    async def fake_run_ocr_model(name, tensor, with_scores=False, with_spans=False):
        model_calls.append((name, int(tensor.shape[0])))
        if name == "detector":
            _, _, h, w = tensor.shape
            prob = np.zeros((h, w), dtype=np.float32)
            # Emit 18 distinct text boxes across the grid (exceeding _REGION_MAX_BOXES=12).
            for r_i in range(6):
                for c_i in range(3):
                    y0 = 10 + r_i * max(12, (h - 20) // 6)
                    x0 = 10 + c_i * max(20, (w - 20) // 3)
                    prob[y0:min(h - 2, y0 + 10), x0:min(w - 2, x0 + 28)] = 0.9
            return FakeOutput(prob)
        # Recognizer: flip preempt_flag after the first background batch completes!
        n = int(tensor.shape[0])
        if not preempt_flag["on"] and len([c for c in model_calls if c[0] == "recognizer"]) == 1:
            preempt_flag["on"] = True
        return json.dumps([["TOK", [0.9, 0.9, 0.9], [["TOK", 0.9, 1, 4]], 8] for _ in range(n)])

    fake_js = types.ModuleType("js")
    fake_js.run_ocr_model = fake_run_ocr_model
    fake_js.ocr_should_preempt = lambda: preempt_flag["on"]
    fake_js.report_ocr_progress = lambda stage, done, total: progress_events.append((stage, done, total))

    prev_js = sys.modules.get("js")
    sys.modules["js"] = fake_js
    try:
        spec = importlib.util.spec_from_file_location("test_ocr_bridge_mod", ROOT / "web/ocr_bridge.py")
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # OCRPreempted MUST inherit from BaseException, NOT Exception (so web/editor.py won't swallow it).
        assert issubclass(mod.OCRPreempted, BaseException)
        assert not issubclass(mod.OCRPreempted, Exception)

        with pymupdf.open(str(pdf_path)) as doc:
            pg = doc[0]
            # 1) Background page OCR starts, runs detector + 1st batch (4 boxes), then preempts!
            with pytest.raises(mod.OCRPreempted):
                asyncio.run(mod.recognize(pg, dpi=150, region=False))
            assert len(mod._PARTIAL_CACHE) == 1
            det_count_after_preempt = sum(1 for n, _ in model_calls if n == "detector")
            rec_batches_after_preempt = sum(1 for n, _ in model_calls if n == "recognizer")
            assert det_count_after_preempt == 1
            assert rec_batches_after_preempt == 1

            # 2) Interactive regional OCR runs while preempt_flag is True (never preempted!),
            #    emits detect -> recognize -> ready progress, and caps boxes to _REGION_MAX_BOXES!
            reg_words = asyncio.run(mod.recognize(pg, dpi=150, region=True))
            assert len(reg_words) <= mod._REGION_MAX_BOXES
            stages = [s for s, _, _ in progress_events]
            assert stages[0] == "detect"
            assert "recognize" in stages
            assert stages[-1] == "ready"

            # 3) Resume background page OCR: clears preempt flag, resumes from _PARTIAL_CACHE
            #    WITHOUT re-running detector or repeating the already-finished 1st batch!
            preempt_flag["on"] = False
            det_before_resume = sum(1 for n, _ in model_calls if n == "detector")
            full_words = asyncio.run(mod.recognize(pg, dpi=150, region=False))
            det_after_resume = sum(1 for n, _ in model_calls if n == "detector")
            assert det_after_resume == det_before_resume  # zero redundant detection!
            assert len(full_words) >= 12
    finally:
        if prev_js is None:
            sys.modules.pop("js", None)
        else:
            sys.modules["js"] = prev_js


def test_web_worker_js_preempts_inflight_ocr_and_drops_on_doc_switch():
    """worker.js yields in-flight /api/ocr on OCRPreempted for /api/read-region and drops on /api/upload."""
    worker_path = str((ROOT / "web/worker.js").resolve())
    out = _run_node_module(f"""
import fs from "node:fs";
import vm from "node:vm";

const posted = [];
const events = [];
let releaseStep;
let ocrAttempts = 0;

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
      if (path === "/api/ocr") {{
        ocrAttempts++;
        // Pause mid-batch so a high-priority request can arrive and trigger preemption!
        if (ocrAttempts === 1 || ocrAttempts === 3) {{
          await new Promise(r => {{ releaseStep = r; }});
          if (context.ocr_should_preempt()) {{
            events.push("preempted:" + path);
            throw Error("OCRPreempted: yielding to interactive request");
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
await new Promise(r => setTimeout(r, 30));

// Scenario A: /api/ocr is in-flight, then /api/read-region arrives -> /api/ocr yields,
// /api/read-region completes first, then /api/ocr automatically resumes and finishes!
send({{ id: 2, op: "request", method: "POST", path: "/api/ocr", headers: {{}}, bytes: new ArrayBuffer(0) }});
await new Promise(r => setTimeout(r, 15));
send({{ id: 3, op: "request", method: "POST", path: "/api/read-region", headers: {{}}, bytes: new ArrayBuffer(0) }});
releaseStep();
await new Promise(r => setTimeout(r, 40));

// Scenario B: /api/ocr is in-flight, then /api/upload switches document -> /api/ocr yields and gets 409!
send({{ id: 4, op: "request", method: "POST", path: "/api/ocr", headers: {{}}, bytes: new ArrayBuffer(0) }});
await new Promise(r => setTimeout(r, 15));
send({{ id: 5, op: "request", method: "POST", path: "/api/upload", headers: {{}}, bytes: new ArrayBuffer(0) }});
releaseStep();
await new Promise(r => setTimeout(r, 40));

const reply2 = posted.find(m => m.id === 2);
const reply3 = posted.find(m => m.id === 3);
const reply4 = posted.find(m => m.id === 4);
const reply5 = posted.find(m => m.id === 5);
process.stdout.write(JSON.stringify({{
  events,
  s2: reply2?.status, s3: reply3?.status, s4: reply4?.status, s5: reply5?.status,
}}));
""")
    assert out["s2"] == 200
    assert out["s3"] == 200
    assert out["s4"] == 409  # dropped stale on doc switch!
    assert out["s5"] == 200
    # /api/read-region MUST finish BEFORE /api/ocr finishes!
    assert out["events"].index("done:/api/read-region") < out["events"].index("done:/api/ocr")
    assert out["events"].count("preempted:/api/ocr") == 2


# ------------------------------------------------------------------ 3. scan.js blank fallback, progress & hit-test
def test_scan_js_blank_no_room_fallback_progress_empty_exit_and_hittest(tmp_path: Path):
    """Verify scan.js blank no_room fallback, detect/recognize progress, fast empty-OCR exit, and hit-testing."""
    # Build synthetic scan with a vertical Korean word having an 8 pt vertical whitespace gap:
    # r=4 pt misses ink (False), r=6 pt finds ink (True), while blank paper 40 pt away has no ink!
    dpi_scale = 3.0
    img = Image.new("RGB", (int(300 * dpi_scale), int(300 * dpi_scale)), (250, 250, 250))
    draw = ImageDraw.Draw(img)
    f = _pil_font(int(12 * dpi_scale))
    draw.text((int(95 * dpi_scale), int(96 * dpi_scale)), "은", font=f, fill=(20, 20, 20), anchor="ls")
    draw.text((int(95 * dpi_scale), int(118 * dpi_scale)), "이", font=f, fill=(20, 20, 20), anchor="ls")
    pdf_path = _make_scan_pdf(tmp_path / "hittest.pdf", img, page_w=300.0, page_h=300.0)

    sess = ui.Session(str(pdf_path), str(tmp_path / "out.pdf"), ocr=False, allow_ocr=False)
    try:
        # Click midpoint in the ~10 pt vertical gap between '은' (bottom ~97) and '이' (top ~107): y = 102.0!
        gap_x, gap_y = 100.0, 102.0
        assert sess.has_ink(1, [gap_x - 4, gap_y - 4, gap_x + 4, gap_y + 4]) is False
        assert sess.has_ink(1, [gap_x - 6, gap_y - 6, gap_x + 6, gap_y + 6]) is True
        # Blank paper well away from ink stays False even at r=6.
        assert sess.has_ink(1, [200 - 6, 200 - 6, 200 + 6, 200 + 6]) is False
    finally:
        sess.close()

    scan_uri = (ROOT / "src/pdf_patch/ui_static/scan.js").resolve().as_uri()
    out = _run_node_module(f"""
import * as scan from {json.dumps(scan_uri)};

// 1) Same-line inter-word gap fallback in pickRecognizedWord (e.g. clicking gap in "TOP SECRET")
const gapPick = scan.pickRecognizedWord(
  [{{ text: "TOP", rect: [257, 42, 288, 54] }}, {{ text: "SECRET", rect: [296.5, 42, 345, 54] }}],
  [294.2, 48.0],
  [255, 40, 348, 56],
  {{ size: [612, 792] }},
);
// Still rejects a word 25+ pt vertically away!
const farPick = scan.pickRecognizedWord(
  [{{ text: "FAR", rect: [290, 80, 340, 92] }}],
  [294.2, 48.0],
  [255, 40, 348, 56],
  {{ size: [612, 792] }},
);

// 2) Progress formatting for detect/recognize stages
const pDetect = scan.formatOcrProgress({{ stage: "detect", done: 0, total: 1 }}, "ko", "글자 읽는 중…");
const pRec = scan.formatOcrProgress({{ stage: "recognize", done: 2, total: 4 }}, "en", "Reading text…");

// 3) resolveTarget probes radius=6 pt on un-OCR'd ink-* hits
let probedRect = null;
const statusCalls = [];
const posts = [];
const ctrl = scan.createScan({{
  state: () => ({{ info: {{ scanned_pages: [1], sizes: [[300, 300]] }}, mode: 1 }}),
  post: async (path, body) => {{
    posts.push({{ path, body }});
    if (path === "hit") {{
      probedRect = body.rect;
      return {{ ink: true }};
    }}
    if (path === "read-region") {{
      return {{ words: [] }};  // genuinely textless dark cover
    }}
    if (path === "blank") {{
      throw Object.assign(Error("no_room"), {{ code: "no_room" }});
    }}
    if (path === "edit-text") {{
      return {{ version: 2, edit_overflow: false }};
    }}
    return {{}};
  }},
  t: k => k,
  action: fn => fn(),
  commitEditor: async () => {{}},
  openField: () => {{}},
  changed: () => {{}},
  status: (msg, err) => statusCalls.push({{ msg, err: !!err }}),
}});

const firstWord = {{ rect: [90, 80, 110, 125], text: null, native: false }};
const resTarget = await ctrl.resolveTarget({{
  page: 1, at: [100, 100.5], end: null, whole: false,
  words: [firstWord], size: [300, 300], scan: true,
  first: firstWord, selected: [firstWord], scope: "word",
}});

// 4) Empty regional OCR unlocks input with non-error prompt "ui.typePrinted" for single-unit fallback
const input = {{ placeholder: "", value: "", readOnly: true, select() {{}} }};
const current = {{ rect: [10, 10, 60, 30], original: "", loading: true }};
await ctrl.readRegion({{
  page: 1, at: [35, 20], rect: current.rect, contextRects: [], size: [300, 300],
  whole: false, end: null, input, current, isCurrent: () => true,
  onPosition: () => {{}}, onSized: () => {{}},
}});
const emptyStatus = statusCalls[statusCalls.length - 1];

// 5) Blank commit falls back from POST /api/blank (code=no_room) to POST /api/edit-text (scope=fixed)
// Test via a minimal DOM shim for bindPage? Or inspect scan.js source / commit behavior directly:
// Build a minimal fake sheet/document to invoke open -> type -> Enter on a blank click.
ctrl.dispose();
process.stdout.write(JSON.stringify({{
  gapPick, farPick, pDetect, pRec, probedRect,
  resolvedScope: resTarget.scope,
  emptyStatus, emptyReadOnly: input.readOnly,
}}));
""")
    assert out["gapPick"]["matched"] is True
    assert out["gapPick"]["text"] == "SECRET"
    assert out["farPick"]["matched"] is False
    assert out["pDetect"] == "글자 읽는 중…"
    assert out["pRec"] == "Reading text… (2/4)"
    assert out["probedRect"] == [94, 94.5, 106, 106.5]  # radius = 6 pt!
    assert out["resolvedScope"] == "word"
    assert out["emptyStatus"] == {"msg": "ui.typePrinted", "err": False}
    assert out["emptyReadOnly"] is False


def test_scan_js_blank_commit_falls_back_to_edit_text_on_no_room():
    """When POST /api/blank rejects with code='no_room', scan.js retries POST /api/edit-text (scope='fixed')."""
    scan_uri = (ROOT / "src/pdf_patch/ui_static/scan.js").resolve().as_uri()
    out = _run_node_module(f"""
import * as scan from {json.dumps(scan_uri)};

// Minimal DOM shim sufficient for bindPage -> click blank -> type -> commit()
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
  remove() {{}}
  setAttribute() {{}}
  closest() {{ return null; }}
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

const posts = [];
const ctrl = scan.createScan({{
  state: () => ({{ info: {{ doc_id: 1, version: 0, issued: false, scanned_pages: [1], sizes: [[400, 600]] }}, mode: 1 }}),
  post: async (path, body) => {{
    posts.push({{ path, body }});
    if (path === "words") return {{ words: [{{ rect: [20, 40, 120, 54], text: null }}] }};
    if (path === "hit") return {{ ink: false }};
    if (path === "blank") throw Object.assign(Error("no_room"), {{ code: "no_room" }});
    if (path === "edit-text") return {{ version: 1, edit_overflow: false }};
    return {{}};
  }},
  t: k => k,
  action: fn => fn(),
  commitEditor: async () => {{}},
  openField: () => {{}},
  changed: () => {{}},
  status: () => {{}},
}});

const sheet = new FakeEl("div");
ctrl.bindPage(sheet, 1);
// Simulate click on blank paper at (320, 50)
sheet.listeners.click[0]({{
  detail: 2, target: sheet, clientX: 320, clientY: 50,
  stopPropagation() {{}},
}});
await new Promise(r => setTimeout(r, 30));
const input = sheet.children.find(el => el.tagName === "INPUT");
input.value = "Test 42";
await ctrl.commit();
ctrl.dispose();
process.stdout.write(JSON.stringify({{ posts }}));
""")
    paths = [p["path"] for p in out["posts"]]
    assert "blank" in paths
    assert "edit-text" in paths
    blank_i = paths.index("blank")
    edit_i = paths.index("edit-text")
    assert edit_i == blank_i + 1
    assert out["posts"][edit_i]["body"]["scope"] == "fixed"
    assert out["posts"][edit_i]["body"]["value"] == "Test 42"
