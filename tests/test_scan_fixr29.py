"""Synthetic regression tests for Task FIXR29 (shared blank rule, border stripping, per-class metrics, blank editor sizing)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pymupdf
import pytest
from PIL import Image, ImageDraw

from pdf_patch import clone_edit, fonts, ocr, overlay, ui

ROOT = Path(__file__).resolve().parents[1]
BUNDLED_FONT_DIR = str(ROOT / "src" / "pdf_patch" / "assets" / "fonts")
SCAN_JS = ROOT / "src" / "pdf_patch" / "ui_static" / "scan.js"
PRINTED_JS = ROOT / "src" / "pdf_patch" / "ui_static" / "printed.js"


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


def test_find_blank_reference_uses_shared_rule_and_propagates_needs_ocr(tmp_path: Path):
    """_find_blank_reference_line must delegate to ui.blank_scan_words + ui.blank_reference and never swallow NeedsOCR."""
    dpi = 200
    w_px, h_px = int(420 * dpi / 72), int(500 * dpi / 72)
    img = np.full((h_px, w_px), 255, dtype=np.uint8)
    pil_im = Image.fromarray(img, mode="L")
    draw = ImageDraw.Draw(pil_im)
    f_big = clone_edit._load_pil_font(fonts.resolve("", "sans").primary, 62)
    f_small = clone_edit._load_pil_font(fonts.resolve("", "sans").primary, 26)
    # Large printed heading near top (not in hidden text layer — partial layer like kr-ia-04).
    draw.text((120, 140), "HEADING", fill=0, font=f_big)
    # Distant small footer in the hidden text layer 300 pt farther down.
    draw.text((120, 1180), "FOOTER", fill=0, font=f_small)

    src = tmp_path / "partial_layer.pdf"
    _make_bilevel_scan_pdf(src, np.asarray(pil_im), dpi=dpi)
    with pymupdf.open(str(src)) as doc:
        pg = doc[0]
        overlay.insert_hidden_text(pg, pymupdf.Rect(43.0, 424.0, 105.0, 434.0), "FOOTER")
        doc.save(str(tmp_path / "partial_layer_hidden.pdf"))

    head_box = (43.0, 50.0, 155.0, 72.0, "HEADING", 0, 0, 0)
    foot_box = (43.0, 424.0, 105.0, 434.0, "FOOTER", 0, 0, 0)

    class NeedsOCR(Exception):
        pass

    with pymupdf.open(str(tmp_path / "partial_layer_hidden.pdf")) as doc:
        pg = doc[0]
        click = pymupdf.Point(175.0, 62.0)

        # 1. With mocked OCR (simulating observed_pages dpi=200), shared rule must pick HEADING over distant FOOTER.
        with patch.object(ocr, "available", lambda: True), patch.object(
            ocr, "page_words", lambda page, dpi=200: [head_box, foot_box]
        ):
            found = clone_edit._find_blank_reference_line(pg, click, allow_ocr=True, dark=False)
        assert found is not None
        ref_r, ref_txt, _ = found
        assert ref_txt == "HEADING", f"expected shared rule to select HEADING, got {ref_txt!r}"
        assert abs(ref_r.height - 22.0) < 3.0

        # 2. NeedsOCR raised by web/editor.py discovery pass must propagate cleanly (never swallowed).
        def _raise_needs_ocr(page, dpi=200):
            raise NeedsOCR("need page 0")

        with patch.object(ocr, "available", lambda: True), patch.object(ocr, "page_words", _raise_needs_ocr):
            with pytest.raises(NeedsOCR):
                clone_edit._find_blank_reference_line(pg, click, allow_ocr=True, dark=False)


def test_strip_blank_borders_excludes_table_frame_but_preserves_edge_digits():
    """Table borders must be excluded from face sampling without deleting leading/trailing '1' digits."""
    # Case 1: Disconnected closed table frame around "101" (3 digits inside a cell box).
    h, w = 52, 92
    framed = np.zeros((h, w), dtype=bool)
    framed[0:2, :] = True
    framed[-2:, :] = True
    framed[:, 0:2] = True
    framed[:, -2:] = True
    # Three separated vertical strokes inside the frame representing "101".
    framed[10:42, 16:20] = True
    framed[10:42, 40:52] = True
    framed[14:38, 44:48] = False
    framed[10:42, 72:76] = True
    cleaned = clone_edit._strip_blank_borders(framed, text="101")
    ys, xs = np.nonzero(cleaned)
    assert ys.min() == 10 and ys.max() == 41, f"frame rows leaked: {ys.min()}..{ys.max()}"
    assert xs.min() == 16 and xs.max() == 75, f"frame cols leaked: {xs.min()}..{xs.max()}"

    # Case 2: Unframed "+1" touching right edge (no full top/bottom rule and no left frame side).
    unframed = np.zeros((34, 42), dtype=bool)
    # '+' on left
    unframed[14:18, 4:18] = True
    unframed[8:24, 9:13] = True
    # '1' flush with right edge spanning full crop height
    unframed[0:34, 38:42] = True
    kept = clone_edit._strip_blank_borders(unframed, text="+1")
    assert kept[:, 38:42].any(), "edge digit '1' in '+1' must never be deleted as a table border"


def test_blank_typing_per_glyph_heights_and_vertical_stems_in_ruled_cell(tmp_path: Path):
    """Blank typing beside a ruled-cell header must keep cap/'t'/x heights within ±8% and vertical stems within ±20%."""
    dpi = 300
    w_px, h_px = int(380 * dpi / 72), int(180 * dpi / 72)
    pil_im = Image.new("L", (w_px, h_px), 255)
    draw = ImageDraw.Draw(pil_im)
    font_path = fonts.resolve("", "sans").primary
    f_ref = clone_edit._load_pil_font(font_path, 42)  # ~30 px cap height (~7.2 pt)
    # Draw a ruled table cell around "INITIALS" on the left and a blank cell on the right.
    draw.rectangle([40, 120, 420, 210], outline=0, width=3)
    draw.rectangle([420, 120, 960, 210], outline=0, width=3)
    draw.text((70, 180), "INITIALS", fill=0, font=f_ref, anchor="ls")
    # Measure source cap height & upright vertical stem of "INITIALS".
    arr = np.asarray(pil_im)
    src_sub = arr[130:195, 65:360] < 128
    src_runs = np.flatnonzero(np.diff(np.pad(src_sub.any(axis=0).astype(np.int8), 1))).reshape(-1, 2)
    assert len(src_runs) == len("INITIALS")
    src_cap_h = float(np.median([np.ptp(np.nonzero(src_sub[:, l:r].any(axis=1))[0]) + 1 for l, r in src_runs]))
    src_vstem = float(np.median([
        v for ch, (l, r) in zip("INITIALS", src_runs)
        if ch in "INL" and (v := clone_edit._vertical_stem_px(src_sub[:, l:r])) is not None
    ]))

    src = tmp_path / "ruled_cell.pdf"
    _make_bilevel_scan_pdf(src, arr, dpi=dpi)
    ref_pt = pymupdf.Rect(40 * 72 / dpi, 120 * 72 / dpi, 420 * 72 / dpi, 210 * 72 / dpi)
    blank_pt = pymupdf.Rect(435 * 72 / dpi, 128 * 72 / dpi, 945 * 72 / dpi, 202 * 72 / dpi)
    anchor_pt = pymupdf.Rect(435 * 72 / dpi, 150 * 72 / dpi, 436 * 72 / dpi, 180 * 72 / dpi)

    dst = tmp_path / "ruled_cell_out.pdf"
    with patch.object(ocr, "available", lambda: True), patch.object(
        ocr, "page_words", lambda page, dpi=200: [(*ref_pt, "INITIALS", 0, 0, 0)]
    ):
        with overlay.open_copy(str(src), str(dst)) as doc:
            rep = clone_edit.type_blank_scan_document(
                doc, 1, blank_pt, "Test 42", anchor_rect=anchor_pt,
            )
            assert rep.get("status") != "no_room"
            overlay.save_incremental(doc)

    assert dst.read_bytes().startswith(src.read_bytes())
    with pymupdf.open(str(dst)) as out_doc:
        p = out_doc[0]
        pix = p.get_pixmap(dpi=dpi, clip=blank_pt, colorspace=pymupdf.csGRAY, alpha=False)
        out_arr = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width) < 128
        out_runs = np.flatnonzero(np.diff(np.pad(out_arr.any(axis=0).astype(np.int8), 1))).reshape(-1, 2)
        assert len(out_runs) == 6, f"expected 6 glyph runs for 'Test 42', got {len(out_runs)}"
        cap_hs = [
            float(np.ptp(np.nonzero(out_arr[:, l:r].any(axis=1))[0]) + 1)
            for idx_g, (l, r) in enumerate(out_runs)
            if idx_g in (0, 4, 5)  # 'T', '4', '2'
        ]
        for gh in cap_hs:
            ratio = gh / src_cap_h
            assert 0.92 <= ratio <= 1.08, f"cap/digit height ratio {ratio:.3f} outside ±8% (got {gh} vs {src_cap_h})"
        out_vstems = [
            v for idx_g, (l, r) in enumerate(out_runs)
            if idx_g in (0, 4) and (v := clone_edit._vertical_stem_px(out_arr[:, l:r])) is not None
        ]
        assert out_vstems
        v_ratio = float(np.median(out_vstems)) / src_vstem
        assert 0.80 <= v_ratio <= 1.20, f"vertical stem ratio {v_ratio:.3f} outside ±20%"


def test_narrow_blank_prefers_horizontal_condense_over_vertical_shrink(tmp_path: Path):
    """A short 1-line phrase in a narrow blank beside large print must condense horizontally before shrinking height."""
    dpi = 200
    w_px, h_px = int(320 * dpi / 72), int(160 * dpi / 72)
    pil_im = Image.new("L", (w_px, h_px), 255)
    draw = ImageDraw.Draw(pil_im)
    f_big = clone_edit._load_pil_font(fonts.resolve("", "sans").primary, 96)
    draw.text((40, 200), "155", fill=0, font=f_big, anchor="ls")
    src = tmp_path / "narrow_cover.pdf"
    _make_bilevel_scan_pdf(src, np.asarray(pil_im), dpi=dpi)

    ref_pt = pymupdf.Rect(40 * 72 / dpi, 125 * 72 / dpi, 205 * 72 / dpi, 205 * 72 / dpi)
    # 72 pt wide box (narrow for 'Test 42' at 25 pt cap height, but tall enough at 44 pt).
    blank_pt = pymupdf.Rect(230.0, 40.0, 302.0, 84.0)
    dst = tmp_path / "narrow_cover_out.pdf"
    with patch.object(ocr, "available", lambda: True), patch.object(
        ocr, "page_words", lambda page, dpi=200: [(*ref_pt, "155", 0, 0, 0)]
    ):
        with overlay.open_copy(str(src), str(dst)) as doc:
            rep = clone_edit.type_blank_scan_document(doc, 1, blank_pt, "Test 42")
            assert rep.get("status") != "no_room"
            assert rep["wrapped_lines"] == 1
            assert rep["size_scale"] >= 0.96, f"expected height preserved >= 0.96 via condensing, got {rep['size_scale']}"
            overlay.save_incremental(doc)


def test_clamped_top_edge_anchor_uses_symmetric_blank_center(tmp_path: Path):
    """When ui.type_blank clamps anchor_rect to y=0 near the top edge, baseline must follow symmetric blank_bounds center."""
    dpi = 200
    w_px, h_px = int(420 * dpi / 72), int(220 * dpi / 72)
    pil_im = Image.new("L", (w_px, h_px), 255)
    draw = ImageDraw.Draw(pil_im)
    f_ref = clone_edit._load_pil_font(fonts.resolve("", "sans").primary, 68)  # ~18 pt tall
    draw.text((40, 260), "Document", fill=0, font=f_ref, anchor="ls")
    src = tmp_path / "top_edge.pdf"
    _make_bilevel_scan_pdf(src, np.asarray(pil_im), dpi=dpi)

    ref_pt = pymupdf.Rect(40 * 72 / dpi, 205 * 72 / dpi, 320 * 72 / dpi, 265 * 72 / dpi)
    # Click at y = 12 pt; blank_bounds is symmetric [0.3, 23.7] (mid = 12.0),
    # while a clamped anchor_rect [0.0, 28.0] has biased midpoint 14.0!
    blank_pt = pymupdf.Rect(240.0, 0.3, 410.0, 23.7)
    clamped_anchor = pymupdf.Rect(240.0, 0.0, 241.0, 28.0)
    dst = tmp_path / "top_edge_out.pdf"
    with patch.object(ocr, "available", lambda: True), patch.object(
        ocr, "page_words", lambda page, dpi=200: [(*ref_pt, "Document", 0, 0, 0)]
    ):
        with overlay.open_copy(str(src), str(dst)) as doc:
            rep = clone_edit.type_blank_scan_document(
                doc, 1, blank_pt, "Test 42", anchor_rect=clamped_anchor,
            )
            assert rep.get("status") != "no_room"
            overlay.save_incremental(doc)

    with pymupdf.open(str(dst)) as out_doc:
        pix = out_doc[0].get_pixmap(dpi=dpi, clip=blank_pt, colorspace=pymupdf.csGRAY, alpha=False)
        mask = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width) < 128
        ys = np.nonzero(mask.any(axis=1))[0]
        assert ys.size > 0
        saved_bot_pt = blank_pt.y0 + (float(ys[-1]) + 1.0) * 72.0 / dpi
        # Expected bottom is ~12.0 + 9.0 = 21.0 pt (not ~23.0 pt shifted by clamped anchor!).
        assert abs(saved_bot_pt - 21.0) <= 1.5, f"clamped anchor biased baseline: saved_bot={saved_bot_pt:.2f} pt"


def test_js_blank_editor_sizing_and_backdrop_words_await():
    """Verify scan.js blankRect/blankLineHeight growth and printed.js backdrop words-await without slowing scans."""
    out = _run_node(f"""
import {{ blankRect, blankLineHeight, createScan }} from {json.dumps(SCAN_JS.as_uri())};
import {{ createPageEditor }} from {json.dumps(PRINTED_JS.as_uri())};

// 1. Unread 8.3 pt ink fragment in wide-open space expands to 24 pt line height (31.2 pt box).
const unreadOnly = [{{ rect: [40, 100, 120, 108.3], text: null, line: "ink-1" }}];
const rUnread = blankRect([200, 104], unreadOnly, [500, 700]);

// 2. Partial hidden text layer (distant 10 pt footer + nearby 21.6 pt unread heading) grows for the unread heading.
const partial = [
  {{ rect: [40, 500, 120, 510], text: "DEPOSITORY", line: "text-1" }},
  {{ rect: [60, 80, 190, 101.6], text: null, line: "ink-2" }},
];
const rPartial = blankRect([210, 90], partial, [500, 700]);

// 3. Readable >= 15 pt line stays exact 1.3x (preserves existing page_click contract).
const readable20 = [{{ rect: [40, 200, 140, 220], text: "Author", line: "text-1" }}];
const rExact = blankRect([180, 210], readable20, [500, 700]);

// 4. Native backdrop card (chrome-card-08 style): openBlank grows 24 pt line to ~34.56 pt so 0.75 * h >= 24 pt.
const backdropPayloads = [];
let statusAtPost;
let info = {{ doc_id: "d1", version: 1, scanned_pages: [], backdrop_pages: [1], sizes: [[595, 420]], issued: false }};
globalThis.document = {{
  body: {{ classList: {{ contains: () => false }} }},
  createElement(tag) {{
    return {{
      tagName: tag.toUpperCase(), style: {{}}, attrs: {{}},
      setAttribute(k, v) {{ this.attrs[k] = v; }},
      getAttribute(k) {{ return this.attrs[k]; }},
      focus() {{}}, select() {{}}, remove() {{}},
      getBoundingClientRect() {{ return {{ left: 0, top: 0, width: 595, height: 420 }}; }},
    }};
  }},
}};
const fakeSheet = {{
  isConnected: true,
  children: [],
  append(el) {{ this.children.push(el); }},
  querySelector() {{ return null; }},
  getBoundingClientRect() {{ return {{ left: 0, top: 0, width: 595, height: 420 }}; }},
}};
const ctrl = createScan({{
  state: () => ({{ info, mode: 1, busy: false }}),
  post: async (route, body) => {{
    if (route === "line-style") return {{display_rect: [40,14,180,38.4], samples: [{{height: 18, color: [0,0,0],
      stroke: 1}}], class_heights: {{cap: 18}}, baseline_offset: 7}};
    backdropPayloads.push({{ route, body, statusAtPost }});
    return {{}};
  }},
  t: k => k,
  action: fn => fn(),
  commitEditor: async () => {{}},
  openField: () => {{}},
  changed: () => {{}},
  status: value => {{ statusAtPost = value; }},
}});
const cardWords = [{{ rect: [40, 14, 180, 38.4], text: "안내", line: "text-1" }}];
const inp1 = ctrl.openBlank(fakeSheet, 1, [230, 26.2], blankRect([230, 26.2], cardWords, [595, 420]), [595, 420], {{ words: cardWords }});
inp1.value = "Test 42";
await ctrl.commit();

// The source body and the actual clipped editor bounds both reach the writer.
const inp2 = ctrl.openBlank(fakeSheet, 1, [230, 12], blankRect([230, 12], cardWords, [595, 420]), [595, 420], {{ words: cardWords }});
inp2.value = "Test 42";
await ctrl.commit();

process.stdout.write(JSON.stringify({{
  hUnread: rUnread[3] - rUnread[1],
  hPartial: rPartial[3] - rPartial[1],
  hExact: rExact[3] - rExact[1],
  card1RectH: backdropPayloads[0].body.rect[3] - backdropPayloads[0].body.rect[1],
  card2Rect: backdropPayloads[1].body.rect,
  reference: backdropPayloads[1].body.reference,
  statusAtPost: backdropPayloads[1].statusAtPost,
}}));
""")
    assert out["hUnread"] >= 31.0, f"unread ink fragment capped editor: {out['hUnread']}"
    assert out["hPartial"] >= 31.0, f"partial text layer capped editor: {out['hPartial']}"
    assert abs(out["hExact"] - 26.0) < 1e-4, f"readable 20 pt line changed: {out['hExact']}"
    assert out["card1RectH"] * 0.75 >= 24.0, f"backdrop card editor capped below 24 pt: {out['card1RectH']}"
    assert out["card2Rect"] == [230, .25, 449.25, 23.75]
    assert out["reference"] == [40, 14, 180, 38.4]
    assert out["statusAtPost"] == "ui.waitingEdit"


def test_mrc_background_layer_reference_and_color_fallback(tmp_path: Path):
    """When an MRC foreground mask has 0 ink at sample_rect, _sample_blank_face recovers height & color from rendered bg."""
    w_pt, h_pt = 260.0, 180.0
    dpi = 200
    w_px, h_px = int(round(w_pt * dpi / 72)), int(round(h_pt * dpi / 72))
    # Background image: light cream paper with a dark-blue letter 'N' on it.
    bg = np.full((h_px, w_px, 3), (235, 232, 224), dtype=np.uint8)
    pil_bg = Image.fromarray(bg, mode="RGB")
    draw = ImageDraw.Draw(pil_bg)
    f_ref = clone_edit._load_pil_font(fonts.resolve("", "sans").primary, 52)
    draw.text((60, 140), "N", fill=(25, 40, 110), font=f_ref, anchor="ls")
    bg_path = tmp_path / "bg.png"
    pil_bg.save(bg_path)

    # Empty foreground alpha mask (all 0 = fully transparent over background) on a 1-bit /SMask.
    fg = np.full((h_px // 2, w_px // 2, 3), (20, 20, 20), dtype=np.uint8)
    fg_path = tmp_path / "fg.png"
    Image.fromarray(fg, mode="RGB").save(fg_path)
    mask_path = tmp_path / "mask.png"
    Image.new("1", (w_px, h_px), 0).save(mask_path)

    src = tmp_path / "mrc_bg_ref.pdf"
    with pymupdf.open() as doc:
        p = doc.new_page(width=w_pt, height=h_pt)
        p.insert_image(p.rect, filename=str(bg_path))
        p.insert_image(p.rect, filename=str(fg_path), mask=mask_path.read_bytes())
        doc.save(str(src))

    with pymupdf.open(str(src)) as doc:
        pg = doc[0]
        imgs = [pl for pl in clone_edit.placements(pg) if pl.xref]
        top_p, target_p, parent_xref, _, inv_m, is_m, _ = clone_edit._resolve_scan_placement(doc, imgs)
        uimg = clone_edit._build_upright_image(doc, pg, target_p, is_mask=is_m, inverted_mask=inv_m)
        ref_r = pymupdf.Rect(55 * 72 / dpi, 95 * 72 / dpi, 105 * 72 / dpi, 145 * 72 / dpi)
        chain = fonts.resolve("", "sans")
        face = clone_edit._sample_blank_face(
            pg, uimg, ref_r, chain, "Test 42",
            parent_xref=parent_xref, top_p=top_p, exemplar_text="N",
            blank_paper_rgb=np.array([235.0, 232.0, 224.0], dtype=np.float32),
        )
        assert face is not None, "expected rendered MRC background fallback to return a valid _BlankFace"
        assert face.mrc_rgb is not None
        assert face.mrc_rgb[2] > face.mrc_rgb[0] + 40.0, f"expected dark-blue ink RGB, got {face.mrc_rgb}"
        assert face.cap_h_px is not None and 25.0 <= face.cap_h_px <= 50.0


def test_printed_js_awaits_words_on_backdrop_flat_click():
    """On non-scanned backdrop pages, clicking flat paper must await /api/words so openBlank grows to the reference line."""
    out = _run_node(f"""
import {{ blankRect, createScan, needsInkVerification }} from {json.dumps(SCAN_JS.as_uri())};
import {{ createPageEditor }} from {json.dumps(PRINTED_JS.as_uri())};

class FakeEl {{
  constructor(tag) {{
    this.tagName = tag.toUpperCase();
    this.style = {{}};
    this.attrs = {{}};
    this.children = [];
    this.listeners = new Map();
    this.className = "";
    this.isConnected = true;
    this.hidden = false;
  }}
  addEventListener(type, fn) {{
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    this.listeners.get(type).push(fn);
  }}
  dispatchEvent(ev) {{
    ev.target = ev.target || this;
    ev.stopPropagation = () => {{}};
    ev.stopImmediatePropagation = () => {{ ev._stopped = true; }};
    ev.preventDefault = () => {{}};
    for (const fn of this.listeners.get(ev.type) || []) {{
      fn(ev);
      if (ev._stopped) break;
    }}
  }}
  append(...els) {{ for (const e of els) {{ e.parent = this; this.children.push(e); }} }}
  remove() {{ if (this.parent) this.parent.children = this.parent.children.filter(c => c !== this); }}
  setAttribute(k, v) {{ this.attrs[k] = v; }}
  getAttribute(k) {{ return this.attrs[k]; }}
  closest() {{ return null; }}
  querySelector(sel) {{
    const cls = sel.startsWith(".") ? sel.slice(1) : null;
    for (const c of this.children) {{
      if (cls ? c.className.split(" ").includes(cls) : c.tagName === sel.toUpperCase()) return c;
    }}
    return null;
  }}
  getBoundingClientRect() {{ return {{ left: 0, top: 0, width: 595, height: 420 }}; }}
  focus() {{ globalThis.document.activeElement = this; }}
  select() {{}}
}}

globalThis.document = {{
  body: {{ classList: {{ contains: () => false }} }},
  activeElement: null,
  createElement(tag) {{
    if (tag === "canvas") {{
      return {{
        width: 0, height: 0,
        getContext: () => ({{
          drawImage() {{}},
          getImageData: (x, y, w, h) => {{
            const data = new Uint8ClampedArray(4 * w * h);
            for (let i = 0; i < w * h; i++) data.set([240, 240, 240, 255], i * 4);
            return {{ data }};
          }},
        }}),
      }};
    }}
    return new FakeEl(tag);
  }},
}};

const routes = [];
const info = {{ doc_id: "card1", version: 1, scanned_pages: [], backdrop_pages: [1], sizes: [[595, 420]], issued: false }};
const sheet = new FakeEl("div");
const img = new FakeEl("img");
Object.assign(img, {{ complete: true, naturalWidth: 595, naturalHeight: 420 }});
sheet.append(img);

const editor = createPageEditor({{
  state: () => ({{ info, mode: 1, busy: false }}),
  post: async (route) => {{
    routes.push(route);
    if (route.startsWith("words")) {{
      return {{ words: [{{ rect: [40, 14, 180, 38.4], text: "안내", line: "text-1" }}] }};
    }}
    return {{}};
  }},
  t: k => k,
  action: fn => fn(),
  commitEditor: async () => {{}},
  openField: () => {{}},
  changed: () => {{}},
  status: () => {{}},
}}, {{ createScan, blankRect, needsInkVerification }});

editor.bind(sheet, 1);
sheet.dispatchEvent({{ type: "click", detail: 1, clientX: 230, clientY: 26.2, target: img }});
await new Promise(r => setTimeout(r, 20));
const inp = sheet.querySelector(".printed-entry");
const heightPt = inp ? parseFloat(inp.style.height) * 420 / 100 : 0;
editor.close();
process.stdout.write(JSON.stringify({{ routes, heightPt }}));
""")
    assert any(r.startswith("words") for r in out["routes"]), f"expected /api/words fetch on backdrop page: {out['routes']}"
    assert out["heightPt"] >= 33.5, f"backdrop blank editor did not grow for 24.4 pt heading: {out['heightPt']}"


def test_web_ocr_bridge_and_desktop_ocr_include_lower_scale_fallback():
    """Both desktop ocr.py and web/ocr_bridge.py must keep the secondary lower-scale pass for sparse covers."""
    desktop_src = (ROOT / "src" / "pdf_patch" / "ocr.py").read_text(encoding="utf-8")
    web_src = (ROOT / "web" / "ocr_bridge.py").read_text(encoding="utf-8")
    assert "low_scale" in desktop_src and "has_body" in desktop_src
    assert "low_scale" in web_src and "has_body" in web_src
    # Confirm web/ocr_bridge.py parses cleanly.
    import ast
    ast.parse(web_src)


@pytest.mark.parametrize("rotation", [0, 90])
def test_partial_hidden_layer_does_not_override_nearby_optical_word(rotation):
    from pdf_patch import scanstyle

    with pymupdf.open() as art, pymupdf.open() as scan:
        drawn = art.new_page(width=200, height=200)
        drawn.insert_text((24, 51), "Local", fontsize=16)
        drawn.insert_text((24, 169), "Footer", fontsize=10)
        page = scan.new_page(width=200, height=200)
        page.insert_image(page.rect, pixmap=drawn.get_pixmap(matrix=pymupdf.Matrix(3, 3)), rotate=rotation)
        page.set_rotation(rotation)
        footer = pymupdf.Rect(drawn.get_text("words")[1][:4])*page.derotation_matrix
        overlay.insert_hidden_text(page, footer, "Footer")
        cache = scanstyle.RasterCache(1 << 20)
        frozen = scanstyle.blank_reference(page, (33, 65), "revision", cache=cache)
        assert frozen["rect"] and frozen["display_rect"][3] < 55
        assert frozen["text"] is None
        assert frozen["samples"][0]["height"] > 10
        assert scanstyle.blank_reference(page, (33, 65), "revision", cache=cache) == frozen
        assert 0 < cache.used <= cache.limit
