"""Synthetic regression tests for Task FIXR12 (zero exterior spill on scans & web hover preemption).

100% synthetic — never reads corpus/ or out/. Covers:
1. Printed-ink targeting on misaligned hidden OCR layers (no spill into adjacent baselines).
2. Masked MRC JPX isolation for `edit_printed` on both `/SMask` and 1-bit stencil `/Mask` layers.
3. MuPDF < 1.28 `Tz`-inflated `get_texttrace()` vertical-bbox normalization in `session.py`.
4. `ocr.py` spaced bullet/interpunct split (`ART·PORTFOLIO` -> `ART`, `·`, `PORTFOLIO`) with tight
   CJK interpunct preservation (`한·일`) and wide-tracked digit preservation (`16`).
5. `web/worker.js` macrotask turn yielding (`yield_worker_turn`) + hover prefetch supersession +
   `read-region` preemption of `words?prefetch=1&hover=1`, plus `scan.js` `scheduleRegionalHover`.
"""
from __future__ import annotations

import io
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pymupdf
import pytest
from PIL import Image, ImageDraw, ImageFont

from pdf_patch import ocr, overlay, session as sess_mod

ROOT = Path(__file__).resolve().parents[1]


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        ROOT / "src/pdf_patch/assets/fonts/NanumGothic-Regular.ttf",
        ROOT / "src/pdf_patch/assets/fonts/NanumMyeongjo-Regular.ttf",
        Path("/System/Library/Fonts/Helvetica.ttc"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    for path in candidates:
        if path.exists():
            try:
                return ImageFont.truetype(str(path), size)
            except OSError:
                continue
    return ImageFont.load_default()


def _run_node_module(script: str) -> dict:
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


# ------------------------------------------------------------------ 1. Misaligned hidden box vs printed ink
def test_fixr12_printed_ink_box_avoids_misaligned_hidden_layer_spill(tmp_path: Path):
    """When the hidden OCR word box is shifted upward into the previous line, editing at the
    optical ink box (`rect`) with `layer_rect` keeps 0 changed pixels on the line above while
    replacing the hidden word in sync."""
    src = tmp_path / "misaligned.pdf"
    w_pt, h_pt = 320.0, 180.0
    canvas = Image.new("RGB", (640, 360), (245, 243, 238))
    draw = ImageDraw.Draw(canvas)
    font = _load_font(24)
    # Line 1 sits right above Line 2 ("Virginia" above "mark").
    draw.text((80, 96), "Virginia", fill=(20, 20, 20), font=font)
    draw.text((80, 132), "mark", fill=(20, 20, 20), font=font)
    # Tight vertical frame to the right so reflow stays inside the word box.
    draw.line((200, 90, 200, 180), fill=(20, 20, 20), width=3)
    buf = io.BytesIO()
    canvas.save(buf, format="PNG")

    with pymupdf.open() as doc:
        pg = doc.new_page(width=w_pt, height=h_pt)
        pg.insert_image(pg.rect, stream=buf.getvalue())
        pg.insert_text((40, 60), "Virginia", fontsize=12, render_mode=3)
        # Misaligned hidden box for "mark": shifted 4 pt higher than the actual ink (y=66..78)!
        pg.insert_text((40, 72), "mark", fontsize=14, render_mode=3)
        doc.save(src)
        words = pg.get_text("words")
        mark_w = next(w for w in words if w[4] == "mark")
        layer_rect = [
            mark_w[0] + 2.0,
            (mark_w[1] + mark_w[3]) / 2 - 0.25,
            mark_w[2] - 2.0,
            (mark_w[1] + mark_w[3]) / 2 + 0.25,
        ]

    # Optical ink box tightly covers the printed "mark" at 2x pixels y=132..158 -> 66..79 pt.
    ink_rect = [39.5, 66.0, 74.0, 79.0]
    dst = tmp_path / "misaligned_out.pdf"
    op = sess_mod.TextEdit(1, ink_rect, "Xark", "edit_printed", layer_rect=layer_rect, scope="word")
    sess_mod.apply(src, dst, [op])

    with pymupdf.open(src) as a, pymupdf.open(dst) as b:
        assert dst.read_bytes().startswith(src.read_bytes())
        assert b.version_count == a.version_count + 1
        assert b[0].search_for("Xark")
        assert not b[0].search_for("mark")
        assert b[0].search_for("Virginia")
        pa = np.frombuffer(a[0].get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False).samples, np.uint8).reshape(360, 640, 3)
        pb = np.frombuffer(b[0].get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False).samples, np.uint8).reshape(360, 640, 3)
        diff = np.any(pa != pb, axis=2)
        # Line 1 ("Virginia", y_px=96..124) must have 0 changed pixels!
        assert int(diff[94:126, 70:220].sum()) == 0
        # All changed pixels must stay within ink_rect (+1 device px interpolation margin).
        assert diff[132:158, 79:148].any()
        diff[130:160, 77:150] = False
        assert int(diff.sum()) == 0


# ------------------------------------------------------------------ 2. Masked MRC JPX isolation for edit_printed
@pytest.mark.parametrize("mask_kind", ["SMask", "Mask"])
def test_fixr12_masked_mrc_jpx_edit_printed_zero_exterior_spill(tmp_path: Path, monkeypatch, mask_kind: str):
    """2-layer MRC JPX (opaque JPX background + JPX foreground carrying /SMask or 1-bit /Mask)
    edited via `edit_printed` must preserve original JPX codestreams and produce 0 exterior pixels
    even under cross-decoder OpenJPEG drift, leaving sibling pages untouched."""
    w_pt, h_pt = 320.0, 220.0
    bg_arr = np.full((220, 320, 3), 240, np.uint8)
    bg_buf = io.BytesIO()
    Image.fromarray(bg_arr).save(bg_buf, "JPEG2000", irreversible=True, quality_layers=[12])

    fg_arr = np.full((440, 640, 3), 24, np.uint8)
    fg_buf = io.BytesIO()
    Image.fromarray(fg_arr).save(fg_buf, "JPEG2000", irreversible=True, quality_layers=[12])

    # Paint two separate words into the mask: "HELLO" (edited) and "WORLD" (untouched exterior).
    if mask_kind == "Mask":
        # 1-bit stencil ImageMask: 0 = opaque foreground ink, 255 = transparent
        mask_pil = Image.new("L", (640, 440), 255)
        draw = ImageDraw.Draw(mask_pil)
        draw.text((60, 60), "HELLO", fill=0, font=_load_font(40))
        draw.text((60, 260), "WORLD", fill=0, font=_load_font(40))
        mask_bytes = np.packbits((np.asarray(mask_pil) >= 128).astype(np.uint8), axis=1).tobytes()
        mask_dict = "<< /Type/XObject /Subtype/Image /Width 640 /Height 440 /ImageMask true /BitsPerComponent 1 >>"
    else:
        # 8-bit grayscale SMask: 255 = opaque foreground ink, 0 = transparent
        mask_pil = Image.new("L", (640, 440), 0)
        draw = ImageDraw.Draw(mask_pil)
        draw.text((60, 60), "HELLO", fill=255, font=_load_font(40))
        draw.text((60, 260), "WORLD", fill=255, font=_load_font(40))
        mask_bytes = np.asarray(mask_pil, np.uint8).tobytes()
        mask_dict = "<< /Type/XObject /Subtype/Image /Width 640 /Height 440 /ColorSpace/DeviceGray /BitsPerComponent 8 >>"

    src = tmp_path / f"mrc_{mask_kind.lower()}.pdf"
    with pymupdf.open() as doc:
        p1 = doc.new_page(width=w_pt, height=h_pt)
        bg_xref = p1.insert_image(p1.rect, stream=bg_buf.getvalue())
        fg_xref = p1.insert_image(p1.rect, stream=fg_buf.getvalue())
        mask_xref = overlay.new_stream_object(doc, mask_dict, mask_bytes, compress=True)
        doc.xref_set_key(fg_xref, mask_kind, f"{mask_xref} 0 R")
        p1.insert_text((30, 48), "HELLO", fontsize=20, render_mode=3)
        p1.insert_text((30, 148), "WORLD", fontsize=20, render_mode=3)
        # Share both JPX images on page 2.
        p2 = doc.new_page(width=w_pt, height=h_pt)
        p2.insert_image(p2.rect, xref=bg_xref)
        p2.insert_image(p2.rect, xref=fg_xref)
        doc.save(src)
        hw = next(w for w in doc[0].get_text("words") if w[4] == "HELLO")
        layer_rect = [hw[0] + 2.0, (hw[1] + hw[3]) / 2 - 0.25, hw[2] - 2.0, (hw[1] + hw[3]) / 2 + 0.25]

    orig_decode = overlay.decode_pixels

    def drifted_decode(doc, xref):
        arr = orig_decode(doc, xref)
        if doc.xref_get_key(xref, "Filter")[1] == "/JPXDecode":
            arr = arr.copy()
            # Perturb exterior region far from "HELLO" to prove original JPX stays untouched there.
            arr[240:320, 40:260, 0] ^= 3
        return arr

    monkeypatch.setattr(overlay, "decode_pixels", drifted_decode)
    monkeypatch.setattr(overlay, "_has_openjpeg", lambda: False)

    edit_rect = [28.0, 28.0, 108.0, 54.0]
    dst = tmp_path / f"mrc_{mask_kind.lower()}_out.pdf"
    op = sess_mod.TextEdit(1, edit_rect, "XELLO", "edit_printed", layer_rect=layer_rect, scope="word")
    sess_mod.apply(src, dst, [op])

    with pymupdf.open(src) as a, pymupdf.open(dst) as b:
        assert dst.read_bytes().startswith(src.read_bytes())
        assert a.xref_stream_raw(bg_xref) == b.xref_stream_raw(bg_xref)
        assert a.xref_stream_raw(fg_xref) == b.xref_stream_raw(fg_xref)
        # Page 2 (shared images) is bit-identical.
        assert a[1].get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False).samples == b[1].get_pixmap(
            matrix=pymupdf.Matrix(2, 2), alpha=False
        ).samples
        # Page 1 has 0 changed pixels outside the edited region despite OpenJPEG drift!
        pa = np.frombuffer(a[0].get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False).samples, np.uint8).reshape(440, 640, 3)
        pb = np.frombuffer(b[0].get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False).samples, np.uint8).reshape(440, 640, 3)
        diff = np.any(pa != pb, axis=2)
        assert diff[56:108, 56:216].any()
        diff[52:114, 52:240] = False
        assert int(diff.sum()) == 0, f"{mask_kind} MRC JPX spilled {int(diff.sum())} exterior px"
        assert b[0].search_for("XELLO")
        assert b[0].search_for("WORLD")


# ------------------------------------------------------------------ 3. MuPDF < 1.28 Tz-inflated texttrace fix
def test_fixr12_tz_texttrace_bbox_normalization():
    """Verify exact algebraic recovery of MuPDF < 1.28 Tz-inflated hidden texttrace vertical boxes
    (both horizontal and vertical spans), preserving non-target baselines."""
    # Mirrors MuPDF 1.27.2 output on a 40 Tf + 405.76 Tz hidden ':' span and 40 Tf + 165.77 Tz ')' span
    # sitting 30.7 pt below the target baseline (213.20).
    legacy_spans = [
        {
            "font": "Times-Roman",
            "size": 66.308,
            "type": 3,
            "dir": (1.0, 0.0),
            "bbox": (206.16, 193.60, 228.24, 259.91),
            "chars": ((ord(")"), 12, (206.16, 243.92), (206.16, 193.60, 228.24, 259.91)),),
        },
        {
            "font": "Times-Roman",
            "size": 162.304,
            "type": 3,
            "dir": (1.0, 0.0),
            "bbox": (228.24, 120.75, 273.36, 283.05),
            "chars": ((ord(":"), 29, (228.24, 243.92), (228.24, 120.75, 273.36, 283.05)),),
        },
        # Visible span (type=0) must remain untouched.
        {
            "font": "Times-Roman",
            "size": 162.304,
            "type": 0,
            "dir": (1.0, 0.0),
            "bbox": (228.24, 120.75, 273.36, 283.05),
            "chars": ((ord(":"), 29, (228.24, 243.92), (228.24, 120.75, 273.36, 283.05)),),
        },
        # Vertical rotated hidden span (dir=(0, 1)) with 200% Tz -> ratio = 0.5 perpendicular on x.
        {
            "font": "Times-Roman",
            "size": 40.0,
            "type": 3,
            "dir": (0.0, 1.0),
            "bbox": (70.0, 100.0, 110.0, 120.0),
            "chars": ((ord("V"), 57, (100.0, 100.0), (70.0, 100.0, 110.0, 120.0)),),
        },
    ]
    rawdict = {
        "blocks": [
            {
                "lines": [
                    {
                        "spans": [
                            {
                                "font": "Times-Roman",
                                "size": 51.500,
                                "chars": [{"c": ")", "origin": (206.16, 243.92)}],
                            },
                            {
                                "font": "Times-Roman",
                                "size": 80.573,
                                "chars": [{"c": ":", "origin": (228.24, 243.92)}],
                            },
                            {
                                "font": "Times-Roman",
                                "size": (40.0 * 20.0) ** 0.5,
                                "chars": [{"c": "V", "origin": (100.0, 100.0)}],
                            },
                        ]
                    }
                ]
            }
        ]
    }
    fixed = sess_mod._fix_tz_texttrace_spans(legacy_spans, rawdict)
    # ')' recovers true [213.56, 253.56] (does NOT cross y=203.05!)
    rc_paren = fixed[0]["chars"][0][3]
    assert abs(rc_paren[1] - 213.56) < 0.05 and abs(rc_paren[3] - 253.56) < 0.05
    assert fixed[0]["bbox"] == rc_paren
    # ':' recovers true [213.56, 253.56] instead of inflated [120.75, 283.05]!
    rc_colon = fixed[1]["chars"][0][3]
    assert abs(rc_colon[1] - 213.56) < 0.05 and abs(rc_colon[3] - 253.56) < 0.05
    assert fixed[1]["bbox"] == rc_colon
    # Visible span untouched.
    assert fixed[2]["bbox"] == (228.24, 120.75, 273.36, 283.05)
    # Vertical span rescales x perpendicular to dir=(0, 1): 100 + (70-100)*0.5 = 85, 100 + (110-100)*0.5 = 105.
    rc_vert = fixed[3]["chars"][0][3]
    assert abs(rc_vert[0] - 85.0) < 0.05 and abs(rc_vert[2] - 105.0) < 0.05


# ------------------------------------------------------------------ 4. ocr.py spaced bullet split & tight interpunct keep
def test_fixr12_ocr_spaced_bullet_splits_while_tight_interpunct_stays_intact():
    """Spaced bullet separators (e.g. 'ART · PORTFOLIO' even with expanded touching CTC boxes)
    must split cleanly on both sides of '·', while tight '한·일' stays one token."""
    font = _load_font(44)

    # 4a) "ART  ·  PORTFOLIO" with CTC-expanded touching character boxes (mirrors web/ocr_bridge.py).
    pil = Image.new("RGB", (520, 96), (235, 220, 180))
    dr = ImageDraw.Draw(pil)
    dr.text((20, 22), "ART", fill=(20, 20, 20), font=font)
    dr.ellipse((134, 44, 140, 50), fill=(20, 20, 20))  # centered dot '·'
    dr.text((166, 22), "PORTFOLIO", fill=(20, 20, 20), font=font)
    arr = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    quad = [[16.0, 18.0], [490.0, 18.0], [490.0, 76.0], [16.0, 76.0]]
    # Simulate CTC-expanded boxes whose edges touch (box_gap == 0 around '·')!
    centers = [
        ("A", 34), ("R", 64), ("T", 92), ("·", 137),
        ("P", 180), ("O", 210), ("R", 242), ("T", 270),
        ("F", 296), ("O", 324), ("L", 354), ("I", 374), ("O", 398),
    ]
    citems = []
    for idx, (ch, cx) in enumerate(centers):
        l = 16.0 if idx == 0 else 0.5 * (centers[idx - 1][1] + cx)
        r = 420.0 if idx + 1 == len(centers) else 0.5 * (cx + centers[idx + 1][1])
        citems.append((ch, 0.99, [[l, 20.0], [r, 20.0], [r, 74.0], [l, 74.0]]))
    split = ocr._split_line_words(quad, "ART·PORTFOLIO", citems, img_bgr=arr)
    assert [t[4] for t in split] == ["ART", "·", "PORTFOLIO"], f"Unexpected bullet split: {split}"

    # 4b) Tight CJK interpunct "한·일" (small gap around '·') must stay one token.
    pil_tight = Image.new("RGB", (220, 80), (255, 255, 255))
    ImageDraw.Draw(pil_tight).text((24, 18), "한·일", fill=(15, 15, 15), font=_load_font(40))
    arr_tight = cv2.cvtColor(np.asarray(pil_tight), cv2.COLOR_RGB2BGR)
    quad_t = [[20.0, 14.0], [150.0, 14.0], [150.0, 66.0], [20.0, 66.0]]
    citems_t = [
        ("한", 0.99, [[24.0, 18.0], [64.0, 18.0], [64.0, 60.0], [24.0, 60.0]]),
        ("·", 0.99, [[64.0, 18.0], [78.0, 18.0], [78.0, 60.0], [64.0, 60.0]]),
        ("일", 0.99, [[78.0, 18.0], [118.0, 18.0], [118.0, 60.0], [78.0, 60.0]]),
    ]
    split_t = ocr._split_line_words(quad_t, "한·일", citems_t, img_bgr=arr_tight)
    assert [t[4] for t in split_t] == ["한·일"], f"Tight interpunct falsely split: {split_t}"


# ------------------------------------------------------------------ 5. Web worker macrotask preemption & scan.js regional hover
def test_fixr12_worker_macrotask_preemption_and_scan_regional_hover():
    """Verify web/worker.js yields macrotask turns (`yield_worker_turn`) so `read-region`
    preempts a microtask-tight `words?prefetch=1&hover=1` loop and resumes it cleanly afterward,
    and verify `scan.js` `scheduleRegionalHover` displays `.word-hover` from regional words."""
    worker_src = (ROOT / "web/worker.js").read_text(encoding="utf-8")
    scan_uri = (ROOT / "src/pdf_patch/ui_static/scan.js").resolve().as_uri()
    out = _run_node_module(f"""
import vm from "node:vm";
import * as scan from {json.dumps(scan_uri)};

// --- Part A: worker.js macrotask preemption ---
const posted = [];
const trace = [];
let p2BatchesDone = 0;

const ctx = {{
  URL, Response, Request, TextEncoder, TextDecoder, MessageChannel,
  Uint8Array, ArrayBuffer, Map, Object, Promise, Error, String, Number, JSON,
  setTimeout, clearTimeout,
  location: {{ href: "https://example.test/app/" }},
  importScripts() {{}},
  postMessage(msg) {{ posted.push(msg); }},
  loadPyodide: async () => ({{
    loadPackage: async () => {{}},
    FS: {{ mkdir() {{}} }},
    unpackArchive() {{}},
    runPython() {{
      return async (method, path, headersJson, bytes) => {{
        const body = JSON.parse(new TextDecoder().decode(bytes) || "{{}}");
        const enc = obj => ({{ status: 200, headers: {{ "Content-Type": "application/json" }},
          body: new TextEncoder().encode(JSON.stringify(obj)) }});
        if (path.startsWith("/api/words") && body.page === 1) {{
          trace.push("p1-start");
          for (let i = 0; i < 10; i++) {{
            await ctx.yield_worker_turn();
            if (ctx.ocr_should_preempt()) {{
              trace.push("p1-preempted");
              throw new Error("OCRPreempted: superseded by p2 hover");
            }}
            await Promise.resolve();
          }}
          return enc({{ words: [] }});
        }}
        if (path.startsWith("/api/words") && body.page === 2) {{
          trace.push(`p2-start-${{p2BatchesDone}}`);
          while (p2BatchesDone < 4) {{
            await ctx.yield_worker_turn();
            if (ctx.ocr_should_preempt()) {{
              trace.push(`p2-preempted-${{p2BatchesDone}}`);
              throw new Error("OCRPreempted: high-priority read-region");
            }}
            // Simulate a synchronous WASM ORT batch (~12 ms CPU) followed by a microtask resolve.
            const until = Date.now() + 12;
            while (Date.now() < until) {{}}
            await Promise.resolve();
            p2BatchesDone++;
          }}
          trace.push("p2-done");
          return enc({{ words: [{{ rect: [487, 37, 514, 44], text: "08589", line: "ocr-1-0" }}] }});
        }}
        if (path === "/api/read-region") {{
          trace.push("read-region-run");
          return enc({{ words: [{{ rect: [487, 37, 514, 44], text: "08589" }}] }});
        }}
        return enc({{}});
      }};
    }},
  }}),
}};
ctx.self = ctx;
vm.runInNewContext({json.dumps(worker_src)}, ctx);

const encReq = obj => new TextEncoder().encode(JSON.stringify(obj)).buffer;
const send = msg => ctx.onmessage({{ data: msg }});
send({{ id: 1, op: "boot", buffers: {{ "python.zip": new ArrayBuffer(0) }}, wheel: "pymupdf.whl" }});
await new Promise(r => setTimeout(r, 15));

// 1) Page 1 background prefetch starts
send({{ id: 2, op: "request", method: "POST", path: "/api/words?prefetch=1", headers: {{}}, bytes: encReq({{ page: 1 }}) }});
// 2) Hover prefetch on page 2 arrives while page 1 is running -> supersedes page 1!
send({{ id: 3, op: "request", method: "POST", path: "/api/words?prefetch=1&hover=1", headers: {{}}, bytes: encReq({{ page: 2 }}) }});
await new Promise(r => setTimeout(r, 8));
// 3) Interactive read-region arrives during page 2 hover prefetch -> preempts page 2!
send({{ id: 4, op: "request", method: "POST", path: "/api/read-region", headers: {{}}, bytes: encReq({{ page: 2, rect: [400, 0, 587, 106] }}) }});
await new Promise(r => setTimeout(r, 120));

const byId = id => posted.find(m => m.id === id);
const dec = m => m?.bytes ? JSON.parse(new TextDecoder().decode(new Uint8Array(m.bytes))) : null;

// --- Part B: scan.js scheduleRegionalHover shows .word-hover while full-words is pending ---
class FakeEl {{
  constructor(tag) {{
    this.tagName = tag.toUpperCase();
    this.style = {{}};
    this.children = [];
    this.listeners = {{}};
    this.attrs = {{}};
    this.className = "";
    this.hidden = false;
    this.isConnected = true;
    this.classList = {{ contains: () => false }};
  }}
  append(...els) {{ this.children.push(...els); }}
  remove() {{ this.removed = true; }}
  setAttribute(k, v) {{ this.attrs[k] = v; }}
  closest() {{ return null; }}
  querySelector(sel) {{
    if (sel === ".word-hover") return this.children.find(c => c.className === "word-hover") || null;
    return null;
  }}
  getBoundingClientRect() {{ return {{ left: 0, top: 0, width: 587, height: 777 }}; }}
  addEventListener(ev, fn) {{ (this.listeners[ev] ||= []).push(fn); }}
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
  state: () => ({{ info: {{ doc_id: 1, version: 0, issued: false, allow_ocr: true, scanned_pages: [2], sizes: [[588, 776], [587, 777]] }}, mode: 1 }}),
  transport: () => ({{ request: () => {{}} }}),
  post: async (route, body) => {{
    posts.push(route);
    if (route.startsWith("words")) return new Promise(() => {{}}); // stays pending
    if (route === "read-region") return {{ words: [{{ rect: [487, 37, 514, 44], text: "08589" }}] }};
    return {{}};
  }},
  t: k => k, action: fn => fn(), commitEditor: async () => {{}}, openField: () => {{}}, changed: () => {{}}, status: () => {{}},
}});
const sheet = new FakeEl("div");
ctrl.bindPage(sheet, 2);
sheet.listeners.pointermove[0]({{ target: sheet, clientX: 500, clientY: 40, buttons: 0 }});
await new Promise(r => setTimeout(r, 420));
const hoverEl = sheet.querySelector(".word-hover");
const hoverShown = !hoverEl.hidden;
const hoverLeft = hoverEl.style.left;
ctrl.dispose();

process.stdout.write(JSON.stringify({{
  trace,
  p1Body: dec(byId(2)),
  p2Body: dec(byId(3)),
  regBody: dec(byId(4)),
  readRegionBeforeP2Done: trace.indexOf("read-region-run") < trace.indexOf("p2-done"),
  p1Preempted: trace.includes("p1-preempted"),
  posts,
  hoverShown,
  hoverLeft,
}}));
""")
    assert out["p1Preempted"] is True
    assert out["p1Body"] == {"words": [], "stale": True}
    assert out["readRegionBeforeP2Done"] is True, f"read-region did not preempt p2 hover prefetch: {out['trace']}"
    assert out["regBody"]["words"][0]["text"] == "08589"
    assert out["p2Body"]["words"][0]["text"] == "08589"
    assert "read-region" in out["posts"]
    assert out["hoverShown"] is True and out["hoverLeft"]
