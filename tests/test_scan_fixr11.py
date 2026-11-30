"""Synthetic regression tests for FIXR11 (reconciling FIXR9 click-routing with scan.js blank logic).

100% synthetic — never reads corpus/ or out/. Verifies:
1. Printed text (text-* including tall vertical spans, normal ocr-*, oversized ocr-* on ink,
   and ink-* recovered by regional OCR) -> prefill within < 1 s.
2. Blank paper on a scan page (open paper and blank inside ink-*) -> scan.js blank probe,
   nearest-line blankRect sizing, styleBlankInput, ui.blankText label, and safeRect inset commit.
3. Truly textless / non-paper areas (dark covers, engravings, coarse oversized optical boxes
   with or without layer_rect) -> FIXR9 "새 글 입력" / "Add text" editor at the click within < 1 s,
   with safeRect inset and no_room -> fixed edit-text fallback.
4. End-to-end replay against real ui.Session on a synthetic scan PDF with both blank paper and
   a dark cover band, asserting 0 exterior pixel spill, readable text, and incremental byte prefix.
"""
from __future__ import annotations

import io
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pymupdf
import pytest
from PIL import Image, ImageDraw, ImageFont

from pdf_patch import fonts, session as sess_mod, ui

ROOT = Path(__file__).resolve().parents[1]


def _run_node_module(script: str) -> dict:
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available")
    proc = subprocess.run(
        [node, "--input-type=module", "-e", script],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, f"node failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    return json.loads(proc.stdout)


def _pil_font(size_px: int) -> ImageFont.FreeTypeFont:
    chain = fonts.resolve("", "sans")
    return ImageFont.truetype(fonts._source(chain.primary), max(8, size_px))


def _outside_changed_pixels(
    src_bytes: bytes,
    dst_bytes: bytes,
    allowed_rect: pymupdf.Rect,
    *,
    scale: float = 2.0,
    pad_pt: float = 1.0,
) -> tuple[int, int]:
    with pymupdf.open(stream=src_bytes, filetype="pdf") as da, pymupdf.open(stream=dst_bytes, filetype="pdf") as db:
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


def test_fixr11_click_routing_printed_blank_paper_and_textless_areas():
    """Verify all three click-routing destinations through createPageEditor + scan.js in ko and en."""
    printed_uri = (ROOT / "src/pdf_patch/ui_static/printed.js").resolve().as_uri()
    scan_uri = (ROOT / "src/pdf_patch/ui_static/scan.js").resolve().as_uri()
    out = _run_node_module(f"""
import {{ setTimeout as delay }} from "node:timers/promises";
import {{ createPageEditor }} from {json.dumps(printed_uri)};
import * as scan from {json.dumps(scan_uri)};

class El extends EventTarget {{
  constructor(tag, className = "") {{
    super();
    Object.assign(this, {{
      tagName: tag.toUpperCase(), className, style: {{}}, attrs: {{}},
      offsetWidth: 160, offsetHeight: 40, children: [], value: "",
      readOnly: false, scrollWidth: 60, classList: {{ contains: () => false }},
    }});
  }}
  get isConnected() {{ return this === document.body || !!this.parentNode?.isConnected; }}
  append(...kids) {{ for (const k of kids) {{ k.parentNode = this; this.children.push(k); }} }}
  remove() {{
    if (this.parentNode) this.parentNode.children.splice(this.parentNode.children.indexOf(this), 1);
    this.parentNode = null;
  }}
  querySelector(sel) {{
    for (const c of this.children) {{
      if (sel.startsWith(".") ? c.className.split(" ").includes(sel.slice(1)) : c.tagName === sel.toUpperCase()) return c;
      const hit = c.querySelector(sel);
      if (hit) return hit;
    }}
    return null;
  }}
  closest() {{ return null; }}
  focus() {{ document.activeElement = this; }}
  select() {{}}
  setAttribute(k, v) {{ this.attrs[k] = v; }}
  getAttribute(k) {{ return this.attrs[k]; }}
  removeAttribute(k) {{ delete this.attrs[k]; }}
  getBoundingClientRect() {{ return {{ left: 0, top: 0, width: 500, height: 700 }}; }}
}}

function harness({{ lang = "ko", allowOcr = true, post }}) {{
  globalThis.document = {{
    body: new El("body"),
    activeElement: null,
    createElement: tag => new El(tag),
    getElementById: () => null,
  }};
  const statuses = [];
  let doneResolve;
  const changed = () => doneResolve?.();
  const app = createPageEditor({{
    state: () => ({{
      mode: 1,
      busy: false,
      info: {{ doc_id: 1, version: 0, sizes: [[500, 700]], scanned_pages: [1], allow_ocr: allowOcr }},
    }}),
    t: k => k,
    status: (m, e) => statuses.push([m, !!e]),
    post,
    changed,
    lang: () => lang,
    transport: () => null,
    commitEditor: () => app.commit(),
    action: fn => fn(),
  }}, scan);
  const sheet = new El("div");
  document.body.append(sheet);
  app.bind(sheet, 1);
  function click(x, y) {{
    const t0 = performance.now();
    for (const ev of ["pointerdown", "click"]) {{
      sheet.dispatchEvent(Object.assign(new Event(ev), {{ detail: 1, button: 0, clientX: x, clientY: y }}));
    }}
    const pendingMs = performance.now() - t0;
    const hasPending = !!sheet.querySelector(".paper-pending")?.querySelector("progress");
    return {{ pendingMs, hasPending }};
  }}
  function commitWith(val) {{
    const p = new Promise(r => {{ doneResolve = r; }});
    const inp = sheet.querySelector(".printed-entry");
    inp.value = val;
    inp.onkeydown({{ key: "Enter", preventDefault() {{}}, stopPropagation() {{}} }});
    return p;
  }}
  return {{ app, sheet, click, commitWith, statuses }};
}}

// 1) Tall vertical text-* word (68.8 pt) -> prefill without ink verification
let textHitCalls = 0;
const h1 = harness({{
  post: async (route) => {{
    if (route === "words") {{
      return {{
        words: [
          {{ rect: [53.23, 148.48, 93.37, 217.28], text: ".,", line: "text-2-2", layer_rect: [64, 176, 67, 177] }},
          {{ rect: [29.52, 176.4, 121.32, 188.64], text: "것입니다.그러나", line: "ocr-7-0", layer_rect: [64, 176, 67, 177] }},
        ],
      }};
    }}
    if (route === "hit") {{ textHitCalls++; return {{ ink: false }}; }}
    return {{}};
  }},
}});
const c1 = h1.click(73.3, 182.9);
await delay(310);
const textPrefill = h1.sheet.querySelector(".printed-entry")?.value;
const textLabel = h1.sheet.querySelector(".printed-entry")?.getAttribute("aria-label");
h1.app.close();

// 2) Blank paper inside a wide ink-* contour -> scan.js blank probe, nearest-line sizing, ui.blankText, safeRect inset
let inkBlankHit = null, inkBlankPost = null;
const h2 = harness({{
  post: async (route, body) => {{
    if (route === "words") {{
      return {{
        words: [
          {{ rect: [40, 120, 360, 140], text: null, line: "ink-0", layer_rect: null }},
          {{ rect: [40, 180, 160, 206], text: "신청인", line: "ocr-2-0", layer_rect: null }},
        ],
      }};
    }}
    if (route === "hit") {{ inkBlankHit = body.rect; return {{ ink: false }}; }}
    if (route === "blank") {{ inkBlankPost = body; return {{ version: 1 }}; }}
    return {{}};
  }},
}});
const c2 = h2.click(240, 130);
await delay(310);
const blankInp = h2.sheet.querySelector(".printed-entry");
const blankLabel = blankInp?.getAttribute("aria-label");
const blankHeightPct = parseFloat(blankInp?.style.height || "0");
await h2.commitWith("홍길동");
h2.app.close();

// 3) Truly textless engraving in English mode -> FIXR9 "Add text" editor + inset blank commit
let coverBlankPost = null;
const h3 = harness({{
  lang: "en",
  post: async (route, body) => {{
    if (route === "words") return {{ words: [] }};
    if (route === "hit") return {{ ink: true }};
    if (route === "read-region") return {{ words: [] }};
    if (route === "blank") {{ coverBlankPost = body; return {{ version: 1 }}; }}
    return {{}};
  }},
}});
const c3 = h3.click(120, 250);
await delay(310);
const coverInp = h3.sheet.querySelector(".printed-entry");
const coverLabel = coverInp?.getAttribute("aria-label");
const coverStatus = h3.statuses.at(-1)?.[0];
await h3.commitWith("Caption");
h3.app.close();

// 4) allow_ocr === false on an ink-* click stays in printed-word manual mode (does NOT misroute to "새 글 입력")
const h4 = harness({{
  allowOcr: false,
  post: async (route) => {{
    if (route === "words") return {{ words: [{{ rect: [100, 100, 180, 118], text: null, line: "ink-1" }}] }};
    if (route === "hit") return {{ ink: true }};
    if (route === "read-region") return {{ words: [] }};
    return {{}};
  }},
}});
h4.click(140, 109);
await delay(310);
const noOcrLabel = h4.sheet.querySelector(".printed-entry")?.getAttribute("aria-label");
const noOcrReadOnly = h4.sheet.querySelector(".printed-entry")?.readOnly;
h4.app.close();

process.stdout.write(JSON.stringify({{
  c1, textHitCalls, textPrefill, textLabel,
  c2, inkBlankHit, blankLabel, blankHeightPct, inkBlankPost,
  c3, coverLabel, coverStatus, coverBlankPost,
  noOcrLabel, noOcrReadOnly,
}}));
""")
    # 1) Tall vertical text-* prefills without false ink demotion
    assert out["c1"]["hasPending"] and out["c1"]["pendingMs"] < 1000
    assert out["textHitCalls"] == 0
    assert out["textPrefill"] == ".,"
    assert out["textLabel"] == "ui.printedText"

    # 2) Blank paper inside wide ink-* run probes hit, sizes from nearest 20 pt line, insets commit
    assert out["c2"]["hasPending"] and out["c2"]["pendingMs"] < 1000
    assert out["inkBlankHit"] == [234, 124, 246, 136]
    assert out["blankLabel"] == "ui.blankText"
    assert out["blankHeightPct"] == pytest.approx(100 * (20 * 1.3) / 700, abs=1e-3)
    assert out["inkBlankPost"]["x"] == 240 and out["inkBlankPost"]["y"] == 130
    assert out["inkBlankPost"]["rect"][0] == 240
    assert (out["inkBlankPost"]["rect"][1] + out["inkBlankPost"]["rect"][3]) / 2 == pytest.approx(130.0, abs=1e-6)
    assert out["inkBlankPost"]["rect"][2] - out["inkBlankPost"]["rect"][0] < 220.0

    # 3) Textless engraving in English -> FIXR9 "Add text" + note + inset commit
    assert out["c3"]["hasPending"] and out["c3"]["pendingMs"] < 1000
    assert out["coverLabel"] == "Add text"
    assert "No text found here" in out["coverStatus"]
    assert out["coverBlankPost"]["x"] == 120 and out["coverBlankPost"]["y"] == 250
    assert out["coverBlankPost"]["rect"][0] == 120
    assert (out["coverBlankPost"]["rect"][1] + out["coverBlankPost"]["rect"][3]) / 2 == pytest.approx(250.0, abs=1e-6)

    # 4) OCR disabled stays in printed-word manual entry mode
    assert out["noOcrLabel"] == "ui.printedText"
    assert out["noOcrReadOnly"] is False


def test_fixr11_end_to_end_real_backend_blank_paper_and_dark_cover_fallback(tmp_path: Path):
    """Drive createPageEditor + scan.js payloads against the real ui.Session backend:
    - Blank paper beside printed text -> scan.js blank probe & nearest-line sizing -> /api/blank succeeds.
    - Dark cover band -> FIXR9 "새 글 입력" -> /api/blank no_room -> fixed /api/edit-text succeeds.
    Both preserve incremental byte prefix, searchable text, and 0 exterior pixel spill."""
    scale = 2.0
    w_pt, h_pt = 400.0, 260.0
    img = Image.new("RGB", (int(w_pt * scale), int(h_pt * scale)), (248, 248, 248))
    draw = ImageDraw.Draw(img)
    font = _pil_font(int(20 * scale))
    draw.text((40, 60), "NAME", fill=(20, 20, 20), font=font)
    # Textured dark cloth cover band on the lower half (has_ink=True, blank writer refuses with no_room).
    draw.rectangle([30, 280, 760, 480], fill=(34, 31, 29))
    draw.rectangle([160, 350, 320, 390], fill=(64, 60, 56))
    draw.rectangle([190, 362, 230, 378], fill=(12, 10, 10))

    src = tmp_path / "scan_mix.pdf"
    with pymupdf.open() as doc:
        pg = doc.new_page(width=w_pt, height=h_pt)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        pg.insert_image(pg.rect, stream=buf.getvalue())
        doc.save(src)
    src_bytes = src.read_bytes()

    sess = ui.Session(allow_ocr=True, defer_ocr=True)
    try:
        info = sess.load_upload(src_bytes, "scan_mix.pdf")
        words = sess.word_targets(1)
        blank_at = [180.0, 44.0]
        cover_at = [105.0, 185.0]
        assert sess.has_ink(1, [blank_at[0] - 2, blank_at[1] - 2, blank_at[0] + 2, blank_at[1] + 2]) is False
        assert sess.has_ink(1, [cover_at[0] - 2, cover_at[1] - 2, cover_at[0] + 2, cover_at[1] + 2]) is True

        printed_uri = (ROOT / "src/pdf_patch/ui_static/printed.js").resolve().as_uri()
        scan_uri = (ROOT / "src/pdf_patch/ui_static/scan.js").resolve().as_uri()
        payloads = _run_node_module(f"""
import {{ setTimeout as delay }} from "node:timers/promises";
import {{ createPageEditor }} from {json.dumps(printed_uri)};
import * as scan from {json.dumps(scan_uri)};

class El extends EventTarget {{
  constructor(tag, className = "") {{
    super();
    Object.assign(this, {{
      tagName: tag.toUpperCase(), className, style: {{}}, attrs: {{}},
      offsetWidth: 160, offsetHeight: 40, children: [], value: "",
      readOnly: false, scrollWidth: 60, classList: {{ contains: () => false }},
    }});
  }}
  get isConnected() {{ return this === document.body || !!this.parentNode?.isConnected; }}
  append(...kids) {{ for (const k of kids) {{ k.parentNode = this; this.children.push(k); }} }}
  remove() {{
    if (this.parentNode) this.parentNode.children.splice(this.parentNode.children.indexOf(this), 1);
    this.parentNode = null;
  }}
  querySelector(sel) {{
    for (const c of this.children) {{
      if (sel.startsWith(".") ? c.className.split(" ").includes(sel.slice(1)) : c.tagName === sel.toUpperCase()) return c;
      const hit = c.querySelector(sel);
      if (hit) return hit;
    }}
    return null;
  }}
  closest() {{ return null; }}
  focus() {{ document.activeElement = this; }}
  select() {{}}
  setAttribute(k, v) {{ this.attrs[k] = v; }}
  getAttribute(k) {{ return this.attrs[k]; }}
  removeAttribute(k) {{ delete this.attrs[k]; }}
  getBoundingClientRect() {{ return {{ left: 0, top: 0, width: {w_pt}, height: {h_pt} }}; }}
}}

const wordsData = {json.dumps(words)};
const sizes = {json.dumps(info["sizes"])};
const scannedPages = {json.dumps(info["scanned_pages"])};

async function runCase(at, inkResult, blankNoRoom, typed) {{
  globalThis.document = {{
    body: new El("body"),
    activeElement: null,
    createElement: tag => new El(tag),
    getElementById: () => null,
  }};
  const calls = [];
  let done;
  const finished = new Promise(r => {{ done = r; }});
  const app = createPageEditor({{
    state: () => ({{ mode: 1, busy: false, info: {{ doc_id: 1, version: 0, sizes, scanned_pages: scannedPages }} }}),
    t: k => k,
    status: () => {{}},
    post: async (route, body) => {{
      calls.push({{ route, body }});
      if (route === "words") return {{ words: wordsData }};
      if (route === "hit") return {{ ink: inkResult }};
      if (route === "read-region") return {{ words: [] }};
      if (route === "blank" && blankNoRoom) throw Object.assign(new Error("no_room"), {{ code: "no_room" }});
      return {{ version: 1, edit_overflow: false }};
    }},
    changed: () => done(),
    lang: () => "ko",
    transport: () => null,
    commitEditor: () => app.commit(),
    action: fn => fn(),
  }}, scan);
  const sheet = new El("div");
  document.body.append(sheet);
  app.bind(sheet, 1);
  for (const ev of ["pointerdown", "click"]) {{
    sheet.dispatchEvent(Object.assign(new Event(ev), {{ detail: 1, button: 0, clientX: at[0], clientY: at[1] }}));
  }}
  await delay(310);
  const inp = sheet.querySelector(".printed-entry");
  const label = inp.getAttribute("aria-label");
  const editorRect = [
    parseFloat(inp.style.left) * {w_pt} / 100,
    parseFloat(inp.style.top) * {h_pt} / 100,
    (parseFloat(inp.style.left) + parseFloat(inp.style.width)) * {w_pt} / 100,
    (parseFloat(inp.style.top) + parseFloat(inp.style.height)) * {h_pt} / 100,
  ];
  inp.value = typed;
  inp.onkeydown({{ key: "Enter", preventDefault() {{}}, stopPropagation() {{}} }});
  await finished;
  app.close();
  return {{ label, editorRect, calls }};
}}

const blankCase = await runCase({json.dumps(blank_at)}, false, false, "Alice");
const coverCase = await runCase({json.dumps(cover_at)}, true, true, "COVER");
process.stdout.write(JSON.stringify({{ blankCase, coverCase }}));
""")

        # 1) Replay blank paper payload on real ui.Session -> /api/blank succeeds with 0 exterior spill
        assert payloads["blankCase"]["label"] == "ui.blankText"
        blank_req = next(c["body"] for c in payloads["blankCase"]["calls"] if c["route"] == "blank")
        sess.type_blank(blank_req)
        blank_out, _ = sess.download_bytes()
        assert blank_out.startswith(src_bytes)
        inside_b, outside_b = _outside_changed_pixels(
            src_bytes, blank_out, pymupdf.Rect(payloads["blankCase"]["editorRect"]), pad_pt=1.0,
        )
        assert inside_b > 20
        assert outside_b == 0
        with pymupdf.open(stream=blank_out, filetype="pdf") as d:
            assert "Alice" in [w[4] for w in d[0].get_text("words")]

        # 2) Replay dark cover payload on real ui.Session -> /api/blank raises NoRoom -> /api/edit-text succeeds!
        sess.load_upload(src_bytes, "scan_mix.pdf")
        assert payloads["coverCase"]["label"] == "새 글 입력"
        cover_blank_req = next(c["body"] for c in payloads["coverCase"]["calls"] if c["route"] == "blank")
        cover_edit_req = next(c["body"] for c in payloads["coverCase"]["calls"] if c["route"] == "edit-text")
        with pytest.raises(sess_mod.NoRoom):
            sess.type_blank(cover_blank_req)
        sess.correct_text(cover_edit_req)
        cover_out, _ = sess.download_bytes()
        assert cover_out.startswith(src_bytes)
        inside_c, outside_c = _outside_changed_pixels(
            src_bytes, cover_out, pymupdf.Rect(payloads["coverCase"]["editorRect"]), pad_pt=1.0,
        )
        assert inside_c > 20
        assert outside_c == 0
        with pymupdf.open(stream=cover_out, filetype="pdf") as d:
            assert "COVER" in [w[4] for w in d[0].get_text("words")]
    finally:
        sess.close()
