"""Synthetic regression tests for Task FIXR10 (SCAN Round 6).

Strictly self-contained synthetic fixtures (never reads corpus/ or out/):
1. Background OCR / prefetch version race in both desktop (`ui.py`) and web (`worker.js` + `scan.js`),
   plus content-addressed per-page word-target caching without version bumps.
2. Multi-layer MRC / masked JPX isolation in `session.py` (`type_scan` blank & `edit_printed`),
   preserving untouched original JPX codestreams and cross-page shared images.
3. Whole-word hidden-layer alignment and `no_room` condense fallback in `session.py`.
4. `ocr.py` framed-bookplate unspaced split (`EXLIBRIS` -> `EX`+`LIBRIS`), hyphen preservation
   (`104-10059-10218`), underlined/boxed vertical trim, detached below-line smudge rejection,
   and ink-verified horizontal CTC jitter guard (`ACTTV`).
5. `scan.js` vertical multi-char `pickRecognizedWord` clamp, 3-tier `hit(p)` (`text-*` > `ocr-*` > `ink-*`),
   oversized `ocr-*` ink verification, and narrow intra-line ink-gap recovery.
"""
from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pymupdf
import pytest
from PIL import Image, ImageDraw, ImageFont

from pdf_patch import clone_edit, ocr, overlay, session as sess_mod, ui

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
        capture_output=True,
        text=True, encoding="utf-8",
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, f"node failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    return json.loads(proc.stdout)


def _make_two_page_scan_pdf(tmp_path: Path, *, with_hidden_layer: bool = False) -> bytes:
    """Create a 2-page synthetic scanned PDF with clear words on both pages."""
    doc = pymupdf.open()
    font = _load_font(28)
    for idx, word in enumerate(("Alpha", "Beta")):
        canvas = Image.new("RGB", (600, 400), (250, 249, 246))
        draw = ImageDraw.Draw(canvas)
        draw.text((80, 120), f"{word} sample", fill=(20, 20, 20), font=font)
        # Draw a small form box on page 1 so detect_fields sees a field without label.
        if idx == 0:
            draw.rectangle((80, 240, 320, 290), outline=(40, 40, 40), width=2)
        buf = io.BytesIO()
        canvas.save(buf, format="PNG")
        pg = doc.new_page(width=300, height=200)
        pg.insert_image(pg.rect, stream=buf.getvalue())
        if with_hidden_layer:
            pg.insert_text((40, 74), word, fontsize=14, render_mode=3)
    raw = doc.tobytes()
    doc.close()
    return raw


# ------------------------------------------------------------------ 1a. Desktop background OCR race & side cache
def test_desktop_background_ocr_between_prefill_and_apply_never_rejects_edit(tmp_path: Path, monkeypatch):
    """Running background `/api/ocr` and `/api/words?prefetch=1` between prefill and apply
    must never bump `version` or reject the user's edit; stale prefetches return benign 200
    while genuine stale edits still return 409 `edit_stale`."""
    raw = _make_two_page_scan_pdf(tmp_path, with_hidden_layer=True)

    ocr_calls: list[int] = []
    real_page_words = ocr.page_words

    def fake_page_words(page, *, dpi=200):
        ocr_calls.append(page.number + 1)
        return [(40.0, 60.0, 88.0, 76.0, "Alpha" if page.number == 0 else "Beta", 0, 0, 0)]

    monkeypatch.setattr(ocr, "available", lambda: True)
    monkeypatch.setattr(ocr, "page_words", fake_page_words)

    # Use an inline executor so /api/ocr runs deterministically in-process without spawning.
    from concurrent.futures import Executor, Future

    class _InlinePool(Executor):
        def submit(self, fn, /, *args, **kwargs):
            fut: Future = Future()
            fut.set_result(fn(*args, **kwargs) if fn is ui._detect_page_fields else {"f0": "Name"})
            return fut

    session = ui.Session(allow_ocr=True, defer_ocr=True, ocr_executor=_InlinePool())
    from email.message import Message

    token = "fixr10-test-token"
    base_handler = ui.make_handler(session, token, 1)

    class _InProcessHandler(base_handler):
        def send_response(self, code, message=None):
            self.status = code
            self.response_headers = {}

        def send_header(self, key, value):
            self.response_headers[key] = value

        def end_headers(self):
            pass

    def api(path: str, payload: dict | bytes | None = None, *, ctype: str = "application/json") -> tuple[int, dict]:
        data = payload if isinstance(payload, bytes) else (json.dumps(payload).encode("utf-8") if payload is not None else b"")
        req = _InProcessHandler.__new__(_InProcessHandler)
        req.headers = Message()
        req.headers["Host"] = "127.0.0.1:1"
        req.headers["X-Token"] = token
        req.headers["Accept-Language"] = "ko"
        if payload is not None:
            req.headers["Content-Type"] = ctype
            req.headers["Content-Length"] = str(len(data))
        req.path = f"/api/{path}"
        req.rfile = io.BytesIO(data)
        req.wfile = io.BytesIO()
        if payload is None:
            req.do_GET()
        else:
            req.do_POST()
        return req.status, json.loads(req.wfile.getvalue().decode("utf-8"))

    try:
        st, info = api("upload", raw, ctype="application/pdf")
        assert st == 200
        doc_id, v0 = info["doc_id"], info["version"]
        # Force page 1 into ocr_pages so /api/ocr exercises the real handler path.
        session.ocr_pages = [1]

        # 1) User prefills page 1 (reads word targets).
        st, w1 = api("words", {"page": 1, "doc_id": doc_id, "version": v0})
        assert st == 200 and w1["words"]
        target = next(w for w in w1["words"] if w.get("text") == "Alpha")

        # 2) Background OCR & page-2 prefetch complete BETWEEN prefill and apply.
        st_ocr, res_ocr = api("ocr", {"doc_id": doc_id, "page": 1})
        assert st_ocr == 200 and res_ocr["labels"] == {"f0": "Name"}
        st_pf, res_pf = api("words?prefetch=1", {"page": 2, "doc_id": doc_id, "version": v0})
        assert st_pf == 200 and res_pf["words"]

        # Version must NOT have changed from background work.
        st_info, info_mid = api("info")
        assert st_info == 200 and info_mid["version"] == v0

        # 3) User's apply succeeds cleanly on the original version v0!
        st_edit, res_edit = api(
            "edit-text",
            {
                "page": 1,
                "rect": target["rect"],
                "layer_rect": target.get("layer_rect"),
                "value": "Omega",
                "scope": "word",
                "doc_id": doc_id,
                "version": v0,
            },
        )
        assert st_edit == 200, f"Apply failed after background OCR: {res_edit}"
        v1 = res_edit["version"]
        assert v1 == v0 + 1

        # 4) A stale background /api/words?prefetch=1 arriving AFTER apply with old version v0
        #    must return benign 200 {words: [], stale: True} (never 409 edit_stale!).
        st_stale_pf, body_stale_pf = api("words?prefetch=1", {"page": 2, "doc_id": doc_id, "version": v0})
        assert st_stale_pf == 200 and body_stale_pf == {"words": [], "stale": True}

        # 5) Genuine stale edit-text with old version v0 MUST still be rejected with 409 edit_stale.
        st_stale_edit, body_stale_edit = api(
            "edit-text",
            {
                "page": 1,
                "rect": target["rect"],
                "value": "Stale",
                "scope": "word",
                "doc_id": doc_id,
                "version": v0,
            },
        )
        assert st_stale_edit == 409 and body_stale_edit.get("code") == "edit_stale"

        # 6) Wrong doc_id on words?prefetch=1 MUST still return 409.
        st_wrong_doc, _ = api("words?prefetch=1", {"page": 2, "doc_id": doc_id + 99, "version": v1})
        assert st_wrong_doc == 409

        # 7) Untouched page 2 stays in Session._word_target_cache across page-1 edit!
        calls_before = len(ocr_calls)
        st_w2_again, _ = api("words", {"page": 2, "doc_id": doc_id, "version": v1})
        assert st_w2_again == 200
        assert len(ocr_calls) == calls_before, "Untouched page 2 should hit word-target side cache"
    finally:
        session.close()
        _ = real_page_words


# ------------------------------------------------------------------ 1b. Web worker.js + scan.js background OCR race
def test_web_worker_and_scan_js_race_never_emits_edit_stale():
    """Verify web/worker.js drops superseded `/api/words?prefetch=1` with benign 200 `{stale:true}`
    after a user edit (preserving 409 on doc switch), and `scan.js` succeeds cleanly when
    background OCR/prefetch overlaps prefill, apply, and download."""
    worker_src = (ROOT / "web/worker.js").read_text(encoding="utf-8")
    scan_uri = (ROOT / "src/pdf_patch/ui_static/scan.js").resolve().as_uri()
    out = _run_node_module(f"""
import vm from "node:vm";
import * as scan from {json.dumps(scan_uri)};

// --- Part A: web/worker.js queue behavior when edit-text supersedes preempted words?prefetch=1 ---
const posted = [];
const events = [];
let docVersion = 0;
let prefetchStarts = 0;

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
    runPython: () => async (method, path, headersJson, bytes) => {{
      events.push("start:" + path);
      if (path === "/api/words?prefetch=1") {{
        prefetchStarts++;
        // Yield once so interactive edit-text arrives and preempts us!
        await new Promise(r => setTimeout(r, 15));
        if (ctx.ocr_should_preempt()) {{
          events.push("preempted:" + path);
          throw new Error("OCRPreempted: yielded");
        }}
        events.push("ran:" + path);
        return {{
          status: 200,
          headers: {{ "Content-Type": "application/json" }},
          body: new TextEncoder().encode(JSON.stringify({{ words: [] }})),
        }};
      }}
      if (path === "/api/ocr") {{
        await new Promise(r => setTimeout(r, 5));
        events.push("done:/api/ocr");
        return {{
          status: 200,
          headers: {{ "Content-Type": "application/json" }},
          body: new TextEncoder().encode(JSON.stringify({{ labels: {{}} }})),
        }};
      }}
      if (path === "/api/edit-text") {{
        docVersion++;
        events.push("done:/api/edit-text");
        return {{
          status: 200,
          headers: {{ "Content-Type": "application/json" }},
          body: new TextEncoder().encode(JSON.stringify({{ version: docVersion, edit_overflow: false }})),
        }};
      }}
      if (path === "/api/upload") {{
        docVersion = 0;
        events.push("done:/api/upload");
        return {{
          status: 200,
          headers: {{ "Content-Type": "application/json" }},
          body: new TextEncoder().encode(JSON.stringify({{ doc_id: 2, version: 0 }})),
        }};
      }}
      return {{ status: 200, headers: {{}}, body: new Uint8Array(0) }};
    }},
  }}),
}};
ctx.self = ctx;
vm.runInNewContext({json.dumps(worker_src)}, ctx);

const send = msg => ctx.onmessage({{ data: msg }});
send({{ id: 1, op: "boot", buffers: {{ "python.zip": new ArrayBuffer(0) }}, wheel: "w.whl" }});
await new Promise(r => setTimeout(r, 25));

// 1) Background prefetch starts, gets preempted by /api/edit-text, and a second queued
//    prefetch sits behind it in lowQueue while /api/ocr also sits in lowQueue.
send({{ id: 2, op: "request", method: "POST", path: "/api/words?prefetch=1", headers: {{}}, bytes: new ArrayBuffer(0) }});
send({{ id: 3, op: "request", method: "POST", path: "/api/words?prefetch=1", headers: {{}}, bytes: new ArrayBuffer(0) }});
send({{ id: 4, op: "request", method: "POST", path: "/api/ocr", headers: {{}}, bytes: new ArrayBuffer(0) }});
await new Promise(r => setTimeout(r, 4));
send({{ id: 5, op: "request", method: "POST", path: "/api/edit-text", headers: {{}}, bytes: new ArrayBuffer(0) }});
await new Promise(r => setTimeout(r, 60));

const byId = id => posted.find(m => m.id === id);
const dec = m => m?.bytes ? JSON.parse(new TextDecoder().decode(new Uint8Array(m.bytes))) : null;

// 2) Document switch (/api/upload) still drops queued/in-flight prefetch with 409!
send({{ id: 6, op: "request", method: "POST", path: "/api/words?prefetch=1", headers: {{}}, bytes: new ArrayBuffer(0) }});
await new Promise(r => setTimeout(r, 4));
send({{ id: 7, op: "request", method: "POST", path: "/api/upload", headers: {{}}, bytes: new ArrayBuffer(0) }});
await new Promise(r => setTimeout(r, 40));

// --- Part B: scan.js pointermove prefetch superseded by apply never sets error status ---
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

const info = {{ doc_id: 1, version: 0, issued: false, scanned_pages: [1], sizes: [[400, 600]] }};
const errorStatuses = [];
let rejectPrefetch;
const ctrl = scan.createScan({{
  state: () => ({{ info, mode: 1 }}),
  transport: () => ({{}}),
  post: async (path, body) => {{
    if (path === "words?prefetch=1&hover=1") {{
      return await new Promise((_, rej) => {{ rejectPrefetch = rej; }});
    }}
    if (path === "words") {{
      return {{ words: [{{ rect: [40, 60, 120, 80], text: "Alpha", line: "text-0-0" }}] }};
    }}
    if (path === "edit-text") {{
      info.version = 1;
      return {{ ...info, edit_overflow: false }};
    }}
    return {{}};
  }},
  t: k => k,
  action: fn => fn(),
  commitEditor: async () => {{}},
  openField: () => {{}},
  changed: r => {{ Object.assign(info, r); }},
  status: (msg, isErr) => {{ if (isErr) errorStatuses.push(msg); }},
}});
const sheet = new FakeEl("div");
sheet.append(new FakeEl("img"));
ctrl.bindPage(sheet, 1);
// Pointermove starts the in-flight hover word request
sheet.listeners.pointermove[0]({{ target: sheet, clientX: 80, clientY: 70, buttons: 0 }});
// Click opens editor, user types and commits (bumping info.version to 1)
sheet.listeners.click[0]({{ detail: 2, target: sheet, clientX: 80, clientY: 70, stopPropagation() {{}} }});
await new Promise(r => setTimeout(r, 15));
const input = sheet.querySelector(".printed-entry");
input.value = "Omega";
await ctrl.commit();
// Now the old prefetch rejects with edit_stale AFTER commit succeeded!
rejectPrefetch(Object.assign(new Error("문서가 변경되었습니다."), {{ code: "edit_stale" }}));
await new Promise(r => setTimeout(r, 15));
ctrl.dispose();

process.stdout.write(JSON.stringify({{
  s2: byId(2)?.status, b2: dec(byId(2)),
  s3: byId(3)?.status, b3: dec(byId(3)),
  s4: byId(4)?.status,
  s5: byId(5)?.status,
  s6: byId(6)?.status,
  s7: byId(7)?.status,
  errorStatuses,
  finalVersion: info.version,
}}));
""")
    # Preempted and queued prefetches resolve cleanly with 200 {words: [], stale: true}
    assert out["s2"] == 200 and out["b2"] == {"words": [], "stale": True}
    assert out["s3"] == 200 and out["b3"] == {"words": [], "stale": True}
    # Background /api/ocr still completes cleanly (not dropped on edit!)
    assert out["s4"] == 200
    assert out["s5"] == 200
    # Document switch STILL drops prefetch with 409
    assert out["s6"] == 409 and out["s7"] == 200
    # scan.js apply succeeded and emitted ZERO error status messages
    assert out["finalVersion"] == 1
    assert out["errorStatuses"] == []


# ------------------------------------------------------------------ 2. MRC / masked JPX staging in session.py
def test_session_stages_masked_mrc_jpx_for_blank_and_printed_edits(tmp_path: Path, monkeypatch):
    """2-layer MRC JPX (opaque JPX background + masked JPX foreground with 1-bit stencil /Mask)
    must keep both original JPX codestreams byte-identical and achieve 0 exterior diff even under
    simulated cross-decoder (WASM vs native OpenJPEG) rounding differences, and keep shared pages untouched."""
    w_pt, h_pt = 320.0, 220.0
    bg_img = np.full((220, 320, 3), 242, np.uint8)
    bg_buf = io.BytesIO()
    Image.fromarray(bg_img).save(bg_buf, "JPEG2000", irreversible=True, quality_layers=[12])

    fg_img = np.full((440, 640, 3), 25, np.uint8)
    fg_buf = io.BytesIO()
    Image.fromarray(fg_img).save(fg_buf, "JPEG2000", irreversible=True, quality_layers=[12])

    # 1-bit stencil mask (0 = paint foreground ink, 255 = transparent background shows through).
    mask_pil = Image.new("L", (640, 440), 255)
    mdraw = ImageDraw.Draw(mask_pil)
    mdraw.text((60, 60), "HELLO", fill=0, font=_load_font(44))
    mask_arr = (np.asarray(mask_pil) >= 128).astype(np.uint8) * 255

    src = tmp_path / "mrc.pdf"
    with pymupdf.open() as doc:
        p1 = doc.new_page(width=w_pt, height=h_pt)
        bg_xref = p1.insert_image(p1.rect, stream=bg_buf.getvalue())
        fg_xref = p1.insert_image(p1.rect, stream=fg_buf.getvalue())
        mask_xref = overlay.new_stream_object(
            doc,
            "<< /Type/XObject /Subtype/Image /Width 640 /Height 440 /ImageMask true /BitsPerComponent 1 >>",
            np.packbits(mask_arr, axis=1).tobytes(),
            compress=True,
        )
        doc.xref_set_key(fg_xref, "Mask", f"{mask_xref} 0 R")
        # Share BOTH bg and fg JPX images onto page 2.
        p2 = doc.new_page(width=w_pt, height=h_pt)
        p2.insert_image(p2.rect, xref=bg_xref)
        p2.insert_image(p2.rect, xref=fg_xref)
        doc.save(src)

    # Simulate WASM vs native OpenJPEG ±1 rounding difference on exterior pixels of BOTH JPX images.
    orig_decode = overlay.decode_pixels

    def drifted_decode(doc, xref):
        arr = orig_decode(doc, xref)
        if doc.xref_get_key(xref, "Filter")[1] == "/JPXDecode":
            arr = arr.copy()
            arr[-10:, 20:80, 0] ^= 2
        return arr

    monkeypatch.setattr(overlay, "decode_pixels", drifted_decode)
    monkeypatch.setattr(overlay, "_has_openjpeg", lambda: False)

    # Apply type_scan (blank) on page 1 at (160, 110) — mirrors oth-ia-04 p1 blank!
    dst_blank = tmp_path / "mrc_blank.pdf"
    op_blank = sess_mod.TextEdit(
        page=1,
        rect=[160.0, 98.0, 161.0, 122.0],
        value="Test 42",
        kind="type_scan",
        scope="blank",
        sample_rect=[28.0, 28.0, 120.0, 56.0],
        blank_bounds=[158.0, 94.0, 290.0, 126.0],
    )
    sess_mod.apply(src, dst_blank, [op_blank])

    with pymupdf.open(src) as a, pymupdf.open(dst_blank) as b:
        assert dst_blank.read_bytes().startswith(src.read_bytes())
        # Original JPX codestreams stay byte-identical.
        assert a.xref_stream_raw(bg_xref) == b.xref_stream_raw(bg_xref)
        assert a.xref_stream_raw(fg_xref) == b.xref_stream_raw(fg_xref)
        # Page 2 (sharing both bg and fg JPX!) has 0 changed pixels.
        assert a[1].get_pixmap(matrix=pymupdf.Matrix(2, 2)).samples == b[1].get_pixmap(matrix=pymupdf.Matrix(2, 2)).samples
        # Page 1 has 0 changed pixels outside blank_bounds despite OpenJPEG drift!
        pa = np.frombuffer(a[0].get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False).samples, np.uint8).reshape(440, 640, 3)
        pb = np.frombuffer(b[0].get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False).samples, np.uint8).reshape(440, 640, 3)
        diff = np.any(pa != pb, axis=2)
        assert diff[188:254, 314:582].any(), "Expected visible ink inside blank_bounds"
        diff[186:256, 312:584] = False
        assert int(diff.sum()) == 0, f"Exterior spill on masked MRC JPX blank edit: {int(diff.sum())} px"
        assert b[0].search_for("Test 42")


# ------------------------------------------------------------------ 3. session.py printed-ink targeting + no_room fallback
def test_session_aligns_hidden_word_and_falls_back_on_tight_cell(tmp_path: Path):
    """When `edit_printed` receives an optical ink rect offset from a hidden PDF word box,
    `session.py` edits at the printed ink rect (keeping the hidden layer in sync via `layer_rect`)
    so misaligned hidden boxes never spill onto neighboring ink. Longer runs fit when
    tracking permits. A full retained word plus a second run must fit at real body size."""
    src = tmp_path / "tight_scan.pdf"
    canvas = Image.new("RGB", (640, 300), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    # Draw tall table-column vertical borders flanking "08589" so line shift cannot expand left or right!
    draw.line((64, 10, 64, 240), fill=(20, 20, 20), width=4)
    draw.line((164, 10, 164, 240), fill=(20, 20, 20), width=4)
    draw.text((74, 80), "08589", fill=(20, 20, 20), font=_load_font(28))
    buf = io.BytesIO()
    canvas.save(buf, format="PNG")

    with pymupdf.open() as doc:
        pg = doc.new_page(width=320, height=150)
        pg.insert_image(pg.rect, stream=buf.getvalue())
        pg.insert_text((37, 54), "08589", fontsize=14, render_mode=3)
        doc.save(src)
        w = pg.get_text("words")[0]
        pdf_rect = list(w[:4])
        layer_rect = [pdf_rect[0] + 2.0, (pdf_rect[1] + pdf_rect[3]) / 2 - 0.25, pdf_rect[2] - 2.0, (pdf_rect[1] + pdf_rect[3]) / 2 + 0.25]

    # Pass the actual optical ink rect of "08589" (offset from the Helvetica hidden PDF word box).
    arr_c = np.asarray(canvas)
    ys_08, xs_08 = np.nonzero(arr_c[:, 70:160].min(axis=2) < 245)
    ocr_rect = [
        float(70 + int(xs_08.min())) / 2.0,
        float(int(ys_08.min())) / 2.0,
        float(70 + int(xs_08.max()) + 1) / 2.0,
        float(int(ys_08.max()) + 1) / 2.0,
    ]

    # Six glyphs fit inside the original five-digit cell: the narrow ones leave
    # room for an intact five between the new digits. Preserve the original pixel checks.
    dst = tmp_path / "tight_out.pdf"
    op = sess_mod.TextEdit(1, ocr_rect, "115111", "edit_printed", layer_rect=layer_rect, scope="word")
    rep = sess_mod.apply(src, dst, [op])
    assert rep and rep[0].get("status") != "no_room"
    assert rep[0].get("size_scale") is not None and rep[0].get("overflow") is False
    assert dst.read_bytes().startswith(src.read_bytes())
    with pymupdf.open(src) as a, pymupdf.open(dst) as b:
        assert b.version_count == a.version_count+1
        assert b[0].search_for("115111")
        assert [w[4] for w in b[0].get_text("words")] == ["115111"]
        pa = np.frombuffer(a[0].get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False).samples, np.uint8).reshape(300, 640, 3)
        pb = np.frombuffer(b[0].get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False).samples, np.uint8).reshape(300, 640, 3)
        diff = np.any(pa != pb, axis=2)
        r2 = (pymupdf.Rect(ocr_rect) * pymupdf.Matrix(2, 2)).irect
        tile = np.s_[r2.y0-2:r2.y1+2, r2.x0-2:r2.x1+2]
        source = (pa[tile][..., 0] < 130).astype(np.uint8)
        output = (pb[tile][..., 0] < 130).astype(np.uint8)
        old_bodies = sorted(cv2.connectedComponentsWithStats(source)[2][1:], key=lambda box: box[0])
        new_bodies = sorted(cv2.connectedComponentsWithStats(output)[2][1:], key=lambda box: box[0])
        assert len(old_bodies) == 5 and len(new_bodies) == 6
        source_height = np.median([body[3] for body in old_bodies])
        assert all(abs(body[3]-source_height) <= .08*source_height for body in new_bodies)
        # The old and new spelling share the third glyph, a five.
        ox, oy, w, h, _ = old_bodies[2]
        nx, ny, nw, nh, _ = new_bodies[2]
        assert (w, h, oy) == (nw, nh, ny)
        np.testing.assert_array_equal(pa[tile][oy:oy+h, ox:ox+w], pb[tile][ny:ny+nh, nx:nx+nw])
        assert diff[r2.y0:r2.y1, r2.x0:r2.x1].any()
        diff[max(0, r2.y0 - 2):r2.y1 + 2, max(0, r2.x0 - 2):r2.x1 + 2] = False
        assert int(diff.sum()) == 0

    # M3 retains every separated printed digit. The former double-length case
    # exceeds this fixed cell even if every inter-letter gap were removed and
    # the four added donor digits took only the historical minimum width. This
    # lower bound excludes the added X entirely.
    columns = (arr_c[:, 70:160].min(axis=2) < 245).any(axis=0)
    spans = np.flatnonzero(np.diff(np.pad(columns.astype(int), 1))).reshape(-1, 2)
    widths = spans[:, 1]-spans[:, 0]
    assert len(widths) == len("08589")
    width_with_exterior_tolerance = spans[-1, 1]-spans[0, 0]+4
    assert widths.sum() + widths[1:].sum() * clone_edit.MIN_CONDENSE_X * clone_edit.MIN_SIZE_SCALE > width_with_exterior_tolerance
    original = src.read_bytes()
    with pytest.raises(sess_mod.NoRoom):
        sess_mod.apply(src, tmp_path / "retained_overflow.pdf", [
            sess_mod.TextEdit(1, ocr_rect, "X858908589", "edit_printed", layer_rect=layer_rect, scope="word"),
        ])
    assert src.read_bytes() == original
    assert not (tmp_path / "retained_overflow.pdf").exists()

    # Extreme 200-char string still raises NoRoom cleanly.
    with pytest.raises(sess_mod.NoRoom):
        sess_mod.apply(
            src,
            tmp_path / "impossible.pdf",
            [sess_mod.TextEdit(1, ocr_rect, "X" * 200, "edit_printed", layer_rect=layer_rect, scope="word")],
        )


def test_ruled_word_growth_moves_same_line_print_at_native_size(tmp_path):
    from pdf_patch import reflow
    from pdf_patch.geometry import placements
    from test_reflow import _make_scan_pdf

    src, boxes = _make_scan_pdf(
        tmp_path/"ruled.pdf", words_line=[("Data", 40), ("from", 78), ("labels", 118), ("about", 160)],
        extra_lines=[("Different line with", 93, 117), ("Short", 163, 82)], right_border_pt=200, top_border_pt=72,
        bot_border_pt=132, encoding="ccitt",
    )
    dst = tmp_path/"edited.pdf"
    with overlay.open_copy(src, dst) as doc:
        plan = reflow.plan_scan_line_shift(doc[0], boxes["about"], "Xboutabout", spelling="about")
        assert plan.ok and plan.scale_x == plan.font_scale == 1
        assert sum(c.dst_bbox_px[0] < c.bbox_px[0] for c in plan.clusters) >= 2
        reflow.apply_scan_line_shift(doc, plan)
        overlay.save_incremental(doc)
    assert dst.read_bytes().startswith(src.read_bytes())
    with pymupdf.open(src) as before, pymupdf.open(dst) as after:
        assert after.version_count == before.version_count+1
        placement, = placements(before[0])
        saved, = placements(after[0])
        old = overlay.decode_pixels(before, placement.xref)[:, :, 0]
        new = overlay.decode_pixels(after, saved.xref)[:, :, 0]
        assert [w[4] for w in after[0].get_text("words")] == [
            "Data", "from", "labels", "Xboutabout", "Different", "line", "with", "Short"]
        for c in plan.clusters:
            l, t, r, b = c.bbox_px
            dx = c.dst_bbox_px[0]-l
            np.testing.assert_array_equal(old[t:b, l:r], new[t:b, l+dx:r+dx])
        target = placement.pixel_rect_for(boxes["about"])
        tile = old[target.y0:target.y1, target.x0:target.x1]
        yy, xx = np.where(tile < 128)
        t, b = target.y0+yy.min(), target.y0+yy.max()+1
        l, r = target.x0+xx.min(), target.x0+xx.max()+1
        out = saved.pixel_rect_for(after[0].search_for("Xboutabout")[0])
        # The five-letter suffix and all its counters travel in a single rigid copy.
        matches = [x for x in range(out.x0, out.x1-(r-l)+2)
                   if np.array_equal(new[t:b, x:x+r-l], old[t:b, l:r])]
        assert len(matches) == 1
        np.testing.assert_array_equal(old[target.y1+3:], new[target.y1+3:])


def test_ruled_paragraph_indent_preserves_preceding_words(tmp_path):
    from pdf_patch import reflow
    from pdf_patch.geometry import placements
    from test_reflow import _make_scan_pdf

    src, boxes = _make_scan_pdf(
        tmp_path/"indent.pdf", words_line=[("Data", 40), ("from", 78), ("labels", 118), ("about", 160)],
        extra_lines=[("Text with the same margins", 25, 117), ("Text with the same margins", 25, 82)],
        right_border_pt=200, top_border_pt=72, bot_border_pt=132, encoding="ccitt",
    )
    with pymupdf.open(src) as doc:
        plan = reflow.plan_scan_line_shift(doc[0], boxes["about"], "Xboutabout", spelling="about")
        assert not plan.ok
        assert all(c.dst_bbox_px == c.bbox_px or c.bbox_px[0] >= plan.edit_box_px[2] for c in plan.clusters)
    dst = tmp_path/"add-suffix.pdf"
    with overlay.open_copy(src, dst) as doc:
        plan = reflow.plan_scan_line_shift(doc[0], boxes["about"], "abouts", spelling="about")
        assert plan.ok
        reflow.apply_scan_line_shift(doc, plan)
        overlay.save_incremental(doc)
    with pymupdf.open(src) as a, pymupdf.open(dst) as b:
        assert b[0].search_for("abouts")
        original, = placements(a[0])
        saved, = placements(b[0])
        predecessor = original.pixel_rect_for(boxes["labels"])
        old = overlay.decode_pixels(a, original.xref)[:, :predecessor.x1+1]
        new = overlay.decode_pixels(b, saved.xref)[:, :predecessor.x1+1]
        np.testing.assert_array_equal(new, old)


# ------------------------------------------------------------------ 4. OCR split & refinement regressions
def test_ocr_framed_split_hyphen_preserve_underline_trim_and_smudge_filter():
    """Verify FIXR10 ocr.py improvements on purely synthetic bitmaps:
    - Framed 'EX LIBRIS' splits into 'EX' + 'LIBRIS' without chopping 'S' onto the frame border.
    - Hyphenated '104-10059-10218' stays intact (never falsely split on hyphens).
    - Underlined boxed 'Secret' trims pure-paper vertical detector padding.
    - Detached below-line smudge next to 'RICHARD' is excluded.
    - Wide CTC step gap inside 'ACTTV' with small ink gap stays intact.
    - Capital overhang in 'Terms' stays intact.
    """
    font = _load_font(26)

    # 4a) Framed "EX  LIBRIS" (hollow border + tall pillars around unspaced "EXLIBRIS")
    img_ex = np.full((90, 260, 3), 235, np.uint8)
    pil = Image.fromarray(img_ex)
    dr = ImageDraw.Draw(pil)
    # Outer double-line bookplate frame
    dr.rectangle((14, 14, 240, 72), outline=(30, 30, 30), width=2)
    dr.rectangle((19, 19, 235, 67), outline=(30, 30, 30), width=1)
    dr.text((34, 28), "EX", fill=(20, 20, 20), font=font)
    dr.text((92, 28), "LIBRIS", fill=(20, 20, 20), font=font)
    arr_ex = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    quad_ex = [[16.0, 16.0], [238.0, 16.0], [238.0, 70.0], [16.0, 70.0]]
    # Simulate CTC char boxes aligned over EX and LIBRIS
    cboxes_ex = [
        ("E", 0.99, [[34, 28], [50, 28], [50, 56], [34, 56]]),
        ("X", 0.99, [[52, 28], [68, 28], [68, 56], [52, 56]]),
        ("L", 0.99, [[92, 28], [107, 28], [107, 56], [92, 56]]),
        ("I", 0.99, [[108, 28], [116, 28], [116, 56], [108, 56]]),
        ("B", 0.99, [[118, 28], [134, 28], [134, 56], [118, 56]]),
        ("R", 0.99, [[136, 28], [152, 28], [152, 56], [136, 56]]),
        ("I", 0.99, [[154, 28], [162, 28], [162, 56], [154, 56]]),
        ("S", 0.99, [[164, 28], [180, 28], [180, 56], [164, 56]]),
    ]
    ref_ex = ocr._refine_word_boxes_to_ink(arr_ex, quad_ex, [(30.0, 18.0, 232.0, 68.0, "EXLIBRIS")], char_items=cboxes_ex)
    assert [t[4] for t in ref_ex] == ["EX", "LIBRIS"], f"Expected EX + LIBRIS, got {ref_ex}"

    # 4b) Hyphenated identifier "104-10059-10218" must NOT split on hyphens
    pil_hy = Image.new("RGB", (320, 60), (255, 255, 255))
    ImageDraw.Draw(pil_hy).text((16, 14), "104-10059-10218", fill=(10, 10, 10), font=_load_font(22))
    arr_hy = cv2.cvtColor(np.asarray(pil_hy), cv2.COLOR_RGB2BGR)
    quad_hy = [[12.0, 10.0], [260.0, 10.0], [260.0, 46.0], [12.0, 46.0]]
    ref_hy = ocr._refine_word_boxes_to_ink(arr_hy, quad_hy, [(14.0, 12.0, 250.0, 44.0, "104-10059-10218")])
    assert [t[4] for t in ref_hy] == ["104-10059-10218"], f"Falsely split hyphenated id: {ref_hy}"

    # 4c) Underlined + right-bordered stamp "Top Secret" trims vertical white margins
    pil_us = Image.new("RGB", (300, 120), (255, 255, 255))
    dr_us = ImageDraw.Draw(pil_us)
    dr_us.text((24, 34), "Top", fill=(10, 10, 10), font=_load_font(34))
    dr_us.text((98, 34), "Secret", fill=(10, 10, 10), font=_load_font(34))
    # Underline touching letter bottoms AND joined to right vertical border (merges into one giant CC)
    dr_us.line((20, 65, 232, 65), fill=(10, 10, 10), width=3)
    dr_us.line((232, 30, 232, 110), fill=(10, 10, 10), width=3)
    arr_us = cv2.cvtColor(np.asarray(pil_us), cv2.COLOR_RGB2BGR)
    quad_us = [[18.0, 20.0], [234.0, 20.0], [234.0, 86.0], [18.0, 86.0]]
    ref_us = ocr._refine_word_boxes_to_ink(
        arr_us, quad_us, [(22.0, 22.0, 86.0, 82.0, "Top"), (96.0, 22.0, 212.0, 84.0, "Secret")]
    )
    sec_box = next(t for t in ref_us if t[4] == "Secret")
    assert sec_box[1] >= 30.0 and sec_box[3] <= 70.0, f"Expected tight vertical trim on Secret, got {sec_box}"

    # 4d) Detached below-line smudge next to "RICHARD" must be rejected
    pil_ri = Image.new("RGB", (300, 100), (255, 255, 255))
    dr_ri = ImageDraw.Draw(pil_ri)
    dr_ri.text((24, 24), "RICHARD", fill=(10, 10, 10), font=_load_font(26))
    # Detached below-line blotch with 0 vertical overlap with RICHARD (y=24..50)
    dr_ri.rectangle((148, 56, 162, 68), fill=(10, 10, 10))
    arr_ri = cv2.cvtColor(np.asarray(pil_ri), cv2.COLOR_RGB2BGR)
    quad_ri = [[20.0, 18.0], [220.0, 18.0], [220.0, 72.0], [20.0, 72.0]]
    ref_ri = ocr._refine_word_boxes_to_ink(arr_ri, quad_ri, [(24.0, 18.0, 145.0, 68.0, "RICHARD")])
    assert ref_ri[0][3] <= 55.0, f"Detached below-line blotch dragged RICHARD down: {ref_ri[0]}"

    # 4e) Horizontal CTC jitter inside "ACTTV" (wide CTC gap, small 4px ink gap) stays intact
    pil_ac = Image.new("RGB", (240, 70), (255, 255, 255))
    ImageDraw.Draw(pil_ac).text((30, 18), "ACTTV", fill=(10, 10, 10), font=_load_font(26))
    arr_ac = cv2.cvtColor(np.asarray(pil_ac), cv2.COLOR_RGB2BGR)
    quad_ac = [[20.0, 12.0], [180.0, 12.0], [180.0, 56.0], [20.0, 56.0]]
    # Simulate CTC spike jitter putting an exaggerated 20 px gap between T and T
    jitter_chars = [
        ("A", 0.99, [[30, 16], [44, 16], [44, 52], [30, 52]]),
        ("C", 0.99, [[48, 16], [62, 16], [62, 52], [48, 52]]),
        ("T", 0.99, [[66, 16], [80, 16], [80, 52], [66, 52]]),
        ("T", 0.99, [[100, 16], [114, 16], [114, 52], [100, 52]]),
        ("V", 0.99, [[116, 16], [130, 16], [130, 52], [116, 52]]),
    ]
    split_ac = ocr._split_line_words(quad_ac, "ACTTV", jitter_chars, img_bgr=arr_ac)
    assert [t[4] for t in split_ac] == ["ACTTV"], f"CTC jitter falsely split ACTTV: {split_ac}"

    # 4f) Capital overhang "Terms" stays intact
    pil_tm = Image.new("RGB", (200, 70), (255, 255, 255))
    ImageDraw.Draw(pil_tm).text((20, 16), "Terms", fill=(10, 10, 10), font=_load_font(28))
    arr_tm = cv2.cvtColor(np.asarray(pil_tm), cv2.COLOR_RGB2BGR)
    quad_tm = [[16.0, 12.0], [140.0, 12.0], [140.0, 54.0], [16.0, 54.0]]
    ref_tm = ocr._refine_word_boxes_to_ink(arr_tm, quad_tm, [(18.0, 14.0, 120.0, 52.0, "Terms")])
    assert [t[4] for t in ref_tm] == ["Terms"], f"Capital overhang split Terms: {ref_tm}"


# ------------------------------------------------------------------ 5. scan.js hit-test, vertical clamp, ink verification
def test_scan_js_fixr10_vertical_clamp_hit_tiers_and_narrow_gap():
    """Verify scan.js FIXR10 improvements:
    - Vertical multi-syllable word expands past single syllable ink blob (not clamped!).
    - hit(p) prefers Tier 0 text-* over overlapping non-subdivision ocr-*, and ocr-* over ink-*.
    - Oversized ocr-* (layer_rect=null) triggers needsInkVerification -> blank when click has no ink.
    - Narrow intra-line gap between two ink-* runs resolves as printed text when wide probe finds ink."""
    scan_uri = (ROOT / "src/pdf_patch/ui_static/scan.js").resolve().as_uri()
    out = _run_node_module(f"""
import * as scan from {json.dumps(scan_uri)};

// 1) Vertical 5-syllable Korean column expanding from single 8.6x8.6 syllable blob is NOT clamped!
const vertCol = scan.pickRecognizedWord(
  [{{ text: "뽕그더미를", rect: [356.54, 595.84, 365.18, 640.48] }}],
  [360.9, 618.12],
  [356.2, 614.53, 364.8, 623.13],
  {{ size: [497.28, 708.48] }},
);

// 2) Bloated horizontal fallback over a tiny blob IS still clamped!
const bloated = scan.pickRecognizedWord(
  [{{ text: "AB", rect: [100, 100, 260, 160] }}],
  [120, 110],
  [115, 105, 125, 115],
  {{ size: [400, 600] }},
);

// DOM shim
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
  getBoundingClientRect() {{ return {{ left: 0, top: 0, width: 500, height: 700 }}; }}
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

// 3) 3-tier hit(p): text-* (".,") beats smaller overlapping non-subdivision ocr-* ("것입니다.그러나")
const ctrlTier = scan.createScan({{
  state: () => ({{ info: {{ doc_id: 1, version: 0, issued: false, scanned_pages: [1], sizes: [[500, 700]] }}, mode: 1 }}),
  transport: () => null,
  post: async (path) => {{
    if (path.startsWith("words")) {{
      return {{
        words: [
          {{ rect: [53.23, 148.48, 93.37, 217.28], text: ".,", line: "text-2-2", layer_rect: [64, 176, 67, 177] }},
          {{ rect: [29.52, 176.4, 121.32, 188.64], text: "것입니다.그러나", line: "ocr-7-0", layer_rect: [64, 176, 67, 177] }},
        ],
      }};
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
const sheetT = new FakeEl("div");
ctrlTier.bindPage(sheetT, 1);
sheetT.listeners.click[0]({{ detail: 2, target: sheetT, clientX: 73.3, clientY: 182.9, stopPropagation() {{}} }});
await new Promise(r => setTimeout(r, 15));
const tierValue = sheetT.querySelector(".printed-entry")?.value;
ctrlTier.dispose();

// 4) Giant ocr-* box (layer_rect=null) over blank paper verifies ink -> routes to blank!
let hitCheckedGiant = false;
const ctrlGiant = scan.createScan({{
  state: () => ({{ info: {{ doc_id: 2, version: 0, issued: false, scanned_pages: [1], sizes: [[500, 700]] }}, mode: 1 }}),
  transport: () => null,
  post: async (path) => {{
    if (path.startsWith("words")) {{
      return {{ words: [{{ rect: [69.12, 107.28, 426.6, 297.72], text: "FAIPBAKS", line: "ocr-3-0", layer_rect: null }}] }};
    }}
    if (path === "hit") {{ hitCheckedGiant = true; return {{ ink: false }}; }}
    return {{}};
  }},
  t: k => k,
  action: fn => fn(),
  commitEditor: async () => {{}},
  openField: () => {{}},
  changed: () => {{}},
  status: () => {{}},
}});
const sheetG = new FakeEl("div");
ctrlGiant.bindPage(sheetG, 1);
sheetG.listeners.click[0]({{ detail: 2, target: sheetG, clientX: 89, clientY: 116.3, stopPropagation() {{}} }});
await new Promise(r => setTimeout(r, 15));
const giantLabel = sheetG.querySelector(".printed-entry")?.attrs["aria-label"];
ctrlGiant.dispose();

// 5) Narrow intra-line gap between two ink-* runs (e.g. "16") resolves as printed text!
const hitProbes = [];
const ctrlGap = scan.createScan({{
  state: () => ({{ info: {{ doc_id: 3, version: 0, issued: false, scanned_pages: [1], sizes: [[500, 700]] }}, mode: 1 }}),
  transport: () => null,
  post: async (path, body) => {{
    if (path === "hit") {{
      hitProbes.push(body.rect);
      // Narrow r=2 probe misses, wider r=6 probe finds ink!
      const w = body.rect[2] - body.rect[0];
      return {{ ink: w > 6 }};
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
const resGap = await ctrlGap.resolveTarget({{
  page: 1,
  at: [115.92, 43.74],
  end: null,
  whole: false,
  words: [
    {{ rect: [63.13, 38.46, 113.2, 49.87], text: null, line: "ink-1" }},
    {{ rect: [116.87, 38.2, 133.47, 48.47], text: null, line: "ink-1" }},
  ],
  size: [500, 700],
  scan: true,
  first: null,
  selected: [],
  scope: "word",
}});
// Wide open paper (no narrow flanking gap) still resolves as blank!
const resBlank = await ctrlGap.resolveTarget({{
  page: 1,
  at: [250, 200],
  end: null,
  whole: false,
  words: [
    {{ rect: [40, 194, 90, 206], text: null, line: "ink-2" }},
    {{ rect: [360, 194, 410, 206], text: null, line: "ink-2" }},
  ],
  size: [500, 700],
  scan: true,
  first: null,
  selected: [],
  scope: "word",
}});
ctrlGap.dispose();

process.stdout.write(JSON.stringify({{
  vertRect: vertCol.rect,
  bloatedRect: bloated.rect,
  tierValue,
  hitCheckedGiant,
  giantLabel,
  gapScope: resGap.scope,
  gapText: resGap.selected[0]?.text,
  blankScope: resBlank.scope,
  probeCount: hitProbes.length,
}}));
""")
    assert out["vertRect"] == [356.54, 595.84, 365.18, 640.48], f"Vertical column was wrongly clamped: {out['vertRect']}"
    assert out["bloatedRect"][3] - out["bloatedRect"][1] <= 13.0
    assert out["tierValue"] == ".,"
    assert out["hitCheckedGiant"] is True and out["giantLabel"] == "ui.blankText"
    assert out["gapScope"] == "word" and out["gapText"] is None
    assert out["blankScope"] == "blank"
    assert out["probeCount"] == 3  # r=2 miss + r=6 hit for gap, r=2 miss for open blank
