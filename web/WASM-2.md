# WASM-2 browser spike

This records the original prototype. For the current shared UI, same-origin worker, offline build and checks, see the [browser edition](README.md).

**Path A passed the PDF and Korean OCR comparisons in Node. Browser acceptance is still open.** On the two bundled mandate forms, Pyodide reproduced all 20 field rectangles exactly. Both filled pages matched their native reference pixel for pixel at 144 dpi. Both policy checks passed once the scan verifier had OCR from the rendered submission. Neither Playwright browser reached navigation in this sandbox.

## PDF results

One run per runtime on macOS arm64. Node 25.9.0 used Pyodide 0.29.3, Python 3.13, the official PyMuPDF 1.27.2.3 wheel and MuPDF 1.27.2. The native virtual environment used Python 3.12, PyMuPDF 2.2 and MuPDF 1.28.6. Both resolved the visible entry to the bundled NanumMyeongjo-Regular.ttf through `PDF_PATCH_FONT_DIRS`. The raster writer also used the core's subset of MuPDF's built-in Korean font for the hidden text.

| Check | mandate.pdf | mandate-scan.pdf |
|---|---:|---:|
| Detected fields in each runtime, OCR off | 10 | 10 |
| Matching IDs / maximum rectangle delta | 10/10 / 0.00 pt | 10/10 / 0.00 pt |
| Fill route for 김하늘 in p1-f01 | Vector | Raster + searchable text |
| Differing RGB pixels, each runtime rendering its own fill | 0 / 2,005,644 | 0 / 2,005,644 |
| Differing RGB pixels, native rendering both fills | 0 / 2,005,644 | 0 / 2,005,644 |
| Native verification / WASM verification with applicable OCR | PASS / PASS | PASS / PASS |
| Sample seal placement route | Image | Raster |

The probe issued a one-field policy, filled its first name field, verified the submitted PDF against the issuer policy, then placed the extracted 견본 seal in a separate revision at (412, 680, 450, 718) pt. Each policy, fill and stamp output grew and retained every input byte as an exact prefix. All 12 comparisons passed across the two runtimes. The policy verdict covers the filled submission before the separate seal. WASM appended 1,891 / 4,682 / 7,969 bytes on the vector form and 1,890 / 315,301 / 318,222 on the scan in this run.

### Time and memory

Local disk, one process per runtime, samples processed in table order. Times below are milliseconds. First render is a 144 dpi RGB pixmap after Python imports.

| Operation | Vector native | Vector WASM | Scan native | Scan WASM |
|---|---:|---:|---:|---:|
| First render of page | 2.8 | 15.5 | 18.0 | 35.4 |
| Survey | 1.6 | 9.5 | 82.8 | 130.6 |
| Detect fields | 32.7 | 246.6 | 132.9 | 576.2 |
| Create and embed policy | 2.2 | 6.6 | 1.9 | 2.7 |
| Fill and save incrementally | 250.3 | 802.5 | 884.4 | 1,985.6 |
| Verify | 66.5 | 162.4 | 789.6 incl. RapidOCR | 2,121.9 incl. ORT OCR¹ |
| Extract and place seal | 38.4 | 499.0 | 436.6 | 1,247.5 |

¹ With initialized ORT sessions, 1,459.3 ms for fresh OCR on the submitted scan plus 662.6 ms for verification. Before installing the bridge, the same verifier took 631.3 ms and returned `value_not_visually_confirmable`. Its hidden-text agreement check stayed active in the passing run.

| Node component | Load or initialization (ms) |
|---|---:|
| Pyodide core and standard library | 568 |
| NumPy | 118 |
| OpenCV | 171 |
| fontTools | 24 |
| Pillow | 31 |
| micropip | 4 |
| Official PyMuPDF wheel | 222 |
| Python probe and core imports | 866 |
| ORT detector session, including WASM startup | 104 |
| ORT recognizer session | 38 |

Native process peak RSS through the PDF probes was 963,330,048 bytes. Node reached 1,468,137,472 bytes through the PDF probes and 1,869,545,472 bytes including both OCR passes. Pyodide linear memory had grown to 667,090,944 bytes at the end of the PDF probes. RSS includes the host runtime and engine allocations. These measurements cover one-page documents on a desktop.

## OCR

ORT Web 1.22.0 ran both bundled ONNX models with the WASM execution provider and one thread. The bridge rendered at the core's 200 dpi / 2,400 px limit, trimmed margins using `ocr._page_image`, resized the detector input to a 1,408 px maximum with 32 px strides, and perspective-cropped recognition inputs from the higher-resolution image. The recognizer ran batches of up to six at 48 px high. CTC decoding used the ONNX `character` metadata plus blank and space, 11,947 classes total.

**All 33 words matched native RapidOCR 3.10.0 in reading order**, including both occurrences of 성명, 생년월일 and 주소. The original scan took 1.806 s in WASM after session initialization. Native `ocr.page_words` took 0.313 s including its session creation. The filled scan was independently recognized before verification. The bridge derives the DB box expansion analytically and uses the core's proportional word splitting. Native RapidOCR uses integer polygon offsets and per-character boxes. Exact OCR geometry and recognition on other layouts remain unmeasured.

## Browser prototype and transfer budget

The static editor accepts a dropped or selected PDF, overlays editable fields on a rendered page, recognizes labels on image-only pages, and downloads an incremental PDF. A single dedicated worker owns Pyodide, ORT and the document in MEMFS. All binary inputs are prefetched from the same origin. The document checks their digests and adds `connect-src 'none'` before creating a blob worker from the prefetched worker script. This lets the worker inherit the tightened policy on static hosts. JS modules load from the same origin during worker initialization. After readiness the worker rejects fetches. The document starts with `default-src 'none'`, `script-src 'self' 'wasm-unsafe-eval'` and `connect-src 'self'`.

| Cold boot asset inventory, 23 files | Bytes |
|---|---:|
| Uncompressed response bodies | 84,515,988 |
| Per-file gzip estimate, level 9 | 61,749,402 |
| Per-file Brotli estimate, quality 6 | 60,621,500 |

The inventory assumes one GET per staged file and excludes headers and user documents. Actual transferred bytes, browser time-to-interactive and end-to-end browser request counts are **unmeasured**.

| Playwright 1.60 engine | Result before navigation |
|---|---|
| Chromium headless shell 1223 | macOS denied Mach rendezvous registration, error 1100. |
| WebKit | The expected build 2287 was absent. The installed build 2311 aborted with SIGABRT in AppKit application registration. |

The harness uses disk fulfilment at the browser-context level to cover page and worker traffic, with no HTTP listener. It exercises drag-and-drop, field entry and download on both forms and checks the downloaded files with native PyMuPDF. It returns a failing exit code if an engine cannot launch or any traffic assertion fails.

A separate Node VM executed the staged browser worker with string code generation disabled, scripts restricted to the test origin and WASM enabled. It booted in 2.415 s after the buffers were supplied. It found ten fields on each form and exported files of 21,990 and 627,818 bytes. Native PyMuPDF confirmed the Korean value, a visible render change, and the original byte prefix for both. The VM registered zero post-boot fetch calls or new script loads. DOM interaction, CSP enforcement by browser engines and browser downloads still require a successful Playwright run.

## Core integration

The PDF operations worked with the existing OpenCV calls, bundled fonts and MEMFS temporary files. The browser worker calls the core directly. The desktop HTTP UI and its process pool are outside this execution path.

The integration limitation is the synchronous OCR backend. `fields.detect_fields` imports `ocr.page_words`, while `verify.verify` explicitly checks for the native Python OCR packages. For this spike, `observations.py` temporarily supplies the actual ORT words during one serialized call and checks the complete PDF bytes, page number and DPI before returning them. To make the integration explicit in the core, the following proposed changes preserve the desktop defaults. The caller would supply the same document-bound observation provider. These diffs were not applied.

```diff
--- fields.py
+++ fields.py
@@
-def detect_fields(doc: pymupdf.Document, pno: int, *, ocr: bool = False) -> list[Field]:
+def detect_fields(doc: pymupdf.Document, pno: int, *, ocr: bool = False,
+                  ocr_words: list[tuple] | None = None) -> list[Field]:
@@
-    if ocr and scan_layout and not words:
+    if ocr and scan_layout and not words and ocr_words is not None:
+        words = [w for w in ocr_words if w[4].strip()]
+        recognized = bool(words)
+    elif ocr and scan_layout and not words:
--- verify.py
+++ verify.py
@@ def verify(
     policy_base: str | None = None,
+    ocr_backend=ocr_mod,
@@
-                        if not ocr_mod.available():
+                        if not ocr_backend.available():
@@
-                                page_ocr_words_cache[pf.page] = ocr_mod.page_words(fp, dpi=200)
+                                page_ocr_words_cache[pf.page] = ocr_backend.page_words(fp, dpi=200)
```

## Reproduce offline

Run from the repository root with the supplied wheels and models present. The build writes a self-contained static site to the chosen scratch directory.

```sh
workdir=$(mktemp -d)
.venv/bin/python -BI tools/wasm_probe.py "$workdir/native"
node --disallow-code-generation-from-strings tools/wasm_node.mjs "$workdir/wasm"
.venv/bin/python -BI tools/wasm_probe.py compare "$workdir/native" "$workdir/wasm"
.venv/bin/python -BI tools/wasm_build.py "$workdir/site"
node --experimental-vm-modules tools/wasm_worker.mjs "$workdir/site"
node tools/wasm_browser.mjs "$workdir/site"
```

The last command uses locally installed Playwright. On this host, set `PLAYWRIGHT_MODULE=/opt/homebrew/lib/python3.14/site-packages/playwright/driver/package` and `WEBKIT_EXECUTABLE="$HOME/Library/Caches/ms-playwright/webkit-2311/pw_run.sh"` for the installed fallback. The native and Node probes each save `metrics.json`, the three revisions and the reference renders in their respective scratch directories.

## Browser check by the coordinator (Chrome, macOS, 2026-11-29)

Served `tools/wasm_build.py` output on 127.0.0.1 and drove it in Chrome:
- Boot: 23 same-origin assets, no other origin in `performance.getEntriesByType('resource')`.
- After boot a second CSP meta adds `connect-src 'none'`; a page `fetch()` of a same-origin file then fails as intended.
- Sample scan (`mandate-scan.pdf`) opened, fields overlaid, 성명 typed, "작성본 다운로드" produced a 627,791-byte PDF whose first
  312,913 bytes have the original file's SHA-256 (incremental save preserved the original).
- Upload → fill → download made no network request at all (server log silent; tab network log shows only the `blob:` download).
- Not yet covered: worker-level CSP on GitHub Pages (no response headers there; blob workers inherit the creating document's policy at
  creation time), first load over a real network (~61 MB compressed), memory on multi-page scans (Node peak 1.87 GB with OCR).
