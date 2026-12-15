# pdf-patch browser edition

The browser runs the desktop editor and its Korean and English UI in one tab. Open a PDF or try the scanned sample. Click printed text to correct it or an applicant field to fill it. The browser handles filling, seal placement, issuing policies, verifying submissions and downloading the result. Closing the tab ends the in-memory session. The desktop keychain and save-beside-original commands are hidden. The browser remembers language, theme, automatic label recognition and whether the editing hint has appeared.

## Build and run

Run these commands from the repository root with the spike artifacts in `out/wasm-dl`.

```sh
.venv/bin/python -BI tools/wasm_build.py out/pages
node --experimental-vm-modules tools/wasm_worker.mjs out/pages
.venv/bin/python -I -m http.server 8000 --bind 127.0.0.1 --directory out/pages
```

Open `http://127.0.0.1:8000/`. Hosting on HTTPS or loopback enables service workers. The static site also works under a project subdirectory such as `/pdf-patch/`. Serve the generated directory, which contains the shared UI and the runtime assets.

The builder checks the 12 input hashes in [MANIFEST.txt](MANIFEST.txt) on every build. It reads the runtime files directly from the verified Pyodide release archive. It bundles the Python application, open-font licenses and the two public sample PDFs inside `python.zip`. It expands bundled XZ fonts to plain TTFs on the build host because the pinned Pyodide distribution omits the optional `lzma` package. The worker uses the same font resolver as the desktop.

The GitHub Actions workflow runs only on manual dispatch. It uses `--download` to obtain missing files from version-pinned URLs, verifies the hashes, runs the Node VM checks and uploads a Pages artifact. Selecting the **deploy** input on that dispatch also runs the deployment job. The default is build and artifact upload. [Pages workflow](../.github/workflows/pages.yml)

## Offline use and privacy

The start screen offers one PDF drop zone, a scanned sample and a privacy note. Both languages are present in the HTML. A small head script selects the saved or browser language and catches clicks and file drops while the shared UI is arriving. The editor toolbar includes the seal, undo, redo and download commands. The advanced menu opens form design, receipt verification, machine-readable review, batch filling and settings. It also contains the field-list toggle and offline controls.

The first document action starts the editor. The progress bar counts decoded bytes as they arrive, estimates remaining transfer time, then shows runtime startup stages and analyzed pages with a time estimate. The file or sample opens automatically. A separate asset worker accepts only two release groups, editor and OCR. A native PDF can be opened, filled, verified and downloaded with zero further HTTP requests. The first page that needs OCR triggers a one-time download of two Korean OCR models, the ORT runtime and its JavaScript. The worker initializes the models on demand.

The service worker checks the network first for the index and release manifest. An offline visit uses the verified shell from the last successful installation. New releases activate as soon as the shell is cached and claim open clients. Open editor pages running an older release reload automatically, including active editing sessions. Reloading ends the in-memory session. Pages already displaying the new release keep their current session. The asset worker checks sizes and SHA-256 before caching each file under its versioned build URL. **Download for offline use** (오프라인용 파일 받기) completes the release explicitly. Using OCR also completes the download. **오프라인 사용 준비 완료** appears only after the service worker has checked every release key. A completed release can reopen and recognize scans offline. Browsers without persistent storage can open native files and load OCR on demand for the current tab.

To inspect a cold visit in DevTools, open **Network**, open a native PDF and wait for the fields to appear. Clear the list, fill a field and download. Opening a scanned PDF with automatic recognition enabled then fetches the six fixed OCR assets. After the offline-ready indicator appears, select **Offline**, reload and open the scan again. **Application → Cache Storage** contains only the release inventory. User PDFs, filenames, recipes and photos stay outside the cache.

The shared JavaScript transport sends API calls and image requests by worker message. Pyodide dispatches them into `ui.make_handler` with in-memory request and response streams. Uploads and incremental outputs live in the worker's MEMFS. Browser label and verification requests bind ORT observations to the exact document bytes, page and DPI. Verification that asks for OCR is evaluated with the resulting observations before a verdict is returned.

## Content Security Policy

The document starts with this meta policy.

```text
default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; worker-src 'self' blob:;
connect-src 'self'; style-src 'self'; img-src blob: data:; form-action 'none'; base-uri 'none'
```

Boot starts a dedicated PDF worker from the same-origin, versioned `worker.js`. Pyodide reads an exact map of verified binaries. Before a document enters that worker it locks `fetch`, `XMLHttpRequest`, `importScripts` and its other network entry points. The document adds a second policy with `connect-src 'none'`. OCR initialization asks the asset worker for its fixed group over a message channel. Its three JavaScript module URLs are fixed in code and resolve from the prepared cache when storage is available. The asset worker receives no document bytes or user-supplied URLs.

**One exception: a recognised free font.** When an edit needs a character the PDF does not contain, the editor recognises the original face by glyph shape. If that face is one of the free (OFL) catalog faces and is not already bundled, the PDF worker posts only its catalog file name (`<Family>-<weight>.ttf`, checked against a fixed pattern) to the page. A fresh asset worker then fetches `fonts/<name>` from this site, checks its size and SHA-256 against the release manifest, and keeps it in a font cache shared across releases. The request reveals which free face was needed; no document bytes, text or coordinates leave the device. Commercial faces are never fetched: the editor names them and offers a font upload.

**Residual risk on Pages.** GitHub Pages cannot supply an independent CSP response header for the dedicated worker. The document's second meta policy applies to the document. The worker's JavaScript guards protect the application path and depend on the integrity of the executing code. Compromised same-origin scripts, a previously installed malicious service worker, or code with a native network reference captured before lockdown can defeat these protections. Browser-managed service-worker update checks also operate separately from editor requests.

## Verification

The Node VM runs the staged shell, shared UI, service worker, asset loader, Pyodide, MuPDF and ORT using a disk-backed upstream and simulated DOM. The default run drops a PDF before hydration, checks the cold editor transfer, fills three fields, applies a seal, downloads one incremental revision and exercises both PASS and highlighted FAIL receipts. It checks that native editing and stale scan requests cause zero upstream reads. A valid scan then fetches exactly six OCR assets, recognizes seven field labels and passes verification.

Add `--offline` for a fresh page disconnected before editor boot. The fixture first interrupts an OCR download with a corrupt response, checks the partial release cannot claim readiness, then completes the verified cache. Add `--temporary` to test a cold tab without a service worker. Each mode runs the same PDF and network-lock assertions.

### First-visit measurements

Build `bc820b25a02fe668a7d7d6ee` used the pinned local artifacts on macOS arm64 with Node 25.9.0. The HTML, both stylesheets and the head script total **83,244 bytes** for first paint, including the sample cover. The following counts use decoded file sizes. The cold VM fixture also checks the sum of the actual upstream reads through editor readiness.

| Stage | Bytes |
| --- | ---: |
| Complete static shell, including installation metadata | 178,475 |
| Cumulative through editor readiness | 55,876,680 |
| Additional OCR download | 34,701,111 |
| Complete release | 90,577,791 |

Cold VM boot took **2.54 s** from opening the page with a queued file to the editor-ready mark. A fully cached, disconnected boot took **2.32 s**. The 17,705-byte native sample downloaded as 29,740 bytes with its original prefix and exactly one appended revision.

| Cold connection | Editor transfer | Transfer plus VM boot | Full release transfer |
| --- | ---: | ---: | ---: |
| 20 Mbps | 22.4 s | 24.9 s | 36.2 s |
| 50 Mbps | 8.9 s | 11.5 s | 14.5 s |
| 100 Mbps | 4.5 s | 7.0 s | 7.2 s |

Estimates count one copy of each release file and exclude latency and HTTP compression. Gzipping each file independently at level 9 gives 48,479,474 bytes through editor readiness and 67,697,488 bytes in total. Actual Pages encoding, browser paint time and device startup time were unmeasured for this build. The Chromium sandbox denied Mach registration and the installed WebKit process aborted at launch.

Run the real-engine check on a machine with Playwright and installed browser binaries.

```sh
node tools/wasm_browser.mjs out/pages
```

This check serves the site on loopback under a project subpath, exercises the actual controls and download, then reloads offline and recognizes the scanned sample. Set `PLAYWRIGHT_MODULE`, `CHROMIUM_EXECUTABLE` or `WEBKIT_EXECUTABLE` to use existing local installations. The original Pyodide and OCR comparisons are in [WASM-2.md](WASM-2.md).
