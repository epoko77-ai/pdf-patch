# pdf-patch browser edition

The browser runs the desktop editor and its Korean and English UI in one tab. Open a PDF or choose either bundled sample. The browser handles filling, seal placement, issuing policies, verifying submissions and downloading the result. Closing the tab ends the in-memory session. The desktop keychain and save-beside-original commands are hidden. The only localStorage preferences are language, theme and automatic label recognition.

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

On the first visit the service worker downloads the fixed release inventory. The progress bar shows cumulative decoded megabytes. “오프라인 사용 준비 완료” appears after the matching release has been cached and the editor has started. Later visits can reload with the network disconnected. When service-worker installation or storage fails, the UI reports that the current tab is ready and offline caching is unavailable.

The initial inventory includes 34.63 MB for the ORT WASM binary and Korean detection and recognition models. Their bytes stay in Cache Storage until a label or a verification check actually asks for OCR. At that point the worker reads the assets locally, displays model-loading progress and creates the single-threaded ORT sessions. In a tab without service-worker storage, the boot loader keeps these bytes in memory for the same lazy initialization.

The badge links to these checks.

1. Open the browser's developer tools and select **Network**. Load the page and wait for the ready indicator. The boot requests are same-origin GETs for application assets.
2. Clear the list. Open a local document, fill fields, place a seal and download. Try a scanned sample to exercise OCR. Editing should add zero HTTP requests. Image previews and downloads use local blob URLs.
3. After the offline-ready indicator appears, select **Offline**, reload and open the scanned sample. Under **Application → Cache Storage** the cache contains only release assets. Private PDFs, filenames, recipes, seal photos and verification reports never become cache entries.

The shared JavaScript transport sends API calls and image requests by worker message. Pyodide dispatches them into `ui.make_handler` with in-memory request and response streams. Uploads and incremental outputs live in the worker's MEMFS. Browser label and verification requests bind ORT observations to the exact document bytes, page and DPI. Verification that asks for OCR is evaluated with the resulting observations before a verdict is returned.

## Content Security Policy

The document starts with this meta policy.

```text
default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; worker-src 'self' blob:;
connect-src 'self'; style-src 'self'; img-src blob: data:; form-action 'none'; base-uri 'none'
```

Boot starts a dedicated worker from the same-origin, versioned `worker.js`. All script modules, including ORT's loader, are available before editing. Pyodide's boot fetch implementation serves an exact map of prefetched binaries. On readiness the worker replaces and locks `fetch`, `XMLHttpRequest` and `importScripts`; the document adds a second policy with `connect-src 'none'`. The service worker serves only allowlisted GETs. Its cache keys are fixed at build time.

**Residual risk on Pages.** GitHub Pages cannot supply an independent CSP response header for the dedicated worker. The document's second meta policy applies to the document. The worker's JavaScript guards protect the application path and depend on the integrity of the executing code. Compromised same-origin scripts, a previously installed malicious service worker, or code with a native network reference captured before lockdown can defeat these protections. Browser-managed service-worker update checks also operate separately from editor requests.

## Verification

The Node VM runs the staged page bootstrap, shared UI module, service worker, Pyodide, MuPDF and ORT. Its DOM and Cache Storage fixtures exercise the UI handlers and cache routes in memory. The checks cover a native sample with three filled fields and a seal, the original byte prefix and MuPDF revision count, PASS and FAIL verdict elements and highlighted failure regions, scanner labels, scanned submission verification, and post-boot network restrictions. Add `--temporary` to the Node command to exercise the in-memory fallback.

On macOS arm64 with Node 25.9.0, the 26-file site measured 90,675,504 bytes (67,798,895 bytes summed across per-file gzip level 9 estimates). The final cached VM run reached the initialized UI in 2.78 seconds. The native sample grew from 17,705 to 29,740 bytes in one revision with all three entries and the seal. The scan produced seven field labels and passed verification. The page and worker made zero post-boot network fetches. Chromium's Mach registration was denied in the sandbox and the installed WebKit binary aborted at startup. Browser navigation, real CSP enforcement and network transfer time remain unmeasured for this build.

Run the real-engine check on a machine with Playwright and installed browser binaries.

```sh
node tools/wasm_browser.mjs out/pages
```

This check serves the site on loopback under a project subpath, exercises the actual controls and download, then reloads offline and recognizes the scanned sample. Set `PLAYWRIGHT_MODULE`, `CHROMIUM_EXECUTABLE` or `WEBKIT_EXECUTABLE` to use existing local installations. The original Pyodide and OCR comparisons are in [WASM-2.md](WASM-2.md).
