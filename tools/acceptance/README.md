# Owner acceptance run

From the repository root, with the project installed in `.venv`, install the Node driver once. Playwright 1.65.0 uses Chromium build 1254 and FFmpeg build 1013. The coordinator's cache contains both.

```sh
npm install --prefix tools/acceptance playwright@1.65.0
```

Place the owner's PDFs 1–4 in the fixture directory. Generate PDFs 5–8 there with the bundled Nanum fonts. If PDF 4 is absent, the generator creates a plain document with the owner's text and layout. Existing fixture directories containing PDFs 1–7 can use the bundled copy of PDF 8 directly. The generator writes the same bytes on repeated runs with the same dependency versions.

```sh
.venv/bin/python -BI tools/acceptance/fixtures/make.py out/acceptance
node tools/acceptance/run.mjs --fixtures out/acceptance
node tools/acceptance/run.mjs --fixtures out/acceptance --web http://127.0.0.1:8000/
```

The default run covers all fifteen desktop items. With `--web`, it repeats the same journeys against the browser edition already served at that URL. Each desktop item starts a fresh local UI server. Each item on either edition gets a fresh browser context and its own WebM recording. A preinstalled copy of Playwright can be selected with `PLAYWRIGHT_MODULE=/absolute/path/to/playwright`.

To run items 12–14 from a clean checkout on both editions, generate their inputs in a temporary directory and supply the URL of the locally served browser edition. Items 9–11 can use the same directory.

```sh
fixture_dir=$(mktemp -d)
.venv/bin/python -BI tools/acceptance/fixtures/make.py "$fixture_dir"
node tools/acceptance/run.mjs --fixtures "$fixture_dir" --items 12,13,14 --web http://127.0.0.1:8000 --output "$fixture_dir/results"
```

The runner prints the path to `summary.md`. Its rows link to videos, with one column per edition. `report.json` contains item outcomes, individual failures and timings, observed editor values, offered fields, and PDF measurements. Each item directory contains its video, page crops, and actual downloads. If a workflow stops before download, use the UI crops and final screen to identify the step. A failure before the browser opens produces a report row with no video. Use `--output NEW_DIRECTORY` to select a fresh destination. The default is a timestamped directory under `out/acceptance-runs`.

## What a pass covers

- Real file pickers, printed-word clicks, Korean text entry and Enter, on-screen page repaint, and the browser's download event. Read-only application requests inspect field metadata and the committed PDF after a rejected edit.
- An isolated Python process renders **every page** of each downloaded PDF in RGB at 144 dpi. Every requested target needs visible ink and locally searchable replacement text. Printed edits must remove old ink and the old search hit. All pages must match exactly outside the target union, allowing source-aligned JPEG MCUs and one render pixel of margin. The downloaded bytes must retain the original prefix and exactly one additional PDF revision.
- The Hancom target is the bold main title below the running header. The native check renders the title at 12 pixels per point and measures each Hangul syllable. It checks terminal shape for face class, upright stem width within 15%, syllable height within 5%, visual baseline within 0.5 pt, and ink inside the original slot. Scan checks measure source-image replacement, ink contrast and edge softness. These measurements approximate appearance. The crops preserve the visual evidence.
- Both forms use the applicant's name, address and mobile-phone blanks. The runner cross-checks every offered field against independently annotated writing areas on all fixture pages, with a two-point allowance for scan alignment. It uses field purpose metadata or the local purpose-filtered detector when available. The report identifies the fallback when purpose data is unavailable.
- The combined run checks the name, title and red seal separately in the **same download**. Receipt verdicts must agree with their downloadable reports. The policy-free submission must explain the missing rules and open the same file in form design. The navigation run opens the editor directly, checks every advanced workflow and its return action, checks the coach mark and field-list toggle, preserves a draft across both language changes, and rendered ink across fill and printed-edit undo/redo.
- **9. Form XObjects.** All printed words in `5-xobject-text.pdf` belong to nested Forms. Clicking 방문 must prefill the editor. Entering 우편 must repaint the selected word and replace its local search hit in the downloaded PDF. Another paragraph already contains 우편, so a page-wide search would give a false pass.
- **10. Paragraph reflow.** The two trials start from fresh copies of `6-paragraph.pdf`. Replacing 신청서 with 주민등록사실확인서 must move the next word right and wrap a later first-line word. Replacing 신청서 with 표 must pull the next word left. The oracle reconstructs visible word boxes, including position-only spaces, and compares the full sequence in reading order. It measures overlap with 0.01 pt rounding tolerance and caps every same-line gap after shortening at 1.5 times the original median. Every pixel outside the body column must match at 144 dpi, including the ruled table cell. The report records rows, word displacements, gap widths and exterior pixel counts.
- **11. Rejected edit.** In `7-unfixable.pdf` the visible 접수증 consists of paths with a searchable text layer. A successful reference-number edit establishes a downloadable baseline. Clicking the outlined word, or submitting 확인증 if the editor opens, must show a specific reason and an enabled recovery button or link together within five seconds. The runner checks the full-page preview and compares the committed PDF byte-for-byte with the baseline while the rejected draft is still on screen.
- **12. Whole paragraph.** Triple-click or drag across the three source lines in `6-paragraph.pdf`. The multi-line editor must contain the complete paragraph. Apply a three-sentence replacement of 1.48 times its length using Cmd/Ctrl+Enter. The ruled cell below must stay pixel-identical.
- **13. Whole page.** Choose 모든 텍스트 편집 on `4-plain-document.pdf`, verify the full prefill and edit two separate body paragraphs in one submission. The heading, other paragraphs and inter-paragraph gaps provide controls for collateral changes.
- **Native layout measurements.** For 12 and 13, the downloaded page must read back in both PDF extraction order and physical word-box order after whitespace normalization. The oracle checks the original font, vertical size, leading, column bounds and collisions. Later blocks may move down by the additional preceding line height. At 144 dpi every pixel outside the old and new extents of edited or displaced blocks must match. Each extent includes one device pixel for hinted glyph edges. The source plain document's 11 pt font on 10.56 pt leading accounts for a 0.44 pt pre-existing vertical metric overlap.
- **14. Scan line.** Two trials start from fresh copies of the lossless image-only `8-scan-line.pdf`. Changing 접수 to 접수신청서 must move both 서류 and 확인 right. The oracle locates each word by matching its original raster ink, checks its baseline within one device pixel and verifies separation, the local hidden replacement text and exact exterior pixels. A second replacement, wider than the page, requires a visible explanation of insufficient space and a shortening or resizing suggestion within five seconds of Enter. The rejected trial must retain the original page preview.
- **15. Blank-space typing.** Run `--items 15` with the owner's PDFs 3 and 4. On each edition, click empty paper beside the scan heading 위임장 and the plain document's final 바랍니다., type `2026. 11. 30. 확인`, and press Enter. The runner checks the click against detected and offered fields and records the on-screen editor rectangle in PDF points. Each download must contain the phrase at the click, with raster ink and a search layer on the scan or visible vector text on the plain document. Korean has no lowercase x, so the oracle compares the painted height of 확인 with the Hangul body height on the nearest printed line, allowing ±20%. Every rendered pixel outside the editor rectangle must match at 144 dpi, including on JPEG scans. Both downloads must preserve the original byte prefix and add exactly one revision.

- **16. Chrome paragraph.** Open `chrome-saved.pdf`, check the word input over 김영희 grows as text is typed, and triple-click the two-line body. Command+Enter must replace both lines. The download must contain exactly the replacement in the body, blank paper at the former second line, unchanged exterior pixels and one appended revision. The one-page preview must appear within five seconds of editor readiness without OCR requests.
- **17. Second document.** Apply a paragraph edit with the visible 적용 button, then open `hancom-form-02.pdf`. The runner measures from file selection through the first decoded page, including the in-page confirmation. The limit is ten seconds, with no animation-frame gap of a second or more.
- **18. First visit after deployment (web).** A disposable loopback origin installs a cache-first legacy shell with an active worker. On the first visit following the simulated deployment, the open window must switch automatically to the release actually served by `--web`. The URL query must survive.

Items 16 and 17 read the coordinator's two original PDFs from `--real-fixtures DIR` (default `../realtest` alongside `--fixtures`). For all three use `--items 16,17,18 --web URL`.

### Rendered ink fidelity

To repeat a single correction on a known word, pass its exact spelling and 1-based page to the live sweep. The run fails if the word is missing or the click prefills a different word. With `--keep-pdfs`, each completed download has links in the summary to the PDF and two 200-dpi PNGs showing the permitted edit area before and after. These files are retained for failed PDF checks as well.

```sh
PW_CHANNEL=chrome PW_NO_VIDEO=1 node tools/acceptance/live_sweep.mjs --desktop-pipe \
  --docs 'out/design-corpus/ppt/breach-image-ocr*.pdf' --target ROUND --page 1 --keep-pdfs
```

The checklist and live sweep measure each replacement word against the selected source print and nearby words on the same line. Paragraph and page edits also retain their independent checks for extraction order, visible glyphs, layout and exterior pixels. The live sweep records the body-text exemplar selected in the blank click's column, including its text and displayed rectangle. A completely blank field page has no source typography to compare.

| Measurement | Native text | Scans |
| --- | ---: | ---: |
| Painted body height | ±5% | ±8% |
| Stroke diameter | ±20% | ±20% |
| Ink colour, CIEDE2000 | <12 | <12 |
| Visual baseline offset, relative to source ink height | ≤8% | ≤8% |
| Detected old-ink samples outside the new glyphs | 0 | 0 |

The results include per-word measurements and identifiable individual glyph failures. PDFium renders native replacement objects in isolation. For scans the verifier replays the submitted selection twice against the pristine source, varying only the glyph paint to recover its coverage before encoding. It renders that stencil using the original image matrix and interpolation setting. On JPEGs a further reference render measures the codec contribution. Source stroke classification distinguishes JPEG ringing from the old lettering. On textured paper the detectable contrast depends on the measured background variation. A missing or unrenderable stencil fails verification.

The manual fixture directory is supplied only to this runner. To exercise the PDF checker from a clean checkout, its regression controls generate temporary documents.

```sh
.venv/bin/python -BI -m pytest -q tools/acceptance
node --experimental-vm-modules --test tools/acceptance/*.test.mjs
```

### Known-bad oracle guard

Run the known-bad guard before accepting any change to the acceptance oracle (`live_sweep.mjs`, `fidelity.py`, `pdf_oracle.py`, `scan_stencil.py`, …). It enforces the "never loosen an oracle" rule by re-grading archived `FAIL` scan downloads (deduplicated by SHA-256) with the target worktree's own `live_sweep.mjs` `pdfProbe` and `.venv`:

```sh
node tools/acceptance/known_bad.mjs \
  --oracle /path/to/candidate-worktree \
  --reports 'out/live-sweep/*/report.json' \
  --sources out/collab/replay-source.json \
  --jobs 4 \
  --output out/known-bad/candidate \
  --allow allow.json
```

`--oracle` defaults to the current worktree; `--reports` defaults to `out/live-sweep/*/report.json`; `--limit N` caps the number of distinct PDFs graded. When `--sources` is supplied, any blank action whose click point `at` matches uses its corrected `source_style` instead of freezing from the historical PDF. Results stream into `<output>/known_bad.jsonl` (re-running with the same `--output` skips already-graded SHA-256 rows) and produce `<output>/summary.md` with verdict counts (`STILL_FAILS`, `NOW_PASSES`, `ERROR`) and a table of every `NOW_PASSES` output. The guard exits `0` only if there are no `ERROR` rows and every `NOW_PASSES` SHA-256 is listed in `--allow` with a reviewer `reason` and `evidence` crop path (`[{ "sha256": "…", "reason": "…", "evidence": "…" }]`); otherwise it exits `1`.

To re-grade **every** scan row (both `PASS` and `FAIL`) of a single sweep report and establish a new baseline with old-vs-new counts per route/edition and a full table of flipped rows and crops, run:

```sh
node tools/acceptance/known_bad.mjs --all-rows \
  --report out/live-sweep/<run-dir> \
  --sources out/collab/replay-source.json \
  --jobs 4 \
  --output out/all-rows/candidate
```

Results stream into `<output>/all_rows.jsonl` (resumable by 1-based row index) and write `<output>/summary.md`.
