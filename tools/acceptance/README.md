# Owner acceptance run

From the repository root, with the project installed in `.venv`, install the Node driver once. Playwright 1.65.0 uses Chromium build 1254 and FFmpeg build 1013. The coordinator's cache contains both.

```sh
npm install --prefix tools/acceptance playwright@1.65.0
```

Run the eight numbered items against the desktop UI. Add the browser edition's URL to repeat all eight in the same run.

```sh
node tools/acceptance/run.mjs --fixtures out/acceptance
node tools/acceptance/run.mjs --fixtures out/acceptance --web http://127.0.0.1:8000/
```

Supply the directory containing the owner's four numbered PDFs. The second command assumes the browser edition is already served at the supplied URL. Each desktop item starts a fresh local UI server. Each item on either edition gets a fresh browser context and its own WebM recording. A preinstalled copy of Playwright can be selected with `PLAYWRIGHT_MODULE=/absolute/path/to/playwright`.

The runner prints the path to `summary.md`. Its eight rows link to videos, with one column per edition. `report.json` contains item outcomes, individual failures and timings, observed editor values, offered fields, and PDF measurements. Each item directory contains its video, page crops, and actual downloads. If a workflow stops before download, use the UI crops and final screen to identify the step. A failure before the browser opens produces a report row with no video. Use `--output NEW_DIRECTORY` to select a fresh destination. The default is a timestamped directory under `out/acceptance-runs`.

## What a pass covers

- Real file pickers, printed-word clicks, Korean text entry and Enter, on-screen page repaint, and the browser's download event. The only direct application request reads field metadata for comparison with the field list and paper overlays.
- An isolated Python process renders **every page** of each downloaded PDF in RGB at 144 dpi. Every requested target needs visible ink and locally searchable replacement text. Printed edits must remove old ink and the old search hit. All pages must match exactly outside the target union, allowing source-aligned JPEG MCUs and one render pixel of margin. The downloaded bytes must retain the original prefix and exactly one additional PDF revision.
- The Hancom target is the bold main title below the running header. The native check renders the title at 12 pixels per point and measures each Hangul syllable. It checks terminal shape for face class, upright stem width within 15%, syllable height within 5%, visual baseline within 0.5 pt, and ink inside the original slot. Scan checks measure source-image replacement, ink contrast and edge softness. These measurements approximate appearance. The crops preserve the visual evidence.
- Both forms use the applicant's name, address and mobile-phone blanks. The runner cross-checks every offered field against independently annotated writing areas on all fixture pages, with a two-point allowance for scan alignment. It uses field purpose metadata or the local purpose-filtered detector when available. The report identifies the fallback when purpose data is unavailable.
- The combined run checks the name, title and red seal separately in the **same download**. Receipt verdicts must agree with their downloadable reports. The policy-free submission must explain the missing rules and open the same file in form design. The navigation run opens the editor directly, checks every advanced workflow and its return action, checks the coach mark and field-list toggle, preserves a draft across both language changes, and rendered ink across fill and printed-edit undo/redo.

The manual fixture directory is supplied only to this runner. To exercise the PDF checker from a clean checkout, its regression controls generate temporary documents.

```sh
.venv/bin/python -BI -m pytest -q tools/acceptance/test_pdf_oracle.py
```
