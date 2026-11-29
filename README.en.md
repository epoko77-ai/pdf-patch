# pdf-patch

[한국어](README.md) · [English user guide](docs/USER-GUIDE.en.md)

Fill in a scanned application form or a PDF exported from Hangul Word Processor (HWP) on your own computer. Open the PDF, select the name or date field, and type. The browser shows the result on the original page.

- On digital forms, entries use the form's font, size and baseline where possible. The package includes Nanum Myeongjo and Nanum Gothic as Korean fallbacks.
- On scans, entries are rendered into the page image with ink and blur matched to the scan. Scanned fields also support erasing an existing entry while preserving table rules. An invisible text copy makes new entries searchable.
- Output PDFs retain the original revision. Their XMP edit log records where and how edits were made. The log omits the strings you replaced or entered. **Previously visible content can be recovered from the PDF.** Use a dedicated redaction tool for permanent removal.

## Start the editor

For a packaged release, extract the entire ZIP for macOS (Apple Silicon) or Windows (x64). On macOS, open `pdf-patch.command`. On Windows, open `pdf-patch.exe` or drop a PDF onto it. Keep the executable and its support files together. Unsigned builds may prompt for confirmation on first launch. You can check the archive against the release's `SHA256SUMS.txt` using `shasum -a 256` on macOS or `Get-FileHash -Algorithm SHA256` in PowerShell.

A source installation requires Python 3.11 or later. From the checkout, run the following commands.

```bash
python -m pip install .
pdf-patch ui
```

Drop a PDF onto the start screen, or choose **Open PDF**. Select a field, type, then press **Enter** to apply and move to the next field. **Shift+Enter** applies and keeps the current field open. **Esc** cancels the draft. Use **Download** to save the filled PDF. Passing a file path at startup also lets you save beside the original.

```bash
pdf-patch ui application.pdf -o submitted.pdf
```

The browser initially uses your browser language and remembers your choice of **한국어** or **English** for that local site. The CLI checks `--lang ko|en`, then `PDF_PATCH_LANG`, then the system locale. Document labels keep their original language. JSON output and field IDs work across locales.

## Read scanned labels offline

With the local OCR models available, the editor reads labels in the background on image-only pages. You can begin typing immediately or turn off **Recognize scanned labels automatically** before opening a PDF. Fields without a name are listed by page, row and position.

The standalone build specification includes RapidOCR, ONNX Runtime, a text detector and the Korean PP-OCRv5 mobile recognizer. For a source installation, install the OCR extra and fetch the models once.

```bash
python -m pip install ".[ocr]"
pdf-patch ocr-models --fetch
pdf-patch ocr-models
```

Run the install and fetch commands in the source environment. The status command also works in a bundle. Fetching models is an explicit setup step. Opening, recognizing, editing and verifying a document work offline.

## Work from the command line

```bash
pdf-patch --lang en fields application.pdf --preview fields.png
pdf-patch fill application.pdf -o filled.pdf --set "성명=김민수" --set p1-f02=2001-03-14
pdf-patch fill scan.pdf -o corrected.pdf --ocr --erase p1-f01 --set p1-f01=김민수
pdf-patch inspect application.pdf
pdf-patch region application.pdf --page 1 --rect 140 120 300 150
```

Use `fields -o fields.json` to export detected locations, `fill --values values.json` for a batch of values, and `edit` for a single line of existing digital text. Agencies can distribute forms with an embedded editable-region policy and check submissions with `verify`. The [user guide](docs/USER-GUIDE.en.md) includes runnable examples and explains the reports.

## Limits and project information

Short names, dates, amounts and checkboxes are the primary use cases. A faint grid or skewed scan may need a manually placed field. Erasing over photos or watermarks can leave visible traces. Native text correction requires a single horizontal line. Editing a digitally signed PDF can invalidate its signature.

The browser connects to a token-protected server on `127.0.0.1`. Browser-opened documents are kept in a session temporary directory and removed when the server exits normally. An edit recipe contains the values you typed. Keep it with your private working files.

For development, install `python -m pip install -e ".[dev]"` and run `python -I -m pytest`. See the [design notes](docs/DESIGN.md), [glyph-reuse engineering notes](docs/PATENT-NOTES.md), [font credits](src/pdf_patch/assets/fonts/README.md) and [AGPL-3.0-or-later license](LICENSE).
