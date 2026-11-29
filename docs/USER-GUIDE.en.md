# Filling a PDF application with pdf-patch

[한국어 사용 안내](USER-GUIDE.md) · [Installation and quick start](../README.en.md)

## Install and launch the desktop app

Download the package for your computer from [GitHub Releases](https://github.com/epoko77-ai/pdf-patch/releases).

| System | Install and open | Run CLI commands |
| --- | --- | --- |
| macOS 12 or later, Apple silicon | Extract the macOS ZIP, or open the disk image. Drag **pdf-patch.app** to **Applications** and double-click it. | `/Applications/pdf-patch.app/Contents/MacOS/pdf-patch --help` |
| Windows x64 | Run `*-setup.exe` for your account, then choose **pdf-patch** in Start. Remove it in **Settings → Apps → Installed apps**. For portable use, extract the entire portable ZIP and double-click `pdf-patch.exe`. | Run `.\pdf-patch-cli.exe --help` in the extracted folder. The installer puts both executables in `%LOCALAPPDATA%\Programs\pdf-patch`. |

If you download a disk image or installer in a ZIP, extract it before opening it. The app opens your default browser. Download your work before closing the last pdf-patch tab. The desktop app waits ten seconds for a tab to reopen, then stops the server and removes the session’s temporary files. For a session started with the explicit CLI command `ui`, press Ctrl+C in its terminal to quit.

## Open a form

1. Open the desktop app, or run `pdf-patch ui` in a terminal. To copy the local URL from the terminal and open it yourself, use `pdf-patch ui --no-browser`.
2. Choose **Open PDF** or drop the file onto the browser. The browser accepts unencrypted PDFs up to 100 MiB and sends them to the server on your computer.
3. Choose **English** or **한국어** in the header. The selection takes effect immediately, including in an open editor. If your browser blocks local storage, the current tab still uses your choice.
4. For multiple pages, use the page thumbnails or the previous and next buttons. Each thumbnail shows how many fields you have filled.

Opening a file by path enables local saving.

```bash
pdf-patch ui application.pdf -o application.filled.pdf
```

**Open another PDF** starts a fresh document in the same session. Save your current work first. A document opened from the browser uses the browser's download destination.

## Find and fill fields

Green outlines mark table cells, blue marks gaps, purple marks underlined or manually placed fields, and orange marks checkboxes. A dashed outline indicates an applied entry. Use **Hide fields** to inspect the page as it will print.

Click a field on the page or choose it in **Fields** and select **Edit field**. Type a short value and watch the draft preview. On a plain scan, **Recognizing field labels with OCR…** appears while local OCR reads names. Unnamed fields use descriptions such as “Page 1, row 3, field 2.” Both names refer to the same underlying field ID. You can continue editing while recognition runs.

| Control | Effect |
| --- | --- |
| Enter in the value or appearance controls | Apply and open the next field, working left to right by row and page. At the last field, finish editing. |
| Shift+Enter | Apply and stay in the same field. |
| Esc or **Cancel** | Discard changes since the last apply. |
| **Apply** | Apply and close the editor. |
| Tab / Shift+Tab in the value control | Apply and move to the next / previous field. At the end of the list, return focus to the list. |
| ↓ in the value control | Focus the first appearance slider. |
| Ctrl+Z / Cmd+Z | Undo the last edit, including field creation, deletion or a style change. |
| Ctrl+Shift+Z / Cmd+Shift+Z | Redo an undone edit. |

Clicking a checkbox on the page toggles it. Open it from the field list to adjust its position or ink. Size and offset sliders use 0.5 pt steps. Positive offsets move right and down as the page appears on screen. Choose left, center or right alignment and a serif or sans serif font family. On scans, **Ink darkness** controls the strength of the mark. **Restore inferred settings** resets adjustments for the selected field.

### Missed fields and existing ink

- Click an empty area to add free text. Drag between two corners to set the field size. Select **Draw a field** first to draw over an existing outline.
- For keyboard placement, open **Add by coordinates** and supply a page, left, top, width and height. These controls use displayed page coordinates in points (72 pt = 1 inch), measured from the top left.
- **Delete field** removes the selected field, its entry and its appearance settings. **Undo** restores them.
- To correct your own entry or remove sample text on a scan, select **Erase existing ink**, enter the replacement and apply. Leave the value empty to erase only. Inspect the preview on patterned backgrounds. The original revision remains recoverable.

### Save and resume

**Download** saves the edited PDF as `<name>.filled.pdf`. **Save beside original** is available when you launched with a path. It writes the output PDF and a `.pdfpatch.json` recipe. Without `-o`, the filled copy goes beside the original.

For a browser-opened file, use **Edit recipe → Save recipe** to keep a separate copy of your values and adjustments. To resume, open the same original PDF and choose **Open recipe**. The recipe includes entered values, custom fields and deletions. The XMP log in the PDF omits the entered strings.

Stop the server with Ctrl+C in its terminal to remove the session temporary files.

## Review a scanned notice

1. Run `pdf-patch sample review --open`, then choose **Machine-readable review → Scan for review items**. If the tab is already open, use **Open PDF** to load the downloaded sample. [Download the OCR error sample](../src/pdf_patch/assets/samples/ocr-review.pdf)
2. Select `1O,000원` in the **Review queue**. The 300 dpi crop reads `10,000원`. Press **Enter** to accept the correction. Use **E** to type a correction, **X** to keep the current text, **J / K** for the next or previous item, and **U** to undo. **A** accepts all suggestions that meet the automatic acceptance rule. Compare the year (`2O26년`) and article number (`제l조`) with their crops, too.
3. In **Reading order**, follow the numbered blocks. The left heading **가. 신청 방법** (how to apply) and its two lines come first, then the right heading **나. 수령 방법** (how to collect) and its two lines, then **별표** (fee schedule). Drag a block or use its up/down arrows to move it. If the proposed order already matches, choose **Use this order in the PDF**.
4. In **Tables**, find the corrected fee in the bottom-right cell of the three-column table. Export the cells as CSV, the reading order as TXT, or the words and their coordinates as JSON.
5. Choose **Save reviewed PDF**. Open `ocr-review.reviewed.pdf` and search for or copy `10,000원`. The page still looks like the original. The default review log records counts. Select **Correction record (includes text)** before saving to download a separate file with the old and new text.

For CLI use, `pdf-patch sample review` prints the path to a private copy. From its directory, these commands save the queue, apply the three eligible corrections and extract the corrected table.

```sh
pdf-patch review scan ocr-review.pdf -o queue.json
pdf-patch review apply ocr-review.pdf --corrections queue.json --accept high -o reviewed.pdf
pdf-patch review export reviewed.pdf -o words.json --tables fees.csv
```

## CLI fields, values and OCR

```bash
pdf-patch --lang en fields form.pdf --page 1 --preview fields.png -o fields.json
pdf-patch fill form.pdf -o filled.pdf --set "성명=김민수" --set p1-f02=2001-03-14
pdf-patch fill scan.pdf --ocr -o corrected.pdf --erase p1-f01 --set p1-f01=김민수
```

A field ID such as `p1-f02` identifies a particular detection. Use an ID from **the same PDF and detection options** when names repeat. Labels such as 성명 come from the document and work with either interface language. Checkboxes accept `v` for a check. For several entries, save UTF-8 JSON such as `{"성명":"김민수","p1-f02":"2001-03-14","신규":"v"}` and use `--values values.json`.

The CLI selects its language using `--lang`, then `PDF_PATCH_LANG`, then the system locale. For example, set `export PDF_PATCH_LANG=en` in a POSIX shell or `$env:PDF_PATCH_LANG = "en"` in PowerShell. Use `--json` where offered for language-independent data.

The browser reads labels automatically on scanned pages without a text layer. Turn off **Recognize scanned labels automatically** before opening a form, or launch with `pdf-patch ui --no-ocr`. Turning it off during OCR hides recognized names and stops scheduling further pages. CLI `fields` and `fill` use OCR when given `--ocr`. A PDF with selectable text generally already has the information needed.

For a source checkout, install `python -m pip install ".[ocr]"`, then run `pdf-patch ocr-models --fetch` to obtain and verify the two models before offline use. Use `pdf-patch ocr-models --json` to check installation, model paths and checksums. To use an existing local model directory, set `PDF_PATCH_OCR_MODELS`. The OCR-enabled standalone build includes the detector and recognizer.

## Correct a short line

CLI rectangles use **unrotated** page coordinates in points, measured from the top left of the crop box. Page numbers start at 1. Use `fields`, `inspect` and `region` to identify coordinates and content type. The coordinates below are examples for a form with a date at that location.

```bash
pdf-patch edit digital.pdf --page 1 --rect 451 55 463 70 --text "11." -o corrected.pdf
pdf-patch edit-printed scan.pdf --page 1 --rect 210 295 238 306 --text "1,850" -o corrected-scan.pdf
```

**Digital text.** Select one horizontal line. The editor reuses the original PDF font when it can encode the replacement, or embeds the required glyphs from an installed font. The JSON result includes the strategy and reports overflow when the replacement exceeds the available width. Use `--align auto|left|right|center` to control placement.

**Printed text on a scan.** Use `edit-printed` for authorized corrections to printed dates, numbers or short entries. It reuses matching character images from the same page, with rendered fallback characters when needed. `--no-ocr` disables local recognition, and `--font-class serif|sans` sets the fallback family. The operation always preserves history and logs the region under `edit-printed`. An empty replacement erases the selection. Use a dedicated redaction tool for confidential material that must be permanently removed.

## Issue or verify an agency form

An issuer can embed a policy identifying permitted regions and field constraints. To review detections first, run `fields -o fields.json --preview fields.png`. Supply adjusted definitions with `--fields fields.json`. This example uses automatic detection.

```bash
pdf-patch policy create form.pdf --detect --issuer "Example Foundation" --policy-out policy.json -o issued.pdf
pdf-patch policy show issued.pdf --json
pdf-patch fill issued.pdf --set "성명=김민수" -o submission.pdf
pdf-patch verify submission.pdf --policy policy.json --report report.json --png diff.png
```

A policy field can specify a name, page, rectangle, kind (`text`, `number`, `date`, `rrn`, `checkbox`), `required`, `max_len` and a regex `pattern`. The applicant should use the issued PDF and save incrementally. Printing it to another PDF or optimizing it can remove the revision history needed for verification.

| Result or report code | Interpretation |
| --- | --- |
| PASS, exit 0 | The policy, history, allowed regions and field checks passed. |
| `outside_edit`, `log_outside_allowed` | Review changes outside the permitted regions. Requested diff PNGs identify pixel differences. |
| `required_missing`, `field_kind`, `field_pattern`, `field_max_len` | A required entry is absent or its format fails a constraint. |
| `policy_removed`, `policy_changed`, `policy_base_mismatch`, `policy_mismatch` | Compare the submission against the policy the issuer retained. |
| `history_missing` | Request a new submission made from the issued PDF with history preserved. |

A failed or unverifiable submission returns exit 1. Reports identify fields and violations without recording submitted values. See the [agency mode reference](AGENCY-MODE.md).

## Fonts and troubleshooting

The package includes OFL-licensed Nanum serif and sans serif fonts. Font matching checks available Korean typefaces, including Batang, Dotum and Malgun Gothic on Windows and installed Hancom fonts. If the original family is unavailable, the report identifies the fallback. Install a licensed copy of the form's original font for a closer match.

- **Cannot open a PDF.** Check that it is an actual PDF with no password and is within the browser size limit. A renamed image or HWP file still needs conversion to PDF.
- **Field or label missing.** Check the fields preview. For an image-only PDF, check `ocr-models`, use an ID, or place a field manually.
- **Unexpected old text after erasing.** Inspect the new PDF in a viewer. Previous revisions still contain the original bytes, even when the current page renders and searches correctly.
- **Cannot write the output.** Use a different path from the input. On Windows, close the output PDF in other viewers and try again. CLI JSON and Korean filenames use UTF-8.
- **No Korean font found.** Check the bundled fonts or install Nanum with Font Book on macOS or in the Windows Fonts settings. See the [font inventory and licenses](../src/pdf_patch/assets/fonts/README.md).
