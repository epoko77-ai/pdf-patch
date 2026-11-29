# Any PDF. Fill and fix only what matters.

[한국어](README.md) · [English user guide](docs/USER-GUIDE.en.md)

**pdf-patch** is built for Korean documents and government forms. It recognizes scans, scans with an OCR text layer, and PDFs exported from Hangul Word Processor (HWP). Open the form you received, type your name on the page, add your seal, and save a copy.

<picture>
  <source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme: dark)" srcset="docs/images/en/fill-dark.png">
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/images/en/fill-light.png">
  <img src="docs/images/en/walkthrough.gif" alt="Opening a scanned Korean power of attorney, filling in a name, date of birth and address, placing a sample seal, and comparing the result with the original">
</picture>

- **Entries look like part of the printed form.** On digital pages, pdf-patch matches the surrounding type and baseline. On scans, it matches the ink and blur. The text you add is searchable.
- **Set the fields and check them on receipt.** The issuer chooses where applicants can write. The recipient can see whether a required entry is missing or something changed outside a field.
- **Your file stays on your computer.** The browser editor and Korean OCR both run locally. You can use them without an account.

## Download and try it

<a href="https://github.com/epoko77-ai/pdf-patch/releases/latest"><kbd> Latest release </kbd></a>
<a href="https://github.com/epoko77-ai/pdf-patch/releases/download/v0.3.0/pdf-patch-v0.3.0-macos-arm64.zip"><kbd> ↓ macOS · Apple Silicon </kbd></a>
<a href="https://github.com/epoko77-ai/pdf-patch/releases/download/v0.3.0/pdf-patch-v0.3.0-windows-x64.zip"><kbd> ↓ Windows · x64 </kbd></a>
<a href="https://epoko77-ai.github.io/pdf-patch/"><kbd> ▶ Try it in your browser, no install </kbd></a>

The **browser edition** processes PDFs inside your browser and never uploads them (the first visit downloads and caches the ~90 MB editor; later visits open offline). Saved profiles and "save beside original" need the desktop app.

**Using the v0.3.0 download?** Extract the entire ZIP, then open `pdf-patch.command` on macOS or `pdf-patch.exe` on Windows. Choose **Open PDF** and select your form. You can practice with the project's own scan. [Download the sample power of attorney](src/pdf_patch/assets/samples/mandate-scan.pdf)

The v0.3.0 binaries are unsigned and may trigger an operating system prompt on first launch. The release includes `SHA256SUMS.txt` for checking the archive. [First-run guide](docs/USER-GUIDE.en.md)

**The walkthrough shows the current source version.** Its on-page editor, seal placement preview, form designer and receipt verification screens were added after v0.3.0. To try the screen shown here, run these commands from a checkout with Python 3.11 or later, then choose **Try a scanned sample**.

```sh
python -m pip install .
pdf-patch ui
```

<details>
<summary>See the start screen</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/en/start-dark.png">
  <img src="docs/images/en/start-light.png" alt="Start screen with a sample form, Open PDF and Try a scanned sample">
</picture>

</details>

## Built for Korean forms

| On the form | What pdf-patch does |
| --- | --- |
| A garbled Korean font name after HWP export | Recovers legacy EUC-KR font names. When correcting existing text, it reuses embedded glyphs where available. Nanum Myeongjo and Nanum Gothic are bundled as fallbacks. |
| A label inside a cell, a table with open sides, or a shaded office-use box | Finds the space beside the label and leaves shaded office cells out of the suggested fields. |
| `[ ] 동의` (consent), 년/월/일 (year/month/day), 시/분 (hour/minute), or 서명 또는 인 (signature or seal) | Locates checkboxes, blanks before unit labels, and spaces for a seal or signature. |
| Korean dates, phone numbers, business registration numbers and amounts in words | Formats entries such as `2026. 11. 29.`, adds hyphens and spells out won amounts in Korean. Resident registration fields support a masked second half. |
| An image-only scan from a copier | Local Korean OCR can read field labels. You can also fill an unnamed field by clicking it or using its ID. |
| An office with an isolated network | Issuing, filling and checking forms work offline. Verification reports omit the submitted values. |

## Fill a form

Select the name field, type, and press **Enter** to move to the next field. On a scan, you can clear a printed example or correct your own earlier entry. Use **Compare before and after** to check the placement against the original rules, then choose **Download**.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/en/fill-dark.png">
  <img src="docs/images/en/fill-light.png" alt="Editing the address directly on the scanned form, with the name and date of birth already filled in">
</picture>

<details>
<summary>Compare the blank scan with the filled copy</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/en/compare-dark.png">
  <img src="docs/images/en/compare-light.png" alt="Two endpoints of the comparison slider, with the original three blank fields on the left and the filled fields on the right">
</picture>

</details>

## Place a seal or signature

Choose **Seal or signature** and open a photo of a seal impression. The editor removes the paper background. Move and resize the impression in the preview, then choose **Apply**. You can also draw a signature with a mouse or pen. [Practice seal photo](src/pdf_patch/assets/samples/sample-seal.jpg)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/en/seal-dark.png">
  <img src="docs/images/en/seal-light.png" alt="The red sample seal positioned over the signature line, with a resize handle and an Apply button">
</picture>

## Design a form and verify a submission

In **Design a form**, choose the applicant fields, mark required entries, and reserve fields for office use. Issue the PDF and retain a separate copy of its reference policy JSON. On receipt, check the submission against that policy. A compliant submission shows **PASS**. In this example, someone underlined the title outside the permitted fields. The verifier shows **FAIL** and marks that spot. It can also ask for human review when it cannot confirm that visible and hidden text agree. [Agency mode reference (Korean)](docs/AGENCY-MODE.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/en/fail-dark.png">
  <img src="docs/images/en/fail-light.png" alt="FAIL verdict with a highlighted change under the title of the power of attorney">
</picture>

<details>
<summary>See the issuer’s field settings and a passing submission</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/en/design-dark.png">
  <img src="docs/images/en/design-light.png" alt="Issuer controls for selecting a field, assigning a role, and marking an entry required">
</picture>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/en/pass-dark.png">
  <img src="docs/images/en/pass-light.png" alt="PASS verdict and field results for a copy with a name added inside the permitted field">
</picture>

</details>

## Machine-readable review (preview)

**Help AI read what people see on the page.** A scan can look right while copied text has the wrong character or a table reads across the wrong columns. In the current source version, run `pdf-patch review scan form.pdf` to find passages to check. Use `review apply` to correct the hidden text and reading order. Run `pdf-patch review export form.pdf --tables cells.csv` for JSON with coordinates and a CSV of table cells. The browser review tab is still in development.

Acrobat and ABBYY FineReader also offer OCR correction. With pdf-patch you can review Korean administrative documents offline and save the corrected text inside the PDF itself. [Feature comparison](docs/POSITIONING.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/en/review-dark.png">
  <img src="docs/images/en/review-light.png" alt="Machine-readable review tab displaying Coming soon. The review commands are available in the current source CLI">
</picture>

## Fill one copy per person

Use field labels such as `성명,생년월일,주소` (name, date of birth, address) as the headers in a spreadsheet. Run `pdf-patch batch mandate.pdf people.csv -o filled` to create a PDF per row. These excerpts show the same area of two output PDFs. The command reads CSV, including CP949 from Korean Excel, TSV and XLSX. The accompanying `summary.csv` records the row number and processing outcome.

![Two copies of the same form produced by a two-row spreadsheet, each with its own name, date of birth and address](docs/images/batch.png)

## Command line

Download the [digital sample form](src/pdf_patch/assets/samples/mandate.pdf) as `mandate.pdf`, then run these commands in that folder. Field IDs let you choose the right name field even when two people sign the same document.

```sh
pdf-patch fields mandate.pdf --preview fields.png
pdf-patch fill mandate.pdf --set "p1-f01=한가람" -o filled.pdf
```

![Crop of the actual fields command’s preview showing green outlines and the IDs f01, f02 and f03](docs/images/field-ids.png)

## Measured results

| Check | Result | Evidence |
| --- | --- | --- |
| Field detection on simulated print-and-scan copies of 13 real HWP forms (precision / recall) | JPEG **0.936 / 0.988**, JPEG with OCR layer **0.976 / 0.985**, 1-bit **0.877 / 0.880** (v0.1.1 benchmark) | [Field evaluation](docs/DESIGN.md) |
| Pixels outside raster edits on real documents | **44/44** edits left the exterior decoded pixels and the 144 dpi page render bit-identical. For JPEG, the comparison uses the affected compression block boundaries. | [Before/after evaluation](docs/DESIGN.md) |
| Receipt verification regressions, including out-of-field changes and conflicting hidden text | **70/70** test cases passed | [Verifier tests](tests/test_verify_attacks.py) |
| Released Windows x64 executable | **21 checks passed for v0.3.0**, including Korean paths, scan filling and corrections, and opening and saving through the UI | [v0.3.0 release notes](https://github.com/epoko77-ai/pdf-patch/releases/tag/v0.3.0) |
| Machine-readable review on 32 synthetic Korean administrative pages | Character error rate excluding spaces **20.4% → 0.4%**. **32/32** pages rendered identically. Automatic acceptance thresholds still need calibration on real documents. | [Recorded evaluation](https://github.com/epoko77-ai/pdf-patch/commit/a40e77f5955cc14ba24991fa2fd18212de582291) |

## FAQ

**Can I edit an encrypted or digitally signed PDF?** Password-protected and digitally signed PDFs are outside the supported editing scope. Ask the issuer for an unsigned working copy, since editing can affect signature validity. A photographed seal or drawn signature adds a visible mark to the page.

**Can I correct existing text in an HWP-exported PDF?** `pdf-patch edit` can correct a single horizontal run of text. On forms where the letters were converted to vector outlines, you can still fill the blanks.

**Where does my personal information go?** Entered values are part of the filled PDF. Its edit log records where and how you edited and omits the old and new strings. Saving preserves the original revision, so someone can recover earlier content. Use a dedicated redaction tool for permanent removal. A separately saved edit recipe contains your entries. If you opt into a personal profile, selected details go into your operating system’s credential vault. The profile never stores a full resident registration number.

**Can I work offline?** Yes. The desktop archives include the Korean OCR models. For OCR in a source install, run `python -m pip install ".[ocr]"` and `pdf-patch ocr-models --fetch` while connected. Filling and review can then run offline. The source extras for XLSX input and credential storage are `.[xlsx]` and `.[profile]`.

**What is the license?** pdf-patch is distributed under **AGPL-3.0-or-later**. The bundled Nanum typefaces use the **SIL Open Font License 1.1**. [Full license](LICENSE) · [Font licenses](src/pdf_patch/assets/fonts/README.md)

## Contributing and license

If the detector misses a field or an entry sits off its baseline, a reproducible sample helps. Include the scan resolution, the expected position, and your operating system. Code contributions use the project’s AGPL license. [Open an issue](https://github.com/epoko77-ai/pdf-patch/issues) · [Design and evaluation](docs/DESIGN.md) · [User guide](docs/USER-GUIDE.en.md)
