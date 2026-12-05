# Patent notes (engineering design-around, not legal advice)

Status 2026-11-28. Have a patent attorney review before shipping any glyph-reuse feature,
especially for US distribution.

## Adobe US 9,741,142 B2 — "Enabling text editing in a scanned document while maintaining fidelity of the appearance of the text"

- Filed 2014-05-19, granted 2017-08-22, active; 4th/8th-year fees paid; adjusted expiry 2035-02-05.
  Next maintenance fee (11.5-year) due by 2029-02; if unpaid the patent lapses early.
- Family on Google Patents: US only (no KR/EP/JP/CN/WO, no continuations listed).
- Source: https://patents.google.com/patent/US9741142

All three independent claims (1 method, 12 apparatus, 17 medium) require **all** of:

| # | Claim element (paraphrased) | Default modes: fill blanks / fix own entries | Clone mode (printed-content edit) |
|---|---|---|---|
| A | for each original character in the scanned document, determine a system font | not done (we match one font to the labels of a row; originals are not classified) | not done — clone source chosen by pixel geometry, no system font involved |
| B | generate a **synthesized digital font** of synthesized characters corresponding to the original characters (description: CFF/CID font with vector outlines, embedded) | none — installed or OFL fonts only | none — a bitmap is copied per edit; never assembled into a font |
| C | generate an **editable version** by **replacing the set of original characters** with synthesized characters | none — original pixels untouched outside the edited field | none — only the permitted edit region's pixels (target run plus integer-shifted same-line neighbours) change |
| D | on new input, identify the system font of a neighbouring original character and add a synthesized character from the synthesized font | no synthesized font | no synthesized font, no system font |

Missing any one element avoids literal infringement; the default modes miss B, C, D and the
clone mode misses A, B, C, D.

## Prior art the clone mode follows (expired)

- Xerox US 5,167,016 "Changing characters in an image" (Bagley, Kaplan, Hicks, Davies; priority
  1989-12-29; expired). Reuses a character's bitmap "obtained from the same text"; no generated
  font; only the affected word/line is rebuilt; positions relative to the word baseline;
  inter-word spacing adjusted.
- Xerox US 5,548,700 "Editing text in an image" (Bagley, Kopec; priority 1989-12-29; expired).
  Character-size arrays cut from the scanned image via connected components; no recognition
  required; per-component bounding box and baseline offset; spacing by gap threshold.
- Both are cited by the Adobe patent itself.

## Other checked

- ABBYY RU2642409C1 "Edit text on the document image" → US20180089157A1 **abandoned** (2019).

## Guardrails (keep the design-around intact)

1. No code path builds a font program (TTF/OTF/CFF/CID/Type3) or vector outlines from document glyphs.
2. Clone sources are looked up at edit time from the current page image; no persistent
   per-document glyph library is saved or embedded.
3. Nothing outside the permitted edit region (`EditPlan.permitted`: the target run plus any
   integer-shifted same-line neighbours moved by rigid transplant) is replaced; other lines,
   adjacent columns and sibling pages are untouched, and the document is never converted into
   "text in a synthesized font".
4. The hidden/searchable text layer embeds only a `fontTools` subset (`fonts.subset_font`) of
   the stock Helvetica (`Font("helv")`) or stock Droid Sans Fallback (`Font("korea")`) face,
   preserving the stock face's exact glyph outlines and metrics and never containing
   document-derived glyphs.
5. Clone mode lives behind the separate "edit printed content" mode (logged, history on).

Any change touching these rules needs a design review.

## Implementation (`src/pdf_patch/clone_edit.py`)

Mapping from each guardrail to the implementation and regression tests (`tests/test_clone_edit.py`, `tests/test_scan_gate_r40.py`, `tests/test_scan_e2e.py`, `tests/test_patent_hidden_subset.py`):

| Guardrail | Implementation | Verification |
|---|---|---|
| 1. No font program, outlines, or Type3 font built from document glyphs | `clone_edit.py` does not import `fontTools` (`fontTools` is used only in `fonts.subset_font` on stock/bundled font files) and never emits Type3/TTF/OTF/CFF/CID font streams from document ink. `_segment_glyph` extracts only an ephemeral raster alpha matte (`np.ndarray`) via connected components; missing characters fall back to raster rendering via `fonts.resolve` (`_render_fallback_glyph`), never outline synthesis. | `test_patent_guardrails_no_synthesized_font_or_glyph_library` and `tests/test_scan_e2e.py` assert `fontTools` is not imported by `clone_edit`, zero `/Type3` fonts exist, and no new `/FontFile*` streams appear except the stock hidden-text font subsets. |
| 2. Edit-time lookup from current page image; no persistent glyph library | `_edit_printed_doc` builds `_text_layer_chars` / `_ocr_chars`, `uimg_by_xref`, and `seg_memo` strictly as local variables inside a single edit call; `GateInput` / `Window` / `EditPlan` are popped per operation inside `session.apply` and never outlive the edit. Nothing is cached across calls, written to sidecar files, or attached to the PDF. | `test_patent_guardrails_no_synthesized_font_or_glyph_library` verifies `embfile_count()` is unchanged and no glyph-library objects or files are persisted; `test_height_tolerance_and_nearest_selection` verifies per-edit ±10% height filtering and nearest-occurrence lookup on the current page. |
| 3. Region-local pixel edit only; nothing outside the permitted region replaced | Rigid transplant moves same-line neighbour components by an integer shift, so the affected pixel support (`EditPlan.permitted`) is strictly the target run plus any integer-shifted same-line neighbours — never touching pixels outside `EditPlan.permitted` and never carrying into other lines or adjacent columns. Page images are written back in place via `overlay.reencode_for_page` (cloning per page if shared). | `scancheck.check`'s plan-support and exterior invariants (`test_patent_guardrail3_permitted_includes_same_line_moved_neighbours_only`, `test_plan_permitted_and_cluster_masks_validated_against_source`, and `test_inject_one_changed_exterior_pixel_yields_exterior_failure` in `tests/test_scan_gate_r40.py`), `test_e2e_guardrail3_other_lines_and_columns_untouched` (`tests/test_scan_e2e.py`), and `_assert_edit_invariants` (`tests/test_clone_edit.py`) assert zero exterior pixel diff on lossless scans and within untouched-control DCT bounds on JPEG scans, and verify other lines, adjacent columns, and sibling pages are untouched. |
| 4. Hidden/searchable text uses stock font subsets only | Searchable text is written solely via `overlay.write_upright_text` / `overlay.insert_hidden_text` / `overlay.swap_hidden_text`, which embed a `fontTools` subset of stock Helvetica (`fonts.subset_font("helv", text)` wrapping `pymupdf.Font("helv")`) for ASCII text or `fonts.subset_font("korea", text)` (`Droid Sans Fallback Regular`) for CJK text — never document-derived glyphs. Original document fonts are untouched. | `tests/test_patent_hidden_subset.py` asserts every included glyph's outline contours and advance/vertical metrics in the subset and in saved PDFs equal the stock face; `tests/test_scan_e2e.py` and `test_patent_guardrails_no_synthesized_font_or_glyph_library` assert every newly added `/FontFile*` belongs strictly to `/Helvetica` or `/Droid Sans Fallback Regular` and every original PDF font object/stream is byte-identical. |
| 5. Separate `edit-printed` mode; mandatory XMP log and incremental history | Exposed only via `clone_edit.edit_printed` and CLI subcommand `pdf-patch edit-printed` (never in default `fill` or `edit`). `provenance.write_log` unconditionally records `mode="edit-printed"` (page, rect, timestamp, tool version — no old/new strings), and `edit_printed` unconditionally writes via `overlay.open_copy` + `overlay.save_incremental` with no option to disable logging or history. | `_assert_edit_invariants` and `test_cli_edit_printed_subcommand` assert `<pdfpatch:mode>edit-printed</pdfpatch:mode>` in XMP (with only allowed metadata tags) and `dst.read_bytes().startswith(src.read_bytes())`; `test_rejects_native_text_and_invalid_inputs` confirms native text is rejected. |
