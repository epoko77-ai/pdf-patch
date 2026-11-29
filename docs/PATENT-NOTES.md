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
| C | generate an **editable version** by **replacing the set of original characters** with synthesized characters | none — original pixels untouched outside the edited field | none — only the edited region's pixels change |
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
3. Nothing outside the edited region is replaced; the document is never converted into
   "text in a synthesized font".
4. The hidden/searchable text layer uses standard fonts, never document-derived glyphs.
5. Clone mode lives behind the separate "edit printed content" mode (logged, history on).

Any change touching these rules needs a design review.

## Implementation (`src/pdf_patch/clone_edit.py`)

Mapping from each guardrail to the implementation and regression tests (`tests/test_clone_edit.py`):

| Guardrail | Implementation | Verification |
|---|---|---|
| 1. No font program, outlines, or Type3 font built from document glyphs | `clone_edit.py` does not import `fontTools` and never emits Type3/TTF/OTF/CFF/CID font streams. `_segment_glyph` extracts only an ephemeral raster alpha matte (`np.ndarray`) via connected components; missing characters fall back to raster rendering via `fonts.resolve` (`_render_fallback_glyph`), never outline synthesis. | `test_patent_guardrails_no_synthesized_font_or_glyph_library` asserts `fontTools` is not imported, zero `/Type3` fonts exist, and no new `/FontFile*` streams appear except the standard hidden-text font. |
| 2. Edit-time lookup from current page image; no persistent glyph library | `_edit_printed_doc` builds `_text_layer_chars` / `_ocr_chars`, `uimg_by_xref`, and `seg_memo` strictly as local variables inside a single edit call; all glyph bitmaps are discarded when the function returns. Nothing is cached across calls, written to sidecar files, or attached to the PDF. | `test_patent_guardrails_no_synthesized_font_or_glyph_library` verifies `embfile_count()` is unchanged and no glyph-library objects or files are persisted; `test_height_tolerance_and_nearest_selection` verifies per-edit ±10% height filtering and nearest-occurrence lookup on the current page. |
| 3. Region-local pixel edit only; nothing outside the region replaced | `_edit_printed_doc` calls `erase.erase_region` strictly on the selected region's pixel rectangle `(ux0, uy0, ux1, uy1)` (masked by `_quad_mask_in_pr` for oblique placements), clips `_composite_glyph` strictly to that rectangle, and writes back only the edited page image via `overlay.reencode_for_page` (which calls `overlay.reencode_in_place`, cloning per page if shared). | `_assert_edit_invariants` asserts exact 0 pixel diff outside the region on lossless scans (CCITT/ImageMask/Flate/MRC) and within matched-qtable JPEG tolerance on DCT scans; `test_length_change_and_overflow_stay_strictly_inside_rect` verifies even overflowing text never touches pixels outside `rect`; `test_shared_image_only_edits_selected_page` verifies sibling pages sharing an image are untouched. |
| 4. Hidden/searchable text uses standard fonts only | `_edit_printed_doc` updates searchable text solely via `overlay.swap_hidden_text` / `overlay.insert_hidden_text`, which embed only standard Helvetica (`Font("helv")`) or `subset_font("korea", text)` (`Droid Sans Fallback Regular`), never document-derived glyphs. Original document fonts are untouched. | `test_patent_guardrails_no_synthesized_font_or_glyph_library` asserts every newly added `/FontFile*` belongs strictly to `/Helvetica` or `/Droid Sans Fallback Regular`, and every original PDF font object/stream is byte-identical. |
| 5. Separate `edit-printed` mode; mandatory XMP log and incremental history | Exposed only via `clone_edit.edit_printed` and CLI subcommand `pdf-patch edit-printed` (never in default `fill` or `edit`). `provenance.write_log` unconditionally records `mode="edit-printed"` (page, rect, timestamp, tool version — no old/new strings), and `edit_printed` unconditionally writes via `overlay.open_copy` + `overlay.save_incremental` with no option to disable logging or history. | `_assert_edit_invariants` and `test_cli_edit_printed_subcommand` assert `<pdfpatch:mode>edit-printed</pdfpatch:mode>` in XMP (with only allowed metadata tags) and `dst.read_bytes().startswith(src.read_bytes())`; `test_rejects_native_text_and_invalid_inputs` confirms native text is rejected. |
