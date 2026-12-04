# Scan editing — first principles and target architecture (2026-12-03)

## Why the last 15 rounds plateaued (~49 % of scan actions under the fidelity oracle)
1. **Open-loop heuristics.** Each edit guesses a font, size, weight and erase box once and writes the result. Nothing checks the
   output before it is saved, so every new document class needs a new special case (bilevel, MRC, dark slides, handwriting…).
2. **Three different measurements of "the style of this line".** The engine, the UI path (desktop handler / web worker) and the oracle
   each estimate size, stroke, colour and baseline their own way (OCR boxes, hidden layer, editor rect, pixel runs). Rounds were
   wasted on disagreements between them (engine "90 %" vs live UI 49 %; cold click vs prepared reference).
3. **Text boxes are treated as truth.** OCR/hidden-layer boxes drift several points from the ink; erasing and cloning from boxes
   leaves residue and cuts glyphs.
4. **Rendered glyphs are clean vectors pasted onto a degraded scan.** A scan is ink that went through blur, thresholding, noise and
   compression. A crisp font glyph never matches its stroke/edge statistics, so weight and height tuning keeps missing.

## Principles
P1. **Model the page as layers**: background (paper texture/colour/pattern), ink (strokes with colour + anti-aliasing), and other
    marks (rules, images). An edit = remove the target's ink, reconstruct the background beneath it, add new ink in the same style.
P2. **Pixels are the ground truth; text layers only tell us *what* is written.** Every geometric decision (erase mask, baseline,
    x-height, cap height, stroke, colour, column, free space, alignment) comes from the image.
P3. **One style model, measured once, used everywhere.** `LineStyle` = {baseline, x-height, cap height, ascender/descender,
    stroke width (by orientation), ink colour, bilevel vs grey, edge blur σ, noise, slant, tracking, alignment, column bounds}.
    The same function serves single, long, blank, both editions, the CLI and the harness controller. Cold click == warm click.
P4. **Reuse before synthesis.** The best replacement glyph is the same character already printed in the same style in this document
    (glyph atlas per style cluster). Synthesize only missing characters: pick the font whose rendered metrics best match the atlas,
    then **pass it through the measured degradation** (scale → blur σ → threshold/quantise for bilevel → noise → colour) so the
    synthetic glyph has the scan's stroke/edge statistics.
P5. **Erase by ink mask, not by box**: hysteresis mask (core ink + anti-aliased fringe), split from neighbours by connected
    components and column/line bounds, then texture-aware inpainting (exemplar/patch based) inside the dilated mask only.
P6. **Closed loop.** After composing, the product measures its own result with the same metrics family the oracle uses (height per
    glyph class, stroke, colour ΔE, baseline, residual ink, exterior change). If out of tolerance it adjusts (weight, size, position,
    erase dilation) and retries a bounded number of times; if still out, it tells the user precisely why instead of writing a bad edit.
    The oracle keeps its own independent implementation (tools/acceptance/fidelity.py) so the two cross-check each other.
P7. **Layout from the line model**: growth direction from alignment (left/right/centre), free space from the background model,
    neighbours/page furniture protected, same-line rule for scans.

## Target modules (src/pdf_patch/)
- `scanstyle.py` — page raster cache, background model, ink mask, line/word segmentation, `measure_line_style(...)`,
  `blank_reference(...)` (pixel-based, < 150 ms), style clustering.
- `glyphatlas.py` — harvest segmented glyphs per style cluster (char from OCR/hidden layer, geometry from pixels), lookup by char.
- `glyphsynth.py` — font matching against atlas metrics; render + degradation pipeline matched to `LineStyle`.
- `inpaint.py` — mask dilation + texture-aware fill; residual check.
- `scancompose.py` — plan (placement/growth/condense), compose, self-measure, adjust loop; returns edit report with metrics.
- `clone_edit.py` becomes a thin adapter over these; ui.py / session.py / web worker call only `scancompose`.

## Migration (each phase verified by the coordinator's live Chrome sweep in a worktree before merge; no regressions allowed)
A. `scanstyle.py` + shared use in all paths (blank first), self-measurement in reports.  (Astra)
B. `inpaint.py` ink-mask eraser replacing box erase for single/long.                     (Neon)
C. `glyphatlas.py` + `glyphsynth.py` with degradation matching.                           (Neon)
D. `scancompose.py` closed loop + layout rules; retire special cases that the loop makes redundant. (Astra)
