"""Compare saved scan fills with same-row print, before and after ink calibration.

Run python -I tools/eval_ink.py [PDF or corpus directory ...] [--details].
The OCR companion supplies label *coordinates* in all three variants. Measurements
use the actual input and output pixels at scan resolution. P2 is the second gray
percentile in a tight glyph box. Width is the mean half-contrast stroke width.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import nullcontext
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import cv2
import numpy as np
import pymupdf

import pdf_patch.fill as raster
from pdf_patch.fields import Field, detect_fields, infer_style_at
from pdf_patch.geometry import placements, rect_to_displayed

VALUES = ("홍길동", "123456", "서울시", "02-3456", "2026.11")


def _gray(page: pymupdf.Page, box: pymupdf.Rect, matrix: pymupdf.Matrix) -> np.ndarray:
    pix = page.get_pixmap(clip=box, matrix=matrix, colorspace=pymupdf.csGRAY, annots=False)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)


def ink_metrics(gray: np.ndarray, original: np.ndarray | None = None) -> tuple[float, float]:
    """Measure a printed word or isolate newly written ink from the original cell."""
    paper = float(np.percentile(gray if original is None else original, 85))
    if original is not None:
        # Drop pre-existing print and rules, even if they cross the field box.
        changed = original.astype(np.int16) - gray > 20
        support = cv2.dilate(changed.astype(np.uint8), np.ones((3, 3), np.uint8))
        gray = np.where(support, gray, round(paper)).astype(np.uint8)
    mask = (gray < paper - 30).astype(np.uint8)
    x, y, w, h = cv2.boundingRect(mask)
    if w == 0 or h == 0:
        raise ValueError("no measurable glyphs")
    crop = gray[y:y + h, x:x + w]
    dark = float(np.percentile(crop, 2))
    return dark, raster._stroke_width(paper - crop.astype(np.float32), paper - dark)


def _companion(src: Path) -> Path:
    stem = src.stem.removesuffix("-ocr").rsplit("-", 1)[0]
    if not stem.startswith("kr-form-"):  # Synthetic form04 is the OCR companion.
        stem = "form04-" + stem.split("-", 1)[1]
    return src.with_name(stem + "-jpeg300-ocr.pdf")


def _fields(page: pymupdf.Page, truth: list[dict]) -> list[tuple[Field, dict]]:
    detected = detect_fields(page.parent, page.number)
    chosen = sorted(truth, key=lambda t: (t["kind"] != "cell", t["kind"] == "checkbox"))[:5]
    result = []
    for t in chosen:
        box = pymupdf.Rect(t["rect"])

        def overlap(field: Field) -> float:
            other = pymupdf.Rect(field.rect)
            return abs(box & other) / abs(box | other) if field.kind == t["kind"] else 0

        best = max(detected, key=overlap, default=None)
        if best is not None and overlap(best) > 0.4:
            detected.remove(best)
        else:
            # Separate detection misses from fill quality. Use free-placement style
            # inference on the known blank and the original form's field geometry.
            center = (box.tl + box.br) / 2
            fid = "truth-" + t["id"]
            best = Field(fid, 1, t["kind"], t["rect"], style=infer_style_at(page.parent, 0, center, fid).style)
        result.append((best, t))
    return result


def _label_box(entry: dict, ocr_truth: dict, words: list, page: pymupdf.Page) -> pymupdf.Rect:
    reference = rect_to_displayed(page, ocr_truth["rect"])
    actual = rect_to_displayed(page, entry["rect"])
    # Re-register the companion locally (the fax crop has a different scan skew).
    delta = ((actual.tl + actual.br) - (reference.tl + reference.br)) / 2
    label = entry["label"].replace(" ", "")

    def score(word: tuple) -> float:
        box, text = word
        cy = (box.y0 + box.y1) / 2
        dy = max(reference.y0 - cy, cy - reference.y1, 0)
        dx = max(reference.x0 - box.x1, box.x0 - reference.x1, 0)
        return 5 * dy + dx + (0 if box.x1 <= reference.x0 + 2 else 8) - (25 if text == label else 0)

    box = min(words, key=score)[0]
    return (box + (delta.x, delta.y, delta.x, delta.y)) & page.rect


def evaluate(src: Path, folder: Path) -> tuple[list[tuple], int, int]:
    truth = json.loads(src.with_suffix(".fields.json").read_text(encoding="utf-8"))
    companion = _companion(src)
    ocr_truth = {t["id"]: t for t in json.loads(companion.with_suffix(".fields.json").read_text(encoding="utf-8"))}
    with pymupdf.open(companion) as ocr:
        pg = ocr[0]
        words = [(rect_to_displayed(pg, w[:4]), w[4]) for w in pg.get_text("words")]
    results = []
    with pymupdf.open(src) as doc:
        page = doc[0]
        selected = _fields(page, truth)
        fields = [f for f, _ in selected]
        values = {f.id: "v" if f.kind == "checkbox" else VALUES[i] for i, f in enumerate(fields)}
        image = placements(page)[0]
        dpi = image.dpi
        matrix = pymupdf.Matrix(dpi[0] / 72, dpi[1] / 72)
        probes = []
        for f, t in selected:
            if f.kind == "checkbox":
                continue  # Check marks have a different intended stroke weight.
            box = rect_to_displayed(page, f.rect)
            label = _label_box(t, ocr_truth[t["id"]], words, page)
            printed = ink_metrics(_gray(page, label, matrix))
            probes.append((f.id, box, printed, _gray(page, box, matrix)))
        for mode in ("before", "after"):
            dest = folder / (mode + ".pdf")
            # With no row measurement, the compositor takes the v0.2.0 path.
            baseline = patch.object(raster, "_row_ink", return_value=None) if mode == "before" else nullcontext()
            with baseline:
                raster.fill(str(src), str(dest), values.copy(), fields)
            with pymupdf.open(dest) as out:
                pg = out[0]
                for fid, box, (dark, width), original in probes:
                    value_dark, value_width = ink_metrics(_gray(pg, box, matrix), original)
                    results.append((mode, fid, abs(value_dark - dark), value_width / width))
    return results, len(fields), sum(f.id.startswith("truth-") for f in fields)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="*", default=[Path("corpus/scanned-forms"), Path("corpus/forms")])
    parser.add_argument("--details", action="store_true", help="also print each field and measurement")
    args = parser.parse_args()
    paths = sorted({src for path in args.paths for src in (path.glob("*.pdf") if path.is_dir() else [path])
                    if src.stem.endswith(("-jpeg300", "-jpeg300-ocr", "-ccitt200"))})
    if not paths:
        parser.error("no matching scan PDFs")
    groups = defaultdict(list)
    filled = recovered = 0
    with tempfile.TemporaryDirectory() as td:
        for src in paths:
            results, count, fallback = evaluate(src, Path(td))
            filled += count
            recovered += fallback
            tag = "jpeg300-ocr" if src.stem.endswith("-ocr") else src.stem.split("-")[-1]
            group = f"{src.parent.name}/{tag}"
            groups[group].extend(results)
            groups["ALL"].extend(results)
            if args.details:
                for mode, fid, gap, ratio in results:
                    print(f"{src.stem:30} {fid:14} {mode:6} {gap:7.1f} {ratio:6.2f}")
    print(f"{len(paths)} PDFs, {filled} filled fields per pass ({recovered} from truth geometry).")
    print("Group                         mode    text  median |ΔP2|  median width ratio  widths in [0.8,1.25]")
    for group in sorted(groups, key=lambda k: (k == "ALL", k)):
        for mode in ("before", "after"):
            data = [(gap, width) for m, _, gap, width in groups[group] if m == mode]
            gaps, widths = np.array(data).T
            hits = np.count_nonzero((widths >= 0.8) & (widths <= 1.25))
            print(f"{group:28}  {mode:6} {len(data):4}  {np.median(gaps):11.1f}  {np.median(widths):18.2f}  {hits}/{len(data)}")


if __name__ == "__main__":
    main()
