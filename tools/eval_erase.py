"""Compare fill-then-erase with the original synthetic scan.

MAE and PSNR cover the entire field. Rule retention counts samples that remain
ink and stay within 10 gray levels of the reference. Grain compares detrended paper at the
added strokes with clean paper 5–20 pixels away. The 1-bit scans have no grain.

Usage: python -I tools/eval_erase.py [corpus/forms]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pymupdf

from pdf_patch.erase import erase_region
from pdf_patch.fields import Field
from pdf_patch.fill import fill
from pdf_patch.geometry import placements
from pdf_patch.overlay import decode_pixels


def _grain(image: np.ndarray, paper: np.ndarray, sample: np.ndarray) -> float:
    """Measure local fluctuations without counting illumination changes as grain."""
    weight = paper.astype(np.float32)
    mean = cv2.blur(image * weight, (25, 25)) / np.maximum(cv2.blur(weight, (25, 25)), 1e-6)
    return float((image - mean)[sample].std())


def _metrics(blank: np.ndarray, filled: np.ndarray, erased: np.ndarray) -> dict:
    """The selected ground-truth cells contain only paper and table rules when blank."""
    blank, filled, erased = (a[..., 0].astype(np.float32) for a in (blank, filled, erased))
    rule = blank < 180
    diff = np.abs(erased - blank)
    mse = float(np.mean(diff ** 2))
    binary = np.all((blank == 0) | (blank == 255))
    # Define the overwritten footprint independently of the eraser. Omit rule halos.
    paper = cv2.erode((~rule).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    written = paper & (blank - filled > 30)
    if not written.any():
        raise ValueError("no added ink on reference paper")
    ratio = None
    if not binary:
        distance = cv2.distanceTransform((~written).astype(np.uint8), cv2.DIST_L2, 5)
        nearby = paper & (distance >= 5) & (distance <= 20) & (np.abs(filled - blank) <= 3)
        if not nearby.any() or (reference := _grain(blank, paper, nearby)) == 0:
            raise ValueError("no textured reference paper near entry")
        ratio = _grain(erased, paper, written) / reference
    # Verify a real overprint even on CCITT, where black on black cannot change a sample.
    added = (~rule) & (blank - filled > 30)
    above = np.zeros_like(rule)
    below = np.zeros_like(rule)
    for offset in range(1, 7):
        above[offset:] |= added[:-offset]
        below[:-offset] |= added[offset:]
    crossed = bool((above & rule & below).any())
    return dict(mae=float(diff.mean()), psnr=10 * np.log10(255**2 / mse) if mse else np.inf,
                rules=float(((diff[rule] <= 10) & (erased[rule] < 180)).mean()) if rule.any() else None, ratio=ratio,
                equal=float((diff == 0).mean()), written=int(written.sum()), crossed=crossed)


def evaluate(src: Path, dst: Path) -> bool:
    values = {"성명": "김하늘", "생년월일": "2001.03.15", "학교·학과": "작성 예시"}
    fields = [Field(**row) for row in json.loads(src.with_suffix(".fields.json").read_text(encoding="utf-8"))
              if row["label"] in values]
    by_label = {f.label: f for f in fields}
    cross = by_label["학교·학과"]
    border = cross.rect[3]
    cross.rect[3] += 6
    cross.style["baseline_y"] = border + 3  # draw through the bottom rule
    report = fill(str(src), str(dst), {by_label[k].id: v for k, v in values.items()}, fields=fields)
    if not all(r.get("mode") == "raster" for r in report):
        raise ValueError(f"expected raster fill: {report}")
    with pymupdf.open(src) as original, pymupdf.open(dst) as completed:
        p, = placements(original[0])
        q, = placements(completed[0])
        blank = decode_pixels(original, p.xref)
        filled = decode_pixels(completed, q.xref)
    erased = filled
    ok = True
    for field in fields:
        r = p.pixel_rect_for(pymupdf.Rect(field.rect))
        erased = erase_region(erased, (r.x0, r.y0, r.x1, r.y1))
        rect = np.s_[r.y0:r.y1, r.x0:r.x1]
        m = _metrics(blank[rect], filled[rect], erased[rect])
        rules, ratio = m["rules"], m["ratio"]
        passed = (rules is None or rules >= 0.98) and (
            m["equal"] >= 0.995 if ratio is None else m["mae"] <= 3 and 0.8 <= ratio <= 1.25)
        if field is cross and not m["crossed"]:
            raise ValueError("the test entry did not cross the horizontal rule")
        ok &= passed
        label = field.label + (" (across border)" if field is cross else "")
        rule_text = f"{rules:.2%}" if rules is not None else "n/a"
        grain_text = f"{ratio:.3f}" if ratio is not None else "n/a"
        print(f"{src.stem}  {label:<20}  {m['mae']:6.3f}  {m['psnr']:6.2f}  "
              f"{rule_text:>8}  {grain_text:>6}  {m['equal']:8.3%}  {m['written']:6}  "
              f"{'PASS' if passed else 'FAIL'}")
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path("corpus/forms"))
    args = parser.parse_args()
    print("Form and field                          MAE    PSNR     rules   grain     equal  ink px")
    with TemporaryDirectory() as tmp:
        results = [evaluate(args.directory / name, Path(tmp) / name)
                   for name in ("form02-scan-jpeg300.pdf", "form03-scan-ccitt200.pdf")]
    raise SystemExit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
