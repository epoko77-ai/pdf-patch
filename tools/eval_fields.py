"""Precision/recall of field detection against *.fields.json ground truth.

usage: python tools/eval_fields.py corpus/forms
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict

import pymupdf

from pdf_patch.fields import detect_fields


def overlap(a, b) -> float:
    ra, rb = pymupdf.Rect(a), pymupdf.Rect(b)
    inter = ra & rb
    if inter.is_empty:
        return 0.0
    ia = inter.width * inter.height
    return ia / min(ra.width * ra.height, rb.width * rb.height)


def main() -> None:
    d = sys.argv[1]
    totals = defaultdict(lambda: [0, 0, 0])
    timings = []
    for f in sorted(os.listdir(d)):
        if not f.endswith(".pdf"):
            continue
        with open(os.path.join(d, f[:-4] + ".fields.json")) as fh:
            truth = json.load(fh)
        with pymupdf.open(os.path.join(d, f)) as doc:
            start = time.perf_counter()
            det = detect_fields(doc, 0)
            timings.append(time.perf_counter() - start)
        used = set()
        tp, misses = 0, []
        for t in truth:
            best = max(((overlap(t["rect"], x.rect), i) for i, x in enumerate(det) if i not in used and x.kind == t["kind"]), default=(0, -1))
            if best[0] >= 0.6:
                used.add(best[1])
                tp += 1
            else:
                misses.append(f"{t['kind']}:{t['label']}")
        fps = [f"{x.kind}:{x.label or '?'}" for i, x in enumerate(det) if i not in used]
        variant = next((v for v in ("jpeg300-ocr", "jpeg300", "ccitt200") if f.endswith(v + ".pdf")), "native")
        counts = totals[variant]
        counts[0] += tp
        counts[1] += len(fps)
        counts[2] += len(misses)
        print(f"{f:<30} truth {len(truth):>2}  found {tp:>2}  missed {misses}  extra {fps}")
    for name, (tp, fp, fn) in sorted(totals.items()):
        print(f"{name:12} TP {tp:3}  FP {fp:3}  FN {fn:3}"
              f"  precision {tp / max(1, tp + fp):.3f}  recall {tp / max(1, tp + fn):.3f}")
    tp, fp, fn = map(sum, zip(*totals.values())) if totals else (0, 0, 0)
    print(f"\nprecision {tp / max(1, tp + fp):.2f}  recall {tp / max(1, tp + fn):.2f}"
          f"  max {max(timings, default=0):.3f} s/page")


if __name__ == "__main__":
    main()
