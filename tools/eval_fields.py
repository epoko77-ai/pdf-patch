"""Precision/recall of field detection against *.fields.json ground truth.

Exact label accuracy counts matched fields with a nonempty reference label.
usage: python -I tools/eval_fields.py corpus/scanned-forms [--ocr]
"""

from __future__ import annotations

import argparse
import json
import os
import re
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("--ocr", action="store_true", help="recognize words on image-only scans")
    args = parser.parse_args()
    d = args.directory
    if args.ocr:
        try:
            from pdf_patch.ocr import available
        except ImportError:
            ready = False
        else:
            ready = available()
        print("Local OCR:", "available" if ready else "unavailable (ink-only fallback)")
    totals = defaultdict(lambda: [0, 0, 0, 0, 0])
    slowest = defaultdict(float)
    for f in sorted(os.listdir(d)):
        if not f.endswith(".pdf"):
            continue
        match = re.search(r"(?:^|-)((?:ccitt|fax|jpeg)\d[\w-]*)\.pdf$", f)
        variant = match[1] if match else "native"
        with open(os.path.join(d, f[:-4] + ".fields.json"), encoding="utf-8") as fh:
            truth = json.load(fh)
        with pymupdf.open(os.path.join(d, f)) as doc:
            start = time.perf_counter()
            det = detect_fields(doc, 0, ocr=args.ocr)
            slowest[variant] = max(slowest[variant], time.perf_counter() - start)
        used = set()
        tp, labeled, exact = 0, 0, 0
        misses = []
        for t in truth:
            best = max(((overlap(t["rect"], x.rect), i) for i, x in enumerate(det) if i not in used and x.kind == t["kind"]), default=(0, -1))
            if best[0] >= 0.6:
                used.add(best[1])
                tp += 1
                if t["label"]:
                    labeled += 1
                    exact += det[best[1]].label == t["label"]
            else:
                misses.append(f"{t['kind']}:{t['label']}")
        fps = [f"{x.kind}:{x.label or '?'}" for i, x in enumerate(det) if i not in used]
        counts = totals[variant]
        counts[0] += tp
        counts[1] += len(fps)
        counts[2] += len(misses)
        counts[3] += exact
        counts[4] += labeled
        print(f"{f:<30} truth {len(truth):>2}  found {tp:>2}  missed {misses}  extra {fps}")
    for name, (tp, fp, fn, exact, labeled) in sorted(totals.items()):
        accuracy = f"{exact/labeled:.3f}" if labeled else "n/a"
        print(f"{name:12} TP {tp:3}  FP {fp:3}  FN {fn:3}"
              f"  precision {tp / max(1, tp + fp):.3f}  recall {tp / max(1, tp + fn):.3f}"
              f"  exact label {exact}/{labeled} ({accuracy})  max {slowest[name]:.3f} s/page")
    tp, fp, fn = (sum(c[i] for c in totals.values()) for i in range(3))
    print(f"\nprecision {tp / max(1, tp + fp):.2f}  recall {tp / max(1, tp + fn):.2f}"
          f"  max {max(slowest.values(), default=0):.3f} s/page")


if __name__ == "__main__":
    main()
