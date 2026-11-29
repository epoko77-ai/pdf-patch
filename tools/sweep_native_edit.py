"""Edit the first three decimal-bearing words on each Korean form's first page.

Run with .venv/bin/python -I tools/sweep_native_edit.py [corpus/raw].
"""

from __future__ import annotations

import argparse
import re
from collections import Counter
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pymupdf

from pdf_patch.inspector import text_spans
from pdf_patch.native_edit import edit_text


def _over_half(box, region):
    return (box & region).get_area() > .5 * box.get_area()


def _words(page, rect):
    return Counter((w[4], *(round(n, 2) for n in w[:4])) for w in page.get_text("words")
                   if not _over_half(pymupdf.Rect(w[:4]), rect))


def _pixels(page):
    pix = page.get_pixmap(matrix=pymupdf.Matrix(2, 2))
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)


def verify(src, dst, rect, old, new):
    with pymupdf.open(src) as a, pymupdf.open(dst) as b:
        before, after = a[0], b[0]
        local = [w[4] for w in after.get_text("words") if _over_half(pymupdf.Rect(w[:4]), rect)]
        if new not in local:
            raise ValueError("replacement missing at selected location")
        if old in local:
            raise ValueError("old word still extracted at selected location")
        if _words(before, rect) != _words(after, rect):
            raise ValueError("neighbouring word text or position changed")
        changed = np.any(_pixels(before) != _pixels(after), axis=2)
        mask = ((rect + (-1, -1, 1, 1)) * before.rotation_matrix * 2).irect
        changed[max(0, mask.y0):mask.y1, max(0, mask.x0):mask.x1] = False
        if changed.any():
            raise ValueError(f"{changed.sum()} pixels changed outside the box at 144 dpi")
    with src.open("rb") as a, dst.open("rb") as b:
        while chunk := a.read(1 << 20):
            if b.read(len(chunk)) != chunk:
                raise ValueError("original byte prefix changed")


def cases(page):
    boxes = [s.bbox for s in text_spans(page) if s.visibility == "visible"]
    for word in page.get_text("words"):
        old = word[4]
        if not re.search(r"[0-9]", old):
            continue
        rect = pymupdf.Rect(word[:4])
        if any(rect.intersects(box) for box in boxes):
            new = re.sub(r"[0-9]", lambda m: str((int(m[0]) + 1) % 10), old, count=1)
            yield rect, old, new


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path, nargs="?", default=Path("corpus/raw"))
    args = ap.parse_args()
    pymupdf.TOOLS.mupdf_display_errors(False)
    counts = Counter()
    with TemporaryDirectory() as tmp:
        out = Path(tmp) / "edited.pdf"
        for src in sorted(args.root.glob("kr-form-*/*.pdf")):
            with pymupdf.open(src) as doc:
                sample = list(islice(cases(doc[0]), 3))
            if not sample:
                print(f"{src.stem}  skip (no visible first-page word with a decimal digit)")
            for rect, old, new in sample:
                strategy = "edit"
                try:
                    report = edit_text(str(src), str(out), 1, rect, new)
                    strategy = report["strategy"]
                    verify(src, out, rect, old, new)
                    counts[strategy] += 1
                    print(f"{src.stem}  {old} -> {new}  {strategy}")
                except Exception as exc:
                    counts["failed"] += 1
                    print(f"{src.stem}  {old} -> {new}  FAILED ({strategy}: {exc})")
    print(dict(counts))
    return int(bool(counts["failed"]))


if __name__ == "__main__":
    raise SystemExit(main())
