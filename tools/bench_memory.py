"""Cold-process peak RSS and wall time on kr-form-01 and its two simulated scans.

Run with the project's Python: python -I tools/bench_memory.py [--corpus corpus].
The fill worker also prepares the populated scan for the independent erase+fill worker.
"""

from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

_INPUTS = ("raw/kr-form-01/kr-form-01.pdf", "scanned-forms/kr-form-01-jpeg300.pdf",
           "scanned-forms/kr-form-01-ccitt200.pdf")
_STEPS = ("detect", "fill-5", "erase+fill", "native-edit", "ocr")


def _work(step: str, src: Path, folder: Path) -> str:
    import pymupdf

    if step == "native-edit":
        from pdf_patch.native_edit import edit_text

        with pymupdf.open(src) as doc:
            rect = doc[0].search_for("업무처리")[0]
        edit_text(str(src), str(folder / "edited.pdf"), 1, rect, "처리업무")
        return "1 replacement"
    if step == "ocr":
        from pdf_patch import ocr

        if not ocr.available():
            return "unavailable"
        with pymupdf.open(src) as doc:
            words = ocr.page_words(doc[0])
        if not words:
            raise RuntimeError("OCR returned no words")
        return f"{len(words)} words"

    from pdf_patch.fields import detect_fields

    with pymupdf.open(src) as doc:
        fields = detect_fields(doc, 0)
    if step == "detect":
        return f"{len(fields)} fields"

    from pdf_patch.fill import fill

    cells = [f for f in fields if f.kind == "cell"][:5]
    if len(cells) != 5:
        raise RuntimeError("expected at least five cells")
    values = ("홍길동", "01012345678", "서울특별시", "02-123-4567", "2026.11.29")
    populated = folder / "filled.pdf"
    if step == "erase+fill":
        values = ("김민수", "01087654321", "부산광역시", "02-765-4321", "2026.12.01")
    entries = dict(zip((f.id for f in cells), values))
    if step == "fill-5":
        reports = fill(str(src), str(populated), entries, fields)
    else:
        reports = fill(str(populated), str(folder / "corrected.pdf"), entries, fields, erase=set(entries))
    if len(reports) != 5 or any(r.get("mode") not in {"raster", "vector"} for r in reports):
        raise RuntimeError(f"unexpected write result: {reports}")
    return "5 cells"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("corpus"))
    parser.add_argument("--worker", choices=_STEPS, help=argparse.SUPPRESS)
    parser.add_argument("--src", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--folder", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        result = _work(args.worker, args.src, args.folder)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Darwin reports bytes, Linux reports KiB.
        if sys.platform != "darwin":
            rss *= 1024
        print(json.dumps([rss / 1_000_000, result]))
        return

    print(f"{'input':<22} {'operation':<12} {'peak MB':>8} {'wall s':>8}  result", flush=True)
    for filename in _INPUTS:
        path = args.corpus / filename
        native = filename == _INPUTS[0]
        with tempfile.TemporaryDirectory() as folder:
            for step in _STEPS:
                if (native and step == "erase+fill") or (not native and step == "native-edit"):
                    print(f"{path.stem:<22} {step:<12} {'—':>8} {'—':>8}  inapplicable", flush=True)
                    continue
                start = time.perf_counter()
                output = subprocess.check_output(
                    [sys.executable, "-I", __file__, "--worker", step, "--src", path, "--folder", folder],
                    text=True,
                )
                seconds = time.perf_counter() - start
                mb, result = json.loads(output.strip().splitlines()[-1])
                if result == "unavailable":
                    print(f"{path.stem:<22} {step:<12} {'—':>8} {'—':>8}  OCR unavailable", flush=True)
                else:
                    print(f"{path.stem:<22} {step:<12} {mb:8.1f} {seconds:8.2f}  {result}", flush=True)


if __name__ == "__main__":
    main()
