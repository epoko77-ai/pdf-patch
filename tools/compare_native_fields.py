"""Compare complete page-one field records with the saved native snapshot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pymupdf

from pdf_patch.fields import detect_fields


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path("out/codex/native_fields_baseline.json"))
    parser.add_argument("--corpus", type=Path, default=Path("corpus/raw"))
    args = parser.parse_args()
    expected = json.loads(args.baseline.read_text(encoding="utf-8"))
    paths = {p.stem: p for p in args.corpus.glob("kr-form-*/*.pdf")}
    changed = total = 0
    for name in sorted(expected.keys() | paths.keys()):
        if name not in expected or name not in paths:
            print(name, "missing snapshot" if name in paths else "missing PDF")
            changed += 1
            continue
        with pymupdf.open(paths[name]) as doc:
            actual = [f.to_dict() for f in detect_fields(doc, 0)]
        before = expected[name]
        total += len(before)
        if actual == before:
            continue
        changed += 1
        for i in range(max(len(actual), len(before))):
            old = before[i] if i < len(before) else {}
            new = actual[i] if i < len(actual) else {}
            for key in sorted(old.keys() | new.keys()):
                if old.get(key) != new.get(key):
                    print(f"{name} field {i + 1} {key}: {old.get(key)!r} -> {new.get(key)!r}")
    print(f"{len(paths)} PDFs, {total} snapshot fields, {changed} differing PDFs")
    return int(changed != 0)


if __name__ == "__main__":
    raise SystemExit(main())
