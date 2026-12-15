"""Build assets/fonts/font_catalog.json.xz: fingerprints of pinned free Korean faces.

Each source in tools/font_catalog_sources.json names an immutable Git blob.
The builder downloads it (or reads --cache), records its SHA-256 and renders
the glyph fingerprints the app compares with printed text.

    .venv/bin/python -I tools/make_font_catalog.py --cache /path/to/blob-cache
"""

from __future__ import annotations

import argparse
import hashlib
import json
import lzma
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pdf_patch import font_catalog  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path(tempfile.gettempdir()) / "pdf-patch-font-blobs")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    sources = json.loads((ROOT / "tools/font_catalog_sources.json").read_text(encoding="utf-8"))
    faces = []
    for source in sources:
        blob = args.cache / source["blob"]
        if not blob.is_file():
            data = _download(source)
            blob.write_bytes(data)
        data = blob.read_bytes()
        if hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() != source["blob"]:
            raise SystemExit(f"{source['path']}: cached blob does not match its pinned Git blob id")
        if len(data) != source["size"]:
            raise SystemExit(f"{source['path']}: size {len(data)} != {source['size']}")
        sha = hashlib.sha256(data).hexdigest()
        for weight in source["weights"]:
            prints = font_catalog.face_prints(str(blob), 0, weight if source["variable"] else None)
            if len(prints) < 8:
                print("skip", source["path"], weight, "too few glyphs", file=sys.stderr)
                continue
            faces.append({k: source[k] for k in ("family", "category", "license", "repo", "ref", "path", "blob",
                                                 "size", "variable")}
                         | {"weight": weight, "sha256": sha, "glyphs": font_catalog.encode(prints)})
            print(source["family"], weight, len(prints))
    body = json.dumps({"version": 1, "sample": font_catalog.SAMPLE, "faces": faces},
                      ensure_ascii=False, separators=(",", ":")).encode()
    font_catalog.CATALOG.write_bytes(lzma.compress(body, preset=9 | lzma.PRESET_EXTREME))
    print(len(faces), "faces,", font_catalog.CATALOG.stat().st_size, "bytes")


def _download(source: dict) -> bytes:
    import urllib.request

    data = font_catalog.download(source)
    if hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() != source["blob"]:
        raise SystemExit(f"{source['path']}: content does not match its Git blob id")
    return data


if __name__ == "__main__":
    main()
