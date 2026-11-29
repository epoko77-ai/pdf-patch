"""Build the OFL regular faces for offline public forms. See assets/fonts/README.md."""

from __future__ import annotations

import argparse
import hashlib
import io
import lzma
import tempfile
import unicodedata
import urllib.request
from pathlib import Path

from fontTools import subset
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

ASSETS = Path(__file__).resolve().parents[1] / "src/pdf_patch/assets/fonts"
# Immutable google/fonts Git blob IDs, plus an independent SHA-256 of the raw bytes.
SOURCES = {
    "FormSerifKR": ("NotoSerifKR[wght].ttf", "cc85b383766708c9291f72baeeab05760774f492",
                    "11f8d5de6f1b79195efba3828aaa2ec95c1178f5ae976fb23c8d53250a9938f3"),
    "FormSansKR": ("NotoSansKR[wght].ttf", "b386890ba945e1f39448a6b59f20c5d194f58808",
                   "194018e6b2b293a7964f037b25c0249ce1418bc9ab3c971060a03aa57861e252"),
    "FormLatin": ("EBGaramond[wght].ttf", "52d34b86ec20977f222ce37e8158e6b3002c0a31",
                  "ef9512f92f6d579e5dc75af59a5a4b1b8b47d2eda89e00b954d44520e5369027"),
    "FormSymbols": ("Spectral-Regular.ttf", "25a6c47f8050e4ea3c9713a02a4843a8d6c503d5",
                    "c89021dc20720c8d0dcf40b0b2f6e00c13665fa8041717f581396f51b8c78f5d"),
}


def repertoire() -> set[int]:
    """Printable ranges plus the exact 52 rows of KS X 1001 Hanja (including aliases)."""
    chars = {ord(bytes((row, col)).decode("euc_kr"))
             for row in range(0xCA, 0xFE) for col in range(0xA1, 0xFF)}
    for start, end in [(0x20, 0x7F), (0xA0, 0x250), (0x1EA0, 0x1EFA), (0xAC00, 0xD7A4),
                       (0x2460, 0x2488), (0x3260, 0x326E)]:
        chars.update(range(start, end))
    chars.update(map(ord, "㈜㉿㎡㎥㎏℃「」『』※…·○●□■☐☑✓∼～₩“”‘’–—"))
    return chars


def source_data(face: str, directory: Path | None) -> bytes:
    name, blob, checksum = SOURCES[face]
    if directory is None:
        url = "https://api.github.com/repos/google/fonts/git/blobs/" + blob
        request = urllib.request.Request(url, headers={"Accept": "application/vnd.github.raw+json"})
        with urllib.request.urlopen(request, timeout=90) as response:
            data = response.read()
    else:
        data = (directory / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != checksum:
        raise ValueError(f"source SHA-256 mismatch for {name}")
    return data


def build(face: str, source: bytes, wanted: set[int], destination: Path) -> set[int]:
    with TTFont(io.BytesIO(source), recalcTimestamp=False) as font:
        # Noto encodes some KS compatibility ideographs only at their canonical scalar.
        # Retain the original spelling in the cmap even for those Korean readings.
        cmap = font.getBestCmap()
        for code in sorted(wanted - cmap.keys()):
            if 0xF900 <= code <= 0xFAFF:
                canonical = ord(unicodedata.normalize("NFC", chr(code)))
                if canonical in cmap:
                    for table in font["cmap"].tables:
                        if table.isUnicode() and table.format in (4, 12):
                            table.cmap[code] = cmap[canonical]

        opts = subset.Options()
        opts.hinting = False
        opts.layout_features = []
        opts.notdef_outline = True
        opts.drop_tables += ["BASE", "vhea", "vmtx", "GDEF", "GPOS", "GSUB", "STAT"]
        opts.name_IDs += [13, 14]  # keep the embedded licence
        keep = subset.Subsetter(opts)
        keep.populate(unicodes=wanted)
        keep.subset(font)
        if "fvar" in font:
            instantiateVariableFont(font, {"wght": 400}, inplace=True)
        # Give our modified static fonts their own family / PostScript names.
        names = font["name"]
        for key in (1, 2, 3, 4, 6, 16, 17, 25):
            names.removeNames(nameID=key)
        for key, value in {1: face, 2: "Regular", 3: face + "-Regular", 4: face + " Regular",
                           6: face + "-Regular"}.items():
            names.setName(value, key, 3, 1, 0x409)
        buf = io.BytesIO()
        font.save(buf)
        payload = lzma.compress(buf.getvalue())
        (destination / (face + ".ttf.xz")).write_bytes(payload)
        print(f"{face:12} {len(payload):9,d} bytes  {hashlib.sha256(payload).hexdigest()}")
        return set(font.getBestCmap())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--source-dir", type=Path, help="directory containing the four pinned upstream files")
    source.add_argument("--download", action="store_true", help="fetch the four pinned blobs from google/fonts")
    parser.add_argument("--output", type=Path, default=ASSETS)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    required = repertoire()
    missing = required.copy()
    with tempfile.TemporaryDirectory(dir=args.output) as tmp:
        staged = Path(tmp)
        for face in SOURCES:
            # Both Korean faces include the full requested repertoire available upstream.
            # The Latin and symbol faces contain only remaining gaps.
            wanted = required if face in ("FormSerifKR", "FormSansKR") else missing
            covered = build(face, source_data(face, args.source_dir), wanted, staged)
            missing -= covered
        if missing:
            raise ValueError(f"missing required glyphs: {sorted(map(hex, missing))}")
        for path in staged.iterdir():
            path.replace(args.output / path.name)


if __name__ == "__main__":
    main()
