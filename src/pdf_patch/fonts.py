"""Resolve the font to type with: the form's own font if installed, else a same-class fallback."""

from __future__ import annotations

import os
import sys
from functools import lru_cache

# font name hints -> candidate files, most faithful first (Windows names, Hancom, macOS, OFL)
SERIF_FILES = ["batang.ttc", "HANBatang.ttf", "HBATANG.TTF", "H2MJRE.TTF", "HMKMMAG.TTF",
               "NanumMyeongjo.ttc", "NanumMyeongjo.ttf", "NanumMyeongjo-Regular.ttf",
               "NotoSerifKR-Regular.otf", "NotoSerifKR-Regular.ttf", "DD5-NotoSerifKR-Regular.ttf",
               "AppleMyungjo.ttf"]
SANS_FILES = ["malgun.ttf", "gulim.ttc", "HANDotum.ttf", "HDOTUM.TTF", "H2GTRM.TTF",
              "NanumGothic.ttc", "NanumGothic.ttf", "NanumGothic-Regular.ttf",
              "NotoSansKR-Regular.otf", "NotoSansKR-Regular.ttf", "AppleSDGothicNeo.ttc", "AppleGothic.ttf"]
NAME_FILES = {
    "batang": ["batang.ttc"], "바탕": ["batang.ttc"], "gungsuh": ["batang.ttc"], "궁서": ["batang.ttc"],
    "haansoft batang": ["HANBatang.ttf", "batang.ttc"], "함초롬바탕": ["HANBatang.ttf"], "hcr batang": ["HANBatang.ttf"],
    "휴먼명조": ["HMKMMAG.TTF"],
    "dotum": ["gulim.ttc"], "돋움": ["gulim.ttc"], "gulim": ["gulim.ttc"], "굴림": ["gulim.ttc"],
    "malgun": ["malgun.ttf"], "맑은": ["malgun.ttf"],
    "haansoft dotum": ["HANDotum.ttf", "gulim.ttc"], "함초롬돋움": ["HANDotum.ttf"],
    "hcrdotum": ["HANDotum.ttf"], "hcr dotum": ["HANDotum.ttf"],
    "나눔명조": ["NanumMyeongjo.ttc", "NanumMyeongjo.ttf", "NanumMyeongjo-Regular.ttf"],
    "나눔고딕": ["NanumGothic.ttc", "NanumGothic.ttf", "NanumGothic-Regular.ttf"],
}


def font_dirs() -> list[str]:
    override = os.environ.get("PDF_PATCH_FONT_DIRS")
    if override is not None:
        return [os.path.abspath(os.path.expanduser(d)) for d in override.split(os.pathsep) if d]
    here = os.path.join(os.path.dirname(__file__), "assets", "fonts")
    home = os.path.expanduser("~")
    if sys.platform == "darwin":
        sysd = [
            "/System/Library/Fonts",
            "/System/Library/Fonts/Supplemental",
            "/Library/Fonts",
            os.path.join(home, "Library", "Fonts"),
        ]
    elif sys.platform.startswith("win"):
        windir = os.environ.get("WINDIR") or os.environ.get("SystemRoot") or r"C:\Windows"
        sysd = [os.path.join(windir, "Fonts")]
        local = os.environ.get("LOCALAPPDATA")
        if local:
            sysd.append(os.path.join(local, "Microsoft", "Windows", "Fonts"))
    else:
        sysd = [
            "/usr/share/fonts",
            "/usr/local/share/fonts",
            os.path.join(home, ".local", "share", "fonts"),
            os.path.join(home, ".fonts"),
        ]
    return [here, *sysd]


@lru_cache(maxsize=1)
def _index(directories: tuple[str, ...]) -> dict[str, str]:
    idx: dict[str, str] = {}
    for d in directories:
        if not os.path.isdir(d):
            continue
        for root, _, files in os.walk(d):
            for f in files:
                if f.lower().endswith((".ttf", ".ttc", ".otf")):
                    idx.setdefault(f.lower(), os.path.join(root, f))
    return idx


def _first(idx: dict[str, str], names: list[str]) -> str | None:
    for n in names:
        p = idx.get(n.lower())
        if p:
            return p
    return None


def resolve(font_name: str, font_class: str) -> tuple[str, bool]:
    """Return (font file, exact) for a form font name and class ('serif'|'sans')."""
    idx = _index(tuple(font_dirs()))
    low = (font_name or "").lower()
    norm = low.replace(" ", "").replace("-", "").replace("regular", "")
    if len(norm) >= 4:
        for fname, path in idx.items():
            if norm in fname.replace(" ", "").replace("-", ""):
                return path, True
    for hint, files in NAME_FILES.items():
        if hint in low:
            p = _first(idx, files)
            if p:
                return p, True
    p = _first(idx, SERIF_FILES if font_class == "serif" else SANS_FILES)
    if p:
        return p, False
    p = _first(idx, SANS_FILES if font_class == "serif" else SERIF_FILES)
    if p:
        return p, False
    raise FileNotFoundError("no Korean font found; install Nanum fonts or put one in pdf_patch/assets/fonts")


def nanum_fallback(font_class: str) -> str | None:
    """Locate the bundled regular face in the active font directories."""
    name = "NanumMyeongjo-Regular.ttf" if font_class == "serif" else "NanumGothic-Regular.ttf"
    return _index(tuple(font_dirs())).get(name.lower())


from collections import OrderedDict

_SUBSETS: "OrderedDict[tuple[str, str], object]" = OrderedDict()
_SUBSETS_MAX = 64  # bounded: long UI sessions create a new glyph set per preview


def subset_font(source: str, text: str):
    """A pymupdf.Font holding only the glyphs needed for `text`.

    Embedding a font we add must never touch the document's own fonts, so instead of
    Document.subset_fonts() (which rewrites every font in the file) we subset our font
    up front with fontTools. `source` is a font file path or a PyMuPDF builtin name ("korea").
    """
    import io
    import logging

    import pymupdf
    from fontTools import subset, ttLib

    logging.getLogger("fontTools.subset").setLevel(logging.ERROR)  # e.g. "meta NOT subset"

    chars = "".join(sorted(set(text) | {" "}))
    key = (source, chars)
    if key in _SUBSETS:
        _SUBSETS.move_to_end(key)
        return _SUBSETS[key]
    if os.path.exists(source):
        with open(source, "rb") as fh:
            data = fh.read()
    else:
        data = pymupdf.Font(source).buffer
    with ttLib.TTFont(io.BytesIO(data), fontNumber=0, lazy=False) as tt:
        opts = subset.Options()
        opts.layout_features = []
        opts.hinting = False
        opts.notdef_outline = True
        opts.name_IDs = ["*"]
        opts.name_languages = ["*"]
        sub = subset.Subsetter(opts)
        sub.populate(unicodes=[ord(c) for c in chars])
        sub.subset(tt)
        buf = io.BytesIO()
        tt.save(buf)
    font = pymupdf.Font(fontbuffer=buf.getvalue())
    _SUBSETS[key] = font
    while len(_SUBSETS) > _SUBSETS_MAX:
        _SUBSETS.popitem(last=False)
    return font
