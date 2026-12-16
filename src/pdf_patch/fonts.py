"""Resolve the font to type with: the form's own font if installed, else a same-class fallback."""

from __future__ import annotations

import io
import logging
import glob
import os
import re
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from itertools import groupby
from pathlib import Path

from fontTools.ttLib import TTCollection, TTFont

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
        from .font_catalog import cache_dir

        # Fetched and uploaded faces live in the cache, also in the browser edition.
        return [*(os.path.abspath(os.path.expanduser(d)) for d in override.split(os.pathsep) if d), str(cache_dir())]
    here = os.path.join(os.path.dirname(__file__), "assets", "fonts")
    home = os.path.expanduser("~")
    if sys.platform == "darwin":
        sysd = [
            "/System/Library/Fonts",
            "/System/Library/Fonts/Supplemental",
            "/Library/Fonts",
            os.path.join(home, "Library", "Fonts"),
            # Hancom Office for Mac bundles its faces inside the app.
            *sorted(glob.glob("/Applications/Hancom*.app/Contents/Resources/Fonts")),
            *sorted(glob.glob("/Applications/Hancom*/*.app/Contents/Resources/Fonts")),
        ]
    elif sys.platform.startswith("win"):
        windir = os.environ.get("WINDIR") or os.environ.get("SystemRoot") or r"C:\Windows"
        sysd = [os.path.join(windir, "Fonts")]
        local = os.environ.get("LOCALAPPDATA")
        if local:
            sysd.append(os.path.join(local, "Microsoft", "Windows", "Fonts"))
        # Hancom Office keeps its own faces (휴먼명조, HY신명조, 함초롬) outside Windows\Fonts.
        for program in {os.environ.get("ProgramFiles"), os.environ.get("ProgramFiles(x86)")} - {None}:
            sysd += sorted(glob.glob(os.path.join(program, "Hnc", "*", "*", "Shared", "TTF")))
            sysd += sorted(glob.glob(os.path.join(program, "Hnc", "*", "Shared", "TTF")))
    else:
        sysd = [
            "/usr/share/fonts",
            "/usr/local/share/fonts",
            os.path.join(home, ".local", "share", "fonts"),
            os.path.join(home, ".fonts"),
        ]
    from .font_catalog import cache_dir

    return [here, *sysd, str(cache_dir())]


# Fonts an edit may use: those already in the font cache when the edit was first
# drawn. Every edit is redrawn from the source on each change, and a face supplied or
# fetched later must not silently restyle an edit the person already accepted.
_FONTS_AS_OF: ContextVar[float | None] = ContextVar("fonts_as_of", default=None)
# Downloaded catalog faces: those the edit was first drawn with, by file name, whenever
# fetched (a recipe replayed elsewhere fetches them again). While an edit is first drawn,
# a list that collects the faces it draws with.
_CATALOG_USED: ContextVar[tuple[str, ...] | list | None] = ContextVar("catalog_used", default=None)
# Faces fetched during the draw under way: its lines were laid out without them, so they
# stay out of it (the app draws again once a face arrives).
_FETCHED_NOW: ContextVar[set | None] = ContextVar("fetched_now", default=None)
# Draws that used a layout newer than 0.5.1 (kept paragraph gaps), for the 0.5.1 fallback.
_NEWER_LAYOUT: ContextVar[list | None] = ContextVar("newer_layout", default=None)


def layout_released() -> bool:
    """Whether the edit being drawn is pinned to 0.5.1 (first drawn so, or a fallback)."""
    return _FONTS_AS_OF.get() == 0.


def note_newer_layout() -> None:
    seen = _NEWER_LAYOUT.get()
    if seen is not None:
        seen.append(True)


@contextmanager
def watching_layout():
    """Collect whether any draw inside used a layout newer than 0.5.1 (shared with an outer watch)."""
    seen = _NEWER_LAYOUT.get()
    if seen is not None:
        yield seen
        return
    seen = []
    token = _NEWER_LAYOUT.set(seen)
    try:
        yield seen
    finally:
        _NEWER_LAYOUT.reset(token)


@contextmanager
def drawing():
    """One draw: a face fetched part-way through is not used until the next draw."""
    if _FETCHED_NOW.get() is not None:
        yield
        return
    token = _FETCHED_NOW.set(set())
    try:
        yield
    finally:
        _FETCHED_NOW.reset(token)


def note_fetched(path: str) -> None:
    fetched = _FETCHED_NOW.get()
    if fetched is not None:
        fetched.add(os.path.abspath(path))
        _index.cache_clear()


def fetched_now(path: str) -> bool:
    fetched = _FETCHED_NOW.get()
    return bool(fetched) and os.path.abspath(path) in fetched


@contextmanager
def fonts_as_of(moment: float | None, used: tuple[str, ...] | list | None = None):
    token = _FONTS_AS_OF.set(moment)
    used_token = _CATALOG_USED.set(used)
    try:
        yield
    finally:
        _CATALOG_USED.reset(used_token)
        _FONTS_AS_OF.reset(token)


def _used_key() -> tuple | None:
    used = _CATALOG_USED.get()
    fetched = _FETCHED_NOW.get()
    return (used if isinstance(used, tuple) else None, frozenset(fetched or ()))


def _cache_name(path: str) -> str | None:
    """A downloaded catalog file ("Dokdo-400.ttf") or a supplied one ("user/<name>-<sha>.ttf")
    by its name in the font cache; None for any other file."""
    from .font_catalog import cache_dir

    folder, name = os.path.split(os.path.abspath(path))
    root = os.path.abspath(cache_dir())
    if folder == root:
        return name
    if folder == os.path.join(root, "user"):
        return "user/" + name
    return None


def note_catalog_use(path: str) -> None:
    """Record that the edit being first drawn uses this downloaded or supplied face."""
    used = _CATALOG_USED.get()
    name = _cache_name(path) if isinstance(used, list) else None
    if name and name not in used:
        used.append(name)


def released_fallback(run, src, dst, passthrough: tuple = ()):
    """Run a writer, ``run(path)``, into a private file and publish it at ``dst`` only once
    it is final. If the writer refuses (raises, no room, or text past its space) while
    downloaded or supplied faces are on hand, or after using a layout newer than 0.5.1
    (kept paragraph gaps), it runs again as 0.5.1 would: bundled and installed faces only,
    0.5.1's layout. ``dst`` is untouched until then, and on any failure."""
    import tempfile

    from .font_catalog import cache_signature

    src, dst = os.fspath(src), os.fspath(dst)
    if os.path.realpath(src) == os.path.realpath(dst) or (os.path.exists(dst) and os.path.samefile(src, dst)):
        raise ValueError("refusing to edit the input file in place")
    parent = os.path.dirname(os.path.abspath(dst))
    os.makedirs(parent, exist_ok=True)

    def refused(report) -> bool:
        reports = report if isinstance(report, list) else [report]
        return any(isinstance(r, dict) and (r.get("status") == "no_room" or r.get("overflow"))
                   for r in reports)

    with tempfile.TemporaryDirectory(dir=parent, prefix=".pdf-patch-") as tmp:
        out = os.path.join(tmp, "out.pdf")

        def attempt():
            if os.path.exists(out):
                os.remove(out)
            return run(out)

        def settled():
            before = cache_signature()
            result = attempt()
            # A face fetched part-way through: the layout was measured without it. Draw
            # again with it on hand from the start, as every later run will.
            return attempt() if cache_signature() != before else result

        def released():
            with fonts_as_of(0.):
                return attempt()

        if _FONTS_AS_OF.get() is not None:
            result = attempt()
        else:
            with watching_layout() as newer:
                try:
                    result = settled()
                except passthrough:
                    raise
                except Exception:
                    if not cache_signature() and not newer:
                        raise
                    result = released()
                else:
                    if refused(result) and (cache_signature() or newer):
                        # What 0.5.1 would have written instead.
                        result = released()
        if os.path.exists(out):
            os.replace(out, dst)
        return result


def visible(path: str) -> bool:
    """Whether a font file was there for the edit being drawn (always, for a new edit)."""
    moment = _FONTS_AS_OF.get()
    if fetched_now(path):
        return False
    if moment is None:
        return True
    from .font_catalog import cache_dir

    if not os.path.abspath(path).startswith(os.path.abspath(cache_dir()) + os.sep):
        return True
    used = _CATALOG_USED.get()
    if isinstance(used, tuple) and (name := _cache_name(path)):
        return name in used and os.path.isfile(path)
    try:
        return os.stat(path).st_mtime <= moment
    except OSError:
        return False


def _index(directories: tuple[str, ...]) -> dict[str, str]:
    moment = _FONTS_AS_OF.get()
    fetched = _FETCHED_NOW.get()
    if moment is None and fetched:
        return {f: p for f, p in _index_all(directories).items() if os.path.abspath(p) not in fetched}
    if moment is None:
        return _index_all(directories)
    used = _CATALOG_USED.get()
    return _index_as_of(directories, moment, used if isinstance(used, tuple) else None)


@lru_cache(maxsize=32)
def _index_as_of(directories: tuple[str, ...], moment: float, used: tuple | None = None) -> dict[str, str]:
    # Cleared with _index_all: the files and their times only change with the cache.
    return {name: path for name, path in _index_all(directories).items() if visible(path)}


@lru_cache(maxsize=1)
def _index_all(directories: tuple[str, ...]) -> dict[str, str]:
    from . import font_catalog

    idx: dict[str, str] = {}
    for d in directories:
        if not os.path.isdir(d):
            continue
        for root, _, files in os.walk(d):
            for f in files:
                if f.lower().endswith((".ttf", ".ttc", ".otf", ".ttf.xz")):
                    path = os.path.join(root, f)
                    # A catalog file in the cache that fails its check is not a usable face.
                    if not font_catalog.cached_valid(path):
                        continue
                    idx.setdefault(f.lower(), path)
    return idx


def _clear_index() -> None:
    _index_all.cache_clear()
    _index_as_of.cache_clear()
    if "_primary_for" in globals():
        _primary_for.cache_clear()


_index.cache_clear = _clear_index  # type: ignore[attr-defined]


def _first(idx: dict[str, str], names: list[str]) -> str | None:
    for n in names:
        p = idx.get(n.lower())
        if p:
            return p
    return None


_STYLE_WEIGHTS = {"thin": 100, "hairline": 100, "extralight": 200, "ultralight": 200, "light": 300,
                  "regular": 400, "normal": 400, "book": 400, "roman": 400, "medium": 500, "semibold": 600,
                  "demibold": 600, "bold": 700, "extrabold": 800, "ultrabold": 800, "black": 900, "heavy": 900}


_STYLE_EXTRAS = ("italic", "oblique", "mt", "ps")


def _family_and_weight(name: str) -> tuple[str, int | None]:
    """Split a PDF font name such as ``ABCDEF+Pretendard-SemiBold`` into family and weight."""
    name = re.sub(r"^[A-Za-z]{6}\+", "", name or "").lower()
    name = re.sub(r"-[0-9a-f]{12}$", "", name)  # a supplied file is stored as <name>-<sha256[:12]>
    family, _, style = name.rpartition("-") if "-" in name else (name, "", "")
    words = re.split(r"[\s,_]+", family.strip())
    if not style:
        # "Gowun Batang Regular", "Arial Bold Italic": trailing style words, never one inside
        # the family name.
        while len(words) > 1 and (words[-1] in _STYLE_WEIGHTS or words[-1] in _STYLE_EXTRAS):
            style = words.pop() + style
    style = re.sub(r"(mt|ps)$", "", style.replace(" ", ""))
    # A slanted face is another face of its family: "Arial Bold Italic" is not "Arial Bold".
    slant = ""
    for word in ("italic", "oblique"):
        if style.endswith(word):
            style, slant = style[:-len(word)], "italic"
            break
    weight = int(style) if re.fullmatch(r"[1-9]00", style) else _STYLE_WEIGHTS.get(style or "regular")
    # Keep every letter (Hangul too): "KCC간판체" is not "KCC은영체".
    return re.sub(r"[\W_]", "", "".join(words)) + slant, weight


def _weighs(path: str, weight: int | None, number: int | None = None) -> bool:
    """Whether a font file's own OS/2 weight is the requested one, whatever its name says.
    A collection counts by the given face, else by whether any face has the weight.
    Only files in this app's cache are judged: installed files are taken by name, as in 0.5.1."""
    from .font_catalog import cache_dir

    if not os.path.abspath(path).startswith(os.path.abspath(cache_dir()) + os.sep):
        return True
    if not weight or path.endswith(".xz") or not path.lower().endswith((".ttf", ".otf", ".ttc", ".otc")):
        return True
    if number is None and path.lower().endswith((".ttc", ".otc")):
        try:
            with TTCollection(_source(path), lazy=True) as ttc:
                count = len(ttc.fonts)
        except Exception:  # noqa: BLE001 - no readable weight: the name decides
            return True
        return any(_weighs(path, weight, n) for n in range(count))
    try:
        own = _face_weight(path, number or 0)
    except Exception:  # noqa: BLE001 - no readable weight: the name decides
        return True
    # Some faces use another scale (Skia says 5): such a value says nothing here.
    return not 100 <= own <= 1000 or abs(own - weight) < 100


def _primary(idx: dict[str, str], font_name: str, font_class: str) -> tuple[str, bool]:
    # Installed files are looked up exactly as in 0.5.1. The stricter rules below are for
    # files this app keeps in its own cache: catalog downloads and supplied files.
    from .font_catalog import cache_dir

    cache = os.path.abspath(cache_dir()) + os.sep
    installed = {f: p for f, p in idx.items() if not os.path.abspath(p).startswith(cache)}
    low = (font_name or "").lower()
    norm = low.replace(" ", "").replace("-", "").replace("regular", "")
    if len(norm) >= 4:
        for fname, path in installed.items():
            if not fname.endswith(".xz") and norm in fname.replace(" ", "").replace("-", ""):
                return path, True
    idx = {f: p for f, p in idx.items() if f not in installed}
    path, exact = _primary_cached(idx, font_name)
    if exact:
        return path, exact
    for hint, files in NAME_FILES.items():
        if hint in low:
            p = _first(installed, files)
            if p:
                return p, True
    idx = installed
    p = nanum_fallback(font_class) or _first(idx, SERIF_FILES if font_class == "serif" else SANS_FILES)
    if p:
        return p, False
    p = _first(idx, SANS_FILES if font_class == "serif" else SERIF_FILES)
    if p:
        return p, False
    return _primary_tail(idx, font_class)


_STYLE_END = re.compile(r"(regular|normal|book|roman|thin|hairline|extralight|ultralight|light|medium|semibold"
                        r"|demibold|extrabold|ultrabold|bold|black|heavy|italic|oblique|kursiv|mt|ps|[1-9]00)$")


def _bare(name: str) -> str:
    """A font name without subset tag, separators, or trailing weight and slant words:
    "ABCDEF+Arial-BoldItalicMT" -> "arial", but "Arial Narrow" stays "arialnarrow"."""
    bare = re.sub(r"[\W_]", "", re.sub(r"^[A-Za-z]{6}\+", "", name or "").lower())
    while (shorter := _STYLE_END.sub("", bare)) != bare and shorter:
        bare = shorter
    return bare


def _slanted(path: str) -> bool | None:
    """Whether a font file's own face is italic or oblique; None if unreadable."""
    try:
        from fontTools.ttLib import TTFont

        with TTFont(_source(path), fontNumber=0, lazy=True) as tt:
            return bool(tt["OS/2"].fsSelection & 1 or tt["head"].macStyle & 2
                        or abs(getattr(tt.get("post"), "italicAngle", 0) or 0) > .5)
    except Exception:  # noqa: BLE001
        return None


def _primary_cached(idx: dict[str, str], font_name: str) -> tuple[str, bool]:
    """A face in this app's cache that is exactly the named one, or ("", False)."""
    # A collection draws its first face, whose weight and slant this cannot tell apart
    # from its other members: none is taken as the named face.
    idx = {f: p for f, p in idx.items() if _face_count(p) <= 1}
    # A slanted file is not an upright face, nor the other way round, whatever its name.
    upright = not re.search(r"italic|oblique|kursiv", (font_name or "").lower())

    def slant_fits(path: str) -> bool:
        own = _slanted(path)
        return own is None or own != upright

    # A cached catalog face named for exactly this family and weight ("Jua-Regular" -> Jua-400).
    family, weight = _family_and_weight(font_name)
    if family and weight and (path := idx.get(f"{family}-{weight}.ttf")):
        from . import font_catalog

        # A catalog download (supplied files carry a content tag); an installed file so
        # named must have the weight it claims.
        if Path(path).parent == font_catalog.cache_dir() or _weighs(path, weight):
            return path, True
    # An installed file named for the same family and weight ("NanumGothic-Regular.ttf").
    if family and weight:
        for fname, path in idx.items():
            stem = re.sub(r"\.(ttf|otf|ttc)(\.xz)?$", "", fname)
            if (not re.fullmatch(r"[a-z0-9]+-[1-9]00", stem) and _family_and_weight(stem) == (family, weight)
                    and _weighs(path, weight) and slant_fits(path)):
                return path, True
    low = (font_name or "").lower()
    norm = low.split("+", 1)[-1].replace(" ", "").replace("-", "").replace("regular", "")
    if len(norm) >= 4:
        for fname, path in idx.items():
            # A quick screen; the whole file name must name the family (below).
            parts = re.split(r"[-_ ]+", fname)
            if fname.endswith(".xz") or not any("".join(parts[i:]).startswith(norm) for i in range(len(parts))):
                continue
            # The whole file name names exactly this family, apart from weight and slant words:
            # not a wider family ("Arial Narrow" is not "Arial", "East Sea Dokdo" not "Dokdo").
            stem = re.sub(r"-[0-9a-f]{12}$", "", re.sub(r"\.(ttf|otf|ttc)$", "", fname))
            pieces = [p for p in re.split(r"[-_ ]+", stem) if p]
            if _bare(font_name) != _bare("".join(pieces)):
                continue
            # A file that names the same family in another weight is not this face.
            stem_family, stem_weight = _family_and_weight(re.sub(r"\.(ttf|otf|ttc)$", "", fname))
            if stem_family == family and weight and stem_weight and stem_weight != weight:
                continue
            # The file's own weight and slant, whatever its name says ("Gaegu-Bold (1).ttf").
            if not _weighs(path, weight) or not slant_fits(path):
                continue
            # A cached catalog instance is named <Family>-<weight>: only that family at that
            # weight is the same face (not "NanumGothicCoding" for "NanumGothic").
            cached = re.fullmatch(r"([a-z0-9]+)-([1-9]00)\.ttf", fname)
            if cached and (cached.group(1), int(cached.group(2))) != _family_and_weight(font_name):
                continue
            return path, True
    return "", False


def _primary_tail(idx: dict[str, str], font_class: str) -> tuple[str, bool]:
    bundled = ["FormSerifKR", "FormSansKR"]
    if font_class != "serif":
        bundled.reverse()
    compact = _first(idx, [name + ext for name in bundled for ext in (".ttf", ".ttf.xz")])
    if compact:
        return compact, False
    if sys.platform == "emscripten":
        return "korea", False
    raise FileNotFoundError("no Korean font found; install Nanum fonts or put one in pdf_patch/assets/fonts")


def font_catalog_valid(path: str) -> bool:
    from . import font_catalog

    return font_catalog.cached_valid(path)


def nanum_fallback(font_class: str) -> str | None:
    """Locate the bundled regular face in the active font directories."""
    name = "NanumMyeongjo-Regular.ttf" if font_class == "serif" else "NanumGothic-Regular.ttf"
    return _index(tuple(font_dirs())).get(name.lower())


@dataclass(frozen=True)
class FontRun:
    path: str
    text: str
    scale: float  # point size relative to the primary
    width: float  # advance at primary size 1


@dataclass(frozen=True)
class FontChain:
    """Ordered faces. Legacy (path, exact) unpacking still selects the primary."""

    paths: tuple[str, ...]
    exact: bool

    @property
    def primary(self) -> str:
        return self.paths[0]

    def __iter__(self):
        return iter((self.primary, self.exact))

    def __getitem__(self, index):
        return (self.primary, self.exact)[index]

    def _choices(self, text: str) -> tuple[dict[str, str], set[str]]:
        missing = set(text)
        chosen = {}
        for path in self.paths:
            if not missing:
                break
            supported = missing.intersection(_metrics(path)[0])
            chosen.update(dict.fromkeys(supported, path))
            missing -= supported
        return chosen, missing

    def runs(self, text: str) -> list[FontRun]:
        chosen, missing = self._choices(text)
        if missing:
            codes = ", ".join(f"U+{ord(char):04X}" for char in sorted(missing))
            raise ValueError(f"No font glyph for {codes}")
        primary_height = _metrics(self.primary)[1]
        runs = []
        for path, chars in groupby(text, chosen.__getitem__):
            value = "".join(chars)
            advances, height = _metrics(path)
            scale = primary_height / height if height and primary_height else 1.0
            runs.append(FontRun(path, value, scale, scale * sum(advances[c] for c in value)))
        return runs


@lru_cache(maxsize=512)
def _primary_for(directories: tuple[str, ...], moment: float | None, font_name: str,
                 font_class: str, used: tuple | None = None) -> tuple[str, bool]:
    # Cleared with the index: the same name finds the same file until the fonts change.
    return _primary(_index(directories), font_name, font_class)


def resolve(font_name: str, font_class: str) -> FontChain:
    """Resolve a form face, same-class Nanum and the bundled coverage fallbacks."""
    directories = tuple(font_dirs())
    idx = _index(directories)
    primary, exact = _primary_for(directories, _FONTS_AS_OF.get(), font_name, font_class, _used_key())
    if not font_catalog_valid(primary):
        # A cached catalog file changed after it was indexed: look again without it.
        _index.cache_clear()
        idx = _index(directories)
        primary, exact = _primary_for(directories, _FONTS_AS_OF.get(), font_name, font_class, _used_key())
    korean = ["FormSerifKR", "FormSansKR"]
    if font_class != "serif":
        korean.reverse()
    paths = [primary, nanum_fallback(font_class)]
    paths.extend(_first(idx, [name + ".ttf.xz", name + ".ttf"]) for name in [*korean, "FormLatin", "FormSymbols"])
    if any(p and Path(p).name.startswith("Form") for p in paths):
        paths.append("korea")  # MuPDF's packaged face also covers legacy CJK punctuation.
    chain = FontChain(tuple(dict.fromkeys(p for p in paths if p)), exact)
    # A downloaded or supplied face that decided this chain is part of how the edit is drawn,
    # whether or not it ends up holding a letter: a redraw sees it too.
    for p in chain.paths:
        note_catalog_use(p)
    return chain


def coverage(text: str, font_class: str) -> set[str]:
    """Return characters missing from the active class's default writing chain."""
    try:
        chain = resolve("", font_class)
    except FileNotFoundError:
        return set(text)
    return chain._choices(text)[1]


# Measure at a fixed em, independent of the source point size and screen DPI.
STYLE_EM = 128


@dataclass(frozen=True)
class Ink:
    top: float
    bottom: float
    vertical: float
    horizontal: float
    advance: float
    gap_y: float


def measure_ink(mask, top: int, advance: float) -> Ink | None:
    """Measure baseline-relative ink edges and parallel-sided stems, in ems."""
    import numpy as np

    ink = np.pad(mask > 127, 2)
    rows = np.where(ink.any(axis=1))[0]
    if not rows.size:
        return None
    reach = max(2, round((rows[-1] - rows[0]) * .04))

    def stems(lines):
        # Pair left and right edges. Reject junctions and runs whose edges move
        # more than one sample on either side of this cross-section.
        edges = np.argwhere(lines[:, 1:] != lines[:, :-1])
        y, start = edges[::2].T
        end = edges[1::2, 1]
        lo = (y - reach).clip(0, len(lines) - 1)
        hi = (y + reach).clip(0, len(lines) - 1)
        good = end - start < .32 * STYLE_EM
        for side in (lo, hi):
            good &= (lines[side, start + 2] & lines[side, end - 1]
                     & ~lines[side, start - 1] & ~lines[side, end + 2])
        return float(np.median((end - start)[good])) / STYLE_EM if good.any() else 0.

    # Interior paper runs down each column bound how much a horizontal
    # stroke can grow before closely stacked Hangul components join.
    columns, edges = np.nonzero(ink.T[:, 1:] != ink.T[:, :-1])
    gaps = (edges[2::2] - edges[1:-1:2])[columns[2::2] == columns[1:-1:2]]
    gap_y = float(np.percentile(gaps, 10)) / STYLE_EM if gaps.size else 1.
    return Ink((top + int(rows[0]) - 2) / STYLE_EM, (top + int(rows[-1]) - 1) / STYLE_EM,
               stems(ink), stems(ink.T), advance, gap_y)


@lru_cache(maxsize=64)
def _face_count(path: str) -> int:
    if path.lower().endswith(".ttc"):
        from fontTools.ttLib import TTCollection
        with TTCollection(path, lazy=True) as collection:
            return len(collection.fonts)
    return 1


def pdf_weight(obj, desc) -> tuple[float | None, float | None]:
    """Return declared PDF weight or, where available, upright stem width in ems."""
    import re
    import pymupdf

    descriptor_owner = obj
    if obj.pdf_dict_gets("Subtype").pdf_to_name() == "Type0":
        descriptor_owner = obj.pdf_dict_gets("DescendantFonts").pdf_array_get(0)
    fd = descriptor_owner.pdf_dict_gets("FontDescriptor")
    weight = fd.pdf_dict_gets("FontWeight").pdf_to_real()
    if weight > 0:
        return weight, None
    if fd.pdf_dict_gets("Flags").pdf_to_int() & (1 << 18):  # PDF ForceBold
        return 700, None
    name = fd.pdf_dict_gets("FontName").pdf_to_name() or obj.pdf_dict_gets("BaseFont").pdf_to_name() or ""
    lower = re.sub(r"^[A-Z]{6}\+", "", name).lower()
    if any(style in lower for style in ("bold", "black", "heavy")):
        return 700, None
    if "regular" in lower or "roman" in lower:
        return 400, None
    base14 = pymupdf.Base14_fontdict.get(lower)
    if base14:
        return (700 if "Bold" in base14 else 400), None
    # The embedded program supplies weight even when the producer always
    # writes the same boilerplate StemV for regular and bold.
    if any(fd.pdf_dict_gets(k).m_internal for k in ("FontFile", "FontFile2", "FontFile3")):
        return (700 if pymupdf.mupdf.ll_fz_font_is_bold(desc.m_internal.font) else 400), None
    stem = fd.pdf_dict_gets("StemV").pdf_to_real()
    return None, stem / 1000 if stem > 0 else None


def vector_weight_cost(path, number, declared, measured_cost) -> tuple[bool, float]:
    """Prefer an available declared weight, then compare the rendered source ink."""
    weight, stem = declared
    if weight is not None:
        return _face_weight(path, number) != weight, measured_cost
    if stem is not None:
        shaft = face_ink(path, number, "H").get("H")
        measured_cost = abs(shaft.vertical - stem) if shaft and shaft.vertical else float("inf")
    return False, measured_cost


def _face_weight(path: str, number: int) -> int:
    """Return the sfnt face's declared OpenType weight on its 1–1000 scale."""
    with TTFont(_source(path), fontNumber=number, lazy=True) as tt:
        if "OS/2" in tt:
            return tt["OS/2"].usWeightClass
        return 700 if tt["head"].macStyle & 1 else 400


def style_faces(path: str) -> Iterator[tuple[str, int]]:
    """Yield the primary face and available weights of its Korean family."""
    index = _index(tuple(font_dirs()))
    stem = Path(path).stem.lower().replace("-regular", "")
    family = stem.replace("-", "").removesuffix("regular")
    weights = ("", "regular", "medium", "demibold", "semibold", "bold", "bd", "extrabold", "black")
    names = {family + weight for weight in weights}
    candidates = [path]
    for filename, candidate in index.items():
        name = Path(filename).stem.replace("-", "")
        if name in names:
            candidates.append(candidate)
    for candidate in dict.fromkeys(candidates):
        # A downloaded or supplied collection: only the face its style was checked on.
        count = 1 if _cache_name(candidate) else _face_count(candidate)
        for number in range(count):
            yield candidate, number


def face_ink(path: str, number: int, letters: Iterable[str]) -> dict[str, Ink]:
    """Measure the same reference letters in a candidate installed face."""
    import numpy as np
    from PIL import ImageFont

    face = ImageFont.truetype(_source(path), STYLE_EM, index=number)
    with TTFont(_source(path), fontNumber=number, lazy=True) as tt:
        cmap = tt.getBestCmap() or {}
        result = {}
        for ch in letters:
            if ord(ch) not in cmap:
                continue
            try:
                mask, (_, top) = face.getmask2(ch, mode="L", anchor="ls")
            except OSError:
                # Some FreeType builds cannot rasterize an individual reference
                # glyph. Other samples and MuPDF's subset check remain usable.
                continue
            a = np.asarray(mask, dtype=np.uint8).reshape(mask.size[::-1])
            ink = measure_ink(a, top, face.getlength(ch) / STYLE_EM)
            if ink:
                result[ch] = ink
    return result


@lru_cache(maxsize=4)
def _unpack(path: str) -> bytes:
    import lzma

    return lzma.decompress(Path(path).read_bytes())


def _source(path: str):
    if path == "korea":
        import pymupdf
        return io.BytesIO(pymupdf.Font("korea").buffer)
    return io.BytesIO(_unpack(path)) if path.endswith(".ttf.xz") else path


@lru_cache(maxsize=32)
def _metrics(path: str) -> tuple[dict[str, float], float]:
    with TTFont(_source(path), fontNumber=0, lazy=True) as face:
        em = face["head"].unitsPerEm
        widths = face["hmtx"].metrics
        cmap = face.getBestCmap() or {}
        # Some cmaps include visibly empty glyphs (e.g. Nanum Gothic's ASCII grave).
        empty = set()
        if "loca" in face:
            offsets = face["loca"].locations
            empty = {name for gid, name in enumerate(face.getGlyphOrder()) if offsets[gid] == offsets[gid + 1]}
        advances = {chr(code): widths[name][0] / em for code, name in cmap.items()
                    if name != ".notdef" and code >= 32 and not 0x7F <= code <= 0x9F
                    and (name not in empty or chr(code).isspace())}
        height = getattr(face["OS/2"], "sxHeight", 0) if "OS/2" in face else 0
        if not height and ord("x") in cmap and "glyf" in face:
            height = getattr(face["glyf"][cmap[ord("x")]], "yMax", 0)
        return advances, height / em


def subset_font(source: str | os.PathLike[str], text: str):
    """Subset only a face we add, leaving the original PDF's font objects intact."""
    note_catalog_use(os.fspath(source))  # a downloaded face the edit draws with
    return _subset(os.fspath(source), "".join(sorted(set(text) | {" "})))


def _distinct_glyph_ids(tt: TTFont) -> None:
    """PDF ToUnicode maps one CID to one scalar, including compatibility ideographs."""
    cmap = tt.getBestCmap() or {}
    if len(set(cmap.values())) == len(cmap):
        return
    cff = None
    for table in ("CFF ", "CFF2"):
        if table in tt:
            cff = tt[table].cff.topDictIndex[0]
            break
    if "glyf" not in tt and cff is None:
        return
    order = list(tt.getGlyphOrder())
    # CID-keyed CFF glyph names encode the numeric CID. Pick unused CIDs
    # within the subset, independently of the upstream font's highest CID.
    used = set(order)
    free_cids = (i for i in range(1, 65536) if f"cid{i:05}" not in used)
    seen = set()
    for code, name in sorted(cmap.items()):
        if name in seen:
            alias = f"{name}.u{code:X}"
            if cff is None:
                tt["glyf"][alias] = tt["glyf"][name]
            else:
                if hasattr(cff, "ROS"):
                    cid = next(free_cids)
                    alias = f"cid{cid:05}"
                    cff.CIDCount = max(cff.CIDCount, cid + 1)
                strings = cff.CharStrings
                strings.charStrings[alias] = len(strings.charStringsIndex)
                strings.charStringsIndex.append(strings[name])
                if hasattr(cff, "FDSelect"):
                    cff.FDSelect.append(cff.FDSelect[tt.getGlyphID(name)])
                cff.charset.append(alias)
            tt["hmtx"][alias] = tt["hmtx"][name]
            if "vmtx" in tt:
                tt["vmtx"][alias] = tt["vmtx"][name]
            order.append(alias)
            for table in tt["cmap"].tables:
                if table.isUnicode() and table.cmap.get(code) == name:
                    table.cmap[code] = alias
        seen.add(name)
    tt.setGlyphOrder(order)


def _builtin_cff(face, chars: str) -> TTFont:
    """Wrap a stock CFF with its original advances and an unambiguous Unicode cmap."""
    from fontTools.fontBuilder import FontBuilder
    from fontTools.ttLib import newTable

    # Standard PDF faces use 1000 design units. The standalone CFF has no
    # Unicode cmap, and glyph names alone map e.g. hyphen to soft hyphen.
    units = 1000
    builder = FontBuilder(units, isTTF=False)
    tt = builder.font
    tt.sfntVersion = "OTTO"
    tt.recalcBBoxes = tt.recalcTimestamp = False
    tt["head"].created = tt["head"].modified = 2082844800  # 1970 in SFNT time.
    cff = tt["CFF "] = newTable("CFF ")
    cff.decompile(face.buffer, tt)
    order = cff.cff.topDictIndex[0].charset
    cmap = {ord(ch): order[gid] for ch in chars if (gid := face.has_glyph(ord(ch)))}
    builder.setupGlyphOrder(order)
    builder.setupCharacterMap(cmap)
    metrics = dict.fromkeys(order, (0, 0))
    for code, glyph in cmap.items():
        metrics[glyph] = (round(units * face.glyph_advance(code)), 0)
    builder.setupHorizontalMetrics(metrics)
    ascent, descent = round(units * face.ascender), round(units * face.descender)
    builder.setupHorizontalHeader(ascent=ascent, descent=descent)
    builder.setupOS2(sTypoAscender=ascent, sTypoDescender=descent,
                     usWinAscent=ascent, usWinDescent=-descent)
    builder.setupNameTable({"familyName": face.name, "fullName": face.name,
                            "psName": face.name.replace(" ", "")})
    builder.setupPost()
    builder.setupMaxp()
    return tt


@lru_cache(maxsize=64)
def _subset(source: str, chars: str):
    import pymupdf
    from fontTools import subset

    logging.getLogger("fontTools.subset").setLevel(logging.ERROR)
    opts = subset.Options()
    opts.layout_features = []
    opts.hinting = False
    opts.notdef_outline = True
    opts.name_IDs = ["*"]
    opts.name_languages = ["*"]
    sub = subset.Subsetter(opts)
    if os.path.exists(source):
        font = TTFont(_source(source), fontNumber=0, recalcTimestamp=False)
    else:
        face = pymupdf.Font(source)
        raw = face.buffer
        font = (_builtin_cff(face, chars) if raw.startswith(b"\x01\x00")
                else TTFont(io.BytesIO(raw), fontNumber=0, recalcTimestamp=False))
    with font as tt:
        sub.populate(unicodes=[ord(c) for c in chars])
        sub.subset(tt)
        _distinct_glyph_ids(tt)
        buf = io.BytesIO()
        tt.save(buf)
    return pymupdf.Font(fontbuffer=buf.getvalue())
