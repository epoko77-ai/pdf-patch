"""Identify a document's face from its glyph shapes, and fetch free faces on demand.

A PDF embeds only the glyphs its text used. A new character therefore needs
the face itself. This module compares a few printed glyphs with fingerprints
of free Korean faces (shipped in ``assets/fonts/font_catalog.json.xz``) and with
the faces installed on this computer. A free face found this way is fetched
from its pinned upstream blob, checked against its SHA-256 and kept in a
local cache. Commercial faces are never downloaded: they are used only when
already installed, or when the person supplies the file.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import os
import re
import sys
import urllib.request
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import fonts

# Frequent syllables with varied structure, and a few Latin letters.
SAMPLE = ("이다는의에하고을를가지로한서기사인대정수적부전상보리주시해들도"
          "있었것나없우만않말년그어아자제일국업학회")
PRINT_EM = 96
GRID = 24
CATALOG = Path(__file__).with_name("assets") / "fonts" / "font_catalog.json.xz"
# A face is accepted as the source face only above this agreement.
# A face counts as the source when it agrees this well with the printed glyphs
# and stays within NEAR of the best agreement (weights of one family differ by more).
MATCH = .80
NEAR = .05

# Commercial faces common in Korean documents. They come with an office
# suite or the operating system and may not be redistributed.
COMMERCIAL = {
    "휴먼명조": ("Human Myeongjo", "한컴오피스"), "humanmyeongjo": ("Human Myeongjo", "한컴오피스"),
    "hymjre": ("HY신명조", "한컴오피스"), "hysinmyeongjo": ("HY신명조", "한컴오피스"),
    "hygothic": ("HY중고딕", "한컴오피스"), "hygtre": ("HY중고딕", "한컴오피스"),
    "hyhwpeq": ("HY수식", "한컴오피스"), "hcrbatang": ("함초롬바탕", "한컴오피스"),
    "hcrdotum": ("함초롬돋움", "한컴오피스"), "hancombatang": ("한컴바탕", "한컴오피스"),
    "malgun": ("맑은 고딕", "Windows"), "batang": ("바탕", "Windows"), "gulim": ("굴림", "Windows"),
    "dotum": ("돋움", "Windows"), "gungsuh": ("궁서", "Windows"),
    "applesdgothic": ("Apple SD 산돌고딕 Neo", "macOS"), "applemyungjo": ("AppleMyungjo", "macOS"),
}


@dataclass(frozen=True)
class Print:
    bits: np.ndarray  # GRID x GRID booleans of the ink, scaled to fit
    box: tuple[float, float, float, float]  # ink left, top, right, bottom in ems from the origin


@dataclass(frozen=True)
class Match:
    score: float
    family: str
    weight: int
    source: str  # "installed" or "catalog"
    path: str | None = None  # installed file
    number: int = 0
    entry: dict | None = None  # catalog face


def glyph_print(mask: np.ndarray, left: float, top: float, em: float) -> Print | None:
    """Fingerprint one glyph. ``left``/``top`` place mask[0, 0] from the origin, in pixels."""
    from PIL import Image

    ys, xs = np.nonzero(mask)
    if not ys.size:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop = mask[y0:y1, x0:x1]
    h, w = crop.shape
    scale = GRID / max(h, w)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    small = np.asarray(Image.fromarray(crop.astype(np.uint8) * 255).resize(size, Image.BILINEAR)) > 96
    bits = np.zeros((GRID, GRID), bool)
    oy, ox = (GRID - small.shape[0]) // 2, (GRID - small.shape[1]) // 2
    bits[oy:oy + small.shape[0], ox:ox + small.shape[1]] = small
    return Print(bits, ((left + x0) / em, (top + y0) / em, (left + x1) / em, (top + y1) / em))


def similarity(a: dict[str, Print], b: dict[str, Print]) -> tuple[float, int]:
    """Mean agreement of shared glyphs: ink overlap less placement error."""
    scores = []
    for ch in a.keys() & b.keys():
        p, q = a[ch], b[ch]
        union = (p.bits | q.bits).sum()
        iou = (p.bits & q.bits).sum() / union if union else 0.
        drift = sum(abs(u - v) for u, v in zip(p.box, q.box)) / 4
        scores.append(iou - 2 * drift)
    return (float(np.mean(scores)) if scores else 0.), len(scores)


def face_prints(path: str, number: int = 0, weight: int | None = None, chars: str = SAMPLE) -> dict[str, Print]:
    """Render ``chars`` in an installed or catalog face."""
    from PIL import ImageFont

    face = ImageFont.truetype(fonts._source(path), PRINT_EM, index=number)
    if weight is not None:
        try:
            axes = face.get_variation_axes()
        except OSError:
            axes = []
        if axes:
            face.set_variation_by_axes([min(max(weight, a["minimum"]), a["maximum"]) if a.get("name") in
                                        (b"Weight", "Weight") else a["default"] for a in axes])
    cmap = _cmap(path, number)
    out = {}
    for ch in chars:
        if ord(ch) not in cmap:
            continue
        try:
            mask, (x, y) = face.getmask2(ch, mode="L", anchor="ls")
        except OSError:
            continue
        a = np.asarray(mask, dtype=np.uint8).reshape(mask.size[::-1]) > 127
        p = glyph_print(a, x, y, PRINT_EM)
        if p:
            out[ch] = p
    return out


@lru_cache(maxsize=256)
def _cmap(path: str, number: int) -> frozenset[int]:
    from fontTools.ttLib import TTFont

    try:
        with TTFont(fonts._source(path), fontNumber=number, lazy=True) as tt:
            return frozenset((tt.getBestCmap() or {}).keys())
    except Exception:  # noqa: BLE001 - an unreadable file is simply not a candidate
        return frozenset()


def page_prints(page, chars) -> dict[str, Print]:
    """Fingerprint printed glyphs. ``chars`` holds (char, origin, size, bbox) in page space."""
    import pymupdf

    out = {}
    for ch, origin, size, bbox in chars:
        if ch in out or ch.isspace() or size <= 0:
            continue
        zoom = PRINT_EM / size
        x, y = origin
        # Stay inside the glyph's own advance so neighbours do not enter the print.
        clip = pymupdf.Rect(bbox[0], y - 1.2 * size, bbox[2], y + .5 * size)
        pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=clip, colorspace=pymupdf.csGRAY,
                              annots=False)
        a = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w) < 128
        p = glyph_print(a, (clip.x0 - x) * zoom, (clip.y0 - y) * zoom, PRINT_EM)
        if p:
            out[ch] = p
    return out


def _decode(glyphs: dict) -> dict[str, Print]:
    out = {}
    for ch, (data, *box) in glyphs.items():
        bits = np.unpackbits(np.frombuffer(base64.b64decode(data), np.uint8))[:GRID * GRID].reshape(GRID, GRID)
        out[ch] = Print(bits.astype(bool), tuple(box))
    return out


def encode(prints: dict[str, Print]) -> dict:
    return {ch: [base64.b64encode(np.packbits(p.bits)).decode(), *(round(v, 4) for v in p.box)]
            for ch, p in prints.items()}


@lru_cache(maxsize=1)
def catalog() -> list[dict]:
    # The browser build ships the catalog already decompressed (Pyodide has no lzma).
    plain = CATALOG.with_suffix("")
    if plain.is_file():
        body = plain.read_bytes()
    elif CATALOG.is_file():
        import lzma

        body = lzma.decompress(CATALOG.read_bytes())
    else:
        return []
    faces = json.loads(body)["faces"]
    for face in faces:
        face["prints"] = _decode(face["glyphs"])
    return faces


@lru_cache(maxsize=64)
def installed_faces(families: frozenset[str] | None = None) -> tuple[tuple[str, int, str], ...]:
    """Installed faces that cover Hangul, as (path, number, name); with ``families``, only
    those whose file names carry one of these normalised family names."""
    found = []
    # Files the person supplied are few and are always candidates, whatever they are named.
    supplied = os.path.abspath(cache_dir() / "user") + os.sep
    for name, path in fonts._index_all(tuple(fonts.font_dirs())).items():
        key = re.sub(r"[\W_]", "", name.lower())
        if (families is None or any(f and f in key for f in families)
                or os.path.abspath(path).startswith(supplied)):
            found.extend(_file_faces(path))
    return tuple(found)


@lru_cache(maxsize=2048)
def _file_faces(path: str) -> tuple[tuple[str, int, str], ...]:
    from fontTools.ttLib import TTCollection, TTFont

    found = []
    # Many system faces carry harmless table quirks that fontTools logs.
    logging.getLogger("fontTools").setLevel(logging.ERROR)
    for path in (path,):
        if path.endswith(".xz") and not path.endswith(".ttf.xz"):
            continue
        # A damaged or stale catalog file in the cache is not an installed face.
        if not cached_valid(path):
            continue
        try:
            if path.lower().endswith(".ttc"):
                with TTCollection(path, lazy=True) as collection:
                    faces = [(n, f) for n, f in enumerate(collection.fonts)]
                    entries = [(n, f["name"].getDebugName(4) or Path(path).stem, 0xAC00 in (f.getBestCmap() or {}))
                               for n, f in faces]
            else:
                with TTFont(fonts._source(path), lazy=True) as f:
                    entries = [(0, f["name"].getDebugName(4) or Path(path).stem, 0xAC00 in (f.getBestCmap() or {}))]
        except Exception:  # noqa: BLE001
            continue
        # The bundled subsets carry renamed Noto faces; show the real family.
        bundled = {"formsanskr": "Noto Sans KR", "formserifkr": "Noto Serif KR"}
        alias = bundled.get(Path(path).name.split(".")[0].lower())
        found.extend((path, n, alias or name) for n, name, hangul in entries if hangul)
    return tuple(found)


def _installed_prints(path: str, number: int) -> dict[str, Print]:
    return _prints_as_of(path, number, file_identity(path))


@lru_cache(maxsize=512)
def _prints_as_of(path: str, number: int, identity: tuple | None) -> dict[str, Print]:
    try:
        return face_prints(path, number)
    except Exception:  # noqa: BLE001
        return {}


def identify(samples: dict[str, Print], *, minimum: int = 4, names: frozenset[str] = frozenset()) -> list[Match]:
    """Rank installed and catalog faces by agreement with the printed samples."""
    ranked = []
    known = []
    for face in catalog():
        score, shared = similarity(samples, face["prints"])
        if shared >= minimum:
            known.append(Match(score, face["family"], face["weight"], "catalog", entry=face))
    best = max((m.score for m in known), default=0.)
    # Reading every installed face is slow on a first edit. A face the catalog knows: look
    # only for installed copies of it. Otherwise only installed files named like the PDF's
    # own font names ("HYSinMyeongJo-Medium"); an unnamed face is compared with the catalog.
    if best >= MATCH:
        families = frozenset(re.sub(r"[\W_]", "", m.family.lower()) for m in known if m.score >= best - NEAR)
    else:
        families = frozenset(f for f in (re.sub(r"[\W_]", "", fonts._family_and_weight(n)[0]) for n in names)
                             if len(f) >= 4)
    candidates = installed_faces(families)
    for path, number, name in candidates:
        if not cached_valid(path) or not fonts.visible(path):  # changed, removed or added since
            continue
        score, shared = similarity(samples, _installed_prints(path, number))
        if shared >= minimum:
            ranked.append(Match(score, name, fonts._face_weight(path, number), "installed", path, number))
    ranked.extend(known)
    # The same face installed and in the catalog scores within rounding: prefer
    # the copy already on this computer.
    ranked.sort(key=lambda m: (-round(m.score, 2), m.source != "installed", -m.score))
    return ranked


def cache_signature() -> tuple:
    """The font cache's files as they are now, to tell when a draw fetched a face."""
    root = cache_dir()
    found = []
    for folder, _, names in os.walk(root):
        for name in names:
            try:
                st = os.stat(os.path.join(folder, name))
            except OSError:
                continue
            found.append((os.path.relpath(os.path.join(folder, name), root), st.st_mtime_ns, st.st_size))
    return tuple(sorted(found))


def cache_dir() -> Path:
    override = os.environ.get("PDF_PATCH_FONT_CACHE")
    if override:
        return Path(override).expanduser()
    home = Path.home()
    if sys.platform == "darwin":
        return home / "Library" / "Caches" / "pdf-patch" / "fonts"
    if sys.platform.startswith("win"):
        return Path(os.environ.get("LOCALAPPDATA") or home / "AppData" / "Local") / "pdf-patch" / "fonts"
    return Path(os.environ.get("XDG_CACHE_HOME") or home / ".cache") / "pdf-patch" / "fonts"


def cached_path(face: dict) -> Path:
    stem = re.sub(r"[^A-Za-z0-9]+", "", face["family"])
    return cache_dir() / f"{stem}-{face['weight']}.ttf"


def _tls():
    """Bundled CA roots when available: a frozen app may not find the system store."""
    import ssl

    try:
        import certifi
    except ImportError:
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=certifi.where())


def _write_atomic(target: Path, data: bytes) -> None:
    import tempfile

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=target.name + ".", suffix=".part",
                                     delete=False) as part:
        part.write(data)
    os.replace(part.name, target)


def _record(face: dict, data: bytes) -> dict:
    return {"family": face["family"], "weight": face["weight"], "source": face["sha256"],
            "sha256": hashlib.sha256(data).hexdigest()}


def _cached_ok(face: dict, target: Path) -> bool:
    """A cached face counts only if it is the pinned file, or an instance made from it."""
    try:
        data = target.read_bytes()
        if not face.get("variable"):
            return hashlib.sha256(data).hexdigest() == face["sha256"]
        meta = json.loads(target.with_name(target.name + ".json").read_text(encoding="utf-8"))
        return isinstance(meta, dict) and meta == _record(face, data)
    except (OSError, ValueError, KeyError):
        return False


def cached_face(path: str | Path) -> dict | None:
    """The catalog face a file in the font cache stands for, if it is one."""
    path = Path(path)
    if path.parent != cache_dir():
        return None
    return _cached_names().get(path.name)


def cached_valid(path: str | Path) -> bool:
    """False only for a catalog file in the cache that fails its check, as it is now."""
    try:
        if cached_face(path) is None:
            return True
    except ValueError:
        return True
    identity = file_identity(path)
    return identity is not None and _valid_as_of(str(path), identity)


def file_identity(path: str | Path) -> tuple | None:
    """What changes when a cached face or its record changes (None if it is gone)."""
    def sig(p):
        try:
            st = os.stat(p)
            return st.st_ino, st.st_mtime_ns, st.st_size
        except OSError:
            return None
    main = sig(path)
    return None if main is None else (main, sig(str(path) + ".json"))


@lru_cache(maxsize=256)
def _valid_as_of(path: str, identity: tuple) -> bool:
    face = cached_face(path)
    return face is None or _cached_ok(face, Path(path))


@lru_cache(maxsize=1)
def _cached_names() -> dict[str, dict]:
    return {cached_path(f).name: f for f in catalog()}


def register(name: str, data: bytes) -> bool:
    """Keep a face fetched elsewhere (the browser edition's site copy) as a cached catalog face."""
    face = next((f for f in catalog() if cached_path(f).name == name), None)
    if face is None or (not face.get("variable") and hashlib.sha256(data).hexdigest() != face["sha256"]):
        return False
    target = cached_path(face)
    if target.is_file() and _cached_ok(face, target):
        # Already here: nothing new to retry with, and rewriting it would change which
        # earlier edits count it as there when they were drawn.
        return False
    _write_atomic(target, data)
    if face.get("variable"):
        _write_atomic(target.with_name(target.name + ".json"), json.dumps(_record(face, data)).encode())
    fonts._index.cache_clear()
    installed_faces.cache_clear()
    _file_faces.cache_clear()
    return True


def download(face: dict) -> bytes:
    """Fetch a catalog file at its pinned commit and check its Git blob id."""
    from urllib.parse import quote

    url = f"https://raw.githubusercontent.com/{face['repo']}/{face['ref']}/{quote(face['path'])}"
    request = urllib.request.Request(url, headers={"User-Agent": "pdf-patch"})
    with urllib.request.urlopen(request, timeout=60, context=_tls()) as response:
        data = response.read()
    if hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() != face["blob"]:
        raise ValueError(f"{face['path']} does not match its pinned Git blob")
    return data


def fetch_bytes(face: dict) -> bytes:
    """Download a catalog face and check its pinned SHA-256."""
    data = download(face)
    if hashlib.sha256(data).hexdigest() != face["sha256"]:
        raise ValueError(f"{face['family']} download does not match its pinned checksum")
    return data


WEIGHT_NAMES = {100: "Thin", 200: "ExtraLight", 300: "Light", 400: "Regular", 500: "Medium",
                600: "SemiBold", 700: "Bold", 800: "ExtraBold", 900: "Black"}


def _name_static(font, family: str, weight: int) -> None:
    """Name a static instance after its weight; the variable default would say Thin."""
    style = WEIGHT_NAMES.get(weight, str(weight))
    full = f"{family} {style}"
    postscript = re.sub(r"[^A-Za-z0-9-]", "", f"{family}-{style}")[:63]
    table = font["name"]
    for name_id in (16, 17, 25):
        table.removeNames(nameID=name_id)
    for name_id, value in ((1, full if style not in ("Regular", "Bold") else family),
                           (2, "Bold" if style == "Bold" else "Regular"), (4, full), (6, postscript)):
        table.setName(value, name_id, 3, 1, 0x409)
        table.setName(value, name_id, 1, 0, 0)
    font["OS/2"].usWeightClass = weight


def ensure(names: set[str]) -> None:
    """Fetch the named catalog files that are not cached, where that is possible."""
    # Supplied files ("user/...") cannot be fetched: an edit drawn without one stays so.
    missing = {n for n in names if "/" not in n and not (cache_dir() / n).is_file()}
    if not missing:
        return
    with fonts.fonts_as_of(None):
        for face in catalog():
            if cached_path(face).name in missing:
                try:
                    acquire(face)
                except Exception:  # noqa: BLE001 - offline or blocked: drawn without it
                    pass


def acquire(face: dict, fetch=fetch_bytes) -> Path:
    """Return a local static file for a catalog face, fetching it on first use."""
    target = cached_path(face)
    if fonts.fetched_now(str(target)):
        raise OSError("fetched during this draw: used from the next one")
    if target.is_file() and _cached_ok(face, target) and fonts.visible(str(target)):
        fonts.note_catalog_use(str(target))
        return target
    used = fonts._CATALOG_USED.get()
    if fonts._FONTS_AS_OF.get() is not None and not (isinstance(used, tuple) and target.name in used):
        raise OSError("this edit was drawn before the face was available")
    data = fetch(face)
    if face.get("variable"):
        from fontTools.ttLib import TTFont
        from fontTools.varLib import instancer

        # No timestamp recalculation: the same source must give the same bytes.
        with TTFont(io.BytesIO(data), recalcTimestamp=False) as tt:
            axis = next(a for a in tt["fvar"].axes if a.axisTag == "wght")
            static = instancer.instantiateVariableFont(
                tt, {"wght": min(max(face["weight"], axis.minValue), axis.maxValue)})
            _name_static(static, face["family"], face["weight"])
            out = io.BytesIO()
            static.recalcTimestamp = False
            static.save(out)
            data = out.getvalue()
    _write_atomic(target, data)
    if face.get("variable"):
        _write_atomic(target.with_name(target.name + ".json"), json.dumps(_record(face, data)).encode())
    fonts._index.cache_clear()
    installed_faces.cache_clear()
    _file_faces.cache_clear()
    fonts.note_fetched(str(target))
    fonts.note_catalog_use(str(target))
    return target


def display_name(name: str) -> str:
    """A readable face name for messages, from a family or a font file name."""
    if not re.search(r"\.(ttf|otf|ttc)(\.xz)?$", name or "", re.I):
        return name
    file = Path(name).name
    face = next((f for f in catalog() if cached_path(f).name == file), None)
    if face:
        return face["family"]
    stem = re.sub(r"\.(ttf|otf|ttc)(\.xz)?$", "", file, flags=re.I)
    stem = re.sub(r"-[0-9a-f]{12}$", "", stem)  # a supplied file's content tag
    alias = {"formsanskr": "Noto Sans KR", "formserifkr": "Noto Serif KR"}.get(stem.lower())
    return alias or re.sub(r"[-_](Regular|Normal)$", "", stem)


def commercial(name: str) -> tuple[str, str] | None:
    """Name and provider of a known commercial face, from a PDF font name."""
    key = re.sub(r"^[A-Z]{6}\+", "", name or "").lower().replace(" ", "").replace("-", "")
    return next((v for k, v in COMMERCIAL.items() if key.startswith(k)), None)
