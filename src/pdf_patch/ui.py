"""Local web UI for applicants and issuing agencies, served by the standard library.

Security: binds 127.0.0.1 on a random port, requires a per-run token on every API call
and checks the Host header (blocks DNS-rebinding pages from reading local documents).
Uploaded PDFs live only in a per-session temp directory and are removed on exit.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import os
import re
import struct
import secrets
import unicodedata
import shutil
import math
import sys
import tempfile
import threading
import time
import webbrowser
from collections import Counter, OrderedDict, defaultdict
from collections.abc import Callable, Generator, Iterator
from concurrent.futures import Executor, Future
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from typing import BinaryIO, Iterator
from urllib.parse import parse_qs, quote, unquote, urlparse
from zipfile import ZIP_DEFLATED, ZipFile

import pymupdf
from PIL import Image

from . import fill as filler
from . import batch, inspector, native_edit, ocr_donors, ocr_review, pdfsec, reflow, scanstyle
from . import kformat, overlay, policy, profile, session as applicant, stamp, verify
from .assets import samples
from . import ocr as local_ocr
from .fields import fix_mojibake, font_class
from .fields import VALID_PURPOSES, Field, detect_applicant_fields as detect_fields, guess_label, infer_style_at, row_context, unit_after
from .scanstyle import blank_samples
from .scan_types import REFUSAL_CODES, ScanRefusal
from .geometry import PixelRect, page_box, placements
from .i18n import LANGUAGES, current_language, catalog, choose_language, diagnostic, language, tr

SCALE = 2.0
THUMB_WIDTH_PX = 180.0
MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # 100 MiB
MAX_JSON_BYTES = 1 * 1024 * 1024  # 1 MiB
MAX_PHOTO_BYTES = 8 * 1024 * 1024
MAX_FONT_BYTES = 40 * 1024 * 1024
PDF_MAGIC = b"%PDF-"
CSP = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self'; object-src 'none'; "
    "img-src 'self' data: blob:; "
    "connect-src 'self'; "
    "base-uri 'none'; "
    "form-action 'self'; "
    "frame-ancestors 'none'"
)


def _html_path() -> str:
    here = os.path.join(os.path.dirname(__file__), "ui.html")
    if os.path.isfile(here):
        return here
    meipass = getattr(sys, "_MEIPASS", None)
    if getattr(sys, "frozen", False) and meipass:
        bundled = os.path.join(meipass, "pdf_patch", "ui.html")
        if os.path.isfile(bundled):
            return bundled
    return here


HTML = _html_path()


class UIError(ValueError):
    """Localized session or request validation error."""


class StaleRequest(UIError):
    """A newer document, revision or click superseded an in-flight request."""


class PageNotFound(LookupError):
    """Localized error for an unavailable page image."""


class PayloadTooLargeError(UIError):
    """Raised when an uploaded payload exceeds the configured byte limit."""


_SAFE_DETAIL_KEYS = frozenset({
    "metric", "failure_code", "measured", "expected", "tolerance",
    "extra_width_pt", "extra_height_pt", "max_chars", "reason", "error",
})


def edit_error(code: str, lang: str) -> dict:
    ko, en = (catalog(loc)["ui." + code] for loc in ("ko", "en"))
    suggestion = catalog(lang)["ui." + code + "Hint"]
    return dict(code=code, message_ko=ko, message_en=en, suggestion=suggestion,
                error=(ko if lang == "ko" else en) + " " + suggestion)


def scan_refusal_error(exc: ScanRefusal, lang: str) -> dict:
    payload = edit_error(exc.code, lang)
    safe_detail = {
        k: v for k, v in exc.detail.items()
        if k in _SAFE_DETAIL_KEYS and isinstance(v, (int, float, str)) or v is None and k in _SAFE_DETAIL_KEYS
    }
    if safe_detail:
        payload["detail"] = safe_detail
    if exc.code == "no_room":
        payload["extra_width_pt"] = float(exc.detail.get("extra_width_pt", 0.0))
        payload["extra_height_pt"] = float(exc.detail.get("extra_height_pt", 0.0))
    return payload


def _edit_error_code(exc: Exception) -> str:
    if isinstance(exc, ScanRefusal):
        return exc.code
    if isinstance(exc, native_edit.EditNotApplied):
        return "edit_not_applied"
    if isinstance(exc, MemoryError):
        return "edit_memory"
    if isinstance(exc, pdfsec.SecurityError):
        return "edit_forbidden"
    if any(s in str(exc).lower() for s in ("no font glyph", "font lacks", "no korean font", "cannot encode")):
        return "font_unavailable"
    return "edit_selection" if isinstance(exc, ValueError) else "edit_failed"


_EDIT_ROUTES = {"/api/edit-text", "/api/blocks", "/api/words", "/api/read-region", "/api/blank", "/api/hit"}


def default_output_path(src: str) -> str:
    """Return `<stem>.filled.pdf` next to `src`."""
    stem, ext = os.path.splitext(src)
    return f"{stem}.filled.pdf" if ext.lower() == ".pdf" else f"{src}.filled.pdf"


def sanitize_filename(name: str | None, fallback: str = "document.pdf") -> str:
    """Return a safe single-component PDF display filename (no path separators or control chars)."""
    raw = (name or "").replace("\\", "/")
    base = raw.rsplit("/", 1)[-1]
    cleaned = re.sub(r"[\x00-\x1f\x7f\"<>|:*?]+", "", base).strip().strip(".")
    if not cleaned:
        return fallback
    if not cleaned.lower().endswith(".pdf"):
        cleaned += ".pdf"
    return cleaned[:180]


def content_disposition_attachment(filename: str) -> str:
    """Format an ASCII-safe + RFC 5987 UTF-8 Content-Disposition header value."""
    safe = sanitize_filename(filename)
    stem, ext = os.path.splitext(safe)
    ascii_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-") or "filled"
    ascii_name = f"{ascii_stem}{ext.lower() or '.pdf'}"
    encoded = quote(safe, safe="")
    return f'attachment; filename="{ascii_name}"; filename*=UTF-8\'\'{encoded}'


def _remove_quietly(path: str | None) -> None:
    if not path:
        return
    try:
        os.remove(path)
    except OSError:
        pass


def _parse_pdf(
    path: str | None, data: bytes | None = None, *, eager_ocr: bool = False,
    progress: Callable[[int, int], None] | None = None, deferred: set[int] | None = None,
) -> tuple:
    """Open `path` (or in-memory `data`), verify it is an unencrypted PDF with >=1 page, and detect fields.

    Uploads are validated from memory so rejected bytes never touch the disk (on Windows an open
    handle would also keep a rejected temp file from being deleted)."""
    try:
        doc = pymupdf.open(stream=data, filetype="pdf") if data is not None else pymupdf.open(path)
    except Exception as exc:  # noqa: BLE001
        raise UIError(tr("err.open")) from exc
    with doc:
        if not doc.is_pdf:
            raise UIError(tr("err.pdf"))
        if doc.needs_pass:
            raise UIError(tr("err.password"))
        if doc.page_count <= 0:
            raise UIError(tr("err.noPages"))
        pages = doc.page_count
        sizes, rotations, scanned, image_only, fields = [], [], [], [], []
        printed, backdrops = set(), set()
        embedded = policy.read_from_xmp(policy.read_catalog_xmp(doc))
        if progress:
            progress(0, pages)
        for page in doc:
            p = page.number
            sizes.append((page.rect.width, page.rect.height))
            rotations.append(page.rotation_matrix)
            image_without_text = False
            has_images = bool(page.get_image_info())
            if has_images and filler.is_scanned(page):
                scanned.append(p + 1)
                printed.add(p + 1)
                image_without_text = not page.get_text("words")
                if image_without_text:
                    image_only.append(p + 1)
            elif has_images and page.get_images():
                info = inspector.classify_region(doc, page, page_box(page))
                image = info.top_image
                if info.route in (inspector.SCAN_IMAGE_ONLY, inspector.SCAN_WITH_TEXT_LAYER) or (
                    image and not image.imagemask and inspector.MIN_SCAN_IMAGE_COVERAGE <= image.page_coverage < .85
                ):
                    printed.add(p + 1)
                elif info.route == inspector.NATIVE_TEXT and image and image.page_coverage >= .85:
                    backdrops.add(p + 1)
            # The first page's text fields (about 0.1 s) come with the document, so an applicant sees
            # them at once. Later text pages and every scan page wait for the client (FIXR35).
            first_text_page = p == 0 and (p + 1) not in printed and (p + 1) not in backdrops
            if deferred is not None and not embedded and not eager_ocr and not first_text_page:
                deferred.add(p + 1)
            elif eager_ocr and image_without_text:
                try:
                    fields.extend(detect_fields(doc, p, ocr=True))
                except TypeError as exc:
                    if "ocr" not in str(exc):
                        raise
                    fields.extend(detect_fields(doc, p))
            else:
                fields.extend(detect_fields(doc, p))
            if progress:
                progress(p + 1, pages)
        if eager_ocr:
            image_only = []
        if embedded:
            for rule in embedded.fields:
                if rule.page > pages or (page_box(doc[rule.page - 1]) & rule.rect).is_empty:
                    raise UIError(tr("err.recipeBounds"))
        groups = _choice_groups(doc) if embedded else {}
    return pages, sizes, rotations, fields, scanned, image_only, (printed, backdrops), embedded, groups


def _choice_groups(doc: pymupdf.Document) -> dict[str, str]:
    """Issuer-defined sets of mutually exclusive checkboxes, in the pinned catalog."""
    kind, raw = doc.xref_get_key(doc.pdf_catalog(), "PDFPatchChoiceGroups")
    if kind == "null":
        return {}
    groups = json.loads(raw)
    if not isinstance(groups, dict) or not all(isinstance(v, str) for v in groups.values()):
        raise UIError(tr("err.request"))
    return groups


def _issued_groups(path: Path, digest: str) -> dict[str, str]:
    """Read UI checkbox groups from the issuer revision pinned by the verifier.

    Group metadata lives in a direct catalog string. The bytes of UI publications
    end in the PDF EOF marker and a newline. A later applicant revision cannot
    remove or replace a group in the pinned copy.
    """
    data = path.read_bytes()
    if b"/PDFPatchChoiceGroups" not in data:
        return {}
    hasher, previous = hashlib.sha256(), 0
    for marker in re.finditer(rb"%%EOF(?:\r\n|\n|\r)?", data):
        end = marker.end()
        hasher.update(memoryview(data)[previous:end])
        previous = end
        if hasher.hexdigest() == digest:
            with pymupdf.open(stream=data[:end], filetype="pdf") as issued:
                return _choice_groups(issued)
    raise UIError(tr("vcode.policy_base_mismatch"))


def _read_image(data: bytes) -> Image.Image:
    with Image.open(io.BytesIO(data), formats=("PNG", "JPEG")) as image:
        if image.width * image.height > 12_000_000:
            raise UIError(tr("ui.photoSize"))
        image.load()
        image.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
        return image.copy()


def _artwork(record: dict):
    if "png" in record:
        image = _read_image(base64.b64decode(record["png"], validate=True))
        if image.mode != "RGBA":
            raise UIError(tr("ui.sealError"))
        return image
    strokes = record["strokes"]
    if not isinstance(strokes, list) or sum(len(s) for s in strokes) > 12000:
        raise UIError(tr("err.request"))
    for stroke in strokes:
        for x, y in stroke:
            _number(x, 0, 600)
            _number(y, 0, 200)
    return stamp.signature_path(strokes)


def _masked_value(value: str, rule: policy.PolicyField | None) -> str:
    if policy.contains_full_rrn(value) or (rule and rule.kind == "rrn" and value):
        value = re.sub(r"^(\d{6})[- ]?[\d*•●]{7}$", r"\1-*******", value)
        if policy.contains_full_rrn(value):
            raise UIError(tr("ui.maskId"))
    return value


def _format_value(kind: str, value: str) -> str:
    formats = {"amount": kformat.amount_words, "date": kformat.format_date,
               "business": kformat.business_number, "corporate": kformat.corporate_number,
               "phone": kformat.landline, "mobile": kformat.mobile_phone}
    try:
        return formats[kind](value)
    except (ValueError, KeyError):
        raise UIError(tr("ui.badFormat")) from None


def _detect_page_fields(src: str, page: int) -> list[Field]:
    with pymupdf.open(src) as doc:
        return detect_fields(doc, page - 1)


def _observe_blank_words(source: str, page: int) -> dict:
    """Read the pristine page in the background analysis worker."""
    with pymupdf.open(source) as doc:
        pg = doc[page - 1]
        def displayed(words):
            return [{"rect": list(pymupdf.Rect(w[:4]) * pg.rotation_matrix), "text": w[4]} for w in words if w[4]]
        return dict(words=displayed(local_ocr.page_words(pg)) if local_ocr.available() else [],
                    layer=displayed(pg.get_text("words")),
                    ink=[{"rect": list(w[:4])} for w in _ink_words(pg)])


def _observe_scan_targets(source: str, page: int, scanned: bool, allow_ocr: bool) -> list[dict]:
    with pymupdf.open(source) as doc:
        return _word_targets(doc[page - 1], scanned, allow_ocr)


def _recognize_labels(src: str, page: int, fields: list[Field]) -> dict[str, str]:
    """Read names in a separate process. Use displayed coordinates for row/left/right tests."""
    if not fields or not local_ocr.available():
        return {}
    with pymupdf.open(src) as doc:
        pg = doc[page - 1]
        rotation = pg.rotation_matrix
        words = [(*(pymupdf.Rect(w[:4]) * rotation), *w[4:]) for w in local_ocr.page_words(pg)]
        labels = {}
        for field in fields:
            f = replace(field, rect=list(pymupdf.Rect(field.rect) * rotation))
            if f.kind == "gap":
                # The row heading names the entry; a neighbouring unit is a useful fallback.
                label = row_context(f, words) or unit_after(f, words) or guess_label(f, words)
            else:
                label = guess_label(f, words) or row_context(f, words)
            if label:
                labels[f.id] = label
        return labels


def _number(value, low: float, high: float) -> float:
    if type(value) not in (int, float) or not low <= value <= high:
        raise UIError(tr("err.range", low=low, high=high))
    return float(value)


def _style_override(style: dict, field: Field, scanned: list[int]) -> dict:
    """Validate a complete override independently of the inferred field style."""
    if not isinstance(style, dict):
        raise UIError(tr("err.style"))
    out = {}
    for key, val in style.items():
        if key in ("dx", "dy", "size_delta"):
            n = _number(val, -72, 72)
            if not (2 * n).is_integer():
                raise UIError(tr("err.halfPoint"))
            if n:
                out[key] = n
        elif key == "align" and val in ("left", "center", "right"):
            out[key] = val
        elif key == "font_class" and val in ("serif", "sans"):
            out[key] = val
        elif key == "ink_darkness" and field.page in scanned:
            out[key] = _number(val, 0, 100)
        else:
            raise UIError(tr("err.unsupportedStyle"))
    if field.kind == "checkbox" and out.keys() & {"size_delta", "align", "font_class"}:
        raise UIError(tr("err.checkStyle"))
    return out


def _ink_words(page: pymupdf.Page, clip: pymupdf.Rect | None = None) -> list[tuple]:
    """Locate printed runs in displayed pixels without recognizing the page."""
    import cv2
    import numpy as np

    scale = min(3, 2400 / max(page.rect.width, page.rect.height))
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csGRAY, alpha=False, clip=clip)
    if not pix.width or not pix.height:
        return []
    gray = np.frombuffer(pix.samples_mv, np.uint8).reshape(pix.height, pix.width)
    if np.median(gray[::8, ::8]) < 110:
        gray = 255 - gray
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY_INV, 31, 18)
    for kernel in ((max(25, int(page.rect.width * scale / 18)), 1),
                   (1, max(25, int(page.rect.height * scale / 18)))):
        rules = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones(kernel[::-1], np.uint8))
        ink = cv2.subtract(ink, rules)
    # First join strokes into characters. Then use the local character height
    # to distinguish letter spacing from the wider space between Korean words.
    letters = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(letters, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    chars = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if 1.2 * scale <= h <= 72 * scale and w >= 1 and w < pix.width * .8:
            chars.append(pymupdf.Rect((pix.x+x) / scale, (pix.y+y) / scale,
                                     (pix.x+x+w) / scale, (pix.y+y+h) / scale))
    rows = []
    for box in sorted(chars, key=lambda r: (r.y0 + r.y1, r.x0)):
        cy = (box.y0 + box.y1) / 2
        row = next((r for r in reversed(rows) if abs(r[0] - cy) <= .45 * max(r[1], box.height)), None)
        if row is None:
            rows.append([cy, box.height, [box]])
        else:
            row[2].append(box)
            if box.height > row[1]:
                row[:2] = [cy, box.height]
    words = []
    for line, (_, _, boxes) in enumerate(rows):
        height = max(b.y1 for b in boxes) - min(b.y0 for b in boxes)
        runs = []
        for box in sorted(boxes, key=lambda r: r.x0):
            if runs and box.x0 - runs[-1].x1 < max(1.5, .45 * height):
                runs[-1] |= box
            else:
                runs.append(box)
        for n, run in enumerate(runs):
            if run.height >= 2.2 and run.width >= 1:
                pad = min(1.6, max(.8, .09 * run.height))
                disp = (run + (-pad, -pad, pad, pad)) & page.rect
                words.append((*disp, None, line, 0, n))
    return words


def _blank_sample(boxes: list[pymupdf.Rect], pt: pymupdf.Point) -> pymupdf.Rect | None:
    return next(blank_samples(boxes, pt), None)


def blank_reference(words, at, rotation=pymupdf.Identity) -> tuple | None:
    """Return the original unrotated word for a click in displayed coordinates."""
    candidates = [(pymupdf.Rect(w[:4]) * rotation, w) for w in words if w[4] and w[4].strip()]
    near = _blank_sample([r for r, _ in candidates], pymupdf.Point(at))
    return next((w for r, w in candidates if r is near), None)


def blank_scan_words(page: pymupdf.Page, at: pymupdf.Point, *, dark: bool, allow_ocr: bool,
                     targets: Callable[[], list[dict]] | None = None) -> list:
    """Supply source words for a scan click, including print missed by a partial layer."""
    layer = page.get_text("words")
    if layer and dark:
        hits = targets() if targets else _word_targets(page, True, allow_ocr)
        return [(*(pymupdf.Rect(w["rect"]) * page.derotation_matrix), w["text"])
                for w in hits if w["text"]] or layer
    if not allow_ocr or not local_ocr.available():
        return layer
    if layer:
        ink = _blank_sample([pymupdf.Rect(w[:4]) for w in _ink_words(page)], at)
        if ink is None:
            return layer
        chosen = blank_reference(layer, at, page.rotation_matrix)
        if chosen and ink.intersects(pymupdf.Rect(chosen[:4]) * page.rotation_matrix):
            return layer
    # The layer has no word on the nearest printed run. Reading the source
    # avoids silently selecting a different column or an unrelated footer.
    try:
        return local_ocr.page_words(page) or layer
    except (ImportError, OSError, RuntimeError):
        return layer


def native_blank_reference(page: pymupdf.Page, pt: pymupdf.Point) -> tuple | None:
    """Pick a printed native word, excluding hidden search-layer lettering."""
    words = page.get_text("words")
    if words:
        spans = inspector.text_spans(page)
        if any(s.visibility != "visible" for s in spans):
            visible = [(pymupdf.Rect(s.bbox), [(pymupdf.Rect(b).tl+pymupdf.Rect(b).br)/2
                        for char, _, b in s.chars if not char.isspace()]) for s in spans if s.visibility == "visible"]
            def printed(box):
                return any(box.intersects(bounds) and any(pt in box for pt in centers)
                           for bounds, centers in visible)
            words = [w for w in words if printed(pymupdf.Rect(w[:4]))]
    return blank_reference(words, pt, page.rotation_matrix)


def _native_blank_style(page: pymupdf.Page, pt: pymupdf.Point, value: str = "") -> dict:
    """Read the authored style from the selected native word."""
    observation = _native_observation(page, pt, "")
    return _native_paint_style(observation, value)


def _native_observation(page, pt, revision):
    word = native_blank_reference(page, pt)
    if word is None:
        return scanstyle.measure_line_style(page, None, revision)
    box = pymupdf.Rect(word[:4])
    data = page.get_text("dict", clip=box, flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES)
    spans = [s for block in data["blocks"] for line in block.get("lines", []) for s in line["spans"]
             if s["text"].strip() and s.get("alpha", 255) and s.get("char_flags", 16) & 24]
    span = max(spans, key=lambda s: abs(pymupdf.Rect(s["bbox"]) & box), default=None)
    if not span:
        return scanstyle.measure_line_style(page, box, revision, word[4])
    face = fix_mojibake(span["font"].split("+")[-1])
    native = dict(source="text", font_name=face, font_class=font_class(face), color=span["color"], size_pt=span["size"])
    if (face in pymupdf.Base14_fontnames and face not in ("Symbol", "ZapfDingbats")
            and not page.rotation and any(f[2] == "Type1" and f[3] == face and not f[6]
            and (not f[0] or not page.parent.extract_font(f[0])[-1]) for f in page.get_fonts(full=True))):
        native.update(blank_standard=face, blank_baseline=span["origin"][1] - (box.y0 + box.y1) / 2)
    return scanstyle.measure_line_style(page, box, revision, word[4], native=native)


def _click_steps(source: str, page: int, scanned: bool, box: list | None,
                 point: tuple | None, text: str | None, allow_ocr: bool, *, displayed=None) -> Generator[pymupdf.Page | None, list | None, dict]:
    """Measure the exact immutable bytes named by the click."""
    yield
    data = Path(source).read_bytes()
    revision = hashlib.sha256(data).hexdigest()
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        pg = doc[page-1]
        if box is not None:
            if scanned and allow_ocr and sys.platform == "emscripten":
                # The browser recognizer runs asynchronously on the click worker.
                # Apply can synchronously consume that observed page after validating its pixels.
                key = ocr_donors.observation_key(pg)
                if ocr_donors.observed(key) is None:
                    ocr_donors.remember(key, (yield pg))
            return scanstyle.measure_line_style(pg, pymupdf.Rect(box)*pg.derotation_matrix, revision, text)
        at = pymupdf.Point(point)
        if scanned:
            return (yield from scanstyle.blank_reference_steps(pg, at, revision, recognize=allow_ocr, displayed=displayed))
        return _native_observation(pg, at, revision)


def _measure_click(args: tuple, marker: str | None) -> dict:
    with closing(_click_steps(*args)) as steps:
        words = None
        while marker is None or os.path.exists(marker):
            try:
                page = steps.send(words)
                words = None
                if page is not None and local_ocr.available():
                    try:
                        words = local_ocr.page_words(page)
                    except (ImportError, OSError, RuntimeError):
                        pass
            except StopIteration as done:
                return done.value
    raise StaleRequest(tr("err.stale"))


def _native_paint_style(observation, value):
    """Fit the entered spelling to the native metrics frozen at the paper click."""
    from . import clone_edit, fonts

    style = dict(observation.get("native", {}))
    if not style:
        return {}
    if value.isascii() and style.get("blank_standard"):
        return style
    style.pop("blank_standard", None)
    style.pop("blank_baseline", None)
    if not value or not observation.get("authored_ink"):
        return style
    with fonts.fonts_as_of(0.):  # the faces field values are drawn with (applicant.apply)
        chain = fonts.resolve(style["font_name"], style["font_class"])
        fallback = fonts.nanum_fallback(style["font_class"])
    if chain.exact or not fallback:
        return style
    source_height, source_bottom, source_stem = observation["authored_ink"]
    token = observation["text"]
    # Render the reference spelling in the fallback. Measuring both spellings
    # preserves the natural cap/x-height and descender differences across scripts.
    em = 160
    font = clone_edit._load_pil_font(chain.primary, em)
    example_h, example_bottom, example_stem, _ = clone_edit._render_probe_metrics(font, token[:128])
    output_h, output_bottom, output_stem, _ = clone_edit._render_probe_metrics(font, value[:64])
    if min(example_h, example_stem, output_stem, output_h) <= 0:
        return style
    scale = source_height / example_h
    thickness = max(0., (source_stem / example_stem - scale) * output_stem)
    thickness = min(thickness, .12 * em * scale)
    size = em * (scale - thickness / output_h)
    baseline = source_bottom - scale * example_bottom + (scale - size / em) * output_bottom - thickness / 2
    if not any(c.isalnum() for c in token):
        # Punctuation alone supplies an ink edge, but no reliable alphabetic baseline.
        baseline = source_bottom - size * output_bottom / em - thickness / 2
    style.update(size_pt=float(size), blank_baseline=float(baseline), blank_stroke=float(thickness))
    return style


def _slanted_ink_word(page: pymupdf.Page, word: applicant._SlantedWord) -> tuple | None:
    """Find the horizontal print through the first glyph of a tilted OCR token."""
    rotation = page.rotation_matrix
    first = word.first * rotation
    search = first + (-first.width, -.35 * first.height, first.width * len(word.text), .15 * first.height)
    # A decorative mark higher up can join two words in whole-page segmentation.
    for run in _ink_words(page, search & page.rect):
        box = pymupdf.Rect(run[:4])
        native = box * page.derotation_matrix
        if word.matches_print(native, rotation) and box.width > first.width and box.x1 < search.x1 - 1:
            return (*native, word.text, *run[5:])
    return None


def _hidden_run(spans: list, box: pymupdf.Rect, token: str, rotation: pymupdf.Matrix):
    """Map a visual OCR word back to characters in a possibly unspaced hidden line."""
    pad = min(12., (box * rotation).height * .55)
    local = box + (-pad, -pad, pad, pad)
    nearby = [s for s in spans if local.intersects(s.bbox)]
    box = box * rotation
    chars = [(ch, pymupdf.Rect(r) * rotation) for s in nearby for ch, _, r in s.chars
             if local.intersects(r) and not ch.isspace()]
    if not chars:
        return None
    # Assemble each baseline independently. On tight leading an OCR box can
    # include the descenders of one line and the capitals of the next.
    rows = []
    for item in sorted(chars, key=lambda c: c[1].y0+c[1].y1):
        r = item[1]
        if rows:
            ref = rows[-1][0][1]
            if abs((r.y0+r.y1-ref.y0-ref.y1)/2) <= .32*min(r.height, ref.height):
                rows[-1].append(item)
                continue
        rows.append([item])
    matches = []
    for row in rows:
        row.sort(key=lambda c: c[1].x0)
        if token:
            text = "".join(c for c, _ in row)
            matches.extend(row[m.start():m.end()] for m in re.finditer(re.escape(token), text))
    def distance(group):
        first, last = group[0][1], group[-1][1]
        return abs(first.x0-box.x0) + abs(last.x1-box.x1) + abs(first.y0+first.y1-box.y0-box.y1)
    if matches:
        run = min(matches, key=distance)
    else:
        candidates = [[(c, r) for c, r in row if (r.tl+r.br)/2 in box] for row in rows]
        run = min((g for g in candidates if g), key=distance, default=[])
    if not run:
        return None
    # A narrow interior strip avoids consuming the adjacent hidden characters.
    first, last = run[0][1], run[-1][1]
    left, right = first.x0 + first.width * .45, last.x1 - last.width * .45
    middle = (first.y0 + first.y1) / 2
    strip = pymupdf.Rect(left, middle - .25, right, middle + .25) * ~rotation
    return (token or "".join(c for c, _ in run), list(strip)) if local.contains(strip) else None


def _positioned_words(page: pymupdf.Page) -> Iterator[tuple]:
    """Split on explicit spaces and on Hancom's positioned, unencoded spaces."""
    flags = pymupdf.TEXTFLAGS_RAWDICT & ~pymupdf.TEXT_PRESERVE_IMAGES
    for block in page.get_text("rawdict", flags=flags)["blocks"]:
        for n, line in enumerate(block.get("lines", [])):
            chars = []
            box = pymupdf.Rect()
            for span in line["spans"]:
                for ch in span["chars"]:
                    r = pymupdf.Rect(ch["bbox"])
                    space = ch["c"].isspace()
                    gap = line["dir"][0] > .99 and r.x0 - box.x1 > .24 * span["size"]
                    if chars and (space or gap):
                        yield (*box, "".join(chars), block["number"], n, 0)
                        chars, box = [], pymupdf.Rect()
                    if not space:
                        chars.append(ch["c"])
                        box |= r
            if chars:
                yield (*box, "".join(chars), block["number"], n, 0)


def _native_words(page: pymupdf.Page, layer: list[tuple] | None = None) -> Iterator[tuple]:
    """Keep PDF words intact unless the page corroborates a position-only break."""
    layer = page.get_text("words") if layer is None else layer
    vocabulary = Counter(w[4] for w in layer)
    by_line = defaultdict(list)
    for part in _positioned_words(page):
        by_line[part[5:7]].append(part)
    for word in layer:
        text = word[4]
        if vocabulary[text] == 1:
            box = pymupdf.Rect(word[:4])
            parts = [p for p in by_line[word[5:7]] if box.contains(pymupdf.Rect(p[:4]))]
            if (len(parts) > 1 and "".join(p[4] for p in parts) == text
                    and (len(parts) > 2 or any(vocabulary[p[4]] for p in parts))):
                yield from parts
                continue
        yield word


def _register_hidden_runs(page: pymupdf.Page, targets: list[dict], ink_boxes: list[pymupdf.Rect]) -> None:
    """Correct a displaced layer when independent printed runs agree on its offset."""
    words = [(t, pymupdf.Rect(t["rect"])) for t in targets if t["layer_rect"] and t["text"]]
    matches = []
    for ink in ink_boxes:
        members = [(t, r) for t, r in words if (r.tl+r.br)/2 in ink]
        if not members:
            continue
        extent = pymupdf.Rect(members[0][1])
        for _, box in members[1:]:
            extent.include_rect(box)
        tolerance = max(2., .15*ink.height)
        if abs(ink.width-extent.width) > tolerance or abs(ink.height-extent.height) > tolerance:
            continue
        delta = (ink.tl+ink.br-extent.tl-extent.br)/2
        if (1.5 < abs(delta) <= min(12., .55*extent.height)
                and applicant._flat_dark_scan(page, ink * page.derotation_matrix, printed=True)):
            matches.append((delta, ink, members))
    for delta, ink, members in matches:
        if any(not ink.intersects(peer) and abs(offset-delta) <= 1. for offset, peer, _ in matches):
            shift = (delta.x, delta.y, delta.x, delta.y)
            for target, box in members:
                target["rect"] = list((box + shift) & page.rect)


def _conflicting_scan_target(page: pymupdf.Page, box: pymupdf.Rect, spelling: str, rows: list) -> bool:
    """Recognize hidden OCR spanning distinct printed rows or a strip of framed pictures."""
    if not spelling or not spelling.isascii():
        return False
    if not any(c.isalnum() for c in spelling):
        lines = {row[5] for row in rows if box.intersects(row[:4])
                 and box.height >= 2.5 * (row[3]-row[1])}
        return len(lines) >= 3 or box.width > 4*box.height*len(spelling)
    if not (spelling.isalnum() and len(spelling) > 1 and box.height >= 24
            and 1.5*box.height <= box.width <= 4*box.height):
        return False
    import cv2
    import numpy as np

    zoom = min(3., 480/max(box.height, box.width))
    pix = page.get_pixmap(clip=box, matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csGRAY)
    gray = np.frombuffer(pix.samples_mv, np.uint8).reshape(pix.height, pix.width)
    if not gray.size:
        return False
    _, dark = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    frames = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if .4*pix.height < h and .75*h < w < 1.5*h and cv2.contourArea(contour) > .92*w*h:
            frames.append((x, y, w, h))
    frames.sort()
    return (len(frames) >= 3 and sum(f[2] for f in frames) >= .85*pix.width and
            all(abs(a[1]-b[1]) < .1*a[3] and abs(a[3]-b[3]) < .1*a[3]
                for a,b in zip(frames, frames[1:])))


def _word_targets(page: pymupdf.Page, scanned: bool, allow_ocr: bool) -> list[dict]:
    rotation = page.rotation_matrix
    layer = page.get_text("words")
    outlines = []
    if not layer:
        # On an outlined slide there are no word boxes. Keep its character
        # paths clickable so a click explains the limitation instead of typing
        # over their ink. Full-page fills and rectangular panels are not text.
        outlines = [{"rect": list(box * rotation), "text": None, "line": "outline", "outline": True}
                    for box in inspector.outline_boxes(page)]
        if not scanned:
            return outlines
    if scanned:
        # Hit testing and the edit must address the same hidden character
        # centres, including horizontally scaled text in older MuPDF builds.
        with applicant._normalized_legacy_texttrace(page):
            spans = inspector.text_spans(page)
    else:
        spans = []
    hidden = [s for s in spans if s.visibility != "visible"]
    visible = [s for s in spans if s.visibility == "visible"]
    ink = _ink_words(page) if scanned else []
    ink_boxes = [pymupdf.Rect(w[:4]) for w in ink]
    centers = [(r.tl+r.br)/2 for r in ink_boxes]
    def needs_word_boxes(word):
        if len(word[4]) >= 8:
            return True
        box = pymupdf.Rect(word[:4]) * rotation
        return sum(c in box for c in centers) >= 2

    slanted = list(applicant.slanted_hidden_words(hidden, rotation))
    coarse = bool(slanted) or (hidden and any(needs_word_boxes(w) for w in layer))
    observed = []
    if coarse and allow_ocr:
        try:
            if local_ocr.available():
                observed = local_ocr.page_words(page)
        except (ImportError, OSError, RuntimeError):
            pass  # A readable PDF layer remains editable if a local OCR backend fails.
    if coarse and not observed:
        # Offline installations without recognition models can still use the
        # ink geometry to address characters that are already in the PDF.
        observed = [(*(pymupdf.Rect(w[:4]) * page.derotation_matrix), "", *w[5:]) for w in ink]
        for word in slanted:
            if run := _slanted_ink_word(page, word):
                observed.insert(0, run)
    targets = []
    disputed = [(w[4], pymupdf.Rect(w[:4])*rotation) for w in layer
                if hidden and not visible and _conflicting_scan_target(page, pymupdf.Rect(w[:4])*rotation, w[4], ink)]

    def add(rect, value, line, layer_rect=None, *, native=False):
        rect = pymupdf.Rect(rect) & page.rect
        if rect.is_empty:
            return
        if not native and any(value == spelling and rect.intersects(region) for spelling, region in disputed):
            return
        if not native and hidden and value and not any(c.isalnum() for c in value) and rect.width > 4*rect.height*len(value):
            return
        item = {"rect": list(rect), "text": value, "line": line, "layer_rect": layer_rect}
        if native:
            item["native"] = True
        if value and (not value.isprintable() or "\ufffd" in value):
            item["text"] = None
            # Routing an unreadable glyph only needs its paint visibility. A
            # full page parse per broken word stalls the browser on CID PDFs.
            source_box = rect * page.derotation_matrix
            item["native"] = not scanned or any(
                s.visibility == "visible" and source_box.intersects(s.bbox)
                and any(source_box.intersects(r) for _, _, r in s.chars) for s in spans)
        targets.append(item)

    for w in observed:
        rect = pymupdf.Rect(w[:4])
        full = next((word for word in slanted if word.text == w[4] and word.matches_print(rect, rotation)), None)
        match = (full.text, list(full.layer)) if full else _hidden_run(hidden, rect, w[4], rotation)
        if match:
            add(rect * rotation, match[0], f"ocr-{w[5]}-{w[6]}", match[1])
        elif w[4]:
            add(rect * rotation, w[4], f"ocr-{w[5]}-{w[6]}")
    optical = targets
    # A tracked word can extract as a separate PDF word for every letter.
    # Only coalesce those fragments when the word is also a single visible
    # ink run. A coarse OCR box spanning two printed words is insufficient.
    joined = []
    for target in optical:
        if not target["layer_rect"] or not target["text"] or len(target["text"]) < 2:
            continue
        r = pymupdf.Rect(target["rect"])
        if any(r.intersects(box) and abs(r & box) >= .65 * max(abs(r), abs(box)) for box in ink_boxes):
            strip = pymupdf.Rect(target["layer_rect"]) * rotation
            if strip.height <= 1:
                # Older MuPDF versions report a slightly different vertical
                # centre for each horizontally scaled letter on this baseline.
                joined.append((target["text"], strip + (0, -.18*r.height, 0, .18*r.height)))
    targets = []
    for w in layer if hidden else _native_words(page, layer):
        rect = pymupdf.Rect(w[:4])
        disp = rect * rotation
        native = not scanned or w[4] in "".join(
            c for s in visible if rect.intersects(s.bbox) for c, _, b in s.chars
            if rect.contains((pymupdf.Rect(b).tl + pymupdf.Rect(b).br) / 2))
        # Prefer optical subdivisions of an unspaced PDF line. When OCR
        # instead joins multiple source words, keep each clickable PDF word.
        if not native and observed and any(t["text"] and t["text"] in w[4] and t["layer_rect"]
                            and (pymupdf.Rect(t["rect"]).tl + pymupdf.Rect(t["rect"]).br)/2 in disp
                            for t in optical):
            continue
        match = _hidden_run(hidden, rect, w[4], rotation) if hidden and not native else None
        if match and any(w[4] != token and w[4] in token and strip.contains(pymupdf.Rect(match[1])*rotation)
                         for token, strip in joined):
            continue
        if match and not native:
            # When OCR misreads a letter (e.g. O/0), the PDF spelling is still
            # usable. Take the printed box if both map to the same hidden run.
            corresponding = [t for t in optical if t["layer_rect"] == match[1]
                             and t["text"] and len(t["text"]) == len(w[4])
                             and sum(a != b for a, b in zip(t["text"], w[4])) == 1
                             and abs(disp & pymupdf.Rect(t["rect"])) >= .65 * abs(disp)]
            if len(corresponding) == 1:
                corresponding[0]["text"] = w[4]
                continue
        add(disp, w[4], f"text-{w[5]}-{w[6]}", match[1] if match else None, native=native)
    if hidden and not coarse and not visible:
        _register_hidden_runs(page, targets, ink_boxes)
    targets.extend(optical)
    targets.extend(outlines)
    if scanned:
        # Image-only pages may already have hidden words from earlier edits.
        # Keep the rest of the page interactive as well.
        covered = [pymupdf.Rect(t["rect"]) for t in targets]
        for w in ink:
            rect = pymupdf.Rect(w[:4])
            if not any(abs(rect & r) > .35 * abs(rect) for r in covered):
                add(rect, None, f"ink-{w[5]}")
    return targets


def _region_words(page: pymupdf.Page, box: pymupdf.Rect) -> list[dict]:
    """Run the local reader on the selected pixels with a clean margin for detection."""
    scale = min(3, 2400 / max(box.width, box.height))
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=box, alpha=False)
    pad = 12
    with pymupdf.open() as crop:
        pg = crop.new_page(width=box.width + 2 * pad, height=box.height + 2 * pad)
        pg.insert_image(pymupdf.Rect(pad, pad, pad + box.width, pad + box.height), pixmap=pix)
        # Stable bytes also let the browser bind its asynchronous ORT observations
        # to precisely this crop when it dispatches the synchronous reader again.
        data = crop.tobytes(no_new_id=True)
    with pymupdf.open(stream=data) as crop:
        result = local_ocr.page_words(crop[0])
    offset = (box.x0 - pad, box.y0 - pad) * 2
    return [{"rect": list((pymupdf.Rect(w[:4]) + offset) & box), "text": w[4]} for w in result]


def _appended_words_drawn(source, page, selected, area, clicked: str, added: list[str], report: dict, saved,
                          to_px, changed=None) -> bool:
    """Whole words appended after a clicked word that keeps its own print.

    With the writer's plan, every planned word must read back at its planned place
    and each new word must show visible glyph ink there. Without a plan, only a scan
    edit whose own quality gate passed is read back in order after the click; other
    writers keep refusing such appends, as before.
    """
    import numpy as np

    words = [(w[4], pymupdf.Rect(w[:4])) for w in page.get_text("words")]
    before: dict[str, list] = defaultdict(list)  # source words by text
    for w in source.get_text("words"):
        before[w[4]].append(pymupdf.Rect(w[:4]))
    source_words = [r for rects in before.values() for r in rects]
    saved_glyphs = [(ch["c"], pymupdf.Rect(ch["bbox"])) for b in page.get_text("rawdict")["blocks"]
                    for ln in b.get("lines", ()) for sp in ln["spans"] for ch in sp["chars"]]
    placed = report.get("placed_words")
    if placed:
        boxes = [pymupdf.Rect(x0, y0, x1, y1) for _, x0, y0, x1, y1, _ in placed]
        # Planned boxes in a coarse grid, to look only at the few near a printed word.
        cell = 2 * max(max(b.height for b in boxes), 1.)
        grid: dict[tuple[int, int], list[int]] = defaultdict(list)
        grown = []
        for i, b in enumerate(boxes):
            pad = .15 * b.height
            g = b + (-pad, -pad, pad, pad)
            grown.append(g)
            for gx in range(int(g.x0 // cell), int(g.x1 // cell) + 1):
                for gy in range(int(g.y0 // cell), int(g.y1 // cell) + 1):
                    grid[gx, gy].append(i)
        paint = _PaintLog(page)
        found: list[list] = [[] for _ in placed]
        for t, r in words:
            c = (r.tl + r.br) / 2
            # A printed word belongs to the planned word whose box holds its centre and
            # that it overlaps most; untouched neighbours (above, below or beside) do not.
            near = [i for i in grid.get((int(c.x // cell), int(c.y // cell)), ()) if grown[i].contains(c)]
            if near:
                i = max(near, key=lambda i: abs(r & boxes[i]))
                found[i].append((t, r))
        for (text, *_, new), box, pieces in zip(placed, boxes, found):
            pieces.sort(key=lambda w: (w[1].x0, w[1].y0))
            if "".join(t for t, _ in pieces) != "".join(text.split()):
                return False
            # One planned word is one printed word: no visible space inside it.
            em = min(box.width, box.height) if len(text) > 1 else box.height
            if any(max(b.x0 - a.x1, b.y0 - a.y1) > .12 * em for (_, a), (_, b) in zip(pieces, pieces[1:])):
                return False
            alone = None if any(r.intersects(box) for r in source_words) else [
                (c, g) for c, g in saved_glyphs if box.contains((g.tl + g.br) / 2)]
            if new and not any(abs(r & box) >= .5 * abs(box) for r in before.get(text, ())) and (
                    paint.covered_later(box) or not _glyph_ink(box, text, saved, to_px, np, changed, alone)):
                return False
        return True
    gate = report.get("scan_gate") or {}
    if gate.get("ok") is not True:
        return False
    tolerance = .5 * selected.height
    region = area + (-tolerance, -tolerance, tolerance, tolerance)
    pool = [(t, r) for t, r in words if r.intersects(region)]

    def same_line(a, b):
        return min(a.y1, b.y1) - max(a.y0, b.y0) > .3 * min(a.height, b.height)

    def following(prev):
        # Reading order: the next word to the right on this line, else the first on the next line.
        right = [w for w in pool if same_line(w[1], prev) and w[1].x0 >= prev.x1 - 1]
        if right:
            return min(right, key=lambda w: w[1].x0), True
        below = [w for w in pool if w[1].y0 > (prev.y0 + prev.y1) / 2 and not same_line(w[1], prev)]
        if not below:
            return None, False
        line = [w for w in below if same_line(w[1], min(below, key=lambda w: w[1].y0)[1])]
        return min(line, key=lambda w: w[1].x0), False

    for t, r in pool:
        if t != clicked or not r.intersects(selected):
            continue
        prev = r
        for token in added:
            text = ""
            while len(text) < len(token):
                nxt, on_line = following(prev)
                if nxt is None:
                    return False
                piece, box = nxt
                if on_line and (text or box.x0 - prev.x1 > 1.5 * selected.height):
                    return False  # a token split by a space, or a word far off in another column
                text += piece
                prev = box
            if text != token:
                return False
        return True
    return False


class _PaintLog:
    """A page's paint operations in order, indexed by position."""

    COVERING = ("fill-path", "stroke-path", "fill-image", "fill-imgmask", "fill-shade")

    def __init__(self, page, cell: float = 24.):
        self.items = [(kind, pymupdf.Rect(r)) for kind, r in page.get_bboxlog()]
        self.cell, self.grid = cell, defaultdict(list)
        for i, (_, r) in enumerate(self.items):
            if r.is_empty or r.is_infinite or abs(r) > 4 * abs(page.rect):
                continue
            for key in self._cells(r):
                self.grid[key].append(i)

    def _cells(self, r):
        c = self.cell
        return ((x, y) for x in range(int(r.x0 // c), int(r.x1 // c) + 1)
                for y in range(int(r.y0 // c), int(r.y1 // c) + 1))

    def covered_later(self, box) -> bool:
        """Whether artwork painted after the text in ``box`` covers part of it."""
        near = sorted({i for key in self._cells(box) for i in self.grid.get(key, ())})
        text = [i for i in near if self.items[i][0].endswith("-text")
                and abs(self.items[i][1] & box) > .25 * abs(self.items[i][1])]
        if not text:
            return False
        last = max(text)
        return any(i > last and self.items[i][0] in self.COVERING and abs(self.items[i][1] & box) > .05 * abs(box)
                   for i in near)


def _glyph_ink(box, text, saved, to_px, np, changed=None, alone=None) -> bool:
    """Visible new glyphs inside a planned word box: not blank, invisible, a stray rule,
    or covered by later artwork. The save must have changed the box across the height of
    the type, so print or panels already on the page cannot stand in for the word."""
    r = (box * to_px).irect & pymupdf.IRect(0, 0, saved.shape[1], saved.shape[0])
    if r.is_empty:
        return False
    now = saved[r.y0:r.y1, r.x0:r.x1].astype(int)
    background = np.median(now.reshape(-1, 3), axis=0)
    ink = np.abs(now - background).max(axis=2) > 24  # light and coloured print too
    fresh = ink & changed[r.y0:r.y1, r.x0:r.x1] if changed is not None else ink
    if not ink.any() or not fresh.any():
        return False
    if not any(ch.isalnum() for ch in text):
        return True  # punctuation such as "-" or "." is small by nature

    def extent(mask, axis):
        hits = np.flatnonzero(mask.any(axis=axis))
        return hits[-1] - hits[0] + 1 if hits.size else 0

    h, w = ink.shape
    # Letters fill a good part of their box both ways, whatever the text direction.
    if extent(ink, 1) < .25 * h or extent(ink, 0) < .25 * w:
        return False
    # The new print spans the type's height (across the line), though a letter it shares
    # with a word printed there before ("Beta" -> "BetaX") may leave some columns alike.
    letters = sum(not ch.isspace() for ch in text)
    if letters > 1:
        if not (extent(fresh, 1) >= .25 * h if w >= h else extent(fresh, 0) >= .25 * w):
            return False
        if alone is not None:
            # A word where nothing was printed before: every letter, at the place the saved
            # page prints it, shows new print (no white-on-white or clipped letter).
            glyphs = [(c, g) for c, g in alone if not c.isspace()]
            if len(glyphs) != letters:
                return False
            boxes = [(c, (g * to_px).irect) for c, g in glyphs]
            # The writing direction from where the letters sit, not from the box's shape
            # (a short word such as "to" is taller than it is wide).
            xs = [(q.x0 + q.x1) / 2 for _, q in boxes]
            ys = [(q.y0 + q.y1) / 2 for _, q in boxes]
            across = max(xs) - min(xs) >= max(ys) - min(ys) if len(boxes) > 1 else True
            for c, q in boxes:
                # The middle half of each letter's advance: a slanted neighbour reaches
                # into the edges of a letter's advance, not its middle.
                if across:
                    cut = q.width // 4
                    a, b = q.x0 + cut - r.x0, q.x1 - cut - r.x0
                    part = fresh[:, max(0, a):max(0, b, a + 1)]
                else:
                    cut = q.height // 4
                    a, b = q.y0 + cut - r.y0, q.y1 - cut - r.y0
                    part = fresh[max(0, a):max(0, b, a + 1), :]
                if not part.any():
                    return False
        return True
    return extent(fresh, 1) >= .25 * h and extent(fresh, 0) >= .25 * w


def _check_saved_edit(previous, candidate, edit, report, displayed=None):
    """Publish only a readable change at the selection in the saved revision."""
    import numpy as np

    with pymupdf.open(previous) as old, pymupdf.open(candidate) as saved:
        source, page = old[edit.page-1], saved[edit.page-1]
        selected = pymupdf.Rect(edit.rect)
        area = pymupdf.Rect(report.get("affected_rect") or report.get("rect") or selected)
        if edit.scope == "page":
            area = page_box(page)
        if edit.kind == "type_scan":
            # The full-page comparison below also checks the selected pixels.
            # Avoid two more JPEG 2000 decodes just to compare a clipped render.
            reading = area + (-4, -4, 4, 4)
            words = [w[4] for w in page.get_text("words") if pymupdf.Rect(w[:4]).intersects(reading)]
            if "".join(edit.value.split()) not in "".join(words):
                raise native_edit.EditNotApplied("saved replacement could not be read back in the blank region")
        elif report.get("affected_rect"):
            reflow.verify_reflow(source.get_displaylist(), page, {"affected_rect": list(area)}, edit.value)
        else:
            native_edit.verify_edit(source.get_displaylist(), page, selected, edit.value)
        if edit.kind == "type_scan":
            selected = pymupdf.Rect(edit.blank_bounds or area)
            area = selected
        else:
            area |= selected
        # Rendering a clip can round image samples differently than rendering
        # the actual page. Compare the saved full pages on the same device grid.
        scale = min(2., 3072 / max(page.rect.width, page.rect.height))
        matrix = pymupdf.Matrix(scale, scale)
        a = displayed if displayed is not None else source.get_pixmap(matrix=matrix, alpha=False)
        b = page.get_pixmap(matrix=matrix, alpha=False)
        if a.irect != b.irect:
            raise native_edit.EditNotApplied("saved page dimensions changed")
        def rgb(pix):
            return np.frombuffer(pix.samples_mv, np.uint8).reshape(pix.height, pix.width, 3)
        changed = np.any(rgb(a) != rgb(b), axis=2)
        def crop(box):
            r = (box * page.rotation_matrix * matrix).irect & b.irect
            return changed[r.y0:r.y1, r.x0:r.x1]
        if not crop(selected).any():
            # A right-aligned prepend keeps every pixel of the clicked suffix.
            # Verify that the complete saved change darkens only the adjacent
            # prefix, and that the saved word spans both parts.
            prefix = pymupdf.Rect(report.get("prefix_ink_rect") or (0, 0, 0, 0))
            original = (edit.line_style or {}).get("text") or ""
            saved_words = [pymupdf.Rect(w[:4]) for w in page.get_text("words") if w[4] == edit.value]
            joins = (not prefix.is_empty and len(edit.value) > len(original) >= 4
                     and edit.value.endswith(original) and abs(prefix.x1-selected.x0) <= .55*selected.height
                     and prefix.x0 < selected.x0 and area.contains(prefix)
                     and any(w.intersects(prefix) and w.intersects(selected) for w in saved_words))
            # An append keeps the clicked word's own print (retained glyphs) and draws the
            # added letters to its right; the saved word must still span the click.
            appends = (not joins and len(edit.value) > len(original) > 0 and edit.value.startswith(original)
                       and crop(area).any() and any(w.intersects(selected) and w.x1 > selected.x1
                                                    for w in saved_words))
            # Appending whole words keeps the clicked word as it was: it must still read
            # back at the click, and the saved text must carry the full new value.
            # The clicked word is the one centred in the selection (font boxes of the
            # neighbouring lines overlap it).
            clicked = original or " ".join(w[4] for w in source.get_text("words")
                                           if selected.contains(pymupdf.Point((w[0]+w[2])/2, (w[1]+w[3])/2)))
            added = edit.value[len(clicked):].split()
            # Right-to-left text is laid out left to right by our writers: never accept growth.
            rtl = any(unicodedata.bidirectional(ch) in ("R", "AL") for ch in edit.value)
            if (not joins and not appends and not rtl and clicked and edit.value.startswith(clicked)
                    and edit.value[len(clicked):][:1].isspace() and added and crop(area).any()):
                appends = _appended_words_drawn(source, page, selected, area, clicked.split()[-1], added, report,
                                                rgb(b), page.rotation_matrix * matrix, changed)
            if appends:
                pass
            elif not joins:
                raise native_edit.EditNotApplied("no saved pixels changed at the edit")
            else:
                margin = 1/scale
                prefix_changes = crop(prefix + (-margin, -margin, margin, margin))
                if (int(prefix_changes.sum()) < 4 or prefix_changes.sum() != changed.sum()
                        or np.any(rgb(b)[changed] > rgb(a)[changed])):
                    raise native_edit.EditNotApplied("saved prefix changed the original print or paper")

        if edit.kind != "edit_text" and any("DCTDecode" in im[8] for im in source.get_images()):
            # A JPEG edit may affect adjacent samples in the intersecting MCU.
            for pl in placements(source):
                if not pl.xref or not pl.bbox.intersects(area):
                    continue
                if "DCTDecode" not in old.xref_get_key(pl.xref, "Filter")[1]:
                    continue
                with Image.open(io.BytesIO(old.extract_image(pl.xref)["image"])) as image:
                    w = 8 * max(layer[1] for layer in image.layer)
                    h = 8 * max(layer[2] for layer in image.layer)
                r = pl.pixel_rect_for(area)
                area |= pl.page_rect_of(PixelRect(r.x0//w*w, r.y0//h*h,
                    min(pl.width, -(-r.x1//w)*w), min(pl.height, -(-r.y1//h)*h)))
        margin = 1/scale
        crop(area + (-margin, -margin, margin, margin))[:] = False
        if changed.any():
            raise native_edit.EditNotApplied("saved pixels changed outside the layout region")


@dataclass
class _Checkpoint:
    state: tuple
    revision: str | None
    report: list[dict]

    def discard(self) -> None:
        _remove_quietly(self.revision)


class Session:
    """State for one local editor. Direct OCR callers can request eager field detection;
    browsers defer label recognition until the user preference is known.
    """

    def __init__(
        self,
        src: str | None = None,
        out: str | None = None,
        ocr: bool = False,
        max_upload_bytes: int = MAX_UPLOAD_BYTES,
        allow_ocr: bool = True,
        defer_ocr: bool = False,
        ocr_executor: Executor | None = None,
        analysis_progress: Callable[[int, int], None] | None = None,
        enforce_scan_gate: bool = False,
    ):
        self.batch_sheet: _BatchSheet | None = None
        self.enforce_scan_gate = bool(enforce_scan_gate)
        self.ocr = bool(ocr)
        self.allow_ocr = allow_ocr
        self._defer_fields = defer_ocr
        self.pending_pages: set[int] = set()
        self._eager_ocr = allow_ocr and ocr and not defer_ocr
        self._desktop_analysis = defer_ocr and ocr_executor is None
        self.ocr_pages: list[int] = []
        self.image_only: set[int] = set()
        self._ocr_pool = ocr_executor
        self.analysis_progress = analysis_progress
        self._ocr_jobs: dict[int, Future] = {}
        self._field_jobs: dict[int, Future] = {}
        self._style_pool: Executor | None = None
        self._style_job: Future | None = None
        self._style_marker: str | None = None
        self._style_request = None
        self._style_digest = (None, None)
        self._blank_jobs: dict[tuple, Future] = {}
        self._blank_words: OrderedDict[tuple, dict] = OrderedDict()
        self._displayed_scan = None
        self._blank_targets: OrderedDict[tuple, list[dict]] = OrderedDict()
        self._word_target_cache: OrderedDict[tuple, list[dict]] = OrderedDict()
        self.max_upload_bytes = int(max_upload_bytes)
        self.tmpdir = tempfile.mkdtemp(prefix="pdfpatch-")
        self.lock = threading.RLock()
        self.src: str | None = None
        self.out: str | None = None
        self.filename: str = ""
        self.uploaded: bool = False
        self.pages: int = 0
        self.sizes: list[tuple[float, float]] = []
        self.rotations: list[pymupdf.Matrix] = []
        self.fields: list[Field] = []
        self.detected: list[Field] = []
        self.scanned: list[int] = []
        self.overrides: dict[str, dict] = {}
        self._past: list[_Checkpoint] = []
        # (doc_id, version, edit, kind) of a text edit that drew characters in a stand-in face.
        self._stand_in: tuple | None = None
        self._future: list[_Checkpoint] = []
        self._free_seq = 0
        self.values: dict[str, str] = {}
        self.erase: set[str] = set()  # fields whose existing ink is cleared before writing
        self.preview: str | None = None
        self.version: int = 0
        self.doc_id: int = 0
        self.report: list[dict] = []
        self._upload_seq: int = 0
        self.policy: policy.Policy | None = None
        self.rules: dict[str, policy.PolicyField] = {}
        self.groups: dict[str, str] = {}
        self.prefilled: set[str] = set()
        self.printed_scans: set[int] = set()
        self.backdrop_pages: set[int] = set()
        self.edits: dict[str, applicant.TextEdit] = {}
        self.marks: dict[tuple[str, str], dict] = {}
        self.ops: list[tuple[str, str]] = []  # (field ID, entry/seal/signature) in paint order
        self.resume_audit: dict | None = None
        self.resumed = False
        self.input_path: str | None = None
        self.private: set[str] = set()
        self.seal: dict | None = None
        self.publication: str | None = None
        self.receipt_examples: dict[str, Path] = {}
        self.submission: str | None = None

        if src is not None:
            resolved_out = out if out is not None else default_output_path(src)
            try:
                self._load_local(src, resolved_out)
            except Exception:
                self.close()
                raise

    def close(self) -> None:
        """Delete the per-session temporary directory."""
        with self.lock:
            self._clear_batch()
            self._cancel_style()
            self.ocr_pages = []
            pool = self._ocr_pool
        for executor in (pool, self._style_pool):
            if executor:
                executor.shutdown(wait=True, cancel_futures=True)
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _clear_batch(self) -> None:
        if self.batch_sheet:
            self.batch_sheet.close()
            self.batch_sheet = None

    def _cleanup_previous(self, old_src: str | None, old_preview: str | None, old_uploaded: bool) -> None:
        if old_preview and old_preview != old_src:
            _remove_quietly(old_preview)
        if old_src and (old_uploaded or os.path.dirname(old_src) == self.tmpdir):
            _remove_quietly(old_src)

    def _load_local(self, src: str, out: str) -> None:
        deferred = set()
        pages, sizes, rotations, fields, scanned, image_only, routes, embedded, groups = _parse_pdf(
            src, eager_ocr=self._eager_ocr, deferred=deferred if self._defer_fields else None)
        audit = verify.verify(src) if embedded else None
        with self.lock:
            old_src, old_preview, old_uploaded = self.src, self.preview, self.uploaded
            self.src = self.input_path = src
            self.out = out
            self.filename = sanitize_filename(os.path.basename(src))
            self.uploaded = False
            self.pages = pages
            self.sizes = sizes
            self.rotations = rotations
            self._reset_edits(fields, scanned, image_only, routes, embedded, groups, audit)
            self.pending_pages = deferred
            self.preview = src
            self.version = 0
            self.doc_id += 1
            self.report = []
            self._cleanup_previous(old_src, old_preview, old_uploaded)

    def load_upload(self, data: bytes, filename: str | None = None, *, expected: tuple | None = None) -> dict:
        """Validate and load uploaded PDF bytes into the per-session temp directory."""
        if not data:
            raise UIError(tr("err.empty"))
        if len(data) > self.max_upload_bytes:
            limit_mb = max(1, self.max_upload_bytes // (1024 * 1024))
            raise PayloadTooLargeError(tr("err.large", mb=limit_mb))
        if not data.startswith(PDF_MAGIC):
            raise UIError(tr("err.magic"))

        with self.lock:
            if expected is not None and expected != (self.doc_id, self.version):
                raise StaleRequest(tr("err.stale"))
            self._upload_seq += 1
            sequence = self._upload_seq
            self._cancel_style()
        tmp_src = os.path.join(self.tmpdir, f"upload-{sequence}.pdf")

        def progress(done: int, total: int) -> None:
            if sequence != self._upload_seq:
                raise StaleRequest(tr("err.stale"))
            if self.analysis_progress:
                self.analysis_progress(done, total)

        deferred = set()
        pages, sizes, rotations, fields, scanned, image_only, routes, embedded, groups = _parse_pdf(
            None, data=data, eager_ocr=self._eager_ocr, progress=progress,
            deferred=deferred if self._defer_fields else None)
        try:
            with open(tmp_src, "wb") as fh:
                fh.write(data)
            audit = verify.verify(tmp_src) if embedded else None
        except Exception:
            _remove_quietly(tmp_src)
            raise

        with self.lock:
            if sequence != self._upload_seq:
                _remove_quietly(tmp_src)
                raise StaleRequest(tr("err.stale"))
            old_src, old_preview, old_uploaded = self.src, self.preview, self.uploaded
            self.src = tmp_src
            self.input_path = None
            self.out = None  # browser uploads save via download, never beside a previous CLI path
            self.filename = sanitize_filename(filename)
            self.uploaded = True
            self.pages = pages
            self.sizes = sizes
            self.rotations = rotations
            self._reset_edits(fields, scanned, image_only, routes, embedded, groups, audit)
            self.pending_pages = deferred
            self.preview = tmp_src
            self.version = 0
            self.doc_id += 1
            self.report = []
            self._cleanup_previous(old_src, old_preview, old_uploaded)
            return self._info_unlocked()

    def _ui_field(self, f: Field) -> dict:
        rule = self.rules.get(f.id)
        marker = f.style.get("sign_marker")
        return {**f.to_dict(include_purpose=True), "display_marker": list(pymupdf.Rect(marker) * self.rotations[f.page - 1]) if marker else None,
                "display_rect": list(pymupdf.Rect(f.rect) * self.rotations[f.page - 1]),
                "locked": self.policy is not None and rule is None, "rule": rule.to_dict() if rule else None,
                "group": self.groups.get(rule.name, "") if rule else ""}

    def _info_unlocked(self) -> dict:
        return {
            "loaded": self.src is not None,
            "doc_id": self.doc_id,
            "issued": self.policy is not None,
            "prefilled": sorted(self.prefilled),
            "marked": list(dict.fromkeys(fid for fid, kind in self.marks)),
            "can_resume": self.resume_audit is not None,
            "can_download": self.preview is not None and self.preview != self.src,
            "filename": self.filename,
            "uploaded": self.uploaded,
            "can_save_local": bool(self.out and not self.uploaded),
            "max_upload_bytes": self.max_upload_bytes,
            "pages": self.pages,
            "sizes": self.sizes,
            "version": self.version,
            "out": self.out,
            "ocr": self.ocr,
            "ocr_pages": self.ocr_pages,
            "pending_pages": sorted(self.pending_pages),
            "allow_ocr": self.allow_ocr,
            "fields": [self._ui_field(f) for f in self.fields],
            "values": dict(self.values),
            "erase": sorted(self.erase),
            "scanned_pages": sorted(self.printed_scans),
            "backdrop_pages": sorted(self.backdrop_pages),
            "overrides": self.overrides.copy(),
            "can_undo": bool(self._past),
            "can_redo": bool(self._future),
        }

    def info(self) -> dict:
        with self.lock:
            return self._info_unlocked()

    def _executor(self) -> Executor:
        if self._ocr_pool is None:
            import multiprocessing
            from concurrent.futures import ProcessPoolExecutor

            self._ocr_pool = ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn"))
        return self._ocr_pool

    def _merge_fields(self, page: int, found: list[Field]) -> None:
        if page not in self.pending_pages:
            return
        # Undo and redo can return to any earlier user edit. Source fields
        # discovered after a checkpoint also belong to that checkpoint.
        for fields in [self.detected, self.fields, *(c.state[0] for c in self._past + self._future)]:
            fields.extend(found)
            fields.sort(key=lambda f: f.page)
        self.pending_pages.remove(page)

    def analyze_page(self, doc_id: int, page: int) -> dict:
        """Analyze a source page without holding the desktop editing lock."""
        with self.lock:
            if doc_id != self.doc_id:
                raise UIError(tr("err.stale"))
            self._page_number(page)
            if page not in self.pending_pages:
                return self._info_unlocked()
            if page not in self._field_jobs:
                self._field_jobs[page] = self._executor().submit(_detect_page_fields, self.src, page)
            job = self._field_jobs[page]
        try:
            found = job.result()
        except Exception:
            with self.lock:
                if self._field_jobs.get(page) is job:
                    self._field_jobs.pop(page)
                if doc_id != self.doc_id:
                    raise UIError(tr("err.stale")) from None
            raise
        with self.lock:
            if doc_id != self.doc_id:
                raise UIError(tr("err.stale"))
            self._field_jobs.pop(page, None)
            self._merge_fields(page, found)
            return self._info_unlocked()

    def _analyze_all_fields(self) -> None:
        for page in sorted(self.pending_pages):
            self._finish_fields(page)

    def _finish_fields(self, page: int) -> None:
        job = self._field_jobs.get(page)
        self._merge_fields(page, job.result() if job else _detect_page_fields(self.src, page))

    def recognize_labels(self, doc_id: int, page: int) -> dict:
        """Share one OCR job per source page across requests, reloads and undo/redo."""
        with self.lock:
            if self.doc_id != doc_id or page not in self.ocr_pages:
                raise UIError(tr("err.ocr"))
            pending = page in self.pending_pages
        if pending:
            self.analyze_page(doc_id, page)
        with self.lock:
            if self.doc_id != doc_id:
                raise UIError(tr("err.stale"))
            if page not in self._ocr_jobs:
                fields = [f for f in self.detected if f.page == page and not f.label]
                self._ocr_jobs[page] = self._executor().submit(_recognize_labels, self.src, page, fields)
            job = self._ocr_jobs[page]
        try:
            labels = job.result()
        except Exception as exc:
            with self.lock:
                if self._ocr_jobs.get(page) is job:
                    self._ocr_jobs.pop(page)
            raise UIError(tr("err.ocr")) from exc
        return {"doc_id": doc_id, "labels": labels}

    def _reset_edits(self, fields: list[Field], scanned: list[int], image_only: list[int],
                     routes: tuple[set[int], set[int]],
                     embedded: policy.Policy | None, groups: dict, audit: dict | None,
                     rules: dict[str, policy.PolicyField] | None = None) -> None:
        self._clear_batch()
        for job in self._ocr_jobs.values():
            job.cancel()
        self._ocr_jobs.clear()
        for job in self._field_jobs.values():
            job.cancel()
        self._field_jobs.clear()
        self.pending_pages.clear()
        self._word_target_cache.clear()
        self._blank_targets.clear()
        self._cancel_style()
        self._style_digest = (None, None)
        self._blank_words.clear()
        self._displayed_scan = None
        for job in self._blank_jobs.values():
            job.cancel()
        self._blank_jobs.clear()
        self.ocr_pages = []
        self.image_only = set(image_only)
        if self.allow_ocr and image_only and (self._defer_fields or local_ocr.available()):
            self.ocr_pages = image_only
        self.policy, self.groups = embedded, groups
        self.rules = self._match_rules(fields, embedded, self.sizes, self.rotations) if rules is None else rules
        present = {f["name"] for f in audit["fields"] if f["filled"]} if audit else set()
        self.prefilled = {fid for fid, rule in self.rules.items() if rule.name in present}
        self.resume_audit = (audit if audit and audit["revisions"].get("policy_intact")
                             and audit["revisions"]["post_policy_count"] else None)
        self.resumed = False
        self.edits = {}
        self.ops = []
        self.marks, self.private, self.seal, self.publication = {}, set(), None, None
        self.detected = fields.copy()
        self.fields, self.scanned = fields, scanned
        self.printed_scans, self.backdrop_pages = routes
        self.values, self.erase, self.overrides = {}, set(), {}
        for item in self._past + self._future:
            item.discard()
        self._past.clear()
        self._future.clear()
        self._free_seq = len(fields)

    @staticmethod
    def _match_rules(
        fields: list[Field], embedded: policy.Policy | None, sizes: list, rotations: list,
    ) -> dict[str, policy.PolicyField]:
        rules = {}
        if embedded is None:
            return rules
        for n, rule in enumerate(embedded.fields):
            match = next((i for i, f in enumerate(fields) if f.page == rule.page and f.id not in rules
                          and max(abs(a - b) for a, b in zip(rule.rect, f.rect)) < .05), None)
            if match is None:
                match = len(fields)
                fields.append(Field(f"p{rule.page}-policy{n}", rule.page, "cell", rule.rect))
            f = fields[match]
            width, height = sizes[rule.page - 1]
            page = pymupdf.Rect(0, 0, width, height) * ~rotations[rule.page - 1]
            rect = list(pymupdf.Rect(rule.rect) & page)
            kind = "checkbox" if rule.kind == "checkbox" else ("cell" if f.kind == "checkbox" else f.kind)
            fields[match] = replace(f, label=rule.name, rect=rect, kind=kind)
            rules[f.id] = rule
        return rules

    def resume(self) -> dict:
        """Start a value-only draft on the clean issued bytes, retaining the local save destination."""
        with self.lock:
            if self.resume_audit is None:
                raise UIError(tr("err.request"))
            data, values = applicant.resume_values(self.src, self.resume_audit)
            pages, sizes, rotations, fields, scanned, image_only, routes, embedded, groups = _parse_pdf(
                None, data, eager_ocr=self._eager_ocr)
            rules = self._match_rules(fields, embedded, sizes, rotations)
            entries = [applicant.Entry(f, _masked_value(values[rules[f.id].name], rules[f.id])) for f in fields
                       if f.id in rules and rules[f.id].name in values]
            next_doc = self.doc_id + 1
            clean = str(Path(self.tmpdir) / f"issued-{next_doc}.pdf")
            preview = str(Path(self.tmpdir) / f"preview-{next_doc}-1.pdf")
            Path(clean).write_bytes(data)
            try:
                report = applicant.apply(clean, preview, entries)
            except Exception:
                _remove_quietly(clean)
                raise
            self._cleanup_previous(self.src, self.preview, self.uploaded)
            self.src, self.preview = clean, preview
            self.pages, self.sizes, self.rotations = pages, sizes, rotations
            self._reset_edits(fields, scanned, image_only, routes, embedded, groups, None, rules)
            self.values = {entry.field.id: entry.value for entry in entries}
            self.ops = [(fid, "entry") for fid in self.values]
            self.private = set(self.values)  # A reopened PDF does not establish consent to export personal data.
            self.resumed = True
            self.doc_id, self.version, self.report = next_doc, 1, report
            return self._info_unlocked()

    def _snapshot(self) -> tuple:
        # Fields and individual override dictionaries are replaced, never edited in place.
        return (self.fields.copy(), self.values.copy(), self.erase.copy(), self.overrides.copy(),
                self.marks.copy(), self.private.copy(), self.ops.copy(), self.edits.copy())

    def _restore(self, state: tuple) -> None:
        self.fields, self.values, self.erase, self.overrides, self.marks, self.private, self.ops, self.edits = state

    def _checkpoint(self, state: tuple) -> _Checkpoint:
        # Every preview has the same source prefix. Retain just its accepted
        # incremental revision, including the exact font subsets and audit log.
        revision = None
        if self.preview != self.src:
            revision = self.preview + ".revision"
            try:
                with open(self.preview, "rb") as stream, open(revision, "wb") as tail:
                    stream.seek(os.path.getsize(self.src))
                    shutil.copyfileobj(stream, tail)
            except OSError:
                _remove_quietly(revision)
                raise
        return _Checkpoint(state, revision, self.report)

    @contextmanager
    def _edit(self, text_edit: applicant.TextEdit | None = None):
        if self.resume_audit:
            raise UIError(tr("ui.resumeFirst"))
        before = self._snapshot()
        checkpoint = None
        try:
            yield
            if before == self._snapshot():
                return
            checkpoint = self._checkpoint(before)
            self._apply(text_edit)
        except Exception:
            self._restore(before)
            if checkpoint is not None:
                checkpoint.discard()
            raise
        self._past.append(checkpoint)
        for item in self._past[:-100] + self._future:
            item.discard()
        del self._past[:-100]
        self._future.clear()

    def _prepare_field(self, fid: str, *, aliases: bool = False) -> None:
        if self.pending_pages and isinstance(fid, str):
            match = re.fullmatch(r"p(\d{1,9})-f\d+", fid)
            if match and (page := int(match[1])) in self.pending_pages:
                self._finish_fields(page)
            elif not match and aliases and not any(f.id == fid for f in self.fields):
                self._analyze_all_fields()

    def _field(self, fid: str) -> Field:
        if self.src is None:
            raise UIError(tr("err.noDoc"))
        self._prepare_field(fid)
        for f in self.fields:
            if f.id == fid:
                return f
        raise UIError(tr("err.field"))

    def _editable(self, fid: str) -> Field:
        f = self._field(fid)
        if self.policy and fid not in self.rules:
            raise UIError(tr("ui.locked"))
        return f

    def _allow_design(self) -> None:
        if self.policy:
            raise UIError(tr("ui.locked"))

    def _set_override(self, field: Field, override: dict) -> None:
        style = _style_override(override, field, self.scanned)
        if self.policy and (style.get("dx") or style.get("dy")):
            raise UIError(tr("ui.locked"))
        if style:
            self.overrides[field.id] = style
        else:
            self.overrides.pop(field.id, None)

    def _set_entry(self, fid: str, value: str, erase: bool, override: dict | None) -> Field:
        if self.src is None:
            raise UIError(tr("err.noDoc"))
        try:
            field, _ = filler.match_values(self.fields, {fid: value})[0]
        except KeyError as exc:
            raise UIError(tr("err.field")) from exc
        self._editable(field.id)
        rule = self.rules.get(field.id)
        value = _masked_value(value, rule)
        if value and rule:
            errors = policy.validate_value(rule, value)
            if errors:
                raise UIError(tr("ui.badFormat"))
            group = self.groups.get(rule.name)
            if group and policy.is_checkbox_checked(value):
                for other, pf in self.rules.items():
                    if other != field.id and self.groups.get(pf.name) == group:
                        self.values.pop(other, None)
                        self._drop_op(other, "entry")
                        self.erase.discard(other)
                        self.private.discard(other)
        if value != self.values.get(field.id):
            self.private.discard(field.id)
        if value != self.values.get(field.id) or erase != (field.id in self.erase):
            self._drop_op(field.id, "entry")
        if override is not None:
            self._set_override(field, override)
        if erase:
            self.erase.add(field.id)
        else:
            self.erase.discard(field.id)
        if value or erase:
            self.values[field.id] = value
            if (field.id, "entry") not in self.ops:
                self.ops.append((field.id, "entry"))
        else:
            self._drop_op(field.id, "entry")
            self.values.pop(field.id, None)
        return field

    def _drop_op(self, fid: str, kind: str) -> None:
        if (fid, kind) in self.ops:
            self.ops.remove((fid, kind))

    def set_value(self, fid: str, value: str, erase: bool = False, override: dict | None = None) -> dict:
        with self.lock:
            self._prepare_field(fid, aliases=True)
            with self._edit():
                self._set_entry(fid, value, erase, override)
            return self._info_unlocked() | {"report": self.report}

    def set_style(self, fid: str, override: dict) -> dict:
        with self.lock:
            field = self._editable(fid)
            with self._edit():
                self._set_override(field, override)
            return self._info_unlocked() | {"report": self.report}

    def history(self, redo: bool) -> dict:
        with self.lock:
            prev, following = (self._future, self._past) if redo else (self._past, self._future)
            if not prev:
                raise UIError(tr("err.redo") if redo else tr("err.undo"))
            current = self._checkpoint(self._snapshot())
            target = prev[-1]
            dst = self.src
            if target.revision is not None:
                dst = self._next_preview()
                try:
                    shutil.copyfile(self.src, dst)
                    with open(target.revision, "rb") as tail, open(dst, "ab") as stream:
                        shutil.copyfileobj(tail, stream)
                except Exception:
                    current.discard()
                    _remove_quietly(dst)
                    raise
            self._restore(target.state)
            self._set_preview(dst, target.report)
            prev.pop().discard()
            following.append(current)
            return self._info_unlocked()

    def delete_field(self, fid: str) -> dict:
        with self.lock:
            self._allow_design()
            field = self._field(fid)
            with self._edit():
                self.fields.remove(field)
                self.ops = [op for op in self.ops if op[0] != fid]
                self.marks = {op: rec for op, rec in self.marks.items() if op[0] != fid}
                self.private.discard(fid)
                self.values.pop(fid, None)
                self.overrides.pop(fid, None)
                self.erase.discard(fid)
            return self._info_unlocked()

    def add_free(self, page: int, x: float | None = None, y: float | None = None,
                 rect: list[float] | None = None) -> dict:
        with self.lock:
            self._allow_design()
            if self.src is None or not 1 <= page <= self.pages:
                raise UIError(tr("err.page"))
            w, h = self.sizes[page - 1]
            box = None
            if rect is not None:
                if not isinstance(rect, list) or len(rect) != 4:
                    raise UIError(tr("err.corners"))
                box = pymupdf.Rect([_number(v, 0, limit) for v, limit in zip(rect, (w, h, w, h))]).normalize()
                if box.width < 1 or box.height < 1:
                    raise UIError(tr("err.tiny"))
                x, y = box.x0, (box.y0 + box.y1) / 2
            pt = pymupdf.Point(_number(x, 0, w), _number(y, 0, h))
            self._free_seq += 1
            with pymupdf.open(self.src) as doc:
                pg = doc[page - 1]
                f = infer_style_at(doc, page - 1, pt * pg.derotation_matrix, f"p{page}-u{self._free_seq:02d}")
                if box is not None:
                    if "baseline_offset" in f.style:
                        old_top = (pymupdf.Rect(f.rect) * pg.rotation_matrix).y0
                        f.style["baseline_offset"] += old_top - box.y0
                    f.rect = list(box * pg.derotation_matrix)
                if pymupdf.Rect(f.rect).is_empty:
                    raise UIError(tr("err.inside"))
            with self._edit():
                self.fields.append(f)
            return self._ui_field(f)

    def resize_field(self, fid: str, rect: list) -> dict:
        """Replace a field's displayed rectangle, keeping text at its relative baseline."""
        self._allow_design()
        field = self._field(fid)
        w, h = self.sizes[field.page - 1]
        if not isinstance(rect, list) or len(rect) != 4:
            raise UIError(tr("err.corners"))
        box = pymupdf.Rect([_number(v, 0, maximum) for v, maximum in zip(rect, (w, h, w, h))])
        if box.width < 1 or box.height < 1:
            raise UIError(tr("err.tiny"))
        rotation = self.rotations[field.page - 1]
        new_rect = list(box * ~rotation)
        style = field.style.copy()
        if "baseline_y" in style:
            style["baseline_y"] += new_rect[1] - field.rect[1]
        with self._edit():
            self.fields[self.fields.index(field)] = replace(field, rect=new_rect, style=style)
        return self.info()

    def preview_entry(self, fid: str, value: str, erase: bool, override: dict) -> bytes:
        """Render the draft page without changing the session, export or undo stacks."""
        with self.lock:
            self._prepare_field(fid, aliases=True)
            state = self._snapshot()
            try:
                field = self._set_entry(fid, value, erase, override)
                ops = self._operations(page=field.page)
                with tempfile.TemporaryDirectory(dir=self.tmpdir) as tmp:
                    path = self.src
                    if ops:
                        path = os.path.join(tmp, "draft.pdf")
                        applicant.apply(self.src, path, ops)
                    with pymupdf.open(path) as doc:
                        return doc[field.page - 1].get_pixmap(matrix=pymupdf.Matrix(SCALE, SCALE), alpha=False).tobytes("png")
            finally:
                self._restore(state)

    def _page_number(self, page: int) -> int:
        if type(page) is not int or not self.preview or not 1 <= page <= self.pages:
            raise UIError(tr("err.page"))
        return page

    def _box(self, page: int, rect, *, displayed: bool) -> pymupdf.Rect:
        w, h = self.sizes[self._page_number(page) - 1]
        if not isinstance(rect, list) or len(rect) != 4:
            raise UIError(tr("err.corners"))
        box = pymupdf.Rect([_number(v, -.02, max(w, h) + .02) for v in rect])
        display = box if displayed else box * self.rotations[page - 1]
        if box.is_empty or not pymupdf.Rect(-.02, -.02, w + .02, h + .02).contains(display):
            raise UIError(tr("err.inside"))
        return box

    @staticmethod
    def _page_word_cache_key(doc: pymupdf.Document, page: int, scanned: bool, allow: bool) -> tuple:
        """Content-addressed cache key for per-page word targets (never mutates version)."""
        pg = doc[page - 1]
        h = hashlib.blake2b(digest_size=16)
        h.update(f"{page}:{pg.rotation}:{tuple(round(v, 3) for v in pg.cropbox)}:".encode())
        for xref in pg.get_contents():
            if xref > 0:
                h.update(f"c{xref}:".encode())
                h.update(doc.xref_stream_raw(xref) or b"")
        for xobj in pg.get_xobjects():
            xxref = xobj[0]
            if xxref > 0:
                raw_x = doc.xref_stream_raw(xxref) or b""
                h.update(f"x{xxref}:".encode())
                h.update(len(raw_x).to_bytes(8, "little", signed=False))
                h.update(raw_x[:256])
                h.update(raw_x[-256:])
        for im in pg.get_images(full=True):
            ixref = im[0]
            h.update(f"i{ixref}:{im[1]}:{im[2]}x{im[3]}:{im[8]}:".encode())
            if ixref > 0:
                raw = doc.xref_stream_raw(ixref) or b""
                h.update(len(raw).to_bytes(8, "little", signed=False))
                h.update(raw[:512])
                h.update(raw[-512:])
        return (
            page,
            h.digest(),
            scanned,
            allow,
            bool(local_ocr.available()) if allow else False,
            id(local_ocr.page_words),
        )

    def word_targets(self, page: int) -> list[dict]:
        self._allow_design()
        self._page_number(page)
        with pymupdf.open(self.preview) as doc:
            scanned, allow = page in self.printed_scans, self.allow_ocr and page not in self.image_only
            key = self._page_word_cache_key(doc, page, scanned, allow)
            cached = self._word_target_cache.get(key)
            if cached is None:
                cached = _word_targets(doc[page - 1], scanned, allow)
        return self._remember_targets(page, key, cached)

    def _remember_targets(self, page, key, cached):
        self._word_target_cache[key] = cached
        self._word_target_cache.move_to_end(key)
        if len(self._word_target_cache) > 16:
            self._word_target_cache.popitem(last=False)
        revision = (self.preview, page)
        self._blank_targets[revision] = cached
        self._blank_targets.move_to_end(revision)
        if len(self._blank_targets) > 16:
            self._blank_targets.popitem(last=False)
        return [dict(item) for item in cached]

    def prefetch_scan_targets(self, body: dict) -> dict:
        """Let a paper edit overtake speculative OCR on the desktop."""
        with self.lock:
            self._allow_design()
            page = self._page_number(body["page"])
            revision = (self.doc_id, self.version, page)
            if (body.get("doc_id", self.doc_id), body.get("version", self.version)) != revision[:2]:
                return {"words": [], "stale": True}
            source = self.preview
            scanned, allow = page in self.printed_scans, self.allow_ocr and page not in self.image_only
            doc = pymupdf.open(source)
        with doc:
            key = self._page_word_cache_key(doc, page, scanned, allow)
        with self.lock:
            if revision[:2] != (self.doc_id, self.version):
                return {"words": [], "stale": True}
            if key in self._word_target_cache:
                return {"words": self._remember_targets(page, key, self._word_target_cache[key])}
            job_key = (*revision, "targets")
            if job_key not in self._blank_jobs:
                self._blank_jobs[job_key] = self._executor().submit(
                    _observe_scan_targets, source, page, scanned, allow)
            job = self._blank_jobs[job_key]
        try:
            hits = job.result()
        except Exception:
            with self.lock:
                if revision[:2] != (self.doc_id, self.version):
                    return {"words": [], "stale": True}
            raise
        finally:
            with self.lock:
                self._blank_jobs.pop(job_key, None)
        with self.lock:
            if revision[:2] != (self.doc_id, self.version):
                return {"words": [], "stale": True}
            return {"words": self._remember_targets(page, key, hits)}

    def blank_words(self, body: dict) -> dict:
        """Observe source words before typing, without holding the edit lock through OCR."""
        with self.lock:
            self._allow_design()
            page = self._page_number(body["page"])
            revision = (self.doc_id, self.version, page)
            if (body.get("doc_id"), body.get("version")) != revision[:2]:
                return {"stale": True}
            if page not in self.printed_scans or not self.allow_ocr:
                return {"words": []}
            words = self._blank_words.get(revision)
            if words is not None:
                return words
            if revision not in self._blank_jobs:
                self._blank_jobs[revision] = self._executor().submit(_observe_blank_words, self.preview, page)
            job = self._blank_jobs[revision]
        try:
            observations = job.result()
        except Exception:
            with self.lock:
                self._blank_jobs.pop(revision, None)
                if revision[:2] != (self.doc_id, self.version):
                    return {"stale": True}
            raise
        with self.lock:
            self._blank_jobs.pop(revision, None)
            if revision[:2] != (self.doc_id, self.version):
                return {"stale": True}
            self._blank_words[revision] = observations
            if len(self._blank_words) > 8:
                self._blank_words.popitem(last=False)
        return observations

    def has_ink(self, page: int, rect: list) -> bool:
        """Check a missed scan hit locally before offering a blank insertion."""
        import numpy as np
        box = self._box(page, rect, displayed=True)
        with pymupdf.open(self.preview) as doc:
            pg = doc[page-1]
            crop = pg.get_pixmap(matrix=pymupdf.Matrix(2, 2), clip=box, colorspace=pymupdf.csGRAY)
            pixels = np.frombuffer(crop.samples_mv, np.uint8)
            if not pixels.size:
                return False
            if page in self.backdrop_pages or np.percentile(pixels, 90) < 96:
                # A native poster can also include raster lettering. Compare a
                # missed click with the local palette on its surrounding collar.
                halo = (box + (-12, -12, 12, 12)) & pg.rect
                pix = pg.get_pixmap(matrix=pymupdf.Matrix(2, 2), clip=halo, alpha=False)
                rgb = np.frombuffer(pix.samples_mv, np.uint8).reshape(pix.height, pix.width, 3)
                inner = (box * pymupdf.Matrix(2, 2)).irect & pix.irect
                ring = np.ones(rgb.shape[:2], bool)
                ring[inner.y0-pix.y:inner.y1-pix.y, inner.x0-pix.x:inner.x1-pix.x] = False
                if not ring.any() or ring.all():
                    return False
                lo, hi = np.percentile(rgb[ring], (12, 88), axis=0)
                samples = rgb[~ring]
                local_contrast = np.abs(np.median(samples, axis=0)-np.median(rgb[ring], axis=0))
                return bool(local_contrast.max() > 25 or
                            np.any((samples < lo-25) | (samples > hi+25), axis=1).sum() >= 3)
            return bool((pixels < max(36., np.percentile(pixels, 90)-28)).sum() >= 3)

    def read_region(self, page: int, rect: list, body: dict | None = None) -> list[dict]:
        with self.lock:
            revision = self.doc_id, self.version
            if body and (body.get("doc_id", self.doc_id), body.get("version", self.version)) != revision:
                raise StaleRequest(tr("err.stale"))
            box = self._box(page, rect, displayed=True)
            if not self.allow_ocr:
                return []
            doc = pymupdf.open(self.preview)
        with doc:
            words = _region_words(doc[page - 1], box) if local_ocr.available() else []
        with self.lock:
            if revision != (self.doc_id, self.version):
                raise StaleRequest(tr("err.stale"))
        return words

    def block_targets(self, page: int) -> list[dict]:
        self._allow_design()
        self._page_number(page)
        with pymupdf.open(self.preview) as doc:
            return reflow.paragraph_targets(doc[page - 1])

    def _cancel_style(self) -> None:
        _remove_quietly(self._style_marker)
        self._style_marker = self._style_request = None
        if self._style_job is not None:
            self._style_job.cancel()
            self._style_job = None

    def _style_revision(self) -> str:
        if self._style_digest[0] != self.preview:
            with open(self.preview, "rb") as fh:
                self._style_digest = self.preview, hashlib.file_digest(fh, "sha256").hexdigest()
        return self._style_digest[1]

    def _click_args(self, body: dict, *, recognize: bool = True) -> tuple:
        self._allow_design()
        page = self._page_number(body["page"])
        if (body.get("doc_id", self.doc_id), body.get("version", self.version)) != (self.doc_id, self.version):
            raise StaleRequest(tr("err.stale"))
        w, h = self.sizes[page - 1]
        box = list(self._box(page, body["rect"], displayed=True)) if "rect" in body else None
        point = None if box else (_number(body["x"], 0, w), _number(body["y"], 0, h))
        return self.preview, page, page in self.printed_scans, box, point, body.get("text"), recognize and self.allow_ocr

    def cancel_line_style(self, body: dict) -> None:
        with self.lock:
            if self._style_request == (body.get("doc_id"), body.get("version"), body.get("request_id")):
                self._cancel_style()

    def line_style(self, body: dict, *, recognize: bool = True) -> dict:
        """Measure a click on its immutable revision, outside the edit lock."""
        with self.lock:
            args = self._click_args(body, recognize=recognize)
            self._cancel_style()
            request = (self.doc_id, self.version, body.get("request_id"))
            self._style_request = request
            job = None
            if self._defer_fields:
                # A running process cannot cancel its Future. Retire this marker
                # on Escape, the next click, a document switch or a revision change.
                with tempfile.NamedTemporaryFile(dir=self.tmpdir, delete=False) as marker:
                    self._style_marker = marker.name
                try:
                    if self._desktop_analysis and self._style_pool is None:
                        import multiprocessing
                        from concurrent.futures import ProcessPoolExecutor

                        self._style_pool = ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn"))
                    pool = self._style_pool or self._executor()
                    job = self._style_job = pool.submit(_measure_click, args, marker.name)
                except Exception:
                    self._cancel_style()
                    raise
        try:
            result = job.result() if job else _measure_click(args, None)
        finally:
            with self.lock:
                if self._style_request is not request:
                    raise StaleRequest(tr("err.stale"))
                self._cancel_style()
        with self.lock:
            if request[:2] != (self.doc_id, self.version):
                raise StaleRequest(tr("err.stale"))
            self._style_digest = self.preview, result["source_revision"]
        return result

    def type_blank(self, body: dict) -> dict:
        """Insert at a paper click. Only a successful write enters the undo stack."""
        self._allow_design()
        if (body.get("doc_id", self.doc_id), body.get("version", self.version)) != (self.doc_id, self.version):
            raise StaleRequest(tr("err.stale"))
        if body.get("source_revision") not in (None, self._style_revision()):
            raise StaleRequest(tr("err.stale"))
        value = body["value"]
        if not isinstance(value, str) or not value.strip() or len(value) > 4096 or any(ord(c) < 32 for c in value):
            raise UIError(tr("err.request"))
        page = self._page_number(body["page"])
        w, h = self.sizes[page - 1]
        pt = pymupdf.Point(_number(body["x"], 0, w), _number(body["y"], 0, h))
        with pymupdf.open(self.preview) as doc:
            pg = doc[page - 1]
            inv = pg.derotation_matrix
            probe = pymupdf.Rect(pt.x-1, pt.y-1, pt.x+1, pt.y+1) & pg.rect
            route = inspector.classify_region(doc, pg, probe * inv).route
            if route == inspector.NATIVE_TEXT:
                raise UIError(tr("ui.editSelection"))
            if route == inspector.VECTOR_OUTLINES and any(box.contains(pt * inv) for box in inspector.outline_boxes(pg)):
                raise UIError(tr("ui.editSelection"))
            style = body.get("line_style")
            if style is not None:
                scanstyle.validate(style, page, pg.rect*inv)
                if style["source_revision"] != self._style_revision() or style["rotation"] != pg.rotation:
                    raise StaleRequest(tr("err.stale"))
            if page in self.printed_scans and route in (inspector.SCAN_IMAGE_ONLY, inspector.SCAN_WITH_TEXT_LAYER):
                if style is None:
                    # Older controllers may supply an explicitly selected rectangle.
                    ref = body.get("reference") or body.get("pixel_reference")
                    if ref is not None:
                        known = self._blank_words.get((self.doc_id, self.version, page), {})
                        label = next((item["text"] for item in known.get("words", []) if item["rect"] == ref), None)
                        style = self.line_style(dict(page=page, rect=ref, text=label))
                    else:
                        style = self.line_style(dict(page=page, x=pt.x, y=pt.y), recognize=False)
                near = pymupdf.Rect(style["rect"])*pg.rotation_matrix if style["rect"] else probe
                height = max(8., min(72., near.height))
                cy = pt.y + style.get("grid_shift_pt", 0.)
                # The narrow anchor records the click independently of the
                # editor bounds. Clipping a tall exemplar can move its midpoint.
                clearance = min(cy, pg.rect.height-cy)
                if 0 < clearance <= height/2:
                    height = clearance
                box = pymupdf.Rect(pt.x, cy-height/2, pt.x+1, cy+height/2) & pg.rect
                bounds = (self._box(page, body["rect"], displayed=True) if "rect" in body else
                          pymupdf.Rect(pt.x, pt.y-height, pt.x+220, pt.y+height) & pg.rect)
                if not bounds.contains(pt):
                    raise UIError(tr("err.inside"))
                edit = self._text_record("type_scan", page, list(box * inv), value, scope="blank",
                                         sample_rect=list(near * inv), sample_text=style["text"],
                                         blank_bounds=list(bounds * inv), line_style=style,
                                         fit="shrink" if body.get("blank_fallback") or "line_style" not in body else "auto")
            else:
                observation = style if style is not None else _native_observation(pg, pt, self._style_revision())
                style = _native_paint_style(observation, value)
                fid = f"p{page}-u{self._free_seq+1:02d}"
                if style:
                    field = Field(fid, page, "free", list(probe*inv), style={"baseline_y": (pt*inv).y})
                else:
                    field = Field(fid, page, "free", list((pymupdf.Rect(pt.x, pt.y-8, pt.x+220, pt.y+5)
                                                          & pg.rect)*inv), style={"size_pt": 10.})
                field.style["line_style"] = observation
                field.style["blank_at"] = list(pt)
                if style:
                    field.style.update(style)
                    size = style["size_pt"]
                    area = pymupdf.Rect(pt.x, pt.y-.8*size, pt.x+260, pt.y+.5*size) & pg.rect
                    field.rect = list(area * inv)
                    field.style["baseline_offset"] = pt.y + style.get("blank_baseline", .35*size) - area.y0
                if "rect" in body:
                    bounds = self._box(page, body["rect"], displayed=True)
                    if not bounds.contains(pt):
                        raise UIError(tr("err.inside"))
                    field.rect = list(bounds * inv)
                    size = field.style.get("size_pt") or 10.
                    field.style.update(size_pt=size, align="left", baseline_offset=pt.y - bounds.y0 +
                                       field.style.get("blank_baseline", .35 * size))
                edit = None
        with self._edit(edit):
            if edit:
                self._append_text(edit)
            else:
                self.fields.append(field)
                self._set_entry(field.id, value, False, None)
        if not edit:
            self._free_seq += 1
        result = self._info_unlocked()
        if self.report and "line_metrics" in self.report[-1]:
            result["line_metrics"] = self.report[-1]["line_metrics"]
        if self.report and "scan_gate" in self.report[-1]:
            result["scan_gate"] = self.report[-1]["scan_gate"]
        if self.report and "writer" in self.report[-1]:
            result["writer"] = self.report[-1]["writer"]
        return result

    def _append_text(self, edit: applicant.TextEdit):
        key = "edit-" + secrets.token_hex(8)
        self.edits[key] = edit
        self.ops.append((key, edit.kind))

    def _text_record(self, kind, page, rect, value, layer_rect=None, scope="fixed", fit="auto",
                     sample_rect=None, blank_bounds=None, sample_text=None, sample_peers=None, line_style=None) -> applicant.TextEdit:
        self._allow_design()
        multi = scope in ("paragraph", "page")
        if (kind not in ("edit_text", "edit_printed", "type_scan") or scope not in ("fixed", "word", "paragraph", "page", "blank")
                or (scope == "blank") != (kind == "type_scan") or (sample_rect is not None) != (scope == "blank")
                or (multi and kind != "edit_text") or fit not in ("auto", "shrink", "extend")
                or not isinstance(value, str) or len(value) > (131072 if multi else 4096)
                or any(ord(c) < 32 and not (multi and c == "\n") for c in value)):
            raise UIError(tr("err.request"))
        box = self._box(page, rect, displayed=False)
        if layer_rect is not None:
            layer_rect = list(self._box(page, layer_rect, displayed=False))
        if sample_rect is not None:
            sample_rect = list(self._box(page, sample_rect, displayed=False))
        if blank_bounds is not None:
            if scope != "blank":
                raise UIError(tr("err.request"))
            blank_bounds = list(self._box(page, blank_bounds, displayed=False))
        if sample_text is not None and (scope != "blank" or not isinstance(sample_text, str)):
            raise UIError(tr("err.request"))
        if sample_peers is not None:
            if scope != "blank" or not isinstance(sample_peers, list) or len(sample_peers) > 4:
                raise UIError(tr("err.request"))
            for word in sample_peers:
                if not isinstance(word, list) or len(word) != 5 or not isinstance(word[4], str):
                    raise UIError(tr("err.request"))
                self._box(page, word[:4], displayed=False)
        if line_style is not None:
            scanstyle.validate(line_style, page, pymupdf.Rect(0, 0, *self.sizes[page-1])*~self.rotations[page-1])
        return applicant.TextEdit(page, list(box), value, kind, layer_rect, scope, fit, sample_rect,
                                  blank_bounds, sample_text, sample_peers, line_style)

    def retry_text_edit(self, body: dict) -> dict:
        """Redraw the latest text edit now that a missing face is available.

        Only the edit that produced the stand-in, with nothing done since, can be
        redrawn. It replaces that result in place: history is untouched, and on any
        failure the document and its version stay exactly as they were.
        """
        with self.lock:
            self._allow_design()
            held = self._stand_in
            if (not held or held[:2] != (self.doc_id, self.version) or not self._past
                    or (body.get("doc_id"), body.get("version")) != (self.doc_id, self.version)):
                raise StaleRequest(tr("err.stale"))
            _, _, edit, kind = held
            pinned, edit.fonts_as_of = edit.fonts_as_of, None  # this edit may use the new face
            target = self._past[-1]
            before = self.src
            if target.revision is not None:
                before = os.path.join(self.tmpdir, f"retry-{secrets.token_hex(6)}.pdf")
            try:
                if target.revision is not None:
                    shutil.copyfile(self.src, before)
                    with open(target.revision, "rb") as tail, open(before, "ab") as stream:
                        shutil.copyfileobj(tail, stream)
                self._apply(edit, previous=before)
            except BaseException:
                edit.fonts_as_of = pinned
                raise
            finally:
                if before != self.src:
                    _remove_quietly(before)
            return self._text_result(edit, kind)

    def correct_text(self, body: dict) -> dict:
        if body.get("blank_fallback") and body.get("line_style") is not None:
            return self.type_blank(body)
        self._allow_design()
        if (body.get("doc_id", self.doc_id), body.get("version", self.version)) != (self.doc_id, self.version):
            raise StaleRequest(tr("err.stale"))
        if body.get("source_revision") not in (None, self._style_revision()):
            raise StaleRequest(tr("err.stale"))
        page = body["page"]
        display = self._box(page, body["rect"], displayed=True)
        rect = display * ~self.rotations[page - 1]
        with pymupdf.open(self.preview) as doc:
            pg = doc[page - 1]
            route = inspector.classify_region(doc, pg, rect).route
            page_rot = pg.rotation
        if route == inspector.NATIVE_TEXT:
            kind = "edit_text"
        elif route in (inspector.SCAN_IMAGE_ONLY, inspector.SCAN_WITH_TEXT_LAYER):
            kind = "edit_printed"
        else:
            raise UIError(tr("ui.editSelection"))
        style = body.get("line_style") if kind == "edit_printed" else None
        if style is not None and (style.get("source_revision") != self._style_revision()
                                  or style.get("rotation", page_rot) != page_rot):
            raise StaleRequest(tr("err.stale"))
        edit = self._text_record(kind, page, list(rect), body["value"], body.get("layer_rect"),
                                 body.get("scope", "word"), body.get("fit", "auto"), line_style=style)
        with self._edit(edit):
            self._append_text(edit)
        return self._text_result(edit, kind)

    def _text_result(self, edit: applicant.TextEdit, kind: str) -> dict:
        result = self._info_unlocked() | {"edit_overflow": self.report[-1].get("overflow", False)}
        if tail := self.report[-1].get("tail"):
            result["tail"] = tail
            if tail["warning_code"]:
                result["warning"] = {"code": tail["warning_code"], "message": tr("ui.marginOverrun")}
        notes = self.report[-1]
        if notes.get("stand_in_chars") and "warning" not in result:
            values = dict(chars=notes["stand_in_chars"], stand_in=notes.get("stand_in_font") or "")
            if notes.get("source_font_provider"):
                message = tr("ui.fontMissingCommercial", font=notes["source_font"],
                             provider=notes["source_font_provider"], **values)
            elif notes.get("source_font"):
                message = tr("ui.fontMissingFree", font=notes["source_font"], **values)
            else:
                message = tr("ui.fontStandIn", **values)
            result["warning"] = {"code": "font_stand_in", "message": message, "chars": notes["stand_in_chars"]}
            if notes.get("source_file") and not notes.get("source_font_provider"):
                result["warning"]["font_file"] = notes["source_file"]
        elif notes.get("found_fonts"):
            result["notice"] = tr("ui.fontFound", fonts=", ".join(notes["found_fonts"]))
        stand_in = result.get("warning", {}).get("code") == "font_stand_in"
        self._stand_in = (self.doc_id, self.version, edit, kind) if stand_in else None
        if kind == "edit_printed":
            result["line_metrics"] = self.report[-1]["line_metrics"]
            if "scan_gate" in self.report[-1]:
                result["scan_gate"] = self.report[-1]["scan_gate"]
            if "writer" in self.report[-1]:
                result["writer"] = self.report[-1]["writer"]
        return result

    def _operations(self, page: int | None = None) -> list[applicant.Entry | applicant.Mark | applicant.TextEdit]:
        fields = {f.id: f for f in self.fields}
        result = []
        for fid, kind in self.ops:
            if fid in self.edits:
                op = self.edits[fid]
                if page is None or page == op.page:
                    result.append(op)
                continue
            field = fields[fid]
            if page and page != field.page:
                continue
            if kind == "entry":
                result.append(applicant.Entry(field, self.values[fid], fid in self.erase, self.overrides.get(fid)))
            else:
                rec = self.marks[fid, kind]
                result.append(applicant.Mark(field.page, rec.get("rect", field.rect), _artwork(rec)))
        return result

    def _next_preview(self) -> str:
        return os.path.join(self.tmpdir, f"preview-{self.doc_id}-{self.version + 1}.pdf")

    def _set_preview(self, dst: str, report: list[dict]) -> None:
        self._cancel_style()
        self._style_digest = (None, None)
        old, self.preview, self.report = self.preview, dst, report
        self.version += 1
        if old and old != self.src:
            _remove_quietly(old)

    def _apply(self, text_edit: applicant.TextEdit | None = None, previous: str | None = None) -> None:
        assert self.src is not None
        if not self.ops and not self.resumed:
            self._set_preview(self.src, [])
            return
        from . import font_catalog

        dst = self._next_preview()

        def draw():
            if self.enforce_scan_gate:
                return applicant.apply(self.src, dst, self._operations(), enforce=True)
            return applicant.apply(self.src, dst, self._operations())

        def settled():
            cache = font_catalog.cache_signature()
            report = draw()
            # A face fetched part-way through the first draw: draw once more with it on hand
            # from the start, as every later redraw of this state will.
            return draw() if font_catalog.cache_signature() != cache else report

        try:
            try:
                report = settled()
            except Exception:
                # Edits not yet drawn (a new one, or a recipe's) that fail with fetched or
                # supplied faces on hand (no room left for a wider face, say) are drawn, now
                # and in every redraw, with the bundled and installed faces only, as in 0.5.1.
                loose = [e for e in self.edits.values() if e.fonts_as_of is None]
                if text_edit is not None and text_edit.fonts_as_of is None and text_edit not in loose:
                    loose.append(text_edit)
                if not loose:
                    raise
                # Only the edits a draw stops at: the others keep the faces they suit.
                pinned: list = []
                failure = sys.exc_info()[1]
                while True:
                    culprit = getattr(failure, "text_edit", None)
                    if not any(culprit is e for e in loose) or any(culprit is e for e in pinned):
                        for e in pinned:
                            e.fonts_as_of = None
                        raise failure
                    culprit.fonts_as_of = 0.
                    pinned.append(culprit)
                    try:
                        report = settled()
                        break
                    except Exception as exc:  # noqa: BLE001 - the next edit to fall back, if any
                        failure = exc
            if text_edit is not None:
                displayed = self._displayed_scan
                old = (displayed[2] if displayed and previous is None and
                       displayed[:2] == (self.preview, text_edit.page) else None)
                _check_saved_edit(previous or self.preview, dst, text_edit, report[-1], old)
        except Exception:
            _remove_quietly(dst)
            raise
        # Edits drawn now keep the fonts they were drawn with in every later redraw.
        moment = time.time()
        for op in self.edits.values():
            if op.fonts_as_of is None:
                op.fonts_as_of = moment
        self._set_preview(dst, report)

    def _render_image(self, page: int, scale: float | None, original: bool) -> bytes:
        with self.lock:
            if self.preview is None:
                raise PageNotFound(tr("err.noDoc"))
            if not 1 <= page <= self.pages:
                raise PageNotFound(tr("err.missingPage", page=page))
            source = self.src if original else self.preview
            scanned = page in self.printed_scans
            if scale is None:
                scale = min(1.0, max(0.1, THUMB_WIDTH_PX / max(self.sizes[page-1][0], 1.0)))
            # Pin a separate read handle before a switch can retire this revision.
            doc = pymupdf.open(source)
        with doc:
            pg = doc[page - 1]
            pix = pg.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
            if (not original and scanned and pix.width * pix.height <= 5_000_000
                    and scale == min(2., 3072 / max(pg.rect.width, pg.rect.height))):
                with self.lock:
                    if self.preview == source:
                        self._displayed_scan = (source, page, pix)
            return pix.tobytes("png")

    def render(self, page: int, *, scale: float = SCALE, original: bool = False) -> bytes:
        return self._render_image(page, scale, original)

    def render_thumb(self, page: int, *, original: bool = False) -> bytes:
        return self._render_image(page, None, original)

    def _source_hash(self) -> str:
        if self.src is None:
            raise UIError(tr("err.source"))
        with open(self.src, "rb") as fh:
            return hashlib.file_digest(fh, "sha256").hexdigest()

    def recipe(self) -> dict:
        with self.lock:
            self._analyze_all_fields()
            marks = {}
            for (fid, _), rec in self.marks.items():
                marks.setdefault(fid, []).append(rec)
            return {
                "sha256": self._source_hash(),
                "source": self.filename if self.uploaded or self.resumed else os.path.abspath(self.src),
                "values": {k: v for k, v in self.values.items() if k not in self.private},
                "marks": {fid: items[0] if len(items) == 1 else items for fid, items in marks.items()},
                # When an edit was first drawn belongs to this session's font cache, not the recipe.
                "edits": {key: {k: v for k, v in vars(edit).items() if k != "fonts_as_of" or v is not None}
                          for key, edit in self.edits.items()},
                "operations": [{"id": fid, "kind": kind}
                               for fid, kind in self.ops if kind != "entry" or fid not in self.private],
                "erase": sorted(self.erase - self.private),
                "overrides": self.overrides.copy(),
                "fields": [f.to_dict(include_purpose=True) for f in self.fields if f.id in self.values],
                "unfilled_fields": [f.to_dict(include_purpose=True) for f in self.fields if f.id not in self.values],
            }

    def _recipe_field(self, record: dict) -> Field:
        page, fid, kind = record["page"], record["id"], record["kind"]
        if type(page) is not int or not 1 <= page <= self.pages or kind not in ("cell", "gap", "underline", "sign", "checkbox", "free"):
            raise UIError(tr("err.recipeField"))
        prefix = "u" if kind == "free" else "[fm]"
        if not re.fullmatch(rf"p{page}-{prefix}[0-9]{{1,10}}", fid):
            raise UIError(tr("err.recipeId"))
        w, h = self.sizes[page - 1]
        rect = record["rect"]
        if not isinstance(rect, list) or len(rect) != 4:
            raise UIError(tr("err.recipeRect"))
        box = pymupdf.Rect([_number(v, -.02, max(w, h) + .02) for v in rect])
        visible = box * self.rotations[page - 1]
        if box.is_empty or not pymupdf.Rect(-.02, -.02, w + .02, h + .02).contains(visible):
            raise UIError(tr("err.recipeBounds"))
        st = record.get("style", {})
        style = {k: str(st[k]) for k in ("source", "font_name", "font_class", "box") if k in st}
        for k, low, high in (("size_pt", 0, max(w, h)), ("ink_gray", 0, 255), ("color", 0, 0xffffff),
                             ("blank_stroke", 0, max(w, h)), ("baseline_y", -max(w, h), max(w, h)), ("baseline_offset", -h, h)):
            if k in st:
                style[k] = _number(st[k], low, high)
        if st.get("blank_standard") in pymupdf.Base14_fontnames:
            style["blank_standard"] = st["blank_standard"]
        if "line_style" in st:
            scanstyle.validate(st["line_style"], page, pymupdf.Rect(0, 0, w, h)*~self.rotations[page-1])
            style["line_style"] = st["line_style"]
            if "blank_at" in st:
                x, y = st["blank_at"]
                style["blank_at"] = [_number(x, 0, w), _number(y, 0, h)]
        if "sign_marker" in st:
            marker = st["sign_marker"]
            if not isinstance(marker, list) or len(marker) != 4:
                raise UIError(tr("err.recipeRect"))
            style["sign_marker"] = [_number(v, -.02, max(w, h) + .02) for v in marker]
        if "color" in style:
            style["color"] = int(style["color"])
        purpose = record.get("purpose", {"checkbox": "checkbox", "sign": "signature"}.get(kind, "applicant"))
        reason = record.get("reason", "")
        if purpose not in VALID_PURPOSES or not isinstance(reason, str):
            raise UIError(tr("err.recipeField"))
        return Field(fid, page, kind, list(box), str(record.get("label", "")), str(record.get("context", "")),
                     style, _number(record.get("confidence", 1), 0, 1), purpose,
                     _number(record.get("purpose_confidence", 1), 0, 1), reason)

    def load_recipe(self, recipe: dict) -> dict:
        """Replay on the open PDF. A recipe cannot select a local path."""
        with self.lock:
            digest = self._source_hash()
            if recipe.get("sha256", digest) != digest:
                raise UIError(tr("err.recipeSource"))
            self._analyze_all_fields()
            with self._edit():
                detected = {f.id: f for f in self.detected}
                restored = {}
                for record in recipe["fields"] + recipe.get("unfilled_fields", []):
                    fid = record["id"]
                    if fid in restored:
                        raise UIError(tr("err.recipeDuplicate"))
                    f = detected.get(fid)
                    if f and f.kind == "sign" and record["kind"] in ("underline", "gap", "cell"):
                        # An older recipe has the same blank without its semantic kind or marker.
                        record = {**record, "kind": "sign", "style": dict(record.get("style", {}))}
                        if "sign_marker" in f.style:
                            record["style"]["sign_marker"] = f.style["sign_marker"]
                    if f:
                        # Older recipes omit purpose even for fields resized by the user.
                        record = {"purpose": f.purpose, "purpose_confidence": f.purpose_confidence,
                                  "reason": f.reason, **record}
                        if record == f.to_dict(include_purpose=True):
                            restored[fid] = f
                            continue
                    restored[fid] = self._recipe_field(record)
                # Older recipes describe only filled fields. Retain the other detected blanks.
                if "unfilled_fields" not in recipe:
                    restored = detected | restored
                if self.policy and restored != detected:
                    raise UIError(tr("ui.locked"))
                self.fields = list(restored.values())
                self.private, self.marks, self.ops = set(), {}, []
                self.values, self.erase, self.overrides = {}, set(), {}
                for fid, value in recipe["values"].items():
                    self._field(fid)
                    if not isinstance(value, str):
                        raise UIError(tr("err.recipeValue"))
                    self._set_entry(fid, value, False, None)
                self.erase = set(recipe.get("erase", []))
                if not self.erase <= self.values.keys():
                    raise UIError(tr("err.recipeErase"))
                for fid, override in recipe.get("overrides", {}).items():
                    self._set_override(self._editable(fid), override)
                for fid, records in recipe.get("marks", {}).items():
                    field = self._editable(fid)
                    for rec in records if isinstance(records, list) else [records]:
                        kind = "seal" if "png" in rec else "signature"
                        if (fid, kind) in self.marks:
                            raise UIError(tr("err.recipeDuplicate"))
                        _artwork(rec)
                        self._mark_rect(field, rec.get("rect"))
                        self.marks[fid, kind] = rec
                earlier, self.edits = self.edits, {}
                for key, record in recipe.get("edits", {}).items():
                    if not re.fullmatch(r"edit-[a-f0-9]{16}", key):
                        raise UIError(tr("err.recipeId"))
                    record = dict(record)
                    # The fonts on hand when the edit was first drawn; an older recipe's edits
                    # were drawn with the bundled and installed faces only (0.5.1).
                    drawn = record.pop("fonts_as_of", 0.)
                    if (not isinstance(drawn, (int, float)) or isinstance(drawn, bool)
                            or not math.isfinite(drawn) or drawn < 0):
                        raise UIError(tr("err.recipeValue"))
                    self.edits[key] = self._text_record(**record)
                    self.edits[key].fonts_as_of = float(drawn)
                    # The same edit again stays the one drawn here: its fonts, and a pending retry.
                    if key in earlier and replace(earlier[key], fonts_as_of=None) == self.edits[key]:
                        self.edits[key] = earlier[key]
                # Legacy recipes always painted text first, followed by the marks.
                active = self.ops + list(self.marks) + [(k, e.kind) for k, e in self.edits.items()]
                order = ([(item["id"], item["kind"]) for item in recipe["operations"]]
                         if "operations" in recipe else active)
                if len(active) != len(order) or set(order) != set(active):
                    raise UIError(tr("err.recipeValue"))
                self.ops = order
            for f in self.fields:
                if f.kind == "free":
                    self._free_seq = max(self._free_seq, int(f.id.split("-u")[1]))
            return self._info_unlocked()

    def add_font(self, raw: bytes, filename: str) -> dict:
        """Keep a font file the person supplied, for new characters in their documents."""
        from fontTools.ttLib import TTCollection, TTFont, TTLibError

        from . import font_catalog, fonts

        try:
            if raw[:4] == b"ttcf":
                with TTCollection(io.BytesIO(raw), lazy=True) as collection:
                    names = [f["name"].getDebugName(4) for f in collection.fonts]
            else:
                with TTFont(io.BytesIO(raw), lazy=True) as face:
                    names = [face["name"].getDebugName(4)]
        except (TTLibError, KeyError, OSError, ValueError, struct.error):
            raise UIError(tr("err.fontFile")) from None
        stem = re.sub(r"[^\w.-]+", "_", Path(filename or "font").stem)[:64] or "font"
        suffix = ".ttc" if raw[:4] == b"ttcf" else (".otf" if raw[:4] == b"OTTO" else ".ttf")
        folder = font_catalog.cache_dir() / "user"
        folder.mkdir(parents=True, exist_ok=True)
        # Named by content: a different file under the same name never reuses old fingerprints.
        target = folder / f"{stem}-{hashlib.sha256(raw).hexdigest()[:12]}{suffix}"
        if not target.is_file():  # the same file again: keep its time, which earlier edits rely on
            target.write_bytes(raw)
        for cached in (fonts._index, font_catalog.installed_faces, font_catalog._prints_as_of, font_catalog._cmap):
            cached.cache_clear()
        return {"font": ", ".join(n for n in names if n) or stem}

    def extract_seal(self, raw: bytes) -> dict:
        try:
            artwork, _ = stamp.extract_stamp(_read_image(raw))
        except (OSError, ValueError, Image.DecompressionBombError):
            raise UIError(tr("ui.sealError")) from None
        stream = io.BytesIO()
        artwork.save(stream, format="PNG")
        seal = {"id": secrets.token_hex(10), "png": base64.b64encode(stream.getvalue()).decode("ascii")}
        self.seal = seal
        return seal

    def _mark_rect(self, field: Field, rect: list | None) -> list[float]:
        if rect is None:
            return field.rect
        w, h = self.sizes[field.page - 1]
        rotation = self.rotations[field.page - 1]
        if not isinstance(rect, list) or len(rect) != 4:
            raise UIError(tr("err.corners"))
        box = pymupdf.Rect([_number(v, -.01, max(w, h) + .01) for v in rect])
        bounds = pymupdf.Rect(field.rect) if self.policy else pymupdf.Rect(0, 0, w, h) * ~rotation
        if box.is_empty or not bounds.contains(box):
            raise UIError(tr("err.recipeBounds"))
        return list(box)

    def _mark_record(self, body: dict) -> tuple[Field, dict]:
        field = self._editable(body["id"])
        if "strokes" in body:
            record = {"strokes": body["strokes"]}
            _artwork(record)
        elif self.seal and self.seal["id"] == body.get("seal_id"):
            record = {"png": self.seal["png"]}
        else:
            raise UIError(tr("ui.sealError"))
        if "display_rect" in body:
            coords = body["display_rect"]
            if not isinstance(coords, list) or len(coords) != 4:
                raise UIError(tr("err.corners"))
            w, h = self.sizes[field.page - 1]
            displayed = pymupdf.Rect([_number(v, 0, limit) for v, limit in zip(coords, (w, h, w, h))])
            if displayed.is_empty:
                raise UIError(tr("err.tiny"))
            record["rect"] = self._mark_rect(field, list(displayed * ~self.rotations[field.page - 1]))
        return field, record

    def place_mark(self, body: dict) -> dict:
        field, record = self._mark_record(body)
        fid = field.id
        with self._edit():
            kind = "signature" if "strokes" in record else "seal"
            self._drop_op(fid, kind)
            self.ops.append((fid, kind))
            self.marks[fid, kind] = record
        return self.info()

    def match_profile(self) -> dict:
        self._analyze_all_fields()
        labels = {}
        for job in self._ocr_jobs.values():
            if job.done() and not job.cancelled() and job.exception() is None:
                labels.update(job.result())
        targets = [replace(f, label=labels[f.id]) if not f.label and f.id in labels else f
                   for f in self.fields if not self.policy or f.id in self.rules]
        return profile.match_profile(targets)

    def apply_profile(self, ids: list) -> dict:
        matched = self.match_profile()
        with self._edit():
            for fid, value in matched.items():
                if fid in ids:
                    self._set_entry(fid, value, False, None)
                    self.private.add(fid)
        return self.info()

    def precheck(self) -> dict:
        if not self.policy:
            return {"issues": []}
        audit = self._audit(Path(self.preview))
        ids = {pf.name: fid for fid, pf in self.rules.items()}
        issues = []
        for item in audit["violations"]:
            code = item["code"]
            name = item.get("field")
            issue = {"id": ids.get(name), "code": "required" if code == "required_missing" else code}
            if issue not in issues:
                issues.append(issue)
        return {"issues": issues}

    def publish(self, body: dict) -> dict:
        """Pin applicant regions and any checkbox groups before returning both exports."""
        self._allow_design()
        if not self.src:
            raise UIError(tr("err.noDoc"))
        rules, groups, seen, template_fields = [], {}, set(), []
        for row in body["fields"]:
            field = self._field(row["id"])
            if field.id in seen or row["role"] not in ("office", "applicant"):
                raise UIError(tr("err.recipeDuplicate"))
            seen.add(field.id)
            pf = policy.PolicyField(row["name"], field.page, field.rect, row["kind"], row["required"])
            group = row.get("group", "")
            if not isinstance(group, str) or (group and pf.kind != "checkbox"):
                raise UIError(tr("ui.groupKind"))
            template_fields.append({**pf.to_dict(), "id": field.id, "role": row["role"], "group": group})
            if row["role"] == "applicant":
                rules.append(pf)
                if group:
                    groups[pf.name] = group
        if not rules:
            raise UIError(tr("ui.noAccepted"))
        issued = policy.create_from_fields(self.src, rules, issuer=body["issuer"])
        target = Path(self.tmpdir) / "published.pdf"
        with tempfile.TemporaryDirectory(dir=self.tmpdir) as tmp:
            source = self.src
            if groups:
                source = str(Path(tmp) / "groups.pdf")
                with overlay.open_copy(self.src, source) as doc:
                    doc.xref_set_key(doc.pdf_catalog(), "PDFPatchChoiceGroups",
                                     pymupdf.get_pdf_str(json.dumps(groups, ensure_ascii=True)))
                    overlay.save_incremental(doc)
            staged = Path(tmp) / "issued.pdf"
            result = policy.embed(source, staged, issued)
            os.replace(staged, target)
        self.publication = secrets.token_hex(12)
        template = {"policy": issued.to_dict(), "policy_base": result["policy_base"], "fields_ui": template_fields}
        return {"publication": self.publication, "template": template}

    def submit(self, raw: bytes, filename: str) -> dict:
        if not raw.startswith(PDF_MAGIC):
            raise UIError(tr("err.magic"))
        with pymupdf.open(stream=raw, filetype="pdf") as doc:
            if doc.needs_pass:
                raise UIError(tr("err.password"))
            if not doc.page_count:
                raise UIError(tr("err.noPages"))
            sizes = [list(p.rect.br) for p in doc]
        token = secrets.token_hex(12)
        path = Path(self.tmpdir) / "submission.pdf"
        with tempfile.NamedTemporaryFile(dir=self.tmpdir, delete=False) as staged:
            staged.write(raw)
        os.replace(staged.name, path)
        self.submission = token
        return {"submission": token, "sizes": sizes, "filename": sanitize_filename(filename)}

    def check_submission(self, token: str) -> Path:
        if token in self.receipt_examples:
            return self.receipt_examples[token]
        if not self.submission or token != self.submission:
            raise UIError(tr("err.stale"))
        return Path(self.tmpdir) / "submission.pdf"

    def receipt_sample(self) -> dict:
        """Issue the bundled form and verify two real submissions against its rules."""
        with tempfile.TemporaryDirectory(dir=self.tmpdir) as tmp:
            directory = Path(tmp)
            source, issued = directory / "sample.pdf", directory / "issued.pdf"
            source.write_bytes(files(samples).joinpath(samples.SAMPLES["native"]).read_bytes())
            with pymupdf.open(source) as doc:
                field = next(f for f in detect_fields(doc, 0) if f.kind == "cell")
            rule = policy.PolicyField(field.label or field.id, field.page, field.rect, "text", True)
            policy.embed(source, issued, policy.create_from_fields(source, [rule]))
            filled, changed = directory / "filled.pdf", directory / "changed.pdf"
            applicant.apply(issued, filled, [applicant.Entry(field, "김민수")])
            with overlay.open_copy(str(filled), str(changed)) as doc:
                doc[0].draw_rect((60, 90, 122, 104), fill=(0.25, 0.25, 0.25))
                overlay.save_incremental(doc)
            examples = []
            for path in (filled, changed):
                token = secrets.token_hex(12)
                target = Path(self.tmpdir) / ("sample-" + path.name)
                result = self._audit(path)
                with pymupdf.open(path) as doc:
                    sizes = [list(p.rect.br) for p in doc]
                examples.append({"submission": token, "sizes": sizes, "filename": path.name, "receipt": result})
                path.replace(target)
            self.receipt_examples = {ex["submission"]: Path(self.tmpdir) / ("sample-" + ex["filename"])
                                     for ex in examples}
            return {"examples": examples}

    def receipt(self, body: dict) -> dict:
        path = self.check_submission(body["submission"])
        reference = body.get("reference")
        ref, base = None, None
        if reference is not None:
            if isinstance(reference, str):
                # Reject ambiguous keys before the browser or a JSON mapping can discard them.
                def unique(pairs: list) -> dict:
                    result = dict(pairs)
                    if len(result) != len(pairs):
                        raise UIError(tr("ui.invalidReference"))
                    return result

                reference = json.loads(reference, object_pairs_hook=unique)
            if not isinstance(reference, dict):
                raise UIError(tr("err.object"))
            ref = policy.Policy.from_dict(reference.get("policy", reference))
            base = reference.get("policy_base")
            if base is not None and (not isinstance(base, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", base)):
                raise UIError(tr("err.request"))
        return self._audit(path, ref, base)

    @staticmethod
    def _audit(path: Path, ref: policy.Policy | None = None, base: str | None = None) -> dict:
        result = verify.verify(path, ref, policy_base=base)
        # Export only machine findings, field names and geometry. Module diagnostics
        # can include filesystem paths or object text supplied by the submitted file.
        fields = [{k: item[k] for k in ("name", "page", "kind", "status", "filled", "required")}
                  | {"codes": [e["code"] for e in item["errors"]]} for item in result["fields"]]
        violations = [{k: item[k] for k in ("code", "field", "page", "rect") if k in item}
                      for item in result["violations"]]
        regions = []
        with pymupdf.open(path) as doc:
            def mark(page: int, rect: list, code: str) -> None:
                if 1 <= page <= len(doc):
                    display = list(pymupdf.Rect(rect) * doc[page - 1].rotation_matrix)
                    region = {"page": page, "rect": rect, "display_rect": display, "code": code}
                    if region not in regions:
                        regions.append(region)

            for v in result["violations"]:
                for region in v.get("regions", []):
                    mark(region["page"], region["rect"], v["code"])
                if v.get("rect") and v.get("page"):
                    mark(v["page"], v["rect"], v["code"])
            if result["fields"]:
                embedded = policy.read_from_xmp(policy.read_catalog_xmp(doc))
                groups = _issued_groups(path, result["policy"]["policy_base"])
                if groups != _choice_groups(doc):
                    violations.append({"code": "policy_changed"})
                    result["ok"], result["status"] = False, "failed"
                checked = set()
                by_name = {pf.name: pf for pf in embedded.fields}
                for f in fields:
                    pf = by_name[f["name"]]
                    if f["codes"]:
                        mark(pf.page, pf.rect, f["codes"][0])
                    if (group := groups.get(pf.name)) and f["filled"]:
                        if group in checked:
                            f["codes"].append("exclusive")
                            violations.append({"code": "exclusive", "field": pf.name, "page": pf.page})
                            mark(pf.page, pf.rect, "exclusive")
                            result["ok"], result["status"] = False, "failed"
                        checked.add(group)
        return {"ok": result["ok"], "status": result["status"], "fields": fields, "violations": violations,
                "regions": regions, "policy": result["policy"], "revisions": result["revisions"]}

    def save(self) -> str:
        with self.lock:
            if self.src is None:
                raise UIError(tr("err.noDoc"))
            if not self.out or self.uploaded:
                raise UIError(tr("err.download"))
            if self.preview == self.src and self.fields == self.detected and not self.overrides:
                raise UIError(tr("err.noEdits"))
            recipe_path = self.out + ".pdfpatch.json"
            for path in (self.out, recipe_path):
                if os.path.exists(path) and any(os.path.samefile(src, path) for src in (self.src, self.input_path) if src):
                    raise UIError(tr("err.sameFile"))
            recipe = self.recipe()
            if self.preview == self.src:  # Only blank fields or their styles changed.
                applicant.apply(self.src, self.out, [])
            else:
                shutil.copyfile(self.preview, self.out)
            with open(recipe_path, "w", encoding="utf-8") as fh:
                json.dump(recipe, fh, ensure_ascii=False, indent=1)
            return self.out

    def download_bytes(self) -> tuple[bytes, str]:
        """Return (filled PDF bytes, suggested filename) for browser download."""
        with self.lock:
            if self.src is None:
                raise UIError(tr("err.noDoc"))
            if self.preview is None or self.preview == self.src:
                raise UIError(tr("err.noEdits"))
            with open(self.preview, "rb") as fh:
                data = fh.read()
            name = default_output_path(self.filename or "document.pdf")
            return data, name


def _review_blocks(page: dict, rotation: pymupdf.Matrix) -> list[dict]:
    """Group consecutive exported words on one printed line, splitting across column gaps."""
    blocks = []
    previous = None
    for index, word in enumerate(page["words"]):
        rect = pymupdf.Rect(word["bbox"]) * rotation
        height = min(rect.height, previous.height) if previous else 0
        if (previous is None or min(rect.y1, previous.y1) - max(rect.y0, previous.y0) < .4 * height
                or rect.x0 < previous.x0 or rect.x0 - previous.x1 > 2 * height):
            blocks.append({"id": len(blocks), "bbox": list(rect), "words": [], "text": ""})
        block = blocks[-1]
        block["bbox"] = list(pymupdf.Rect(block["bbox"]) | rect)
        block["words"].append(index)
        block["text"] = (block["text"] + " " + word["text"]).strip()
        previous = rect
    return blocks


def _review_saved_order(doc: pymupdf.Document) -> set[int]:
    """Find pages whose content-stream order a previous review explicitly saved."""
    xmp = policy.read_catalog_xmp(doc)
    if "reviewCounts" not in xmp:
        return set()
    rdf = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}"
    ns = "{" + policy.NS + "}"
    try:
        root = policy._parse_xmp_root(xmp)
        entries = {"#" + node.get(rdf + "ID"): node.findtext(ns + "page") for node in root.iter(rdf + "li")
                   if node.get(rdf + "ID") and node.findtext(ns + "mode") == ocr_review.REVIEW_MODE}
        pages = set()
        for desc in root.iter(rdf + "Description"):
            number = entries.get(desc.get(rdf + "about"))
            if number and number.isdecimal():
                counts = json.loads(desc.findtext(ns + "reviewCounts") or "{}")
                if isinstance(counts, dict) and counts.get("reordered") is True:
                    pages.add(int(number))
        return pages
    except (SyntaxError, ValueError):
        return set()


def _review_ordered_copy(source: str, staged: Path, output: Path, ordered: dict) -> None:
    """Combine apply's pending changes and manual hidden-layer order in one source revision."""
    with overlay.open_copy(source, str(output)) as dest, pymupdf.open(staged) as patch:
        if patch.version_count == dest.version_count + 1:
            # apply owns its save. Replay only its newest xref section against the identical
            # base so adding manual order does not append a second historical revision.
            pdf = pymupdf.mupdf.PdfDocument(patch.this)
            while dest.xref_length() < patch.xref_length():
                dest.get_new_xref()
            for xref in range(1, patch.xref_length()):
                ref = pymupdf.mupdf.pdf_new_indirect(pdf, xref, 0)
                if pymupdf.mupdf.pdf_find_version_for_obj(pdf, ref) != 0:
                    continue
                dest.update_object(xref, patch.xref_object(xref, ascii=True))
                if patch.xref_is_stream(xref):
                    dest.update_stream(xref, patch.xref_stream_raw(xref), compress=False)
                    for key in ("Filter", "DecodeParms"):
                        kind, value = patch.xref_get_key(xref, key)
                        if kind != "null":
                            dest.xref_set_key(xref, key, value)
        elif patch.version_count != dest.version_count:
            raise UIError(tr("ui.reviewSaveFailed"))
        logs = []
        for number, words in ordered.items():
            page = dest[number - 1]
            # Redaction removes links inside its rectangle and consumes pending redactions.
            # Detach the existing annotation array while rewriting the invisible words.
            annot_type, annots = dest.xref_get_key(page.xref, "Annots")
            if annot_type != "null":
                dest.xref_set_key(page.xref, "Annots", "null")
                page = dest.reload_page(page)
            rect = page_box(page)
            overlay.swap_hidden_text(page, rect, "", inset=0)
            ocr_review._insert_word_sequence(page, [ocr_review.WordBox(w["text"], w["bbox"]) for w in words])
            if annot_type != "null":
                dest.xref_set_key(page.xref, "Annots", annots)
            logs.append({"page": number, "rect": list(rect), "counts": {"reordered": True}})
        ocr_review._write_review_xmp_log(dest, logs)
        overlay.save_incremental(dest)


class _ZipBuffer:
    """Unseekable zipfile sink. Transfer compressed chunks after each spreadsheet row."""

    def __init__(self):
        self.buffer = io.BytesIO()

    def write(self, data):
        return self.buffer.write(data)

    def flush(self):
        pass

    def take(self) -> bytes:
        data = self.buffer.getvalue()
        self.buffer = io.BytesIO()
        return data


class _BatchSheet:
    """Session-owned, replayable row stream with at most three preview records in memory."""

    def __init__(self, session: Session, source: BinaryIO, ext: str):
        session._analyze_all_fields()
        self.session = session
        self.id = secrets.token_hex(12)
        self.version = session.version
        self.source, self.ext = source, ext
        self.samples = []
        self.mark = None
        seals = [fid for fid, kind in session.ops if kind == "seal"]
        if len(seals) == 1:
            self.mark = session._editable(seals[0]), session.marks[seals[0], "seal"]
        self.count = 0
        self.run = None
        try:
            for record in self.records():
                if len(self.samples) < 3:
                    self.samples.append(record)
                self.count += 1
        except UIError:
            raise
        except Exception:
            raise UIError(tr("ui.batchSheetError")) from None
        if not self.count:
            raise UIError(tr("ui.batchEmpty"))

    def records(self) -> Iterator[tuple[int, list[str], str]]:
        self.source.seek(0)
        with batch.spreadsheet_rows(self.source, self.ext) as rows:
            self.headers = [v.strip() if v else "" for v in next(rows, ())]
            if not self.headers or "" in self.headers or len(set(self.headers)) != len(self.headers):
                raise UIError(tr("ui.batchHeadersError"))
            for number, row in batch._records(rows):
                if row is None:
                    reason = "invalid_record"
                elif not row or not any(cell != "" for cell in row):
                    reason = "empty_fields"
                elif len(row) != len(self.headers):
                    reason = "column_count"
                elif None in row:
                    reason = "invalid_cell"
                else:
                    reason = ""
                yield number, [] if reason else row, reason

    def close(self) -> None:
        if self.run:
            self.run.close()
            self.run = None
        self.source.close()

    def describe(self) -> dict:
        fields = [f for f in self.session.fields if not self.session.policy or f.id in self.session.rules]
        labels = {}
        for job in self.session._ocr_jobs.values():
            if job.done() and not job.cancelled() and not job.exception():
                labels.update(job.result())
        reserved = set(self.headers).intersection(f.id for f in fields)
        remaining = [replace(f, label=labels.get(f.id) or f.label) for f in fields if f.id not in reserved]
        mapping = []
        for header in self.headers:
            if header in reserved:
                mapping.append(header)
                continue
            try:
                field = filler.match_values(remaining, {header: ""})[0][0]
                remaining.remove(field)
                mapping.append(field.id)
            except KeyError:
                mapping.append("")
        return {"sheet": self.id, "count": self.count, "headers": self.headers,
                "mapping": mapping, "has_seal": self.mark is not None}

    def start(self, plan: _BatchPlan) -> dict:
        if self.run:
            self.run.close()
        self.run = _BatchRun(self, plan)
        return {"run": self.run.id, "count": self.count}


class _BatchPlan:
    def __init__(self, sheet: _BatchSheet, body: dict):
        self.session = s = sheet.session
        ids = body["mapping"]
        formats = body.get("formats", [""] * len(sheet.headers))
        if (not isinstance(ids, list) or not isinstance(formats, list)
                or len(ids) != len(sheet.headers) or len(ids) != len(formats)
                or any(not isinstance(fid, str) for fid in ids)
                or any(kind not in ("", "date", "phone", "amount") for kind in formats)):
            raise UIError(tr("err.request"))
        targets = [fid for fid in ids if fid]
        if len(targets) != len(set(targets)):
            raise UIError(tr("ui.batchDuplicate"))
        self.fields = [s._editable(fid) if fid else None for fid in ids]
        self.formats = formats
        self.name = body.get("name_column")
        if self.name is not None and (type(self.name) is not int or not 0 <= self.name < len(ids)):
            raise UIError(tr("err.request"))
        self.mark = None
        self.mark_field = None
        if body.get("mark"):
            if not sheet.mark:
                raise UIError(tr("ui.sealError"))
            field, record = sheet.mark
            self.mark = applicant.Mark(field.page, record.get("rect", field.rect), _artwork(record))
            self.mark_field = field.id

    def example(self, record) -> tuple[list[str], list[str]]:
        _, row, reason = record
        values, errors = [], []
        for index, (field, kind) in enumerate(zip(self.fields, self.formats)):
            value = row[index] if field and not reason and row[index].strip() else ""
            error = reason
            try:
                if value:
                    if kind:
                        if kind == "phone" and value.lstrip().startswith("01"):
                            kind = "mobile"
                        value = _format_value(kind, value)
                    rule = self.session.rules.get(field.id)
                    value = _masked_value(value, rule)
                    if rule and policy.validate_value(rule, value):
                        raise ValueError
                    if field.kind == "checkbox" and not rule:
                        if value.strip().lower() not in policy.CHECK_TRUE_VALUES | policy.CHECK_FALSE_VALUES:
                            raise ValueError
            except ValueError:
                value, error = "", "invalid_format"
            values.append(value)
            errors.append(error)
        return values, errors

    def write(self, record, path: Path) -> str:
        if record[2]:
            return record[2]
        values, errors = self.example(record)
        if any(errors):
            return "invalid_format"
        ops, groups = [], set()
        for field, value in zip(self.fields, values):
            if not value:
                continue
            rule = self.session.rules.get(field.id)
            group = self.session.groups.get(rule.name) if rule else None
            if group and policy.is_checkbox_checked(value):
                if group in groups:
                    return "invalid_format"
                groups.add(group)
            ops.append(applicant.Entry(field, value, field.id in self.session.erase,
                                       self.session.overrides.get(field.id)))
        present = {op.field.id for op in ops} | {self.mark_field}
        if any(rule.required and fid not in present for fid, rule in self.session.rules.items()):
            return "required_field"
        if self.mark:
            ops.append(self.mark)
        if not ops:
            return "empty_fields"
        try:
            reports = applicant.apply(self.session.src, path, ops)
            if not reports or any(r.get("skipped") not in (None, "unchecked") for r in reports):
                return "field_skipped"
        except Exception:
            return "fill_failed"  # Library diagnostics can include cell text.
        return ""

    def preview(self, sheet: _BatchSheet, body: dict) -> dict:
        index, page = body["index"], body["page"]
        if type(index) is not int or not 0 <= index < len(sheet.samples):
            raise UIError(tr("err.request"))
        if type(page) is not int or not 1 <= page <= self.session.pages:
            raise UIError(tr("err.page"))
        record = sheet.samples[index]
        with tempfile.TemporaryDirectory(dir=self.session.tmpdir) as work:
            path = Path(work) / "row.pdf"
            result = {"row": record[0], "reason": self.write(record, path)}
            if not result["reason"]:
                with pymupdf.open(path) as doc:
                    pg = doc[page - 1]
                    scale = min(2, 1080 / max(pg.rect.width, pg.rect.height))
                    pix = pg.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
                    result["png"] = base64.b64encode(pix.tobytes("png")).decode("ascii")
        return result


class _BatchRun:
    """One row per pull, with an ordinal in the CSV pointing to the ZIP member."""

    def __init__(self, sheet: _BatchSheet, plan: _BatchPlan):
        self.sheet, self.plan = sheet, plan
        self.records = sheet.records()
        self.id = secrets.token_hex(12)
        self.sink = _ZipBuffer()
        self.archive = ZipFile(self.sink, "w", ZIP_DEFLATED, compresslevel=1)
        self.summary = io.StringIO(newline="")
        self.csv = csv.writer(self.summary)
        self.csv.writerow(("row", "file", "status", "reason"))
        self.names = set()
        self.suffixes = {}
        self.done = self.ok = 0

    def close(self) -> None:
        self.records.close()
        self.archive.close()
        self.sink.take()

    def filename(self, record) -> str:
        number, row, _ = record
        name = row[self.plan.name] if self.plan.name is not None else ""
        stem = batch._stem(name, number)
        key = stem.casefold()
        suffix = self.suffixes.get(key, 1)
        while True:
            candidate = stem + ("" if suffix == 1 else f"-{suffix}") + ".pdf"
            suffix += 1
            if candidate.casefold() not in self.names:
                self.suffixes[key] = suffix
                self.names.add(candidate.casefold())
                return candidate

    def summary_bytes(self) -> bytes:
        return self.summary.getvalue().encode("utf-8-sig")

    def next(self) -> tuple[bytes, dict]:
        record = next(self.records)
        with tempfile.TemporaryDirectory(dir=self.sheet.session.tmpdir) as work:
            path = Path(work) / "row.pdf"
            reason = self.plan.write(record, path)
            if not reason:
                self.archive.write(path, self.filename(record))
                self.ok += 1
        self.csv.writerow((record[0], "" if reason else self.ok, "failed" if reason else "ok", reason))
        self.done += 1
        if self.done == self.sheet.count:
            self.records.close()
            self.archive.writestr("summary.csv", self.summary_bytes())
            self.archive.close()
        return self.sink.take(), {"X-Batch-Done": str(self.done), "X-Batch-Ok": str(self.ok)}


class _Review:
    """Ephemeral review queue and downloads bound to one source and scan generation."""

    def __init__(self, session: Session):
        self.session = session
        self.doc_id = -1
        self.scan_id = ""
        self.source_hash: str | None = None
        self.ordered_pages: set[int] = set()
        self.items: list[dict] = []
        self.layers: set[int] = set()
        self.audit: bytes | None = None

    def scan(self) -> dict:
        src = self.session.src
        if not src:
            raise UIError(tr("err.noDoc"))
        digest = None if self.session.uploaded else self.session._source_hash()
        result = ocr_review.scan(src)
        with pymupdf.open(src) as doc:
            self.ordered_pages = _review_saved_order(doc)
        self.source_hash = digest
        self.doc_id = self.session.doc_id
        self.scan_id = secrets.token_hex(12)
        self.audit = None
        self.items = result["items"]
        for index, item in enumerate(self.items):
            item["id"] = index
            item["display_bbox"] = list(pymupdf.Rect(item["bbox"]) * self.session.rotations[item["page"] - 1])
        summary_keys = ("page", "route", "layer_word_count", "ocr_word_count", "needs_ocr_layer",
                        "offer_full_ocr", "item_count", "auto_acceptable_count")
        pages = [{k: page[k] for k in summary_keys} for page in result["pages"]]
        self.layers = {p["page"] for p in pages if p["offer_full_ocr"] and p["ocr_word_count"]}
        return {k: result[k] for k in ("pages_scanned", "item_count", "auto_acceptable_count",
                                        "by_reason", "ocr_available")} | {"scan_id": self.scan_id, "pages": pages}

    def check(self, scan_id: str) -> None:
        if not scan_id or self.doc_id != self.session.doc_id or self.scan_id != scan_id:
            raise UIError(tr("err.stale"))

    def item(self, index: int) -> dict:
        if type(index) is not int or not 0 <= index < len(self.items):
            raise UIError(tr("err.request"))
        return self.items[index]

    def crop(self, index: int) -> bytes:
        item = self.item(index)
        with pymupdf.open(self.session.src) as doc:
            page = doc[item["page"] - 1]
            ink = pymupdf.Rect(item.get("ink_bbox") or item["bbox"]) * page.rotation_matrix
            clip = (ink + (-5, -3, 5, 3)) & page.rect
            return page.get_pixmap(dpi=300, clip=clip).tobytes("png")

    def decisions(self, body: dict) -> dict:
        changes = []
        seen = set()
        for choice in body.get("decisions", []):
            item = self.item(choice["id"])
            if item["id"] in seen:
                raise UIError(tr("err.request"))
            seen.add(item["id"])
            if choice.get("action") == "accept" and item["suggested"]:
                changes.append({**item, "approved": True})
            elif choice.get("action") == "edit" and isinstance(choice.get("text"), str) and choice["text"].strip():
                changes.append({**item, "text": choice["text"]})
            elif choice.get("action") != "keep":
                raise UIError(tr("err.request"))
        pages = body.get("layers", [])
        if not isinstance(pages, list) or any(type(p) is not int or p not in self.layers for p in pages):
            raise UIError(tr("err.page"))
        return {"items": changes, "create_ocr_layer_pages": pages}

    def data(self, candidate: str, pages: list[int] | None = None, csv_path: Path | None = None) -> dict:
        data = ocr_review.export(candidate, pages=pages, tables_csv=csv_path)
        data["file"] = self.session.filename
        if self.ordered_pages:
            # The CLI export always computes XY-cut. A reopened reviewed PDF can
            # already contain a deliberate different sequence in its text streams.
            with pymupdf.open(candidate) as doc:
                for p in data["pages"]:
                    if p["page"] in self.ordered_pages and p["route"] == inspector.SCAN_WITH_TEXT_LAYER:
                        page = doc[p["page"] - 1]
                        words = ocr_review.extract_layer_words(page)
                        p["words"] = [{"text": w.text, "bbox": w.bbox, "conf": w.conf, "order": i}
                                      for i, w in enumerate(words)]
                        p["text"] = ocr_review._render_plain_text(words, page)
        return data

    def arrange(self, data: dict, orders: dict, *, pdf: bool) -> dict:
        """Apply explicit permutations to the same blocks displayed in the order view."""
        custom = {}
        for p in data["pages"]:
            n = p["page"]
            key = str(n)
            if key not in orders:
                continue
            blocks = _review_blocks(p, self.session.rotations[n - 1])
            order = orders[key]
            if (not isinstance(order, list) or any(type(i) is not int for i in order)
                    or sorted(order) != list(range(len(blocks)))):
                raise UIError(tr("err.stale"))
            if pdf and p["route"] != inspector.SCAN_WITH_TEXT_LAYER:
                raise UIError(tr("ui.reviewExportOrderOnly"))
            rows = [blocks[i] for i in order]
            words = [p["words"][i] for block in rows for i in block["words"]]
            for i, word in enumerate(words):
                word["order"] = i
            p["words"] = custom[n] = words
            p["text"] = "\n".join(block["text"] for block in rows)
        if set(orders) != {str(n) for n in custom}:
            raise UIError(tr("err.page"))
        return custom

    def export(self, candidate: str, body: dict, directory: Path) -> tuple[bytes, str]:
        fmt = body.get("format")
        csv_path = directory / "tables.csv" if fmt == "csv" else None
        data = self.data(candidate, csv_path=csv_path)
        self.arrange(data, body.get("orders", {}), pdf=False)
        data["text"] = "\n\n".join(p["text"] for p in data["pages"] if p["text"])
        if csv_path:
            return csv_path.read_bytes(), "text/csv; charset=utf-8"
        if fmt == "txt":
            return data["text"].encode(), "text/plain; charset=utf-8"
        if fmt == "json":
            return json.dumps(data, ensure_ascii=False, indent=2).encode(), "application/json"
        raise UIError(tr("err.request"))

    def run(self, route: str, body: dict, directory: Path) -> tuple[bytes, str]:
        """Prepare a disposable corrected copy for layout, export or an explicit save."""
        self.check(body.get("scan_id"))
        if self.source_hash and self.source_hash != self.session._source_hash():
            raise UIError(tr("err.stale"))
        src = self.session.src
        changes = self.decisions(body)
        save = route == "apply"
        if save:
            self.audit = None
        audit = directory / "audit.json" if save and body.get("audit") is True else None
        staged = directory / "reviewed.pdf"
        candidate = src
        if save or changes["items"] or changes["create_ocr_layer_pages"]:
            pages = [body["page"]] if route == "layout" else None
            report = ocr_review.apply(src, staged, changes, audit=audit, pages=pages)
            requested = set(changes["create_ocr_layer_pages"])
            if pages:
                requested.intersection_update(pages)
            if len(requested) != report["totals"]["layers_created"]:
                raise UIError(tr("ui.reviewLayerFailed"))
            candidate = str(staged)
        if route == "layout":
            n = body["page"]
            page = self.data(candidate, [n])["pages"][0]
            layout = {"blocks": _review_blocks(page, self.session.rotations[n - 1]), "tables": page["tables"],
                      "pdf_order": page["route"] == inspector.SCAN_WITH_TEXT_LAYER}
            return json.dumps(layout, ensure_ascii=False).encode(), "application/json"
        if route == "export":
            return self.export(candidate, body, directory)
        orders = body.get("orders", {})
        if orders:
            data = self.data(candidate, [int(n) for n in orders])
            custom = self.arrange(data, orders, pdf=True)
            ordered = directory / "ordered.pdf"
            _review_ordered_copy(src, staged, ordered, custom)
            candidate = str(ordered)
        with pymupdf.open(src) as before, pymupdf.open(candidate) as after:
            if after.version_count != before.version_count + 1:
                raise UIError(tr("ui.reviewNoChanges"))
            for original, revised in zip(before, after):
                if original.annot_xrefs() != revised.annot_xrefs():
                    raise UIError(tr("ui.reviewAnnotationsChanged"))
                if original.get_pixmap(dpi=144).digest != revised.get_pixmap(dpi=144).digest:
                    raise UIError(tr("ui.reviewSaveFailed"))
        pdf_bytes = Path(candidate).read_bytes()
        if audit:
            contents = json.loads(audit.read_text(encoding="utf-8"))
            contents["source"] = self.session.filename
            contents["output"] = Path(self.session.filename).stem + ".reviewed.pdf"
            contents["block_orders"] = orders
            self.audit = json.dumps(contents, ensure_ascii=False, indent=2).encode()
        return pdf_bytes, "application/pdf"


def make_handler(session: Session, token: str, port: int):
    review = _Review(session)
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):  # quiet
            pass

        def _ok_host(self) -> bool:
            return self.headers.get("Host", "") in allowed_hosts

        def _send(
            self,
            code: int,
            body: bytes,
            ctype: str,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            if ctype.startswith("text/html"):
                self.send_header("Content-Security-Policy", CSP)
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200) -> None:
            if code == 409 and urlparse(self.path).path in _EDIT_ROUTES:
                obj = edit_error("edit_stale", current_language())
            self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        @staticmethod
        def _error(exc: Exception) -> str:
            return str(exc) if isinstance(exc, (UIError, PageNotFound)) else diagnostic(exc)

        def _authorized(self, q: dict) -> bool:
            t = self.headers.get("X-Token") or (q.get("t") or [""])[0]
            return self._ok_host() and t.isascii() and secrets.compare_digest(t, token)

        def _parse_page_param(self, path: str) -> int:
            raw = path.rsplit("/", 1)[1]
            if not raw.isdigit():
                raise UIError(tr("err.page"))
            return int(raw)

        def _parse_content_length(self) -> int | None:
            raw = self.headers.get("Content-Length")
            if raw is None or not raw.strip():
                return None
            try:
                n = int(raw.strip())
            except ValueError as exc:
                raise UIError(tr("err.length")) from exc
            if n < 0:
                raise UIError(tr("err.length"))
            return n

        def _localized(self, handler):
            url = urlparse(self.path)
            query = parse_qs(url.query)
            lang = choose_language(query.get("lang", [None])[0], self.headers.get("Accept-Language"), default="ko")
            with language(lang):
                try:
                    handler(url, query)
                except (BrokenPipeError, ConnectionResetError):
                    pass  # The browser closed the request.
                except (OSError, ValueError, TypeError, LookupError, RuntimeError) as exc:
                    self._json({"error": self._error(exc)}, 400)

        def do_GET(self):  # noqa: N802
            self._localized(self._get)

        def _get(self, u, q):
            if not self._ok_host():
                return self._json({"error": tr("err.host")}, 403)
            if u.path == "/":
                with open(HTML, encoding="utf-8") as fh:
                    messages = {lang: {k: v for k, v in catalog(lang).items() if k.startswith(("ui.", "err.", "vcode."))}
                                for lang in LANGUAGES}
                    payload = json.dumps(messages, ensure_ascii=False).replace("<", "\\u003c")
                    html = fh.read().replace("/* CATALOGS */ {}", payload)
                    return self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")
            assets = {"/ui/app.js": "text/javascript", "/ui/app.css": "text/css", "/ui/review.js": "text/javascript",
                      "/ui/batch.js": "text/javascript", "/ui/printed.js": "text/javascript",
                      "/ui/scan.js": "text/javascript"}
            if u.path in assets:
                path = Path(HTML).parent / "ui_static" / u.path.rsplit("/", 1)[1]
                return self._send(200, path.read_bytes(), assets[u.path] + "; charset=utf-8")
            if not self._authorized(q):
                return self._json({"error": tr("err.forbidden")}, 403)
            if u.path in ("/api/review/crop", "/api/review/audit", "/api/review/page"):
                with session.lock:
                    review.check(q.get("scan_id", [""])[0])
                    if u.path.endswith("/page"):
                        return self._send(200, session.render(int(q["page"][0]), original=True), "image/png")
                    if u.path.endswith("/crop"):
                        return self._send(200, review.crop(int(q["id"][0])), "image/png")
                    if review.audit is None:
                        return self._json({"error": tr("err.notFound")}, 404)
                    return self._send(200, review.audit, "application/json")
            if u.path == "/api/sample-cover":
                with pymupdf.open(stream=files(samples).joinpath(samples.SAMPLES["native"]).read_bytes()) as doc:
                    return self._send(200, doc[0].get_pixmap().tobytes("png"), "image/png")
            if u.path == "/api/published":
                with session.lock:
                    if not session.publication or q.get("id") != [session.publication]:
                        raise UIError(tr("err.stale"))
                    data = (Path(session.tmpdir) / "published.pdf").read_bytes()
                return self._send(200, data, "application/pdf", {"Content-Disposition": content_disposition_attachment("issued.pdf")})
            if u.path.startswith("/api/submission-page/"):
                page = self._parse_page_param(u.path)
                with session.lock, pymupdf.open(session.check_submission(q.get("id", [""])[0])) as doc:
                    if not 1 <= page <= len(doc):
                        raise UIError(tr("err.page"))
                    png = doc[page - 1].get_pixmap(matrix=pymupdf.Matrix(SCALE, SCALE)).tobytes("png")
                return self._send(200, png, "image/png")
            if u.path == "/api/info":
                info = session.info()
                # Desktop launches use fresh ports. Only this boolean preference crosses origins.
                cookies = self.headers.get("Cookie", "").split(";")
                if any(cookie.strip() == "pdf-patch.coach-seen=1" for cookie in cookies):
                    info["coach_seen"] = True
                return self._json(info)
            if u.path == "/api/recipe":
                try:
                    return self._json(session.recipe())
                except ValueError as ex:
                    return self._json({"error": self._error(ex)}, 400)
            if u.path.startswith("/api/page/"):
                try:
                    page = self._parse_page_param(u.path)
                    return self._send(200, session.render(page, original=q.get("original") == ["1"]), "image/png")
                except ValueError as ex:
                    return self._json({"error": self._error(ex)}, 400)
                except LookupError as ex:
                    return self._json({"error": self._error(ex)}, 404)
            if u.path.startswith("/api/thumb/"):
                try:
                    page = self._parse_page_param(u.path)
                    return self._send(200, session.render_thumb(page, original=q.get("original") == ["1"]), "image/png")
                except ValueError as ex:
                    return self._json({"error": self._error(ex)}, 400)
                except LookupError as ex:
                    return self._json({"error": self._error(ex)}, 404)
            if u.path == "/api/download":
                try:
                    data, fname = session.download_bytes()
                except ValueError as ex:
                    return self._json({"error": self._error(ex)}, 400)
                return self._send(
                    200,
                    data,
                    "application/pdf",
                    {"Content-Disposition": content_disposition_attachment(fname)},
                )
            return self._json({"error": tr("err.notFound")}, 404)

        def _handle_upload(self, q: dict, path: str) -> None:
            ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            photo = path == "/api/seal"
            font = path == "/api/font"
            allowed = (("image/png", "image/jpeg") if photo else
                       ("application/octet-stream", "font/ttf", "font/otf", "font/collection", "font/sfnt")
                       if font else ("application/pdf",))
            if ctype not in allowed:
                self._json({"error": tr("err.contentType")}, 415)
                return
            try:
                n = self._parse_content_length()
            except ValueError as ex:
                self._json({"error": self._error(ex)}, 400)
                return
            if n is None:
                self._json({"error": tr("err.needLength")}, 411)
                return
            if n == 0:
                self._json({"error": tr("err.empty")}, 400)
                return
            limit = (min(MAX_PHOTO_BYTES, session.max_upload_bytes) if photo else
                     MAX_FONT_BYTES if font else session.max_upload_bytes)
            if n > limit:
                limit_mb = max(1, limit // (1024 * 1024))
                self._json({"error": tr("err.large", mb=limit_mb)}, 413)
                return

            raw = self.rfile.read(n)
            if len(raw) != n:
                self._json({"error": tr("err.incomplete")}, 400)
                return

            name_param = (q.get("name") or [""])[0] or unquote(self.headers.get("X-Filename", ""))
            try:
                if path == "/api/upload":
                    info = session.load_upload(raw, filename=name_param)
                elif font:
                    info = session.add_font(raw, name_param)
                else:
                    with session.lock:
                        if photo:
                            if q.get("doc") != [str(session.doc_id)] or not session.src:
                                raise UIError(tr("err.stale"))
                            info = session.extract_seal(raw)
                        else:
                            info = session.submit(raw, name_param)
            except StaleRequest as ex:
                self._json({"error": self._error(ex)}, 409)
                return
            except PayloadTooLargeError as ex:
                self._json({"error": self._error(ex)}, 413)
                return
            except Exception as ex:  # noqa: BLE001
                self._json({"error": self._error(ex)}, 400)
                return
            self._json(info, 200)

        def _batch_upload(self, q: dict):
            size = self._parse_content_length()
            if size is None:
                return self._json({"error": tr("err.needLength")}, 411)
            if size > session.max_upload_bytes:
                return self._json({"error": tr("err.largeBody")}, 413)
            with ExitStack() as upload:
                source = upload.enter_context(tempfile.TemporaryFile(dir=session.tmpdir))
                while size:
                    chunk = self.rfile.read(min(size, 65536))
                    if not chunk:
                        raise UIError(tr("err.incomplete"))
                    source.write(chunk)
                    size -= len(chunk)
                with session.lock:
                    if not session.src or q.get("doc") != [str(session.doc_id)] or session.resume_audit:
                        raise UIError(tr("err.stale"))
                    sheet = _BatchSheet(session, source, "." + q.get("format", [""])[0])
                    info = sheet.describe()
                    session._clear_batch()
                    session.batch_sheet = sheet
                    upload.pop_all()  # The sheet retains the input for another pass at generation.
            return self._json(info)

        def _batch_action(self, route: str, body: dict):
            sheet = session.batch_sheet
            if not sheet or sheet.id != body.get("sheet") or sheet.version != session.version:
                return self._json({"error": tr("err.stale")}, 409)
            if route == "mark":
                sheet.mark = session._mark_record(body)
                return self._json({"placed": True})
            if route in ("example", "preview", "start"):
                plan = _BatchPlan(sheet, body)
                if route == "example":
                    values, errors = plan.example(sheet.samples[0])
                    return self._json({"values": values, "errors": errors})
                if route == "preview":
                    return self._json(plan.preview(sheet, body))
                return self._json(sheet.start(plan))
            run = sheet.run
            if not run or run.id != body.get("run"):
                return self._json({"error": tr("err.stale")}, 409)
            if route == "next":
                if type(body.get("index")) is not int or body["index"] != run.done or run.done >= sheet.count:
                    return self._json({"error": tr("err.stale")}, 409)
                try:
                    chunk, headers = run.next()
                except Exception:
                    sheet.run = None  # A partial ZIP member or advanced iterator cannot be retried.
                    run.close()
                    raise UIError(tr("ui.batchFailed")) from None
                return self._send(200, chunk, "application/octet-stream", headers)
            if route == "summary" and run.done == sheet.count:
                return self._send(200, run.summary_bytes(), "text/csv; charset=utf-8")
            raise UIError(tr("err.request"))

        def do_POST(self):  # noqa: N802
            self._localized(self._post)

        def _line_style(self, body):
            return session.line_style(body)

        def _post(self, u, q):
            if not self._authorized(q):
                return self._json({"error": tr("err.forbidden")}, 403)
            if u.path == "/api/batch/upload":
                return self._batch_upload(q)
            if u.path in ("/api/upload", "/api/submission", "/api/seal", "/api/font"):
                return self._handle_upload(q, u.path)

            try:
                n = self._parse_content_length() or 0
            except ValueError as ex:
                return self._json({"error": self._error(ex)}, 400)
            # A local recipe can contain PNG seals. Bound that file upload like a PDF.
            limit = session.max_upload_bytes if u.path == "/api/recipe" else MAX_JSON_BYTES
            if n > limit:
                return self._json({"error": tr("err.largeBody")}, 413)
            raw = self.rfile.read(n) if n else b""
            if len(raw) != n:
                return self._json({"error": tr("err.incomplete")}, 400)
            try:
                body = json.loads(raw or b"{}")
            except (json.JSONDecodeError, UnicodeDecodeError):
                return self._json({"error": tr("err.json")}, 400)
            if not isinstance(body, dict):
                return self._json({"error": tr("err.object")}, 400)

            try:
                if u.path == "/api/sample":
                    name = samples.SAMPLES[body["kind"]]
                    expected = body.get("doc_id", session.doc_id), body.get("version", session.version)
                    return self._json(session.load_upload(files(samples).joinpath(name).read_bytes(), name, expected=expected))
                if u.path == "/api/blank-words":
                    return self._json(session.blank_words(body))
                if u.path == "/api/words" and session._desktop_analysis:
                    targets = session.prefetch_scan_targets(body)
                    if targets.get("stale") and q.get("prefetch") != ["1"]:
                        raise StaleRequest(tr("err.stale"))
                    return self._json(targets)
                if u.path == "/api/read-region":
                    return self._json({"words": session.read_region(body["page"], body["rect"], body)})
                if u.path == "/api/cancel-line-style":
                    session.cancel_line_style(body)
                    return self._json({})
                if u.path == "/api/line-style":
                    return self._json(self._line_style(body))
                if u.path == "/api/analyze-page":
                    return self._json(session.analyze_page(body["doc_id"], body["page"]))
                if u.path == "/api/ocr":
                    return self._json(session.recognize_labels(body["doc_id"], body["page"]))
                with session.lock:
                    if body.get("doc_id", session.doc_id) != session.doc_id:
                        return self._json({"error": tr("err.stale"), "code": "edit_stale"}, 409)
                    if body.get("version", session.version) != session.version:
                        if u.path == "/api/words" and q.get("prefetch") == ["1"]:
                            return self._json({"words": [], "stale": True})
                        return self._json({"error": tr("err.stale"), "code": "edit_stale"}, 409)
                    if u.path.startswith("/api/batch/"):
                        return self._batch_action(u.path.rsplit("/", 1)[1], body)
                    if u.path == "/api/review/scan":
                        return self._json(review.scan())
                    if u.path == "/api/review/queue":
                        review.check(body.get("scan_id"))
                        return self._json({"items": review.items})
                    if u.path in ("/api/review/apply", "/api/review/layout", "/api/review/export"):
                        with tempfile.TemporaryDirectory(dir=session.tmpdir) as directory:
                            payload, mime = review.run(u.path.rsplit("/", 1)[1], body, Path(directory))
                        return self._send(200, payload, mime)
                    if u.path == "/api/preview":
                        png = session.preview_entry(body["id"], str(body.get("value", "")), bool(body.get("erase")), body["override"])
                        result = None
                    elif u.path == "/api/blocks":
                        result = {"blocks": session.block_targets(body["page"])}
                    elif u.path == "/api/hit":
                        result = {"ink": session.has_ink(body["page"], body["rect"])}
                    elif u.path == "/api/blank":
                        result = session.type_blank(body)
                    elif u.path == "/api/words":
                        result = {"words": session.word_targets(body["page"])}
                    elif u.path == "/api/edit-text":
                        result = (session.retry_text_edit(body) if body.get("retry_font")
                                  else session.correct_text(body))
                    elif u.path == "/api/verify-sample":
                        result = session.receipt_sample()
                    elif u.path == "/api/design-submission":
                        path = session.check_submission(body["submission"])
                        result = session.load_upload(path.read_bytes(), body["filename"])
                    elif u.path == "/api/resume":
                        result = session.resume()
                    elif u.path == "/api/stamp":
                        result = session.place_mark(body)
                    elif u.path == "/api/format":
                        result = {"value": _format_value(body["kind"], body["value"])}
                    elif u.path == "/api/profile/match":
                        result = {"matches": session.match_profile(), "keys": list(profile.ALIASES)}
                    elif u.path == "/api/profile/save":
                        if body.get("consent") is not True:
                            raise UIError(tr("ui.consentNeeded"))
                        profile.set_profile(body["values"])
                        result = {"saved": True}
                    elif u.path == "/api/profile/apply":
                        result = session.apply_profile(body["ids"])
                    elif u.path == "/api/check":
                        result = session.precheck()
                    elif u.path == "/api/publish":
                        result = session.publish(body)
                    elif u.path == "/api/verify":
                        result = session.receipt(body)
                    elif u.path == "/api/value":
                        result = session.set_value(body["id"], str(body.get("value", "")), bool(body.get("erase")), body.get("override"))
                    elif u.path == "/api/style":
                        result = session.set_style(body["id"], body["override"])
                    elif u.path == "/api/free":
                        result = session.add_free(int(body["page"]), body.get("x"), body.get("y"), body.get("rect"))
                    elif u.path == "/api/resize":
                        result = session.resize_field(body["id"], body["rect"])
                    elif u.path == "/api/delete":
                        result = session.delete_field(body["id"])
                    elif u.path in ("/api/undo", "/api/redo"):
                        result = session.history(redo=u.path == "/api/redo")
                    elif u.path == "/api/recipe":
                        result = session.load_recipe(body["recipe"])
                    elif u.path == "/api/save":
                        result = {"saved": session.save()}
                    else:
                        return self._json({"error": tr("err.notFound")}, 404)
                if result is None:
                    return self._send(200, png, "image/png")
                return self._json(result)
            except Exception as ex:  # noqa: BLE001
                if isinstance(ex, StaleRequest):
                    return self._json(edit_error("edit_stale", current_language()), 409)
                if isinstance(ex, ScanRefusal):
                    return self._json(scan_refusal_error(ex, current_language()), 400)
                if isinstance(ex, applicant.NoRoom):
                    message = tr("ui.noRoom")
                    distance = max(ex.extra_width_pt, ex.extra_height_pt)
                    if distance > 0:
                        axis = "↔" if ex.extra_width_pt > 0 else "↕"
                        message += f" ({axis} {distance:.2f} pt)"
                    return self._json({"error": message, "code": "no_room", "extra_width_pt": ex.extra_width_pt,
                                       "extra_height_pt": ex.extra_height_pt}, 400)
                if u.path in _EDIT_ROUTES:
                    return self._json(edit_error(_edit_error_code(ex), current_language()), 400)
                if u.path.startswith("/api/profile/") and isinstance(ex, (RuntimeError, ImportError)):
                    return self._json({"error": tr("ui.keychainUnavailable")}, 400)
                return self._json({"error": self._error(ex)}, 400)

    return H


def serve(
    src: str | None = None,
    out: str | None = None,
    open_browser: bool = True,
    ocr: bool = False,
    allow_ocr: bool = True,
) -> None:
    session = Session(src, out, ocr=ocr, allow_ocr=allow_ocr, defer_ocr=True)
    token = secrets.token_urlsafe(16)
    try:
        with ThreadingHTTPServer(("127.0.0.1", 0), lambda *a: None) as httpd:
            port = httpd.server_address[1]
            httpd.RequestHandlerClass = make_handler(session, token, port)
            url = f"http://127.0.0.1:{port}/?t={token}"
            if ocr and allow_ocr:
                url += "&ocr=1"
            print(tr("cli.uiUrl", url=url), flush=True)
            if session.src:
                print(tr("cli.uiFields", count=len(session.fields), path=session.out), flush=True)
            else:
                print(tr("cli.uiOpen"), flush=True)
            print(tr("cli.uiStop"), flush=True)
            if open_browser:
                threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()
            httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        session.close()
