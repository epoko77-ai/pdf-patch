"""Local web UI for applicants and issuing agencies, served by the standard library.

Security: binds 127.0.0.1 on a random port, requires a per-run token on every API call
and checks the Host header (blocks DNS-rebinding pages from reading local documents).
Uploaded PDFs live only in a per-session temp directory and are removed on exit.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import multiprocessing
import os
import re
import secrets
import shutil
import sys
import tempfile
import threading
import webbrowser
from concurrent.futures import Future, ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from importlib.resources import files
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, quote, unquote, urlparse

import pymupdf
from PIL import Image

from . import fill as filler
from . import kformat, overlay, policy, profile, stamp, verify
from .assets import samples
from . import ocr as local_ocr
from .fields import Field, detect_fields, guess_label, infer_style_at, row_context, unit_after
from .geometry import page_box
from .i18n import LANGUAGES, catalog, choose_language, diagnostic, language, tr

SCALE = 2.0
THUMB_WIDTH_PX = 180.0
MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # 100 MiB
MAX_JSON_BYTES = 1 * 1024 * 1024  # 1 MiB
MAX_PHOTO_BYTES = 8 * 1024 * 1024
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


class PageNotFound(LookupError):
    """Localized error for an unavailable page image."""


class PayloadTooLargeError(UIError):
    """Raised when an uploaded payload exceeds the configured byte limit."""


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
        sizes = [(p.rect.width, p.rect.height) for p in doc]
        rotations = [p.rotation_matrix for p in doc]
        scanned = [p.number + 1 for p in doc if filler.is_scanned(p)]
        image_only = [n for n in scanned if not doc[n - 1].get_text("words")]
        fields = []
        for p in range(pages):
            if eager_ocr and p + 1 in image_only:
                try:
                    fields.extend(detect_fields(doc, p, ocr=True))
                    continue
                except TypeError as exc:
                    if "ocr" not in str(exc):
                        raise
            fields.extend(detect_fields(doc, p))
        if eager_ocr:
            image_only = []
        embedded = policy.read_from_xmp(policy.read_catalog_xmp(doc))
        if embedded:
            for rule in embedded.fields:
                if rule.page > pages or (page_box(doc[rule.page - 1]) & rule.rect).is_empty:
                    raise UIError(tr("err.recipeBounds"))
        groups = _choice_groups(doc) if embedded else {}
    return pages, sizes, rotations, fields, scanned, image_only, embedded, groups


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


def _prefilled_names(path: str, embedded: policy.Policy | None) -> set[str]:
    """Count entries already present in an issued PDF, including reopened submissions."""
    if embedded is None:
        return set()
    return {field["name"] for field in verify.verify(path)["fields"] if field["filled"]}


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


def _format_value(kind: str, value: str) -> str:
    formats = {"amount": kformat.amount_words, "date": kformat.format_date,
               "business": kformat.business_number, "corporate": kformat.corporate_number,
               "phone": kformat.landline, "mobile": kformat.mobile_phone}
    try:
        return formats[kind](value)
    except (ValueError, KeyError):
        raise UIError(tr("ui.badFormat")) from None


def _recognize_labels(src: str, page: int, fields: list[Field]) -> dict[str, str]:
    """Read names in a separate process. Use displayed coordinates for row/left/right tests."""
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
    ):
        self.ocr = bool(ocr)
        self.allow_ocr = allow_ocr
        self._eager_ocr = allow_ocr and ocr and not defer_ocr
        self.ocr_pages: list[int] = []
        self._ocr_pool: ProcessPoolExecutor | None = None
        self._ocr_jobs: dict[int, Future] = {}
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
        self._past: list[tuple] = []
        self._future: list[tuple] = []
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
        self.marks: dict[str, dict] = {}
        self.private: set[str] = set()
        self.seal: dict | None = None
        self.publication: str | None = None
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
            self.ocr_pages = []
            if self._ocr_pool:
                self._ocr_pool.shutdown(wait=True, cancel_futures=True)
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _cleanup_previous(self, old_src: str | None, old_preview: str | None, old_uploaded: bool) -> None:
        if old_preview and old_preview != old_src:
            _remove_quietly(old_preview)
        if old_uploaded and old_src:
            _remove_quietly(old_src)

    def _load_local(self, src: str, out: str) -> None:
        pages, sizes, rotations, fields, scanned, image_only, embedded, groups = _parse_pdf(src, eager_ocr=self._eager_ocr)
        present = _prefilled_names(src, embedded)
        with self.lock:
            old_src, old_preview, old_uploaded = self.src, self.preview, self.uploaded
            self.src = src
            self.out = out
            self.filename = sanitize_filename(os.path.basename(src))
            self.uploaded = False
            self.pages = pages
            self.sizes = sizes
            self.rotations = rotations
            self._reset_edits(fields, scanned, image_only, embedded, groups, present)
            self.preview = src
            self.version = 0
            self.doc_id += 1
            self.report = []
            self._cleanup_previous(old_src, old_preview, old_uploaded)

    def load_upload(self, data: bytes, filename: str | None = None) -> dict:
        """Validate and load uploaded PDF bytes into the per-session temp directory."""
        if not data:
            raise UIError(tr("err.empty"))
        if len(data) > self.max_upload_bytes:
            limit_mb = max(1, self.max_upload_bytes // (1024 * 1024))
            raise PayloadTooLargeError(tr("err.large", mb=limit_mb))
        if not data.startswith(PDF_MAGIC):
            raise UIError(tr("err.magic"))

        with self.lock:
            self._upload_seq += 1
            tmp_src = os.path.join(self.tmpdir, f"upload-{self._upload_seq}.pdf")

        pages, sizes, rotations, fields, scanned, image_only, embedded, groups = _parse_pdf(None, data=data, eager_ocr=self._eager_ocr)
        try:
            with open(tmp_src, "wb") as fh:
                fh.write(data)
            present = _prefilled_names(tmp_src, embedded)
        except Exception:
            _remove_quietly(tmp_src)
            raise

        with self.lock:
            old_src, old_preview, old_uploaded = self.src, self.preview, self.uploaded
            self.src = tmp_src
            self.out = None  # browser uploads save via download, never beside a previous CLI path
            self.filename = sanitize_filename(filename)
            self.uploaded = True
            self.pages = pages
            self.sizes = sizes
            self.rotations = rotations
            self._reset_edits(fields, scanned, image_only, embedded, groups, present)
            self.preview = tmp_src
            self.version = 0
            self.doc_id += 1
            self.report = []
            self._cleanup_previous(old_src, old_preview, old_uploaded)
            return self._info_unlocked()

    def _ui_field(self, f: Field) -> dict:
        rule = self.rules.get(f.id)
        return {**f.to_dict(), "display_rect": list(pymupdf.Rect(f.rect) * self.rotations[f.page - 1]),
                "locked": self.policy is not None and rule is None, "rule": rule.to_dict() if rule else None,
                "group": self.groups.get(rule.name, "") if rule else ""}

    def _info_unlocked(self) -> dict:
        return {
            "loaded": self.src is not None,
            "doc_id": self.doc_id,
            "issued": self.policy is not None,
            "prefilled": sorted(self.prefilled),
            "marked": list(self.marks),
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
            "allow_ocr": self.allow_ocr,
            "fields": [self._ui_field(f) for f in self.fields],
            "values": dict(self.values),
            "erase": sorted(self.erase),
            "scanned_pages": self.scanned,
            "overrides": self.overrides.copy(),
            "can_undo": bool(self._past),
            "can_redo": bool(self._future),
        }

    def info(self) -> dict:
        with self.lock:
            return self._info_unlocked()

    def recognize_labels(self, doc_id: int, page: int) -> dict:
        """Share one OCR job per source page across requests, reloads and undo/redo."""
        with self.lock:
            if self.doc_id != doc_id or page not in self.ocr_pages:
                raise UIError(tr("err.ocr"))
            if page not in self._ocr_jobs:
                if self._ocr_pool is None:
                    self._ocr_pool = ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn"))
                fields = [f for f in self.detected if f.page == page and not f.label]
                self._ocr_jobs[page] = self._ocr_pool.submit(_recognize_labels, self.src, page, fields)
            job = self._ocr_jobs[page]
        try:
            return {"doc_id": doc_id, "labels": job.result()}
        except Exception as exc:
            raise UIError(tr("err.ocr")) from exc

    def _reset_edits(self, fields: list[Field], scanned: list[int], image_only: list[int],
                     embedded: policy.Policy | None, groups: dict, present: set[str]) -> None:
        for job in self._ocr_jobs.values():
            job.cancel()
        self._ocr_jobs.clear()
        self.ocr_pages = []
        if self.allow_ocr and image_only:
            try:
                if local_ocr.available():
                    self.ocr_pages = image_only
            except (ImportError, OSError, RuntimeError):
                pass  # A missing native OCR library must still allow ordinary editing.
        self.policy, self.groups, self.rules = embedded, groups, {}
        self.prefilled = set()
        if embedded:
            for n, rule in enumerate(embedded.fields):
                match = next((i for i, f in enumerate(fields) if f.page == rule.page and f.id not in self.rules
                              and max(abs(a - b) for a, b in zip(rule.rect, f.rect)) < .05), None)
                if match is None:
                    match = len(fields)
                    fields.append(Field(f"p{rule.page}-policy{n}", rule.page, "cell", rule.rect))
                f = fields[match]
                width, height = self.sizes[rule.page - 1]
                page = pymupdf.Rect(0, 0, width, height) * ~self.rotations[rule.page - 1]
                rect = list(pymupdf.Rect(rule.rect) & page)
                kind = "checkbox" if rule.kind == "checkbox" else ("cell" if f.kind == "checkbox" else f.kind)
                fields[match] = replace(f, label=rule.name, rect=rect, kind=kind)
                self.rules[f.id] = rule
            self.prefilled = {fid for fid, rule in self.rules.items() if rule.name in present}
        self.marks, self.private, self.seal, self.publication = {}, set(), None, None
        self.detected = fields.copy()
        self.fields, self.scanned = fields, scanned
        self.values, self.erase, self.overrides = {}, set(), {}
        self._past.clear()
        self._future.clear()
        self._free_seq = len(fields)

    def _snapshot(self) -> tuple:
        # Fields and individual override dictionaries are replaced, never edited in place.
        return self.fields.copy(), self.values.copy(), self.erase.copy(), self.overrides.copy(), self.marks.copy(), self.private.copy()

    def _restore(self, state: tuple) -> None:
        self.fields, self.values, self.erase, self.overrides, self.marks, self.private = state

    @contextmanager
    def _edit(self):
        before = self._snapshot()
        try:
            yield
            if before == self._snapshot() and list(before[1]) == list(self.values):
                return
            self._apply()
        except Exception:
            self._restore(before)
            raise
        self._past.append(before)
        del self._past[:-100]
        self._future.clear()

    def _field(self, fid: str) -> Field:
        if self.src is None:
            raise UIError(tr("err.noDoc"))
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
        if policy.contains_full_rrn(value) or (rule and rule.kind == "rrn" and value):
            value = re.sub(r"^(\d{6})[- ]?[\d*•●]{7}$", r"\1-*******", value)
            if policy.contains_full_rrn(value):
                raise UIError(tr("ui.maskId"))
        if value and rule:
            errors = policy.validate_value(rule, value)
            if errors:
                raise UIError(tr("ui.badFormat"))
            group = self.groups.get(rule.name)
            if group and policy.is_checkbox_checked(value):
                for other, pf in self.rules.items():
                    if other != field.id and self.groups.get(pf.name) == group:
                        self.values.pop(other, None)
        if value != self.values.get(field.id):
            self.private.discard(field.id)
        if override is not None:
            self._set_override(field, override)
        if erase:
            self.erase.add(field.id)
        else:
            self.erase.discard(field.id)
        if value or erase:
            self.values[field.id] = value
        else:
            self.values.pop(field.id, None)
        return field

    def set_value(self, fid: str, value: str, erase: bool = False, override: dict | None = None) -> dict:
        with self.lock:
            with self._edit():
                self._set_entry(fid, value, erase, override)
            return self._info_unlocked() | {"report": self.report}

    def set_style(self, fid: str, override: dict) -> dict:
        with self.lock:
            with self._edit():
                self._set_override(self._editable(fid), override)
            return self._info_unlocked() | {"report": self.report}

    def history(self, redo: bool) -> dict:
        with self.lock:
            prev, following = (self._future, self._past) if redo else (self._past, self._future)
            if not prev:
                raise UIError(tr("err.redo") if redo else tr("err.undo"))
            current = self._snapshot()
            self._restore(prev[-1])
            try:
                self._apply()
            except Exception:
                self._restore(current)
                raise
            prev.pop()
            following.append(current)
            return self._info_unlocked()

    def delete_field(self, fid: str) -> dict:
        with self.lock:
            with self._edit():
                self._allow_design()
                self.fields.remove(self._field(fid))
                self.marks.pop(fid, None)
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
            state = self._snapshot()
            try:
                field = self._set_entry(fid, value, erase, override)
                fields = [f for f in self.fields if f.page == field.page]
                ids = {f.id for f in fields}
                # Overlapping fields (especially with erasure) must replay in commit order.
                values = {fid: text for fid, text in self.values.items() if fid in ids}
                with tempfile.TemporaryDirectory(dir=self.tmpdir) as tmp:
                    marks = {fid: rec for fid, rec in self.marks.items() if fid in ids}
                    path = self.src
                    if values or marks:
                        path = os.path.join(tmp, "draft.pdf")
                        self._compose(path, fields, values, marks)
                    with pymupdf.open(path) as doc:
                        return doc[field.page - 1].get_pixmap(matrix=pymupdf.Matrix(SCALE, SCALE), alpha=False).tobytes("png")
            finally:
                self._restore(state)

    def _compose(self, dst: str, fields: list[Field], values: dict, marks: dict) -> list:
        """Replay all active edits from the original. Publish only a finished preview."""
        with tempfile.TemporaryDirectory(dir=self.tmpdir) as tmp:
            source = self.src
            report = []
            if values:
                out = os.path.join(tmp, "text.pdf") if marks else dst
                report = filler.fill(source, out, values.copy(), fields, self.erase & values.keys(),
                                     overrides=self.overrides)
                source = out
            for n, (fid, record) in enumerate(marks.items(), 1):
                f = self._editable(fid)
                out = dst if n == len(marks) else os.path.join(tmp, f"mark-{n}.pdf")
                stamp.place_stamp(source, out, _artwork(record), page=f.page, rect=f.rect)
                source = out
            return report

    def _apply(self) -> None:
        if not self.values and not self.marks:
            old, self.preview, self.report = self.preview, self.src, []
            self.version += 1
            if old and old != self.src:
                _remove_quietly(old)
            return
        assert self.src is not None
        next_version = self.version + 1
        dst = os.path.join(self.tmpdir, f"preview-{self.doc_id}-{next_version}.pdf")
        try:
            report = self._compose(dst, self.fields, self.values, self.marks)
        except Exception:
            _remove_quietly(dst)
            raise
        old, self.preview, self.report = self.preview, dst, report
        self.version = next_version
        if old and old != self.src:
            _remove_quietly(old)  # A locked preview can be cleaned up with the session directory.

    def render(self, page: int, *, scale: float = SCALE, original: bool = False) -> bytes:
        with self.lock:
            if self.preview is None:
                raise PageNotFound(tr("err.noDoc"))
            if not (1 <= page <= self.pages):
                raise PageNotFound(tr("err.missingPage", page=page))
            with pymupdf.open(self.src if original else self.preview) as doc:
                pix = doc[page - 1].get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
                return pix.tobytes("png")

    def render_thumb(self, page: int, *, original: bool = False) -> bytes:
        with self.lock:
            if self.preview is None:
                raise PageNotFound(tr("err.noDoc"))
            if not (1 <= page <= self.pages):
                raise PageNotFound(tr("err.missingPage", page=page))
            w = max(self.sizes[page - 1][0], 1.0)
            scale = min(1.0, max(0.1, THUMB_WIDTH_PX / w))
            with pymupdf.open(self.src if original else self.preview) as doc:
                pix = doc[page - 1].get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
                return pix.tobytes("png")

    def _source_hash(self) -> str:
        if self.src is None:
            raise UIError(tr("err.source"))
        with open(self.src, "rb") as fh:
            return hashlib.file_digest(fh, "sha256").hexdigest()

    def recipe(self) -> dict:
        with self.lock:
            return {
                "sha256": self._source_hash(),
                "source": self.filename if self.uploaded else os.path.abspath(self.src),
                "values": {k: v for k, v in self.values.items() if k not in self.private},
                "marks": self.marks.copy(),
                "erase": sorted(self.erase - self.private),
                "overrides": self.overrides.copy(),
                "fields": [f.to_dict() for f in self.fields if f.id in self.values],
                "unfilled_fields": [f.to_dict() for f in self.fields if f.id not in self.values],
            }

    def _recipe_field(self, record: dict) -> Field:
        page, fid, kind = record["page"], record["id"], record["kind"]
        if type(page) is not int or not 1 <= page <= self.pages or kind not in ("cell", "gap", "underline", "checkbox", "free"):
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
                             ("baseline_y", -max(w, h), max(w, h)), ("baseline_offset", -h, h)):
            if k in st:
                style[k] = _number(st[k], low, high)
        if "color" in style:
            style["color"] = int(style["color"])
        return Field(fid, page, kind, list(box), str(record.get("label", "")), str(record.get("context", "")),
                     style, _number(record.get("confidence", 1), 0, 1))

    def load_recipe(self, recipe: dict) -> dict:
        """Replay on the open PDF. A recipe cannot select a local path."""
        with self.lock:
            digest = self._source_hash()
            if recipe.get("sha256", digest) != digest:
                raise UIError(tr("err.recipeSource"))
            with self._edit():
                detected = {f.id: f for f in self.detected}
                restored = {}
                for record in recipe["fields"] + recipe.get("unfilled_fields", []):
                    fid = record["id"]
                    if fid in restored:
                        raise UIError(tr("err.recipeDuplicate"))
                    f = detected.get(fid)
                    restored[fid] = f if f and record == f.to_dict() else self._recipe_field(record)
                # Older recipes describe only filled fields. Retain the other detected blanks.
                if "unfilled_fields" not in recipe:
                    restored = detected | restored
                if self.policy and restored != detected:
                    raise UIError(tr("ui.locked"))
                self.fields = list(restored.values())
                self.private, self.marks = set(), {}
                for fid, mark in recipe.get("marks", {}).items():
                    self._editable(fid)
                    _artwork(mark)
                    self.marks[fid] = mark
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
            for f in self.fields:
                if f.kind == "free":
                    self._free_seq = max(self._free_seq, int(f.id.split("-u")[1]))
            return self._info_unlocked()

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

    def place_mark(self, body: dict) -> dict:
        fid = self._editable(body["id"]).id
        if "strokes" in body:
            record = {"strokes": body["strokes"]}
            _artwork(record)
        elif self.seal and self.seal["id"] == body.get("seal_id"):
            record = {"png": self.seal["png"]}
        else:
            raise UIError(tr("ui.sealError"))
        with self._edit():
            self.marks[fid] = record
        return self.info()

    def match_profile(self) -> dict:
        labels = {}
        for job in self._ocr_jobs.values():
            if job.done() and not job.cancelled() and job.exception() is None:
                labels.update(job.result())
        targets = [replace(f, label=labels[f.id]) if not f.label and f.id in labels else f
                   for f in self.fields if not self.policy or f.id in self.rules]
        return profile.match_profile(targets)

    def apply_profile(self, ids: list) -> dict:
        with self._edit():
            for fid, value in self.match_profile().items():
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
        if not self.submission or token != self.submission:
            raise UIError(tr("err.stale"))
        return Path(self.tmpdir) / "submission.pdf"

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
                if os.path.exists(path) and os.path.samefile(self.src, path):
                    raise UIError(tr("err.sameFile"))
            recipe = self.recipe()
            if self.preview == self.src:  # Only blank fields or their styles changed.
                filler.fill(self.src, self.out, {}, fields=self.fields)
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


def make_handler(session: Session, token: str, port: int):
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
            assets = {"/ui/app.js": "text/javascript", "/ui/app.css": "text/css"}
            if u.path in assets:
                path = Path(HTML).parent / "ui_static" / u.path.rsplit("/", 1)[1]
                return self._send(200, path.read_bytes(), assets[u.path] + "; charset=utf-8")
            if not self._authorized(q):
                return self._json({"error": tr("err.forbidden")}, 403)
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
                return self._json(session.info())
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
            if ctype not in (("image/png", "image/jpeg") if photo else ("application/pdf",)):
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
            limit = min(MAX_PHOTO_BYTES, session.max_upload_bytes) if photo else session.max_upload_bytes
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
                with session.lock:
                    if photo:
                        if q.get("doc") != [str(session.doc_id)] or not session.src:
                            raise UIError(tr("err.stale"))
                        info = session.extract_seal(raw)
                    elif path == "/api/submission":
                        info = session.submit(raw, name_param)
                    else:
                        info = session.load_upload(raw, filename=name_param)
            except PayloadTooLargeError as ex:
                self._json({"error": self._error(ex)}, 413)
                return
            except Exception as ex:  # noqa: BLE001
                self._json({"error": self._error(ex)}, 400)
                return
            self._json(info, 200)

        def do_POST(self):  # noqa: N802
            self._localized(self._post)

        def _post(self, u, q):
            if not self._authorized(q):
                return self._json({"error": tr("err.forbidden")}, 403)
            if u.path in ("/api/upload", "/api/submission", "/api/seal"):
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
                if u.path == "/api/ocr":
                    return self._json(session.recognize_labels(body["doc_id"], body["page"]))
                with session.lock:
                    if body.get("doc_id", session.doc_id) != session.doc_id or body.get("version", session.version) != session.version:
                        return self._json({"error": tr("err.stale")}, 409)
                    if u.path == "/api/preview":
                        png = session.preview_entry(body["id"], str(body.get("value", "")), bool(body.get("erase")), body["override"])
                        result = None
                    elif u.path == "/api/sample":
                        name = samples.SAMPLES[body["kind"]]
                        result = session.load_upload(files(samples).joinpath(name).read_bytes(), name)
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
