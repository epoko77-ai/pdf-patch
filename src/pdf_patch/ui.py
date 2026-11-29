"""Local web UI: click a field, type, see the page update. Standard library only.

Security: binds 127.0.0.1 on a random port, requires a per-run token on every API call
and checks the Host header (blocks DNS-rebinding pages from reading local documents).
Uploaded PDFs live only in a per-session temp directory and are removed on exit.
"""

from __future__ import annotations

import hashlib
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
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, quote, unquote, urlparse

import pymupdf

from . import fill as filler
from . import ocr as local_ocr
from .fields import Field, detect_fields, guess_label, infer_style_at, row_context, unit_after
from .i18n import LANGUAGES, catalog, choose_language, diagnostic, language, tr

SCALE = 2.0
THUMB_WIDTH_PX = 180.0
MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # 100 MiB
MAX_JSON_BYTES = 1 * 1024 * 1024  # 1 MiB
PDF_MAGIC = b"%PDF-"
CSP = (
    "default-src 'self'; "
    "script-src 'unsafe-inline'; "
    "style-src 'unsafe-inline'; "
    "img-src 'self' data: blob:; "
    "connect-src 'self'; "
    "base-uri 'self'; "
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
) -> tuple[int, list[tuple[float, float]], list[pymupdf.Matrix], list[Field], list[int], list[int]]:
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
    return pages, sizes, rotations, fields, scanned, image_only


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
        pages, sizes, rotations, fields, scanned, image_only = _parse_pdf(src, eager_ocr=self._eager_ocr)
        with self.lock:
            old_src, old_preview, old_uploaded = self.src, self.preview, self.uploaded
            self.src = src
            self.out = out
            self.filename = sanitize_filename(os.path.basename(src))
            self.uploaded = False
            self.pages = pages
            self.sizes = sizes
            self.rotations = rotations
            self._reset_edits(fields, scanned, image_only)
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

        pages, sizes, rotations, fields, scanned, image_only = _parse_pdf(None, data=data, eager_ocr=self._eager_ocr)
        try:
            with open(tmp_src, "wb") as fh:
                fh.write(data)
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
            self._reset_edits(fields, scanned, image_only)
            self.preview = tmp_src
            self.version = 0
            self.doc_id += 1
            self.report = []
            self._cleanup_previous(old_src, old_preview, old_uploaded)
            return self._info_unlocked()

    def _ui_field(self, f: Field) -> dict:
        return {**f.to_dict(), "display_rect": list(pymupdf.Rect(f.rect) * self.rotations[f.page - 1])}

    def _info_unlocked(self) -> dict:
        return {
            "loaded": self.src is not None,
            "doc_id": self.doc_id,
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

    def _reset_edits(self, fields: list[Field], scanned: list[int], image_only: list[int]) -> None:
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
        self.detected = fields.copy()
        self.fields, self.scanned = fields, scanned
        self.values, self.erase, self.overrides = {}, set(), {}
        self._past.clear()
        self._future.clear()
        self._free_seq = len(fields)

    def _snapshot(self) -> tuple:
        # Fields and individual override dictionaries are replaced, never edited in place.
        return self.fields.copy(), self.values.copy(), self.erase.copy(), self.overrides.copy()

    def _restore(self, state: tuple) -> None:
        self.fields, self.values, self.erase, self.overrides = state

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

    def _set_override(self, field: Field, override: dict) -> None:
        style = _style_override(override, field, self.scanned)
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
                self._set_override(self._field(fid), override)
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
                self.fields.remove(self._field(fid))
                self.values.pop(fid, None)
                self.overrides.pop(fid, None)
                self.erase.discard(fid)
            return self._info_unlocked()

    def add_free(self, page: int, x: float | None = None, y: float | None = None,
                 rect: list[float] | None = None) -> dict:
        with self.lock:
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
                    path = self.src
                    if values:
                        path = os.path.join(tmp, "draft.pdf")
                        filler.fill(self.src, path, values, fields, self.erase & values.keys(), overrides=self.overrides)
                    with pymupdf.open(path) as doc:
                        return doc[field.page - 1].get_pixmap(matrix=pymupdf.Matrix(SCALE, SCALE), alpha=False).tobytes("png")
            finally:
                self._restore(state)

    def _apply(self) -> None:
        if not self.values:
            old, self.preview, self.report = self.preview, self.src, []
            self.version += 1
            if old and old != self.src:
                _remove_quietly(old)
            return
        assert self.src is not None
        next_version = self.version + 1
        dst = os.path.join(self.tmpdir, f"preview-{self.doc_id}-{next_version}.pdf")
        try:
            report = filler.fill(
                self.src,
                dst,
                dict(self.values),
                fields=self.fields,
                erase=set(self.erase) & set(self.values),
                overrides=self.overrides,
            )
        except Exception:
            _remove_quietly(dst)
            raise
        old, self.preview, self.report = self.preview, dst, report
        self.version = next_version
        if old and old != self.src:
            _remove_quietly(old)  # A locked preview can be cleaned up with the session directory.

    def render(self, page: int, *, scale: float = SCALE) -> bytes:
        with self.lock:
            if self.preview is None:
                raise PageNotFound(tr("err.noDoc"))
            if not (1 <= page <= self.pages):
                raise PageNotFound(tr("err.missingPage", page=page))
            with pymupdf.open(self.preview) as doc:
                pix = doc[page - 1].get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
                return pix.tobytes("png")

    def render_thumb(self, page: int) -> bytes:
        with self.lock:
            if self.preview is None:
                raise PageNotFound(tr("err.noDoc"))
            if not (1 <= page <= self.pages):
                raise PageNotFound(tr("err.missingPage", page=page))
            w = max(self.sizes[page - 1][0], 1.0)
            scale = min(1.0, max(0.1, THUMB_WIDTH_PX / w))
            with pymupdf.open(self.preview) as doc:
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
                "values": self.values.copy(),
                "erase": sorted(self.erase),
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
                self.fields = list(restored.values())
                self.values, self.erase, self.overrides = {}, set(), {}
                for fid, value in recipe["values"].items():
                    self._field(fid)
                    if not isinstance(value, str):
                        raise UIError(tr("err.recipeValue"))
                    self.values[fid] = value
                self.erase = set(recipe.get("erase", []))
                if not self.erase <= self.values.keys():
                    raise UIError(tr("err.recipeErase"))
                for fid, override in recipe.get("overrides", {}).items():
                    self._set_override(self._field(fid), override)
            for f in self.fields:
                if f.kind == "free":
                    self._free_seq = max(self._free_seq, int(f.id.split("-u")[1]))
            return self._info_unlocked()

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
            return self._ok_host() and secrets.compare_digest(t, token)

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
                    messages = {lang: {k: v for k, v in catalog(lang).items() if k.startswith(("ui.", "err."))}
                                for lang in LANGUAGES}
                    payload = json.dumps(messages, ensure_ascii=False).replace("<", "\\u003c")
                    html = fh.read().replace("/* CATALOGS */ {}", payload)
                    return self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")
            if not self._authorized(q):
                return self._json({"error": tr("err.forbidden")}, 403)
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
                    return self._send(200, session.render(page), "image/png")
                except ValueError as ex:
                    return self._json({"error": self._error(ex)}, 400)
                except LookupError as ex:
                    return self._json({"error": self._error(ex)}, 404)
            if u.path.startswith("/api/thumb/"):
                try:
                    page = self._parse_page_param(u.path)
                    return self._send(200, session.render_thumb(page), "image/png")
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

        def _handle_upload(self, q: dict) -> None:
            ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if ctype != "application/pdf":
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
            if n > session.max_upload_bytes:
                limit_mb = max(1, session.max_upload_bytes // (1024 * 1024))
                self._json({"error": tr("err.large", mb=limit_mb)}, 413)
                return

            raw = self.rfile.read(n)
            if len(raw) != n:
                self._json({"error": tr("err.incomplete")}, 400)
                return

            name_param = (q.get("name") or [""])[0] or unquote(self.headers.get("X-Filename", ""))
            try:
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
            if u.path == "/api/upload":
                return self._handle_upload(q)

            try:
                n = self._parse_content_length() or 0
            except ValueError as ex:
                return self._json({"error": self._error(ex)}, 400)
            if n > MAX_JSON_BYTES:
                return self._json({"error": tr("err.largeBody")}, 413)
            raw = self.rfile.read(n) if n else b""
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
                    elif u.path == "/api/value":
                        result = session.set_value(body["id"], str(body.get("value", "")), bool(body.get("erase")), body.get("override"))
                    elif u.path == "/api/style":
                        result = session.set_style(body["id"], body["override"])
                    elif u.path == "/api/free":
                        result = session.add_free(int(body["page"]), body.get("x"), body.get("y"), body.get("rect"))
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
