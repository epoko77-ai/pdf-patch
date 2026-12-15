"""Dispatch browser messages through the desktop UI handler using only MEMFS and byte streams."""
import io
import json
import re
from collections import OrderedDict
from concurrent.futures import Executor, Future
from email.message import Message
from pathlib import Path
from types import GeneratorType
from unittest.mock import patch
from urllib.parse import urlsplit

import js
import pymupdf
from js import Object
from pyodide.ffi import to_js

from pdf_patch import font_catalog, inspector, ocr, ui, verify
from pdf_patch.geometry import page_box
from observations import observed_pages


class NeedsOCR(Exception):
    """The synchronous reader must wait for observations before committing its result."""


class InlineResult(Future):
    """Run one serialized WebAssembly read when its caller leaves the edit lock."""

    def __init__(self, fn, args, kwargs):
        super().__init__()
        self.call = lambda: fn(*args, **kwargs)

    def result(self, timeout=None):
        if not self.done() and self.set_running_or_notify_cancel():
            try:
                self.set_result(self.call())
            except Exception as exc:
                self.set_exception(exc)
            finally:
                self.call = None
        return super().result(timeout)


class InlineExecutor(Executor):
    def submit(self, fn, /, *args, **kwargs):
        return InlineResult(fn, args, kwargs)


class BrowserSession(ui.Session):
    def _reset_edits(self, fields, scanned, image_only, *args, **kwargs):
        super()._reset_edits(fields, scanned, image_only, *args, **kwargs)
        self._word_cache = OrderedDict()

    def word_targets(self, page):
        self._allow_design()
        self._page_number(page)
        # Preview paths are immutable. Undoing to the uploaded source can reuse
        # its observations without another full-page detector/recognizer pass.
        key = (self.preview, page)
        if key in self._word_cache:
            self._word_cache.move_to_end(key)
            return self._word_cache[key]
        targets = super().word_targets(page)
        bounds = pymupdf.Rect(0, 0, *self.sizes[page - 1])
        result = []
        for target in targets:
            rect = pymupdf.Rect(target["rect"]) & bounds
            if rect.is_empty:
                continue
            target["rect"] = list(rect)
            text = target["text"]
            if text and (not text.isprintable() or "\ufffd" in text):
                # Missing CID maps sometimes extract control bytes into the text input.
                # A null prefill makes the shared click handler read the visible crop.
                target["text"] = None
            result.append(target)
        if ocr.available():
            self._word_cache[key] = result
            if len(self._word_cache) > 4:
                self._word_cache.popitem(last=False)
        return result


session = BrowserSession(defer_ocr=True, ocr_executor=InlineExecutor(),
                         analysis_progress=getattr(js, "report_pdf_progress", None))


class Handler(ui.make_handler(session, "worker", 1)):
    """Capture the real handler's status, headers and body at the transport boundary."""

    pending_style = None

    def _line_style(self, body):
        args = session._click_args(body)
        displayed = session._displayed_scan
        pix = displayed[2] if displayed and displayed[:2] == args[:2] else None
        return ui._click_steps(*args, displayed=pix)

    def _json(self, obj, code=200):
        if isinstance(obj, GeneratorType):
            self.pending_style = obj
        else:
            super()._json(obj, code)

    async def finish_style(self):
        steps = self.pending_style
        words = None
        try:
            while True:
                await js.yield_worker_turn()
                if js.style_superseded() or js.ocr_should_preempt():
                    self._json(ui.edit_error("edit_stale", ui.current_language()), 409)
                    return
                page = steps.send(words)
                words = None
                if page is not None:
                    from ocr_bridge import OCRPreempted, recognize

                    try:
                        # The click runs on the preemptible style queue. It still
                        # has an active editor awaiting these recognition batches.
                        words = await recognize(page, report_progress=True)
                    except OCRPreempted:
                        self._json(ui.edit_error("edit_stale", ui.current_language()), 409)
                        return
                    except Exception:
                        pass  # Optical segmentation can still measure the print.
        except StopIteration as done:
            session._style_digest = session.preview, done.value["source_revision"]
            self._json(done.value)
        except ui.ScanRefusal as exc:
            self._json(ui.scan_refusal_error(exc, ui.current_language()), 400)
        except Exception as exc:
            self._json(ui.edit_error(ui._edit_error_code(exc), ui.current_language()), 400)
        finally:
            steps.close()

    def send_response(self, code, message=None):
        self.status = code
        self.response_headers = {}

    def send_header(self, key, value):
        self.response_headers[key] = value

    def end_headers(self):
        pass


async def with_ocr(req: Handler) -> None:
    """Discover precisely which rendered pages the reader asks ORT to recognize."""
    source = None
    needed = set()
    verifying = False
    real_verify = verify.verify

    def collect(page, *, dpi=200):
        nonlocal source
        doc = page.parent
        raw = doc.stream if doc.stream is not None else Path(doc.name).read_bytes()
        if dpi != 200 or (source is not None and raw != source):
            raise ValueError("Unexpected OCR document or resolution")
        source = raw
        needed.add(page.number)
        if not verifying:
            raise NeedsOCR()
        return []  # Only the discovery pass sees these. Its verdict is discarded below.

    def discover_verification(*args, **kwargs):
        nonlocal verifying
        verifying = True
        try:
            result = real_verify(*args, **kwargs)
            if needed:
                raise NeedsOCR()  # load_upload cleans its temporary file before committing.
            return result
        finally:
            verifying = False

    with (patch.object(ocr, "available", lambda: True), patch.object(ocr, "page_words", collect),
          patch.object(verify, "verify", discover_verification)):
        req.do_POST()
    if not needed:
        return
    from ocr_bridge import recognize
    # Word targeting, region reads, dark-panel blank typing, labels, verification
    # and pre-upload checks can request observations. Discovery aborts before commit.
    pages = {}
    available = True
    try:
        with pymupdf.open(stream=source) as doc:
            for number in sorted(needed):
                pages[number] = await recognize(doc[number], region=urlsplit(req.path).path == "/api/read-region")
    except Exception:
        if urlsplit(req.path).path == "/api/read-region":
            req.wfile = io.BytesIO()
            lang = ui.choose_language(req.headers.get("Accept-Language"), default="ko")
            req._json(ui.edit_error("ocr_unavailable", lang), 503)
            return
        available = False  # Let the verifier report that hidden text needs visual confirmation.
    req.rfile.seek(0)
    req.wfile = io.BytesIO()
    with observed_pages(source, pages, available=available):
        req.do_POST()


async def warm_ocr(req: Handler) -> None:
    """Read a scanned page while the reader looks at it.

    A blank click's style pass recognizes the same page bytes with the same call,
    so it finds these words in the recognizer cache. Nothing else changes."""
    try:
        body = json.loads(req.rfile.getvalue() or b"{}")
        page = int(body["page"])
    except (ValueError, KeyError, TypeError):
        req._json({"error": "Invalid request"}, 400)
        return
    with session.lock:
        if (body.get("doc_id"), body.get("version")) != (session.doc_id, session.version):
            req._json({"stale": True})
            return
        eligible = bool(session.preview) and session.allow_ocr and page in session.printed_scans
        source = session.preview
    if not eligible:
        req._json({"skipped": True})
        return
    from ocr_bridge import OCRPreempted, recognize
    with pymupdf.open(stream=Path(source).read_bytes(), filetype="pdf") as doc:
        if not 0 < page <= doc.page_count:
            req._json({"skipped": True})
            return
        try:
            await recognize(doc[page - 1])
        except OCRPreempted:
            raise  # The worker resumes it from the saved batches after the interactive request.
        except Exception:
            req._json({"skipped": True})
            return
    req._json({"ready": True})


# Reuse the scan observations when apply creates image-only layers. Writes run once.
review_document = None
review_source = None
review_pages = {}


async def review_request(req: Handler, route: str) -> None:
    global review_document, review_source, review_pages
    if route == "/api/review/scan" and session.src:
        from ocr_bridge import recognize
        source = Path(session.src).read_bytes()
        pages = {}
        with pymupdf.open(stream=source) as doc:
            for page in doc:
                kind = inspector.classify_region(doc, page, page_box(page)).route
                if kind in (inspector.SCAN_WITH_TEXT_LAYER, inspector.SCAN_IMAGE_ONLY):
                    try:
                        pages[page.number] = await recognize(page, confidence=True)
                    except Exception:
                        req._json({"error": ui.tr("ui.reviewBrowserOcrFailed")}, 503)
                        return
        review_document, review_source, review_pages = session.doc_id, source, pages
    with observed_pages(review_source, review_pages):
        req.do_POST()


_FONT_FILE = re.compile(r"[A-Za-z0-9]+-[0-9]{3}\.ttf")


async def _fetch_font(name: str) -> bool:
    """Ask the page to fetch one recognised free face from this site's fonts folder."""
    fetch = getattr(js, "fetch_font", None)
    if not callable(fetch) or not _FONT_FILE.fullmatch(name or ""):
        return False
    try:
        data = bytes((await fetch(name)).to_py())
        # The page checked the bytes against this release's manifest.
        return font_catalog.register(name, data)
    except Exception:  # noqa: BLE001 - offline, failed integrity or a cache write: keep the stand-in
        return False


async def _fetch_recipe_fonts(body: bytes) -> None:
    """Fetch the free faces a saved recipe's edits were drawn with, before it is replayed."""
    try:
        edits = (json.loads(body).get("recipe") or {}).get("edits") or {}
        names = {n for e in edits.values() if isinstance(e, dict)
                 for n in (e.get("catalog_used") or []) if isinstance(n, str)}
    except (ValueError, AttributeError):
        return
    for name in sorted(names)[:64]:
        if _FONT_FILE.fullmatch(name) and not (font_catalog.cache_dir() / name).is_file():
            await _fetch_font(name)


def _stand_in_file(req) -> str:
    if req.status != 200:
        return ""
    try:
        warning = json.loads(req.wfile.getvalue()).get("warning") or {}
    except ValueError:
        return ""
    return warning.get("font_file", "") if warning.get("code") == "font_stand_in" else ""


async def request(method, path, headers_json, payload):
    headers = {k.lower(): v for k, v in json.loads(headers_json).items()}
    body = bytes(payload.to_py())
    if method == "POST" and urlsplit(path).path == "/api/recipe":
        await _fetch_recipe_fonts(body)
    req = await _dispatch(method, path, headers, body)
    if method == "POST" and urlsplit(path).path == "/api/edit-text":
        name = _stand_in_file(req)
        if name and await _fetch_font(name):
            # Same recovery as an uploaded font: the server swaps the stand-in result for the
            # edit in the fetched face, or keeps the stand-in if that fails.
            state = json.loads(req.wfile.getvalue())
            edit = {**json.loads(body), "retry_font": True,
                    **{k: state[k] for k in ("doc_id", "version") if k in state}}
            retried = await _dispatch(method, path, headers, json.dumps(edit).encode())
            if retried.status == 200:
                req = retried
    return to_js({"status": req.status, "headers": req.response_headers, "body": req.wfile.getvalue()},
                 dict_converter=Object.fromEntries)


async def _dispatch(method, path, headers, body):
    global review_document, review_source, review_pages
    route = urlsplit(path).path
    req = Handler.__new__(Handler)
    req.headers = Message()
    req.headers["Host"] = "127.0.0.1:1"
    req.headers["X-Token"] = "worker"
    req.headers["Content-Type"] = headers.get("content-type", "")
    req.headers["Accept-Language"] = headers.get("accept-language", "ko")
    req.headers["Content-Length"] = str(len(body))
    req.path, req.rfile, req.wfile = path, io.BytesIO(body), io.BytesIO()
    if not path.startswith("/api/") or route.startswith("/api/profile/") or route == "/api/save":
        req._json({"error": "Unavailable in browser edition"}, 404)
    elif method == "GET":
        req.do_GET()
    elif method != "POST":
        req._json({"error": "Unsupported method"}, 405)
    elif route.startswith("/api/review/"):
        with ui.language(ui.choose_language(headers.get("accept-language"), default="ko")):
            await review_request(req, route)
    elif route in ("/api/blank-words", "/api/words", "/api/read-region", "/api/ocr", "/api/verify", "/api/check", "/api/upload", "/api/sample"):
        await with_ocr(req)
    elif route == "/api/ocr-warm":
        await warm_ocr(req)
    else:
        with observed_pages(None, {}):
            req.do_POST()
    if req.pending_style is not None:
        with ui.language(ui.choose_language(headers.get("accept-language"), default="ko")):
            await req.finish_style()
    if review_document != session.doc_id:
        review_document, review_source, review_pages = None, None, {}
    return req
