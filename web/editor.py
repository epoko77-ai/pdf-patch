"""Dispatch browser messages through the desktop UI handler using only MEMFS and byte streams."""
import io
import json
from concurrent.futures import Executor, Future
from email.message import Message
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit

import pymupdf
from js import Object
from pyodide.ffi import to_js

from pdf_patch import ocr, ui, verify
from observations import observed_pages


class NeedsOCR(Exception):
    """The synchronous reader must wait for observations before committing its result."""


class InlineExecutor(Executor):
    """The worker already serializes requests. Keep the desktop label-result cache."""

    def submit(self, fn, /, *args, **kwargs):
        result = Future()
        # A deferred observation escapes before the session can cache an incomplete job.
        result.set_result(fn(*args, **kwargs))
        return result


session = ui.Session(defer_ocr=True, ocr_executor=InlineExecutor())


class Handler(ui.make_handler(session, "worker", 1)):
    """Capture the real handler's status, headers and body at the transport boundary."""

    def send_response(self, code, message=None):
        self.status = code
        self.response_headers = {}

    def send_header(self, key, value):
        self.response_headers[key] = value

    def end_headers(self):
        pass


async def with_ocr(req: Handler) -> None:
    """Discover precisely which rendered pages the reader asks ORT to recognize."""
    from ocr_bridge import recognize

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
    # Only label reads, receipt/precheck reads, and validation before opening a PDF
    # can get here. Never replay an edit. All observations are scoped to this request.
    pages = {}
    available = True
    try:
        with pymupdf.open(stream=source) as doc:
            for number in sorted(needed):
                pages[number] = await recognize(doc[number])
    except Exception:
        available = False  # Let the verifier report that hidden text needs visual confirmation.
    req.rfile.seek(0)
    req.wfile = io.BytesIO()
    with observed_pages(source, pages, available=available):
        req.do_POST()


async def request(method, path, headers_json, payload):
    route = urlsplit(path).path
    req = Handler.__new__(Handler)
    req.headers = Message()
    headers = {k.lower(): v for k, v in json.loads(headers_json).items()}
    req.headers["Host"] = "127.0.0.1:1"
    req.headers["X-Token"] = "worker"
    req.headers["Content-Type"] = headers.get("content-type", "")
    req.headers["Accept-Language"] = headers.get("accept-language", "ko")
    body = bytes(payload.to_py())
    req.headers["Content-Length"] = str(len(body))
    req.path, req.rfile, req.wfile = path, io.BytesIO(body), io.BytesIO()
    if not path.startswith("/api/") or route.startswith("/api/profile/") or route == "/api/save":
        req._json({"error": "Unavailable in browser edition"}, 404)
    elif method == "GET":
        req.do_GET()
    elif method != "POST":
        req._json({"error": "Unsupported method"}, 405)
    elif route in ("/api/ocr", "/api/verify", "/api/check", "/api/upload", "/api/sample"):
        await with_ocr(req)
    else:
        with observed_pages(None, {}):
            req.do_POST()
    return to_js({"status": req.status, "headers": req.response_headers, "body": req.wfile.getvalue()},
                 dict_converter=Object.fromEntries)
