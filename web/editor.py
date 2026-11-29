"""Dispatch browser messages through the desktop UI handler using only MEMFS and byte streams."""
import io
import json
from concurrent.futures import Executor, Future
from dataclasses import replace
from email.message import Message
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit

import pymupdf
from js import Object
from pyodide.ffi import to_js

from pdf_patch import inspector, native_edit, ocr, pdfsec, ui, verify
from pdf_patch.i18n import current_language
from pdf_patch.geometry import page_box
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


class BrowserSession(ui.Session):
    def _reset_edits(self, fields, scanned, image_only, *args, **kwargs):
        super()._reset_edits(fields, scanned, image_only, *args, **kwargs)
        self.printed_scans = set()
        with pymupdf.open(self.src) as doc:
            for pg in doc:
                if pg.number + 1 in scanned or not pg.get_images():
                    continue
                if inspector.classify_region(doc, pg, page_box(pg)).route in (
                        inspector.SCAN_IMAGE_ONLY, inspector.SCAN_WITH_TEXT_LAYER):
                    self.printed_scans.add(pg.number + 1)

    def _info_unlocked(self):
        info = super()._info_unlocked()
        partial = getattr(self, "printed_scans", ())
        if partial:
            info["scanned_pages"] = sorted(set(info["scanned_pages"]).union(partial))
        return info

    def word_targets(self, page):
        hidden_run = ui._hidden_run

        def visual_word(spans, rect, token, rotation):
            # Multiline hidden spans can match a repeated word on a remote line.
            # Limit candidate glyphs before matching so a click cannot clear that line.
            pad = min(12, (rect * rotation).height * .55)
            nearby = rect + (-pad, -pad, pad, pad)
            local = [replace(s, chars=tuple(c for c in s.chars if nearby.intersects(c[2])))
                     for s in spans if nearby.intersects(s.bbox)]
            match = hidden_run(local, rect, token, rotation)
            if match and nearby.contains(match[1]):
                return (token or match[0], match[1])
            return (token, None) if token else None

        with patch.object(ui, "_hidden_run", visual_word):
            targets = super().word_targets(page)
            if page in self.printed_scans:
                # Fill detection requires 85% image coverage. A partial scan has
                # editable ink even when its only text is an off-page header.
                with pymupdf.open(self.preview) as doc:
                    targets = ui._word_targets(doc[page - 1], scanned=True, allow_ocr=self.allow_ocr)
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
        return result

    def correct_text(self, body):
        apply = ui.applicant.apply

        def checked(src, dst, operations):
            # _apply still owns the unpublished candidate. Raising here rolls back
            # the preview, recipe and undo stack together, even after a failed save.
            op = operations[-1]
            reports = apply(src, dst, operations)
            with pymupdf.open(self.preview) as old, pymupdf.open(dst) as new:
                native_edit.verify_edit(old[op.page - 1].get_displaylist(), new[op.page - 1],
                                        pymupdf.Rect(op.rect), op.value)
            return reports

        with patch.object(ui.applicant, "apply", checked):
            return super().correct_text(body)


session = BrowserSession(defer_ocr=True, ocr_executor=InlineExecutor())


_EDIT_ERRORS = {
    "edit_not_applied": ("편집한 위치에서 새 글자와 화면 변화를 확인할 수 없습니다.",
                         "The edited region did not show and read back the replacement.",
                         "단어 하나를 다시 선택하세요.", "Select one word and retry."),
    "font_unavailable": ("입력한 글자를 표시할 글꼴이 없습니다.", "A replacement glyph is unavailable.",
                         "다른 글자를 입력하거나 해당 글꼴이 있는 데스크톱에서 편집하세요.",
                         "Use a different character or edit on a desktop with the required font."),
    "edit_selection": ("선택 영역에서 편집할 글자를 분리할 수 없습니다.", "The selected text could not be isolated.",
                       "한 줄에서 단어 하나를 선택하세요.", "Select one word on a single line."),
    "edit_memory": ("이 페이지를 편집할 메모리가 부족합니다.", "There is insufficient memory to edit this page.",
                    "데스크톱 버전에서 여세요.", "Open this PDF in the desktop edition."),
    "edit_stale": ("문서가 변경되었습니다.", "The document has changed.",
                   "현재 페이지에서 단어를 다시 선택하세요.", "Select the word again on the current page."),
    "ocr_unavailable": ("선택 영역을 읽지 못했습니다.", "Recognition of the selected region failed.",
                        "글자를 직접 입력하세요.", "Enter the text manually."),
    "edit_forbidden": ("문서의 편집 권한을 확인하세요.", "The document restricts this edit.",
                       "편집 권한이 있는 원본을 여세요.", "Open an editable copy from the issuer."),
    "edit_failed": ("이 PDF에서 편집을 적용하지 못했습니다.", "The PDF edit failed.",
                    "단어를 다시 선택하거나 데스크톱 버전에서 여세요.",
                    "Select the word again or open the PDF in the desktop edition."),
}
_EDIT_ROUTES = {"/api/edit-text", "/api/read-region", "/api/words"}


def edit_error(code, lang):
    ko, en, hint_ko, hint_en = _EDIT_ERRORS[code]
    message, suggestion = (ko, hint_ko) if lang == "ko" else (en, hint_en)
    return dict(error=message + " " + suggestion, code=code, message_ko=ko, message_en=en,
                suggestion=suggestion)


class Handler(ui.make_handler(session, "worker", 1)):
    """Capture the real handler's status, headers and body at the transport boundary."""

    def _error(self, exc):
        if isinstance(exc, native_edit.EditNotApplied):
            key = "edit_not_applied"
        elif isinstance(exc, MemoryError):
            key = "edit_memory"
        elif isinstance(exc, pdfsec.SecurityError):
            key = "edit_forbidden"
        elif any(s in str(exc).lower() for s in ("no font glyph", "font lacks", "no korean font", "cannot encode")):
            key = "font_unavailable"
        elif isinstance(exc, ValueError):
            key = "edit_selection"
        else:
            key = "edit_failed"
        self.edit_error_code = key
        return super()._error(exc)

    def _json(self, obj, code=200):
        if code >= 400 and urlsplit(self.path).path in _EDIT_ROUTES and "code" not in obj:
            key = "edit_stale" if code == 409 else getattr(self, "edit_error_code", "edit_failed")
            obj = edit_error(key, current_language())
        super()._json(obj, code)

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
    # Word targeting, region reads, labels, verification and pre-upload checks
    # can request observations. Mutating edits never enter the discovery pass.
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
            req._json(edit_error("ocr_unavailable", lang), 503)
            return
        available = False  # Let the verifier report that hidden text needs visual confirmation.
    req.rfile.seek(0)
    req.wfile = io.BytesIO()
    with observed_pages(source, pages, available=available):
        req.do_POST()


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


async def request(method, path, headers_json, payload):
    global review_document, review_source, review_pages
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
    elif route.startswith("/api/review/"):
        with ui.language(ui.choose_language(headers.get("accept-language"), default="ko")):
            await review_request(req, route)
    elif route in ("/api/words", "/api/read-region", "/api/ocr", "/api/verify", "/api/check", "/api/upload", "/api/sample"):
        await with_ocr(req)
    else:
        with observed_pages(None, {}):
            req.do_POST()
    if review_document != session.doc_id:
        review_document, review_source, review_pages = None, None, {}
    return to_js({"status": req.status, "headers": req.response_headers, "body": req.wfile.getvalue()},
                 dict_converter=Object.fromEntries)
