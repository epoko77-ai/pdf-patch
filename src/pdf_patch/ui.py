"""Local web UI: click a field, type, see the page update. Standard library only.

Security: binds 127.0.0.1 on a random port, requires a per-run token on every API call
and checks the Host header (blocks DNS-rebinding pages from reading local documents).
Uploaded PDFs live only in a per-session temp directory and are removed on exit.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import sys
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, quote, unquote, urlparse

import pymupdf

from . import fill as filler
from .fields import Field, detect_fields, infer_style_at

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


class PayloadTooLargeError(ValueError):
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


def _parse_pdf(path: str | None, ocr: bool, data: bytes | None = None) -> tuple[int, list[tuple[float, float]], list[pymupdf.Matrix], list[Field]]:
    """Open `path` (or in-memory `data`), verify it is an unencrypted PDF with >=1 page, and detect fields.

    Uploads are validated from memory so rejected bytes never touch the disk (on Windows an open
    handle would also keep a rejected temp file from being deleted)."""
    try:
        doc = pymupdf.open(stream=data, filetype="pdf") if data is not None else pymupdf.open(path)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"PDF 파일을 열 수 없습니다: {exc}") from exc
    with doc:
        if not doc.is_pdf:
            raise ValueError("올바른 PDF 파일이 아닙니다.")
        if doc.needs_pass:
            raise ValueError("암호로 보호된 PDF는 열 수 없습니다.")
        if doc.page_count <= 0:
            raise ValueError("페이지가 없는 PDF입니다.")
        pages = doc.page_count
        sizes = [(p.rect.width, p.rect.height) for p in doc]
        rotations = [p.rotation_matrix for p in doc]
        fields: list[Field] = []
        for p in range(doc.page_count):
            try:
                detected = detect_fields(doc, p, ocr=ocr)
            except TypeError as exc:
                if "ocr" not in str(exc):
                    raise
                detected = detect_fields(doc, p)
            fields.extend(detected)
    return pages, sizes, rotations, fields


class Session:
    """In-memory state for a single local UI session (optional initial PDF, switchable)."""

    def __init__(
        self,
        src: str | None = None,
        out: str | None = None,
        ocr: bool = False,
        max_upload_bytes: int = MAX_UPLOAD_BYTES,
    ):
        self.ocr = bool(ocr)
        self.max_upload_bytes = int(max_upload_bytes)
        self.tmpdir = tempfile.mkdtemp(prefix="pdfpatch-")
        self.lock = threading.Lock()
        self.src: str | None = None
        self.out: str | None = None
        self.filename: str = ""
        self.uploaded: bool = False
        self.pages: int = 0
        self.sizes: list[tuple[float, float]] = []
        self.rotations: list[pymupdf.Matrix] = []
        self.fields: list[Field] = []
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
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _cleanup_previous(self, old_src: str | None, old_preview: str | None, old_uploaded: bool) -> None:
        if old_preview and old_preview != old_src:
            _remove_quietly(old_preview)
        if old_uploaded and old_src:
            _remove_quietly(old_src)

    def _load_local(self, src: str, out: str) -> None:
        pages, sizes, rotations, fields = _parse_pdf(src, self.ocr)
        with self.lock:
            old_src, old_preview, old_uploaded = self.src, self.preview, self.uploaded
            self.src = src
            self.out = out
            self.filename = sanitize_filename(os.path.basename(src))
            self.uploaded = False
            self.pages = pages
            self.sizes = sizes
            self.rotations = rotations
            self.fields = fields
            self.values = {}
            self.erase = set()
            self.preview = src
            self.version = 0
            self.doc_id += 1
            self.report = []
            self._cleanup_previous(old_src, old_preview, old_uploaded)

    def load_upload(self, data: bytes, filename: str | None = None) -> dict:
        """Validate and load uploaded PDF bytes into the per-session temp directory."""
        if not data:
            raise ValueError("비어 있는 파일입니다.")
        if len(data) > self.max_upload_bytes:
            limit_mb = max(1, self.max_upload_bytes // (1024 * 1024))
            raise PayloadTooLargeError(f"파일 크기가 제한({limit_mb} MB)을 초과했습니다.")
        if not data.startswith(PDF_MAGIC):
            raise ValueError("올바른 PDF 파일이 아닙니다 (%PDF- 헤더가 없습니다).")

        with self.lock:
            self._upload_seq += 1
            tmp_src = os.path.join(self.tmpdir, f"upload-{self._upload_seq}.pdf")

        pages, sizes, rotations, fields = _parse_pdf(None, self.ocr, data=data)  # validate before writing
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
            self.fields = fields
            self.values = {}
            self.erase = set()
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
            "fields": [self._ui_field(f) for f in self.fields],
            "values": dict(self.values),
            "erase": sorted(self.erase),
        }

    def info(self) -> dict:
        with self.lock:
            return self._info_unlocked()

    def set_value(self, fid: str, value: str, erase: bool = False) -> dict:
        with self.lock:
            if self.src is None:
                raise ValueError("열려 있는 PDF가 없습니다.")
            prev_values = dict(self.values)
            prev_erase = set(self.erase)
            if erase:
                self.erase.add(fid)
            else:
                self.erase.discard(fid)
            if value or erase:
                self.values[fid] = value
            else:
                self.values.pop(fid, None)
            try:
                self._apply()
            except Exception:
                self.values = prev_values
                self.erase = prev_erase
                raise
            return {"version": self.version, "report": self.report}

    def add_free(self, page: int, x: float, y: float) -> dict:
        with self.lock:
            if self.src is None:
                raise ValueError("열려 있는 PDF가 없습니다.")
            if not (1 <= page <= self.pages):
                raise ValueError("페이지 번호가 올바르지 않습니다.")
            with pymupdf.open(self.src) as doc:
                pt = pymupdf.Point(x, y) * doc[page - 1].derotation_matrix
                f = infer_style_at(doc, page - 1, pt, f"p{page}-u{len(self.fields) + 1:02d}")
            self.fields.append(f)
            return self._ui_field(f)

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
                raise LookupError("열려 있는 PDF가 없습니다.")
            if not (1 <= page <= self.pages):
                raise LookupError(f"페이지 {page}이(가) 없습니다.")
            with pymupdf.open(self.preview) as doc:
                pix = doc[page - 1].get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
                return pix.tobytes("png")

    def render_thumb(self, page: int) -> bytes:
        with self.lock:
            if self.preview is None:
                raise LookupError("열려 있는 PDF가 없습니다.")
            if not (1 <= page <= self.pages):
                raise LookupError(f"페이지 {page}이(가) 없습니다.")
            w = max(self.sizes[page - 1][0], 1.0)
            scale = min(1.0, max(0.1, THUMB_WIDTH_PX / w))
            with pymupdf.open(self.preview) as doc:
                pix = doc[page - 1].get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
                return pix.tobytes("png")

    def save(self) -> str:
        with self.lock:
            if self.src is None:
                raise ValueError("열려 있는 PDF가 없습니다.")
            if not self.out or self.uploaded:
                raise ValueError("업로드한 파일은 '다운로드' 버튼으로 저장해 주세요.")
            if self.preview is None or self.preview == self.src:
                raise ValueError("아직 입력한 내용이 없습니다.")
            shutil.copyfile(self.preview, self.out)
            with open(self.out + ".pdfpatch.json", "w", encoding="utf-8") as fh:  # local edit recipe (undo / replay)
                json.dump(
                    {
                        "source": os.path.abspath(self.src),
                        "values": self.values,
                        "erase": sorted(self.erase),
                        "fields": [f.to_dict() for f in self.fields if f.id in self.values],
                    },
                    fh,
                    ensure_ascii=False,
                    indent=1,
                )
            return self.out

    def download_bytes(self) -> tuple[bytes, str]:
        """Return (filled PDF bytes, suggested filename) for browser download."""
        with self.lock:
            if self.src is None:
                raise ValueError("열려 있는 PDF가 없습니다.")
            if self.preview is None or self.preview == self.src:
                raise ValueError("아직 입력한 내용이 없습니다.")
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

        def _authorized(self, q: dict) -> bool:
            t = self.headers.get("X-Token") or (q.get("t") or [""])[0]
            return self._ok_host() and secrets.compare_digest(t, token)

        def _parse_page_param(self, path: str) -> int:
            raw = path.rsplit("/", 1)[1]
            if not raw.isdigit():
                raise ValueError("페이지 번호가 올바르지 않습니다.")
            return int(raw)

        def _parse_content_length(self) -> int | None:
            raw = self.headers.get("Content-Length")
            if raw is None or not raw.strip():
                return None
            try:
                n = int(raw.strip())
            except ValueError as exc:
                raise ValueError("잘못된 Content-Length 헤더입니다.") from exc
            if n < 0:
                raise ValueError("잘못된 Content-Length 헤더입니다.")
            return n

        def do_GET(self):  # noqa: N802
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if not self._ok_host():
                return self._send(403, b"bad host", "text/plain")
            if u.path == "/":
                with open(HTML, "rb") as fh:
                    return self._send(200, fh.read(), "text/html; charset=utf-8")
            if not self._authorized(q):
                return self._send(403, b"forbidden", "text/plain")
            if u.path == "/api/info":
                return self._json(session.info())
            if u.path.startswith("/api/page/"):
                try:
                    page = self._parse_page_param(u.path)
                    return self._send(200, session.render(page), "image/png")
                except ValueError as ex:
                    return self._json({"error": str(ex)}, 400)
                except LookupError as ex:
                    return self._json({"error": str(ex)}, 404)
            if u.path.startswith("/api/thumb/"):
                try:
                    page = self._parse_page_param(u.path)
                    return self._send(200, session.render_thumb(page), "image/png")
                except ValueError as ex:
                    return self._json({"error": str(ex)}, 400)
                except LookupError as ex:
                    return self._json({"error": str(ex)}, 404)
            if u.path == "/api/download":
                try:
                    data, fname = session.download_bytes()
                except ValueError as ex:
                    return self._json({"error": str(ex)}, 400)
                return self._send(
                    200,
                    data,
                    "application/pdf",
                    {"Content-Disposition": content_disposition_attachment(fname)},
                )
            return self._send(404, b"not found", "text/plain")

        def _handle_upload(self, q: dict) -> None:
            ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if ctype != "application/pdf":
                self._json({"error": "PDF 파일(application/pdf)만 열 수 있습니다."}, 415)
                return
            try:
                n = self._parse_content_length()
            except ValueError as ex:
                self._json({"error": str(ex)}, 400)
                return
            if n is None:
                self._json({"error": "Content-Length 헤더가 필요합니다."}, 411)
                return
            if n == 0:
                self._json({"error": "비어 있는 파일입니다."}, 400)
                return
            if n > session.max_upload_bytes:
                limit_mb = max(1, session.max_upload_bytes // (1024 * 1024))
                self._json({"error": f"파일 크기가 제한({limit_mb} MB)을 초과했습니다."}, 413)
                return

            raw = self.rfile.read(n)
            if len(raw) != n:
                self._json({"error": "업로드 데이터가 불완전합니다."}, 400)
                return

            name_param = (q.get("name") or [""])[0] or unquote(self.headers.get("X-Filename", ""))
            try:
                info = session.load_upload(raw, filename=name_param)
            except PayloadTooLargeError as ex:
                self._json({"error": str(ex)}, 413)
                return
            except Exception as ex:  # noqa: BLE001
                self._json({"error": str(ex)}, 400)
                return
            self._json(info, 200)

        def do_POST(self):  # noqa: N802
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if not self._authorized(q):
                return self._send(403, b"forbidden", "text/plain")
            if u.path == "/api/upload":
                return self._handle_upload(q)

            try:
                n = self._parse_content_length() or 0
            except ValueError as ex:
                return self._json({"error": str(ex)}, 400)
            if n > MAX_JSON_BYTES:
                return self._json({"error": "요청 본문이 너무 큽니다."}, 413)
            raw = self.rfile.read(n) if n else b""
            try:
                body = json.loads(raw or b"{}")
            except json.JSONDecodeError:
                return self._json({"error": "올바른 JSON 요청이 아닙니다."}, 400)
            if not isinstance(body, dict):
                return self._json({"error": "JSON 객체가 필요합니다."}, 400)

            try:
                if u.path == "/api/value":
                    return self._json(session.set_value(body["id"], str(body.get("value", "")), bool(body.get("erase"))))
                if u.path == "/api/free":
                    return self._json(session.add_free(int(body["page"]), float(body["x"]), float(body["y"])))
                if u.path == "/api/save":
                    return self._json({"saved": session.save()})
            except Exception as ex:  # noqa: BLE001
                return self._json({"error": str(ex)}, 400)
            return self._send(404, b"not found", "text/plain")

    return H


def serve(
    src: str | None = None,
    out: str | None = None,
    open_browser: bool = True,
    ocr: bool = False,
) -> None:
    session = Session(src, out, ocr=ocr)
    token = secrets.token_urlsafe(16)
    try:
        with ThreadingHTTPServer(("127.0.0.1", 0), lambda *a: None) as httpd:
            port = httpd.server_address[1]
            httpd.RequestHandlerClass = make_handler(session, token, port)
            url = f"http://127.0.0.1:{port}/?t={token}"
            if session.src:
                print(
                    f"pdf-patch UI: {url}\n"
                    f"  {len(session.fields)} fields detected; output -> {session.out}\n"
                    f"  Ctrl+C to stop",
                    flush=True,
                )
            else:
                print(
                    f"pdf-patch UI: {url}\n"
                    f"  open or drop a PDF in the browser (100% local; never leaves this PC)\n"
                    f"  Ctrl+C to stop",
                    flush=True,
                )
            if open_browser:
                threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()
            httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        session.close()
