"""Local web UI: click a field, type, see the page update. Standard library only.

Security: binds 127.0.0.1 on a random port, requires a per-run token on every API call
and checks the Host header (blocks DNS-rebinding pages from reading local documents).
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import pymupdf

from . import fill as filler
from .fields import Field, detect_fields, infer_style_at

HTML = os.path.join(os.path.dirname(__file__), "ui.html")
SCALE = 2.0


class Session:
    def __init__(self, src: str, out: str):
        self.src, self.out = src, out
        with pymupdf.open(src) as doc:
            self.pages = doc.page_count
            self.sizes = [(p.rect.width, p.rect.height) for p in doc]
            self.rotations = [p.rotation_matrix for p in doc]
            self.fields: list[Field] = [f for p in range(doc.page_count) for f in detect_fields(doc, p)]
        self.values: dict[str, str] = {}
        self.erase: set[str] = set()  # fields whose existing ink is cleared before writing
        self.tmpdir = tempfile.mkdtemp(prefix="pdfpatch-")
        self.preview = src
        self.version = 0
        self.lock = threading.Lock()
        self.report: list[dict] = []

    def _ui_field(self, f: Field) -> dict:
        return {**f.to_dict(), "display_rect": list(pymupdf.Rect(f.rect) * self.rotations[f.page - 1])}

    def info(self) -> dict:
        return {"pages": self.pages, "sizes": self.sizes, "version": self.version, "out": self.out,
                "fields": [self._ui_field(f) for f in self.fields], "values": self.values, "erase": sorted(self.erase)}

    def set_value(self, fid: str, value: str, erase: bool = False) -> dict:
        with self.lock:
            if erase:
                self.erase.add(fid)
            else:
                self.erase.discard(fid)
            if value or erase:
                self.values[fid] = value
            else:
                self.values.pop(fid, None)
            self._apply()
            return {"version": self.version, "report": self.report}

    def add_free(self, page: int, x: float, y: float) -> dict:
        with self.lock:
            with pymupdf.open(self.src) as doc:
                pt = pymupdf.Point(x, y) * doc[page - 1].derotation_matrix
                f = infer_style_at(doc, page - 1, pt, f"p{page}-u{len(self.fields) + 1:02d}")
            self.fields.append(f)
            return self._ui_field(f)

    def _apply(self) -> None:
        self.version += 1
        if not self.values:
            self.preview, self.report = self.src, []
            return
        dst = os.path.join(self.tmpdir, f"preview-{self.version}.pdf")
        self.report = filler.fill(self.src, dst, dict(self.values), fields=self.fields, erase=set(self.erase) & set(self.values))
        old, self.preview = self.preview, dst
        if old != self.src:
            try:
                os.remove(old)
            except OSError:
                pass  # A locked preview can be cleaned up with the session directory.

    def render(self, page: int) -> bytes:
        with self.lock, pymupdf.open(self.preview) as doc:
            pix = doc[page - 1].get_pixmap(matrix=pymupdf.Matrix(SCALE, SCALE), alpha=False)
            return pix.tobytes("png")

    def save(self) -> str:
        with self.lock:
            if self.preview == self.src:
                raise ValueError("nothing filled yet")
            shutil.copyfile(self.preview, self.out)
            with open(self.out + ".pdfpatch.json", "w", encoding="utf-8") as fh:  # local edit recipe (undo / replay)
                json.dump({"source": os.path.abspath(self.src), "values": self.values, "erase": sorted(self.erase),
                           "fields": [f.to_dict() for f in self.fields if f.id in self.values]}, fh, ensure_ascii=False, indent=1)
            return self.out


def make_handler(session: Session, token: str, port: int):
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):  # quiet
            pass

        def _ok_host(self) -> bool:
            return self.headers.get("Host", "") in allowed_hosts

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200) -> None:
            self._send(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8")

        def _authorized(self, q: dict) -> bool:
            t = self.headers.get("X-Token") or (q.get("t") or [""])[0]
            return self._ok_host() and secrets.compare_digest(t, token)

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
                page = int(u.path.rsplit("/", 1)[1])
                return self._send(200, session.render(page), "image/png")
            return self._send(404, b"not found", "text/plain")

        def do_POST(self):  # noqa: N802
            u = urlparse(self.path)
            if not self._authorized(parse_qs(u.query)):
                return self._send(403, b"forbidden", "text/plain")
            n = int(self.headers.get("Content-Length", "0") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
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


def serve(src: str, out: str, open_browser: bool = True) -> None:
    session = Session(src, out)
    token = secrets.token_urlsafe(16)
    try:
        with ThreadingHTTPServer(("127.0.0.1", 0), lambda *a: None) as httpd:
            port = httpd.server_address[1]
            httpd.RequestHandlerClass = make_handler(session, token, port)
            url = f"http://127.0.0.1:{port}/?t={token}"
            print(f"pdf-patch UI: {url}\n  {len(session.fields)} fields detected; output -> {out}\n  Ctrl+C to stop")
            if open_browser:
                threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()
            httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        shutil.rmtree(session.tmpdir, ignore_errors=True)
