"""Browser lifetime for a double-clicked desktop bundle."""

from __future__ import annotations

import secrets
import threading
import time
import webbrowser
from contextlib import closing, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from pdf_patch import ui

CLOSE_GRACE = 10
STARTUP_GRACE = 120

# One live event stream per browser profile, including when timer callbacks in a
# background tab are suspended. Another tab takes the lock when its owner leaves.
SCRIPT = b"""
function connect() {
  let stream, release;
  const token = new URLSearchParams(location.search).get("t");
  if (!token) return;
  const controller = new AbortController();
  const hold = () => new Promise((resolve) => {
    stream = new EventSource("/api/desktop-tab?t=" + encodeURIComponent(token));
    release = resolve;
  });
  if (navigator.locks) {
    navigator.locks.request("pdf-patch-tab", { signal: controller.signal }, hold)
      .catch(() => { if (!controller.signal.aborted) hold(); });
  } else {
    hold();
  }
  window.addEventListener("pagehide", () => {
    controller.abort();
    stream?.close();
    release?.();
  }, { once: true });
}
window.addEventListener("pageshow", connect);
"""


class DesktopServer(ThreadingHTTPServer):
    def __init__(self, session: ui.Session, token: str):
        super().__init__(("127.0.0.1", 0), BaseHTTPRequestHandler)
        self.RequestHandlerClass = desktop_handler(session, token, self.server_port)
        self.deadline = time.monotonic() + STARTUP_GRACE
        self.tabs = 0
        self.lock = threading.Lock()
        self.timeout = 0.5

    @contextmanager
    def connected_tab(self):
        with self.lock:
            self.tabs += 1
        try:
            yield
        finally:
            with self.lock:
                self.tabs -= 1
                self.deadline = time.monotonic() + CLOSE_GRACE

    def run(self) -> None:
        while True:
            with self.lock:
                if not self.tabs and time.monotonic() >= self.deadline:
                    return
            self.handle_request()


def desktop_handler(session: ui.Session, token: str, port: int):
    class Handler(ui.make_handler(session, token, port)):
        def _get(self, url, query):
            if url.path == "/api/desktop-tab":
                if not self._authorized(query):
                    return self._json({"error": "Forbidden"}, 403)
                with self.server.connected_tab():
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(b": connected\n\n")
                    # The browser cancels the response on pagehide or process exit.
                    self.connection.recv(1)
                return
            if url.path == "/desktop.js" and self._ok_host():
                return self._send(200, SCRIPT, "text/javascript; charset=utf-8")
            return super()._get(url, query)

        def _send(self, code, body, ctype, extra_headers=None):
            if ctype.startswith("text/html"):
                body = body.replace(b"</head>", b'<script defer src="/desktop.js"></script></head>', 1)
            super()._send(code, body, ctype, extra_headers)

    return Handler


def launch(pdf: str | None = None) -> int:
    token = secrets.token_urlsafe(16)
    with closing(ui.Session(pdf, defer_ocr=True)) as session, DesktopServer(session, token) as server:
        url = f"http://127.0.0.1:{server.server_port}/?t={token}"
        threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()
        server.run()
    return 0
