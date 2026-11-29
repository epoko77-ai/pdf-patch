"""Cross-platform smoke test for standalone PyInstaller pdf-patch bundles.

Checks:
1. Required bundled assets (`ui.html` and Nanum fonts) are present next to the executable.
2. `<exe> --help` exits 0 and mentions `ui`.
3. `<exe> ui --no-browser` starts, prints a localhost URL with token, serves `/` with token
   (200 HTML), serves `/api/info` with token (200 JSON, loaded=False), and rejects requests
   missing the token or carrying an invalid Host header (403).
"""

from __future__ import annotations

import json
import queue
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

URL_RE = re.compile(r"(http://127\.0\.0\.1:\d+/\?t=[A-Za-z0-9_-]+)")


def _check_assets(exe: Path) -> None:
    bundle_dir = exe.parent
    candidates = [bundle_dir / "_internal" / "pdf_patch", bundle_dir / "pdf_patch"]
    pkg_dir = next((p for p in candidates if (p / "ui.html").is_file()), None)
    if pkg_dir is None:
        raise AssertionError(f"ui.html not found under {bundle_dir}")
    fonts_dir = pkg_dir / "assets" / "fonts"
    for font_name in ("NanumMyeongjo-Regular.ttf", "NanumGothic-Regular.ttf"):
        if not (fonts_dir / font_name).is_file():
            raise AssertionError(f"bundled font missing: {fonts_dir / font_name}")
    print(f"[ok] bundled assets verified in {pkg_dir}")


def _check_help(exe: Path) -> None:
    proc = subprocess.run(
        [str(exe), "--help"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"--help exited {proc.returncode}: {proc.stderr}")
    if "ui" not in proc.stdout:
        raise AssertionError(f"--help output missing 'ui': {proc.stdout!r}")
    print("[ok] --help passed")


def _http_get(url: str, headers: dict[str, str] | None = None) -> tuple[int, bytes]:
    req = urllib.request.Request(url, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        with exc:
            return exc.code, exc.read()


def _check_ui_server(exe: Path) -> None:
    proc = subprocess.Popen(
        [str(exe), "ui", "--no-browser"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    lines: queue.Queue[str | None] = queue.Queue()

    def _reader() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            lines.put(line)
        lines.put(None)

    thread = threading.Thread(target=_reader, daemon=True)
    thread.start()

    seen: list[str] = []
    url: str | None = None
    try:
        deadline = time.monotonic() + 45.0
        while time.monotonic() < deadline:
            remaining = max(0.1, deadline - time.monotonic())
            try:
                line = lines.get(timeout=min(1.0, remaining))
            except queue.Empty:
                if proc.poll() is not None:
                    break
                continue
            if line is None:
                break
            seen.append(line)
            m = URL_RE.search(line)
            if m:
                url = m.group(1)
                break
        if not url:
            raise AssertionError(f"server did not print UI URL in time; output:\n{''.join(seen)}")

        parsed = urllib.parse.urlparse(url)
        token = urllib.parse.parse_qs(parsed.query)["t"][0]
        base = f"{parsed.scheme}://{parsed.netloc}"

        code, html_bytes = _http_get(url)
        if code != 200:
            raise AssertionError(f"GET /?t=... returned {code}")
        html = html_bytes.decode("utf-8", errors="replace")
        if "pdf-patch" not in html or "PDF 열기" not in html:
            raise AssertionError("GET /?t=... body missing expected UI markup")

        code, info_bytes = _http_get(f"{base}/api/info", {"X-Token": token})
        if code != 200:
            raise AssertionError(f"GET /api/info with token returned {code}")
        info = json.loads(info_bytes.decode("utf-8"))
        if info.get("loaded") is not False:
            raise AssertionError(f"expected loaded=False on empty start, got {info!r}")

        code, _ = _http_get(f"{base}/api/info")
        if code != 403:
            raise AssertionError(f"GET /api/info without token expected 403, got {code}")

        code, _ = _http_get(f"{base}/api/info", {"X-Token": token, "Host": "evil.example"})
        if code != 403:
            raise AssertionError(f"GET /api/info with bad Host expected 403, got {code}")

        print(f"[ok] ui server smoke test passed ({base})")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: smoke_test.py <path-to-pdf-patch-exe>", file=sys.stderr)
        return 2
    exe = Path(args[0]).resolve()
    if not exe.is_file():
        print(f"executable not found: {exe}", file=sys.stderr)
        return 2
    _check_assets(exe)
    _check_help(exe)
    _check_ui_server(exe)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
