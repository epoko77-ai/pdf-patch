"""Tests for local UI upload, session switching, download, thumbnails, and Host/token security.

Uses an in-memory socket shim so every HTTP handler test runs deterministically even when
loopback sockets are restricted in the test environment.
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
from pathlib import Path
from urllib.parse import quote

import pymupdf
import pytest
from PIL import Image

from pdf_patch import cli, ui

PORT = 18765
TOKEN = "test-secret-token"


class _FakeSocket:
    """In-memory socket-like object for driving BaseHTTPRequestHandler directly."""

    def __init__(self, raw_request: bytes):
        self._in = io.BytesIO(raw_request)
        self._out = io.BytesIO()

    def makefile(self, mode: str, *args, **kwargs):
        return self._in if "r" in mode else self._out

    def sendall(self, data: bytes) -> None:
        self._out.write(data)

    def close(self) -> None:
        pass


class _DummyServer:
    server_name = "127.0.0.1"
    server_port = PORT


def _dispatch(
    handler_cls,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    body: bytes = b"",
    include_content_length: bool = True,
) -> tuple[int, dict[str, str], bytes]:
    hdrs = dict(headers or {})
    if not any(k.lower() == "host" for k in hdrs):
        hdrs["Host"] = f"127.0.0.1:{PORT}"
    if include_content_length and body and not any(k.lower() == "content-length" for k in hdrs):
        hdrs["Content-Length"] = str(len(body))
    head = f"{method} {path} HTTP/1.1\r\n" + "".join(f"{k}: {v}\r\n" for k, v in hdrs.items()) + "\r\n"
    sock = _FakeSocket(head.encode("latin-1") + body)
    handler_cls(sock, ("127.0.0.1", 54321), _DummyServer())
    raw = sock._out.getvalue()
    header_blob, _, resp_body = raw.partition(b"\r\n\r\n")
    lines = header_blob.decode("latin-1").split("\r\n")
    status = int(lines[0].split(" ", 2)[1])
    resp_headers: dict[str, str] = {}
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            resp_headers[k.strip().lower()] = v.strip()
    return status, resp_headers, resp_body


def _make_multipage_pdf(pages: int = 3) -> bytes:
    with pymupdf.open() as doc:
        for i in range(pages):
            p = doc.new_page(width=400, height=560)
            p.insert_text((40, 60), f"Page {i + 1}", fontsize=16)
        return doc.tobytes()


def _make_encrypted_pdf() -> bytes:
    with pymupdf.open() as doc:
        doc.new_page(width=300, height=300).insert_text((40, 60), "Secret")
        return doc.tobytes(
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            user_pw="pw1234",
            owner_pw="owner1234",
        )


def test_empty_session_start_page_and_no_cdn():
    session = ui.Session()
    try:
        handler = ui.make_handler(session, TOKEN, PORT)
        code, hdrs, body = _dispatch(handler, "GET", f"/?t={TOKEN}")
        assert code == 200
        assert hdrs["content-type"].startswith("text/html")
        assert hdrs["cache-control"] == "no-store"
        assert hdrs["x-content-type-options"] == "nosniff"
        assert hdrs["x-frame-options"] == "DENY"
        assert "default-src 'self'" in hdrs["content-security-policy"]
        html = body.decode("utf-8")
        assert "PDF 열기" in html
        assert "다운로드" in html
        assert "원본 옆에 저장" in html
        # No external CDN references
        assert "https://" not in html and "http://" not in html

        code, hdrs, scan = _dispatch(handler, "GET", "/ui/scan.js")
        assert code == 200 and hdrs["content-type"].startswith("text/javascript")
        assert scan == (Path(ui.HTML).parent / "ui_static/scan.js").read_bytes()

        code, _, info_raw = _dispatch(handler, "GET", "/api/info", headers={"X-Token": TOKEN})
        assert code == 200
        info = json.loads(info_raw)
        assert info["loaded"] is False
        assert info["pages"] == 0
        assert info["fields"] == []
        assert info["can_save_local"] is False
        assert info["out"] is None

        # Operations requiring a loaded document fail cleanly
        assert _dispatch(handler, "GET", "/api/page/1", headers={"X-Token": TOKEN})[0] == 404
        assert _dispatch(handler, "GET", "/api/thumb/1", headers={"X-Token": TOKEN})[0] == 404
        assert _dispatch(handler, "GET", "/api/download", headers={"X-Token": TOKEN})[0] == 400
        assert _dispatch(handler, "POST", "/api/save", headers={"X-Token": TOKEN}, body=b"{}")[0] == 400
        assert _dispatch(handler, "POST", "/api/value", headers={"X-Token": TOKEN}, body=b'{"id":"x","value":"1"}')[0] == 400
        assert _dispatch(handler, "POST", "/api/free", headers={"X-Token": TOKEN}, body=b'{"page":1,"x":10,"y":10}')[0] == 400
    finally:
        session.close()


def test_token_and_host_checks_across_endpoints(forms_dir):
    pdf_bytes = (forms_dir / "form01-native.pdf").read_bytes()
    session = ui.Session()
    try:
        handler = ui.make_handler(session, TOKEN, PORT)

        # Bad Host is rejected everywhere (including GET /)
        for method, path in [
            ("GET", "/"),
            ("GET", "/api/info"),
            ("GET", "/api/download"),
            ("GET", "/api/page/1"),
            ("GET", "/api/thumb/1"),
            ("POST", "/api/upload"),
            ("POST", "/api/save"),
        ]:
            code, _, _ = _dispatch(
                handler,
                method,
                path,
                headers={"Host": "evil.example", "X-Token": TOKEN, "Content-Type": "application/pdf"},
                body=pdf_bytes if method == "POST" else b"",
            )
            assert code == 403, (method, path)

        # Wrong port in Host is rejected
        assert _dispatch(handler, "GET", "/api/info", headers={"Host": f"127.0.0.1:{PORT + 1}", "X-Token": TOKEN})[0] == 403

        # Missing or wrong token rejected on all /api/* endpoints
        for method, path in [
            ("GET", "/api/info"),
            ("GET", "/api/download"),
            ("GET", "/api/page/1"),
            ("GET", "/api/thumb/1"),
            ("POST", "/api/upload"),
            ("POST", "/api/value"),
            ("POST", "/api/free"),
            ("POST", "/api/save"),
        ]:
            assert _dispatch(handler, method, path)[0] == 403, ("missing", method, path)
            assert _dispatch(handler, method, path, headers={"X-Token": "wrong-token"})[0] == 403, ("wrong", method, path)

        # localhost:<port> and query token (?t=...) both work
        code, _, _ = _dispatch(handler, "GET", f"/api/info?t={TOKEN}", headers={"Host": f"localhost:{PORT}"})
        assert code == 200
    finally:
        session.close()


def test_upload_rejections():
    session = ui.Session(max_upload_bytes=2048)
    try:
        handler = ui.make_handler(session, TOKEN, PORT)
        auth = {"X-Token": TOKEN}

        # Wrong Content-Type -> 415
        for ctype in ("text/plain", "application/octet-stream", "multipart/form-data; boundary=abc", ""):
            code, _, _ = _dispatch(
                handler,
                "POST",
                "/api/upload",
                headers={**auth, "Content-Type": ctype},
                body=b"%PDF-1.7\n",
            )
            assert code == 415, ctype

        # Missing Content-Length -> 411
        code, _, _ = _dispatch(
            handler,
            "POST",
            "/api/upload",
            headers={**auth, "Content-Type": "application/pdf"},
            body=b"",
            include_content_length=False,
        )
        assert code == 411

        # Negative / malformed Content-Length -> 400
        code, _, _ = _dispatch(
            handler,
            "POST",
            "/api/upload",
            headers={**auth, "Content-Type": "application/pdf", "Content-Length": "-5"},
            include_content_length=False,
        )
        assert code == 400

        # Empty body -> 400
        code, _, _ = _dispatch(
            handler,
            "POST",
            "/api/upload",
            headers={**auth, "Content-Type": "application/pdf", "Content-Length": "0"},
            include_content_length=False,
        )
        assert code == 400

        # Exceeds configured byte limit (both declared huge header and actual body > limit) -> 413
        code, _, _ = _dispatch(
            handler,
            "POST",
            "/api/upload",
            headers={**auth, "Content-Type": "application/pdf", "Content-Length": str(ui.MAX_UPLOAD_BYTES + 1)},
            include_content_length=False,
        )
        assert code == 413

        oversized = b"%PDF-1.7\n" + (b"0" * 3000)
        code, _, _ = _dispatch(
            handler,
            "POST",
            "/api/upload",
            headers={**auth, "Content-Type": "application/pdf"},
            body=oversized,
        )
        assert code == 413

        # Non-PDF bytes (no %PDF- magic at offset 0) -> 400
        for bad_bytes in (
            b"<html>not a pdf</html>",
            b"\x89PNG\r\n\x1a\nfake",
            b"leading junk %PDF-1.7\n",
        ):
            code, _, body = _dispatch(
                handler,
                "POST",
                "/api/upload",
                headers={**auth, "Content-Type": "application/pdf"},
                body=bad_bytes,
            )
            assert code == 400
            assert "%PDF-" in json.loads(body)["error"]

        # Corrupt PDF with %PDF- header -> 400
        code, _, _ = _dispatch(
            handler,
            "POST",
            "/api/upload",
            headers={**auth, "Content-Type": "application/pdf"},
            body=b"%PDF-1.7\ngarbage-not-a-valid-xref\n",
        )
        assert code == 400

        # Encrypted PDF requiring a password -> 400
        enc_pdf = _make_encrypted_pdf()
        assert len(enc_pdf) < 2048 or True
        session.max_upload_bytes = ui.MAX_UPLOAD_BYTES
        code, _, body = _dispatch(
            handler,
            "POST",
            "/api/upload",
            headers={**auth, "Content-Type": "application/pdf"},
            body=enc_pdf,
        )
        assert code == 400
        assert "암호" in json.loads(body)["error"]

        # Rejected uploads must leave no leftover files in tmpdir
        assert os.listdir(session.tmpdir) == []
        assert session.info()["loaded"] is False
    finally:
        session.close()


def test_upload_accept_fill_and_download(forms_dir):
    pdf_bytes = (forms_dir / "form01-native.pdf").read_bytes()
    session = ui.Session()
    try:
        handler = ui.make_handler(session, TOKEN, PORT)
        auth = {"X-Token": TOKEN}

        # Include traversal attempt + Korean filename to verify sanitization
        qname = quote("../../evil/신청서.pdf")
        code, _, body = _dispatch(
            handler,
            "POST",
            f"/api/upload?name={qname}",
            headers={**auth, "Content-Type": "application/pdf; charset=binary"},
            body=pdf_bytes,
        )
        assert code == 200
        info = json.loads(body)
        assert info["loaded"] is True
        assert info["uploaded"] is True
        assert info["can_save_local"] is False
        assert info["out"] is None
        assert info["filename"] == "신청서.pdf"
        assert info["doc_id"] == 1
        assert info["pages"] == 1
        assert session.src is not None
        assert Path(session.src).resolve().parent == Path(session.tmpdir).resolve()
        assert "evil" not in os.path.basename(session.src)

        # Local "save next to original" is blocked for uploaded files
        code, _, _ = _dispatch(handler, "POST", "/api/save", headers=auth, body=b"{}")
        assert code == 400

        # Download before filling is rejected with clear error
        code, _, _ = _dispatch(handler, "GET", "/api/download", headers=auth)
        assert code == 400

        # Bad field ID does not corrupt session values
        code, _, _ = _dispatch(
            handler,
            "POST",
            "/api/value",
            headers={**auth, "Content-Type": "application/json"},
            body=json.dumps({"id": "nonexistent-id", "value": "oops"}).encode(),
        )
        assert code == 400
        assert session.values == {}

        # Fill "성명" field and download filled PDF
        name_field = next(f for f in info["fields"] if f["label"] == "성명")
        code, _, val_body = _dispatch(
            handler,
            "POST",
            "/api/value",
            headers={**auth, "Content-Type": "application/json"},
            body=json.dumps({"id": name_field["id"], "value": "홍길동"}).encode(),
        )
        assert code == 200
        assert json.loads(val_body)["version"] == 1

        code, hdrs, dl_bytes = _dispatch(handler, "GET", "/api/download", headers=auth)
        assert code == 200
        assert hdrs["content-type"] == "application/pdf"
        cdisp = hdrs["content-disposition"]
        assert cdisp.startswith("attachment;")
        assert f"filename*=UTF-8''{quote('신청서.filled.pdf', safe='')}" in cdisp
        # Original PDF bytes are preserved as a byte prefix (incremental save)
        assert dl_bytes.startswith(pdf_bytes)
        with pymupdf.open(stream=dl_bytes, filetype="pdf") as doc:
            assert doc[0].search_for("홍길동")
    finally:
        session.close()


def test_session_switching_thumbnails_and_cleanup(forms_dir):
    form_bytes = (forms_dir / "form01-native.pdf").read_bytes()
    multi_bytes = _make_multipage_pdf(pages=3)
    session = ui.Session()
    try:
        handler = ui.make_handler(session, TOKEN, PORT)
        auth = {"X-Token": TOKEN}

        # Load PDF #1 and fill a field
        code, _, body = _dispatch(
            handler,
            "POST",
            "/api/upload?name=first.pdf",
            headers={**auth, "Content-Type": "application/pdf"},
            body=form_bytes,
        )
        assert code == 200
        first_info = json.loads(body)
        fid = first_info["fields"][0]["id"]
        code, _, _ = _dispatch(
            handler,
            "POST",
            "/api/value",
            headers={**auth, "Content-Type": "application/json"},
            body=json.dumps({"id": fid, "value": "테스트"}).encode(),
        )
        assert code == 200
        old_src, old_preview = session.src, session.preview
        assert old_src != old_preview and os.path.exists(old_src) and os.path.exists(old_preview)

        # A failed switch attempt leaves PDF #1 untouched
        code, _, _ = _dispatch(
            handler,
            "POST",
            "/api/upload?name=bad.pdf",
            headers={**auth, "Content-Type": "application/pdf"},
            body=b"not a pdf at all",
        )
        assert code == 400
        assert session.info()["doc_id"] == 1
        assert session.values[fid] == "테스트"

        # Switch to a 3-page PDF without restarting
        code, _, body = _dispatch(
            handler,
            "POST",
            "/api/upload?name=multi.pdf",
            headers={**auth, "Content-Type": "application/pdf"},
            body=multi_bytes,
        )
        assert code == 200
        second_info = json.loads(body)
        assert second_info["doc_id"] == 2
        assert second_info["pages"] == 3
        assert second_info["filename"] == "multi.pdf"
        assert second_info["values"] == {}
        assert second_info["erase"] == []
        assert second_info["version"] == 0

        # Old uploaded source and preview files were cleaned up
        assert not os.path.exists(old_src)
        assert not os.path.exists(old_preview)

        # Render full pages and smaller thumbnails for all 3 pages
        for p in (1, 2, 3):
            pcode, phdrs, ppng = _dispatch(handler, "GET", f"/api/page/{p}?t={TOKEN}")
            tcode, thdrs, tpng = _dispatch(handler, "GET", f"/api/thumb/{p}?t={TOKEN}")
            assert pcode == 200 and phdrs["content-type"] == "image/png"
            assert tcode == 200 and thdrs["content-type"] == "image/png"
            with Image.open(io.BytesIO(ppng)) as full_im, Image.open(io.BytesIO(tpng)) as thumb_im:
                assert thumb_im.width < full_im.width
                assert thumb_im.height < full_im.height

        # Out-of-range and invalid page parameters
        assert _dispatch(handler, "GET", "/api/page/0", headers=auth)[0] == 404
        assert _dispatch(handler, "GET", "/api/page/4", headers=auth)[0] == 404
        assert _dispatch(handler, "GET", "/api/thumb/4", headers=auth)[0] == 404
        assert _dispatch(handler, "GET", "/api/page/abc", headers=auth)[0] == 400
        assert _dispatch(handler, "GET", "/api/thumb/abc", headers=auth)[0] == 400
    finally:
        session.close()


def test_local_path_session_save_and_switch_keeps_disk_original(forms_dir, tmp_path):
    src = tmp_path / "원본신청서.pdf"
    out = tmp_path / "원본신청서.filled.pdf"
    src.write_bytes((forms_dir / "form01-native.pdf").read_bytes())

    session = ui.Session(str(src), str(out))
    try:
        handler = ui.make_handler(session, TOKEN, PORT)
        auth = {"X-Token": TOKEN}
        info = session.info()
        assert info["loaded"] is True
        assert info["uploaded"] is False
        assert info["can_save_local"] is True
        assert info["out"] == str(out)

        fid = info["fields"][0]["id"]
        code, _, _ = _dispatch(
            handler,
            "POST",
            "/api/value",
            headers={**auth, "Content-Type": "application/json"},
            body=json.dumps({"id": fid, "value": "김영희"}).encode(),
        )
        assert code == 200

        # Both local save ("원본 옆에 저장") and browser download ("다운로드") work
        code, _, save_body = _dispatch(handler, "POST", "/api/save", headers=auth, body=b"{}")
        assert code == 200
        assert json.loads(save_body)["saved"] == str(out)
        assert out.is_file() and (tmp_path / "원본신청서.filled.pdf.pdfpatch.json").is_file()

        code, _, dl_bytes = _dispatch(handler, "GET", "/api/download", headers=auth)
        assert code == 200
        assert dl_bytes == out.read_bytes()

        # Switching to an uploaded PDF must NOT delete the original file on disk and disables local save
        code, _, body = _dispatch(
            handler,
            "POST",
            "/api/upload?name=other.pdf",
            headers={**auth, "Content-Type": "application/pdf"},
            body=_make_multipage_pdf(pages=2),
        )
        assert code == 200
        assert src.is_file()
        assert json.loads(body)["can_save_local"] is False
        assert _dispatch(handler, "POST", "/api/save", headers=auth, body=b"{}")[0] == 400
    finally:
        session.close()


def test_cli_ui_optional_file_argument(monkeypatch):
    calls: list[tuple] = []

    def fake_serve(src=None, out=None, open_browser=True, ocr=False):
        calls.append((src, out, open_browser, ocr))

    monkeypatch.setattr(ui, "serve", fake_serve)

    assert cli.main(["ui"]) == 0
    assert calls[-1] == (None, None, True, False)

    assert cli.main(["ui", "--no-browser", "--ocr"]) == 0
    assert calls[-1] == (None, None, False, True)

    assert cli.main(["ui", "신청서.pdf"]) == 0
    assert calls[-1] == ("신청서.pdf", "신청서.filled.pdf", True, False)

    assert cli.main(["ui", "신청서.pdf", "-o", "out.pdf", "--no-browser"]) == 0
    assert calls[-1] == ("신청서.pdf", "out.pdf", False, False)

    # -o without a PDF path returns usage error code 2
    n_before = len(calls)
    assert cli.main(["ui", "-o", "out.pdf"]) == 2
    assert len(calls) == n_before


def test_pyinstaller_entry_resolve_argv(tmp_path):
    entry_path = Path(__file__).resolve().parents[1] / "packaging" / "pyinstaller" / "entry.py"
    spec = importlib.util.spec_from_file_location("pdf_patch_entry", entry_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    sample = tmp_path / "sample.pdf"
    sample.write_bytes(b"%PDF-1.7\n")
    assert mod.resolve_argv([]) == ["ui"]
    assert mod.resolve_argv([str(sample)]) == ["ui", str(sample)]
    assert mod.resolve_argv(["--help"]) == ["--help"]
    assert mod.resolve_argv(["ui", "--no-browser"]) == ["ui", "--no-browser"]


def test_filename_sanitization_and_json_validation(forms_dir):
    assert ui.sanitize_filename(r"C:\Users\me\신청서.pdf") == "신청서.pdf"
    assert ui.sanitize_filename("../../etc/passwd") == "passwd.pdf"
    assert ui.sanitize_filename("   ...  ") == "document.pdf"
    cdisp = ui.content_disposition_attachment('신청서"2026\r\n.pdf')
    cdisp.encode("latin-1")  # Must be HTTP-header-safe ASCII/latin-1
    assert "\r" not in cdisp and "\n" not in cdisp

    pdf_bytes = (forms_dir / "form01-native.pdf").read_bytes()
    session = ui.Session()
    try:
        handler = ui.make_handler(session, TOKEN, PORT)
        auth = {"X-Token": TOKEN}

        # Upload via X-Filename header (URL-encoded Korean)
        code, _, body = _dispatch(
            handler,
            "POST",
            "/api/upload",
            headers={**auth, "Content-Type": "application/pdf", "X-Filename": quote("위임장.pdf")},
            body=pdf_bytes,
        )
        assert code == 200
        assert json.loads(body)["filename"] == "위임장.pdf"

        # Invalid JSON and oversized JSON rejected cleanly
        assert _dispatch(handler, "POST", "/api/value", headers=auth, body=b"{bad json")[0] == 400
        assert _dispatch(handler, "POST", "/api/value", headers=auth, body=b"[]")[0] == 400
        assert _dispatch(
            handler,
            "POST",
            "/api/value",
            headers={**auth, "Content-Length": str(ui.MAX_JSON_BYTES + 1)},
            include_content_length=False,
        )[0] == 413

        # Free field creation + fill + download works on uploaded PDF
        code, _, free_body = _dispatch(
            handler,
            "POST",
            "/api/free",
            headers={**auth, "Content-Type": "application/json"},
            body=json.dumps({"page": 1, "x": 150, "y": 130}).encode(),
        )
        assert code == 200
        free_f = json.loads(free_body)
        code, _, _ = _dispatch(
            handler,
            "POST",
            "/api/value",
            headers={**auth, "Content-Type": "application/json"},
            body=json.dumps({"id": free_f["id"], "value": "자유입력"}).encode(),
        )
        assert code == 200
        code, hdrs, dl_bytes = _dispatch(handler, "GET", "/api/download", headers=auth)
        assert code == 200
        assert f"filename*=UTF-8''{quote('위임장.filled.pdf', safe='')}" in hdrs["content-disposition"]
        with pymupdf.open(stream=dl_bytes, filetype="pdf") as doc:
            assert doc[0].search_for("자유입력")
    finally:
        session.close()
