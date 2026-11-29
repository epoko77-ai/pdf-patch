"""Cross-platform end-to-end smoke test for standalone PyInstaller pdf-patch bundles.

Checks:
1. Required bundled assets (`ui.html`, Nanum fonts, `LICENSE`) are present in the bundle.
2. Offline model checksums and OCR of two raster-only inputs (a small label and the pytest form).
3. Runtime-generated native & scanned Korean form PDFs (via PyMuPDF in the runner's Python):
   - `<exe> inspect <native.pdf> --json`
   - `<exe> fields <native.pdf> -o fields.json`
   - `<exe> fill <native.pdf> -o filled.pdf --set ...` (text extracted, original bytes prefix, XMP log)
   - `<exe> edit <native.pdf> --page 1 --rect ... --text 2027 -o edited.pdf` (text replaced, prefix, XMP log)
   - `<exe> fields <scan.pdf>` + `<exe> fill <scan.pdf> --erase ... --set ...` (scanned raster + hidden text + prefix)
   - Create a policy, fill a permitted field and verify the resulting PDF.
4. Bare GUI launch, browser handoff, tab reconnection and graceful session cleanup.
5. `<cli> ui --no-browser`:
   - Starts and prints a localhost URL with per-run token
   - Serves `/` with token (200 HTML) and `/api/info` with token (200 JSON, loaded=False)
   - Rejects missing token and invalid `Host` header (403)
   - `POST /api/upload` with token uploads the generated PDF (200 JSON, fields detected)
   - `GET /api/page/1` returns a PNG preview
   - `POST /api/value` fills a field (200 JSON, version >= 1)
   - `GET /api/download` returns a PDF whose bytes start with the original PDF and contain the filled text
"""

from __future__ import annotations

import io
import json
import os
import plistlib
import queue
import re
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw, ImageFont

URL_RE = re.compile(r"(http://127\.0\.0\.1:\d+/\?t=[A-Za-z0-9_-]+)")
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _run_cmd(cmd: list[str], *, timeout: int = 90, model_dir: Path | None = None,
             expected_code: int = 0) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    env.pop("PDF_PATCH_OCR_MODELS", None)
    if model_dir is not None:
        env["PDF_PATCH_OCR_MODELS"] = str(model_dir)
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
        env=env,
    )
    if proc.returncode != expected_code:
        raise AssertionError(
            f"command returned {proc.returncode} (expected {expected_code}): {cmd}\n"
            f"--- stdout ---\n{proc.stdout}\n"
            f"--- stderr ---\n{proc.stderr}"
        )
    return proc


def check_assets(exe: Path) -> Path:
    if sys.platform == "darwin":
        contents = exe.parent.parent
        info = plistlib.loads((contents / "Info.plist").read_bytes())
        if (info["CFBundleIdentifier"] != "io.github.epoko77-ai.pdf-patch"
                or info["LSMinimumSystemVersion"] != "12.0" or not info["NSHighResolutionCapable"]
                or info["CFBundleExecutable"] != exe.name):
            raise AssertionError(f"Unexpected bundle metadata: {info}")
        resources = contents / "Resources"
        if not (resources / info["CFBundleIconFile"]).is_file():
            raise AssertionError("Missing macOS app icon")
    else:
        resources = exe.parent / "_internal"
    pkg_dir = resources / "pdf_patch"
    if not (pkg_dir / "ui.html").is_file():
        raise AssertionError(f"Missing UI under {pkg_dir}")
    fonts_dir = pkg_dir / "assets" / "fonts"
    for font_name in ("NanumMyeongjo-Regular.ttf", "NanumGothic-Regular.ttf"):
        if not (fonts_dir / font_name).is_file():
            raise AssertionError(f"bundled font missing: {fonts_dir / font_name}")
    if not (resources / "LICENSE").is_file():
        raise AssertionError(f"LICENSE file not found under {resources}")
    if sys.platform == "win32":
        for path, subsystem in [(exe, 3), (exe.with_name("pdf-patch.exe"), 2)]:
            with path.open("rb") as binary:
                binary.seek(0x3C)
                pe_offset, = struct.unpack("<I", binary.read(4))
                binary.seek(pe_offset + 24 + 68)  # OptionalHeader.Subsystem
                actual, = struct.unpack("<H", binary.read(2))
                if actual != subsystem:
                    raise AssertionError(f"{path} has PE subsystem {actual}, expected {subsystem}")
        internal = pkg_dir.parent
        for dll in ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll"):
            if not (internal / dll).is_file():
                raise AssertionError(f"missing app-local x64 runtime: {dll}")
        capi = internal / "onnxruntime" / "capi"
        if not list(capi.glob("onnxruntime_pybind11_state*.pyd")) or not list(capi.glob("onnxruntime*.dll")):
            raise AssertionError(f"missing ONNX Runtime Python extension or DLLs under {capi}")
    print(f"[ok] bundled assets verified in {pkg_dir}")
    return pkg_dir


def _check_help(cmd_prefix: list[str]) -> None:
    start = time.perf_counter()
    proc = _run_cmd([*cmd_prefix, "--help"], timeout=45)
    for subcmd in ("fields", "fill", "edit", "ui"):
        if subcmd not in proc.stdout:
            raise AssertionError(f"--help output missing {subcmd!r}: {proc.stdout!r}")
    print(f"[ok] --help passed ({time.perf_counter() - start:.3f}s from process launch)")


@contextmanager
def _offline_commands(exe: Path) -> Iterator[list[str]]:
    """Block outbound traffic from the actual executable, including native libraries."""
    if sys.platform == "darwin":
        yield ["/usr/bin/sandbox-exec", "-p", "(version 1)(allow default)(deny network*)", str(exe)]
    elif sys.platform == "win32":
        # A rule can be created successfully even when the active firewall is off.
        _run_cmd(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", """
            $ErrorActionPreference = 'Stop'
            foreach ($network in Get-NetConnectionProfile) {
                $profile = $network.NetworkCategory.ToString().Replace('DomainAuthenticated', 'Domain')
                if ((Get-NetFirewallProfile -PolicyStore ActiveStore -Name $profile).Enabled -ne 'True') {
                    throw "The $profile firewall profile must be enabled for the offline test."
                }
            }
        """])
        rule = f"name=pdf-patch-smoke-{uuid.uuid4()}"
        firewall = ["netsh", "advfirewall", "firewall"]
        _run_cmd([*firewall, "add", "rule", rule, "dir=out", "action=block", "profile=any", f"program={exe}"])
        try:
            yield [str(exe)]
        finally:
            _run_cmd([*firewall, "delete", "rule", rule])
    else:
        raise RuntimeError(f"No offline smoke-test sandbox configured for {sys.platform}")


def _make_label_image_pdf(path: Path, font_path: Path) -> None:
    """Wrap a 480 × 128 pixel Korean label and its empty cell in an image-only PDF."""
    image = Image.new("L", (480, 128), 255)
    draw = ImageDraw.Draw(image)
    draw.rectangle((18, 22, 460, 106), outline=0, width=2)
    draw.line((160, 22, 160, 106), fill=0, width=2)
    draw.text((90, 64), "성명", font=ImageFont.truetype(str(font_path), 35), fill=0, anchor="mm")
    png = io.BytesIO()
    image.save(png, format="PNG")
    with pymupdf.open() as doc:
        page = doc.new_page(width=180, height=48)
        page.insert_image(page.rect, stream=png.getvalue())
        doc.save(path)


def check_offline_ocr(exe: Path, pkg_dir: Path, scan: Path, work: Path) -> dict[str, float]:
    """Check the shipped models and time first-page detection in fresh processes."""
    model_dir = pkg_dir.parent / "rapidocr" / "models"
    tiny = work / "tiny-label.pdf"
    _make_label_image_pdf(tiny, pkg_dir / "assets/fonts/NanumMyeongjo-Regular.ttf")
    timings = {}
    with _offline_commands(exe) as cmd:
        status = json.loads(_run_cmd([*cmd, "ocr-models", "--json"]).stdout)
        models = status.get("models", [])
        if not (status["installed"] and status["ready"] and sorted(m["role"] for m in models) == ["det", "rec"]
                and all(m["sha256_ok"] is True for m in models)):
            raise AssertionError(f"Expected two SHA-256-verified models inside the bundle: {status!r}")
        if {Path(m["path"]).resolve() for m in models} != {p.resolve() for p in model_dir.glob("*.onnx")}:
            raise AssertionError(f"Expected only the bundled ONNX models in {model_dir}: {models!r}")
        print(f"[ok] two bundled models verified ({sum(m['size'] for m in models):,} bytes)")
        with tempfile.TemporaryDirectory(dir=work) as empty:
            missing = _run_cmd([*cmd, "ocr-models", "--fetch", "--json"], model_dir=Path(empty), expected_code=1)
        if "Re-extract" not in missing.stderr:
            raise AssertionError(f"Missing models should direct users to restore the archive: {missing.stderr}")
        for pdf in (tiny, scan):
            with pymupdf.open(pdf) as doc:
                if doc[0].get_text("words") or not doc[0].get_image_info():
                    raise AssertionError(f"Expected a scan without a text layer: {pdf}")
        for name, pdf, use_ocr, expected in (
            ("tiny_ocr", tiny, True, {"성명"}),
            ("form_without_ocr", scan, False, set()),
            ("form_with_ocr", scan, True, {"성명", "생년월일"}),
        ):
            out = work / f"{name}.json"
            args = ["fields", str(pdf), "--page", "1", "-o", str(out)]
            if use_ocr:
                args.append("--ocr")
            start = time.perf_counter()
            _run_cmd([*cmd, *args], timeout=180)
            timings[name] = round(time.perf_counter() - start, 3)
            labels = {f["label"] for f in json.loads(out.read_text(encoding="utf-8"))}
            if not labels or not expected.issubset(labels) or (not use_ocr and "성명" in labels):
                raise AssertionError(f"{name}: unexpected field labels {labels!r}")
            print(f"[ok] {name}: {sorted(labels)} ({timings[name]:.3f}s from process launch)")
    return timings


def _make_smoke_pdfs(tmpdir: Path, font_path: Path) -> tuple[Path, Path, list[float]]:
    """Create a compact Korean native form PDF, its scanned JPEG variant, and the edit target rect."""
    native_pdf = tmpdir / "smoke-form-native.pdf"
    scan_pdf = tmpdir / "smoke-form-scan.pdf"

    doc = pymupdf.open()
    try:
        page = doc.new_page(width=595.0, height=420.0)
        font = pymupdf.Font(fontfile=str(font_path))
        page.insert_font(fontname="nm", fontfile=str(font_path))

        # Heading with an isolated year token for `<exe> edit`
        page.insert_text((190, 58), "2026 장학금 신청서", fontname="nm", fontsize=16)

        # 3-row table: text cell, money gap ("금 ... 원"), and square checkbox
        x0, x1 = 60.0, 535.0
        col_mid = 150.0
        y0, rh = 95.0, 32.0
        page.draw_rect(pymupdf.Rect(x0, y0, x1, y0 + rh * 3), width=1.2)
        for r in (1, 2):
            page.draw_line((x0, y0 + r * rh), (x1, y0 + r * rh), width=0.7)
        page.draw_line((col_mid, y0), (col_mid, y0 + rh * 3), width=0.7)

        def put_label(row: int, text: str) -> None:
            top = y0 + row * rh
            w = font.text_length(text, fontsize=10.5)
            page.insert_text(
                (x0 + (col_mid - x0 - w) / 2, top + rh / 2 + 3.8),
                text,
                fontname="nm",
                fontsize=10.5,
            )

        put_label(0, "성명")
        put_label(1, "신청금액")
        top1 = y0 + rh
        page.insert_text((col_mid + 8, top1 + rh / 2 + 3.8), "금", fontname="nm", fontsize=10.5)
        w_won = font.text_length("원", fontsize=10.5)
        page.insert_text((x1 - 8 - w_won, top1 + rh / 2 + 3.8), "원", fontname="nm", fontsize=10.5)

        put_label(2, "구분")
        top2 = y0 + 2 * rh
        bx = col_mid + 14
        page.draw_rect(pymupdf.Rect(bx, top2 + 11, bx + 10, top2 + 21), width=0.7)
        page.insert_text((bx + 14, top2 + rh / 2 + 3.8), "신규", fontname="nm", fontsize=10.5)

        doc.save(str(native_pdf), garbage=3, deflate=True)

        words = doc[0].get_text("words")
        year_word = next((w for w in words if w[4] == "2026"), None)
        if year_word is None:
            raise AssertionError(f"failed to locate '2026' token in generated form: {words!r}")
        edit_rect = [round(float(v), 2) for v in year_word[:4]]

        pix = doc[0].get_pixmap(dpi=180, colorspace=pymupdf.csGRAY, alpha=False)
        jpg_bytes = pix.tobytes("jpeg", jpg_quality=80)
        sdoc = pymupdf.open()
        try:
            spage = sdoc.new_page(width=595.0, height=420.0)
            spage.insert_image(spage.rect, stream=jpg_bytes)
            sdoc.save(str(scan_pdf), garbage=3, deflate=True)
        finally:
            sdoc.close()
    finally:
        doc.close()

    return native_pdf, scan_pdf, edit_rect


def _assert_incremental_pdf(
    src_bytes: bytes,
    out_bytes: bytes,
    *,
    expect_text: list[str],
    forbid_text: list[str] = (),
    label: str,
) -> None:
    if not out_bytes.startswith(src_bytes):
        raise AssertionError(f"{label}: output PDF does not preserve original bytes as a prefix")
    if len(out_bytes) <= len(src_bytes):
        raise AssertionError(f"{label}: output PDF has no incremental update appended")
    with pymupdf.open(stream=out_bytes, filetype="pdf") as doc:
        if doc.page_count < 1:
            raise AssertionError(f"{label}: output PDF has no pages")
        page = doc[0]
        full_text = page.get_text("text")
        for needle in expect_text:
            if not page.search_for(needle) and needle not in full_text:
                raise AssertionError(f"{label}: expected text {needle!r} not found in output; got {full_text!r}")
        for banned in forbid_text:
            if page.search_for(banned) or banned in full_text:
                raise AssertionError(f"{label}: replaced text {banned!r} still present in output")
        xmp = doc.get_xml_metadata() or ""
        if "pdfpatch:Log" not in xmp:
            raise AssertionError(f"{label}: XMP metadata missing pdfpatch:Log")


def _check_cli_end_to_end(cmd_prefix: list[str], tmpdir: Path, native_pdf: Path, scan_pdf: Path, edit_rect: list[float]) -> None:
    native_bytes = native_pdf.read_bytes()
    scan_bytes = scan_pdf.read_bytes()

    # 1. inspect
    insp = _run_cmd([*cmd_prefix, "inspect", str(native_pdf), "--json"])
    insp_data = json.loads(insp.stdout)
    if insp_data.get("pages") != 1:
        raise AssertionError(f"inspect returned unexpected pages: {insp_data!r}")
    print("[ok] inspect --json passed")

    # 2. fields (native)
    fields_json = tmpdir / "fields-native.json"
    _run_cmd([*cmd_prefix, "fields", str(native_pdf), "-o", str(fields_json)])
    detected = json.loads(fields_json.read_text(encoding="utf-8"))
    labels = {f.get("label") for f in detected}
    if "성명" not in labels or "신규" not in labels:
        raise AssertionError(f"native fields missing expected labels: {detected!r}")
    print(f"[ok] fields (native) detected {len(detected)} fields")

    # 3. fill (native: vector text + money gap + checkbox)
    filled_pdf = tmpdir / "filled-native.pdf"
    _run_cmd([
        *cmd_prefix,
        "fill",
        str(native_pdf),
        "-o",
        str(filled_pdf),
        "--set",
        "성명=홍길동",
        "--set",
        "신청금액=2,500,000",
        "--set",
        "신규=v",
    ])
    _assert_incremental_pdf(
        native_bytes,
        filled_pdf.read_bytes(),
        expect_text=["홍길동", "2,500,000"],
        label="cli fill (native)",
    )
    print("[ok] fill (native) verified text + incremental prefix + XMP log")

    policy_pdf = tmpdir / "policy.pdf"
    submission = tmpdir / "submission.pdf"
    _run_cmd([*cmd_prefix, "policy", "create", str(native_pdf), "--detect", "-o", str(policy_pdf)])
    _run_cmd([*cmd_prefix, "fill", str(policy_pdf), "--set", "성명=홍길동", "-o", str(submission)])
    verified = json.loads(_run_cmd([*cmd_prefix, "verify", str(submission), "--json"]).stdout)
    if verified.get("ok") is not True or verified.get("status") != "pass":
        raise AssertionError(f"policy submission failed verification: {verified!r}")
    print("[ok] policy create + fill + verify")

    # 4. edit (native single-line replacement)
    edited_pdf = tmpdir / "edited-native.pdf"
    edit_proc = _run_cmd([
        *cmd_prefix,
        "edit",
        str(native_pdf),
        "--page",
        "1",
        "--rect",
        *(str(v) for v in edit_rect),
        "--text",
        "2027",
        "-o",
        str(edited_pdf),
    ])
    edit_report = json.loads(edit_proc.stdout)
    if edit_report.get("page") != 1:
        raise AssertionError(f"edit report unexpected: {edit_report!r}")
    _assert_incremental_pdf(
        native_bytes,
        edited_pdf.read_bytes(),
        expect_text=["2027"],
        forbid_text=["2026"],
        label="cli edit (native)",
    )
    print("[ok] edit (native) verified replacement + incremental prefix + XMP log")

    # 5. fields + erase+fill (scanned JPEG: exercises cv2, PIL._imagingft, erase, JPEG re-encode, hidden text)
    scan_fields_json = tmpdir / "fields-scan.json"
    _run_cmd([*cmd_prefix, "fields", str(scan_pdf), "-o", str(scan_fields_json)])
    scan_fields = json.loads(scan_fields_json.read_text(encoding="utf-8"))
    cell = next((f for f in scan_fields if f.get("kind") == "cell"), None)
    if cell is None:
        raise AssertionError(f"scanned fields missing cell: {scan_fields!r}")
    scan_filled_pdf = tmpdir / "filled-scan.pdf"
    _run_cmd([
        *cmd_prefix,
        "fill",
        str(scan_pdf),
        "-o",
        str(scan_filled_pdf),
        "--erase",
        cell["id"],
        "--set",
        f"{cell['id']}=홍길동",
    ])
    _assert_incremental_pdf(
        scan_bytes,
        scan_filled_pdf.read_bytes(),
        expect_text=["홍길동"],
        label="cli erase+fill (scanned)",
    )
    print("[ok] fields + erase+fill (scanned JPEG) verified hidden text + incremental prefix")


def _http_request(
    method: str,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    data: bytes | None = None,
    timeout: float = 30.0,
) -> tuple[int, dict[str, str], bytes]:
    hdrs = dict(headers or {})
    if data is not None and not any(k.lower() == "content-length" for k in hdrs):
        hdrs["Content-Length"] = str(len(data))
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
            resp_hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, resp_hdrs, resp.read()
    except urllib.error.HTTPError as exc:
        with exc:
            resp_hdrs = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
            return exc.code, resp_hdrs, exc.read()


def exercise_ui(url: str, native_pdf: Path) -> bytes:
    parsed = urllib.parse.urlparse(url)
    token = urllib.parse.parse_qs(parsed.query)["t"][0]
    base = f"{parsed.scheme}://{parsed.netloc}"
    auth = {"X-Token": token}

    # 1. Landing HTML + initial empty info + security checks
    code, _, html_bytes = _http_request("GET", url)
    if code != 200:
        raise AssertionError(f"GET /?t=... returned {code}")
    html = html_bytes.decode("utf-8", errors="replace")
    if "pdf-patch" not in html or "PDF 열기" not in html:
        raise AssertionError("GET /?t=... body missing expected UI markup")

    code, _, info_bytes = _http_request("GET", f"{base}/api/info", headers=auth)
    if code != 200:
        raise AssertionError(f"GET /api/info with token returned {code}")
    info = json.loads(info_bytes.decode("utf-8"))
    if info.get("loaded") is not False:
        raise AssertionError(f"expected loaded=False on empty start, got {info!r}")

    code, _, _ = _http_request("GET", f"{base}/api/info")
    if code != 403:
        raise AssertionError(f"GET /api/info without token expected 403, got {code}")

    code, _, _ = _http_request("GET", f"{base}/api/info", headers={**auth, "Host": "evil.example"})
    if code != 403:
        raise AssertionError(f"GET /api/info with bad Host expected 403, got {code}")

    # 2. Upload generated PDF via /api/upload with token
    pdf_bytes = native_pdf.read_bytes()
    qname = urllib.parse.quote("신청서.pdf")
    code, _, up_bytes = _http_request(
        "POST",
        f"{base}/api/upload?name={qname}",
        headers={**auth, "Content-Type": "application/pdf"},
        data=pdf_bytes,
    )
    if code != 200:
        raise AssertionError(f"POST /api/upload returned {code}: {up_bytes.decode('utf-8', 'replace')}")
    up_info = json.loads(up_bytes.decode("utf-8"))
    if up_info.get("loaded") is not True or up_info.get("pages") != 1:
        raise AssertionError(f"unexpected upload response: {up_info!r}")
    fields = up_info.get("fields", [])
    name_field = next((f for f in fields if f.get("label") == "성명"), None)
    if name_field is None:
        name_field = next((f for f in fields if f.get("kind") == "cell"), None)
    if name_field is None:
        raise AssertionError(f"uploaded PDF missing a fillable field: {up_info.get('fields')!r}")

    # 3. Render page 1 preview PNG
    code, page_hdrs, png_bytes = _http_request("GET", f"{base}/api/page/1", headers=auth)
    if code != 200 or not png_bytes.startswith(PNG_MAGIC):
        raise AssertionError(f"GET /api/page/1 failed (status={code}, ctype={page_hdrs.get('content-type')})")

    # 4. Fill the '성명' field via /api/value
    payload = json.dumps({"id": name_field["id"], "value": "김영희"}).encode("utf-8")
    code, _, val_bytes = _http_request(
        "POST",
        f"{base}/api/value",
        headers={**auth, "Content-Type": "application/json"},
        data=payload,
    )
    if code != 200:
        raise AssertionError(f"POST /api/value returned {code}: {val_bytes.decode('utf-8', 'replace')}")
    val_info = json.loads(val_bytes.decode("utf-8"))
    if int(val_info.get("version", 0)) < 1:
        raise AssertionError(f"unexpected /api/value response: {val_info!r}")

    # 5. Download filled PDF via /api/download and verify incremental prefix + extracted text
    code, dl_hdrs, dl_bytes = _http_request("GET", f"{base}/api/download", headers=auth)
    if code != 200:
        raise AssertionError(f"GET /api/download returned {code}: {dl_bytes.decode('utf-8', 'replace')}")
    if dl_hdrs.get("content-type") != "application/pdf":
        raise AssertionError(f"unexpected download Content-Type: {dl_hdrs.get('content-type')!r}")
    _assert_incremental_pdf(
        pdf_bytes,
        dl_bytes,
        expect_text=["김영희"],
        label="ui upload+fill+download",
    )
    print(f"[ok] ui end-to-end smoke test passed (upload -> render -> fill -> download at {base})")
    return dl_bytes


def check_desktop_ui(gui: Path, pdf: Path) -> bytes:
    """Capture the URL handed to a browser on a bare launch, then close the last tab."""
    with tempfile.TemporaryDirectory(prefix="pdf-patch-gui-") as tmp:
        work = Path(tmp)
        handoff = work / "browser-url"
        # Use webbrowser's normal dispatch, even with all standard streams detached.
        # Forward slashes also quote correctly in webbrowser's POSIX shlex on Windows.
        browser = (f'"{Path(sys.executable).as_posix()}" -I "{Path(__file__).resolve().as_posix()}" '
                   f'--capture-browser-url "{handoff.as_posix()}" "%s"')
        env = {**os.environ, "BROWSER": browser, "TMPDIR": tmp, "TMP": tmp, "TEMP": tmp}
        proc = subprocess.Popen([str(gui)], env=env, stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            deadline = time.monotonic() + 60
            while not handoff.is_file():
                if proc.poll() is not None or time.monotonic() >= deadline:
                    raise AssertionError(f"Windowed launcher failed to open a browser (exit {proc.poll()})")
                time.sleep(0.1)
            url = handoff.read_text(encoding="utf-8")
            if not list(work.glob("pdfpatch-*")):
                raise AssertionError("Expected a temporary desktop session inside the test directory")
            if not URL_RE.fullmatch(url):
                raise AssertionError("Windowed launcher did not open a tokenized loopback URL")
            base, query = url.split("/?", 1)
            if _http_request("GET", f"{base}/api/desktop-tab")[0] != 403:
                raise AssertionError("Unauthenticated tab connection accepted")
            if b'src="/desktop.js"' not in _http_request("GET", url)[2]:
                raise AssertionError("Desktop page missing its tab lifecycle script")
            if b"EventSource" not in _http_request("GET", f"{base}/desktop.js")[2]:
                raise AssertionError("Missing desktop tab script")
            tab_url = f"{base}/api/desktop-tab?{query}"
            with _NO_PROXY_OPENER.open(tab_url, timeout=30) as tab:
                if tab.readline() != b": connected\n":
                    raise AssertionError("Desktop tab stream failed to connect")
                filled = exercise_ui(url, pdf)
            # Reopen during the grace period (reload), then keep a second connection
            # alive beyond the original deadline, as with two browser profiles.
            with _NO_PROXY_OPENER.open(tab_url, timeout=30) as remaining:
                if remaining.readline() != b": connected\n":
                    raise AssertionError("Reload lost its session")
                with _NO_PROXY_OPENER.open(tab_url, timeout=30) as second:
                    second.readline()
                time.sleep(11)
                if _http_request("GET", url)[0] != 200:
                    raise AssertionError("Server quit while a tab was open")
            closed = time.monotonic()
            if proc.wait(timeout=25) != 0 or list(work.glob("pdfpatch-*")):
                raise AssertionError("Windowed process did not clean up its local session")
            if time.monotonic() - closed < 9:
                raise AssertionError("Desktop process exited before its ten-second close grace")
            print("[ok] bare desktop launch, browser handoff, tab reload and clean exit")
            return filled
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)


def _check_ui_server(cmd_prefix: list[str], native_pdf: Path) -> None:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    proc = subprocess.Popen(
        [*cmd_prefix, "ui", "--no-browser"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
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
        deadline = time.monotonic() + 60.0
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

        exercise_ui(url, native_pdf)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        thread.join(timeout=2)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) == 3 and args[0] == "--capture-browser-url":
        handoff = Path(args[1])
        staged = handoff.with_suffix(".tmp")
        staged.write_text(args[2], encoding="utf-8")
        staged.replace(handoff)
        return 0
    if len(args) != 1:
        print("usage: smoke_test.py <path-to-cli-executable>", file=sys.stderr)
        return 2
    exe = Path(args[0]).resolve()
    if not exe.is_file():
        print(f"executable not found: {exe}", file=sys.stderr)
        return 2

    cmd_prefix = [str(exe)]
    _check_help(cmd_prefix)
    pkg_dir = check_assets(exe)

    with tempfile.TemporaryDirectory(prefix="pdf-patch-smoke-") as td:
        tmpdir = Path(td)
        generator = Path(__file__).resolve().parents[2] / "tools" / "make_forms.py"
        _run_cmd([sys.executable, "-I", str(generator), str(tmpdir)])
        check_offline_ocr(exe, pkg_dir, tmpdir / "form02-scan-jpeg300.pdf", tmpdir)
        serif_font = pkg_dir / "assets/fonts/NanumMyeongjo-Regular.ttf"
        native_pdf, scan_pdf, edit_rect = _make_smoke_pdfs(tmpdir, serif_font)
        _check_cli_end_to_end(cmd_prefix, tmpdir, native_pdf, scan_pdf, edit_rect)
        _check_ui_server(cmd_prefix, native_pdf)
        gui = exe.with_name("pdf-patch.exe") if sys.platform == "win32" else exe
        check_desktop_ui(gui, native_pdf)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
