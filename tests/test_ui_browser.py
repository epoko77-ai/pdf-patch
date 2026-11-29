"""End-to-end Chromium smoke test for environments with Playwright and loopback access."""

import os
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from pdf_patch import fill, overlay, policy, ui
from pdf_patch.assets import samples


def test_sample_language_download_and_receipt(tmp_path):
    pw = pytest.importorskip("playwright.sync_api")
    folder = Path(os.getenv("PDF_PATCH_UI_SCREENSHOTS", tmp_path))
    folder.mkdir(parents=True, exist_ok=True)
    src = Path(samples.__file__).with_name(samples.SAMPLES["native"])
    issued = tmp_path / "issued.pdf"
    policy.embed(src, issued, policy.create_from_fields(src, None))
    submitted = tmp_path / "submitted.pdf"
    fill.fill(str(issued), str(submitted), {"p1-f01": "Mina"})
    fail = tmp_path / "changed.pdf"
    with overlay.open_copy(str(submitted), str(fail)) as doc:
        doc[0].draw_rect((4, 4, 30, 20), fill=(0, 0, 0))
        overlay.save_incremental(doc)

    with pw.sync_playwright() as playwright:
        try:
            browser = playwright.chromium.launch()
        except pw.Error as exc:
            pytest.skip(f"Chromium unavailable: {exc}")
        try:
            httpd = ThreadingHTTPServer(("127.0.0.1", 0), ui.make_handler)
        except PermissionError:
            browser.close()
            pytest.skip("Sandbox denied loopback binding")
        session = ui.Session(allow_ocr=False)
        port = httpd.server_address[1]
        httpd.RequestHandlerClass = ui.make_handler(session, "browser-test", port)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            page = browser.new_page(locale="ko-KR", viewport={"width": 1200, "height": 800})
            page.goto(f"http://127.0.0.1:{port}/?t=browser-test")
            page.locator("#sample").wait_for()
            page.screenshot(path=folder / "start.png")
            page.click("#sample")
            for index, (field, value) in enumerate(zip(("p1-f01", "p1-f02", "p1-f03"),
                                                        ("Mina", "2000-01-01", "Seoul")), 1):
                page.wait_for_function("(id) => document.querySelector('#field-list').value === id", arg=field)
                page.fill("#entry", value)
                if index == 3:
                    page.evaluate("window.scrollTo(0, 300)")
                    y = page.evaluate("window.scrollY")
                    page.eval_on_selector("#language", "el => {el.value='en';el.dispatchEvent(new Event('change'))}")
                    page.wait_for_function("document.documentElement.lang === 'en'")
                    assert y > 0 and page.evaluate("window.scrollY") == y
                    assert page.input_value("#entry") == value
                    page.screenshot(path=folder / "fill.png")
                page.press("#entry", "Enter")
                page.wait_for_function("(n) => document.querySelectorAll('.f.filled').length === n", arg=index)
            with page.expect_download() as result:
                page.click("#download")
            dest = tmp_path / "filled.pdf"
            result.value.save_as(dest)
            assert dest.read_bytes().startswith(src.read_bytes())
            page.click('.modes [data-mode="3"]')
            for pdf, verdict in [(submitted, "PASS"), (fail, "FAIL")]:
                page.set_input_files("#submission-file", pdf)
                page.wait_for_function("(v) => document.querySelector('#verdict').textContent === v", arg=verdict)
                page.screenshot(path=folder / (verdict.lower()+".png"))
            assert page.locator(".region").count()
        finally:
            browser.close()
            httpd.shutdown()
            thread.join()
            httpd.server_close()
            session.close()
