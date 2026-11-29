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
                bounds = page.locator(".f.selected").bounding_box()
                entry = page.locator("#entry").bounding_box()
                assert max(abs(bounds[k] - entry[k]) for k in bounds) < 1
                hint = ("성명", "1990. 1. 2.", "주소")[index - 1]
                assert hint in page.locator("#entry-prompt").inner_text()
                page.fill("#entry", value)
                if index == 3:
                    page.evaluate("window.scrollTo(0, 300)")
                    y = page.evaluate("window.scrollY")
                    assert y > 0
                    for lang, arrow in (("en", "ArrowDown"), ("ko", "ArrowUp"), ("en", "ArrowDown")):
                        page.click("#language")
                        y = page.evaluate("window.scrollY")
                        page.keyboard.press(arrow)
                        page.keyboard.press("Enter")
                        page.wait_for_function("(l) => document.documentElement.lang === l", arg=lang)
                        assert page.evaluate("window.scrollY") == y
                        assert page.locator("#entry").is_visible() and page.input_value("#entry") == value
                        assert page.input_value("#field-list") == field
                        assert page.locator("#entry:focus").count() == 1
                    page.screenshot(path=folder / "fill.png")
                page.press("#entry", "Enter")
                page.wait_for_function("(n) => document.querySelectorAll('.f.filled').length === n", arg=index)
            assert page.locator("#progress").inner_text() == "Fields filled 3/10"
            page.click("#mark")
            assert page.input_value("#mark-target") == page.locator(".f.sign").get_attribute("data-id")
            assert not page.locator("dialog #dialog-lang").count()
            page.set_input_files("#seal-file", src.with_name(samples.SEAL))
            box = page.locator("#placement-box")
            box.wait_for()
            coords = box.bounding_box()
            x, y = coords["x"] + coords["width"]/2, coords["y"] + coords["height"]/2
            page.mouse.move(x, y)
            page.mouse.down()
            page.mouse.move(x - 15, y)
            page.mouse.up()
            assert box.bounding_box()["x"] == pytest.approx(coords["x"] - 15, abs=1)
            grip = page.locator("#placement-size").bounding_box()
            x, y = grip["x"] + grip["width"]/2, grip["y"] + grip["height"]/2
            page.mouse.move(x, y)
            page.mouse.down()
            page.mouse.move(x + 6, y + 6)
            page.mouse.up()
            assert box.bounding_box()["width"] > coords["width"] + 3
            page.click("#confirm-mark")
            page.locator("#dialog").wait_for(state="hidden")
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
