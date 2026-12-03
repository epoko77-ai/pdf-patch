"""The UI can paint a newly opened scan without starting any edit-time analysis."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Event
from time import perf_counter

import pymupdf as pdf
import pytest

from pdf_patch import ui
from test_ui_upload import PORT, TOKEN, _dispatch


@pytest.fixture
def two_page_scan():
    with pdf.open() as doc, pdf.open() as source:
        page = source.new_page(width=400, height=600)
        page.insert_text((50, 80), "Applicant", fontsize=16)
        page.draw_rect((50, 100, 350, 130))
        image = page.get_pixmap(matrix=pdf.Matrix(3, 3)).tobytes("jpeg")
        for _ in range(2):
            page = doc.new_page(width=400, height=600)
            page.insert_image(page.rect, stream=image)
        return doc.tobytes()


def test_open_and_preview_do_not_analyze_scan(two_page_scan, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Open or preview started edit-time analysis")

    for owner, names in [
        (ui.local_ocr, ("available", "preload_async", "page_words")),
        (ui, ("detect_fields", "_ink_words", "_word_targets")),
        (ui.scanstyle.RasterCache, ("overview", "composite")),
        (ui.scanstyle, ("blank_reference", "measure_line_style")),
        (ui.Session, ("_executor",)),
    ]:
        for name in names:
            monkeypatch.setattr(owner, name, unexpected)
    with closing(ui.Session(defer_ocr=True)) as editor:
        info = editor.load_upload(two_page_scan)
        assert info["scanned_pages"] == info["pending_pages"] == [1, 2]
        for page in (1, 2):
            assert editor.render(page).startswith(b"\x89PNG")
            assert editor.render_thumb(page).startswith(b"\x89PNG")


def test_open_to_first_png_latency(two_page_scan):
    with closing(ui.Session(defer_ocr=True)) as editor:
        start = perf_counter()
        editor.load_upload(two_page_scan)
        assert editor.render(1).startswith(b"\x89PNG")
        assert perf_counter() - start < 2.0


def test_new_upload_overtakes_a_slow_http_open(two_page_scan):
    parsing, resume = Event(), Event()

    def progress(done, total):
        if done == 0 and not parsing.is_set():
            parsing.set()
            assert resume.wait(5)

    with closing(ui.Session(defer_ocr=True, analysis_progress=progress)) as editor, ThreadPoolExecutor(2) as requests:
        handler = ui.make_handler(editor, TOKEN, PORT)

        def upload(name):
            headers = {"X-Token": TOKEN, "Content-Type": "application/pdf", "X-Filename": name}
            return _dispatch(handler, "POST", "/api/upload", headers=headers, body=two_page_scan)[0]

        old = requests.submit(upload, "old.pdf")
        try:
            assert parsing.wait(3)
            assert requests.submit(upload, "new.pdf").result(timeout=3) == 200
        finally:
            resume.set()
        assert old.result(timeout=3) == 409
        assert editor.info()["filename"] == "new.pdf"


@pytest.mark.parametrize("switch", [False, True])
def test_retiring_a_running_click_releases_lock_and_skips_next_pass(two_page_scan, monkeypatch, switch):
    measuring, resume = Event(), Event()
    overview = ui.scanstyle.RasterCache.overview

    def pause(cache, *args):
        raster = overview(cache, *args)
        measuring.set()
        assert resume.wait(5)
        return raster

    def unexpected(*args, **kwargs):
        pytest.fail("Canceled measurement started another optical pass")

    monkeypatch.setattr(ui.scanstyle.RasterCache, "overview", pause)
    monkeypatch.setattr(ui.scanstyle, "_runs", unexpected)
    with closing(ui.Session(defer_ocr=True, ocr_executor=ThreadPoolExecutor(1))) as editor, ThreadPoolExecutor(1) as requests:
        info = editor.load_upload(two_page_scan)
        click = dict(doc_id=info["doc_id"], version=info["version"], request_id=1, page=1, x=20, y=40)
        result = requests.submit(editor.line_style, click)
        try:
            assert measuring.wait(3)
            assert editor.lock.acquire(timeout=1)
            editor.lock.release()
            editor.cancel_line_style(dict(click, request_id=2))
            if switch:
                editor.load_upload(two_page_scan)
            else:
                editor.cancel_line_style(click)
        finally:
            resume.set()
        with pytest.raises(ui.StaleRequest):
            result.result(timeout=3)
