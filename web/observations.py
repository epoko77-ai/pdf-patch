"""Bind precomputed OCR observations to the exact PDF bytes, page and resolution."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from pdf_patch import ocr


@contextmanager
def observed_pages(source, pages, resolution=200, *, available=True):
    def for_page(page, *, dpi=200):
        doc = page.parent
        raw = doc.stream if doc.stream is not None else Path(doc.name).read_bytes()
        if raw != source or dpi != resolution or page.number not in pages:
            raise ValueError("OCR observations do not match this document, page and resolution")
        return pages[page.number]

    with patch.object(ocr, "page_words", for_page), patch.object(ocr, "available", lambda: available):
        yield


def observed_words(source, page_no, words, dpi=200):
    return observed_pages(source, {page_no: words}, dpi)
