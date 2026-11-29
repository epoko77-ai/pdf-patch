"""Supply observations only for a specific rendered document, page and resolution."""
from contextlib import contextmanager
from unittest.mock import patch

from pdf_patch import ocr


@contextmanager
def observed_words(source, page_no, words, dpi=200):
    def for_page(page, *, dpi=200):
        doc = page.parent
        if page.number != page_no or dpi != resolution:
            raise ValueError("OCR page or resolution mismatch")
        if doc.stream is not None:
            matches = doc.stream == source
        else:
            from pathlib import Path
            matches = bool(doc.name) and Path(doc.name).read_bytes() == source
        if not matches:
            raise ValueError("OCR document mismatch")
        return words

    resolution = dpi
    with patch.object(ocr, "page_words", for_page), patch.object(ocr, "available", lambda: True):
        yield
