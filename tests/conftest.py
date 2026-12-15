import os
import sys

import pytest

from pdf_patch.fonts import resolve

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))


@pytest.fixture(scope="session")
def korean_font():
    try:
        return resolve("", "serif")[0]  # resolve also checks sans if only one class is installed.
    except FileNotFoundError as exc:
        pytest.skip(str(exc))


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    """Some edits request an installed font only if the PDF's own glyphs cannot be reused."""
    try:
        return (yield)
    except FileNotFoundError as exc:
        try:
            resolve("", "serif")
        except FileNotFoundError as missing_font:
            if exc.args == missing_font.args:
                pytest.skip(str(missing_font))
        raise


@pytest.fixture(scope="session")
def forms_dir(tmp_path_factory, korean_font):
    """Synthetic blank forms with ground truth (native, JPEG scan, 1-bit scan, OCR scan)."""
    import make_forms

    d = tmp_path_factory.mktemp("forms")
    make_forms.main(str(d))
    return d


@pytest.fixture(scope="session")
def scans_dir(tmp_path_factory, korean_font):
    """A subset of synthetic scans covering the main encodings."""
    import make_synthetic

    d = tmp_path_factory.mktemp("synthetic")
    for i, vid in enumerate(["syn01-jpeg-gray-ocr", "syn04-ccitt-ocr", "syn05-mask-noocr", "syn07-rotate90-noocr",
                             "syn08-rotmatrix-ocr", "syn11-native", "syn14-mrc"]):
        make_synthetic.build(vid, make_synthetic.VARIANTS[vid], str(d), seed=1000 + i)
    return d


@pytest.fixture(autouse=True)
def _english_messages(monkeypatch):
    """Message assertions are written in English; the host locale (e.g. ko_KR) must not change them."""
    monkeypatch.setenv("PDF_PATCH_LANG", "en")


@pytest.fixture(autouse=True)
def _no_font_downloads(monkeypatch, tmp_path_factory):
    """Tests never fetch catalog fonts or write to the user's font cache."""
    from pdf_patch import font_catalog

    def offline(face):
        raise OSError("font downloads are disabled in tests")

    monkeypatch.setenv("PDF_PATCH_FONT_CACHE", str(tmp_path_factory.mktemp("font-cache")))
    monkeypatch.setattr(font_catalog, "download", offline)
    font_catalog.installed_faces.cache_clear()
    font_catalog._file_faces.cache_clear()
