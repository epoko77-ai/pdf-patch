import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))


@pytest.fixture(scope="session")
def forms_dir(tmp_path_factory):
    """Synthetic blank forms with ground truth (native, JPEG scan, 1-bit scan, OCR scan)."""
    import make_forms

    d = tmp_path_factory.mktemp("forms")
    sys.argv = ["make_forms", str(d)]
    make_forms.main()
    return d


@pytest.fixture(scope="session")
def scans_dir(tmp_path_factory):
    """A subset of synthetic scans covering the main encodings."""
    import make_synthetic

    d = tmp_path_factory.mktemp("synthetic")
    for i, vid in enumerate(["syn01-jpeg-gray-ocr", "syn04-ccitt-ocr", "syn05-mask-noocr", "syn07-rotate90-noocr",
                             "syn08-rotmatrix-ocr", "syn11-native", "syn14-mrc"]):
        make_synthetic.build(vid, make_synthetic.VARIANTS[vid], str(d), seed=1000 + i)
    return d
