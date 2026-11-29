"""Tests for optional offline OCR (ocr.py), CLI --ocr / ocr-models, and UI Session(ocr=...)."""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import sys
import urllib.request
import warnings
from pathlib import Path

import pymupdf
import pytest

from pdf_patch import cli, ocr, ui
from pdf_patch.geometry import page_box

ROOT = Path(__file__).resolve().parents[1]
SCANNED_KR01 = ROOT / "corpus" / "scanned-forms" / "kr-form-01-jpeg300.pdf"


def _make_blank_pdf(path: Path) -> Path:
    with pymupdf.open() as doc:
        doc.new_page(width=200, height=200)
        doc.save(path)
    return path


def _make_rotated_copy(src: Path, dst: Path, rotation: int, *, crop_offset: tuple[float, float] = (0.0, 0.0)) -> Path:
    """Create a PDF whose page has `/Rotate = rotation` while displaying identically upright."""
    with pymupdf.open(src) as orig, pymupdf.open() as doc:
        ow, oh = orig[0].rect.width, orig[0].rect.height
        w, h = (oh, ow) if rotation % 180 else (ow, oh)
        ox, oy = crop_offset
        p = doc.new_page(width=w + ox + 20, height=h + oy + 20)
        if ox or oy:
            p.set_cropbox((ox, oy, ox + w, oy + h))
        else:
            p.set_cropbox((0, 0, w, h))
        # show_pdf_page(..., rotate=rotation) places the upright page rotated so that
        # setting /Rotate = rotation brings it back upright in displayed orientation.
        p.show_pdf_page(p.rect, orig, 0, rotate=rotation)
        p.set_rotation(rotation)
        doc.save(dst)
    return dst


# ------------------------------------------------------------------ unit: word splitting
def test_split_line_words_brackets_spaces_and_gaps():
    quad = [[0, 10], [200, 10], [200, 30], [0, 30]]
    # Proportional fallback (no char_items)
    toks = [t[4] for t in ocr._split_line_words(quad, "[]동의  []미동의")]
    assert toks == ["[", "]동의", "[", "]미동의"]
    # Non-empty brackets must stay attached to their word
    toks2 = [t[4] for t in ocr._split_line_words(quad, "[별지 제8호 서식]")]
    assert toks2 == ["[별지", "제8호", "서식]"]

    # Char-box mode: wide horizontal gap splits even without a space character
    def citem(ch: str, x0: float, x1: float):
        return (ch, 0.99, [[x0, 10], [x1, 10], [x1, 30], [x0, 30]])

    char_items = [citem("년", 10, 26), citem("월", 80, 96), citem("일", 150, 166)]
    split = ocr._split_line_words(quad, "년월일", char_items)
    assert [w[4] for w in split] == ["년", "월", "일"]
    assert split[0][0] == pytest.approx(10) and split[1][0] == pytest.approx(80)


# ------------------------------------------------------------------ graceful degradation
def test_missing_rapidocr_returns_empty_and_warns_once(tmp_path, monkeypatch):
    pdf_path = _make_blank_pdf(tmp_path / "blank.pdf")
    ocr.clear_cache(reset_warnings=True)
    monkeypatch.setitem(sys.modules, "rapidocr", None)

    assert ocr.available() is False
    with pymupdf.open(pdf_path) as doc:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            first = ocr.page_words(doc[0])
            second = ocr.page_words(doc[0])
    assert first == []
    assert second == []
    assert len(caught) == 1
    assert "pdf-patch[ocr]" in str(caught[0].message)


def test_missing_models_never_downloads_and_warns_once(tmp_path, monkeypatch):
    if not ocr._import_backends()[0]:
        pytest.skip("rapidocr/onnxruntime not installed")
    pdf_path = _make_blank_pdf(tmp_path / "blank.pdf")
    empty_models = tmp_path / "empty-models"
    empty_models.mkdir()
    ocr.clear_cache(reset_warnings=True)
    monkeypatch.setenv("PDF_PATCH_OCR_MODELS", str(empty_models))

    def forbid_network(*args, **kwargs):
        raise AssertionError("OCR must never perform network access automatically")

    monkeypatch.setattr(urllib.request, "urlopen", forbid_network)
    from rapidocr.utils.download_file import DownloadFile

    monkeypatch.setattr(DownloadFile, "run", classmethod(lambda cls, *a, **kw: forbid_network()))

    assert ocr.available() is False
    with pymupdf.open(pdf_path) as doc:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            first = ocr.page_words(doc[0])
            second = ocr.page_words(doc[0])
    assert first == []
    assert second == []
    assert len(caught) == 1
    assert "ocr-models --fetch" in str(caught[0].message)


# ------------------------------------------------------------------ real OCR + rotation
def test_ocr_scanned_kr_form_01_labels_boxes_and_cache():
    if not SCANNED_KR01.is_file():
        pytest.skip("corpus/scanned-forms/kr-form-01-jpeg300.pdf not present")
    if not ocr.available():
        pytest.skip("OCR extra or local models not available")

    ocr.clear_cache()
    with pymupdf.open(SCANNED_KR01) as doc:
        page = doc[0]
        words = ocr.page_words(page)
        pbox = page_box(page)

    assert len(words) >= 40
    for w in words:
        assert len(w) == 8
        x0, y0, x1, y1, text, bno, lno, wno = w
        assert isinstance(text, str) and text.strip()
        assert all(isinstance(v, int) for v in (bno, lno, wno))
        assert -1e-3 <= x0 < x1 <= pbox.width + 1e-3
        assert -1e-3 <= y0 < y1 <= pbox.height + 1e-3

    joined = "".join(w[4] for w in words)
    for expected in ("주민등록번호", "성명", "주소", "전화번호", "예금주명", "사업자등록번호"):
        assert expected in joined, f"missing label {expected!r} in OCR output"

    # Second call on the same file/page/dpi must serve from cache without re-running engine.
    with pymupdf.open(SCANNED_KR01) as doc:
        orig_engine = ocr._ENGINE
        called = False

        def spy_engine(*args, **kwargs):
            nonlocal called
            called = True
            return orig_engine(*args, **kwargs)

        ocr._ENGINE = spy_engine
        try:
            cached_words = ocr.page_words(doc[0])
        finally:
            ocr._ENGINE = orig_engine
    assert not called
    assert cached_words == words


@pytest.mark.parametrize("rotation", [90, 180, 270])
def test_ocr_rotated_page_mapping_roundtrip(tmp_path, rotation):
    if not SCANNED_KR01.is_file():
        pytest.skip("corpus/scanned-forms/kr-form-01-jpeg300.pdf not present")
    if not ocr.available():
        pytest.skip("OCR extra or local models not available")

    rot_pdf = _make_rotated_copy(SCANNED_KR01, tmp_path / f"rot{rotation}.pdf", rotation, crop_offset=(12.0, 18.0))
    with pymupdf.open(SCANNED_KR01) as doc0, pymupdf.open(rot_pdf) as doc_r:
        w0 = ocr.page_words(doc0[0])
        pr = doc_r[0]
        wr = ocr.page_words(pr)
        pbox_r = page_box(pr)
        rot_val = pr.rotation
        rot_mat = pr.rotation_matrix

    assert rot_val == rotation
    assert len(wr) >= 40
    # Every box on the rotated page lies inside its UNROTATED page box.
    for x0, y0, x1, y1, *_ in wr:
        assert -1e-3 <= x0 < x1 <= pbox_r.width + 1e-3
        assert -1e-3 <= y0 < y1 <= pbox_r.height + 1e-3

    # Mapping a recognized word on the rotated page via rotation_matrix round-trips to the upright coords.
    hit0 = next(w for w in w0 if "주민등록번호" in w[4])
    hitr = next(w for w in wr if "주민등록번호" in w[4])
    disp_r = pymupdf.Rect(hitr[:4]) * rot_mat
    orig_r = pymupdf.Rect(hit0[:4])
    assert abs(disp_r.x0 - orig_r.x0) < 3.0
    assert abs(disp_r.y0 - orig_r.y0) < 3.0
    assert abs(disp_r.x1 - orig_r.x1) < 3.0
    assert abs(disp_r.y1 - orig_r.y1) < 3.0


def test_ocr_rotated_synthetic_form_roundtrip(forms_dir):
    """Self-contained /Rotate 90 OCR round-trip test that runs even without corpus/scanned-forms."""
    if not ocr.available():
        pytest.skip("OCR extra or local models not available")

    with pymupdf.open(forms_dir / "form02-scan-jpeg300.pdf") as doc0, pymupdf.open(
        forms_dir / "form02-rot90-scan-jpeg300.pdf"
    ) as doc90:
        w0 = ocr.page_words(doc0[0])
        p90 = doc90[0]
        w90 = ocr.page_words(p90)
        pbox90 = page_box(p90)
        rot90 = p90.rotation
        rot_mat = p90.rotation_matrix

    assert rot90 == 90
    for x0, y0, x1, y1, *_ in w90:
        assert -1e-3 <= x0 < x1 <= pbox90.width + 1e-3
        assert -1e-3 <= y0 < y1 <= pbox90.height + 1e-3
    hit0 = next(w for w in w0 if "생년월일" in w[4])
    hit90 = next(w for w in w90 if "생년월일" in w[4])
    disp = pymupdf.Rect(hit90[:4]) * rot_mat
    orig = pymupdf.Rect(hit0[:4])
    assert abs(disp.x0 - orig.x0) < 3.0 and abs(disp.y0 - orig.y0) < 3.0
    assert abs(disp.x1 - orig.x1) < 3.0 and abs(disp.y1 - orig.y1) < 3.0


# ------------------------------------------------------------------ CLI + UI + ocr-models
def test_cli_ocr_models_status_and_offline_fetch_verification(tmp_path, monkeypatch, capsys):
    if not ocr._import_backends()[0]:
        pytest.skip("rapidocr/onnxruntime not installed")

    # 1. Status output on current environment
    rc = cli.main(["ocr-models", "--json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["installed"] is True
    assert len(data["models"]) == 2

    # 2. Offline fetch test with fake specs + mocked urlopen verifying size & SHA-256
    payload = b"fake-onnx-model-bytes-for-checksum-test"
    good_sha = hashlib.sha256(payload).hexdigest()
    spec = ocr.ModelSpec(
        role="rec",
        name="dummy.onnx",
        path=tmp_path / "dummy.onnx",
        url="https://example.invalid/dummy.onnx",
        sha256=good_sha,
    )
    monkeypatch.setattr(ocr, "model_specs", lambda model_dir=None: [spec])

    class FakeResp:
        def __init__(self, body: bytes, content_length: str | None = None):
            self._buf = io.BytesIO(body)
            self.headers = {"Content-Length": content_length} if content_length is not None else {}

        def read(self, n: int = -1) -> bytes:
            return self._buf.read(n)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    # Bad checksum -> fails and leaves no corrupt file or .part file
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=120: FakeResp(b"corrupted", str(len(b"corrupted"))))
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        ocr.fetch_models(tmp_path, stream=io.StringIO())
    assert not spec.path.exists()
    assert not spec.path.with_suffix(".onnx.part").exists()

    # Bad Content-Length -> fails and cleans up
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=120: FakeResp(payload, "999999"))
    with pytest.raises(RuntimeError, match="size mismatch"):
        ocr.fetch_models(tmp_path, stream=io.StringIO())
    assert not spec.path.exists()

    # Good bytes + checksum -> downloads, verifies, and prints URL
    buf = io.StringIO()
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=120: FakeResp(payload, str(len(payload))))
    res = ocr.fetch_models(tmp_path, stream=buf)
    assert len(res) == 1 and res[0]["downloaded"] is True and res[0]["size"] == len(payload)
    assert spec.url in buf.getvalue()
    assert spec.path.read_bytes() == payload

    # Second fetch skips already-verified file without hitting urlopen
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should skip")))
    res2 = ocr.fetch_models(tmp_path, stream=io.StringIO())
    assert res2[0]["downloaded"] is False


def test_ui_session_and_cli_ocr_flags(forms_dir, tmp_path, monkeypatch):
    if not ocr.available():
        pytest.skip("OCR extra or local models not available")

    src = forms_dir / "form02-scan-jpeg300.pdf"  # scanned form with NO text layer
    dst = tmp_path / "filled.pdf"
    json_out = tmp_path / "fields.json"

    # CLI fields --ocr detects Korean labels on a textless scan
    assert cli.main(["fields", str(src), "--ocr", "-o", str(json_out)]) == 0
    detected = json.loads(json_out.read_text(encoding="utf-8"))
    assert any(f["label"] == "성명" for f in detected)

    # CLI fill --ocr can fill by Korean label on a textless scan
    assert cli.main(["fill", str(src), "-o", str(dst), "--ocr", "--set", "성명=홍길동"]) == 0
    assert dst.read_bytes().startswith(src.read_bytes())
    with pymupdf.open(dst) as doc:
        assert doc[0].search_for("홍길동")

    # ui.Session(..., ocr=True) passes ocr=True and populates labels
    session = ui.Session(str(src), str(tmp_path / "ui.pdf"), ocr=True)
    try:
        assert session.info()["ocr"] is True
        assert any(f.label == "성명" for f in session.fields)
    finally:
        shutil.rmtree(session.tmpdir, ignore_errors=True)

    # Fallback when detect_fields lacks `ocr` parameter
    calls = []

    def legacy_detect(doc, pno):
        calls.append(pno)
        return []

    monkeypatch.setattr(ui, "detect_fields", legacy_detect)
    legacy_session = ui.Session(str(src), str(tmp_path / "legacy.pdf"), ocr=True)
    try:
        assert calls == [0]
    finally:
        shutil.rmtree(legacy_session.tmpdir, ignore_errors=True)
