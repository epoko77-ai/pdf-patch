"""Regression tests for geometry, routing, the write path, field detection and filling."""

import json
import shutil
import threading
import urllib.request
from pathlib import Path

import numpy as np
import pymupdf
import pytest

from pdf_patch import inspector, overlay, provenance
from pdf_patch.fields import detect_fields, fix_mojibake
from pdf_patch.fill import fill
from pdf_patch.geometry import page_matrix_to_cm, placements


def render(path, z=1.5):
    with pymupdf.open(path) as doc:
        p = doc[0]
        if p.rotation:
            p.set_rotation(0)
        pix = p.get_pixmap(matrix=pymupdf.Matrix(z, z), colorspace=pymupdf.csGRAY)
        return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width).astype(int)


# ---------------------------------------------------------------- geometry
def test_cm_matches_pymupdf_insert_image():
    with pymupdf.open() as doc:
        page = doc.new_page(width=400, height=300)
        x = page.insert_image(pymupdf.Rect(50, 50, 350, 200), pixmap=pymupdf.Pixmap(pymupdf.csGRAY, pymupdf.IRect(0, 0, 60, 30), False))
        stream = doc.xref_stream(page.get_contents()[-1]).decode()
        pl = [p for p in placements(page) if p.xref == x][0]
        cm = page_matrix_to_cm(page, pl.matrix)
        want = [float(v) for v in stream.split("cm")[0].split()[-6:]]
        assert np.allclose([cm.a, cm.b, cm.c, cm.d, cm.e, cm.f], want, atol=1e-3)


def test_pixel_rect_roundtrip(scans_dir):
    with pymupdf.open(scans_dir / "syn08-rotmatrix-ocr.pdf") as doc:
        pl = placements(doc[0])[0]
    pr = pl.pixel_rect_for(pymupdf.Rect(100, 100, 160, 120), grid=16)
    assert pr.x0 % 16 == 0 and pr.y0 % 16 == 0
    r = pl.page_rect_of(pr)
    assert r.contains(pymupdf.Rect(100, 100, 160, 120))


def test_fix_mojibake():
    assert fix_mojibake("ÈÞ¸Õ¸íÁ¶") == "휴먼명조"
    assert fix_mojibake("Dotum") == "Dotum"


# ---------------------------------------------------------------- routing
@pytest.mark.parametrize("name,kind", [("syn01-jpeg-gray-ocr", "scan+ocr"), ("syn05-mask-noocr", "scan"),
                                       ("syn11-native", "native"), ("syn14-mrc", "mrc+ocr")])
def test_page_kind(scans_dir, name, kind):
    assert inspector.survey(str(scans_dir / f"{name}.pdf"))["page_list"][0]["kind"] == kind


def test_region_routes(scans_dir):
    with pymupdf.open(scans_dir / "syn01-jpeg-gray-ocr.pdf") as doc:
        words = doc[0].get_text("words")
        assert inspector.classify_region(doc, doc[0], pymupdf.Rect(words[3][:4])).route == inspector.SCAN_WITH_TEXT_LAYER
    with pymupdf.open(scans_dir / "syn11-native.pdf") as nat:
        w = nat[0].get_text("words")[3]
        assert inspector.classify_region(nat, nat[0], pymupdf.Rect(w[:4])).route == inspector.NATIVE_TEXT


# ---------------------------------------------------------------- write path
@pytest.mark.parametrize("name,limit", [("syn01-jpeg-gray-ocr", 2), ("syn04-ccitt-ocr", 0), ("syn05-mask-noocr", 0),
                                        ("syn07-rotate90-noocr", 2), ("syn08-rotmatrix-ocr", 2)])
def test_identity_reencode_is_invisible(scans_dir, tmp_path, name, limit):
    src = str(scans_dir / f"{name}.pdf")
    dst = str(tmp_path / "out.pdf")
    with overlay.open_copy(src, dst) as doc:
        x = placements(doc[0])[-1].xref
        overlay.reencode_in_place(doc, x, overlay.decode_pixels(doc, x))
        provenance.write_log(doc, [provenance.log_entry(page=1, rect=(0, 0, 1, 1), mode="test")])
        overlay.save_incremental(doc)
    assert Path(dst).read_bytes().startswith(Path(src).read_bytes())
    assert np.abs(render(src) - render(dst)).max() <= limit
    with pymupdf.open(dst) as doc:
        assert "pdfpatch:Log" in doc.get_xml_metadata()


def test_hidden_text_swap(scans_dir, tmp_path):
    src = str(scans_dir / "syn01-jpeg-gray-ocr.pdf")
    dst = str(tmp_path / "t.pdf")
    with overlay.open_copy(src, dst) as doc:
        page = doc[0]
        before = page.get_text("words")
        target = [w for w in before if any(c.isdigit() for c in w[4])][0]
        overlay.swap_hidden_text(page, pymupdf.Rect(target[:4]), "PATCH7Q")
        after = page.get_text("words")
        assert page.search_for("PATCH7Q")
        assert len(after) == len(before)
        overlay.save_incremental(doc)
    assert np.abs(render(src) - render(dst)).max() == 0


# ---------------------------------------------------------------- fields + fill
def overlap(a, b):
    i = pymupdf.Rect(a) & pymupdf.Rect(b)
    return 0 if i.is_empty else abs(i) / min(abs(pymupdf.Rect(a)), abs(pymupdf.Rect(b)))


@pytest.mark.parametrize("name", ["form01-native", "form02-scan-jpeg300", "form03-scan-ccitt200", "form04-scan-jpeg300-ocr"])
def test_field_detection_matches_truth(forms_dir, name):
    truth = json.loads((forms_dir / f"{name}.fields.json").read_text(encoding="utf-8"))
    with pymupdf.open(forms_dir / f"{name}.pdf") as doc:
        det = detect_fields(doc, 0)
    assert len(det) == len(truth)
    for t in truth:
        assert any(d.kind == t["kind"] and overlap(d.rect, t["rect"]) >= 0.6 for d in det), t


VALUES = {"성명": "홍길동", "생년월일": "2001. 3. 14.", "신청금액": "2,500,000", "신규": "v", "월": "11", "일": "28"}


def test_fill_native(forms_dir, tmp_path):
    src, dst = str(forms_dir / "form01-native.pdf"), str(tmp_path / "f.pdf")
    rep = fill(src, dst, VALUES)
    assert {r["mode"] for r in rep} <= {"vector", "vector-check"}
    with pymupdf.open(dst) as doc:
        assert doc[0].search_for("홍길동") and doc[0].search_for("2,500,000")
    assert Path(dst).read_bytes().startswith(Path(src).read_bytes())


def test_fill_scanned_ocr(forms_dir, tmp_path):
    src, dst = str(forms_dir / "form04-scan-jpeg300-ocr.pdf"), str(tmp_path / "f.pdf")
    rep = fill(src, dst, VALUES)
    assert {r["mode"] for r in rep} == {"raster"}
    with pymupdf.open(dst) as doc:
        assert doc[0].search_for("홍길동")  # invisible copy keeps the value searchable
    data, orig = Path(dst).read_bytes(), Path(src).read_bytes()
    assert data.startswith(orig) and len(data) - len(orig) < 1_000_000
    diff = np.abs(render(src) - render(dst))
    ys, xs = np.nonzero(diff > 30)
    assert len(ys) > 50  # something was written ...
    with pymupdf.open(src) as doc:
        name_rect = [f for f in detect_fields(doc, 0) if f.label == "성명"][0].rect
    assert (ys / 1.5).min() >= min(name_rect[1], 200) - 40  # ... and only inside the form area


# ---------------------------------------------------------------- local UI security
def test_ui_requires_token_and_host(forms_dir, tmp_path, request):
    from http.server import ThreadingHTTPServer

    from pdf_patch import ui

    session = ui.Session(str(forms_dir / "form01-native.pdf"), str(tmp_path / "o.pdf"))
    request.addfinalizer(lambda: shutil.rmtree(session.tmpdir))
    try:
        server = ThreadingHTTPServer(("127.0.0.1", 0), lambda *a: None)
    except PermissionError:
        from test_ui_upload import PORT, _dispatch

        handler = ui.make_handler(session, "tok", PORT)
        for headers, expected in [({}, 403), ({"X-Token": "tok", "Host": "evil.example"}, 403),
                                  ({"X-Token": "tok"}, 200)]:
            assert _dispatch(handler, "GET", "/api/info", headers=headers)[0] == expected
        return
    with server as httpd:
        port = httpd.server_address[1]
        httpd.RequestHandlerClass = ui.make_handler(session, "tok", port)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{port}"

        def status(path, headers=None):
            try:
                with urllib.request.urlopen(urllib.request.Request(base + path, headers=headers or {})) as response:
                    return response.status
            except urllib.error.HTTPError as e:
                with e:
                    return e.code

        try:
            assert status("/api/info") == 403
            assert status("/api/info", {"X-Token": "tok", "Host": "evil.example"}) == 403
            assert status("/api/info", {"X-Token": "tok"}) == 200
        finally:
            httpd.shutdown()
            thread.join()


def test_type3_text_is_visible_not_ocr():
    """Hancom PDFs draw some glyphs with Type3 fonts; MuPDF reports them as type 3 (ignore-text)."""
    import os

    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "corpus", "raw", "kr-form-01", "kr-form-01.pdf")
    if not os.path.exists(path):
        pytest.skip("real corpus not present")
    with pymupdf.open(path) as doc:
        spans = inspector.text_spans(doc[0])
    t3 = [s for s in spans if s.font in ("T1", "T4")]
    assert t3 and all(s.visibility == "visible" for s in t3)


def test_fill_erase_replaces_entry_on_scan(forms_dir, tmp_path):
    src = str(forms_dir / "form04-scan-jpeg300-ocr.pdf")
    first, second = str(tmp_path / "a.pdf"), str(tmp_path / "b.pdf")
    fill(src, first, {"성명": "홍길동"})
    with pymupdf.open(src) as doc:
        det = detect_fields(doc, 0)
    fid = [f for f in det if f.label == "성명"][0].id
    fill(first, second, {fid: "김철수"}, fields=det, erase={fid})
    with pymupdf.open(second) as doc:
        assert doc[0].search_for("김철수") and not doc[0].search_for("홍길동")


def test_cropped_scan_routes_as_scanned(forms_dir):
    from pdf_patch.fill import is_scanned

    with pymupdf.open(forms_dir / "form02-scan-jpeg300.pdf") as doc:
        p = doc[0]
        p.set_mediabox(pymupdf.Rect(0, 0, p.mediabox.width + 200, p.mediabox.height + 200))
        p.set_cropbox(pymupdf.Rect(p.get_image_info()[0]["bbox"]))  # crop box == image, media box larger
        assert is_scanned(p)


def test_refill_after_reopen_uses_logged_field(forms_dir, tmp_path):
    """CLI path: re-open a PDF pdf-patch filled, erase + replace by field id without passing fields."""
    src = str(forms_dir / "form02-scan-jpeg300.pdf")
    first, second = str(tmp_path / "a.pdf"), str(tmp_path / "b.pdf")
    fid = detect_fields(pymupdf.open(src), 0)[0].id
    fill(src, first, {fid: "홍길동"})
    fill(first, second, {fid: "김철수"}, erase={fid})
    page = pymupdf.open(second)[0]
    hits = page.search_for("김철수")
    assert hits and not page.search_for("홍길동")
    assert hits[0].x0 < 160  # written where the old entry was, not beside it


# ---------------------------------------------------------------- Bug B: stencil seal & small images
def test_stencil_seal_and_small_image_do_not_flip_native_page_to_scan(scans_dir, tmp_path):
    """A pre-existing one-ink stencil seal (ImageMask) or small image (< 30% page coverage)
    on a native page must not cause inspector.classify_region to route the region as a scan."""
    from pdf_patch import clone_edit, stamp
    from pdf_patch.assets import samples

    assets = Path(samples.__file__).parent
    mandate = assets / samples.SAMPLES["native"]
    stamped = tmp_path / "mandate_stamped.pdf"
    art, _ = stamp.extract_stamp(assets / samples.SEAL)
    rep = stamp.place_stamp(mandate, stamped, art)
    assert rep["mode"] == "image"
    stamp_rect = pymupdf.Rect(rep["rect"])

    with pymupdf.open(stamped) as doc:
        info = inspector.classify_region(doc, doc[0], stamp_rect)
        assert info.route not in (inspector.SCAN_IMAGE_ONLY, inspector.SCAN_WITH_TEXT_LAYER)
        assert info.top_image is not None and info.top_image.imagemask is True
        assert info.top_image.page_coverage < 0.30
    assert inspector.survey(str(stamped))["page_list"][0]["kind"] == "native"

    # Re-stamping the already-stamped native sample stays on the native stencil path, not raster.
    stamped_again = tmp_path / "mandate_stamped_again.pdf"
    rep2 = stamp.place_stamp(stamped, stamped_again, art, rect=stamp_rect)
    assert rep2["mode"] == "image"

    # Printed-text scan editing must reject the stamped region as non-scanned.
    with pytest.raises(ValueError, match="not a scanned image"):
        clone_edit.edit_printed(str(stamped), str(tmp_path / "bad_edit.pdf"), 1, stamp_rect, "수정", ocr=False)

    # A small opaque non-mask image (< 30% of the page) on a native page must not route as a scan.
    logo_pdf = tmp_path / "native_logo.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=400, height=500)
        page.insert_text((40, 60), "Born-digital form heading", fontsize=14)
        logo = overlay.make_image_xobject(doc, np.full((80, 120, 3), 200, np.uint8), colorspace="/DeviceRGB")
        logo_rect = pymupdf.Rect(40, 120, 160, 200)  # 120*80 / (400*500) = 4.8% < 30%
        page.insert_image(logo_rect, xref=logo)
        doc.save(logo_pdf)
    with pymupdf.open(logo_pdf) as doc:
        info_logo = inspector.classify_region(doc, doc[0], logo_rect)
        assert info_logo.route == inspector.EMPTY
        assert info_logo.top_image is not None and info_logo.top_image.page_coverage < 0.30

    # Full-page stencil scan (>= 30% / 100%) and full-page multi-strip scan MUST still route as scans.
    with pymupdf.open(scans_dir / "syn05-mask-noocr.pdf") as doc:
        info_full_mask = inspector.classify_region(doc, doc[0], pymupdf.Rect(100, 100, 200, 140))
        assert info_full_mask.route == inspector.SCAN_IMAGE_ONLY

    strip_pdf = tmp_path / "four_strips.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=200, height=400)
        for i in range(4):
            y0, y1 = i * 100, (i + 1) * 100  # 25% each, 100% union
            strip_xref = overlay.make_image_xobject(doc, np.full((100, 200, 1), 240, np.uint8), colorspace="/DeviceGray")
            page.insert_image(pymupdf.Rect(0, y0, 200, y1), xref=strip_xref)
        doc.save(strip_pdf)
    with pymupdf.open(strip_pdf) as doc:
        info_strip = inspector.classify_region(doc, doc[0], pymupdf.Rect(20, 20, 180, 80))
        assert info_strip.route == inspector.SCAN_IMAGE_ONLY

