"""Regression cases for the browser edit transaction, generated in memory."""
from __future__ import annotations

import asyncio
import importlib.util
import io
import json
import sys
import types
from pathlib import Path

import numpy as np
import pymupdf as pdf
import pytest
from PIL import Image

from pdf_patch import fonts, native_edit, overlay


@pytest.fixture
def editor(monkeypatch):
    """Use the real browser handler with just the Pyodide transport types adapted."""
    root = Path(__file__).resolve().parents[1] / "web"
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.setitem(sys.modules, "js", types.SimpleNamespace(Object=types.SimpleNamespace(fromEntries=dict)))
    monkeypatch.setitem(sys.modules, "pyodide.ffi", types.SimpleNamespace(to_js=lambda value, **kw: value))
    monkeypatch.setitem(sys.modules, "ocr_bridge", types.SimpleNamespace(recognize=None))
    spec = importlib.util.spec_from_file_location("sweep_editor", root / "editor.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def request(route, body=None, lang="en"):
        binary = isinstance(body, bytes)
        data = body if binary else json.dumps(body).encode()
        headers = {"Content-Type": "application/pdf" if binary else "application/json", "Accept-Language": lang}
        response = asyncio.run(module.request("GET" if body is None else "POST", "/api/" + route,
                               json.dumps(headers), types.SimpleNamespace(to_py=lambda: data)))
        value = response["body"]
        return response["status"], json.loads(value) if response["headers"]["Content-Type"].startswith("application/json") else value

    yield module, request
    module.session.close()


def paragraph():
    with pdf.open() as doc:
        pg = doc.new_page(width=230, height=130)
        pg.insert_text((18, 55), "Word nearby", fontsize=14)
        return doc.tobytes()


def test_browser_jpx_edits_keep_decoder_rounding_local(editor, monkeypatch):
    _, request = editor
    with pdf.open() as text, pdf.open() as scan:
        page = text.new_page(width=240, height=160)
        page.insert_text((20, 45), "Original", fontsize=16)
        word = list(page.search_for("Original")[0])
        pix = page.get_pixmap(matrix=pdf.Matrix(2, 2))
        buf = io.BytesIO()
        Image.frombytes("RGB", (pix.width, pix.height), pix.samples).save(
            buf, "JPEG2000", irreversible=True, quality_layers=[12])
        pg = scan.new_page(width=240, height=160)
        xref = pg.insert_image(pg.rect, stream=buf.getvalue())
        pg.draw_line((0, 42), (240, 42), color=(1, 0, 0))
        other = scan.new_page(width=240, height=160)
        other.insert_image(other.rect, xref=xref)
        source = scan.tobytes()

    decode = overlay.decode_pixels
    def worker_decode(doc, xref):
        data = decode(doc, xref)
        if doc.xref_get_key(xref, "Filter")[1] == "/JPXDecode":
            # Two conforming lossy JPX decoders round an exterior sample
            # differently. The renderer checking the download uses its own decode.
            data[270, 68:157, 0] ^= 1
        return data
    monkeypatch.setattr(overlay, "decode_pixels", worker_decode)
    monkeypatch.setattr(overlay, "_has_openjpeg", lambda: False)  # Pyodide writes Flate.

    blank = [95, 85, 225, 113]
    for route, body, area in (
        ("edit-text", {"rect": word, "scope": "word", "value": "Edited"}, word),
        ("blank", {"x": 95, "y": 99, "rect": blank, "value": "Again"}, blank),
    ):
        assert request("upload", source)[0] == 200
        assert request(route, {"page": 1, **body})[0] == 200
        status, output = request("download")
        assert status == 200 and output.startswith(source)
        with pdf.open(stream=source) as original, pdf.open(stream=output) as saved:
            assert saved.version_count == original.version_count + 1
            assert saved[0].search_for(body["value"])
            assert saved[1].get_pixmap().samples == original[1].get_pixmap().samples
            rect = (pdf.Rect(area) * pdf.Matrix(2, 2)).irect
            def rgb(page):
                pix = page.get_pixmap(matrix=pdf.Matrix(2, 2))
                return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
            original[0].get_image_info(xrefs=True)  # Inspect the source before comparing the download.
            before, after = rgb(original[0]), rgb(saved[0])
            changed = (before != after).any(axis=2)
            assert changed[rect.y0:rect.y1, rect.x0:rect.x1].any()
            changed[rect.y0:rect.y1, rect.x0:rect.x1] = False
            assert not changed.any()
            assert np.array_equal(before[84], after[84])  # The overprinted red rule.
        source = output  # Edit a different region after reopening the first download.


@pytest.mark.parametrize("rotation", [0, 90])
def test_split_visual_lines_replaced_as_one_paragraph(editor, rotation):
    module, request = editor
    progress = []
    module.session.analysis_progress = lambda done, total: progress.append((done, total))
    with pdf.open() as doc:
        pg = doc.new_page(width=420, height=200)
        pg.insert_text((22, 70), "First line wraps in the source PDF")
        pg.insert_text((265, 70), "Neighbor heading", fontname="hebo")
        pg.insert_text((18, 87), "second visual line ends here.")
        pg.insert_text((265, 87), "Neighbor value")
        pg.draw_line((16, 92), (210, 92))
        pg.insert_text((18, 104), "Keep this ruled row")
        pg.insert_text((18, 135), "Contact details")
        pg.set_rotation(rotation)
        assert pg.get_text("words")[0][5] != next(w[5] for w in pg.get_text("words") if w[4] == "second")
        source = doc.tobytes()
    assert request("upload", source)[0] == 200
    assert progress == [(0, 1), (1, 1)]
    _, result = request("blocks", {"page": 1})
    block, = [b for b in result["blocks"] if "second" in b["text"]]
    assert block["text"] == "First line wraps in the source PDF second visual line ends here."
    assert request("edit-text", {"page": 1, "scope": "paragraph", "rect": block["rect"],
                                 "value": "Replacement paragraph."})[0] == 200
    _, output = request("download")
    assert output.startswith(source)
    with pdf.open(stream=output) as after:
        assert after.version_count == 2
        text = after[0].get_text()
        assert "Replacement paragraph." in text and "second" not in text and "wraps" not in text
        assert all(v in text for v in ["Neighbor heading", "Neighbor value", "Keep this ruled row", "Contact details"])


@pytest.mark.parametrize("rotation", [0, 90, 270])
def test_shared_nested_form_instantiated_at_click(tmp_path, rotation):
    src, dst = tmp_path / "shared.pdf", tmp_path / "edited.pdf"
    with pdf.open(stream=paragraph()) as part, pdf.open() as doc:
        for _ in range(2):
            pg = doc.new_page(width=480, height=160)
            for x in (0, 235):
                pg.show_pdf_page(pdf.Rect(x, 0, x+230, 130), part)
            pg.set_cropbox(pdf.Rect(2, 3, 478, 158))
            pg.set_rotation(rotation)
        doc.save(src)
    with pdf.open(src) as doc:
        rect = doc[0].search_for("Word")[0]
        sibling = doc[1].get_pixmap().samples
        other = doc[0].search_for("Word")[1]
    report = native_edit.edit_text(str(src), str(dst), 1, rect, "Ward")
    assert report["strategy"] == "reuse"
    assert dst.read_bytes().startswith(src.read_bytes())
    with pdf.open(dst) as doc:
        assert doc[0].rotation == rotation
        assert doc[0].search_for("Ward")[0].intersects(rect)
        assert doc[0].search_for("Word") == [other]
        assert doc[1].get_pixmap().samples == sibling


def wrapped_document(style, render_mode=0):
    """Synthetic export structures. No office application or sample PDF is needed."""
    with pdf.open() as part:
        pg = part.new_page(width=260, height=120)
        name = "cour" if style == "libreoffice" else "helv"
        text = "신청서 작성 이름 주소 연락처" if style == "hancom" else "Word nearby Alpha Beta Gamma"
        if style == "hancom":
            name = "F1"
            face = Path(native_edit.__file__).parent / "assets/fonts/NanumGothic-Regular.ttf"
            pg.insert_font(fontname=name, fontbuffer=fonts.subset_font(str(face), text).buffer)
        pg.insert_text((12, 52), text, fontname=name, fontsize=14, color=(0, .25, .5),
                       render_mode=render_mode)
        source = part.tobytes()
    with pdf.open(stream=source) as part, pdf.open() as doc:
        pg = doc.new_page(width=360, height=200)
        pg.show_pdf_page(pdf.Rect(15, 8, 340, 158), part)
        if style == "chrome":
            pg.set_cropbox(pdf.Rect(5, 5, 350, 190))
        if style == "libreoffice":
            pg.set_rotation(180)
        if style == "word":
            # Word-like grouped drawing inside another transformed Form.
            with pdf.open() as group:
                group.new_page(width=400, height=230).show_pdf_page(pdf.Rect(12, 9, 390, 219), doc)
                return group.tobytes()
        return doc.tobytes()


@pytest.mark.parametrize("style", ["word", "chrome", "libreoffice", "hancom"])
def test_wrapped_export_uses_scoped_font_and_preserves_link(editor, style):
    _, call = editor
    with pdf.open(stream=wrapped_document(style)) as doc:
        pg = doc[0]
        old, new = ("신청서", "서청신") if style == "hancom" else ("Word", "Ward")
        rect = pg.search_for(old)[0]
        pg.insert_link({"kind": pdf.LINK_URI, "from": rect, "uri": "https://example.org/"})
        source = doc.tobytes()
    assert call("upload", source)[0] == 200
    word = next(w for w in call("words", {"page": 1})[1]["words"] if w["text"] == old)
    status, body = call("edit-text", {"page": 1, "rect": word["rect"], "value": new})
    assert status == 200, body
    data = call("download")[1]
    assert data.startswith(source)
    with pdf.open(stream=data) as edited, pdf.open(stream=source) as original:
        pg = edited[0]
        assert len(pg.search_for(new)) == 1 and not pg.search_for(old)
        assert pg.get_links() == original[0].get_links()
        assert pg.get_pixmap().samples != original[0].get_pixmap().samples
        assert pg.get_text().split() == original[0].get_text().replace(old, new, 1).split()
        assert pg.get_texttrace()[0]["font"] == original[0].get_texttrace()[0]["font"]


def test_unindexable_form_falls_back_at_original_baseline(tmp_path):
    src, dst = tmp_path / "form.pdf", tmp_path / "out.pdf"
    # Fill-and-clip text is visible, but cannot be replayed as a normal Tj run.
    src.write_bytes(wrapped_document("word", render_mode=4))
    with pdf.open(src) as doc:
        rect = doc[0].search_for("Word")[0]
        style = doc[0].get_texttrace()[0]
    report = native_edit.edit_text(src, dst, 1, rect, "Edit")
    assert report["strategy"] == "installed"
    with pdf.open(dst) as doc:
        # MuPDF extracts the original clipping pass a second time. The
        # replacement precedes every surviving word, including that pass.
        with pdf.open(src) as source:
            assert doc[0].get_text().split() == ["Edit", *source[0].get_text().replace("Word", "").split()]
        span = next(s for s in doc[0].get_texttrace() if s["chars"][0][0] == ord("E"))
        assert span["color"] == pytest.approx(style["color"])
        assert span["chars"][0][2] == pytest.approx(style["chars"][0][2], abs=.02)
        assert doc[0].search_for("Edit") and not doc[0].search_for("Word")


def test_upside_down_form_word_reads_in_paint_order_in_pdfium(tmp_path):
    pdfium = pytest.importorskip("pypdfium2")
    source = tmp_path / "upside-down.pdf"
    source.write_bytes(wrapped_document("libreoffice"))
    for old, new in [("Alpha", "Xlpha"), ("Xlpha", "NewWord")]:
        with pdf.open(source) as doc:
            target = doc[0].search_for(old)[0]
        output = tmp_path / (new + ".pdf")
        native_edit.edit_text(source, output, 1, target, new)
        with pdfium.PdfDocument(output) as doc:
            text = doc[0].get_textpage().get_text_bounded()
            assert new in text and old not in text
        source = output


def test_middle_word_in_second_do_keeps_original_form_streams(tmp_path):
    src, dst = tmp_path / "repeat.pdf", tmp_path / "out.pdf"
    with pdf.open(stream=wrapped_document("chrome")) as part, pdf.open() as doc:
        pg = doc.new_page(width=780, height=240)
        pg.show_pdf_page(pdf.Rect(0, 0, 360, 200), part)
        name = pg.get_xobjects()[0][1]
        data = pg.read_contents() + f" q 1 0 0 1 390 0 cm /{name} Do Q".encode()
        pg.set_contents(overlay.new_stream_object(doc, "<<>>", data))
        streams = {ref: doc.xref_stream_raw(ref) for ref, *_ in pg.get_xobjects()}
        first, second = pg.search_for("Alpha")
        neighbour = pg.search_for("Beta")
        ink = pg.get_pixmap(clip=neighbour[1], matrix=pdf.Matrix(2, 2)).samples
        doc.save(src)
    report = native_edit.edit_text(src, dst, 1, second, "Omega")
    assert report["strategy"] == "reuse"
    with pdf.open(dst) as doc:
        pg = doc[0]
        assert pg.search_for("Alpha") == [first]
        assert pg.search_for("Omega")[0].intersects(second)
        assert len(pg.search_for("Beta")) == 2
        for new, old in zip(pg.search_for("Beta"), neighbour):
            assert tuple(new) == pytest.approx(tuple(old), abs=.0001)
        assert pg.get_pixmap(clip=neighbour[1], matrix=pdf.Matrix(2, 2)).samples == ink
        assert all(doc.xref_stream_raw(ref) == raw for ref, raw in streams.items())


def test_coincident_form_overprints_remove_every_copy(tmp_path):
    src, dst = tmp_path / "double.pdf", tmp_path / "out.pdf"
    with pdf.open(stream=wrapped_document("chrome")) as doc:
        pg = doc[0]
        stream = pg.read_contents()
        pg.set_contents(overlay.new_stream_object(doc, "<<>>", stream + b"\n" + stream))
        rect = pg.search_for("Alpha")[0]
        doc.save(src)
    native_edit.edit_text(src, dst, 1, rect, "Omega")
    with pdf.open(dst) as doc:
        pg = doc[0]
        assert pg.search_for("Omega") and not pg.search_for("Alpha")
        assert pg.get_text().count("nearby") == 2


def test_native_sideways_word_keeps_direction(tmp_path):
    src, dst = tmp_path / "sideways.pdf", tmp_path / "edited.pdf"
    with pdf.open() as doc:
        pg = doc.new_page(width=200, height=200)
        pg.insert_text((85, 140), "Before", rotate=90)
        rect = pg.search_for("Before")[0]
        doc.fullcopy_page(0)
        doc.save(src, garbage=4)
    native_edit.edit_text(src, dst, 1, rect, "After")
    with pdf.open(dst) as doc:
        assert doc[0].search_for("After")[0].intersects(rect)
        assert doc[0].get_texttrace()[-1]["dir"] == pytest.approx((0, -1))
        with pdf.open(src) as original:
            assert doc[1].get_fonts() == original[1].get_fonts()
            assert doc[1].get_text() == original[1].get_text()


@pytest.mark.parametrize("wrong", ["hidden_only", "visible_only", "elsewhere", "stale_save"])
def test_bad_candidate_preserves_prior_preview_history_and_recipe(editor, monkeypatch, wrong):
    module, call = editor
    src = paragraph()
    _, state = call("upload", src)
    _, offered = call("words", {"page": 1})
    rect = offered["words"][0]["rect"]
    payload = {"page": 1, "rect": rect, "value": "New"}
    code, state = call("edit-text", payload)
    assert code == 200
    _, previous = call("download")
    _, recipe = call("recipe")

    def bad_apply(src, dst, operations):
        with overlay.open_copy(module.session.preview, dst) as doc:
            pg = doc[0]
            if wrong == "hidden_only":
                overlay.insert_hidden_text(pg, pdf.Rect(rect), "Bad")
            elif wrong == "visible_only":
                pg.draw_rect(rect, fill=(1, 0, 0))
            elif wrong == "elsewhere":
                pg.insert_text((110, 100), "Bad")
            overlay.save_incremental(doc)
        return [{} for op in operations]

    monkeypatch.setattr(module.ui.applicant, "apply", bad_apply)
    code, error = call("edit-text", payload | {"value": "Bad"}, "ko")
    assert code >= 400 and error["code"] == "edit_not_applied"
    assert error["message_ko"] in error["error"] and error["message_en"] and error["suggestion"]
    assert call("download")[1] == previous and call("recipe")[1] == recipe
    assert call("info")[1]["version"] == state["version"]


def test_browser_errors_and_mixed_font_extension(editor):
    _, call = editor
    with pdf.open() as doc:
        pg = doc.new_page()
        pg.insert_text((20, 50), "A", fontname="cour", fontsize=12)
        pg.insert_text((27.2, 50), "B", fontname="helv", fontsize=12)
        source = doc.tobytes()
    code, state = call("upload", source)
    assert code == 200
    code, targets = call("words", {"page": 1})
    word = targets["words"][0]
    assert word["text"] == "AB"
    payload = {"page": 1, "rect": word["rect"], "value": "AB가가"}
    assert call("edit-text", payload)[0] == 200
    with pdf.open(stream=call("download")[1]) as doc:
        assert "AB가가" in doc[0].get_text()
    code, error = call("edit-text", payload | {"version": state["version"]})
    assert code == 409 and error["code"] == "edit_stale"
    code, error = call("edit-text", payload | {"value": "\U0010ffff"})
    assert code == 400 and error["code"] == "font_unavailable"


@pytest.mark.parametrize("header", ["", "Header"])
def test_image_only_partial_page_and_region_ocr_error(editor, monkeypatch, header):
    _, call = editor
    with pdf.open(stream=paragraph()) as original, pdf.open() as scan:
        pg = scan.new_page(width=320, height=130)
        pg.insert_image(pdf.Rect(0, 0, 230, 130), pixmap=original[0].get_pixmap(matrix=pdf.Matrix(2, 2)))
        if header:
            pg.insert_text((240, 22), header)
        source = scan.tobytes()
    assert call("upload", source)[0] == 200
    targets = call("words", {"page": 1})[1]["words"]
    assert [w["text"] for w in targets if w["text"]] == ([header] if header else [])
    rect = next(w["rect"] for w in targets if w["text"] is None)

    async def fail(*args, **kw):
        raise RuntimeError("test reader failure")

    monkeypatch.setattr(sys.modules["ocr_bridge"], "recognize", fail)
    code, error = call("read-region", {"page": 1, "rect": rect})
    assert code == 503 and error["code"] == "ocr_unavailable"
    assert call("edit-text", {"page": 1, "rect": rect, "value": "New"})[0] == 200


def test_unreadable_cid_prefill_requests_crop(editor, monkeypatch):
    module, call = editor
    assert call("upload", paragraph())[0] == 200
    monkeypatch.setattr(module.ui.Session, "word_targets", lambda self, page: [
        {"text": "\0A\0B", "rect": [15, 30, 90, 60], "line": "text-0", "layer_rect": None}])
    assert call("words", {"page": 1})[1]["words"][0]["text"] is None


def test_cached_word_targets_keep_document_and_page_checks(editor, monkeypatch):
    module, call = editor
    assert call("words", {"page": 1})[0] == 400
    assert call("upload", paragraph())[0] == 200
    assert call("words", {"page": 1})[0] == 200
    assert call("words", {"page": True})[0] == 400
    monkeypatch.setattr(module.session, "policy", object())
    assert call("words", {"page": 1})[0] == 400


def test_broken_cid_resource_uses_interpreters_actual_widths(tmp_path):
    src, dst = tmp_path / "cid.pdf", tmp_path / "result.pdf"
    with pdf.open() as doc:
        pg = doc.new_page(width=250, height=120)
        ref = doc.get_new_xref()
        doc.update_object(ref, "<< /Type /Font /Subtype /Type0 /BaseFont /Broken >>")
        doc.xref_set_key(pg.xref, "Resources", f"<< /Font << /Bad {ref} 0 R >> >>")
        pg.set_contents(overlay.new_stream_object(doc, "<<>>", b"BT /Bad 12 Tf 20 60 Td <00350058> Tj ET"))
        pg.insert_text((120, 60), "Neighbour")
        doc.save(src)
    with pdf.open(src) as doc:
        selected = list(doc[0].get_text("words"))[0]
        neighbour = doc[0].search_for("Neighbour")[0]
    native_edit.edit_text(src, dst, 1, selected[:4], "Real")
    with pdf.open(dst) as doc:
        assert doc[0].search_for("Real")[0].intersects(selected[:4])
        assert doc[0].search_for("Neighbour") == [neighbour]


def _jbig2_mmr(image):
    """Construct an embedded JBIG2 page containing one Group 4 generic region."""
    import io
    import struct
    from PIL import Image

    w, h = image.size
    buf = io.BytesIO()
    image.convert("1").save(buf, "TIFF", compression="group4", tiffinfo={278: h})
    with Image.open(buf) as tif:
        offset, size = tif.tag_v2[273][0], tif.tag_v2[279][0]
    fax = buf.getvalue()[offset:offset+size]

    def segment(number, kind, data):
        return struct.pack(">IBBBI", number, kind, 0, 1, len(data)) + data

    info = struct.pack(">IIIIBH", w, h, 0, 0, 0, 0)
    region = struct.pack(">IIIIBB", w, h, 0, 0, 0, 1) + fax
    return segment(1, 48, info) + segment(2, 38, region) + segment(3, 49, b"")


@pytest.mark.parametrize("encoding", ["JPXDecode", "JBIG2Decode"])
def test_scan_codecs_with_stale_decode_and_no_jpx_encoder(editor, monkeypatch, encoding):
    import io
    from PIL import Image
    _, call = editor
    with pdf.open(stream=paragraph()) as orig, pdf.open() as doc:
        pix = orig[0].get_pixmap(colorspace=pdf.csGRAY, matrix=pdf.Matrix(2, 2))
        image = Image.frombytes("L", (pix.width, pix.height), pix.samples)
        pg = doc.new_page(width=230, height=130)
        if encoding == "JPXDecode":
            if not overlay._has_openjpeg():
                pytest.skip("fixture encoder unavailable")
            data = io.BytesIO()
            image.save(data, "JPEG2000")
            payload, bits = data.getvalue(), 8
        else:
            payload, bits = _jbig2_mmr(image), 1
        xref = overlay.new_stream_object(doc, f"<< /Type /XObject /Subtype /Image /Width {pix.width} "
            f"/Height {pix.height} /ColorSpace /DeviceGray /BitsPerComponent {bits} >>", payload,
            filter="/" + encoding)
        overlay.place_image(doc, pg, xref, pdf.Matrix(230, 0, 0, 130, 0, 0))
        source = doc.tobytes()
        rect = list(orig[0].search_for("Word")[0])
    monkeypatch.setattr(overlay, "_has_openjpeg", lambda: False)
    assert call("upload", source)[0] == 200
    code, state = call("edit-text", {"page": 1, "rect": rect, "value": "Edit"})
    assert code == 200, state
    data = call("download")[1]
    assert data.startswith(source)
    with pdf.open(stream=data) as edited, pdf.open(stream=source) as original:
        assert edited[0].search_for("Edit")
        assert edited[0].get_pixmap(clip=rect).samples != original[0].get_pixmap(clip=rect).samples


def test_direct_courier_resource_retains_monospaced_advances(tmp_path):
    src, dst = tmp_path / "direct.pdf", tmp_path / "result.pdf"
    with pdf.open() as doc:
        pg = doc.new_page()
        doc.xref_set_key(pg.xref, "Resources", "<< /Font << /F << /Type /Font /Subtype /Type1 "
                         "/BaseFont /Courier /Encoding /WinAnsiEncoding >> >> >>")
        pg.set_contents(overlay.new_stream_object(doc, "<<>>", b"BT /F 10 Tf 20 80 Td (http://old) Tj ET"))
        rect = pg.search_for("http://old")[0]
        doc.save(src)
    native_edit.edit_text(src, dst, 1, rect, "Xttp://old")
    with pdf.open(dst) as doc:
        assert doc[0].get_text().strip() == "Xttp://old"


def test_browser_without_font_files_can_add_korean_and_legacy_punctuation(tmp_path, monkeypatch):
    monkeypatch.setenv("PDF_PATCH_FONT_DIRS", str(tmp_path))
    monkeypatch.setattr(fonts, "sys", types.SimpleNamespace(platform="emscripten"))
    src, dst = tmp_path / "latin.pdf", tmp_path / "korean.pdf"
    src.write_bytes(paragraph())
    with pdf.open(src) as doc:
        rect = doc[0].search_for("Word")[0]
    native_edit.edit_text(src, dst, 1, rect, "가‧나")
    with pdf.open(dst) as doc:
        assert doc[0].search_for("가‧나")[0].intersects(rect)
