"""Regression cases for the browser edit transaction, generated in memory."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import types
from pathlib import Path

import pymupdf as pdf
import pytest

from pdf_patch import native_edit, overlay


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
    native_edit.edit_text(str(src), str(dst), 1, rect, "Changed")
    assert dst.read_bytes().startswith(src.read_bytes())
    with pdf.open(dst) as doc:
        assert doc[0].rotation == rotation
        assert doc[0].search_for("Changed")[0].intersects(rect)
        assert doc[0].search_for("Word") == [other]
        assert doc[1].get_pixmap().samples == sibling


def test_native_sideways_word_keeps_direction(tmp_path):
    src, dst = tmp_path / "sideways.pdf", tmp_path / "edited.pdf"
    with pdf.open() as doc:
        pg = doc.new_page(width=200, height=200)
        pg.insert_text((85, 140), "Before", rotate=90)
        rect = pg.search_for("Before")[0]
        doc.save(src)
    native_edit.edit_text(src, dst, 1, rect, "After")
    with pdf.open(dst) as doc:
        assert doc[0].search_for("After")[0].intersects(rect)
        assert doc[0].get_texttrace()[-1]["dir"] == pytest.approx((0, -1))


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


def test_image_only_partial_page_and_region_ocr_error(editor, monkeypatch):
    _, call = editor
    with pdf.open(stream=paragraph()) as original, pdf.open() as scan:
        pg = scan.new_page(width=320, height=130)
        pg.insert_image(pdf.Rect(0, 0, 230, 130), pixmap=original[0].get_pixmap(matrix=pdf.Matrix(2, 2)))
        source = scan.tobytes()
    assert call("upload", source)[0] == 200
    targets = call("words", {"page": 1})[1]["words"]
    assert targets and all(w["text"] is None for w in targets)
    rect = targets[0]["rect"]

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
