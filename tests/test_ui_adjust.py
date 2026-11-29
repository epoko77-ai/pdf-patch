"""Exercise PDF layout, draft previews, recipe replay and history through the local HTTP handler."""

from __future__ import annotations

import io
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pymupdf
import pytest
from PIL import Image

from pdf_patch import ui
from test_ui_upload import PORT, TOKEN, _dispatch


@contextmanager
def client(src=None, out=None):
    session = ui.Session(str(src) if src else None, str(out) if out else None)
    handler = ui.make_handler(session, TOKEN, PORT)

    def request(path, data=None, *, status=200):
        code, headers, body = _dispatch(
            handler, "POST" if data is not None else "GET", "/api/" + path,
            headers={"X-Token": TOKEN}, body=json.dumps(data).encode() if data is not None else b"",
        )
        assert code == status, body[:300]
        return json.loads(body) if "application/json" in headers["content-type"] else body

    try:
        yield request
    finally:
        session.close()


def _blank(tmp_path, rotation=0, scan=False):
    path = tmp_path / "원본.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=210, height=160)
        if scan:
            with io.BytesIO() as buf:
                Image.new("L", (840, 640), 252).save(buf, format="PNG")
                page.insert_image(page.rect, stream=buf.getvalue())
        page.set_rotation(rotation)
        doc.save(path)
    return path


def _pixels(png):
    with Image.open(io.BytesIO(png)) as image:
        return np.array(image.convert("L"))


def _ink_box(png):
    y, x = np.where(_pixels(png) < 200)
    return np.array([x.min(), y.min(), x.max() + 1, y.max() + 1]) / ui.SCALE


@pytest.mark.parametrize("rotation", [0, 90])
@pytest.mark.parametrize("scan", [False, True], ids=["vector", "raster"])
def test_adjustment_moves_visible_ink_and_preview_matches_commit(tmp_path, scan, rotation, monkeypatch):
    src = _blank(tmp_path, rotation, scan)
    original = ui.infer_style_at
    samples = []

    def observe(doc, pno, point, fid):
        samples.append(tuple(point * doc[pno].rotation_matrix))
        return original(doc, pno, point, fid)

    monkeypatch.setattr(ui, "infer_style_at", observe)
    with client(src) as req:
        # Drag from bottom-right to top-left, in displayed page coordinates.
        f = req("free", {"page": 1, "rect": [140, 80, 40, 50]})
        assert samples == [(40, 65)]
        assert f["kind"] == "free" and f["display_rect"] == [40, 50, 140, 80]
        fid = f["id"]
        entry = {"id": fid, "value": "홍길동"}
        first = req("value", entry)
        assert first["scanned_pages"] == ([1] if scan else [])
        base = _ink_box(req("page/1"))
        before = req("info")
        # A negative nudge crosses the original left edge, including on a scan.
        style = {"dx": -6.5, "dy": 3.5}
        draft = req("preview", {**entry, "override": style})
        assert req("info") == before
        assert np.allclose(_ink_box(draft) - base, [-6.5, 3.5, -6.5, 3.5], atol=0.5)
        state = req("style", {"id": fid, "override": style})
        assert draft == req("page/1")
        assert state["fields"][0]["style"] == f["style"]
        size = first["report"][0]["size"]
        style = {"size_delta": 2.5, "align": "center", "font_class": "sans"}
        center = req("style", {"id": fid, "override": style})
        box = _ink_box(req("page/1"))
        result = center["report"][0]
        assert result["size"] == pytest.approx(size + 2.5)
        assert result["font"] != first["report"][0]["font"]
        assert (box[0] + box[2]) / 2 == pytest.approx(90, abs=2)
        assert box[3] - box[1] > base[3] - base[1]
        right = req("style", {"id": fid, "override": {**style, "align": "right"}})
        assert right["overrides"][fid]["align"] == "right"
        assert 135 <= _ink_box(req("page/1"))[2] <= 140
        pdf = req("download")
        assert pdf.startswith(src.read_bytes())
        with pymupdf.open(stream=pdf, filetype="pdf") as doc:
            assert doc[0].search_for(entry["value"])


@pytest.mark.parametrize("name", ["form02-scan-jpeg300", "form03-scan-ccitt200"])
def test_ink_darkness_changes_scan_pixels(forms_dir, name):
    with client(forms_dir / (name + ".pdf")) as req:
        f = next(f for f in req("info")["fields"] if f["kind"] == "cell")
        rect = (pymupdf.Rect(f["display_rect"]) * ui.SCALE).irect
        crop = np.s_[rect.y0:rect.y1, rect.x0:rect.x1]
        paper = _pixels(req("page/1"))[crop].astype(float)
        darkness = []
        for percent in (100, 50, 15):
            req("value", {"id": f["id"], "value": "대한민국", "override": {"ink_darkness": percent}})
            darkness.append((paper - _pixels(req("page/1"))[crop]).sum())
        assert darkness[0] > darkness[1] * 1.3 > darkness[2] * 2 > 0


def test_recipe_round_trip_and_local_incremental_save(forms_dir, tmp_path, monkeypatch):
    src, out = forms_dir / "form01-native.pdf", tmp_path / "작성.pdf"
    with client(src, out) as req:
        detected = req("info")["fields"]
        f = req("free", {"page": 1, "rect": [40, 60, 120, 84]})
        empty = req("free", {"page": 1, "x": 20, "y": 300})
        req("delete", {"id": detected[0]["id"]})
        req("value", {"id": detected[1]["id"], "value": "12"})
        style = {"align": "right", "size_delta": 1.5, "dy": -0.5, "font_class": "sans"}
        req("value", {"id": f["id"], "value": "신청인", "override": style})
        req("style", {"id": empty["id"], "override": {"dx": 1}})
        req("save", {})
        recipe = req("recipe")
        assert recipe == json.loads(Path(str(out) + ".pdfpatch.json").read_text(encoding="utf-8"))
        assert recipe["overrides"] == {f["id"]: style, empty["id"]: {"dx": 1}}
        expected = req("page/1")
        assert req("download") == out.read_bytes()
    # Reopening can produce different detections (e.g. with OCR disabled).
    monkeypatch.setattr(ui, "detect_fields", lambda *args, **kwargs: [])
    with client(src) as req:
        restored = req("recipe", {"recipe": recipe})
        assert restored["values"] == recipe["values"]
        assert restored["overrides"] == recipe["overrides"]
        assert not any(field["id"] == detected[0]["id"] for field in restored["fields"])
        assert req("page/1") == expected
        assert req("recipe") == recipe
        assert req("free", {"page": 1, "x": 25, "y": 320})["id"] not in (f["id"], empty["id"])
    with client(_blank(tmp_path)) as req:
        initial = req("info")
        req("recipe", {"recipe": recipe}, status=400)
        assert req("info") == initial


def test_history_branch_validation_and_deletion(tmp_path):
    with client(_blank(tmp_path)) as req:
        f = req("free", {"page": 1, "rect": [30, 20, 90, 50]})
        fid = f["id"]
        req("value", {"id": fid, "value": "홍길동"})
        baseline = req("page/1")
        req("style", {"id": fid, "override": {"dx": 2.5}})
        adjusted = req("page/1")
        assert baseline != adjusted
        assert req("undo", {})["overrides"] == {}
        assert req("page/1") == baseline
        state = req("info")
        for invalid in ({"dx": 1.2}, {"dy": float("inf")}, {"ink_darkness": 50}, {"align": "bad"}):
            req("style", {"id": fid, "override": invalid}, status=400)
        req("free", {"page": 1, "rect": [-10, 0, 30, 50]}, status=400)
        req("value", {"id": fid, "value": "stale", "version": 0}, status=409)
        assert req("info") == state
        assert req("redo", {})["overrides"][fid] == {"dx": 2.5}
        assert req("page/1") == adjusted
        deleted = req("delete", {"id": fid})
        assert deleted["fields"] == [] and deleted["values"] == {} and deleted["overrides"] == {}
        restored = req("undo", {})
        assert restored["values"] == {fid: "홍길동"} and restored["can_redo"]
        assert req("page/1") == adjusted
        assert not req("value", {"id": fid, "value": "수정"})["can_redo"]
        req("redo", {}, status=400)
        assert req("undo", {})["values"] == {fid: "홍길동"}
        req("undo", {})  # style change
        assert req("undo", {})["values"] == {}
        assert not req("undo", {})["can_undo"]


def test_preview_preserves_paint_order_for_overlapping_fields(tmp_path):
    with client(_blank(tmp_path, scan=True)) as req:
        rect = {"page": 1, "rect": [30, 20, 125, 55]}
        erase, under = req("free", rect)["id"], req("free", rect)["id"]
        req("value", {"id": under, "value": "111111"})
        entry = {"id": erase, "value": "22", "erase": True, "override": {"dx": 4.5}}
        preview = req("preview", entry)
        req("value", entry)
        assert req("page/1") == preview


def test_new_endpoints_require_token_and_host_and_upload_resets_history(tmp_path):
    src = _blank(tmp_path)
    session = ui.Session(str(src))
    try:
        handler = ui.make_handler(session, TOKEN, PORT)
        for method, path in [("GET", "recipe")] + [
            ("POST", path) for path in ("style", "preview", "undo", "redo", "recipe", "delete")
        ]:
            for headers in ({}, {"Host": "bad.example", "X-Token": TOKEN}):
                assert _dispatch(handler, method, "/api/" + path, headers=headers, body=b"{}")[0] == 403
        f = session.add_free(1, 20, 40)
        session.set_style(f["id"], {"size_delta": 0.5})
        session.history(redo=False)
        code, _, body = _dispatch(handler, "POST", "/api/upload", body=src.read_bytes(),
                                  headers={"X-Token": TOKEN, "Content-Type": "application/pdf"})
        loaded = json.loads(body)
        assert code == 200 and not loaded["can_undo"] and not loaded["can_redo"]
        assert loaded["overrides"] == {} and not loaded["fields"]
    finally:
        session.close()


def test_save_empty_manual_field_with_style(tmp_path):
    src, out = _blank(tmp_path), tmp_path / "빈칸.pdf"
    with client(src, out) as req:
        f = req("free", {"page": 1, "rect": [30, 20, 90, 50]})
        req("style", {"id": f["id"], "override": {"dx": -0.5, "font_class": "sans"}})
        req("save", {})
        assert out.read_bytes().startswith(src.read_bytes())
        with pymupdf.open(out) as doc:
            assert doc.version_count == 2
        recipe = json.loads(Path(str(out) + ".pdfpatch.json").read_text(encoding="utf-8"))
    with client(src) as req:
        restored = req("recipe", {"recipe": recipe})
        assert restored["values"] == {}
        assert restored["overrides"][f["id"]] == {"dx": -0.5, "font_class": "sans"}
        assert restored["fields"] == [f]
