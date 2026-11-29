"""Exercise local review decisions through the HTTP boundary with generated PDFs."""
from __future__ import annotations

import csv
import io
import json
from urllib.parse import urlsplit

import pymupdf
import pytest
from PIL import Image

from pdf_patch import ocr, ocr_review, ui
from test_ui_upload import PORT, TOKEN, _dispatch


def _sample(*, rotation=0, layer=True, keyboard=False):
    """A printed grid and a separate hidden layer with a reproducible date error."""
    printed = ["2026-01-15", "PRIVATE", "SECOND", "FOURTH"]
    hidden = ["2O26-01-15", "PRIVATE", "SECOND", "FOURTH"]
    if keyboard:
        printed[2], hidden[2] = "2025-02-28", "2O25-02-28"
    positions = [(24, 48), (144, 48), (24, 90), (144, 90)]
    with pymupdf.open() as paper:
        p = paper.new_page(width=260, height=136)
        for x in (12, 132, 248):
            p.draw_line((x, 20), (x, 104))
        for y in (20, 62, 104):
            p.draw_line((12, y), (248, y))
        for pos, value in zip(positions, printed):
            p.insert_text(pos, value)
        observations = [(*w[:5], i, 0, 0, .995, .99) for i, w in enumerate(p.get_text("words"))]
        if keyboard:
            observations[-1] = (*observations[-1][:-2], .6, .4)
        image = p.get_pixmap(dpi=200).tobytes("png")
    with pymupdf.open() as doc:
        page = doc.new_page(width=260, height=136)
        page.insert_image(page.rect, stream=image)
        if layer:
            for pos, value in zip(positions, hidden):
                page.insert_text(pos, value, render_mode=3)
        page.set_rotation(rotation)
        return doc.tobytes(deflate=True), observations


@pytest.fixture
def review_client(monkeypatch):
    session = ui.Session()
    handler = ui.make_handler(session, TOKEN, PORT)
    def call(path, body=None, *, code=200, token=TOKEN):
        headers = {"X-Token": token, "Accept-Language": "en"}
        raw = json.dumps(body).encode() if isinstance(body, dict) else body or b""
        if isinstance(body, bytes):
            headers["Content-Type"] = "application/pdf"
        method = "GET" if body is None else "POST"
        status, headers, data = _dispatch(handler, method, "/api/" + path, headers=headers, body=raw)
        assert status == code, data[:500]
        return json.loads(data) if headers["content-type"].startswith("application/json") else data

    def load(**kwargs):
        source, observations = _sample(**kwargs)
        monkeypatch.setattr(ocr, "page_words", lambda page, *, dpi: observations)
        opened = call("upload?name=sample.pdf", source)
        scan = call("review/scan", {"doc_id": opened["doc_id"]})
        return source, scan, {"scan_id": scan["scan_id"]}

    try:
        yield call, load
    finally:
        session.close()


def _same_revision_pixels(source, result):
    assert result.startswith(source)
    with pymupdf.open(stream=source) as before, pymupdf.open(stream=result) as after:
        assert after.version_count == before.version_count + 1
        for dpi in (72, 144, 300):
            assert before[0].get_pixmap(dpi=dpi).samples == after[0].get_pixmap(dpi=dpi).samples


def test_scan_crop_privacy_apply_and_export(review_client):
    call, load = review_client
    source, scan, key = load()
    assert scan["by_reason"]["pattern"] and scan["auto_acceptable_count"]
    assert not any(word in json.dumps(scan) for word in ("PRIVATE", "2O26", "2026-01-15", '"items"', '"text"'))
    queue = call("review/queue", key)["items"]
    item = next(i for i in queue if i["current"] == "2O26-01-15")
    with Image.open(io.BytesIO(call(f"review/crop?scan_id={key['scan_id']}&id={item['id']}"))) as crop:
        assert crop.info["dpi"] == pytest.approx((300, 300), abs=.1)
        assert crop.convert("L").getextrema()[0] < 100
    change = key | {"decisions": [{"id": item["id"], "action": "edit", "text": "CORRECTED"}]}
    pdf = call("review/apply", change)
    _same_revision_pixels(source, pdf)
    with pymupdf.open(stream=pdf) as doc:
        assert "CORRECTED" in doc[0].get_text()
        assert "2O26" not in doc[0].get_text()
        log = doc.get_xml_metadata()
        assert "reviewCounts" in log
        assert all(w not in log for w in ("PRIVATE", "CORRECTED", "2O26"))
    audit_path = f"review/audit?scan_id={key['scan_id']}"
    call(audit_path, code=404)
    for fmt in ("txt", "json", "csv"):
        result = call("review/export", change | {"format": fmt})
        if fmt == "txt":
            assert "CORRECTED" in result.decode()
        elif fmt == "json":
            assert result["file"] == "sample.pdf" and "CORRECTED" in result["text"] and result["table_count"] == 1
        else:
            rows = list(csv.DictReader(io.StringIO(result.decode("utf-8-sig"))))
            assert {r["text"] for r in rows} == {"CORRECTED", "PRIVATE", "SECOND", "FOURTH"}
    layout = call("review/layout", change | {"page": 1})
    assert layout["tables"][0]["n_rows"] == 2
    call("review/apply", change | {"audit": "true"})
    call(audit_path, code=404)
    call("review/apply", change | {"audit": True})
    audit = call(audit_path)
    assert audit["contains_document_text"] and audit["entries"][0]["new"] == "CORRECTED"
    call("review/apply", change)
    call(audit_path, code=404)


@pytest.mark.parametrize("edit", [False, True])
def test_manual_order_is_saved_in_one_revision_and_exports(review_client, edit):
    call, load = review_client
    source, _, key = load()
    if edit:
        items = call("review/queue", key)["items"]
        item = next(i for i in items if i["reason"] == "pattern")
        key["decisions"] = [{"id": item["id"], "action": "accept"}]
    layout = call("review/layout", key | {"page": 1})
    assert layout["pdf_order"] and len(layout["blocks"]) == 4
    reverse = list(reversed(range(len(layout["blocks"]))))
    ordered = key | {"orders": {"1": reverse}}
    expected = [layout["blocks"][i]["text"] for i in reverse]
    result = call("review/apply", ordered)
    _same_revision_pixels(source, result)
    with pymupdf.open(stream=result) as doc:
        assert [w.text for w in ocr_review.extract_layer_words(doc[0])] == expected
    assert call("review/export", ordered | {"format": "txt"}).decode().splitlines() == expected
    data = call("review/export", ordered | {"format": "json"})
    assert [w["text"] for w in data["pages"][0]["words"]] == expected
    call("review/apply", key | {"orders": {"1": [0, 0]}}, code=400)
    call("upload", result)
    reopened = {"scan_id": call("review/scan", {})["scan_id"]}
    saved = call("review/export", reopened | {"format": "json"})
    assert [w["text"] for w in saved["pages"][0]["words"]] == expected


def test_image_only_page_requires_explicit_layer_creation(review_client):
    call, load = review_client
    source, scan, key = load(layer=False)
    assert scan["pages"][0]["offer_full_ocr"] and scan["pages"][0]["ocr_word_count"] == 4
    assert call("review/export", key | {"format": "txt"}) == b""
    result = call("review/apply", key | {"layers": [1]})
    _same_revision_pixels(source, result)
    with pymupdf.open(stream=result) as doc:
        assert "PRIVATE" in doc[0].get_text() and "PRIVATE" not in doc.get_xml_metadata()
    assert "PRIVATE" not in json.dumps(scan)


def test_review_routes_reject_stale_items_and_invalid_requests(review_client):
    call, load = review_client
    _, _, key = load()
    call("review/apply", key | {"decisions": [{"id": -1, "action": "edit", "text": "test"}]}, code=400)
    call("review/apply", key | {"layers": [1]}, code=400)
    for route in ("scan", "apply", "queue", "layout", "export"):
        call("review/" + route, key, token="wrong", code=403)
    call(f"review/crop?scan_id={key['scan_id']}&id=0", token="wrong", code=403)
    call("review/scan", {})
    call("review/queue", key, code=400)
    call(f"review/page?scan_id={key['scan_id']}&page=1", code=400)
    _, _, other = load()
    call("upload?name=other.pdf", _sample(layer=False)[0])
    call("review/apply", other, code=400)


def test_rotated_crop_uses_display_coordinates(review_client):
    call, load = review_client
    source, _, key = load(rotation=90)
    item = call("review/queue", key)["items"][0]
    with pymupdf.open(stream=source) as doc:
        page = doc[0]
        assert item["display_bbox"] == pytest.approx(tuple(pymupdf.Rect(item["bbox"]) * page.rotation_matrix))
        bbox = pymupdf.Rect(item.get("ink_bbox") or item["bbox"]) * page.rotation_matrix
        expected = page.get_pixmap(dpi=300, clip=(bbox + (-5, -3, 5, 3)) & page.rect)
    data = call(f"review/crop?scan_id={key['scan_id']}&id={item['id']}")
    assert pymupdf.Pixmap(data).samples == expected.samples


def test_previous_revisions_and_other_pages_survive_custom_order(review_client, monkeypatch, tmp_path):
    call, _ = review_client
    source, observations = _sample()
    path = tmp_path / "history.pdf"
    with pymupdf.open(stream=source) as doc:
        doc.new_page().insert_text((20, 30), "Sibling")
        doc.save(path, use_objstms=1, deflate=True)
    with pymupdf.open(path) as doc:
        doc[1].insert_text((20, 55), "Prior revision")
        doc.saveIncr()
    source = path.read_bytes()
    monkeypatch.setattr(ocr, "page_words", lambda page, *, dpi: observations)
    call("upload", source)
    key = {"scan_id": call("review/scan", {})["scan_id"]}
    auto = next(i for i in call("review/queue", key)["items"] if i["reason"] == "pattern")
    key["decisions"] = [{"id": auto["id"], "action": "accept"}]
    blocks = call("review/layout", key | {"page": 1})["blocks"]
    key["orders"] = {"1": [b["id"] for b in reversed(blocks)]}
    pdf = call("review/apply", key)
    _same_revision_pixels(source, pdf)
    with pymupdf.open(stream=pdf) as final, pymupdf.open(stream=source) as orig:
        assert final.version_count == 3
        assert orig[1].get_text() == final[1].get_text()
        assert orig[1].get_pixmap(dpi=144).samples == final[1].get_pixmap(dpi=144).samples
        assert orig.xref_object(orig[1].xref) == final.xref_object(final[1].xref)


def test_save_preserves_links(review_client, monkeypatch):
    call, _ = review_client
    original, observations = _sample()
    monkeypatch.setattr(ocr, "page_words", lambda page, *, dpi: observations)
    with pymupdf.open(stream=original) as doc:
        doc[0].insert_link({"kind": pymupdf.LINK_URI, "from": pymupdf.Rect(23, 34, 88, 51),
                            "uri": "https://example.test/form"})
        source = doc.tobytes()
    call("upload", source)
    key = {"scan_id": call("review/scan", {})["scan_id"]}
    blocks = call("review/layout", key | {"page": 1})["blocks"]
    result = call("review/apply", key | {"orders": {"1": [b["id"] for b in reversed(blocks)]}})
    _same_revision_pixels(source, result)
    with pymupdf.open(stream=result) as doc:
        assert doc[0].get_links()[0]["uri"] == "https://example.test/form"
    item = next(i for i in call("review/queue", key)["items"] if i["reason"] == "pattern")
    # Correcting hidden text under a link keeps the same link object (overlay.redact_text_only).
    corrected = call("review/apply", key | {"decisions": [{"id": item["id"], "action": "accept"}]})
    _same_revision_pixels(source, corrected)
    with pymupdf.open(stream=corrected) as doc:
        assert doc[0].get_links()[0]["uri"] == "https://example.test/form"


def test_keyboard_review_in_chromium(monkeypatch):
    """Use the real handler as Playwright's transport, including in socket-free CI."""
    pw = pytest.importorskip("playwright.sync_api")
    source, observations = _sample(keyboard=True)
    monkeypatch.setattr(ocr, "page_words", lambda page, *, dpi: observations)
    with pw.sync_playwright() as playwright:
        try:
            browser = playwright.chromium.launch()
        except pw.Error as exc:
            pytest.skip(f"Chromium unavailable: {exc}")
        session = ui.Session()
        handler = ui.make_handler(session, TOKEN, PORT)
        try:
            page = browser.new_page(locale="en-US")

            def respond(route):
                request = route.request
                url = urlsplit(request.url)
                path = url.path + ("?" + url.query if url.query else "")
                headers = dict(request.headers)
                headers["Host"] = f"127.0.0.1:{PORT}"
                status, headers, body = _dispatch(handler, request.method, path, headers=headers,
                                                  body=request.post_data_buffer or b"")
                route.fulfill(status=status, headers=headers, body=body)

            page.route("**/*", respond)
            page.goto(f"http://127.0.0.1:{PORT}/?t={TOKEN}")
            page.click("#advanced > summary")
            page.click('#advanced [data-mode="4"]')
            page.set_input_files("#file-input", {"name": "review.pdf", "mimeType": "application/pdf", "buffer": source})
            page.click("#review-scan")
            page.locator("#review-queue:focus").wait_for()
            assert page.locator("#review-audit").is_checked() is False
            remaining = page.locator("#review-remaining")
            pw.expect(remaining).to_have_text("3 remaining of 3")
            first = page.locator("#review-select").input_value()
            page.keyboard.press("j")
            assert page.locator("#review-select").input_value() != first
            page.keyboard.press("k")
            pw.expect(page.locator("#review-select")).to_have_value(first)
            for key, count in (("a", 1), ("u", 3), ("Enter", 2), ("u", 3), ("x", 2), ("u", 3)):
                page.keyboard.press(key)
                pw.expect(remaining).to_have_text(f"{count} remaining of 3")
            page.keyboard.press("e")
            page.locator("#review-text").fill("KEYBOARD")
            page.keyboard.press("Enter")
            pw.expect(remaining).to_have_text("2 remaining of 3")
            page.click("#advanced > summary")
            page.click("#language")
            page.click('#language-picker button[value="ko"]')
            assert "남은 검토" in page.locator("#review-remaining").inner_text()
            with page.expect_download() as result:
                page.click("#review-save")
            _same_revision_pixels(source, result.value.path().read_bytes())
        finally:
            browser.close()
            session.close()
