"""Exercise printed selections, regional OCR, history and receipts through the UI transport."""
from __future__ import annotations

import io
import json
import shutil
import subprocess
from pathlib import Path
from uuid import UUID, uuid4

import pymupdf
import pytest
from PIL import Image, ImageDraw

from pdf_patch import fonts, native_edit, ocr, overlay, reflow, ui
from test_ui_upload import PORT, TOKEN, _dispatch


@pytest.fixture
def client():
    session = ui.Session()
    handler = ui.make_handler(session, TOKEN, PORT)

    def call(route, payload=None, *, status=200, mime=None):
        pdf = isinstance(payload, bytes)
        headers = {"X-Token": TOKEN, "Content-Type": mime or ("application/pdf" if pdf else "application/json")}
        body = payload if pdf else json.dumps(payload).encode() if payload is not None else b""
        code, headers, raw = _dispatch(handler, "GET" if payload is None else "POST",
                                       "/api/" + route, headers=headers, body=body)
        assert code == status, raw[:400]
        return json.loads(raw) if headers["content-type"].startswith("application/json") else raw

    try:
        yield call
    finally:
        session.close()


def paragraph_pdf(rotation=0):
    with pymupdf.open() as doc:
        page = doc.new_page(width=320, height=200)
        for y, text in [(40, "문서의 위임장 제목을 확인하세요"), (73, "영수증은 신청서에 첨부합니다")]:
            page.insert_text((20, y), text, fontname="korea", fontsize=13)
        page.set_rotation(rotation)
        return doc.tobytes()


def result_text(data):
    with pymupdf.open(stream=data) as doc:
        return doc[0].get_text()


def assert_edit(source, output, box):
    assert output.startswith(source)
    with pymupdf.open(stream=source) as original, pymupdf.open(stream=output) as edited:
        assert edited.version_count == original.version_count + 1
        assert edited[0].get_pixmap(clip=box).samples != original[0].get_pixmap(clip=box).samples
        assert edited[0].search_for("확인서")
        assert not edited[0].search_for("위임장")
        log = edited.get_xml_metadata()
        assert "확인서" not in log and "위임장" not in log


@pytest.mark.parametrize("rotation", [0, 90])
def test_plain_paragraph_history_and_recipe(client, rotation):
    source = paragraph_pdf(rotation)
    info = client("upload", source)
    assert not info["fields"]
    word = next(w for w in client("words", {"page": 1})["words"] if w["text"] == "위임장")
    correction = {"page": 1, "rect": word["rect"], "value": "확인서"}
    changed = client("edit-text", correction | {"version": info["version"]})
    assert changed["can_undo"] and changed["can_download"]
    client("edit-text", correction | {"version": info["version"]}, status=409)
    recipe = client("recipe")
    assert_edit(source, client("download"), word["rect"])
    # A second edit must see the resources and text added by the first one.
    again = next(w for w in client("words", {"page": 1})["words"] if w["text"] == "확인서")
    client("edit-text", correction | {"rect": again["rect"], "value": "신청서"})
    assert "확인서" not in result_text(client("download"))
    client("undo", {})
    assert "확인서" in result_text(client("download"))
    assert not client("undo", {})["can_download"]
    client("redo", {})
    assert_edit(source, client("download"), word["rect"])
    client("upload", source)
    client("recipe", {"recipe": recipe})
    assert_edit(source, client("download"), word["rect"])


def test_printed_history_restores_exact_revision_with_filled_name(client, monkeypatch):
    with pymupdf.open() as doc:
        page = doc.new_page(width=320, height=190)
        face = Path(fonts.__file__).parent / "assets/fonts/NanumGothic-Regular.ttf"
        page.insert_font(fontname="Heading", fontbuffer=fonts.subset_font(face, "위임장").buffer)
        page.insert_text((25, 48), "위임장", fontname="Heading", fontsize=17)
        source = doc.tobytes()
    client("upload", source)
    rect = [25, 105, 200, 134]
    field = client("free", {"page": 1, "rect": rect})
    name = "김민수"
    client("value", {"id": field["id"], "value": name})
    filled = client("download")
    filled_page = client("page/1")
    client("undo", {})
    client("redo", {})
    word = next(w for w in client("words", {"page": 1})["words"] if w["text"] == "위임장")
    # Replacement glyphs require a new subset. DF-prefixed font family names
    # trigger different hinting on desktop. Force the two cases without retries.
    prefix = b"\x03\x05"
    def tagged_uuid():
        return UUID(bytes=prefix + uuid4().bytes[2:])
    for module in (native_edit, reflow):
        monkeypatch.setattr(module, "uuid4", tagged_uuid)
    client("edit-text", {"page": 1, "rect": word["rect"], "value": "확인서"})
    edited = client("download")
    edited_page = client("page/1")
    with pymupdf.open(stream=filled) as before, pymupdf.open(stream=edited) as after:
        assert before[0].search_for("위임장") and after[0].search_for("확인서")
        for doc in (before, after):
            assert doc[0].get_textbox(rect).strip() == name
            assert doc.version_count == 2
        assert before[0].get_pixmap(clip=rect).samples == after[0].get_pixmap(clip=rect).samples
    assert client("undo", {})["values"] == {field["id"]: name}
    assert client("page/1") == filled_page
    undone = client("download")
    prefix = b"\x12\x06"
    assert client("redo", {})["values"] == {field["id"]: name}
    assert client("page/1") == edited_page
    assert undone == filled
    assert client("download") == edited


@pytest.mark.parametrize("layer", [False, True])
@pytest.mark.usefixtures("korean_font")
def test_scan_selection_and_region_scope(client, monkeypatch, layer):
    native = paragraph_pdf()
    with pymupdf.open(stream=native) as orig, pymupdf.open() as scan:
        pg = scan.new_page(width=320, height=200)
        pg.insert_image(pg.rect, pixmap=orig[0].get_pixmap(matrix=pymupdf.Matrix(3, 3)))
        words = orig[0].get_text("words")
        first = words[:4]
        if layer:
            for line in (first, words[4:]):
                rect = pymupdf.Rect(line[0][:4]) | line[-1][:4]
                overlay.insert_hidden_text(pg, rect, "".join(w[4] for w in line))
        source = scan.tobytes()

    calls = []

    def recognize(page):
        calls.append(list(page.rect))
        if layer:
            return words
        # The crop is a padded, independent page in local coordinates.
        return [(12, 12, page.rect.width - 12, page.rect.height - 12, "위임장", 0, 0, 0)]

    monkeypatch.setattr(ocr, "available", lambda: True)
    monkeypatch.setattr(ocr, "page_words", recognize)
    client("upload", source)
    targets = client("words", {"page": 1})["words"]
    center = (pymupdf.Rect(first[1][:4]).tl + pymupdf.Rect(first[1][:4]).br) / 2
    word = next(w for w in targets if center in pymupdf.Rect(w["rect"]))
    if layer:
        assert word["text"] == "위임장" and word["layer_rect"]
    else:
        assert not calls and word["text"] is None
        recognized = client("read-region", {"page": 1, "rect": word["rect"]})["words"]
        assert [w["text"] for w in recognized] == ["위임장"]
        assert len(calls) == 1 and calls[0][2] < 100 and calls[0][3] < 65
    client("edit-text", {"page": 1, "value": "확인서", **word})
    output = client("download")
    assert_edit(source, output, word["rect"])
    if layer:
        text = "".join(result_text(output).split())
        assert "문서의" in text and "제목을확인하세요" in text


@pytest.mark.usefixtures("korean_font")
def test_image_only_with_local_models(client):
    if not ocr.available():
        pytest.skip("Local OCR models unavailable")
    with pymupdf.open() as original, pymupdf.open() as scan:
        page = original.new_page(width=320, height=180)
        page.insert_text((25, 52), "신청서 위임장 안내", fontname="korea", fontsize=19)
        box = page.search_for("위임장")[0]
        center = (box.tl + box.br) / 2
        image = scan.new_page(width=320, height=180)
        image.insert_image(image.rect, pixmap=page.get_pixmap(matrix=pymupdf.Matrix(3, 3)))
        source = scan.tobytes()
    client("upload", source)
    selected = next(w for w in client("words", {"page": 1})["words"] if center in pymupdf.Rect(w["rect"]))
    assert [w["text"] for w in client("read-region", {"page": 1, "rect": selected["rect"]})["words"]] == ["위임장"]
    client("edit-text", {"page": 1, "rect": selected["rect"], "value": "확인서"})
    assert_edit(source, client("download"), selected["rect"])


@pytest.mark.usefixtures("korean_font")
def test_mixed_operations_one_revision(client):
    source = paragraph_pdf()
    client("upload", source)
    f = client("free", {"page": 1, "rect": [20, 100, 130, 126]})
    client("value", {"id": f["id"], "value": "이름"})
    w = next(w for w in client("words", {"page": 1})["words"] if w["text"] == "위임장")
    client("edit-text", {**w, "page": 1, "value": "확인서"})
    image = Image.new("RGB", (72, 72), "white")
    ImageDraw.Draw(image).ellipse((8, 8, 64, 64), outline="red", width=6)
    photo = io.BytesIO()
    image.save(photo, format="JPEG")
    seal = client("seal?doc=" + str(client("info")["doc_id"]), photo.getvalue(), mime="image/jpeg")
    client("stamp", {"id": f["id"], "seal_id": seal["id"]})
    client("stamp", {"id": f["id"], "strokes": [[[2, 5], [60, 18], [100, 6]]]})
    output = client("download")
    assert_edit(source, output, w["rect"])
    with pymupdf.open(stream=output) as doc:
        xmp = doc.get_xml_metadata()
        assert doc[0].search_for("이름") and doc[0].get_images()
        assert xmp.count(">stamp<") == 2 and ">edit-native<" in xmp and ">fill<" in xmp


@pytest.mark.usefixtures("korean_font")
def test_verification_sample_and_design_handoff(client):
    demo = client("verify-sample", {})["examples"]
    assert [ex["receipt"]["ok"] for ex in demo] == [True, False]
    assert any(r["code"] == "outside_edit" for r in demo[1]["receipt"]["regions"])
    for ex in demo:
        assert client("submission-page/1?id=" + ex["submission"]).startswith(b"\x89PNG")
        assert client("verify", {"submission": ex["submission"]})["status"] == ex["receipt"]["status"]
    source = paragraph_pdf()
    submitted = client("submission?name=plain.pdf", source)
    assert client("verify", submitted)["status"] == "no_policy"
    info = client("design-submission", submitted)
    assert info["filename"] == "plain.pdf" and info["uploaded"] and not info["issued"]
    client("free", {"page": 1, "rect": [20, 100, 160, 128]})
    fid = client("info")["fields"][0]["id"]
    publication = client("publish", {"issuer": "Example", "fields": [
        {"id": fid, "name": "Name", "kind": "text", "role": "applicant", "required": False}]})
    issued = client("published?id=" + publication["publication"])
    assert issued.startswith(source) and client("upload", issued)["issued"]
    client("words", {"page": 1}, status=400)
    client("edit-text", {"page": 1, "rect": [20, 30, 45, 45], "value": "변경"}, status=400)


def test_pointer_and_keyboard_workflow(client):
    """Drive the shared browser controller and replay its exact edit request on the real handler."""
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js unavailable")
    source = paragraph_pdf()
    info = client("upload", source)
    words = client("words", {"page": 1})["words"]
    script = r"""
import { readFileSync } from "node:fs";
import assert from "node:assert/strict";
const { createPrinted } = await import(process.argv[1]);
const { words, info } = JSON.parse(readFileSync(0));
const listeners = {}, children = [], writes = [];
const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
const sheet = {
  isConnected: true, append(el) { children.push(el); }, addEventListener(k, fn) { listeners[k] = fn; },
  getBoundingClientRect() { return {left: 10, top: 20, width: 640, height: 400}; },
};
const image = {tagName: "IMG", closest() {return null;}};
globalThis.document = {body: {classList: {contains: () => false}}, createElement() {
  return {style: {}, setAttribute() {}, focus() {document.activeElement = this;}, select() {},
    remove() { children.splice(children.indexOf(this), 1); }};
}};
let work;
const controller = createPrinted({ state: () => ({info, mode: 1}), t: k => k, status() {},
  action(fn) {work = fn();}, commitEditor: () => controller.commit(), changed() {},
  async post(route, body) {
    if (route === "words") return {words};
    assert.equal(route, "edit-text");
    writes.push(body);
    return info;
  },
});
controller.bind(sheet, 1);
function event(name, word, extra = {}) {
  const [x, y, r, b] = word.rect;
  listeners[name]({ target: image, clientX: 10+x+r, clientY: 20+y+b, button: 0, detail: 1,
    stopPropagation() {}, ...extra });
}
function key(input, key) {input.onkeydown({key, preventDefault() {}, stopPropagation() {}});}
async function click(first, detail = 1, end = null) {
  event("pointerdown", first);
  if (end) event("pointermove", end, {buttons: 1});
  event("click", end || first, {detail});
  await wait(detail === 1 && !end ? 300 : 20);
  await work;
  return children.at(-1);
}
const target = words.find(w => w.text === "위임장");
event("pointermove", target);
await wait(0);
assert.equal(children[0].hidden, false);
let input = await click(target);
assert.equal(input.value, "위임장");
input.value = "취소";
key(input, "Escape");
assert.equal(children.length, 1);
assert.equal(writes.length, 0);
input = await click(target, 2);
assert.equal(input.value, "문서의 위임장 제목을 확인하세요");
key(input, "Escape");
input = await click(target, 1, words.find(w => w.text === "제목을"));
assert.equal(input.value, "위임장 제목을");
key(input, "Escape");
input = await click(target);
input.value = "확인서";
input.onkeydown({key:"Enter", isComposing:true});
assert.equal(writes.length, 0);
key(input, "Enter");
await work;
assert.equal(writes.length, 1);
console.log(JSON.stringify(writes[0]));
"""
    module = Path(ui.HTML).parent / "ui_static" / "printed.js"
    result = subprocess.run([node, "--input-type=module", "-e", script, module.as_uri()],
                            input=json.dumps({"words": words, "info": info}), capture_output=True, text=True, encoding="utf-8")
    assert result.returncode == 0, result.stderr
    request = json.loads(result.stdout)
    client("edit-text", request)
    assert_edit(source, client("download"), request["rect"])


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_browser_edit_and_demo(engine):
    """Run real pointer and download controls when the browser binaries are installed."""
    playwright = pytest.importorskip("playwright.sync_api")
    origin = f"http://127.0.0.1:{PORT}"
    source = paragraph_pdf()
    with playwright.sync_playwright() as pw:
        try:
            browser = getattr(pw, engine).launch()
        except playwright.Error as exc:
            pytest.skip(f"{engine} unavailable: {exc}")
        session = ui.Session(allow_ocr=False)
        handler = ui.make_handler(session, TOKEN, PORT)
        try:
            page = browser.new_page(locale="ko-KR")

            def serve(route):
                req = route.request
                code, headers, body = _dispatch(handler, req.method, req.url.removeprefix(origin),
                                                headers=req.headers, body=req.post_data_buffer or b"")
                route.fulfill(status=code, headers=headers, body=body)

            page.route(origin + "/**", serve)
            page.goto(origin + "/?t=" + TOKEN)
            with pymupdf.open() as tall:
                sheet = tall.new_page(width=300, height=800)
                sheet.insert_text((35, 14), "Header", fontsize=9)
                center = pymupdf.Rect(sheet.get_text("words")[0][:4])
                point = (center.tl + center.br)/2
                tall.new_page(width=300, height=800)
                page.set_input_files("#file-input", {"name": "tall.pdf", "mimeType": "application/pdf",
                                                      "buffer": tall.tobytes()})
            page.locator("#dismiss-coach").click()
            sheet = page.locator('.page[data-p="1"]')
            sheet.scroll_into_view_if_needed()
            bounds = sheet.bounding_box()
            sheet.click(position={"x": point.x*bounds["width"]/300, "y": point.y*bounds["height"]/800})
            assert page.locator(".printed-entry").input_value() == "Header"
            page.keyboard.press("Escape")
            page.set_input_files("#file-input", {"name": "paragraph.pdf", "mimeType": "application/pdf", "buffer": source})
            paper = page.locator('.page[data-p="1"] > img')
            paper.wait_for()
            paper.scroll_into_view_if_needed()
            bounds = paper.bounding_box()
            with pymupdf.open(stream=source) as doc:
                box = doc[0].search_for("위임장")[0]
                center = (box.tl + box.br) / 2
                x = bounds["x"] + center.x / doc[0].rect.width * bounds["width"]
                y = bounds["y"] + center.y / doc[0].rect.height * bounds["height"]
            page.mouse.click(x, y)
            entry = page.locator(".printed-entry")
            assert entry.input_value() == "위임장"
            entry.fill("확인서")
            entry.press("Enter")
            entry.wait_for(state="detached")
            with page.expect_download() as downloaded:
                page.click("#download")
            assert_edit(source, Path(downloaded.value.path()).read_bytes(), box)
            page.click("#advanced > summary")
            page.click('#advanced [data-mode="3"]')
            page.click("#verify-sample")
            page.locator("#receipt-sheet .region").first.wait_for()
            assert page.inner_text("#verdict") == "FAIL"
            page.click("#example-filled")
            assert page.inner_text("#verdict") == "PASS"
        finally:
            browser.close()
            session.close()
