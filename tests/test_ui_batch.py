"""The desktop handler and browser worker use the same streaming roster and ZIP protocol."""

import base64
import csv
from datetime import date
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

import pymupdf
import pytest

from pdf_patch import ui
from pdf_patch.assets import samples
from test_ui_upload import PORT, TOKEN, _dispatch


FORM = Path(samples.__file__).with_name(samples.SAMPLES["native"])


@pytest.fixture
def client():
    session = ui.Session(str(FORM), allow_ocr=False)
    handler = ui.make_handler(session, TOKEN, PORT)

    def call(route, body, *, code=200, mime="application/json"):
        raw = body if isinstance(body, bytes) else json.dumps(body).encode()
        status, headers, result = _dispatch(handler, "POST", "/api/" + route, body=raw,
                                            headers={"X-Token": TOKEN, "Accept-Language": "en", "Content-Type": mime})
        assert status == code, result[:400]
        return (json.loads(result) if headers["content-type"].startswith("application/json") else result), headers

    try:
        yield call
    finally:
        session.close()


def upload(client, raw, fmt="csv"):
    info, _ = client("batch/upload?doc=1&format=" + fmt, raw)
    return info, {"sheet": info["sheet"], "mapping": info["mapping"]}


def build(client, config, count):
    run, _ = client("batch/start", config)
    key = {"sheet": config["sheet"], "run": run["run"]}
    assert run["count"] == count
    output = io.BytesIO()
    for index in range(count):
        chunk, headers = client("batch/next", key | {"index": index})
        assert int(headers["x-batch-done"]) == index + 1
        output.write(chunk)
    archive = ZipFile(output)
    summary, _ = client("batch/summary", key)
    assert summary == archive.read("summary.csv")
    records = list(csv.DictReader(io.StringIO(summary.decode("utf-8-sig"))))
    assert all(list(r) == ["row", "file", "status", "reason"] for r in records)
    return archive, records


@pytest.mark.parametrize(("fmt", "encoding", "separator"), [
    ("csv", "utf-8-sig", ","), ("csv", "cp949", ","), ("tsv", "utf-8", "\t"),
])
def test_names_overrides_previews_and_row_stream(client, fmt, encoding, separator):
    records = [
        ["성 명", "파일", "연락처", "금액", "생년월일"], ["가나다", "../CON", "01012345678", "101", "20010304"],
        ["라마바", "../con", "0212345678", "202", "20020405"], ["사아자", "가족", "01023456789", "303", "20030506"],
    ]
    data = io.StringIO(newline="")
    csv.writer(data, delimiter=separator).writerows(records)
    info, config = upload(client, data.getvalue().encode(encoding), fmt)
    assert info["count"] == 3 and info["mapping"] == ["p1-f01", "", "", "", "p1-f02"]
    config.update(mapping=["p1-f04", "", "p1-f03", "p1-f06", "p1-f05"],
                  formats=["", "", "phone", "amount", "date"], name_column=1)
    example, _ = client("batch/example", config)
    assert example["values"] == ["가나다", "", "010-1234-5678", "금 일백일원정", "2001. 3. 4."]
    assert not any(example["errors"])
    previews = [client("batch/preview", config | {"index": i, "page": 1})[0] for i in range(3)]
    assert [p["row"] for p in previews] == [2, 3, 4]
    archive, summary = build(client, config, 3)
    assert archive.namelist() == ["_CON.pdf", "_con-2.pdf", "가족.pdf", "summary.csv"]
    for index, item in enumerate(summary):
        assert item == {"row": str(index + 2), "file": str(index + 1), "status": "ok", "reason": ""}
        pdf = archive.read(archive.namelist()[index])
        assert pdf.startswith(FORM.read_bytes())
        with pymupdf.open(stream=pdf) as doc, pymupdf.open(FORM) as original:
            assert doc.version_count == original.version_count + 1
            assert doc[0].search_for(records[index + 1][0])
            assert records[index + 1][0] not in doc.get_xml_metadata()
            if index == 0:
                assert all(doc[0].search_for(v) for v in example["values"] if v)
                # The override chose the second name cell, below the first date row.
                assert doc[0].search_for("가나다")[0].y0 > doc[0].search_for("생년월일")[0].y0
            scale = min(2, 1080 / max(doc[0].rect.width, doc[0].rect.height))
            assert base64.b64decode(previews[index]["png"]) == doc[0].get_pixmap(matrix=pymupdf.Matrix(scale, scale)).tobytes("png")
    assert not any(v and v in str(summary) for row in records[1:] for v in row)


@pytest.mark.parametrize("fallback", [False, True], ids=["openpyxl", "worker-stdlib"])
def test_xlsx_first_sheet_dates_padding_and_formula_errors(client, monkeypatch, recwarn, fallback):
    xl = pytest.importorskip("openpyxl")
    book = xl.Workbook()
    s = book.active
    s.append(["성명", "생년월일", "주소"])
    s.append(["가나다", date(2004, 2, 29), 3])
    s["C2"].number_format = "00000"
    s.append(["민감수식", "=12+3", None])
    s.append(["빈주소", None, None])
    s.append(["날짜오류", 932938594, None])
    s["B5"].number_format = "yyyy-mm-dd"
    book.create_sheet().append(["ignored"])
    data = io.BytesIO()
    book.save(data)
    if fallback:
        monkeypatch.setitem(sys.modules, "openpyxl", None)
    info, config = upload(client, data.getvalue(), "xlsx")
    assert info["count"] == 4
    example, _ = client("batch/example", config)
    assert example["values"] == ["가나다", "2004-02-29", "00003"]
    bad, _ = client("batch/preview", config | {"page": 1, "index": 1})
    assert bad == {"row": 3, "reason": "invalid_cell"}
    archive, summary = build(client, config, 4)
    assert archive.namelist() == ["row-0002.pdf", "row-0004.pdf", "summary.csv"]
    assert [r["reason"] for r in summary] == ["", "invalid_cell", "", "invalid_cell"]
    assert "민감수식" not in str(summary)
    assert not any("932938594" in str(w.message) for w in recwarn)


def test_failed_rows_and_value_free_diagnostics(client, monkeypatch, capsys):
    data = '성명,날짜\n\n빈열\n비밀,2026-02-31\n인쇄실패,20260301\n정상,20260228\n"열린따옴표'
    _, config = upload(client, data.encode())
    config.update(mapping=["p1-f01", "p1-f02"], formats=["", "date"])
    original = ui.applicant.apply

    def failing(src, dst, ops):
        if ops[0].value == "인쇄실패":
            Path(dst).write_bytes(b"partial")
            raise ValueError("인쇄실패")
        return original(src, dst, ops)

    monkeypatch.setattr(ui.applicant, "apply", failing)
    archive, summary = build(client, config, 6)
    assert archive.namelist() == ["row-0006.pdf", "summary.csv"]
    assert [r["reason"] for r in summary] == ["empty_fields", "column_count", "invalid_format", "fill_failed", "", "invalid_record"]
    assert [r["file"] for r in summary] == ["", "", "", "", "1", ""]
    diagnostics = str(summary) + str(capsys.readouterr())
    assert all(v not in diagnostics for v in ["인쇄실패", "정상", "2026", "비밀", "빈열", "열린따옴표"])


def test_seal_in_same_revision_without_changing_current_draft(client):
    _, config = upload(client, "성명\nOne\nTwo\n".encode())
    photo, _ = client("seal?doc=1", FORM.with_name(samples.SEAL).read_bytes(), mime="image/jpeg")
    client("batch/mark", {"sheet": config["sheet"], "id": "p1-f10", "seal_id": photo["id"]})
    archive, _ = build(client, config | {"mark": True}, 2)
    for name in archive.namelist()[:-1]:
        pdf = archive.read(name)
        assert pdf.startswith(FORM.read_bytes())
        with pymupdf.open(stream=pdf) as doc, pymupdf.open(FORM) as src:
            assert doc.version_count == src.version_count + 1
            assert len(doc[0].get_images()) > len(src[0].get_images())
            assert doc[0].search_for("One" if name == "row-0002.pdf" else "Two")


def test_current_draft_seal_is_opt_in_and_draft_values_stay_private(client):
    client("value", {"id": "p1-f03", "value": "DraftSecret"})
    seal, _ = client("seal?doc=1", FORM.with_name(samples.SEAL).read_bytes(), mime="image/jpeg")
    client("stamp", {"id": "p1-f10", "seal_id": seal["id"]})
    info, config = upload(client, "성명\nKim".encode())
    assert info["has_seal"]
    for use in (False, True):
        archive, _ = build(client, config | {"mark": use}, 1)
        with pymupdf.open(stream=archive.read("row-0002.pdf")) as doc, pymupdf.open(FORM) as original:
            assert bool(len(doc[0].get_images()) - len(original[0].get_images())) == use
            assert not doc[0].search_for("DraftSecret") and doc[0].search_for("Kim")
            assert doc.version_count == original.version_count + 1


def test_invalid_inputs_stale_runs_and_large_roster(client):
    client("batch/upload?doc=1&format=csv", b"A,A\nx,y", code=400)
    client("batch/upload?doc=1&format=csv", b"A\n", code=400)
    client("batch/upload?doc=1&format=xlsx", b"INVALID", code=400)
    info, config = upload(client, ("성명\n" + "사람\n" * 501).encode())
    assert info["count"] == 501 and "사람" not in str(info)
    client("batch/preview", config | {"index": 3, "page": 1}, code=400)
    client("batch/start", config | {"mapping": ["missing"]}, code=400)
    first, _ = client("batch/start", config)
    second, _ = client("batch/start", config)
    client("batch/next", config | first | {"index": 0}, code=409)
    client("batch/next", config | second | {"index": 2}, code=409)
    client("batch/summary", config | second, code=400)
    client("sample", {"kind": "native"})
    client("batch/next", config | second | {"index": 0}, code=409)


def test_invalid_bytes_keep_neighboring_rows_and_reject_duplicate_mapping(client):
    data = "성명,주소\n가나다,서울\n".encode("cp949") + b"\xff,x\n" + "라마바,부산\n".encode("cp949")
    info, config = upload(client, data)
    assert info["count"] == 3
    client("batch/start", config | {"mapping": ["p1-f01", "p1-f01"]}, code=400)
    archive, rows = build(client, config, 3)
    assert [r["reason"] for r in rows] == ["", "invalid_cell", ""]
    assert archive.namelist() == ["row-0002.pdf", "row-0004.pdf", "summary.csv"]


def test_batch_host_token_and_upload_limits():
    session = ui.Session(str(FORM), max_upload_bytes=512)
    handler = ui.make_handler(session, TOKEN, PORT)
    try:
        path = "/api/batch/upload?doc=1&format=csv"
        for headers in ({"Host": "example.invalid", "X-Token": TOKEN}, {"X-Token": "wrong"}):
            assert _dispatch(handler, "POST", path, headers=headers, body=b"h\nv")[0] == 403
            assert _dispatch(handler, "POST", "/api/batch/next", headers=headers, body=b"{}")[0] == 403
        assert _dispatch(handler, "POST", path, headers={"X-Token": TOKEN}, body=b"x" * 513)[0] == 413
        assert _dispatch(handler, "GET", "/ui/batch.js")[0] == 200
    finally:
        session.close()


def test_scanned_template_paints_and_indexes_in_one_revision(client):
    form, _ = client("sample", {"kind": "scan"})
    source = FORM.with_name(samples.SAMPLES["scan"]).read_bytes()
    fid = form["fields"][0]["id"]
    sheet, _ = client(f"batch/upload?doc={form['doc_id']}&format=tsv", f"{fid}\n가나다\n라마바".encode())
    config = {"sheet": sheet["sheet"], "mapping": sheet["mapping"]}
    archive, _ = build(client, config, 2)
    for name, value in zip(archive.namelist(), ("가나다", "라마바")):
        pdf = archive.read(name)
        assert pdf.startswith(source)
        with pymupdf.open(stream=source) as original, pymupdf.open(stream=pdf) as doc:
            assert doc.version_count == original.version_count + 1 and doc[0].search_for(value)
            assert doc[0].get_pixmap().samples != original[0].get_pixmap().samples


def test_browser_batch_in_node_vm(tmp_path):
    """Opt in with an offline release built outside the checkout, e.g. in /tmp."""
    external = os.environ.get("PDF_PATCH_BATCH_VM_SITE")
    if not external or not shutil.which("node"):
        pytest.skip("Set PDF_PATCH_BATCH_VM_SITE to an external built site and install Node to run the worker")
    site = Path(external).resolve()
    assert not site.is_relative_to(Path(__file__).resolve().parents[1]), "Use a release outside the checkout"
    script = tmp_path / "batch-vm.mjs"
    script.write_text(_WORKER_TEST, encoding="utf-8")
    subprocess.run(["node", "--experimental-vm-modules", str(script), str(site), str(tmp_path)],
                   check=True, timeout=90, capture_output=False)
    with ZipFile(tmp_path / "copies.zip") as archive:
        assert archive.namelist() == ["가족.pdf", "가족-2.pdf", "summary.csv"]
        assert archive.read("summary.csv") == (tmp_path / "summary.csv").read_bytes()
        for name, value in zip(archive.namelist(), ["가나다", "라마바"]):
            pdf = archive.read(name)
            assert pdf.startswith(FORM.read_bytes())
            with pymupdf.open(stream=pdf) as doc:
                assert doc.version_count == 2 and doc[0].search_for(value)


_WORKER_TEST = r"""
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
const [site, output] = process.argv.slice(2);
const prefix = fs.readFileSync(path.join(site, 'index.html'), 'utf8').match(/src="\.\/(v\/\w+)\/app.mjs"/)[1];
const root = path.join(site, prefix);
const read = name => fs.readFileSync(path.join(root, name));
const base = new URL('https://worker.invalid/' + prefix + '/');
const channels = [];
class Channel extends MessageChannel {
  constructor() { super(); channels.push(this); }
}
const ctx = vm.createContext({ console, URL, Blob, Request, Response, TextEncoder, TextDecoder, atob, btoa,
  MessageChannel: Channel, setTimeout, clearTimeout, performance, location: new URL('worker.js', base),
  navigator: { userAgent: 'Node VM' }, crypto: globalThis.crypto,
  fetch() { throw Error('Unexpected fetch'); },
}, { codeGeneration: { strings: false, wasm: true } });
vm.runInContext('this.self=this; this.WorkerGlobalScope=class {static [Symbol.hasInstance](v){return v===self}}', ctx);
ctx.importScripts = url => {
  const script = url.slice(base.href.length);
  assert(url.startsWith(base.href) && ['runtime/pyodide.js', 'runtime/pyodide.asm.js'].includes(script));
  vm.runInContext(read(script).toString(), ctx);
};
vm.runInContext(read('worker.js').toString(), ctx);
let sequence = 0;
function call(message) {
  const id = ++sequence;
  return new Promise((resolve, reject) => {
    ctx.postMessage = data => {
      assert.equal(data.id, id);
      if (data.startup || data.analysis) return;
      if (data.error) reject(Error(data.error)); else resolve(data);
    };
    ctx.onmessage({ data: { id, ...message } });
  });
}
async function request(route, opts = {}) {
  const body = await new Response(opts.body).arrayBuffer();
  const res = await call({ op: 'request', path: route, method: 'POST', headers: opts.headers || {}, bytes: body });
  const response = new Response(res.bytes, { status: res.status, headers: res.headers });
  assert.equal(response.status, 200, response.ok ? '' : await response.text());
  return response;
}
const post = async (route, body) => (await request('/api/' + route, { body: JSON.stringify(body) })).json();
try {
  const manifest = JSON.parse(read('manifest.json'));
  const buffers = {};
  for (const [name, asset] of Object.entries(manifest.assets)) {
    if (asset.group === 'core' && !name.endsWith('.js')) buffers[name] = Uint8Array.from(read(name)).buffer;
  }
  await call({ op: 'boot', buffers, wheel: manifest.pymupdf });
  assert.throws(() => vm.runInContext('fetch()', ctx), /Network closed/);
  const doc = await post('sample', { kind: 'native' });

  // Exercise the shared panel's normal controls with the real worker as its only transport.
  class Element {
    children = []; value = ''; textContent = ''; dataset = {};
    replaceChildren(...children) { this.children = children; }
    append(...children) { this.children.push(...children); }
    setAttribute(name, value) { this[name] = value; }
    get lastElementChild() { return this.children.at(-1); }
  }
  const nodes = new Map();
  function el(id) {
    if (!nodes.has(id)) nodes.set(id, new Element());
    return nodes.get(id);
  }
  const document = { getElementById: el, createElement: () => new Element() };
  const page = vm.createContext({ document, Blob, Option: class { constructor(text, value) { Object.assign(this, {text, value}); } } });
  const panel = new vm.SourceTextModule(read('ui/batch.js').toString(), { context: page });
  await panel.link(() => { throw Error('Unexpected module'); });
  await panel.evaluate();
  const downloads = new Map();
  const batch = panel.namespace.createBatch({ t: key => key, info: () => doc, fieldName: f => f.label,
    action: fn => fn(), setStep() {}, recognizePages() {}, setStatus() {}, request, post, headers: {},
    uploadBytes: async (path, file) => (await request(path, {body: file})).json(),
    saveBlob: (blob, name) => downloads.set(name, blob) });
  batch.sync();
  el('batch-current').onclick();
  el('batch-paste').value = '성명\t파일\n가나다\t가족\n잘못된행\n라마바\t가족';
  await el('batch-read').onclick();
  assert.equal(el('batch-mapping').children.length, 2);
  assert.equal(el('batch-mapping').children[0].lastElementChild.textContent, '가나다');
  el('batch-name').onchange({target: {value: '1'}});
  await el('batch-next').onclick();
  assert.equal(el('batch-previews').children.length, 3);
  assert(el('batch-previews').children[0].lastElementChild.src.startsWith('data:image/png;base64,'));
  await el('batch-next').onclick();
  assert.equal(el('batch-progress').value, 3);
  el('batch-zip').onclick();
  el('batch-summary').onclick();
  for (const [name, blob] of downloads) {
    fs.writeFileSync(path.join(output, name === 'forms.zip' ? 'copies.zip' : name), new Uint8Array(await blob.arrayBuffer()));
  }
} finally {
  for (const {port1, port2} of channels) { port1.close(); port2.close(); }
}
"""
