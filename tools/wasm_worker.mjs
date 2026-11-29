// Real browser-branch runtimes and HTTP handlers, using disk-backed boot assets only.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';
import { installSite, openPage, warmSite } from './wasm_site.mjs';

const site = path.resolve(process.argv[2]);
const release = fs.readFileSync(path.join(site, 'index.html'), 'utf8').match(/src="\.\/(v\/[a-f0-9]+)\/app\.mjs"/)[1];
const dir = path.join(site, release);
const base = 'https://pages.test/pdf-patch/' + release + '/';
const temporary = process.argv.includes('--temporary');
const warm = process.argv.includes('--offline');
assert(!(warm && temporary));
const root = fileURLToPath(new URL('../', import.meta.url));
const scope = new URL('../../', base).href;
const offline = await installSite(site, scope, temporary);
const inventory = JSON.parse(fs.readFileSync(path.join(dir, 'manifest.json'))).assets;
const ocrURL = url => inventory[url.slice(base.length)]?.group === 'ocr';
const samples = path.join(root, 'src/pdf_patch/assets/samples');
const sourcePDF = fs.readFileSync(path.join(samples, 'mandate.pdf'));
if (warm) await warmSite(offline, base);
const beforeVisit = offline.requests.length;
let processing = false, externalFetches = 0;
const scripts = [], progress = [];
// Closing a browser worker also closes Pyodide's internal scheduling channel.
const channels = [];
class WorkerChannel extends MessageChannel {
  constructor() { super(); channels.push(this); }
}
const context = vm.createContext({
  console, atob, btoa, URL, Blob, Request, Response, TextEncoder, TextDecoder, MessageChannel: WorkerChannel, setTimeout, clearTimeout, performance,
  caches: offline.caches, crypto: globalThis.crypto, navigator: { userAgent: 'VM worker test' }, location: new URL('worker.js', base),
  fetch() { externalFetches++; throw Error('Unexpected native fetch'); },
}, { codeGeneration: { strings: false, wasm: true } });
vm.runInContext(`
  this.self = this;
  this.WorkerGlobalScope = class { static [Symbol.hasInstance](obj) { return obj === self; } };
`, context);

function source(url) {
  assert(url.startsWith(base) && (!processing || ocrURL(url)), 'Unexpected script load ' + url);
  scripts.push(url.slice(base.length));
  return offline.script(url);
}
const modules = new Map();
async function importModule(url) {
  if (modules.has(url)) return modules.get(url);
  const mod = new vm.SourceTextModule(source(url), { context, identifier: url,
    initializeImportMeta(meta) { meta.url = url; }, importModuleDynamically: importModule });
  modules.set(url, mod);
  await mod.link((relative, from) => importModule(new URL(relative, from.identifier).href));
  await mod.evaluate();
  return mod;
}
context.importScripts = (...urls) => {
  for (const url of urls) new vm.Script(source(url), { filename: url, importModuleDynamically: importModule })
    .runInContext(context);
};
let py;
const loadRuntime = context.importScripts;
context.importScripts = (...urls) => {
  loadRuntime(...urls);
  if (urls.includes(base + 'runtime/pyodide.js')) {
    const load = context.loadPyodide;
    context.loadPyodide = async options => (py = await load(options));
  }
};
const start = performance.now();
const page = await openPage(offline, scope, base, class Worker {
  constructor(url) {
    assert.equal(String(url), base + 'worker.js');
    context.importScripts(base + 'worker.js');
    context.postMessage = data => {
      if (data.ocr) progress.push(data);
      queueMicrotask(() => this.onmessage({ data }));
    };
  }
  postMessage(data, transfer) {
    context.onmessage({ data: structuredClone(data, { transfer }) });
  }
  terminate() {}
}, temporary, sourcePDF, warm);
const bootMs = Math.round(performance.getEntriesByName('pdf-patch-ready')[0].startTime - start);
const readyRequests = offline.requests.length;
assert(!offline.requests.slice(beforeVisit).some(ocrURL) && !scripts.some(name => ocrURL(base + name)), 'Early OCR transfer');
processing = true;
assert(!progress.length, 'Eager OCR initialization');
for (const key of ['fetch', 'XMLHttpRequest', 'importScripts']) {
  assert(vm.runInContext(`!Reflect.set(self, '${key}', () => {}) && !Reflect.deleteProperty(self, '${key}')`, context));
  assert.throws(() => vm.runInContext(key + '()', context), /Network closed/);
}
const request = page.request;
async function api(route, body, mime) {
  const response = await request('/api/' + route, body === undefined ? {} : {
    method: 'POST', headers: { 'Content-Type': mime || 'application/json' }, body: mime ? body : JSON.stringify(body),
  });
  if (!response.ok) throw Error(route + ' ' + response.status + ' ' + await response.text());
  return response.headers.get('Content-Type').startsWith('application/json') ? response.json()
    : Buffer.from(await response.arrayBuffer());
}

let state = await api('sample', { kind: 'native' });
assert.equal(state.fields.length, 10);
assert(!state.can_save_local);
const sealPhoto = fs.readFileSync(path.join(samples, 'sample-seal.jpg'));
const entries = ['김하늘', '2000. 1. 2.', '서울'];
const sign = state.fields.find(f => f.kind === 'sign');
for (const [i, value] of entries.entries()) {
  state = await api('value', { id: state.fields[i].id, value, doc_id: state.doc_id, version: state.version });
}
const seal = await api('seal?doc=' + state.doc_id, sealPhoto, 'image/jpeg');
state = await api('stamp', { id: sign.id, seal_id: seal.id });
assert.deepEqual(state.marked, [sign.id]);
const output = await api('download');
assert(output.subarray(0, sourcePDF.length).equals(sourcePDF));
py.FS.writeFile('/tmp/result.pdf', output);
py.runPython(`
from pathlib import Path
import pymupdf
from pdf_patch import overlay
src = Path('/app/pdf_patch/assets/samples/mandate.pdf')
with pymupdf.open(src) as orig, pymupdf.open('/tmp/result.pdf') as result:
    assert result.version_count == orig.version_count + 1
    assert all(result[0].search_for(v) for v in ['김하늘', '2000. 1. 2.', '서울'])
    assert len(result[0].get_images()) > len(orig[0].get_images())
`);
assert.equal((await request('/api/profile/match', { method: 'POST' })).status, 404);
assert.equal((await request('/api/save', { method: 'POST' })).status, 404);
assert((await api('page/1')).subarray(0, 4).equals(Buffer.from([137, 80, 78, 71])));

async function issueAndFill(kind) {
  const form = await api('sample', { kind });
  const field = form.fields[0];
  const issued = await api('publish', { issuer: 'Demo', fields: [
    { id: field.id, name: 'Name', kind: 'text', role: 'applicant', required: true },
  ] });
  await api('upload', await api('published?id=' + issued.publication), 'application/pdf');
  await api('value', { id: field.id, value: entries[0] });
  return await api('download');
}
const good = await issueAndFill('native');
py.FS.writeFile('/tmp/good.pdf', good);
py.runPython(`
with overlay.open_copy('/tmp/good.pdf', '/tmp/changed.pdf') as doc:
    doc[0].draw_rect((4, 4, 30, 20), fill=(0, 0, 0))
    overlay.save_incremental(doc)
`);
const bad = py.FS.readFile('/tmp/changed.pdf');
const receipts = [];
for (const [pdf, expected] of [[good, 'pass'], [bad, 'failed']]) {
  const sub = await api('submission', pdf, 'application/pdf');
  const result = await api('verify', sub);
  assert.equal(result.status, expected);
  if (expected === 'failed') assert(result.regions.length && result.violations.some(v => v.code === 'outside_edit'));
  assert((await api('submission-page/1?id=' + sub.submission)).subarray(1, 4).equals(Buffer.from('PNG')));
  await page.verify(pdf, expected === 'pass' ? 'PASS' : 'FAIL');
  receipts.push({ sub, result });
}

assert(!progress.length);
const scan = await api('sample', { kind: 'scan' });
assert.deepEqual(scan.ocr_pages, [1]);
assert.equal((await request('/api/ocr', { method: 'POST',
  body: JSON.stringify({ doc_id: scan.doc_id - 1, page: 1 }) })).status, 400);
assert.equal(progress.length, 0);
assert.equal(offline.requests.length, readyRequests, 'Native editing or a stale OCR request used the network');
const labels = await api('ocr', { doc_id: scan.doc_id, page: 1 });
assert.equal(labels.labels[scan.fields[0].id], '성명');
const ocrTransfers = offline.requests.slice(readyRequests);
assert.deepEqual(ocrTransfers.sort(), warm ? [] : Object.keys(inventory)
  .map(name => base + name).filter(ocrURL).sort());
if (warm) assert.equal(offline.requests.length, beforeVisit);
assert.equal(page.offline(), temporary ? 'web.temporary' : 'web.offline');
if (!temporary) {
  offline.disconnect();
  for (const name of [...Object.keys(inventory), 'manifest.json']) assert((await offline.get(base + name)).ok);
  assert((await offline.get(scope, 'navigate')).ok);
}
const scanPDF = await issueAndFill('scan');
assert((await api('verify', await api('submission', scanPDF, 'application/pdf'))).ok);
const previous = (await api('info')).doc_id;
const reopened = await api('upload', scanPDF, 'application/pdf');
assert(reopened.can_resume && reopened.prefilled.length === 1 && reopened.doc_id === previous + 1);
assert.deepEqual((await api('check', {})).issues, []);
assert.equal(progress.filter(event => event.ocr === 'ready').length, 1);
assert(page.loaderEvents.some(event => event.done > 0 && event.done === event.total));
assert.equal(offline.requests.length, readyRequests + ocrTransfers.length);
assert(!offline.requests.some(url => /private|submission|\/api\//.test(url)));
assert.equal(externalFetches, 0);
const sizes = { shell: 0, core: 0, ocr: 0 };
for (const { group, size } of Object.values(inventory)) sizes[group] += size;
for (const file of [path.join(site, 'index.html'), path.join(site, 'sw.js'), path.join(dir, 'manifest.json')]) {
  sizes.shell += fs.statSync(file).size;
}
if (!warm && !temporary) {
  const transferred = offline.requests.slice(0, readyRequests).reduce((sum, url) =>
    sum + fs.statSync(path.join(site, url.slice(scope.length))).size, 0);
  assert.equal(transferred, sizes.shell + sizes.core, 'A cold transfer was missing or duplicated');
}
console.log(JSON.stringify({ offline_ready: !temporary, release_files: Object.keys(inventory).length + 3,
  shell_bytes: sizes.shell, through_editor_bytes: sizes.shell + sizes.core, ocr_bytes: sizes.ocr,
  total_bytes: sizes.shell + sizes.core + sizes.ocr, boot_ms: bootMs,
  lazy_asset_requests: ocrTransfers.map(url => url.slice(base.length)),
  source_bytes: sourcePDF.length, download_bytes: output.length,
  appended_revisions: 1, entries: entries.length, seals: state.marked.length, receipts: receipts.map(r => r.result.status),
  scan_labels: Object.keys(labels.labels).length, scan_verification: 'pass',
  native_edit_network_fetches: 0, editor_worker_native_fetches: externalFetches, post_full_load_network_fetches: 0,
  scripts, offline_reload: warm }, null, 2));
for (const { port1, port2 } of channels) { port1.close(); port2.close(); }
