// Real browser-branch runtimes and HTTP handlers, using disk-backed boot assets only.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';
import { installSite, openPage, warmSite } from './wasm_site.mjs';

const site = path.resolve(process.argv[2]);
const release = fs.readFileSync(path.join(site, 'index.html'), 'utf8').match(/src="\.\/(v\/[a-f0-9]+)\/app\.mjs"/)?.[1];
assert(release, 'The built index is missing its versioned editor module');
const dir = path.join(site, release);
const base = 'https://pages.test/pdf-patch/' + release + '/';
const temporary = process.argv.includes('--temporary');
const warm = process.argv.includes('--offline');
assert(!(warm && temporary), 'Offline reload requires persistent storage');
const root = fileURLToPath(new URL('../', import.meta.url));
const scope = new URL('../../', base).href;
const offline = await installSite(site, scope, temporary);
const inventory = JSON.parse(fs.readFileSync(path.join(dir, 'manifest.json'))).assets;
const ocrURL = url => inventory[url.slice(base.length)]?.group === 'ocr';
const samples = path.join(root, 'src/pdf_patch/assets/samples');
const sourcePDF = fs.readFileSync(path.join(samples, 'mandate.pdf'));
if (warm) await warmSite(offline, base);
const beforeVisit = offline.requests.length;
const beforeAttempts = offline.attempts.length;
let readyRequests, readyAttempts, externalFetches = 0;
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
  assert(url.startsWith(base) && (readyRequests === undefined || ocrURL(url)), 'Unexpected script load ' + url);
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
    assert.equal(String(url), base + 'worker.js', 'Unexpected editor worker URL');
    context.importScripts(base + 'worker.js');
    context.postMessage = data => {
      if (data.id === this.bootId) {
        readyRequests = offline.requests.length;
        readyAttempts = offline.attempts.length;
      }
      if (data.ocr) progress.push(data);
      queueMicrotask(() => this.onmessage({ data }));
    };
  }
  postMessage(data, transfer) {
    if (data.op === 'boot') this.bootId = data.id;
    context.onmessage({ data: structuredClone(data, { transfer }) });
  }
  terminate() {}
}, temporary, sourcePDF, warm);
const bootMs = Math.round(performance.getEntriesByName('pdf-patch-ready')[0].startTime - start);
const revalidated = [scope + 'index.html', base + 'manifest.json'];
if (warm) assert.deepEqual(offline.attempts.slice(beforeAttempts, readyAttempts), revalidated,
  'Offline boot may check only the network-first index and manifest before using their cached copies');
assert(!offline.requests.slice(beforeVisit).some(ocrURL) && !scripts.some(name => ocrURL(base + name)), 'Early OCR transfer');
assert(!progress.length, 'Eager OCR initialization');
for (const key of ['fetch', 'XMLHttpRequest', 'importScripts']) {
  assert(vm.runInContext(`!Reflect.set(self, '${key}', () => {}) && !Reflect.deleteProperty(self, '${key}')`, context),
    'Worker allowed replacing or deleting ' + key);
  assert.throws(() => vm.runInContext(key + '()', context), /Network closed/, 'Worker did not block ' + key);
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

await page.openNativeSample();
const state = await api('info');
assert.equal(state.fields.length, 10, 'Unexpected number of native sample fields');
assert(!state.can_save_local, 'Browser sample exposed a local save path');
const sealPhoto = fs.readFileSync(path.join(samples, 'sample-seal.jpg'));
const entries = ['김하늘', '2000. 1. 2.', '서울'];
const sign = state.fields.find(f => f.kind === 'sign');
assert(sign, 'Native sample has no signature field');
for (const [i, value] of entries.entries()) {
  await page.fill(state.fields[i].id, value);
}
// The native sample's first section heading and the blank paper below its signature.
await page.typeOnPaper(85, 167, '위임하는', '위임한');
await page.typeOnPaper(64, 740, '', '추가 메모');
const output = await page.sealAndDownload(sign.id, sealPhoto);
const { marked } = await api('info');
assert.deepEqual(marked, [sign.id], 'The seal was not applied to the signature field');
assert(output.subarray(0, sourcePDF.length).equals(sourcePDF), 'Download changed the original PDF prefix');
py.FS.writeFile('/tmp/result.pdf', output);
py.runPython(`
from pathlib import Path
import pymupdf
from pdf_patch import overlay
src = Path('/app/pdf_patch/assets/samples/mandate.pdf')
with pymupdf.open(src) as orig, pymupdf.open('/tmp/result.pdf') as result:
    assert result.version_count == orig.version_count + 1, 'Combined download must append exactly one revision'
    for value in ['김하늘', '2000. 1. 2.', '서울', '위임한', '추가 메모']:
        assert result[0].search_for(value), f'Missing text in combined download: {value}'
    assert result[0].search_for('위임한', clip=(55, 152, 150, 182)), 'Printed edit missed the section heading'
    assert result[0].search_for('추가 메모', clip=(54, 715, 260, 765)), 'Blank insertion missed the click location'
    assert not result[0].search_for('위임하는'), 'Download retained the replaced heading'
    assert len(result[0].get_images()) > len(orig[0].get_images()), 'Download is missing the seal image'
`);
assert.equal((await request('/api/profile/match', { method: 'POST' })).status, 404, 'Browser exposed profile matching');
assert.equal((await request('/api/save', { method: 'POST' })).status, 404, 'Browser exposed filesystem save');
assert((await api('page/1')).subarray(0, 4).equals(Buffer.from([137, 80, 78, 71])), 'Expected a PNG page preview');

async function issueAndFill(kind) {
  const form = await api('sample', { kind });
  // A scanned first page offers its fields after the first paint, as the app does (FIXR35).
  const field = (form.fields.length ? form.fields
    : (await api('analyze-page', { doc_id: form.doc_id, page: 1 })).fields.filter(f => f.page === 1))[0];
  const issued = await api('publish', { issuer: 'Demo', fields: [
    { id: field.id, name: 'Name', kind: 'text', role: 'applicant', required: true },
  ] });
  await api('upload', await api('published?id=' + issued.publication), 'application/pdf');
  await api('value', { id: field.id, value: entries[0] });
  return await api('download');
}
await page.openReceipt();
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
  assert.equal(result.status, expected, 'Unexpected native receipt status');
  if (expected === 'failed') assert(result.regions.length && result.violations.some(v => v.code === 'outside_edit'),
    'Tampering outside the field was not localized');
  assert((await api('submission-page/1?id=' + sub.submission)).subarray(1, 4).equals(Buffer.from('PNG')),
    'Expected a PNG submission preview');
  await page.verify(pdf, expected === 'pass' ? 'PASS' : 'FAIL');
  receipts.push({ sub, result });
}

assert(!progress.length, 'Native form processing initialized OCR');
const scan = await api('sample', { kind: 'scan' });
assert.deepEqual(scan.ocr_pages, [1], 'The scan sample must offer labels for page one');
// Fields on a scanned first page are found after the first paint, as the app does (FIXR35).
const scanFields = (await api('analyze-page', { doc_id: scan.doc_id, page: 1 })).fields.filter(f => f.page === 1);
assert(scanFields.length, 'The scan sample has no fields on page one');
assert.equal((await request('/api/ocr', { method: 'POST',
  body: JSON.stringify({ doc_id: scan.doc_id - 1, page: 1 }) })).status, 400, 'OCR accepted a stale document ID');
assert.equal(progress.length, 0, 'A stale OCR request initialized the engine');
const nativeFetches = offline.attempts.length - readyAttempts;
assert.equal(nativeFetches, 0, 'Native editing or a stale OCR request used the network');
const labels = await api('ocr', { doc_id: scan.doc_id, page: 1 });
assert.equal(labels.labels[scanFields[0].id], '성명', 'OCR did not recognize the name label');
const ocrTransfers = offline.requests.slice(readyRequests);
assert.deepEqual(ocrTransfers.sort(), warm ? [] : Object.keys(inventory)
  .map(name => base + name).filter(ocrURL).sort(), 'Unexpected lazy OCR transfers');
assert.deepEqual(offline.attempts.slice(readyAttempts).sort(), ocrTransfers, 'OCR attempted an extra network request');
if (warm) assert.equal(offline.requests.length, beforeVisit, 'The offline reload used the network');
assert.equal(page.offline(), temporary ? 'web.temporary' : 'web.offline', 'Wrong offline status after OCR loaded');
if (!temporary) {
  offline.disconnect();
  const beforeProbe = offline.attempts.length;
  for (const name of [...Object.keys(inventory), 'manifest.json']) {
    assert((await offline.get(base + name)).ok, 'Offline release is missing ' + name);
  }
  assert((await offline.get(scope, 'navigate')).ok, 'Offline navigation failed');
  assert.deepEqual(offline.attempts.slice(beforeProbe), [base + 'manifest.json', scope + 'index.html'],
    'The offline cache probe attempted to fetch a versioned asset');
}
const fullLoadAttempts = offline.attempts.length;
const scanPDF = await issueAndFill('scan');
assert((await api('verify', await api('submission', scanPDF, 'application/pdf'))).ok, 'Issued scan failed verification');
const previous = (await api('info')).doc_id;
const reopened = await api('upload', scanPDF, 'application/pdf');
assert(reopened.can_resume && reopened.prefilled.length === 1 && reopened.doc_id === previous + 1,
  'Reopening the filled scan must offer its one prefilled field in a new session');
assert.deepEqual((await api('check', {})).issues, [], 'Reopened scan failed the pre-download check');
assert.equal(progress.filter(event => event.ocr === 'ready').length, 1, 'Expected one OCR initialization');
assert(page.loaderEvents.some(event => event.done > 0 && event.done === event.total), 'Missing completed asset progress');
assert.equal(offline.requests.length, readyRequests + ocrTransfers.length, 'Network used after full load');
const postLoadFetches = offline.attempts.length - fullLoadAttempts;
assert.equal(postLoadFetches, 0, 'Offline scan processing attempted a network request');
assert(!offline.attempts.some(url => /private|submission|\/api\//.test(url)), 'Private data reached the network');
assert.equal(externalFetches, 0, 'Editor worker used native fetch');
assert.equal(page.nativeFetches(), 0, 'The editor page used native fetch');
const sizes = { shell: 0, core: 0, ocr: 0 };
for (const { group, size } of Object.values(inventory)) sizes[group] += size;
for (const file of [path.join(site, 'index.html'), path.join(site, 'sw.js'), path.join(dir, 'manifest.json')]) {
  sizes.shell += fs.statSync(file).size;
}
if (!warm && !temporary) {
  // Install caches both files. Navigation and the core loader each revalidate their network-first URL.
  const shellURLs = [scope + 'sw.js', scope + 'index.html', base + 'manifest.json'];
  const editorURLs = Object.keys(inventory).map(name => base + name).filter(url => !ocrURL(url));
  const coldURLs = offline.requests.slice(0, readyRequests);
  assert.deepEqual(coldURLs.sort(), [...shellURLs, ...editorURLs, ...revalidated].sort(), 'Missing or duplicate cold transfer');
  const byteCount = urls => urls.reduce((sum, url) => sum + fs.statSync(path.join(site, url.slice(scope.length))).size, 0);
  assert.equal(byteCount(coldURLs) - byteCount(revalidated), sizes.shell + sizes.core,
    'Cold transfer sizes do not match the release inventory');
}
console.log(JSON.stringify({ offline_ready: !temporary, release_files: Object.keys(inventory).length + 3,
  shell_bytes: sizes.shell, through_editor_bytes: sizes.shell + sizes.core, ocr_bytes: sizes.ocr,
  total_bytes: sizes.shell + sizes.core + sizes.ocr, boot_ms: bootMs,
  lazy_asset_requests: ocrTransfers.map(url => url.slice(base.length)),
  source_bytes: sourcePDF.length, download_bytes: output.length,
  appended_revisions: 1, entries: entries.length, printed_edits: 1, blank_insertions: 1, seals: marked.length,
  receipts: receipts.map(r => r.result.status),
  scan_labels: Object.keys(labels.labels).length, scan_verification: 'pass',
  native_edit_network_fetches: nativeFetches, editor_worker_native_fetches: externalFetches,
  post_full_load_network_fetches: postLoadFetches,
  scripts, offline_reload: warm }, null, 2));
for (const { port1, port2 } of channels) { port1.close(); port2.close(); }
