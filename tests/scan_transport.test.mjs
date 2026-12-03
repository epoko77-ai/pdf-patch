import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import vm from 'node:vm';
import { pageDocument } from '../tools/wasm_site.mjs';

test('OCR preload, byte and model progress, and cancellation reach the page', async () => {
  const nodes = new Map();
  const document = Object.assign(new EventTarget(), {
    documentElement: { lang: 'en', dataset: {} }, head: { append() {} }, createElement: () => ({}),
    getElementById(id) {
      if (!nodes.has(id)) nodes.set(id, { dataset: {}, append() {}, removeAttribute() {} });
      return nodes.get(id);
    },
  });
  document.getElementById('catalogs').textContent = JSON.stringify({ en: {} });
  const stages = [];
  document.addEventListener('pdf-patch-ocr-progress', e => stages.push(structuredClone(e.detail)));
  const messages = [];
  let preloadId, editor;
  class Worker {
    constructor(url) {
      this.assets = url.pathname.endsWith('/assets.js');
      if (!this.assets) editor = this;
    }
    postMessage({ group, op, id }) {
      messages.push(group || op);
      if (this.assets) {
        if (group === 'ocr') this.onmessage({ data: { done: 23, total: 35 } });
        this.onmessage({ data: { buffers: {}, wheel: 'test' } });
      } else if (op === 'boot') this.onmessage({ data: { id } });
      else if (op === 'ocr-preload') preloadId = id;
      else if (op === 'ocr-cancel') this.onmessage({ data: { id: preloadId, canceled: true } });
    }
  }
  const context = vm.createContext({ window: {}, document, navigator: {}, Worker, performance, URL,
    CustomEvent: class extends Event {
      constructor(type, { detail }) { super(type); this.detail = detail; }
    }, setTimeout, clearTimeout });
  const ui = new vm.SourceTextModule('', { context });
  await ui.link(() => {});
  await ui.evaluate();
  const url = new URL('../web/app.mjs', import.meta.url);
  const app = new vm.SourceTextModule(await readFile(url, 'utf8'), { context,
    initializeImportMeta(meta) { meta.url = url.href; }, importModuleDynamically: () => ui });
  await app.link(() => {});
  await app.evaluate();

  const transport = context.window.pdfPatchTransport;
  transport.cancelOcrPreload();
  assert.deepEqual(messages, []);
  const preload = transport.preloadOcr();
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(messages, ['core', 'boot', 'ocr-preload']);
  await editor.onmessage({ data: { ocr: 'assets', port: { postMessage() {}, close() {} } } });
  await editor.onmessage({ data: { ocr: 'progress', progress: { stage: 'init', done: 1, total: 2 } } });
  assert.deepEqual(stages, [
    { stage: 'download', done: 0, total: 0 }, { stage: 'download', done: 23, total: 35 },
    { stage: 'init' }, { stage: 'init', done: 1, total: 2 },
  ]);
  assert.equal(nodes.get('load-meter').hidden, false);
  transport.cancelOcrPreload();
  assert.equal((await preload).canceled, true);
  assert.equal(messages.at(-1), 'ocr-cancel');
  assert.equal(nodes.get('load-meter').hidden, true);
  assert.equal(nodes.get('prepare-offline').disabled, false);
});

test('opening a two-page scan paints the first page and leaves analysis idle', async () => {
  const source = new URL('../src/pdf_patch/', import.meta.url);
  const read = file => readFile(new URL(file, source), 'utf8');
  const document = pageDocument((await read('ui.html')).replace('<div id="feedback">',
    '<div id="feedback">' + await readFile(new URL('../web/status.html', import.meta.url), 'utf8')));
  const messages = JSON.parse(await readFile(new URL('../web/messages.json', import.meta.url), 'utf8'));
  document.getElementById('catalogs').textContent = JSON.stringify({ en: {...JSON.parse(await read('locales/en.json')), ...messages.en} });
  const requests = [], images = [];
  const info = {
    loaded: true, uploaded: true, filename: 'two-page.pdf', pages: 2, sizes: [[400, 600], [400, 600]],
    doc_id: 1, version: 0, scanned_pages: [1, 2], ocr_pages: [1, 2], pending_pages: [2],
    allow_ocr: true, fields: [{id: 'p1-f01', page: 1, kind: 'cell', display_rect: [50, 50, 150, 80],
      rect: [50, 50, 150, 80], label: '', style: {}}], marked: [], prefilled: [], values: {}, erase: [], overrides: {},
  };
  const context = vm.createContext({
    document, URL, URLSearchParams, location: new URL('https://local.test/'), Event, setTimeout, clearTimeout,
    navigator: { language: 'en' }, CSS: { escape: s => s }, matchMedia: () => new EventTarget(),
    addEventListener() {}, scrollTo() {}, Option: class {
      constructor(text, value) { const el = document.createElement('option'); Object.assign(el, {text, value}); return el; }
    },
    pdfPatchTransport: {
      initialInfo: info, setImage: (_, path) => images.push(path), preloadOcr: () => requests.push('preload'),
      request: async path => {
        requests.push(path);
        return Response.json({...info, pending_pages: [], labels: {}});
      },
    },
  });
  context.window = context;
  async function load(url) {
    const mod = new vm.SourceTextModule(await readFile(url, 'utf8'), { context, identifier: url.href,
      importModuleDynamically: (specifier, parent) => load(new URL(specifier, parent.identifier)) });
    await mod.link(() => { throw Error('Unexpected static import'); });
    await mod.evaluate();
    return mod;
  }
  await load(new URL('ui_static/app.js', source));
  assert.equal(document.getElementById('doc-name').textContent, info.filename);
  assert.ok(images.some(url => url.startsWith('/api/page/1?')));
  await new Promise(resolve => setTimeout(resolve, 400)); // Cover deferred field and hover timers.
  assert.deepEqual(requests, []);
});
