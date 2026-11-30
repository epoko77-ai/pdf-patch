import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import vm from 'node:vm';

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
