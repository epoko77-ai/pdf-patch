'use strict';
let dispatch, started = false;
const base = new URL('./', self.location.href);
const assetURL = name => new URL(name, base).href;

function sealNetwork() {
  function closed() { throw Error('Network closed'); }
  Object.freeze(closed);
  for (const name of ['fetch', 'XMLHttpRequest', 'importScripts', 'WebSocket', 'EventSource', 'Worker']) {
    for (let target = self; target && target !== Object.prototype; target = Object.getPrototypeOf(target)) {
      if (target === self || Object.hasOwn(target, name)) {
        Object.defineProperty(target, name, { value: closed, writable: false, configurable: false });
      }
    }
  }
}

async function boot({ buffers, ocr, cacheName, wheel }) {
  if (started) throw Error('Worker already started');
  started = true;
  const runtime = assetURL('runtime/');
  const assets = new Map(Object.entries(buffers).map(([name, value]) => [assetURL(name), value]));
  self.fetch = async (input, options) => {
    const url = input instanceof Request ? input.url : String(input);
    const bytes = assets.get(url);
    if (!bytes || (options?.method ?? 'GET') !== 'GET') throw Error('Unexpected boot request');
    return new Response(bytes, { headers: { 'Content-Type': url.endsWith('.wasm')
      ? 'application/wasm' : 'application/octet-stream' } });
  };
  importScripts(assetURL('runtime/pyodide.js'));
  const py = await loadPyodide({ indexURL: runtime, env: { PDF_PATCH_FONT_DIRS: '/app/pdf_patch/assets/fonts' } });
  await py.loadPackage(['numpy', 'opencv-python', 'fonttools', 'pillow', 'micropip', runtime + wheel]);
  py.FS.mkdir('/app');
  py.unpackArchive(new Uint8Array(buffers['python.zip']), 'zip', { extractDir: '/app' });
  assets.clear();
  // Warm the same-origin JS module map before lockdown. No model bytes or ORT sessions yet.
  const ort = await import(assetURL('runtime/ort.wasm.min.mjs'));
  await import(assetURL('runtime/ort-wasm-simd-threaded.mjs'));
  const { createOCR } = await import(assetURL('ocr.mjs'));
  let engine;
  async function startOCR() {
    const names = ['runtime/ort-wasm-simd-threaded.wasm', 'models/PP-OCRv6_det_small.onnx',
      'models/korean_PP-OCRv5_rec_mobile.onnx'];
    const total = names.reduce((sum, name) => sum + ocr[name].size, 0);
    let done = 0;
    self.postMessage({ ocr: 'loading', done, total });
    const cache = cacheName && await caches.open(cacheName);
    const bytes = [];
    for (const name of names) {
      const response = cache ? await cache.match(assetURL(name)) : ocr[name].blob;
      if (!response) throw Error('Missing offline OCR asset');
      const data = new Uint8Array(await response.arrayBuffer());
      if (data.length !== ocr[name].size) throw Error('Incomplete offline OCR asset');
      bytes.push(data);
      done += data.length;
      self.postMessage({ ocr: 'loading', done, total });
    }
    const result = await createOCR(ort, runtime, ...bytes);
    for (const name of names) delete ocr[name].blob;
    self.postMessage({ ocr: 'ready' });
    return result;
  }
  self.run_ocr_model = async (name, array) => {
    if (!engine) engine = startOCR().catch(e => {
      engine = undefined;
      self.postMessage({ ocr: 'error' });
      throw e;
    });
    return (await engine).run(name, array);
  };
  dispatch = py.runPython("import sys; sys.path.insert(0, '/app'); import editor; editor.request");
  sealNetwork();
}

async function handle(message) {
  if (message.op === 'boot') {
    await boot(message);
    return {};
  }
  if (message.op !== 'request' || !dispatch) throw Error('Invalid worker operation');
  const { status, headers, body } = await dispatch(message.method, message.path,
    JSON.stringify(message.headers), new Uint8Array(message.bytes));
  return { status, headers, bytes: body.buffer };
}

let queue = Promise.resolve();
self.onmessage = ({ data }) => {
  queue = queue.then(async () => {
    try {
      const result = await handle(data);
      self.postMessage({ id: data.id, ...result }, result.bytes ? [result.bytes] : []);
    } catch (e) {
      self.postMessage({ id: data.id, error: String(e.message ?? e) });
    }
  });
};
