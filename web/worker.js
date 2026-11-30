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

async function boot({ buffers, wheel, id }) {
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
  self.postMessage({id, startup: {done: 1, total: 3}});
  await py.loadPackage(['numpy', 'opencv-python', 'fonttools', 'pillow', runtime + wheel]);
  self.postMessage({id, startup: {done: 2, total: 3}});
  py.FS.mkdir('/app');
  py.unpackArchive(new Uint8Array(buffers['python.zip']), 'zip', { extractDir: '/app' });
  assets.clear();
  let engine;
  async function startOCR() {
    const { port1, port2 } = new MessageChannel();
    const ready = new Promise((resolve, reject) => {
      port1.onmessage = ({ data }) => data.error ? reject(Error(data.error)) : resolve(data.buffers);
    });
    self.postMessage({ ocr: 'assets', port: port2 }, [port2]);
    let models;
    try { models = await ready; } finally { port1.close(); }
    const ort = await import(assetURL('runtime/ort.wasm.min.mjs'));
    const { createOCR } = await import(assetURL('ocr.mjs'));
    const result = await createOCR(ort, runtime, ...['runtime/ort-wasm-simd-threaded.wasm',
      'models/PP-OCRv6_det_small.onnx', 'models/korean_PP-OCRv5_rec_mobile.onnx']
      .map(name => new Uint8Array(models[name])));
    self.postMessage({ ocr: 'ready' });
    return result;
  }
  self.run_ocr_model = async (name, array, withScores = false) => {
    if (!engine) engine = startOCR().catch(e => {
      engine = undefined;
      self.postMessage({ ocr: 'error' });
      throw e;
    });
    return (await engine).run(name, array, withScores);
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
let activeRequest;
self.report_pdf_progress = (done, total) => {
  self.postMessage({ id: activeRequest, analysis: { done, total } });
};
self.onmessage = ({ data }) => {
  queue = queue.then(async () => {
    activeRequest = data.id;
    try {
      const result = await handle(data);
      self.postMessage({ id: data.id, ...result }, result.bytes ? [result.bytes] : []);
    } catch (e) {
      if (data.op === 'request' && ['/api/edit-text', '/api/words', '/api/read-region'].includes(data.path.split('?')[0])) {
        // Native/WASM failures can escape Python's handler entirely. Preserve the
        // HTTP contract so the open input can display the failure in its language.
        const memory = /out of memory|allocation|memory access/i.test(String(e.message ?? e));
        const message_ko = memory ? '페이지를 처리할 메모리가 부족합니다.' : '편집 요청을 처리하지 못했습니다.';
        const message_en = memory ? 'Insufficient memory to process the page.' : 'The edit request failed.';
        const korean = !String(data.headers?.['accept-language'] ?? data.headers?.['Accept-Language'] ?? 'ko').startsWith('en');
        const suggestion = korean ? 'PDF를 다시 열거나 데스크톱 버전을 사용하세요.' : 'Reopen the PDF or use the desktop edition.';
        const bytes = new TextEncoder().encode(JSON.stringify({ code: memory ? 'edit_memory' : 'edit_failed',
          message_ko, message_en, suggestion, error: (korean ? message_ko : message_en) + ' ' + suggestion })).buffer;
        self.postMessage({ id: data.id, status: 500, headers: { 'Content-Type': 'application/json' }, bytes }, [bytes]);
      } else {
        self.postMessage({ id: data.id, error: String(e.message ?? e) });
      }
    }
  });
};
