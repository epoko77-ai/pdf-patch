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
  let engine, ocrSubscribed = false, ocrWanted = false, ocrActiveCalls = 0;
  function emitOcrProgress(info) {
    if (!ocrSubscribed && ocrActiveCalls === 0) return;
    self.postMessage({ ocr: 'progress', progress: info });
  }
  self.report_ocr_progress = (stage, done = 0, total = 0) => {
    emitOcrProgress({ stage: String(stage || 'reading'), done: Number(done) || 0, total: Number(total) || 0 });
  };
  async function startOCR() {
    const { port1, port2 } = new MessageChannel();
    const ready = new Promise((resolve, reject) => {
      port1.onmessage = ({ data }) => data.error ? reject(Error(data.error)) : resolve(data.buffers);
    });
    self.postMessage({ ocr: 'assets', port: port2 }, [port2]);
    let models;
    try { models = await ready; } finally { port1.close(); }
    if (!ocrWanted && ocrActiveCalls === 0) {
      throw Object.assign(Error('OCR preload canceled'), { canceled: true });
    }
    const ort = await import(assetURL('runtime/ort.wasm.min.mjs'));
    const { createOCR } = await import(assetURL('ocr.mjs'));
    const result = await createOCR(ort, runtime, ...['runtime/ort-wasm-simd-threaded.wasm',
      'models/PP-OCRv6_det_small.onnx', 'models/korean_PP-OCRv5_rec_mobile.onnx']
      .map(name => new Uint8Array(models[name])), emitOcrProgress);
    if (!ocrWanted && ocrActiveCalls === 0) {
      await result.dispose?.();
      throw Object.assign(Error('OCR preload canceled'), { canceled: true });
    }
    self.postMessage({ ocr: 'ready' });
    return result;
  }
  function ensureOCR() {
    if (!engine) engine = startOCR().catch(e => {
      engine = undefined;
      if (!e?.canceled) self.postMessage({ ocr: 'error' });
      throw e;
    });
    return engine;
  }
  self._preloadOCR = () => {
    ocrSubscribed = true;
    ocrWanted = true;
    return ensureOCR().then(() => ({ ready: true }), e => {
      if (e?.canceled) return { canceled: true };
      throw e;
    });
  };
  self._cancelOCRPreload = () => {
    ocrWanted = false;
  };
  self.run_ocr_model = async (name, array, withScores = false, withSpans = false) => {
    ocrSubscribed = true;
    ocrActiveCalls++;
    try {
      return await (await ensureOCR()).run(name, array, withScores, withSpans);
    } finally {
      ocrActiveCalls--;
    }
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

const highQueue = [];
const lowQueue = [];
let running = false;
let activeRequest;
let activeData = null;
let activeIsBackground = false;
let activePrefetchSuperseded = false;
let docEpoch = 0;
let editEpoch = 0;
self.report_pdf_progress = (done, total) => {
  self.postMessage({ id: activeRequest, analysis: { done, total } });
};
// Yield between optical passes so a newer click, Escape or revision can retire
// a running measurement before another full-resolution decode.
self.style_superseded = () => highQueue.some(data => isDocumentSwitch(data) || isMutatingRequest(data) ||
  cancelsStyle(data, activeData)) || lowQueue.some(data => data.path === '/api/line-style');
function cancelsStyle(data, active) {
  if (data.path !== '/api/cancel-line-style' || active?.path !== '/api/line-style') return false;
  try {
    const body = m => JSON.parse(new TextDecoder().decode(m.bytes));
    const cancel = body(data), click = body(active);
    return cancel.doc_id === click.doc_id && cancel.version === click.version && cancel.request_id === click.request_id;
  } catch { return false; }
}
self.ocr_is_background = () => activeIsBackground;
self.ocr_should_preempt = () => activeIsBackground && (highQueue.length > 0 || activePrefetchSuperseded);
self.yield_worker_turn = () => new Promise(resolve => setTimeout(resolve, 0));

function isWordsPrefetch(data) {
  if (data.op !== 'request' || typeof data.path !== 'string') return false;
  const [route, query = ''] = data.path.split('?');
  return route === '/api/words' && /(?:^|&)prefetch=1(?:&|$)/.test(query);
}

function isHoverPrefetch(data) {
  if (!isWordsPrefetch(data)) return false;
  const query = data.path.split('?')[1] || '';
  return /(?:^|&)hover=1(?:&|$)/.test(query);
}

function requestPageNumber(data) {
  if (!data?.bytes) return null;
  try {
    const view = data.bytes instanceof Uint8Array ? data.bytes : new Uint8Array(data.bytes);
    const parsed = JSON.parse(new TextDecoder().decode(view));
    return typeof parsed?.page === 'number' ? parsed.page : null;
  } catch {
    return null;
  }
}

function prioritizeHoverPrefetch(hoverReq) {
  const hoverPage = requestPageNumber(hoverReq);
  if (hoverPage === null) return;
  for (let i = lowQueue.length - 1; i >= 0; i--) {
    if (isWordsPrefetch(lowQueue[i])) {
      const [stale] = lowQueue.splice(i, 1);
      replyStalePrefetch(stale);
    }
  }
  if (activeIsBackground && activeData && isWordsPrefetch(activeData) && requestPageNumber(activeData) !== hoverPage) {
    activePrefetchSuperseded = true;
  }
}

function isBackgroundRequest(data) {
  if (data.op !== 'request' || typeof data.path !== 'string') return false;
  const route = data.path.split('?')[0];
  if (route === '/api/line-style' || route === '/api/analyze-page' || route === '/api/ocr' || route.startsWith('/api/thumb/')) return true;
  return isWordsPrefetch(data);
}

function isMutatingRequest(data) {
  if (data.op !== 'request' || data.method !== 'POST' || typeof data.path !== 'string') return false;
  const route = data.path.split('?')[0];
  return [
    '/api/edit-text', '/api/blank', '/api/value', '/api/style', '/api/stamp',
    '/api/free', '/api/resize', '/api/delete', '/api/undo', '/api/redo',
    '/api/recipe', '/api/profile/apply', '/api/resume',
  ].includes(route);
}

function isDocumentSwitch(data) {
  if (data.op !== 'request' || typeof data.path !== 'string') return false;
  const route = data.path.split('?')[0];
  return route === '/api/upload' || route === '/api/sample';
}

function replyStale(stale) {
  const bytes = new TextEncoder().encode(JSON.stringify({ error: 'Document changed', code: 'edit_stale' })).buffer;
  self.postMessage({ id: stale.id, status: 409, headers: { 'Content-Type': 'application/json' }, bytes }, [bytes]);
}

function replyStalePrefetch(stale) {
  const bytes = new TextEncoder().encode(JSON.stringify({ words: [], stale: true })).buffer;
  self.postMessage({ id: stale.id, status: 200, headers: { 'Content-Type': 'application/json' }, bytes }, [bytes]);
}

function dropStaleBackground() {
  while (lowQueue.length) {
    replyStale(lowQueue.shift());
  }
}

function dropStalePrefetch() {
  for (let i = lowQueue.length - 1; i >= 0; i--) {
    if (isWordsPrefetch(lowQueue[i])) {
      const [stale] = lowQueue.splice(i, 1);
      replyStalePrefetch(stale);
    }
  }
}

async function pumpQueue() {
  if (running) return;
  running = true;
  try {
    while (highQueue.length || lowQueue.length) {
      const fromHigh = highQueue.length > 0;
      const data = fromHigh ? highQueue.shift() : lowQueue.shift();
      const startEpoch = docEpoch;
      const startEditEpoch = editEpoch;
      activeRequest = data.id;
      activeData = data;
      activeIsBackground = !fromHigh;
      activePrefetchSuperseded = false;
      try {
        const result = await handle(data);
        if (data.path === '/api/line-style' && result.status === 409 && startEpoch === docEpoch &&
            highQueue.length && !self.style_superseded()) {
          lowQueue.unshift(data);
          continue;
        }
        if (fromHigh && isMutatingRequest(data) && result.status >= 200 && result.status < 300) {
          editEpoch++;
          dropStalePrefetch();
        }
        self.postMessage({ id: data.id, ...result }, result.bytes ? [result.bytes] : []);
      } catch (e) {
        if (!fromHigh && /OCRPreempted/i.test(String(e?.message ?? e))) {
          // An interactive request arrived during background page OCR: pause this
          // background job immediately (or drop it if a new document, edit, or hover superseded it).
          if (startEpoch !== docEpoch) {
            replyStale(data);
          } else if (isWordsPrefetch(data) && (startEditEpoch !== editEpoch || activePrefetchSuperseded)) {
            replyStalePrefetch(data);
          } else {
            lowQueue.unshift(data);
          }
          continue;
        }
        if (data.op === 'request' && ['/api/edit-text', '/api/blank', '/api/line-style', '/api/words', '/api/read-region'].includes(data.path.split('?')[0])) {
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
      } finally {
        activeData = null;
        activeIsBackground = false;
        activePrefetchSuperseded = false;
      }
    }
  } finally {
    activeData = null;
    activeIsBackground = false;
    activePrefetchSuperseded = false;
    running = false;
  }
}

self.onmessage = ({ data }) => {
  // Background OCR preload and cancellation run outside the serialized Python queue
  // so interactive clicks, previews, and downloads are never blocked.
  if (data.op === 'ocr-preload') {
    if (!self._preloadOCR) {
      self.postMessage({ id: data.id, error: 'Worker not started' });
      return;
    }
    self._preloadOCR().then(
      res => self.postMessage({ id: data.id, ...res }),
      e => self.postMessage({ id: data.id, error: String(e.message ?? e) }),
    );
    return;
  }
  if (data.op === 'ocr-cancel') {
    self._cancelOCRPreload?.();
    if (data.id !== undefined) self.postMessage({ id: data.id, canceled: true });
    return;
  }
  if (data.path === '/api/cancel-line-style' || data.path === '/api/line-style') {
    for (let i = lowQueue.length - 1; i >= 0; i--) {
      if (lowQueue[i].path === '/api/line-style' &&
          (data.path === '/api/line-style' || cancelsStyle(data, lowQueue[i]))) {
        replyStale(lowQueue.splice(i, 1)[0]);
      }
    }
  }
  if (isDocumentSwitch(data)) {
    docEpoch++;
    editEpoch = 0;
    dropStaleBackground();
  }
  if (isHoverPrefetch(data)) {
    prioritizeHoverPrefetch(data);
    lowQueue.unshift(data);
  } else if (data.path === '/api/line-style') lowQueue.unshift(data);
  else if (isBackgroundRequest(data)) lowQueue.push(data);
  else highQueue.push(data);
  pumpQueue();
};
