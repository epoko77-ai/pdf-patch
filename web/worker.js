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
  // Only a catalog file name leaves the worker; the page fetches that one free face from this site.
  self.fetch_font = name => new Promise((resolve, reject) => {
    if (!/^[A-Za-z0-9]+-[0-9]{3}\.ttf$/.test(name)) { reject(Error('Invalid font name')); return; }
    const { port1, port2 } = new MessageChannel();
    port1.onmessage = ({ data }) => {
      port1.close();
      if (data.error) reject(Error(data.error)); else resolve(new Uint8Array(data.bytes));
    };
    self.postMessage({ font: name, port: port2 }, [port2]);
  });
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
// Warming a page yields to every other request, foreground or background.
self.ocr_should_preempt = () => activeIsBackground && (highQueue.length > 0 || activePrefetchSuperseded ||
  (isOcrWarm(activeData) && lowQueue.some(data => !isOcrWarm(data))));
// Warming waits until other requests have been quiet this long, so it never
// slips between the requests of one click.
const WARM_IDLE_MS = 1500;
let lastOtherRequestAt = 0;
function isOcrWarm(data) {
  return data?.op === 'request' && typeof data.path === 'string' && data.path.split('?')[0] === '/api/ocr-warm';
}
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
  if (route === '/api/line-style' || route === '/api/analyze-page' || route === '/api/ocr' || route === '/api/ocr-warm' || route.startsWith('/api/thumb/')) return true;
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

const REFUSAL_MESSAGES = Object.freeze({
  ko: {
    foreign_ink: ['글자가 손글씨나 다른 선과 붙어 있어 글자만 분리할 수 없으므로 저장하지 않았습니다.', '겹치지 않은 다른 인쇄 단어를 선택하거나 빈 곳에 입력을 사용하세요.'],
    inseparable_ink: ['글자와 취소선·괘선이 겹쳐 글자만 지우면 선이 훼손되므로 저장하지 않았습니다.', '선과 겹치지 않은 다른 단어를 선택하세요.'],
    not_print: ['선택한 부분은 활자 인쇄가 아니라 손글씨나 그림이어서 저장하지 않았습니다.', '인쇄된 단어를 선택하거나 빈 곳에 입력을 사용하세요.'],
    no_room: ['같은 줄이나 세로 단에 입력한 문구를 넣을 여유 공간이 부족하여 저장하지 않았습니다.', '문구를 더 짧게 줄여 다시 적용하세요.'],
    direction_unknown: ['주변 글자 간격만으로 가로쓰기인지 세로쓰기인지 판별할 수 없어 저장하지 않았습니다.', '같은 줄의 이웃 단어가 함께 보이도록 단어를 다시 선택하세요.'],
    no_matching_typeface: ['이 줄의 인쇄 서체(명조·고딕·타자체)와 일치하는 내장 글꼴이 없어 저장하지 않았습니다.', '같은 페이지에 이미 인쇄된 글자만 조합하거나 다른 영역을 선택하세요.'],
    too_coarse: ['스캔 해상도가 너무 낮아 글자 획과 크기를 원본과 맞춰 그릴 수 없으므로 저장하지 않았습니다.', '더 높은 해상도(200 dpi 이상)로 스캔한 원본 PDF를 여세요.'],
    neighbour_risk: ['다음 단어의 쉼표나 획이 이동 중 잘리거나 번질 위험이 있어 저장하지 않았습니다.', '문구를 줄여 뒤쪽 단어가 밀리지 않게 하세요.'],
    ambiguous_target: ['클릭한 위치가 여러 줄이나 서로 다른 단어에 걸쳐 있어 대상을 하나로 정할 수 없으므로 저장하지 않았습니다.', '편집하려는 단어 한가운데를 다시 클릭하세요.'],
    unverified_style: ['새로 그린 글자의 크기·굵기·색상을 원본 줄과 대조해 검증하지 못하여 저장하지 않았습니다.', '같은 줄에 기준이 될 인쇄 글자가 있는 단어를 다시 선택하세요.'],
    exterior_damage: ['편집 영역 밖의 기존 글자나 배경이 변경된 것이 확인되어 저장하지 않았습니다.', '편집하려는 단어 하나만 다시 선택해 적용하세요.'],
    style_mismatch: ['새로 그린 글자의 크기·획 굵기·색상 또는 서체가 원본 줄과 맞지 않아 저장하지 않았습니다.', '같은 페이지에 이미 인쇄된 글자를 활용하거나 다른 단어를 선택하세요.'],
  },
  en: {
    foreign_ink: ['The word is fused with handwriting or another mark and could not be separated, so nothing was saved.', 'Select an isolated printed word or use Type here instead.'],
    inseparable_ink: ['Erasing this word would damage a crossing rule or strike-through, so nothing was saved.', 'Select a word that does not cross a protected line.'],
    not_print: ['The selected mark is handwriting or a drawing rather than typeset print, so nothing was saved.', 'Select printed text or use Type here instead.'],
    no_room: ['There is not enough room on this line or column for the replacement, so nothing was saved.', 'Shorten the text and apply again.'],
    direction_unknown: ['The writing direction (horizontal or vertical) could not be determined from the pixels, so nothing was saved.', 'Select a word clearly aligned with a horizontal line or vertical column.'],
    no_matching_typeface: ["No bundled typeface matches this line's printed style closely enough, so nothing was saved.", 'Use characters already printed on this page or select another region.'],
    too_coarse: ['The scan resolution is too low to reproduce this print cleanly, so nothing was saved.', 'Open a higher-resolution scan (200 dpi or above).'],
    neighbour_risk: ['Moving the following words risked clipping punctuation or strokes, so nothing was saved.', 'Shorten the replacement so the following words do not need to move.'],
    ambiguous_target: ['The selection spans multiple runs or lines and does not identify a single printed word, so nothing was saved.', 'Click directly on the centre of a single word.'],
    unverified_style: ["The replacement's size, stroke weight or colour could not be verified against the printed line, so nothing was saved.", 'Select a word on a printed line with clear neighbouring characters.'],
    exterior_damage: ['Pixels or text outside the planned edit region changed during verification, so nothing was saved.', 'Select a single printed word and apply again.'],
    style_mismatch: ["The replacement's height, stroke weight, colour or typeface did not match the printed line, so nothing was saved.", 'Use characters already printed on this page or select another word.'],
  },
});

function extractRefusalCode(err) {
  const direct = typeof err?.code === 'string' ? err.code : null;
  if (direct && Object.hasOwn(REFUSAL_MESSAGES.ko, direct)) return direct;
  const text = String(err?.message ?? err ?? '');
  const match = /\bScanRefusal:\s*([a-z_]+)\b/.exec(text);
  if (match && Object.hasOwn(REFUSAL_MESSAGES.ko, match[1])) return match[1];
  return null;
}

function replyStale(stale) {
  const korean = !String(stale?.headers?.['accept-language'] ?? stale?.headers?.['Accept-Language'] ?? 'ko').startsWith('en');
  const message_ko = '문서가 변경되었습니다. 현재 페이지에서 단어를 다시 선택하세요.';
  const message_en = 'The document has changed. Select the word again on the current page.';
  const bytes = new TextEncoder().encode(JSON.stringify({
    error: korean ? message_ko : message_en,
    code: 'edit_stale',
    message_ko,
    message_en,
  })).buffer;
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
      if (!highQueue.length && lowQueue.every(isOcrWarm)) {
        const wait = lastOtherRequestAt + WARM_IDLE_MS - Date.now();
        if (wait > 0) {
          setTimeout(pumpQueue, wait);
          break;
        }
      }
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
          } else if (isOcrWarm(data)) {
            // Resume after the request that paused it, from the saved batches.
            if (startEditEpoch !== editEpoch) replyStale(data);
            else lowQueue.push(data);
          } else {
            lowQueue.unshift(data);
          }
          continue;
        }
        if (data.op === 'request' && ['/api/edit-text', '/api/blank', '/api/line-style', '/api/words', '/api/read-region'].includes(data.path.split('?')[0])) {
          // Native/WASM failures can escape Python's handler entirely. Preserve the
          // HTTP contract so the open input can display the failure in its language.
          const korean = !String(data.headers?.['accept-language'] ?? data.headers?.['Accept-Language'] ?? 'ko').startsWith('en');
          const refusalCode = extractRefusalCode(e);
          if (refusalCode) {
            const [message_ko, sug_ko] = REFUSAL_MESSAGES.ko[refusalCode];
            const [message_en, sug_en] = REFUSAL_MESSAGES.en[refusalCode];
            const suggestion = korean ? sug_ko : sug_en;
            const bytes = new TextEncoder().encode(JSON.stringify({
              code: refusalCode,
              message_ko,
              message_en,
              suggestion,
              error: (korean ? message_ko : message_en) + ' ' + suggestion,
            })).buffer;
            self.postMessage({ id: data.id, status: 400, headers: { 'Content-Type': 'application/json' }, bytes }, [bytes]);
            continue;
          }
          const memory = /out of memory|allocation|memory access/i.test(String(e.message ?? e));
          const message_ko = memory ? '페이지를 처리할 메모리가 부족합니다.' : '편집 요청을 처리하지 못했습니다.';
          const message_en = memory ? 'Insufficient memory to process the page.' : 'The edit request failed.';
          const suggestion = korean ? 'PDF를 다시 열거나 데스크톱 버전을 사용하세요.' : 'Reopen the PDF or use the desktop edition.';
          const bytes = new TextEncoder().encode(JSON.stringify({ code: memory ? 'edit_memory' : 'edit_failed',
            message_ko, message_en, suggestion, error: (korean ? message_ko : message_en) + ' ' + suggestion })).buffer;
          self.postMessage({ id: data.id, status: 500, headers: { 'Content-Type': 'application/json' }, bytes }, [bytes]);
        } else {
          self.postMessage({ id: data.id, error: String(e.message ?? e) });
        }
      } finally {
        if (!isOcrWarm(data)) lastOtherRequestAt = Date.now();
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
