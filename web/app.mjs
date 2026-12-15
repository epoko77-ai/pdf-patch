// The page handles the shell and messages. Only the asset worker can fetch release groups.
const base = new URL('./', import.meta.url);
const scope = new URL('../../', base);
const version = base.pathname.split('/').at(-2);
const el = id => document.getElementById(id);
const catalogs = JSON.parse(el('catalogs').textContent);
const words = () => catalogs[document.documentElement.lang] || catalogs.ko;
const meter = el('load-meter'), caption = el('load-caption'), progress = el('load-progress');
const offlineButton = el('prepare-offline');
const pending = new Map();
let worker, sequence = 0, failed, booting, saving;
let lastProgress, loader, loadingAssets;
let secondsPerPage = 1, watchdog;
function ocrProgress(detail) {
  if (typeof CustomEvent === 'function') {
    document.dispatchEvent(new CustomEvent('pdf-patch-ocr-progress', { detail }));
  }
}
function loading(key, done = 0, total = 0, seconds = 0) {
  lastProgress = [key, done, total, seconds];
  meter.hidden = false;
  let text = words()[key];
  if (total) {
    progress.max = total;
    progress.value = done;
    text += key === 'web.analysis' || key === 'web.starting' ? ' · ' + done + ' / ' + total :
      ' · ' + (done / 1e6).toFixed(1) + ' / ' + (total / 1e6).toFixed(1) + ' MB';
    if (seconds > 0) text += ' · ' + words()['web.eta'].replace('{s}', seconds);
  } else progress.removeAttribute('value');
  caption.textContent = text;
  if (key === 'web.ocr') ocrProgress({ stage: 'download', done, total });
  if (key === 'web.startingOcr') ocrProgress({ stage: 'init' });
}
function offlineStatus(key) {
  const state = el('offline-state');
  state.dataset.i18n = key;
  state.textContent = words()[key];
  offlineButton.hidden = key !== 'web.partial';
}

async function cacheStatus(sw) {
  const { port1, port2 } = new MessageChannel();
  let timer;
  try {
    return await new Promise(resolve => {
      port1.onmessage = e => resolve(e.data);
      timer = setTimeout(resolve, 3000);
      sw.postMessage('status', [port2]);
    });
  } finally { clearTimeout(timer); port1.close(); }
}

async function connectCache() {
  const serviceWorker = navigator.serviceWorker;
  if (!serviceWorker) return null;
  const url = new URL('sw.js', scope);
  let reloading = false;
  async function checkController() {
    const controller = serviceWorker.controller;
    if (controller?.scriptURL !== url.href) return;
    service = controller;
    const status = await cacheStatus(controller).catch(() => null);
    if (!status?.version || status.version === version || controller !== serviceWorker.controller || reloading ||
        document.documentElement.dataset.activating === status.version) return;
    reloading = true;
    const marker = 'pdf-patch.reload:' + scope.pathname;
    try {
      if (sessionStorage.getItem(marker) === status.version) return;
      sessionStorage.setItem(marker, status.version);
    } catch {}
    document.documentElement.dataset.reloading = status.version;
    location.reload();
  }
  serviceWorker.addEventListener('controllerchange', checkController);
  const previous = serviceWorker.controller;
  let reg;
  try {
    reg = await serviceWorker.register(url, { updateViaCache: 'none' });
  } catch (error) {
    if (previous?.scriptURL === url.href) return previous;
    throw error;
  }
  // A fresh network index may already reference the installing release.
  const sw = reg.installing || reg.waiting || reg.active;
  if (!sw) return null;
  if (sw === reg.active) {
    reg.update().then(() => {
      if (!reg.installing && !reg.waiting) return checkController();
    }).catch(() => {});
    return reg.active;
  }
  if (sw.state !== 'activated') await new Promise((resolve, reject) => {
    function changed() {
      if (sw.state === 'activated') resolve();
      if (sw.state === 'redundant') reject(Error('Offline installation failed'));
    }
    sw.addEventListener('statechange', changed);
    changed();
  });
  return sw;
}

let service;
async function checkCache() {
  const reply = service && await cacheStatus(service).catch(() => null);
  const available = reply?.version === version && !!reply.cacheName;
  offlineStatus(available ? (reply.complete ? 'web.offline' : 'web.partial') : 'web.temporary');
  return available;
}
const storage = connectCache().then(sw => { service = sw; return checkCache(); }).catch(() => {
  offlineStatus('web.temporary');
  return false;
});

function loadGroup(group) {
  // Boot finishes before OCR can start. An offline install and OCR can share the latter transfer.
  return loadingAssets ??= readAssets(group).finally(() => { loadingAssets = null; });
}
async function readAssets(group) {
  const key = group === 'core' ? 'web.loading' : 'web.ocr';
  loading(key);
  const persist = await storage;
  loader ??= new Worker(new URL('assets.js', base), { name: 'pdf-patch-assets' });
  const start = performance.now();
  const result = await new Promise((resolve, reject) => {
    loader.onerror = e => reject(Error(e.message || 'Asset loader stopped'));
    loader.onmessageerror = () => reject(Error('Unreadable release asset'));
    loader.onmessage = ({ data }) => {
      if (group === 'ocr' && watchdog) resetWatchdog();
      if (data.error) reject(Error(data.error));
      else if (data.buffers) resolve(data);
      else {
        const elapsed = (performance.now() - start) / 1000;
        const eta = data.done && elapsed >= 0.5 ? Math.ceil((data.total - data.done) * elapsed / data.done) : 0;
        loading(key, data.done, data.total, eta);
      }
    };
    loader.postMessage({ group, persist });
  });
  if (persist && result.persisted) await checkCache();
  else offlineStatus('web.temporary');
  return result;
}

// A recognised free face comes from this site's fonts folder through a helper that never sees the document.
async function readFont(name) {
  if (!/^[A-Za-z0-9]+-[0-9]{3}\.ttf$/.test(name)) throw Error('Invalid font name');
  const persist = await storage;
  const helper = new Worker(new URL('assets.js', base), { name: 'pdf-patch-font' });
  try {
    return await new Promise((resolve, reject) => {
      // Give up well before the editor watchdog so a slow transfer keeps the stand-in, not the session.
      setTimeout(() => reject(Error('Font download timed out')), 35000);
      helper.onerror = e => reject(Error(e.message || 'Font loader stopped'));
      helper.onmessageerror = () => reject(Error('Unreadable font'));
      helper.onmessage = ({ data }) => data.error ? reject(Error(data.error)) : data.bytes && resolve(data.bytes);
      helper.postMessage({ font: name, persist });
    });
  } finally { helper.terminate(); }
}

function stop(error) {
  failed = error;
  clearTimeout(watchdog);
  watchdog = null;
  for (const job of pending.values()) job.reject(error);
  pending.clear();
  worker?.terminate();
  meter.hidden = false;
  progress.hidden = true;
  caption.textContent = words()['web.failed'] + ' ' + error.message;
  document.documentElement.dataset.ready = 'false';
}
function resetWatchdog() {
  clearTimeout(watchdog);
  watchdog = [...pending.values()].some(job => job.watched) ?
    setTimeout(() => stop(Error(words()['web.stalled'])), 45000) : null;
}
function call(data, transfer = []) {
  if (failed) return Promise.reject(failed);
  return new Promise((resolve, reject) => {
    const id = ++sequence;
    const watched = data.op === 'boot' || /^\/api\/(upload|edit-text|blocks|sample|page\/1)(\?|$)/.test(data.path);
    const job = { resolve, reject, start: performance.now(), watched };
    pending.set(id, job);
    if (watched && !watchdog) resetWatchdog();
    try {
      worker.postMessage({ id, ...data }, transfer);
    } catch (error) {
      pending.delete(id);
      resetWatchdog();
      reject(error);
    }
  });
}

async function boot() {
  const { buffers, wheel } = await loadGroup('core');
  loading('web.starting');
  worker = new Worker(new URL('worker.js', base), { name: 'pdf-patch' });
  worker.onerror = e => stop(Error(e.message || 'Worker stopped'));
  worker.onmessageerror = () => stop(Error('Unreadable worker message'));
  worker.onmessage = async ({ data }) => {
    if (failed) return;
    if (watchdog) resetWatchdog();
    if (data.ocr === 'assets') {
      try {
        offlineButton.disabled = true;
        const { buffers } = await loadGroup('ocr');
        loading('web.startingOcr');
        data.port.postMessage({ buffers }, Object.values(buffers));
      } catch (error) { data.port.postMessage({ error: error.message }); }
      finally { data.port.close(); }
      return;
    }
    if (data.font) {
      try {
        const bytes = await readFont(data.font);
        data.port.postMessage({ bytes }, [bytes]);
      } catch (error) { data.port.postMessage({ error: error.message }); }
      finally { data.port.close(); resetWatchdog(); }
      return;
    }
    if (data.ocr === 'progress') { ocrProgress(data.progress); return; }
    if (data.ocr || data.canceled) {
      ocrProgress({ stage: data.ocr || 'canceled' });
      if (['web.ocr', 'web.startingOcr'].includes(lastProgress?.[0])) meter.hidden = true;
      offlineButton.disabled = false;
      if (data.ocr) return;
    }
    const job = pending.get(data.id);
    if (!job) return;
    if (data.startup) {
      const {done, total} = data.startup;
      const eta = Math.ceil((performance.now() - job.start) / 1000 * (total - done) / done);
      loading('web.starting', done, total, eta);
      return;
    }
    if (data.analysis) {
      const {done, total} = data.analysis;
      if (!done) job.analysisStart = performance.now();
      else secondsPerPage = (performance.now() - job.analysisStart) / (1000 * done);
      loading('web.analysis', done, total, Math.ceil((total - done) * secondsPerPage));
      return;
    }
    if (job.analysisStart !== undefined) meter.hidden = true;
    pending.delete(data.id);
    if (job.watched) resetWatchdog();
    if (data.error) job.reject(Error(data.error)); else job.resolve(data);
  };
  await call({ op: 'boot', buffers, wheel }, Object.values(buffers));
  const lock = document.createElement('meta');
  lock.httpEquiv = 'Content-Security-Policy';
  lock.content = "connect-src 'none'";
  document.head.append(lock);
  performance.mark('pdf-patch-ready');
  document.documentElement.dataset.ready = 'true';
  meter.hidden = true;
}
function ready() {
  return booting ??= boot().catch(error => { stop(error); throw error; });
}
async function request(path, { method = 'GET', headers = {}, body } = {}) {
  await ready();
  const bytes = body == null ? new ArrayBuffer(0) : await new Response(body).arrayBuffer();
  const { status, headers: responseHeaders, bytes: result } = await call(
    { op: 'request', path, method, headers, bytes }, [bytes]);
  return new Response(result, { status, headers: responseHeaders });
}

const images = new WeakMap();
async function setImage(img, path) {
  const generation = {};
  images.set(img, generation);
  if (!path.startsWith('/api/')) { img.src = path; return; }
  try {
    const response = await request(path);
    if (!response.ok) throw Error(String(response.status));
    const blob = await response.blob();
    if (images.get(img) !== generation || !img.isConnected) return;
    const url = URL.createObjectURL(blob);
    img.src = url;
    try { await img.decode(); } finally { URL.revokeObjectURL(url); }
  } catch {
    if (images.get(img) === generation) img.removeAttribute('src');
  }
}

offlineButton.onclick = async () => {
  if (saving) return;
  offlineButton.disabled = true;
  try {
    saving = ready().then(() => loadGroup('ocr'));
    await saving;
    meter.hidden = true;
  } catch (error) {
    if (!failed) caption.textContent = words()['web.offlineFailed'];
  } finally { saving = null; offlineButton.disabled = false; }
};
el('advanced-options').append(el('network-help'));
el('network-help').hidden = false;
document.addEventListener('pdf-patch-language', () => {
  if (lastProgress && !meter.hidden && !failed) loading(...lastProgress);
});
window.pdfPatchTransport = Object.freeze({ request, setImage, activate: window.activatePdfPatchShell,
  preloadOcr: () => ready().then(() => call({ op: 'ocr-preload' })),
  cancelOcrPreload: () => { if (worker && !failed) worker.postMessage({ op: 'ocr-cancel' }); },
  initialInfo: { loaded: false, fields: [], doc_id: 0, version: 0, max_upload_bytes: 100 * 1024 * 1024 } });
await import('./ui/app.js');
