// The only browser-specific UI is the boot/status panel and the in-memory transport.
const base = new URL('./', import.meta.url);
const scope = new URL('../../', base);
const version = base.pathname.split('/').at(-2);
const el = id => document.getElementById(id);
const catalogs = JSON.parse(el('catalogs').textContent);
const words = () => catalogs[document.documentElement.lang] || catalogs.ko;
const meter = el('load-meter'), caption = el('load-caption'), progress = el('load-progress');
const pending = new Map();
let worker, sequence = 0, failed;

function loading(key, done, total) {
  meter.hidden = false;
  caption.textContent = words()[key] + (total ? ' · ' + (done / 1e6).toFixed(1) + ' / ' +
    (total / 1e6).toFixed(1) + ' MB' : '…');
  if (total) {
    progress.max = total;
    progress.value = done;
  } else progress.removeAttribute('value');
}

async function offlineCache() {
  if (!navigator.serviceWorker) return null;
  const service = navigator.serviceWorker;
  function update({ data }) {
    if (data?.version === version && data.total) loading('web.loading', data.done, data.total);
  }
  service.addEventListener('message', update);
  try {
    const reg = await service.register(new URL('sw.js', scope));
    const sw = reg.active || reg.installing || reg.waiting;
    if (!sw) return null;
    if (sw.state !== 'activated') await new Promise((resolve, reject) => {
      function changed() {
        if (sw.state === 'activated') resolve();
        if (sw.state === 'redundant') reject(Error('Offline installation failed'));
      }
      sw.addEventListener('statechange', changed);
      changed();
    });
    const { port1, port2 } = new MessageChannel();
    let timer;
    try {
      const identity = new Promise((resolve, reject) => {
        port1.onmessage = e => resolve(e.data);
        timer = setTimeout(() => reject(Error('Offline cache did not respond')), 5000);
      });
      sw.postMessage('version', [port2]);
      const reply = await identity;
      return reply.version === version ? reply.cacheName : null;
    } finally {
      clearTimeout(timer);
      port1.close();
    }
  } catch {
    return null;
  } finally {
    service.removeEventListener('message', update);
  }
}

function stop(error) {
  failed = error;
  for (const { reject } of pending.values()) reject(error);
  pending.clear();
  worker?.terminate();
  meter.hidden = false;
  progress.hidden = true;
  caption.textContent = words()['web.failed'] + ' ' + error.message;
  document.documentElement.dataset.ready = 'false';
}

function call(data, transfer = []) {
  if (failed) return Promise.reject(failed);
  return new Promise((resolve, reject) => {
    const id = ++sequence;
    pending.set(id, { resolve, reject });
    worker.postMessage({ id, ...data }, transfer);
  });
}

async function request(path, { method = 'GET', headers = {}, body } = {}) {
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

async function boot() {
  const cacheName = await offlineCache();
  const cache = cacheName && await caches.open(cacheName);
  async function read(name) {
    const url = new URL(name, base);
    if (url.origin !== location.origin || !url.href.startsWith(base.href)) throw Error('Invalid asset path');
    const res = cache ? await cache.match(url) : await fetch(url, { mode: 'same-origin', redirect: 'error' });
    if (!res?.ok) throw Error('Missing asset: ' + name);
    return res;
  }
  const manifest = await (await read('manifest.json')).json();
  const buffers = {}, ocr = {};
  const binaries = Object.entries(manifest.assets).filter(([name]) =>
    name === 'python.zip' || name.startsWith('models/') ||
    (name.startsWith('runtime/') && !/\.m?js$/.test(name)));
  let done = 0;
  const total = binaries.reduce((n, [, item]) => n + item.size, 0);
  for (const [name, item] of binaries) {
    const lazy = name.startsWith('models/') || name.endsWith('threaded.wasm');
    if (lazy) ocr[name] = { size: item.size };
    if (!cache || !lazy) {
      const bytes = await (await read(name)).arrayBuffer();
      const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
      if (Array.from(hash, b => b.toString(16).padStart(2, '0')).join('') !== item.sha256) throw Error(name);
      if (lazy) ocr[name].blob = new Blob([bytes]);
      else buffers[name] = bytes;
    }
    done += item.size;
    if (!cache) loading('web.loading', done, total);
  }
  worker = new Worker(new URL('worker.js', base), { name: 'pdf-patch' });
  worker.onerror = e => stop(Error(e.message || 'Worker stopped'));
  worker.onmessageerror = () => stop(Error('Unreadable worker message'));
  worker.onmessage = ({ data }) => {
    if (data.ocr) {
      if (data.ocr === 'ready' || data.ocr === 'error') meter.hidden = true;
      else loading('web.ocr', data.done, data.total);
      return;
    }
    const job = pending.get(data.id);
    if (!job) return;
    pending.delete(data.id);
    if (data.error) job.reject(Error(data.error)); else job.resolve(data);
  };
  await call({ op: 'boot', buffers, ocr, cacheName, wheel: manifest.pymupdf }, Object.values(buffers));
  window.pdfPatchTransport = Object.freeze({ request, setImage });
  // Load the shared module before accepting input. Image URLs and uploads now use messages.
  const tightened = document.createElement('meta');
  tightened.httpEquiv = 'Content-Security-Policy';
  tightened.content = "connect-src 'none'";
  document.head.append(tightened);
  await import('./ui/app.js');
  meter.hidden = true;
  const state = el('offline-state');
  state.dataset.i18n = cache ? 'web.offline' : 'web.temporary';
  state.textContent = words()[state.dataset.i18n];
  performance.mark('pdf-patch-ready');
  document.documentElement.dataset.ready = 'true';
}
el('privacy-badge').onclick = () => { el('network-help').open = true; };
boot().catch(stop);
