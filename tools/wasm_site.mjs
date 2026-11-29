// Web API fixtures for the Node VM check. The only upstream is the release on disk.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';

export async function installSite(site, scope, temporary) {
  const listeners = new Map(), stores = new Map(), requests = [];
  let online = true, damaged;
  const caches = {
    async keys() { return [...stores.keys()]; },
    async delete(key) { return stores.delete(key); },
    async open(key) {
      if (!stores.has(key)) stores.set(key, new Map());
      const store = stores.get(key);
      return {
        async keys() { return [...store.keys()].map(url => new Request(url)); },
        async put(url, res) { store.set(String(url), await res.arrayBuffer()); },
        async match(url) { const bytes = store.get(String(url)); return bytes && new Response(bytes); },
      };
    },
  };
  function upstream(url, options = {}) {
    url = String(url);
    assert(online && url.startsWith(scope), 'Unexpected network request: ' + url);
    const bytes = fs.readFileSync(path.join(site, url.slice(scope.length)));
    if (options.integrity) assert.equal(options.integrity, 'sha256-' + createHash('sha256').update(bytes).digest('base64'));
    requests.push(url);
    if (url === damaged) { bytes[0] ^= 1; damaged = null; }
    return bytes;
  }
  const context = vm.createContext({ URL, Response, caches, location: new URL('sw.js', scope),
    registration: { scope }, clients: { async claim() {} },
    addEventListener(name, fn) { listeners.set(name, fn); },
    async fetch(url, options) { return new Response(upstream(url, options)); },
  });
  context.self = context;
  if (!temporary) vm.runInContext(upstream(scope + 'sw.js').toString(), context);
  const old = 'pdf-patch:' + scope + ':old';
  const neighbor = 'pdf-patch:https://pages.test/another-project/:old';
  if (!temporary) {
    await caches.open(old);
    await caches.open(neighbor);
    for (const name of ['install', 'activate']) {
      let task;
      listeners.get(name)({ waitUntil(promise) { task = promise; } });
      await task;
    }
    assert(!stores.has(old) && stores.has(neighbor));
    assert(!requests.some(url => /\/runtime\/|\/models\/|\/python.zip$/.test(url)), 'Eager installation');
  }
  async function get(url, mode = 'cors', method = 'GET') {
    if (temporary) return new Response(upstream(String(url) === scope ? scope + 'index.html' : url));
    let result;
    listeners.get('fetch')({ request: { url: String(url), method, mode }, respondWith(value) { result = value; } });
    return await result;
  }
  function script(url) {
    for (const store of stores.values()) if (store.has(url)) return Buffer.from(store.get(url)).toString();
    return upstream(url).toString();
  }
  const html = await (await get(scope, 'navigate')).text();
  assert.equal(html, fs.readFileSync(path.join(site, 'index.html'), 'utf8'));
  if (!temporary) {
    for (const [url, method] of [['private.pdf', 'GET'], ['api/upload', 'POST'], ['index.html?private=1', 'GET']]) {
      assert.equal((await get(scope + url, 'cors', method)).type, 'error');
    }
  }
  const service = new EventTarget();
  const active = { state: 'activated', scriptURL: scope + 'sw.js', postMessage(data, ports) {
    listeners.get('message')({ data, ports, waitUntil() {} });
  } };
  service.register = async url => {
    assert.equal(String(url), scope + 'sw.js');
    assert(online);
    return { active };
  };
  return { caches, service, get, html, requests, script, damageOnce(url) { damaged = url; },
    disconnect() { online = false; service.controller = active; },
    async complete() {
      const { port1, port2 } = new MessageChannel();
      const reply = new Promise(resolve => { port1.onmessage = e => resolve(e.data.complete); });
      active.postMessage('status', [port2]);
      try { return await reply; } finally { port1.close(); port2.close(); }
    } };
}

class Element extends EventTarget {
  children = [];
  dataset = {};
  style = {};
  textContent = '';
  hidden = false;
  value = '';
  isConnected = true;
  classList = { toggle() {}, remove() {}, contains() { return false; } };
  append(...items) { this.children.push(...items); }
  appendChild(item) { this.append(item); return item; }
  replaceChildren(...items) { this.children = items; }
  querySelector() { return null; }
  querySelectorAll() { return []; }
  closest() { return this; }
  setAttribute(key, value) { this[key] = value; }
  removeAttribute(key) { delete this[key]; }
  async decode() {}
}

function assetWorker(site, url, postMessage) {
  const ctx = vm.createContext({ URL, Response, performance, crypto: globalThis.crypto, caches: site.caches,
    location: new URL(url), fetch: asset => site.get(asset), postMessage });
  ctx.self = ctx;
  vm.runInContext(site.script(String(url)), ctx);
  return data => ctx.onmessage({ data });
}

// Populate Cache Storage through the release loader, then start a new page with no upstream.
export async function warmSite(site, base) {
  const prepare = group => new Promise((resolve, reject) => {
    const load = assetWorker(site, base + 'assets.js', data => {
      if (data.error) reject(Error(data.error));
      if (data.buffers) resolve();
    });
    load({ group, persist: true });
  });
  await prepare('core');
  site.damageOnce(base + 'models/korean_PP-OCRv5_rec_mobile.onnx');
  await assert.rejects(prepare('ocr'), /integrity/);
  assert.equal(await site.complete(), false, 'An incomplete release was marked offline-ready');
  await prepare('ocr');
  assert.equal(await site.complete(), true);
  site.disconnect();
}

export async function openPage(site, scope, base, EditorWorker, temporary, dropped, warm) {
  const { html } = site, nodes = new Map(), nav = new Element(), events = new EventTarget();
  for (const [, id] of html.matchAll(/\bid="([^"]+)"/g)) nodes.set(id, new Element());
  const el = id => { assert(nodes.has(id), id); return nodes.get(id); };
  el('catalogs').textContent = html.match(/id="catalogs"[^>]*>([\s\S]*?)<\/script>/)[1];
  const catalogs = JSON.parse(el('catalogs').textContent);
  const start = html.match(/<section id="start-view"([^>]*)>([\s\S]*?)<\/section>/);
  assert(start && !start[1].includes('hidden'));
  assert.equal(start[2].match(/class="card"/g).length, 4);
  for (const lang of ['ko', 'en']) {
    for (const key of ['hero','subtitle','openHint','open','sample','scanSample','fillMode','designMode','verifyMode','machineMode']) {
      assert(start[2].includes(catalogs[lang]['ui.' + key]), 'Missing static ' + key);
    }
    assert(html.slice(0, html.indexOf('<section id="start-view"')).includes(catalogs[lang]['web.private']));
  }
  const document = new EventTarget();
  Object.assign(document, {
    head: new Element(), documentElement: new Element(), body: new Element(), getElementById: el,
    createElement: () => new Element(), querySelectorAll: selector => selector === '[data-mode]' ? [nav] : [],
    querySelector: selector => selector.startsWith('.page[') ? new Element() : null,
  });
  const loaderEvents = [];
  class Worker {
    constructor(url) {
      if (String(url) === base + 'worker.js') return new EditorWorker(url);
      assert.equal(String(url), base + 'assets.js');
      this.postMessage = assetWorker(site, url, data => {
        if (data.total) loaderEvents.push(data);
        this.onmessage({ data });
      });
    }
    terminate() {}
  }
  const context = vm.createContext({ URL, URLSearchParams, Blob, Request, Response, File, Worker, MessageChannel,
    crypto: globalThis.crypto, caches: site.caches, location: new URL(scope), performance, document, AbortController,
    navigator: { language: 'en-US', serviceWorker: temporary ? undefined : site.service }, matchMedia: () => new EventTarget(),
    CSS: { escape: s => s }, addEventListener: events.addEventListener.bind(events), scrollTo() {},
    Option: class extends Element {}, setTimeout, clearTimeout, queueMicrotask,
    fetch() { throw Error('Unexpected page fetch'); },
  });
  context.window = context;
  vm.runInContext(site.script(base + 'shell.js'), context);
  assert.equal(document.documentElement.lang, 'en');
  const coldRequests = site.requests.length;
  // Drop before the shared UI module has even arrived.
  const drop = new Event('drop', { cancelable: true });
  drop.dataTransfer = { types: ['Files'], files: [new File([dropped], 'private.pdf', { type: 'application/pdf' })] };
  document.dispatchEvent(drop);
  assert(drop.defaultPrevented && !el('load-meter').hidden);
  assert.equal(site.requests.length, coldRequests);
  async function module(url) {
    const mod = new vm.SourceTextModule(site.script(url), { context, identifier: url,
      initializeImportMeta(meta) { meta.url = url; },
      importModuleDynamically: (next, parent) => module(new URL(next, parent.identifier).href),
    });
    await mod.link(() => { throw Error('Unexpected static dependency'); });
    await mod.evaluate();
    return mod;
  }
  await module(base + 'app.mjs');
  const deadline = performance.now() + 60000;
  while (!document.documentElement.dataset.ready || el('doc-name').textContent !== 'private.pdf' || el('open-pdf').disabled) {
    assert.notEqual(document.documentElement.dataset.ready, 'false', el('load-caption').textContent);
    assert(!el('start-error').textContent, el('start-error').textContent);
    assert(performance.now() < deadline, el('status').textContent);
    await new Promise(resolve => setTimeout(resolve, 10));
  }
  assert(document.head.children.some(meta => meta.httpEquiv === 'Content-Security-Policy' &&
    meta.content === "connect-src 'none'"));
  assert.equal(el('offline-state').dataset.i18n, temporary ? 'web.temporary' : warm ? 'web.offline' : 'web.partial');
  assert(loaderEvents.some(m => m.done === m.total));
  nav.dataset.mode = 3;
  await nav.onclick();
  assert.equal(el('receipt').hidden, false);
  return {
    request: context.pdfPatchTransport.request, loaderEvents, offline: () => el('offline-state').dataset.i18n,
    async verify(bytes, verdict) {
      const file = new File([bytes], 'submission.pdf', { type: 'application/pdf' });
      await el('submission-file').onchange({ target: { files: [file] } });
      assert.equal(el('verdict').textContent, verdict, el('status').textContent);
      if (verdict === 'FAIL') assert(el('receipt-sheet').children.some(node => node.className === 'region'));
      assert(!el('report-download').hidden && el('field-results').children.length);
    },
  };
}
