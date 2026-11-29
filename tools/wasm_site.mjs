// Web API fixtures for the offline Node VM check. No browser engine or sockets.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';

export async function installSite(site, scope) {
  const listeners = new Map(), stores = new Map(), requests = [];
  let online = true;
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
  const context = vm.createContext({ URL, Response, caches, location: new URL('sw.js', scope),
    registration: { scope }, clients: { async matchAll() { return []; }, async claim() {} },
    addEventListener(name, fn) { listeners.set(name, fn); },
    async fetch(url, options) {
      assert(online && url.startsWith(scope));
      const bytes = fs.readFileSync(path.join(site, url.slice(scope.length)));
      assert.equal(options.integrity, 'sha256-' + createHash('sha256').update(bytes).digest('base64'));
      requests.push(url);
      return new Response(bytes);
    },
  });
  context.self = context;
  vm.runInContext(fs.readFileSync(path.join(site, 'sw.js'), 'utf8'), context);
  for (const name of ['install', 'activate']) {
    let task;
    listeners.get(name)({ waitUntil(promise) { task = promise; } });
    await task;
  }
  online = false;
  async function get(url, mode, method = 'GET') {
    let result;
    listeners.get('fetch')({ request: { url, method, mode }, respondWith(value) { result = value; } });
    return await result;
  }
  const html = await (await get(scope, 'navigate')).text();
  assert.equal(html, fs.readFileSync(path.join(site, 'index.html'), 'utf8'));
  for (const [url, method] of [['private.pdf', 'GET'], ['api/upload', 'POST'], ['index.html?private=1', 'GET']]) {
    assert.equal((await get(scope + url, 'cors', method)).type, 'error');
  }
  assert(!requests.some(url => /\.pdf($|\?)/i.test(url)));
  const service = new EventTarget();
  service.register = async url => {
    assert.equal(String(url), scope + 'sw.js');
    return { active: { state: 'activated', postMessage(data, ports) { listeners.get('message')({ data, ports, waitUntil() {} }); } } };
  };
  return { caches, service, get, html, files: requests.length };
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
  replaceChildren(...items) { this.children = items; }
  setAttribute(key, value) { this[key] = value; }
  removeAttribute(key) { delete this[key]; }
  async decode() {}
}

export async function openPage(site, scope, base, Worker, temporary) {
  const { html } = site, nodes = new Map(), nav = new Element();
  for (const [, id] of html.matchAll(/\bid="([^"]+)"/g)) nodes.set(id, new Element());
  nav.dataset.mode = 3;
  const el = id => { assert(nodes.has(id), id); return nodes.get(id); };
  el('catalogs').textContent = html.match(/id="catalogs"[^>]*>([\s\S]*?)<\/script>/)[1];
  const document = new EventTarget();
  Object.assign(document, {
    head: new Element(), documentElement: new Element(), body: new Element(), getElementById: el,
    createElement: () => new Element(), querySelectorAll: selector => selector === '[data-mode]' ? [nav] : [],
  });
  document.documentElement.lang = 'ko';
  const context = vm.createContext({ URL, URLSearchParams, Blob, Request, Response, File, Worker, MessageChannel,
    crypto: globalThis.crypto, caches: site.caches, location: new URL(scope), performance, document,
    navigator: { language: 'ko', serviceWorker: temporary ? undefined : site.service }, matchMedia: () => new EventTarget(),
    addEventListener() {}, scrollTo() {}, Option: class extends Element {}, setTimeout, clearTimeout,
    fetch(url) {
      assert(temporary && !document.documentElement.dataset.ready, 'Unexpected page fetch');
      return site.get(String(url), 'cors');
    },
  });
  context.window = context;
  async function module(url) {
    const res = await site.get(url, 'cors');
    assert(res.ok && url.startsWith(base));
    const mod = new vm.SourceTextModule(await res.text(), { context, identifier: url,
      initializeImportMeta(meta) { meta.url = url; },
      importModuleDynamically: (next, parent) => module(new URL(next, parent.identifier).href),
    });
    await mod.link(() => { throw Error('Unexpected static dependency'); });
    await mod.evaluate();
    return mod;
  }
  await module(base + 'app.mjs');
  const deadline = performance.now() + 60000;
  while (!document.documentElement.dataset.ready || !el('upload-limit-note').textContent) {
    assert.notEqual(document.documentElement.dataset.ready, 'false', el('load-caption').textContent);
    assert(performance.now() < deadline, el('status').textContent);
    await new Promise(resolve => setTimeout(resolve, 10));
  }
  assert(document.head.children.some(meta => meta.httpEquiv === 'Content-Security-Policy' &&
    meta.content === "connect-src 'none'"));
  assert.equal(el('offline-state').dataset.i18n, temporary ? 'web.temporary' : 'web.offline');
  await nav.onclick();
  assert.equal(el('receipt').hidden, false);
  return {
    request: context.pdfPatchTransport.request,
    async verify(bytes, verdict) {
      const file = new File([bytes], 'submission.pdf', { type: 'application/pdf' });
      await el('submission-file').onchange({ target: { files: [file] } });
      assert.equal(el('verdict').textContent, verdict, el('status').textContent);
      if (verdict === 'FAIL') assert(el('receipt-sheet').children.some(node => node.className === 'region'));
      assert(!el('report-download').hidden && el('field-results').children.length);
    },
  };
}
