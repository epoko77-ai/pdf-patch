// Web API fixtures for the Node VM check. The only upstream is the release on disk.
import assert from 'node:assert/strict';
import { resolveObjectURL } from 'node:buffer';
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';

export async function installSite(site, scope, temporary) {
  const listeners = new Map(), stores = new Map(), requests = [], attempts = [];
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
    attempts.push(url);
    assert(url.startsWith(scope), 'Unexpected network request: ' + url);
    if (!online) throw TypeError('Offline: ' + url);
    const bytes = fs.readFileSync(path.join(site, url.slice(scope.length)));
    if (options.integrity) assert.equal(options.integrity,
      'sha256-' + createHash('sha256').update(bytes).digest('base64'), 'Integrity mismatch for ' + url);
    requests.push(url);
    if (url === damaged) { bytes[0] ^= 1; damaged = null; }
    return bytes;
  }
  const context = vm.createContext({ URL, Response, caches, location: new URL('sw.js', scope),
    registration: { scope }, clients: { async claim() {}, async matchAll() { return []; } },
    async skipWaiting() {},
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
    assert(!stores.has(old) && stores.has(neighbor), 'Activation must retire only this site’s obsolete cache');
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
  if (!temporary) {
    for (const [url, method] of [['private.pdf', 'GET'], ['api/upload', 'POST'], ['index.html?private=1', 'GET']]) {
      assert.equal((await get(scope + url, 'cors', method)).type, 'error', 'Service worker allowed ' + method + ' ' + url);
    }
  }
  const service = new EventTarget();
  const active = { state: 'activated', scriptURL: scope + 'sw.js', postMessage(data, ports) {
    listeners.get('message')({ data, ports, waitUntil() {} });
  } };
  service.register = async url => {
    assert.equal(String(url), scope + 'sw.js', 'Unexpected service worker registration');
    if (!online) throw TypeError('Offline registration');
    return { active, async update() {} };
  };
  return { caches, service, get, requests, attempts, script, damageOnce(url) { damaged = url; },
    async navigate() {
      const html = await (await get(scope, 'navigate')).text();
      assert.equal(html, fs.readFileSync(path.join(site, 'index.html'), 'utf8'), 'Navigation returned the wrong shell');
      return html;
    },
    disconnect() { online = false; service.controller = active; },
    async complete() {
      const { port1, port2 } = new MessageChannel();
      const reply = new Promise(resolve => { port1.onmessage = e => resolve(e.data.complete); });
      active.postMessage('status', [port2]);
      try { return await reply; } finally { port1.close(); port2.close(); }
    } };
}

// The shared UI uses descendant selectors made up of a tag, class or ID and an optional attribute.
function matchSelector(selector) {
  const parts = /^([.#]?[\w-]+)?(?:\[([\w-]+)(?:="([^"]*)")?\])?$/.exec(selector);
  assert(parts, 'Unsupported VM selector ' + selector);
  const [, name, attr, value] = parts;
  return node => {
    if (attr) {
      const actual = node.getAttribute(attr);
      if (actual == null || (value !== undefined && actual !== value)) return false;
    }
    if (!name) return true;
    if (name.startsWith('.')) return node.classList.contains(name.slice(1));
    if (name.startsWith('#')) return node.id === name.slice(1);
    return node.tagName === name.toUpperCase();
  };
}

const datasetKey = key => key.slice(5).replace(/-([a-z])/g, (_, letter) => letter.toUpperCase());

class Element extends EventTarget {
  constructor(tag, document) { super(); this.tagName = tag.toUpperCase(); this.document = document; }
  children = [];
  dataset = {};
  style = {};
  textContent = '';
  hidden = false;
  open = false;
  value = '';
  className = '';
  classList = {
    contains: name => this.className.split(/\s+/).includes(name),
    toggle: (name, on = !this.classList.contains(name)) => {
      const names = new Set(this.className.split(/\s+/).filter(Boolean));
      if (on) names.add(name); else names.delete(name);
      this.className = [...names].join(' ');
      return on;
    },
    add: name => this.classList.toggle(name, true),
    remove: name => this.classList.toggle(name, false),
  };
  append(...items) {
    for (const item of items) {
      item.remove();
      item.parentElement = this;
      this.children.push(item);
    }
  }
  appendChild(item) { this.append(item); return item; }
  prepend(item) { item.remove(); item.parentElement = this; this.children.unshift(item); }
  remove() {
    if (this.parentElement) {
      const siblings = this.parentElement.children;
      siblings.splice(siblings.indexOf(this), 1);
      this.parentElement = null;
    }
  }
  replaceChildren(...items) {
    for (const child of this.children) child.parentElement = null;
    this.children = [];
    this.append(...items);
    if (this.tagName === 'SELECT') this.value = items[0]?.value ?? '';
  }
  set innerHTML(value) { assert.equal(value, '', 'Only clearing HTML is supported'); this.replaceChildren(); }
  get options() { return this.children; }
  get isConnected() { return this === this.document || !!this.parentElement?.isConnected; }
  *descendants() {
    for (const child of this.children) { yield child; yield* child.descendants(); }
  }
  querySelectorAll(selector) {
    let roots = [this];
    for (const part of selector.split(' ')) {
      const matches = matchSelector(part);
      roots = roots.flatMap(node => [...node.descendants()].filter(matches));
    }
    return roots;
  }
  querySelector(selector) { return this.querySelectorAll(selector)[0] ?? null; }
  closest(selector) {
    const matches = matchSelector(selector);
    for (let node = this; node; node = node.parentElement) if (matches(node)) return node;
    return null;
  }
  setAttribute(key, value) {
    if (key.startsWith('data-')) this.dataset[datasetKey(key)] = value;
    else this[key === 'class' ? 'className' : key] = value;
  }
  getAttribute(key) {
    if (key === 'hidden') return this.hidden ? '' : null;
    if (key.startsWith('data-')) {
      const value = this.dataset[datasetKey(key)];
      return value == null ? null : String(value);
    }
    return this[key] ?? null;
  }
  removeAttribute(key) { delete this[key]; }
  focus() { this.document.activeElement = this; }
  select() {}
  setSelectionRange() {}
  scrollIntoView() {}
  get clientWidth() { return this.classList.contains('page') ? this.getBoundingClientRect().width : 0; }
  offsetWidth = 0;
  offsetHeight = 0;
  getBoundingClientRect() {
    const [width, height] = this.querySelector('img').style.aspectRatio.split('/').map(Number);
    return { left: 0, top: 0, width, height };
  }
  async decode() {
    if (this.src?.startsWith('data:image/png;base64,')) {
      const png = Buffer.from(this.src.split(',')[1], 'base64');
      this.naturalWidth = png.readUInt32BE(16);
      this.naturalHeight = png.readUInt32BE(20);
    }
  }
  getContext() { return { clearRect() {} }; }  // The seal dialog also clears its unused signature pad.
  showModal() { this.open = true; }
  close() { this.open = false; this.dispatchEvent(new Event('close')); }
  async click() {
    assert(!this.disabled && !this.closest('[hidden]'), 'Cannot click hidden or disabled ' + (this.id || this.tagName));
    if (this.tagName === 'SUMMARY') this.parentElement.open = !this.parentElement.open;
    if (this.tagName === 'A') this.document.download = resolveObjectURL(this.href);
    const event = new Event('click', { bubbles: true, cancelable: true });
    Object.defineProperty(event, 'target', { value: this });
    for (let node = this; node; node = node.parentElement) {
      node.dispatchEvent(event);
      await node.onclick?.(event);
      if (event.cancelBubble) break;
    }
  }
}

// Read the controlled release template. Only element structure and attributes are needed for UI actions.
export function pageDocument(html) {
  const document = new Element('document');
  document.document = document;
  const ids = new Map();
  document.getElementById = id => { assert(ids.has(id), 'Missing UI element #' + id); return ids.get(id); };
  document.createElement = tag => new Element(tag, document);
  let parent = document;
  for (const [, close, tag, attrs] of html.matchAll(/<(\/?)([a-z][\w-]*)\b([^<>]*)>/gi)) {
    if (close) {
      assert.equal(parent.tagName, tag.toUpperCase(), 'Unexpected closing tag </' + tag + '> in release template');
      parent = parent.parentElement;
      continue;
    }
    const node = document.createElement(tag);
    parent.append(node);
    for (const [, key, value] of attrs.matchAll(/([\w-]+)(?:="([^"]*)")?/g)) {
      node.setAttribute(key, value ?? true);
    }
    if (node.id) ids.set(node.id, node);
    if (!['meta', 'link', 'input', 'img', 'br', 'hr'].includes(tag) && !attrs.endsWith('/')) parent = node;
  }
  document.documentElement = document.querySelector('html');
  document.head = document.querySelector('head');
  document.body = document.querySelector('body');
  return document;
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
  await assert.rejects(prepare('ocr'), /integrity/, 'The loader accepted a corrupted OCR model');
  assert.equal(await site.complete(), false, 'An incomplete release was marked offline-ready');
  await prepare('ocr');
  assert.equal(await site.complete(), true, 'Retry did not complete the offline release');
  site.disconnect();
}

export async function openPage(site, scope, base, EditorWorker, temporary, dropped, warm) {
  const html = await site.navigate(), events = new EventTarget();
  const document = pageDocument(html), el = document.getElementById;
  el('catalogs').textContent = html.match(/id="catalogs"[^>]*>([\s\S]*?)<\/script>/)[1];
  const catalogs = JSON.parse(el('catalogs').textContent);
  const start = html.match(/<section id="start-view"([^>]*)>([\s\S]*?)<\/section>/);
  assert(start && !el('start-view').hidden && !el('start-view').querySelector('[data-mode]'),
    'First paint must show the one-screen start panel without mode selection');
  for (const id of ['drop-zone', 'open-pdf', 'sample']) assert(start[2].includes(`id="${id}"`), 'Missing start control ' + id);
  for (const lang of ['ko', 'en']) {
    for (const key of ['open', 'sample', 'dropPdf', 'localFile']) {
      assert(start[2].includes(catalogs[lang]['ui.' + key]), 'Missing first-paint ' + lang + ' text for ' + key);
    }
  }
  const loaderEvents = [];
  let nativeFetches = 0;
  class Worker {
    constructor(url) {
      if (String(url) === base + 'worker.js') return new EditorWorker(url);
      assert.equal(String(url), base + 'assets.js', 'Unknown page worker');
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
    Option: class extends Element {
      constructor(text, value) { super('option', document); this.textContent = text; this.value = value; }
    }, setTimeout, clearTimeout, queueMicrotask,
    fetch() { nativeFetches++; throw Error('Unexpected page fetch'); },
  });
  context.window = context;
  vm.runInContext(site.script(base + 'shell.js'), context);
  assert.equal(document.documentElement.lang, 'en', 'Shell did not select the browser language');
  const coldRequests = site.requests.length;
  // Exercise both first-paint actions before the shared UI module arrives.
  if (temporary) {
    // A user with automatic labels off can open the scan before the lazy OCR transfer.
    const prefs = new Map([['pdf-patch.auto-ocr', 'off']]);
    context.localStorage = { getItem: key => prefs.get(key), setItem: (key, value) => prefs.set(key, value) };
    await el('sample').click();
  } else {
    const drop = new Event('drop', { cancelable: true });
    drop.dataTransfer = { types: ['Files'], files: [new File([dropped], 'private.pdf', { type: 'application/pdf' })] };
    document.dispatchEvent(drop);
    assert(drop.defaultPrevented, 'The shell did not intercept the PDF drop');
  }
  assert(!el('load-meter').hidden, 'The shell did not acknowledge the queued action');
  assert.equal(site.requests.length, coldRequests, 'The queued action fetched before the editor loaded');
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
  function checkStatus(step) {
    assert.notEqual(document.documentElement.dataset.ready, 'false', step + ': ' + el('load-caption').textContent);
    assert(!el('start-error').textContent, step + ': ' + el('start-error').textContent);
    assert(!el('status').classList.contains('error'), step + ': ' + el('status').textContent);
  }
  async function waitFor(step, condition) {
    const deadline = performance.now() + 60000;
    while (!condition()) {
      checkStatus(step);
      assert(performance.now() < deadline, 'Timed out waiting for ' + step + ': ' + el('status').textContent);
      await new Promise(resolve => setTimeout(resolve, 10));
    }
    checkStatus(step);
  }
  await waitFor('queued PDF to open', () => document.documentElement.dataset.ready === 'true' &&
    el('doc-name').textContent === (temporary ? 'mandate-scan.pdf' : 'private.pdf') && !el('open-pdf').disabled);
  assert(!el('editor-actions').hidden && el('start-view').hidden, 'Opening the PDF did not enter the editor');
  assert(document.head.children.some(meta => meta.httpEquiv === 'Content-Security-Policy' &&
    meta.content === "connect-src 'none'"), 'The booted page must close network connections with CSP');
  assert.equal(el('offline-state').dataset.i18n, temporary ? 'web.temporary' : warm ? 'web.offline' : 'web.partial',
    'Unexpected cache status after boot');
  assert(loaderEvents.some(m => m.done === m.total), 'Core asset loading never reached completion');
  async function menu(mode) {
    const advanced = el('advanced');
    const summary = advanced.querySelector('summary');
    assert.equal(summary?.textContent, catalogs.en['ui.advanced'], 'Missing agency and advanced menu label');
    await summary.click();
    assert(advanced.open, 'Advanced menu did not open');
    const item = el('advanced-options').querySelector('button[data-mode="' + mode + '"]');
    assert(item, 'Advanced menu has no button for mode ' + mode);
    await item.click();
    checkStatus('advanced menu mode ' + mode);
    assert(!advanced.open, 'Advanced menu stayed open after choosing mode ' + mode);
  }
  return {
    request: context.pdfPatchTransport.request, loaderEvents, offline: () => el('offline-state').dataset.i18n,
    nativeFetches: () => nativeFetches,
    async openNativeSample() {
      await menu(2);
      await el('design-sample').click();
      assert.equal(el('doc-name').textContent, 'mandate.pdf', 'Form setup did not open the native sample');
      await el('back-editor').click();
      assert(!el('editor-actions').hidden, 'Back to editor did not restore editing controls');
    },
    async fill(id, value) {
      const button = document.querySelector('.f[data-id="' + id + '"] button');
      assert(button, 'Missing field target ' + id);
      await button.click();
      await waitFor('field editor ' + id, () => document.activeElement === el('entry') && !el('editor').hidden);
      el('entry').value = value;
      el('editor').onsubmit(new Event('submit', { cancelable: true }));
      await waitFor('field commit ' + id, () => el('editor').hidden);
    },
    async typeOnPaper(x, y, original, value) {
      // The VM sheet uses one CSS pixel per displayed PDF point.
      const sheet = document.querySelector('.page[data-p="1"]');
      const step = original ? 'printed word' : 'blank paper';
      const pointer = { clientX: x, clientY: y, button: 0, detail: 1 };
      sheet.dispatchEvent(Object.assign(new Event('pointerdown'), pointer));
      sheet.dispatchEvent(Object.assign(new Event('click'), pointer));
      await waitFor(step + ' editor', () => sheet.querySelector('.printed-entry'));
      const input = sheet.querySelector('.printed-entry');
      assert.equal(input.value, original, 'Incorrect initial text for ' + step);
      assert.equal(input.getAttribute('aria-label'), catalogs.en[original ? 'ui.printedText' : 'ui.blankText'],
        'Wrong kind of editor for ' + step);
      assert(document.activeElement === input && !input.readOnly, 'Expected a focused, editable ' + step);
      input.value = value;
      input.onkeydown(Object.assign(new Event('keydown', { cancelable: true }), { key: 'Enter' }));
      await waitFor(step + ' commit', () => !input.isConnected);
    },
    async sealAndDownload(id, photo) {
      await el('mark').click();
      assert.equal(el('mark-target').value, id, 'Seal dialog selected the wrong signature field');
      await el('seal-file').onchange({ target: { files: [new File([photo], 'seal.jpg', { type: 'image/jpeg' })] } });
      checkStatus('seal preview');
      assert(!el('placement').hidden, 'Seal preview did not open');
      await el('confirm-mark').click();
      checkStatus('seal placement');
      await el('download').click();
      await waitFor('PDF download', () => document.download);
      return Buffer.from(await document.download.arrayBuffer());
    },
    async openReceipt() {
      await menu(3);
      assert(!el('receipt').hidden && el('editor-actions').hidden, 'Advanced menu did not open verification');
    },
    async verify(bytes, verdict) {
      const file = new File([bytes], 'submission.pdf', { type: 'application/pdf' });
      await el('submission-file').onchange({ target: { files: [file] } });
      checkStatus('verify ' + verdict);
      assert.equal(el('verdict').textContent, verdict, 'Unexpected verdict in receipt view');
      if (verdict === 'FAIL') assert(el('receipt-sheet').children.some(node => node.className === 'region'),
        'Failed receipt did not highlight the changed region');
      assert(!el('report-download').hidden && el('field-results').children.length, 'Missing receipt report or field results');
    },
  };
}
