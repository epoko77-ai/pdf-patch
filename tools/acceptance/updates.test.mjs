// Two in-memory releases under a Pages project path. No documents or build artifacts needed.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import vm from 'node:vm';

const scope = 'https://example.test/pdf-patch/';
const first = 'a'.repeat(24), next = 'b'.repeat(24);
const html = v => '<script src="./v/' + v + '/shell.js"></script>';

test('fresh index and manifest, immediate activation and offline reuse', async () => {
  const template = await readFile(new URL('../../web/sw.js', import.meta.url), 'utf8');
  const stores = new Map(), net = new Map(), requests = [], windows = [], workers = [];
  const caches = {
    async keys() { return [...stores.keys()]; },
    async delete(name) { return stores.delete(name); },
    async open(name) {
      if (!stores.has(name)) stores.set(name, new Map());
      const store = stores.get(name);
      return {
        async put(url, response) { store.set(url, response.clone()); },
        async match(url) { return store.get(url)?.clone(); },
      };
    },
  };
  let waits = 0, claims = 0, updates = 0, online = true;
  function release(v) {
    const manifest = 'v/' + v + '/manifest.json', shell = 'v/' + v + '/shell.js';
    const files = Object.fromEntries(['index.html', manifest, shell].map(key => [key, ['shell', 'test-digest']]));
    net.set(scope + 'index.html', html(v));
    net.set(scope + manifest, JSON.stringify({ assets: { 'shell.js': {} }, build: v }));
    net.set(scope + shell, v);
    return { files, manifest, shell };
  }
  function worker(v, files) {
    const events = {};
    const self = {
      registration: { scope, async update() { updates++; await installNew(); return {}; } },
      clients: { async matchAll({ type }) { return type === 'window' ? windows : workers; }, async claim() { claims++; } },
      async skipWaiting() { waits++; },
      addEventListener(name, cb) { events[name] = cb; },
    };
    async function fetch(url, opts) {
      requests.push({ url, ...opts });
      if (!online) throw TypeError('Offline');
      return net.has(url) ? new Response(net.get(url)) : new Response(null, { status: 404 });
    }
    vm.runInNewContext(template.replace('"BUILD_VERSION"', JSON.stringify(v))
      .replace('/* BUILD_FILES */ {}', JSON.stringify(files)), { self, URL, Response, caches, fetch, MessageChannel, setTimeout, clearTimeout });
    function lifecycle(name) {
      let promise;
      events[name]({ waitUntil(p) { promise = p; } });
      return promise;
    }
    function get(path, mode = 'cors') {
      let result;
      events.fetch({ request: { url: scope + path, method: 'GET', mode }, respondWith(p) { result = p; } });
      return result;
    }
    return { lifecycle, get };
  }

  const a = release(first), oldWorker = worker(first, a.files);
  await oldWorker.lifecycle('install');
  await oldWorker.lifecycle('activate');
  const b = release(next), newWorker = worker(next, b.files);
  const installNew = () => newWorker.lifecycle('install');
  assert.equal(await (await oldWorker.get('', 'navigate')).text(), html(next));
  assert.equal(updates, 1);
  assert.equal(waits, 2);
  // A navigation still under the old controller can read only the new installation's known assets.
  assert.equal(await (await oldWorker.get(b.shell)).text(), next);
  const beforeUnknown = requests.length;
  assert.equal((await oldWorker.get('v/' + next + '/private.pdf')).type, 'error');
  assert.equal(requests.length, beforeUnknown);
  // An active editor worker and an unrecognized old shell must not suppress migration.
  workers.push({ url: scope + 'v/' + first + '/worker.js' });
  const navigations = [];
  for (const [url, release] of [[scope, null], [scope + '?edit', first], [scope + 'index.html', next],
    [scope + 'other', null]]) {
    windows.push({ url, async navigate(to) { navigations.push(to); },
      postMessage(message, [port]) {
        assert.equal(message.type, 'pdf-patch:shell-version');
        assert.equal(message.version, next);
        if (release) port.postMessage(release);
        port.close();
      } });
  }
  await newWorker.lifecycle('activate');
  assert.deepEqual(navigations.sort(), [scope, scope + '?edit']);
  assert.equal(claims, 2);
  assert.equal(stores.size, 2);

  for (const [key, mode, url] of [['', 'navigate', 'index.html'], ['index.html', 'cors', 'index.html'],
    [b.manifest, 'cors', b.manifest]]) {
    const body = net.get(scope + url);
    online = true;
    assert.equal(await (await newWorker.get(key, mode)).text(), body);
    assert.equal(requests.at(-1).cache, 'no-store');
    assert.equal(requests.at(-1).url, scope + url);
    net.delete(scope + url);
    assert.equal((await newWorker.get(key, mode)).status, 404);
    online = false;
    assert.equal(await (await newWorker.get(key, mode)).text(), body);
    net.set(scope + url, body);
  }
});

test('the shell gives the activating worker the displayed release and retries a failed navigation once', async () => {
  const script = await readFile(new URL('../../web/shell.js', import.meta.url), 'utf8');
  const document = {currentScript: {src: scope + 'v/' + first + '/shell.js'}, addEventListener() {},
    documentElement: {dataset: {}}};
  const sw = new EventTarget();
  let reloads = 0;
  vm.runInNewContext(script, {document, window: {}, navigator: {language: 'ko', serviceWorker: sw},
    location: {reload() { reloads++; }}, matchMedia: () => ({}), URL, AbortController});
  const data = {type: 'pdf-patch:shell-version', version: next};
  const {port1, port2} = new MessageChannel();
  const reply = new Promise(resolve => { port1.onmessage = e => resolve(e.data); });
  sw.dispatchEvent(Object.assign(new Event('message'), {data, ports: [port2]}));
  assert.equal(await reply, first);
  port1.close();
  assert.equal(document.documentElement.dataset.activating, next);
  for (let i = 0; i < 2; i++) sw.dispatchEvent(Object.assign(new Event('message'), {
    data: {type: 'pdf-patch:retry-navigation', version: next},
  }));
  assert.equal(reloads, 1);
});

test('native analysis reports progress, stalls visibly, and a running editor updates once', async () => {
  const app = await readFile(new URL('../../web/app.mjs', import.meta.url), 'utf8');
  const events = new EventTarget(), nodes = new Map(), memo = new Map();
  const location = { reloads: 0, reload() { this.reloads++; } };
  function controller(v) {
    return { scriptURL: scope + 'sw.js', postMessage(_, [port]) { port.postMessage({ version: v }); port.close(); } };
  }
  events.controller = controller(first);
  let updates = 0;
  events.register = async (url, options) => {
    assert.equal(url.href, scope + 'sw.js');
    assert.equal(options.updateViaCache, 'none');
    return { active: events.controller, async update() { updates++; } };
  };
  const document = {
    documentElement: { lang: 'en', dataset: {} }, head: { append() {} }, createElement: () => ({}), addEventListener() {},
    getElementById(id) {
      if (!nodes.has(id)) nodes.set(id, { textContent: JSON.stringify({en: {
        'web.analysis': 'Analyzing', 'web.eta': 'about {s}s', 'web.failed': 'Stopped', 'web.stalled': 'Watchdog expired',
      }}), dataset: {}, append() {}, removeAttribute() {} });
      return nodes.get(id);
    },
  };
  let stalled, editor, upload;
  const groups = [];
  class Worker {
    constructor(url) { this.assets = url.pathname.endsWith('/assets.js'); if (!this.assets) editor = this; }
    postMessage(data) {
      if (this.assets) {
        groups.push(data.group);
        queueMicrotask(() => this.onmessage({ data: { buffers: {}, wheel: 'test' } }));
      } else if (data.op === 'boot') queueMicrotask(() => this.onmessage({ data: { id: data.id } }));
      else upload = data.id;
    }
    terminate() { this.terminated = true; }
  }
  const context = vm.createContext({ window: {}, document, navigator: { serviceWorker: events }, location,
    sessionStorage: { getItem: k => memo.get(k), setItem: (k, v) => memo.set(k, v) },
    URL, MessageChannel, Worker, performance, Response, clearTimeout,
    setTimeout(fn, ms) {
      if (ms === 45000) { stalled = fn; return; }
      return setTimeout(fn, ms);
    } });
  const sharedUI = new vm.SourceTextModule('', { context });
  await sharedUI.link(() => {});
  await sharedUI.evaluate();
  const module = new vm.SourceTextModule(app, { context,
    initializeImportMeta(meta) { meta.url = scope + 'v/' + first + '/app.mjs'; },
    importModuleDynamically: () => sharedUI });
  await module.link(() => {});
  await module.evaluate();
  const idle = () => new Promise(resolve => setTimeout(resolve, 20));
  await idle();
  assert.equal(updates, 1);
  assert.equal(location.reloads, 0);
  const result = context.window.pdfPatchTransport.request('/api/upload?name=test.pdf', {method: 'POST'});
  await idle();
  assert.equal(document.documentElement.dataset.ready, 'true');
  assert.deepEqual(groups, ['core']);
  assert.ok(upload);
  editor.onmessage({ data: {id: upload, analysis: {done: 0, total: 1}} });
  assert.match(nodes.get('load-caption').textContent, /Analyzing · 0 \/ 1 · about 1s/);
  for (const v of [first, next, next]) {
    events.controller = controller(v);
    events.dispatchEvent(new Event('controllerchange'));
    await idle();
    assert.equal(location.reloads, v === first ? 0 : 1);
  }
  assert.deepEqual([...memo.values()], [next]);
  stalled();
  await assert.rejects(result, /Watchdog expired/);
  assert.equal(editor.terminated, true);
  assert.equal(nodes.get('load-meter').hidden, false);
  assert.match(nodes.get('load-caption').textContent, /Watchdog expired/);
});
