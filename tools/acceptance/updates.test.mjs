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
  const stores = new Map(), net = new Map(), requests = [], windows = [];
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
      clients: { async matchAll({ type }) { return type === 'window' ? windows : []; }, async claim() { claims++; } },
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
  // The deployed tabbed UI predates controllerchange. Only reload idle legacy app windows.
  const oldCache = await caches.open('pdf-patch:' + scope + ':' + first);
  await oldCache.put(scope + 'index.html', new Response('<nav class="modes"></nav>'));
  const navigations = [];
  for (const [url, recognizes] of [[scope, false], [scope + 'index.html', true], [scope + 'other', false]]) {
    windows.push({ url, async navigate(to) { navigations.push(to); },
      postMessage(_, [port]) { if (recognizes) port.postMessage(true); port.close(); } });
  }
  await newWorker.lifecycle('activate');
  assert.deepEqual(navigations, [scope]);
  assert.equal(claims, 2);
  assert.equal(stores.size, 1);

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

test('a newly controlling version reloads an idle tab once', async () => {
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
    documentElement: { lang: 'en' }, addEventListener() {},
    getElementById(id) {
      if (!nodes.has(id)) nodes.set(id, { textContent: '{"en":{}}', dataset: {}, append() {} });
      return nodes.get(id);
    },
  };
  const context = vm.createContext({ window: {}, document, navigator: { serviceWorker: events }, location,
    sessionStorage: { getItem: k => memo.get(k), setItem: (k, v) => memo.set(k, v) },
    URL, MessageChannel, setTimeout, clearTimeout });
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
  for (const v of [first, next, next]) {
    events.controller = controller(v);
    events.dispatchEvent(new Event('controllerchange'));
    await idle();
    assert.equal(location.reloads, v === first ? 0 : 1);
  }
  assert.deepEqual([...memo.values()], [next]);
});
