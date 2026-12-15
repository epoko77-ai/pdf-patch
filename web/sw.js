// Only build-inventoried application URLs may enter a release cache.
const version = "BUILD_VERSION";
const files = /* BUILD_FILES */ {};
const scope = self.registration.scope;
const prefix = 'pdf-patch:' + scope + ':';
const cacheName = prefix + version;
const urls = new Map(Object.entries(files).map(([name, item]) => [new URL(name, scope).href, item]));
const index = new URL('index.html', scope).href;
const manifest = new URL('v/' + version + '/manifest.json', scope).href;
const network = { mode: 'same-origin', redirect: 'error', credentials: 'omit' };

async function shellFile(cache, url, integrity, installing = false) {
  const hit = cache && await cache.match(url).catch(() => null);
  if (hit) return hit;
  const res = await fetch(url, { ...network, integrity,
    ...(url === index || url === manifest ? { cache: 'no-store' } : {}) });
  if (!res.ok) throw Error('Missing application asset');
  if (cache) {
    try { await cache.put(url, res.clone()); }
    catch (error) { if (installing) throw error; }
  }
  return res;
}

self.addEventListener('install', event => event.waitUntil((async () => {
  const cache = await caches.open(cacheName);
  await Promise.all(Array.from(urls, ([url, [group, hash]]) =>
    group === 'shell' && shellFile(cache, url, hash, true)));
  await self.skipWaiting();
})()));
self.addEventListener('activate', event => event.waitUntil((async () => {
  // An already open editor can still need its own lazy OCR assets after another tab updates.
  const workers = await self.clients.matchAll({ type: 'worker', includeUncontrolled: true });
  const live = new Set(workers.map(client => releaseFor(client.url)));
  for (const key of await caches.keys()) {
    if (!key.startsWith(prefix) || key === cacheName || key === prefix + 'fonts' ||
        live.has(key.slice(prefix.length))) continue;
    await caches.delete(key);
  }
  await self.clients.claim();
  const windows = await self.clients.matchAll({ type: 'window' });
  await Promise.all(windows.map(async client => {
    const url = new URL(client.url);
    if (![scope, index].includes(url.origin + url.pathname) || await currentShell(client)) return;
    // Navigation fetches may need this worker to finish activation.
    client.navigate(client.url).catch(() => {
      try { client.postMessage({type: 'pdf-patch:retry-navigation', version}); }
      catch {} // The tab may have closed during the navigation.
    });
  }));
})()));

function currentShell(client) {
  const { port1, port2 } = new MessageChannel();
  return new Promise(resolve => {
    function finish(ready) { clearTimeout(timer); port1.close(); resolve(ready); }
    const timer = setTimeout(() => finish(false), 500);
    port1.onmessage = event => finish(event.data === version);
    try { client.postMessage({type: 'pdf-patch:shell-version', version}, [port2]); }
    catch { finish(true); } // The window can close between enumeration and delivery.
  });
}
self.addEventListener('message', event => {
  if (event.data !== 'status' || !event.ports[0]) return;
  event.waitUntil((async () => {
    try {
      const cache = await caches.open(cacheName);
      const stored = new Set((await cache.keys()).map(req => req.url));
      event.ports[0].postMessage({ version, cacheName, complete: [...urls.keys()].every(url => stored.has(url)) });
    } catch {
      event.ports[0].postMessage({ version });
    }
  })());
});

function releaseFor(url) {
  return url.startsWith(scope) && /^v\/([a-f0-9]{24})\//.exec(url.slice(scope.length))?.[1];
}

async function networkFirst(key, cache) {
  let response;
  try {
    response = await fetch(key, { ...network, cache: 'no-store',
      ...(key === manifest ? { integrity: urls.get(key)[1] } : {}) });
  } catch (error) {
    const offline = cache && await cache.match(key);
    if (offline) return offline;
    throw error;
  }
  if (response.ok && key === index) {
    const html = await response.clone().text();
    const next = /src="\.\/v\/([a-f0-9]{24})\/shell\.js"/.exec(html)?.[1];
    if (next && next !== version) {
      // Install the matching allowlist before the navigation requests its versioned scripts.
      const reg = await self.registration.update();
      const worker = reg.installing || reg.waiting;
      if (worker) await new Promise(resolve => {
        function changed() {
          if (worker.state === 'installing') return;
          worker.removeEventListener('statechange', changed);
          resolve();
        }
        worker.addEventListener('statechange', changed);
        changed();
      });
    }
  }
  // Install already cached an integrity-checked offline copy of both files.
  return response;
}

async function releaseFile(key) {
  const release = releaseFor(key);
  if (!release || new URL(key).search) return Response.error();
  const name = prefix + release;
  if (!(await caches.keys()).includes(name)) return Response.error();
  const cache = await caches.open(name);
  const base = scope + 'v/' + release + '/';
  const inventory = await cache.match(base + 'manifest.json');
  if (!inventory) return Response.error();
  const path = key.slice(base.length);
  if (path === 'manifest.json') {
    try { return await fetch(key, { ...network, cache: 'no-store' }); }
    catch { return inventory; }
  }
  const assets = (await inventory.json()).assets;
  if (!Object.hasOwn(assets, path)) return Response.error();
  return await cache.match(key) || fetch(key, network);
}

self.addEventListener('fetch', event => {
  const req = event.request;
  const url = new URL(req.url);
  const path = url.origin + url.pathname;
  const key = req.mode === 'navigate' && (path === scope || path === index) ? index : url.href;
  if (req.method !== 'GET') {
    event.respondWith(Response.error());
    return;
  }
  // Published free faces are content-checked by the asset helper against the release manifest.
  if (url.href.startsWith(scope + 'fonts/') && !url.search && /^[A-Za-z0-9]+-[0-9]{3}\.ttf$/.test(url.href.slice(scope.length + 6))) {
    // Forward the helper's own request so its cache mode (a reload after a bad copy) applies.
    event.respondWith(fetch(req));
    return;
  }
  event.respondWith((async () => {
    if (!urls.has(key)) return releaseFile(key);
    const cache = await caches.open(cacheName).catch(() => null);
    if (key === index || key === manifest) return networkFirst(key, cache);
    const [group, integrity] = urls.get(key);
    if (group === 'shell') return shellFile(cache, key, integrity);
    // The asset loader streams, checks and commits large downloads.
    return (cache && await cache.match(key).catch(() => null)) || fetch(key, network);
  })());
});
