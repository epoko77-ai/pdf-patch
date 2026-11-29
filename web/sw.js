// Only the installer writes to this cache. Request paths and bodies never become keys.
const version = "BUILD_VERSION";
const files = /* BUILD_FILES */ {};
const scope = self.registration.scope;
const prefix = 'pdf-patch:' + scope + ':';
const cacheName = prefix + version;
const urls = new Map(Object.keys(files).map(name => [new URL(name, scope).href, name]));

async function cacheRelease() {
  const cache = await caches.open(cacheName);
  const total = Object.values(files).reduce((sum, [size]) => sum + size, 0);
  let done = 0;
  const existing = new Set((await cache.keys()).map(request => request.url));
  for (const [url, name] of urls) {
    const [size, integrity] = files[name];
    if (existing.has(url)) {
      done += size;
      continue;
    }
    const response = await fetch(url, { integrity, cache: 'no-cache', redirect: 'error',
      credentials: 'omit', mode: 'same-origin' });
    if (!response.ok) throw Error('Offline installation failed: ' + name);
    await cache.put(url, response);
    done += size;
    for (const client of await self.clients.matchAll({ type: 'window', includeUncontrolled: true })) {
      if (client.url.startsWith(scope)) client.postMessage({ version, done, total });
    }
  }
}

let preparing;
function prepare() {
  if (!preparing) preparing = cacheRelease().finally(() => { preparing = undefined; });
  return preparing;
}

self.addEventListener('install', event => event.waitUntil(prepare()));
self.addEventListener('activate', event => event.waitUntil((async () => {
  for (const key of await caches.keys()) {
    if (key.startsWith(prefix) && key !== cacheName) await caches.delete(key);
  }
  await self.clients.claim();
})()));
self.addEventListener('message', event => {
  if (event.data === 'version') {
    event.waitUntil(prepare().then(() => event.ports[0].postMessage({ version, cacheName }),
      () => event.ports[0].postMessage({})));
  }
});
self.addEventListener('fetch', event => {
  const req = event.request;
  const url = new URL(req.url);
  let key = url.href;
  if (req.mode === 'navigate' && (url.pathname === new URL(scope).pathname ||
      url.pathname === new URL('index.html', scope).pathname)) key = new URL('index.html', scope).href;
  if (req.method !== 'GET' || url.origin !== self.location.origin || !urls.has(key)) {
    event.respondWith(Response.error());
    return;
  }
  event.respondWith((async () => {
    const cache = await caches.open(cacheName);
    const cached = await cache.match(key);
    if (cached) return cached;
    // Storage may be evicted between visits. Only fixed build URLs may be repaired.
    if (req.mode === 'navigate') await prepare();
    return (await cache.match(key)) || Response.error();
  })());
});
