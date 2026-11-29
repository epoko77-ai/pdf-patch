// Every network URL and cache key comes from the build, never from a document.
const version = "BUILD_VERSION";
const files = /* BUILD_FILES */ {};
const scope = self.registration.scope;
const prefix = 'pdf-patch:' + scope + ':';
const cacheName = prefix + version;
const urls = new Map(Object.entries(files).map(([name, item]) => [new URL(name, scope).href, item]));

async function shellFile(cache, url, integrity, installing = false) {
  const hit = await cache.match(url).catch(() => null);
  if (hit) return hit;
  const res = await fetch(url, { integrity, mode: 'same-origin', redirect: 'error', credentials: 'omit' });
  if (!res.ok) throw Error('Missing application asset');
  try { await cache.put(url, res.clone()); }
  catch (error) { if (installing) throw error; }
  return res;
}

self.addEventListener('install', event => event.waitUntil((async () => {
  const cache = await caches.open(cacheName);
  await Promise.all(Array.from(urls, ([url, [group, hash]]) =>
    group === 'shell' && shellFile(cache, url, hash, true)));
})()));
self.addEventListener('activate', event => event.waitUntil((async () => {
  for (const key of await caches.keys()) {
    if (key.startsWith(prefix) && key !== cacheName) await caches.delete(key);
  }
  await self.clients.claim();
})()));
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
self.addEventListener('fetch', event => {
  const req = event.request;
  const url = new URL(req.url);
  let key = url.href;
  if (req.mode === 'navigate' && (url.pathname === new URL(scope).pathname ||
      url.pathname === new URL('index.html', scope).pathname) && url.origin === self.location.origin) {
    key = new URL('index.html', scope).href;
  }
  if (req.method !== 'GET' || !urls.has(key)) {
    event.respondWith(Response.error());
    return;
  }
  event.respondWith((async () => {
    const [group, integrity] = urls.get(key);
    const cache = await caches.open(cacheName).catch(() => null);
    if (group === 'shell' && cache) return shellFile(cache, key, integrity);
    const hit = cache && await cache.match(key).catch(() => null);
    // The asset loader streams, checks and commits large downloads. Forward only the fixed URL.
    return hit || fetch(key, { mode: 'same-origin', redirect: 'error', credentials: 'omit' });
  })());
});
