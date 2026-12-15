// This worker only receives a release group and a reply port. It never receives document data.
const base = new URL('./', self.location.href);
const cacheName = 'pdf-patch:' + new URL('../../', base).href + ':' + base.pathname.split('/').at(-2);
let manifest;
async function readGroup({ group, persist }) {
  if (group !== 'core' && group !== 'ocr') throw Error('Unknown asset group');
  manifest ??= await (await fetch(new URL('manifest.json', base), { cache: 'no-store', redirect: 'error', mode: 'same-origin' })).json();
  let cache = persist && await caches.open(cacheName).catch(() => null);
  const entries = Object.entries(manifest.assets).filter(([, item]) => item.group === group);
  const buffers = {};
  const total = entries.reduce((sum, [, item]) => sum + item.size, 0);
  let done = 0, last = 0;
  function advance(n) {
    done += n;
    if (done === total || performance.now() - last > 100) {
      self.postMessage({ done, total });
      last = performance.now();
    }
  }
  self.postMessage({ done, total });
  for (const [name, item] of entries) {
    const url = new URL(name, base);
    const script = /\.m?js$/.test(name);
    if (url.origin !== base.origin || !url.href.startsWith(base.href)) throw Error('Invalid release path');
    const stored = cache && await cache.match(url).catch(() => null);
    if (stored || (script && !cache)) {
      if (stored && !script) buffers[name] = await stored.arrayBuffer();
      advance(item.size);
      continue;
    }
    const res = await fetch(url, { mode: 'same-origin', redirect: 'error', credentials: 'omit' });
    if (!res.ok) throw Error('Missing release asset: ' + name);
    const reader = res.body.getReader(), bytes = new Uint8Array(item.size);
    let pos = 0;
    for (;;) {
      const { value, done: end } = await reader.read();
      if (end) break;
      bytes.set(value, pos);
      pos += value.length;
      advance(value.length);
    }
    const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
    if (pos !== item.size || Array.from(hash, b => b.toString(16).padStart(2, '0')).join('') !== item.sha256)
      throw Error('Release integrity check failed: ' + name);
    if (cache) {
      try {
        await cache.put(url, new Response(bytes, { headers: { 'Content-Type': res.headers.get('Content-Type') ||
          (script ? 'text/javascript' : 'application/octet-stream') } }));
      } catch { cache = null; }
    }
    if (!script) buffers[name] = bytes.buffer;
  }
  self.postMessage({ buffers, wheel: manifest.pymupdf, persisted: !!cache }, Object.values(buffers));
}
// Free faces live outside the release folder so every release shares one cached copy.
async function readFont({ font, persist }) {
  if (!/^[A-Za-z0-9]+-[0-9]{3}\.ttf$/.test(font)) throw Error('Invalid font name');
  manifest ??= await (await fetch(new URL('manifest.json', base), { cache: 'no-store', redirect: 'error', mode: 'same-origin' })).json();
  const item = manifest.fonts?.[font];
  if (!item) throw Error('Font not published: ' + font);
  const url = new URL('../../fonts/' + font, base);
  const cache = persist && await caches.open('pdf-patch:' + new URL('../../', base).href + ':fonts').catch(() => null);
  const valid = async data => data && data.byteLength === item.size && Array.from(
    new Uint8Array(await crypto.subtle.digest('SHA-256', data)), b => b.toString(16).padStart(2, '0')).join('') === item.sha256;
  let bytes = cache && await cache.match(url).then(r => r && r.arrayBuffer()).catch(() => null);
  if (!(await valid(bytes))) {
    // A copy from another release or a damaged entry is replaced, never trusted.
    if (bytes && cache) await cache.delete(url).catch(() => {});
    const abort = new AbortController();
    const timer = setTimeout(() => abort.abort(), 30000);
    try {
      const res = await fetch(url, { mode: 'same-origin', redirect: 'error', credentials: 'omit',
                                     cache: bytes ? 'reload' : 'default', signal: abort.signal });
      if (!res.ok) throw Error('Missing font: ' + font);
      bytes = await res.arrayBuffer();
    } finally { clearTimeout(timer); }
    if (!(await valid(bytes))) throw Error('Font integrity check failed: ' + font);
  }
  if (cache) await cache.put(url, new Response(bytes.slice(0), { headers: { 'Content-Type': 'font/ttf' } })).catch(() => {});
  self.postMessage({ bytes }, [bytes]);
}
self.onmessage = ({ data }) => {
  (data.font ? readFont(data) : readGroup(data)).catch(error => self.postMessage({ error: error.message }));
};
