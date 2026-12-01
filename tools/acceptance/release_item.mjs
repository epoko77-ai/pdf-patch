import assert from 'node:assert/strict';
import { once } from 'node:events';
import http from 'node:http';
import fs from 'node:fs/promises';
import path from 'node:path';

// Serve both deployments at one disposable origin. The new shell and its
// integrity-checked assets come from the actual --web URL.
export async function firstVisitAfterDeploy(j) {
  const deployed = new URL('./', j.page.url());
  async function get(name) {
    if (j.webDirectory) {
      const file = path.resolve(j.webDirectory, name);
      assert.ok(file.startsWith(j.webDirectory + path.sep));
      const mime = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript',
        '.json': 'application/json', '.css': 'text/css', '.wasm': 'application/wasm' };
      return { body: await fs.readFile(file), type: mime[path.extname(file)] || 'application/octet-stream' };
    }
    const response = await j.page.context().request.get(new URL(name, deployed).href);
    assert.ok(response.ok(), 'Missing release asset ' + name);
    return { body: await response.body(), type: response.headers()['content-type'] };
  }
  const index = await get('index.html');
  const version = index.body.toString().match(/v\/([a-f0-9]{24})\/shell\.js/)?.[1];
  assert.ok(version, 'Deployed index has no content-addressed release');
  const oldHTML = `<nav class="modes">Previous release</nav><script>
    new Worker('./legacy-worker.js');
    navigator.serviceWorker.register('./sw.js', {updateViaCache: 'none'}).then(reg => reg.update());
  </script>`;
  const oldWorker = `
    const index = new URL('index.html', self.registration.scope).href;
    const cache = 'pdf-patch:' + self.registration.scope + ':previous';
    self.oninstall = e => e.waitUntil(caches.open(cache).then(c => c.add(index)).then(() => self.skipWaiting()));
    self.onactivate = e => e.waitUntil(self.clients.claim());
    self.onfetch = e => { if (e.request.mode === 'navigate')
      e.respondWith(caches.open(cache).then(c => c.match(index))); };
  `;
  let updated = false;
  const server = http.createServer(async (req, res) => {
    try {
      const name = new URL(req.url, 'http://localhost').pathname.slice('/editor/'.length);
      const mime = name.endsWith('.js') ? 'text/javascript' : 'text/html';
      if (name === 'legacy-worker.js' || !updated) {
        res.writeHead(200, { 'Content-Type': mime, 'Cache-Control': 'no-store' });
        res.end(name === 'sw.js' ? oldWorker : name === 'legacy-worker.js' ? 'self.onmessage = () => {}' : oldHTML);
        return;
      }
      if (!['', 'index.html', 'sw.js'].includes(name) && !name.startsWith('v/' + version + '/')) {
        res.writeHead(404).end();
        return;
      }
      const response = await get(name || 'index.html');
      res.writeHead(200, { 'Content-Type': response.type,
        'Cache-Control': 'no-store' });
      res.end(response.body);
    } catch { res.writeHead(502).end(); }
  });
  server.listen(0, '127.0.0.1');
  try {
    await once(server, 'listening');
    if (j.webDirectory) await j.page.context().unrouteAll();
    const url = 'http://127.0.0.1:' + server.address().port + '/editor/';
    await j.page.goto(url);
    await j.page.waitForFunction(() => !!navigator.serviceWorker.controller);
    await j.crop('cached-release', 'nav.modes');
    updated = true;
    // This is the user's only navigation after deployment.
    await j.page.goto(url + '?visit=after', { waitUntil: 'commit' });
    await j.page.waitForFunction(v => document.documentElement.dataset.release === v && window.pdfPatchTransport &&
      document.querySelector('#open-pdf') && !document.querySelector('nav.modes'), version, { timeout: j.timeout });
    assert.equal(new URL(j.page.url()).search, '?visit=after');
    await j.crop('after', '#drop-zone');
    j.result.observations.push({ first_visit_release: version });
  } finally {
    server.closeAllConnections();
    server.close();
  }
}
