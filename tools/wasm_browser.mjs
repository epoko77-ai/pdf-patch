// Optional real-engine acceptance check. Serve only the built site on loopback under a Pages subpath.
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const pw = createRequire(import.meta.url)(process.env.PLAYWRIGHT_MODULE || 'playwright');
const site = path.resolve(process.argv[2]);
const samples = fileURLToPath(new URL('../src/pdf_patch/assets/samples/', import.meta.url));
const prefix = '/pdf-patch/';
const mime = { '.js': 'text/javascript', '.mjs': 'text/javascript', '.css': 'text/css',
  '.json': 'application/json', '.html': 'text/html', '.wasm': 'application/wasm' };

async function check(name) {
  let browser, server, phase = 'shell';
  const requests = [], external = [], errors = [];
  try {
    browser = await pw[name].launch({ executablePath: process.env[name.toUpperCase() + '_EXECUTABLE'] });
    server = createServer(async (req, res) => {
      requests.push({ phase, url: req.url });
      const url = new URL(req.url, 'http://localhost');
      if (req.method !== 'GET' || !url.pathname.startsWith(prefix)) return res.writeHead(404).end();
      const file = path.resolve(site, url.pathname.slice(prefix.length) || 'index.html');
      if (!file.startsWith(site + path.sep)) return res.writeHead(404).end();
      try {
        const data = await fs.readFile(file);
        res.writeHead(200, { 'Content-Type': mime[path.extname(file)] || 'application/octet-stream' }).end(data);
      } catch { res.writeHead(404).end(); }
    });
    await new Promise((resolve, reject) => server.once('error', reject).listen(0, '127.0.0.1', resolve));
    const origin = 'http://127.0.0.1:' + server.address().port;
    const context = await browser.newContext({ locale: 'ko-KR', acceptDownloads: true });
    context.setDefaultTimeout(90000);
    context.on('request', req => {
      if (/^https?:/.test(req.url()) && new URL(req.url()).origin !== origin) external.push(req.url());
    });
    const page = await context.newPage();
    page.on('pageerror', e => errors.push(String(e)));
    await page.goto(origin + prefix);
    assert((await page.locator('#start-view h1').innerText()).includes('모든 PDF'));
    assert.equal(await page.locator('#start-view .card:visible').count(), 4);
    assert(await page.locator('#privacy-badge').isVisible());
    assert(!await page.locator('html[data-ready="true"]').count());
    assert(!requests.some(r => /\/runtime\/|\/models\/|\/python.zip$/.test(r.url)));
    phase = 'boot';
    await page.click('#sample');
    await page.waitForSelector('#load-meter:visible');
    await page.waitForSelector('html[data-ready="true"]');
    await page.waitForSelector('#offline-state[data-i18n="web.partial"]');
    assert(!requests.some(r => /\/models\/|\/ort[.-]|\/ocr.mjs/.test(r.url)));
    const ttiMs = await page.evaluate(() => performance.getEntriesByName('pdf-patch-ready')[0].startTime);
    phase = 'edit';
    assert(await page.evaluate(async () => {
      try { await fetch(location.href); return false; }
      catch { return true; }
    }), 'Document CSP allowed a post-boot fetch');
    for (const [i, value] of ['김하늘', '2000. 1. 2.', '서울'].entries()) {
      await page.waitForFunction(id => document.querySelector('#field-list').value === id, 'p1-f0' + (i + 1));
      await page.fill('#entry', value);
      await page.press('#entry', 'Enter');
      await page.waitForFunction(n => document.querySelectorAll('.f.filled').length === n, i + 1);
    }
    assert(!await page.locator('#save').isVisible() && !await page.locator('#personal').isVisible());
    await page.click('#mark');
    await page.setInputFiles('#seal-file', path.join(samples, 'sample-seal.jpg'));
    await page.click('#confirm-mark');
    const downloading = page.waitForEvent('download');
    await page.click('#download');
    const download = await downloading;
    assert.equal(await download.failure(), null);
    const pdf = await fs.readFile(await download.path()), src = await fs.readFile(path.join(samples, 'mandate.pdf'));
    assert(pdf.subarray(0, src.length).equals(src) && pdf.length > src.length);
    phase = 'offline-install';
    await page.click('#prepare-offline');
    await page.waitForSelector('#offline-state[data-i18n="web.offline"]');
    assert(requests.some(r => r.phase === phase && r.url.includes('/models/')));
    phase = 'offline';
    await context.setOffline(true);
    await page.reload();
    await page.click('#scan-sample');
    await page.waitForFunction(() => [...document.querySelector('#field-list').options].some(o =>
      o.textContent.includes('성명')));
    assert.deepEqual(requests.filter(r => ['edit', 'offline'].includes(r.phase)), []);
    assert.deepEqual(external, []);
    assert.deepEqual(errors, []);
    return { name, ok: true, tti_ms: ttiMs, output_bytes: pdf.length, post_boot_edit_requests: 0 };
  } catch (e) {
    return { name, ok: false, error: String(e.message).slice(-3500) };
  } finally {
    await browser?.close();
    if (server?.listening) await new Promise(resolve => server.close(resolve));
  }
}
for (const name of ['chromium', 'webkit']) {
  const result = await check(name);
  console.log(JSON.stringify(result));
  if (!result.ok) process.exitCode = 1;
}
