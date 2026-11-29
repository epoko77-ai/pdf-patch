// Playwright disk routes only. Include dedicated workers in the audit via BrowserContext.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs/promises';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { brotliCompressSync, gzipSync, constants } from 'node:zlib';

const require = createRequire(import.meta.url);
const pw = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const site = path.resolve(process.argv[2]);
const root = fileURLToPath(new URL('../', import.meta.url));
const origin = 'https://pdf-patch.test';
const files = new Map();
async function inventory(directory) {
  for (const entry of await fs.readdir(directory, { withFileTypes: true })) {
    const file = path.join(directory, entry.name);
    if (entry.isDirectory()) await inventory(file);
    else if (entry.isFile()) {
      const relative = path.relative(site, file);
      const body = await fs.readFile(file);
      files.set('/' + relative, { body, raw: body.length, gzip: gzipSync(body, { level: 9 }).length,
        br: brotliCompressSync(body, { params: { [constants.BROTLI_PARAM_QUALITY]: 6 } }).length });
    }
  }
}
await inventory(site);
const totals = entries => Object.fromEntries(['raw', 'gzip', 'br'].map(k =>
  [k, Array.from(entries).reduce((sum, item) => sum + item[k], 0)]));
const mime = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript',
  '.css': 'text/css', '.json': 'application/json', '.wasm': 'application/wasm' };

async function test(name) {
  const stats = { name, launched: false, errors: [], routes: [], external: [], afterBoot: [] };
  let browser, ready = false;
  const transfers = [];
  const requests = [];
  try {
    const executablePath = process.env[name.toUpperCase() + '_EXECUTABLE'];
    browser = await pw[name].launch({ executablePath, timeout: 15000 });
    stats.launched = true;
    stats.version = browser.version();
    const context = await browser.newContext({ serviceWorkers: 'block', acceptDownloads: true });
    context.setDefaultTimeout(45000);
    const page = await context.newPage();
    context.on('request', request => {
      if (!/^https?:/.test(request.url())) return;
      if (new URL(request.url()).origin !== origin) stats.external.push(request.url());
      requests.push({ request, after: ready });
    });
    page.on('pageerror', e => stats.errors.push(String(e.message)));
    page.on('console', message => {
      if (message.type() === 'error') stats.errors.push(message.text());
    });
    await context.route('**/*', async route => {
      const request = route.request();
      const url = new URL(request.url());
      if (url.protocol === 'blob:' || url.protocol === 'data:') return route.continue();
      stats.routes.push(url.href);
      const entry = files.get(url.pathname === '/' ? '/index.html' : url.pathname);
      if (url.origin !== origin || !entry || request.method() !== 'GET' || ready) {
        stats.errors.push('Rejected request: ' + request.method() + ' ' + url.href);
        return route.abort();
      }
      transfers.push(entry);
      await route.fulfill({ body: entry.body, contentType: mime[path.extname(url.pathname)] ??
        (url.pathname === '/' ? 'text/html' : 'application/octet-stream') });
    });
    await page.goto(origin + '/');
    await page.waitForFunction(() => document.documentElement.dataset.ready ||
      document.querySelector('#status')?.textContent.startsWith('편집기를 열 수 없습니다.'), null, { timeout: 150000 });
    assert.equal(await page.locator('html').getAttribute('data-ready'), 'true', await page.locator('#status').innerText());
    ready = true;
    stats.tti_ms = await page.evaluate(() => performance.getEntriesByName('pdf-patch-ready')[0].startTime);
    const readyEpoch = await page.evaluate(() => performance.timeOrigin) + stats.tti_ms;
    stats.samples = [];
    for (const name of ['mandate.pdf', 'mandate-scan.pdf']) {
      const sample = path.join(root, 'src/pdf_patch/assets/samples', name);
      const source = await fs.readFile(sample);
      await page.evaluate(({ name, bytes }) => {
        const dataTransfer = new DataTransfer();
        dataTransfer.items.add(new File([new Uint8Array(bytes)], name, { type: 'application/pdf' }));
        document.querySelector('#drop').dispatchEvent(new DragEvent('drop', { bubbles: true, dataTransfer }));
      }, { name, bytes: Array.from(source) });
      await page.waitForFunction(name => document.querySelector('#filename').textContent === name &&
        !document.querySelector('#file').disabled, name, { timeout: 120000 });
      const inputs = page.locator('#fields input');
      assert.equal(await inputs.first().getAttribute('aria-label'), '성명');
      await inputs.first().fill('김하늘');
      const downloading = page.waitForEvent('download');
      await page.locator('#save').click();
      const download = await downloading;
      assert.equal(await download.failure(), null);
      const output = await fs.readFile(await download.path());
      assert(output.length > source.length && output.subarray(0, source.length).equals(source));
      execFileSync(path.join(root, '.venv/bin/python'), ['-BI', path.join(root, 'tools/wasm_probe.py'),
        'download', sample], { input: output });
      await page.locator('#file:enabled').waitFor();
      stats.samples.push({ name, fields: await inputs.count(), bytes: output.length });
    }
    stats.afterBoot = requests.filter(({ request, after }) =>
      after || request.timing().startTime >= readyEpoch).map(({ request }) => request.url());
    assert.deepEqual(stats.external, []);
    assert.deepEqual(stats.afterBoot, []);
    assert.deepEqual(stats.errors, []);
    stats.ok = true;
  } catch (e) {
    stats.failure = String(e.message).split('Call log:')[0].slice(-4800);
  } finally {
    await browser?.close();
  }
  if (stats.launched) stats.transferred = totals(transfers);
  return stats;
}

const result = { staged_files: files.size, inventory: totals([...files.values()]), engines: [] };
for (const name of ['chromium', 'webkit']) result.engines.push(await test(name));
console.log(JSON.stringify(result, null, 2));
if (!result.engines.every(x => x.ok)) process.exitCode = 1;
