#!/usr/bin/env node
import fs from 'node:fs/promises';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { createRequire } from 'node:module';
import { parseArgs } from 'node:util';
import { Journey, python, reason, root } from './browser.mjs';
import { items } from './items.mjs';
import { pipeDesktop, routeSite } from './live_sweep.mjs';

const { values } = parseArgs({ options: {
  fixtures: { type: 'string' }, web: { type: 'string' }, output: { type: 'string' },
  'desktop-pipe': { type: 'boolean' }, 'web-dir': { type: 'string' },
  'real-fixtures': { type: 'string' }, items: { type: 'string' }, help: { type: 'boolean', short: 'h' },
} });
if (values.help || !values.fixtures) {
  console.log('node tools/acceptance/run.mjs --fixtures DIR [--real-fixtures DIR] [--desktop-pipe] [--web URL | --web-dir DIR] [--output DIR] [--items 16,17,18]\n' +
    'Runs checks 1–17 and 19 per edition and check 18 on the web. Supply the two hand-test PDFs for checks 16–17.\n' +
    '--output chooses a new run directory. Default: out/acceptance-runs/<timestamp>.');
  process.exit(values.help ? 0 : 2);
}
if (values.web && !['http:', 'https:'].includes(new URL(values.web).protocol)) throw Error('--web requires an HTTP(S) URL');
if (values.web && values['web-dir']) throw Error('Choose --web or --web-dir');
const webDirectory = values['web-dir'] && path.resolve(values['web-dir']);
if (webDirectory) await fs.access(path.join(webDirectory, 'index.html'));
const webURL = webDirectory ? 'https://pdf-patch.test/' : values.web;
const selected = values.items === undefined ? items.map((_, i) => i + 1) : values.items.split(',').map(Number);
if (selected.some(n => !Number.isInteger(n) || n < 1 || n > items.length) || new Set(selected).size !== selected.length) {
  throw Error('--items requires distinct checklist numbers from 1 through ' + items.length);
}
const fixtures = path.resolve(values.fixtures);
const realFixtures = path.resolve(values['real-fixtures'] || path.join(fixtures, '../realtest'));
const output = path.resolve(values.output || path.join(root, 'out/acceptance-runs', new Date().toISOString().replace(/:/g, '-')));
await fs.mkdir(path.dirname(output), { recursive: true });
await fs.mkdir(output); // Never mix stale evidence from a previous run.
const viewport = { width: 1360, height: 920 };
const results = [];
const editions = webURL ? ['desktop', 'web'] : ['desktop'];
const activeServers = new Set();

function startServer() {
  // This is the same entry point as pdf-patch ui --no-browser. Isolated mode
  // keeps the current directory and PYTHONPATH off Python's import path.
  const child = spawn(python, ['-BIu', '-m', 'pdf_patch.cli', 'ui', '--no-browser'], {
    cwd: root, stdio: ['ignore', 'pipe', 'pipe'],
  });
  activeServers.add(child);
  let stdout = '', stderr = '';
  const ready = new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(Error('desktop UI startup timed out')), 30000);
    child.stdout.on('data', chunk => {
      stdout = (stdout + chunk).slice(-8192);
      // Wait for a whole line so a chunk boundary cannot truncate the launch token.
      for (const line of stdout.split(/\r?\n/).slice(0, -1)) {
        const match = line.match(/http:\/\/127\.0\.0\.1:\d+\/\?t=[A-Za-z0-9_-]+/);
        if (match) { clearTimeout(timer); resolve(match[0]); }
      }
    });
    child.stderr.on('data', chunk => { stderr = (stderr + chunk).slice(-8192); });
    child.once('error', error => { clearTimeout(timer); reject(error); });
    child.once('close', code => {
      clearTimeout(timer);
      activeServers.delete(child);
      reject(Error('desktop UI exited (' + code + '): ' + (stderr.trim().split('\n').at(-1) || 'no URL')));
    });
  });
  return { child, ready };
}

async function stopServer(child) {
  if (!child || child.exitCode !== null || child.signalCode !== null || !child.pid) return;
  const closed = once(child, 'close');
  const force = setTimeout(() => child.kill('SIGKILL'), 3000);
  child.kill('SIGINT');
  try { await closed; }
  finally { clearTimeout(force); }
}
for (const [signal, code] of [['SIGINT', 130], ['SIGTERM', 143]]) {
  process.once(signal, () => {
    for (const child of activeServers) child.kill('SIGTERM');
    process.exit(code);
  });
}

function short(message) {
  return message.split('\n').find(s => s.trim())?.slice(0, 320) || 'unknown error';
}
function setupReason(error) {
  const msg = reason(error);
  const cause = msg.split('\n').find(line => /Permission denied|Operation not permitted|FATAL:/.test(line));
  return short(msg) + (cause && !short(msg).includes(cause.trim()) ? ' · ' + short(cause.trim()) : '');
}
async function saveReport() {
  await fs.writeFile(path.join(output, 'report.json'), JSON.stringify({ items: results }, null, 2) + '\n');
  const rows = ['| Checklist item | ' + editions.join(' | ') + ' |',
    '| --- | ' + editions.map(() => '---').join(' | ') + ' |'];
  for (const number of selected) {
    const i = number - 1;
    const cells = editions.map(edition => {
      const r = results.find(r => r.item === i + 1 && r.edition === edition);
      if (!r) return items[i][2] && items[i][2] !== edition ? '—' : 'Pending';
      return '[' + r.status + '](' + (r.video || r.directory + '/') + ') ' +
        (r.pass ? '' : short(r.reason).replaceAll('|', '\\|') + ' ') + '(' + (r.timings.total_ms / 1000).toFixed(1) + ' s)';
    });
    rows.push('| ' + (i + 1) + '. ' + items[i][0] + ' | ' + cells.join(' | ') + ' |');
  }
  await fs.writeFile(path.join(output, 'summary.md'), rows.join('\n') + '\n');
}

async function runItem(browser, launchError, edition, index) {
  const [title, perform] = items[index];
  const dir = edition + '/item-' + (index + 1);
  const directory = path.join(output, dir);
  await fs.mkdir(directory, { recursive: true });
  const result = { item: index + 1, title, edition, directory: dir, pass: false, status: 'FAIL',
    reason: '', timings: { steps: [] }, observations: [], pdfs: [], failures: [], video: null };
  const start = performance.now();
  const timeout = edition === 'web' ? 180000 : 60000;
  let server, context, page, video, j, isolatedBrowser;
  try {
    const startup = performance.now();
    let url = webURL;
    try {
      if (edition === 'desktop' && !values['desktop-pipe']) {
        server = startServer();
        try { url = await server.ready; }
        catch (e) {
          if (launchError) result.failures.push(launchError);
          throw e;
        }
      }
      if (launchError) throw Error(launchError);
      if (values['desktop-pipe']) {
        // Closing a context exits single-process Chromium. Isolate checklist items.
        isolatedBrowser = await chromium.launch({ headless: true, ...(process.env.PW_CHANNEL ? { channel: process.env.PW_CHANNEL } : {}),
          args: ['--single-process', '--in-process-gpu', '--disable-gpu'] });
      }
      context = await (isolatedBrowser || browser).newContext({ locale: 'ko-KR', viewport, acceptDownloads: true,
        serviceWorkers: webDirectory && index !== 17 ? 'block' : 'allow',
        recordVideo: { dir: directory, size: viewport } });
      context.setDefaultTimeout(edition === 'web' ? 30000 : 15000);
      if (edition === 'web' && webDirectory) await routeSite(context, url, webDirectory);
      page = await context.newPage();
      if (edition === 'desktop' && values['desktop-pipe']) {
        server = await pipeDesktop(page);
        url = server.url;
      }
      video = page.video();
      page.on('dialog', async dialog => {
        // Opening the second fixture in item 5 intentionally discards the preceding draft.
        if (dialog.type() === 'confirm') await dialog.accept();
        else await dialog.dismiss();
      });
      page.on('pageerror', e => result.observations.push({ page_error: reason(e) }));
      j = new Journey(page, directory, fixtures, timeout, result, realFixtures);
      j.webDirectory = webDirectory;
      await page.goto(url, { waitUntil: edition === 'desktop' ? 'networkidle' : 'domcontentloaded', timeout });
      await page.locator('#open-pdf').waitFor();
      await j.crop('before', '#drop-zone');
    } finally {
      result.timings.steps.push({ step: 'Start edition and open home', ms: Math.round(performance.now() - startup) });
    }
    await perform(j);
  } catch (error) {
    result.failures.push(reason(error));
  } finally {
    if (page && !page.isClosed()) {
      try {
        if (j?.evidence) await j.paperEvidence('after');
      } catch (e) { result.failures.push('Capture final page crop — ' + reason(e)); }
      try {
        // A failed path may have no download. Preserve what the user actually saw.
        if (result.failures.length) {
          const status = await page.locator('#status').textContent({ timeout: 1000 }).catch(() => '');
          if (status) result.observations.push({ ui_status: status });
          await page.screenshot({ path: path.join(directory, 'last-screen.png'), timeout: 5000 });
        }
        const after = path.join(directory, 'after.png');
        if (!await fs.stat(after).catch(() => null)) {
          await page.screenshot({ path: after, timeout: 5000 });
        }
      } catch (e) { result.failures.push('Capture screen — ' + reason(e)); }
    }
    try {
      await context?.close();
      if (video) {
        await fs.rename(await video.path(), path.join(directory, 'video.webm'));
        if (!(await fs.stat(path.join(directory, 'video.webm'))).size) throw Error('empty video');
        result.video = dir + '/video.webm';
      }
    } catch (e) { result.failures.push('Finalize video — ' + reason(e)); }
    if (server?.stop) await server.stop();
    else await stopServer(server?.child);
    await isolatedBrowser?.close();
  }
  if (!result.video && !result.failures.length) result.failures.push('Missing item video');
  result.timings.total_ms = Math.round(performance.now() - start);
  result.artifacts = (await fs.readdir(directory)).sort();
  result.pass = !result.failures.length;
  result.status = result.pass ? 'PASS' : 'FAIL';
  result.reason = result.pass ? 'All checks passed' : result.failures.join('\n');
  results.push(result);
  await saveReport();
  console.log(edition, result.item, result.status, short(result.reason));
}

let browser, chromium, launchError;
try {
  const playwright = createRequire(import.meta.url)(process.env.PLAYWRIGHT_MODULE || 'playwright');
  chromium = playwright.chromium;
  if (!values['desktop-pipe']) browser = await chromium.launch({ headless: true, ...(process.env.PW_CHANNEL ? { channel: process.env.PW_CHANNEL } : {}) });
} catch (e) {
  launchError = setupReason(e);
  console.error(launchError);
}
try {
  for (const edition of editions) {
    for (const number of selected) {
      if (!items[number-1][2] || items[number-1][2] === edition)
        await runItem(browser, launchError, edition, number - 1);
    }
  }
} finally {
  await browser?.close();
}
console.log(path.join(output, 'summary.md'));
process.exitCode = results.length && results.every(r => r.pass) ? 0 : 1;
