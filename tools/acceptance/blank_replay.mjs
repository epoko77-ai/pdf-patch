// Replay the shared blank input and Enter handler against a desktop handler or a staged web worker.
// node blank_replay.mjs REPORT.json desktop|web OUTPUT [STAGED_SITE]
// Run "freeze" first. Both editions and "audit" read that same source-only manifest.
// "audit" rechecks historical downloads against the original verdicts and failure labels.
// REPLAY_IDS optionally shards the 1-based report indices.
import assert from 'node:assert/strict';
import { spawn, spawnSync } from 'node:child_process';
import { setTimeout as delay } from 'node:timers/promises';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { createInterface } from 'node:readline';
import { here, root } from './browser.mjs';
import { pdfProbe, pipeDesktop } from './live_sweep.mjs';

async function desktop() {
  let dispatch;
  const server = await pipeDesktop({ route: async (_, handler) => { dispatch = handler; }, isClosed: () => false });
  return { close: () => server.stop(), async call(route, body, file) {
    const data = file ? await fs.readFile(file) : body && Buffer.from(JSON.stringify(body));
    const headers = { Host: '127.0.0.1:18765', 'X-Token': 'test-secret-token',
      'Content-Type': file ? 'application/pdf' : 'application/json', 'Accept-Language': 'en' };
    const request = { url: () => server.url.split('/?')[0] + '/api/' + route, allHeaders: () => headers,
      method: () => data ? 'POST' : 'GET', postDataBuffer: () => data };
    let reply;
    await dispatch({request: () => request, fulfill: r => { reply = r; }, abort: async () => {}});
    if (reply?.status !== 200) {
      const error = reply && JSON.parse(reply.body);
      throw Object.assign(Error(error?.error || 'desktop dispatch failed'), {code: error?.code});
    }
    return route === 'download' || route.startsWith('page/') ? reply.body : JSON.parse(reply.body);
  }};
}

async function web(site) {
  const proc = spawn(process.execPath, ['--experimental-vm-modules', path.join(here, 'sweep.mjs'), site],
    { stdio: ['pipe', 'pipe', 'inherit'], env: {...process.env, SWEEP_PAGE_BYTES: '1', SWEEP_PARALLEL: '1'} });
  const requests = new Map();
  let sequence = 0;
  createInterface({input: proc.stdout}).on('line', line => {
    const reply = JSON.parse(line);
    assert.ok(requests.has(reply.id), "unmatched worker response");
    requests.get(reply.id)?.resolve(reply);
    requests.delete(reply.id);
  });
  const exited = new Promise(resolve => proc.once('exit', () => {
    for (const request of requests.values()) request.reject(Error('worker exited'));
    requests.clear();
    resolve();
  }));
  return {async close() {
    proc.stdin.end();
    const timer = setTimeout(() => proc.kill(), 3000);
    try { await exited; } finally { clearTimeout(timer); }
  }, async call(route, body, file) {
    const id = ++sequence;
    const {status, response, exception, wasmBytes} = await new Promise((resolve, reject) => {
      if (proc.exitCode !== null || proc.signalCode) return reject(Error('worker exited'));
      requests.set(id, {resolve, reject});
      proc.stdin.write(JSON.stringify({id, route, body, file}) + '\n');
    });
    this.peakBytes = Math.max(this.peakBytes || 0, wasmBytes || 0);
    if (status !== 200) throw Object.assign(Error(exception || response.error), {code: response.code});
    return route === 'download' || route.startsWith('page/') ? Buffer.from(response.pdf || response.png, 'base64') : response;
  }};
}

const [reportFile, edition, output, site] = process.argv.slice(2);
if (!reportFile || !['freeze', 'audit', 'desktop', 'web'].includes(edition) || !output || (edition === 'web' && !site)) {
  throw Error('Usage: node blank_replay.mjs REPORT freeze|audit|desktop|web OUTPUT [STAGED_SITE]');
}
const source = JSON.parse(await fs.readFile(reportFile));
const directory = path.resolve(output);
await fs.mkdir(directory, {recursive: true});
const manifest = path.join(directory, 'source-references.json');
if (edition === 'freeze') {
  const frozen = {};
  for (const row of source.results.filter(r => r.action === 'blank')) {
    const key = row.document + '#' + row.page;
    if (key in frozen) continue;
    const paired = source.results.filter(r => r.action === 'blank' && r.document === row.document && r.page === row.page);
    const evidence = paired.map(r => r.pdf).filter(pdf => pdf && 'blank_reference' in pdf);
    for (const pdf of evidence) assert.deepEqual(pdf.blank_reference, evidence[0].blank_reference);
    const target = source.plans[row.document].actions.find(t => t.action === 'blank');
    frozen[key] = pdfProbe('freeze', {src: path.resolve(root,row.document), target, historical: evidence[0] || {}});
  }
  await fs.writeFile(manifest, JSON.stringify(frozen,null,2));
  process.exit(0);
}
const frozen = JSON.parse(await fs.readFile(manifest));
if (edition === 'audit') {
  const controls = [];
  const ids = process.env.REPLAY_IDS?.split(',');
  for (const [index, row] of source.results.entries()) {
    if (row.action !== 'blank' || (ids && !ids.includes(String(index+1)))) continue;
    if (!row.download || !row.pdf) {
      controls.push({index: index+1, available: false});
      continue;
    }
    const target = {...source.plans[row.document].actions.find(t => t.action === 'blank' && t.page === row.page),
      allowed: row.editorRect, source_style: frozen[row.document + '#' + row.page]};
    assert.ok(target.source_style, 'missing pinned reference for ' + row.document);
    const checked = pdfProbe('verify', {src: path.resolve(root, row.document),
      dest: path.resolve(path.dirname(reportFile), row.download), target}, row.edition);
    const verdict = checked.errors.length ? 'FAIL' : 'PASS';
    assert.equal(verdict, row.status, 'historical verdict changed at action ' + (index+1));
    assert.deepEqual([...checked.errors].sort(), [...row.pdf.errors].sort(), 'historical failures changed at action ' + (index+1));
    controls.push({index: index+1, available: true, verdict, errors: checked.errors});
  }
  await fs.writeFile(path.join(directory, 'historical-checks.json'), JSON.stringify(controls,null,2));
  console.log(controls.filter(c => c.available).length, 'historical downloads verified');
  process.exit(0);
}
let js = path.join(root, 'src/pdf_patch/ui_static/scan.js');
if (edition === 'web') {
  const html = await fs.readFile(path.join(site, 'index.html'), 'utf8');
  js = path.join(site, html.match(/src="\.\/(v\/[a-f0-9]+)\/app\.mjs"/)[1], 'ui/scan.js');
}
const moduleAt = async file => import('data:text/javascript;base64,' + (await fs.readFile(file)).toString('base64'));
const scan = await moduleAt(js);
const {createPageEditor} = await moduleAt(path.join(path.dirname(js), 'printed.js'));

class Element extends EventTarget {
  constructor(name, size) {
    super();
    Object.assign(this, {tagName: name.toUpperCase(), size, style: {}, attrs: {}, className: '',
      classList: {contains: () => false}, children: [], value: '', offsetWidth: 120, offsetHeight: 24});
  }
  get isConnected() { return this === document.body || !!this.parentNode?.isConnected; }
  getBoundingClientRect() { return {left: 0, top: 0, width: this.size[0], height: this.size[1]}; }
  closest() { return null; }
  focus() { document.activeElement = this; }
  select() {}
  append(...nodes) { for (const node of nodes) { node.parentNode = this; this.children.push(node); } }
  remove() {
    if (this.parentNode) this.parentNode.children = this.parentNode.children.filter(child => child !== this);
    this.parentNode = null;
  }
  querySelector(selector) {
    for (const child of this.children) {
      if (selector.startsWith('.') ? child.className.split(' ').includes(selector.slice(1))
          : child.tagName === selector.toUpperCase()) return child;
      const nested = child.querySelector(selector);
      if (nested) return nested;
    }
    return null;
  }
  setAttribute(name, value) { this.attrs[name] = value; }
  removeAttribute(name) { delete this.attrs[name]; }
  getAttribute(name) { return this.attrs[name]; }
  getContext() {
    let pixels;
    return {drawImage(img, ...args) {
      const [x, y, w, h, , , width, height] = args.length === 8 ? args
        : [0, 0, img.naturalWidth, img.naturalHeight, ...args];
      pixels = new Uint8Array(width * height * 4);
      for (let j = 0; j < height; j++) for (let i = 0; i < width; i++) {
        const off = 4 * ((y + Math.floor((j+.5)*h/height))*img.naturalWidth + x + Math.floor((i+.5)*w/width));
        pixels.set(img.rgba.subarray(off, off+4), 4 * (j*width+i));
      }
    }, getImageData: () => ({data: pixels})};
  }
}

async function renderSheet(size, png) {
  globalThis.document = {body: new Element('body', size), createElement: name => new Element(name, size),
    getElementById: () => null, documentElement: {lang: 'en'}};
  const scratch = await fs.mkdtemp(path.join(os.tmpdir(), 'blank-pixels-'));
  let rgba;
  try {
    const src = path.join(scratch, 'page.png'), dest = path.join(scratch, 'pixels');
    await fs.writeFile(src, png);
    const decoded = spawnSync(path.join(root, '.venv/bin/python'), ['-BI', '-c',
      'from PIL import Image; from pathlib import Path; import sys; Path(sys.argv[2]).write_bytes(Image.open(sys.argv[1]).convert("RGBA").tobytes())',
      src, dest], {timeout: 30000});
    assert.equal(decoded.status, 0, String(decoded.error || decoded.stderr));
    rgba = await fs.readFile(dest);
  } finally {
    await fs.rm(scratch, {recursive: true});
  }
  const img = document.createElement('img'), sheet = document.createElement('div');
  Object.assign(img, {complete: true, naturalWidth: png.readUInt32BE(16), naturalHeight: png.readUInt32BE(20),
    rgba});
  document.body.append(sheet);
  sheet.append(img);
  return sheet;
}
async function replay() {
  for (const [i, old] of source.results.entries()) {
    if (old.action !== 'blank' || old.edition !== edition) continue;
    const index = i + 1, record = path.join(directory, index + '.json');
    if (process.env.REPLAY_FILTER && !old.document.includes(process.env.REPLAY_FILTER)) continue;
    if (process.env.REPLAY_IDS && !process.env.REPLAY_IDS.split(',').includes(String(index))) continue;
    const target = {...source.plans[old.document].actions.find(t => t.action === 'blank')};
    const src = path.resolve(root, old.document), dest = path.join(directory, index + '.pdf');
    const row = {index, edition, document: old.document, page: target.page, before: old.reason,
      prefetch: 'click'};
    const trace = message => { if (process.env.REPLAY_TRACE) console.error(index, message); };
    target.source_style = frozen[old.document + '#' + target.page];
    assert.ok(target.source_style, 'missing frozen source evidence');
    const api = edition === 'web' ? await web(site) : await desktop();
    try {
      trace('upload');
      const info = await api.call('upload', undefined, src);
      const size = info.sizes[target.page-1];
      trace('page');
      const png = await api.call('page/' + target.page);
      trace('decode page');
      const sheet = await renderSheet(size, png);
      trace('bind editor');
      const requests = new Set();
      const post = (route, body) => {
        trace(route);
        if (route === 'blank') {
          row.reference = body.line_style?.rect;
          row.lineStyle = body.line_style;
          const box = sheet.querySelector('.printed-entry').style;
          const x = parseFloat(box.left)*size[0]/100, y = parseFloat(box.top)*size[1]/100;
          row.editorRect = target.allowed = [x,y,x+parseFloat(box.width)*size[0]/100,y+parseFloat(box.height)*size[1]/100];
          row.requestRect = body.rect;
        }
        const call = api.call(route, {...body, doc_id: info.doc_id, version: info.version});
        if (route === 'line-style') {
          const start = performance.now();
          call.then(() => { row.measureMs = performance.now()-start; }).catch(() => {});
        }
        requests.add(call);
        call.finally(() => { requests.delete(call); trace('completed ' + route); }).catch(() => {});
        return call;
      };
      let work, result, entered;
      const ui = createPageEditor({state: () => ({info, mode: 1, busy: false}), post, t: key => key,
        lang: () => 'en', transport: () => edition === 'web' ? {} : null,
        commitEditor: () => ui.commit(), openField: () => {}, action: fn => (work = Promise.resolve(fn())),
        changed: state => {result = state;}, status: key => {
          if (entered && row.progressMs === undefined && key === 'ui.waitingEdit') row.progressMs = performance.now()-entered;
        }}, scan);
      ui.bind(sheet, target.page);
      function pointer(name) {
        sheet.dispatchEvent(Object.assign(new Event(name), {clientX: target.at[0], clientY: target.at[1],
          detail: 1, button: 0, buttons: 0}));
      }
      const clicked = performance.now();
      pointer('pointerdown');
      pointer('click');
      const until = performance.now()+30000;
      let input;
      do {
        await delay(10);
        input = sheet.querySelector('.printed-entry');
      } while ((!input || input.readOnly) && performance.now()<until);
      assert.ok(input && !input.readOnly && !input.value, 'click did not open an empty editable draft');
      row.openMs = Math.round(performance.now() - clicked);
      const {left, top, width, height} = input.style;
      const x = parseFloat(left)*size[0]/100, y = parseFloat(top)*size[1]/100;
      row.editorRect = target.allowed = [x, y, x+parseFloat(width)*size[0]/100, y+parseFloat(height)*size[1]/100];
      input.value = target.value;
      entered = performance.now();
      input.onkeydown({key: 'Enter', preventDefault() {}, stopPropagation() {}});
      await work;
      row.applyMs = Math.round(performance.now()-entered);
      row.lineMetrics = result?.line_metrics;
      assert.ok(result?.can_undo, 'no committed edit');
      assert.ok(row.progressMs !== undefined, 'blank editor did not display progress');
      ui.close();
      await fs.writeFile(dest, await api.call('download'));
      trace('verify PDF');
      row.source_style = target.source_style;
      row.pdf = pdfProbe('verify', {src, dest, target}, edition);
      row.status = row.pdf.errors.length ? 'FAIL' : 'PASS';
    } catch (e) { row.status = 'FAIL'; row.error = e.message; }
    finally { row.peakWasmBytes = api.peakBytes; await api.close(); }
    await fs.writeFile(record, JSON.stringify(row, null, 2));
    console.log(index, old.document, row.status, row.applyMs, row.error || row.pdf?.errors.join(', '));
  }
}
await replay();
