// Browser worker transport for sweep_oracle.py. Disk-backed release, sealed VM, real ORT.
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import readline from 'node:readline';
import { Console } from 'node:console';
import { installSite } from '../wasm_site.mjs';

const site = path.resolve(process.argv[2]);
const scope = 'https://pages.test/pdf-patch/';
const disk = await installSite(site, scope, true);
const html = await disk.navigate();
const release = html.match(/src="\.\/(v\/[a-f0-9]+)\/app\.mjs"/)?.[1];
if (!release) throw Error("No versioned editor module in the built index");
const dir = path.join(site, release);
const base = scope + release + '/';
const manifest = JSON.parse(fs.readFileSync(path.join(dir, 'manifest.json')));
const context = vm.createContext({
  console: new Console(process.stderr), atob, btoa, URL, Blob, Request, Response, TextEncoder,
  TextDecoder, MessageChannel, setTimeout, clearTimeout, performance, crypto: globalThis.crypto,
  navigator: { userAgent: 'VM worker sweep' }, location: new URL('worker.js', base),
}, { codeGeneration: { strings: false, wasm: true } });
vm.runInContext('this.self = this; this.WorkerGlobalScope = class { static [Symbol.hasInstance](v) { return v === self; } }', context);

const modules = new Map();
async function moduleAt(url) {
  if (modules.has(url)) return modules.get(url);
  const module = new vm.SourceTextModule(disk.script(url), { context, identifier: url,
    initializeImportMeta(meta) { meta.url = url; }, importModuleDynamically: moduleAt });
  modules.set(url, module);
  await module.link((name, from) => moduleAt(new URL(name, from.identifier).href));
  await module.evaluate();
  return module;
}
let py;
context.importScripts = (...urls) => {
  for (const url of urls) new vm.Script(disk.script(url), {
    filename: url, importModuleDynamically: moduleAt,
  }).runInContext(context);
  if (urls.includes(base + 'runtime/pyodide.js')) {
    const load = context.loadPyodide;
    context.loadPyodide = async options => (py = await load(options));
  }
};
function assets(group) {
  return Object.fromEntries(Object.entries(manifest.assets).filter(([, v]) => v.group === group)
    .map(([name]) => [name, Uint8Array.from(fs.readFileSync(path.join(dir, name))).buffer]));
}
let sequence = 0, ocrLoads = 0;
const replies = new Map();
context.postMessage = data => {
  if (data.analysis || data.startup) return;
  if (data.ocr === 'assets') {
    ocrLoads++;
    data.port.postMessage({ buffers: assets('ocr') });
  }
  else if (!data.ocr) {
    replies.get(data.id)(data);
    replies.delete(data.id);
  }
};
function post(message) {
  const id = ++sequence;
  return new Promise(resolve => { replies.set(id, resolve); context.onmessage({ data: { ...message, id } }); });
}
context.importScripts(base + 'worker.js');
const boot = await post({ op: 'boot', buffers: assets('core'), wheel: manifest.pymupdf });
if (boot.error) throw Error(boot.error);
if (process.env.SWEEP_OBSERVER) py.runPython(process.env.SWEEP_OBSERVER + '\n_sweep_regions, _hooks = observe_layout()');
if (process.env.SWEEP_EMPTY_FONT_DIRS === '1') {
  py.runPython('import os; os.environ["PDF_PATCH_FONT_DIRS"] = ""');
}
// The desktop handler localizes unknown exceptions. Observe the original reason
// without changing dispatch, the returned status, or the response body.
py.runPython(`
import editor, sys
_original_json = editor.Handler._json
_sweep_exception = ""
def _observe_json(self, obj, code=200):
    global _sweep_exception
    exc = sys.exc_info()[1]
    if code >= 400 and exc:
        _sweep_exception = type(exc).__name__ + ": " + str(exc)
    return _original_json(self, obj, code)
editor.Handler._json = _observe_json
`);
async function api(route, body, file) {
  const bytes = file ? fs.readFileSync(file) : Buffer.from(JSON.stringify(body ?? {}));
  py.runPython('_sweep_exception = ""');
  const r = await post({ op: 'request', method: body === undefined && !file ? 'GET' : 'POST',
    path: '/api/' + route, headers: { 'content-type': file ? 'application/pdf' : 'application/json',
      'accept-language': 'en' }, bytes });
  const data = Buffer.from(r.bytes ?? []);
  if (r.status === 200 && /^page\/\d+/.test(route) && data.subarray(1, 4).toString() === 'PNG')
    return process.env.SWEEP_PAGE_BYTES ? {png: data.toString("base64")} : { pngBytes: data.length };
  const response = r.error ? { error: r.error } : route === 'download' && r.status === 200
    ? { pdf: data.toString('base64') } : JSON.parse(data);
  if (r.status !== 200) {
    const diagnostic = py.runPython('_sweep_exception');
    throw Object.assign(Error(response.error || diagnostic), { status: r.status, response, code: response.code, diagnostic });
  }
  return response;
}

// Run the release's actual pointer, focus, regional OCR and Enter handlers in
// a separate page realm. Geometry is in PDF points (a 1:1 displayed sheet).
let info, input, printed, lastAction, applied, selected, actionStarted;
const document = {
  body: { classList: { contains: () => false } },
  createElement(tag) {
    return { tagName: tag.toUpperCase(), style: {}, children: [],
      append(child) { this.children.push(child); child.parentElement = this; },
      setAttribute() {}, select() {}, remove() {},
      focus() { document.activeElement = this; } };
  },
};
const ui = vm.createContext({ document, setTimeout, clearTimeout });
const mod = new vm.SourceTextModule(disk.script(base + 'ui/printed.js'), { context: ui });
await mod.link(() => { throw Error('Unexpected printed editor dependency'); });
await mod.evaluate();
function recordAction(fn) {
  lastAction = fn();
  actionStarted?.();
}
async function click({ page, at, variant }) {
  printed?.close();
  input = applied = selected = null;
  let readError;
  const handlers = {};
  const [width, height] = info.sizes[page - 1];
  const sheet = { isConnected: true, closest() { return null; },
    getBoundingClientRect() { return { left: 0, top: 0, width, height }; },
    append(el) { input = el.children?.find(c => c.tagName === 'TEXTAREA') ||
      (el.tagName === 'INPUT' ? el : input); },
    addEventListener(event, handler) { handlers[event] = handler; } };
  printed = mod.namespace.createPrinted({ state: () => ({ info, mode: 1 }), t: key => key,
    action: recordAction, commitEditor: async () => {}, openField() {}, status() {},
    changed(result) { applied = result; },
    async post(route, body) {
      const request = { ...body, doc_id: info.doc_id, version: info.version };
      if (route === 'edit-text' || route === 'blank') {
        selected = { ...body, route };
        return api(route, request);
      }
      try {
        return await api(route, request);
      } catch (error) {
        if (route === 'read-region') readError = error.response ?? { error: error.message };
        throw error;
      }
    },
  });
  printed.bind(sheet, page);
  const e = { detail: variant === 'paragraph' ? 3 : 1, button: 0, target: sheet, clientX: at[0], clientY: at[1], stopPropagation() {} };
  const opening = new Promise(resolve => { actionStarted = resolve; });
  handlers.pointerdown(e);
  handlers.click(e);
  await opening;
  actionStarted = null;
  await lastAction;
  if (!input) throw Error('no click target');
  while (input.readOnly) await new Promise(resolve => setTimeout(resolve, 5));
  const style = input.tagName === 'TEXTAREA' ? input.parentElement.style : input.style;
  const x = parseFloat(style.left) * width / 100, y = parseFloat(style.top) * height / 100;
  return { multiline: input.tagName === 'TEXTAREA', text: input.value, read_error: readError, rect: [x, y, x + parseFloat(style.width) * width / 100,
    y + parseFloat(style.height) * height / 100] };
}
async function enter(value, modifier = input.tagName === 'TEXTAREA' ? 'Control' : '') {
  if (process.env.SWEEP_OBSERVER) py.runPython('_sweep_regions.clear()');
  input.value = value;
  lastAction = null;
  input.onkeydown({ key: 'Enter', ctrlKey: modifier === 'Control', metaKey: modifier === 'Meta',
    preventDefault() {}, stopPropagation() {} });
  if (!lastAction) throw Object.assign(Error('Enter did not start the edit'), { silent: true });
  await lastAction;
  if (!applied || !selected) throw Object.assign(Error('Enter closed the input without applying the edit'), { silent: true });
  const planned = process.env.SWEEP_OBSERVER ? JSON.parse(py.runPython('import json; json.dumps(_sweep_regions)')) : [];
  return { ...applied, planned, submitted_edit: selected, submitted_rect: selected.rect, submitted_route: selected.route };
}
async function dispatchLine({id, route, body, file}) {
  try {
    let response;
    if (route === '$click') response = await click(body);
    else if (route === '$enter') response = await enter(body.value, body.modifier);
    else response = await api(route, body, file);
    if (response.doc_id !== undefined) info = response;
    process.stdout.write(JSON.stringify({ id, status: 200, response, release, ocrLoads, wasmBytes: py._module.HEAPU8.byteLength }) + '\n');
  } catch (error) {
    process.stdout.write(JSON.stringify({ id, status: error.status ?? 500, exception: error.diagnostic || error.message, silent: error.silent,
      response: error.response ?? { error: error.message } }) + '\n');
  }
}
const pending = new Set();
for await (const line of readline.createInterface({input: process.stdin})) {
  const done = dispatchLine(JSON.parse(line));
  if (process.env.SWEEP_PARALLEL) {
    pending.add(done);
    done.finally(() => pending.delete(done));
  } else await done;
}
await Promise.all(pending);
// Some runtimes keep the worker alive after stdin closes. Flush the final
// JSON line before exiting, including a large word list produced during teardown.
await new Promise((resolve, reject) => process.stdout.write('', err => err ? reject(err) : resolve()));
process.exit(0);
