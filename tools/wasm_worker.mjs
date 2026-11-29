// Exercise the browser branch when GUI processes cannot launch. This is a VM test,
// not a measurement of browser navigation, CSP enforcement or HTTP traffic.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';

const site = path.resolve(process.argv[2]);
const base = 'https://pdf-patch.test/';
const root = fileURLToPath(new URL('../', import.meta.url));
const manifest = JSON.parse(fs.readFileSync(path.join(site, 'manifest.json')));
const loaded = [];
const context = vm.createContext({
  console, atob, btoa, URL, Request, Response, TextEncoder, TextDecoder, setTimeout, clearTimeout, performance,
  crypto: globalThis.crypto, navigator: { userAgent: 'VM worker test' },
  location: new URL('blob:' + base + 'local-worker'),
}, { codeGeneration: { strings: false, wasm: true } });
vm.runInContext(`
  this.self = this;
  this.WorkerGlobalScope = class { static [Symbol.hasInstance](obj) { return obj === self; } };
`, context);

let processing = false;
function source(url) {
  const parsed = new URL(url);
  if (parsed.origin !== new URL(base).origin || processing) throw Error('Unexpected script request ' + url);
  loaded.push(parsed.pathname);
  return fs.readFileSync(path.join(site, parsed.pathname), 'utf8');
}
const modules = new Map();
async function importModule(url) {
  if (modules.has(url)) return modules.get(url);
  const mod = new vm.SourceTextModule(source(url), { context, identifier: url,
    initializeImportMeta(meta) { meta.url = url; }, importModuleDynamically: importModule });
  modules.set(url, mod);
  await mod.link((relative, from) => importModule(new URL(relative, from.identifier).href));
  await mod.evaluate();
  return mod;
}
context.importScripts = (...urls) => {
  for (const url of urls) new vm.Script(source(url), { filename: url, importModuleDynamically: importModule })
    .runInContext(context);
};
context.importScripts(base + 'worker.js');
function message(data) {
  return new Promise((resolve, reject) => {
    context.postMessage = result => result.error ? reject(Error(result.error)) : resolve(result);
    context.onmessage({ data });
  });
}

const buffers = {};
for (const name of Object.keys(manifest.preloads).filter(n => n !== 'worker.js')) {
  const data = fs.readFileSync(path.join(site, name));
  buffers[name] = data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength);
}
const start = performance.now();
await message({ op: 'boot', base, buffers, wheel: manifest.pymupdf });
const boot_ms = performance.now() - start;
processing = true;
let fetchCalls = 0;
context.fetch = () => { fetchCalls++; throw Error('Unexpected fetch after boot'); };
const samples = {};
for (const name of ['mandate.pdf', 'mandate-scan.pdf']) {
  const sample = path.join(root, 'src/pdf_patch/assets/samples', name);
  const pdf = fs.readFileSync(sample);
  const open = await message({ op: 'open', pdf });
  assert(open.bytes.byteLength > 0);
  const first = open.info.fields[0];
  assert.equal(first.label, '성명');
  const result = await message({ op: 'export', values: { [first.id]: '김하늘' } });
  const saved = Buffer.from(result.bytes);
  assert(saved.length > pdf.length && saved.subarray(0, pdf.length).equals(pdf));
  execFileSync(path.join(root, '.venv/bin/python'), ['-BI', path.join(root, 'tools/wasm_probe.py'),
    'download', sample], { input: saved });
  samples[name] = { fields: open.info.fields.length, bytes: saved.length };
}
assert.equal(fetchCalls, 0);
console.log(JSON.stringify({ boot_ms, scripts: loaded, post_boot_fetch_calls: fetchCalls, samples }, null, 2));
