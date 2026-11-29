// Offline Node runner. Python outputs stay in MEMFS until the completed probe is copied out.
import fs from 'node:fs';
import assert from 'node:assert/strict';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createOCR } from '../web/ocr.mjs';
import * as ort from '../out/wasm-dl/ort.wasm.min.mjs';
import { loadPyodide } from '../out/wasm-dl/pyodide/pyodide.mjs';

const root = fileURLToPath(new URL('../', import.meta.url));
const dl = path.join(root, 'out/wasm-dl');
const output = path.resolve(process.argv[2] ?? '/tmp/pdf-patch-wasm2/wasm');
globalThis.fetch = async input => { throw Error('Network disabled: ' + input); };
const loads = {};
async function timed(name, fn) {
  const start = performance.now();
  const result = await fn();
  loads[name] = Math.round(performance.now() - start);
  return result;
}

const py = await timed('pyodide', () => loadPyodide({ indexURL: dl + '/pyodide/',
  env: { PYTHONDONTWRITEBYTECODE: '1', PDF_PATCH_FONT_DIRS: '/src/pdf_patch/assets/fonts' } }));
const wheel = fs.readdirSync(dl).find(name => name.startsWith('pymupdf-') && name.endsWith('.whl'));
for (const pkg of ['numpy', 'opencv-python', 'fonttools', 'pillow', 'micropip', path.join(dl, wheel)]) {
  await timed(path.basename(pkg), () => py.loadPackage(pkg));
}
py.FS.mkdir('/src');
py.FS.mount(py.FS.filesystems.NODEFS, { root: path.join(root, 'src') }, '/src');
py.FS.writeFile('/tmp/wasm_probe.py', fs.readFileSync(path.join(root, 'tools/wasm_probe.py')));
py.runPython("import sys; sys.dont_write_bytecode = True; sys.path[:0] = ['/tmp', '/src']");
await timed('probe_imports', () => py.runPython(
  'from wasm_probe import probe, ASSETS, json, Path, pymupdf, measure, policy, verify'));
const result = JSON.parse(py.runPython("json.dumps(probe('/results'))"));
result.load_ms = loads;
result.node_peak_rss_bytes = process.resourceUsage().maxRSS * 1024;
result.pyodide_heap_bytes = py._module.HEAPU8.byteLength;
const asset = name => new Uint8Array(fs.readFileSync(path.join(dl, name)));
const engine = await createOCR(ort, new URL('../out/wasm-dl/', import.meta.url),
  asset('ort-wasm-simd-threaded.wasm'), asset('models/PP-OCRv6_det_small.onnx'),
  asset('models/korean_PP-OCRv5_rec_mobile.onnx'));
globalThis.run_ocr_model = engine.run;
for (const name of ['ocr_bridge', 'observations']) {
  py.FS.writeFile('/tmp/' + name + '.py', fs.readFileSync(path.join(root, 'web', name + '.py')));
}
result.ocr = JSON.parse(await py.runPythonAsync(`
from ocr_bridge import recognize
from observations import observed_words
times = {}
with pymupdf.open(ASSETS / 'samples/mandate-scan.pdf') as doc, measure(times, 'original_page'):
    original_words = await recognize(doc[0])
submission = Path('/results/mandate-scan.filled.pdf')
with pymupdf.open(submission) as doc, measure(times, 'filled_page'):
    observations = await recognize(doc[0])
with observed_words(submission.read_bytes(), 0, observations), measure(times, 'verify_with_observations'):
    verified = verify.verify(submission, policy=policy.read('/results/mandate-scan.issued.pdf'))
json.dumps({'ms': times, 'words': [w[4] for w in original_words],
            'verified': verified['ok'], 'violations': verified['violations']})
`));
result.ocr.init_ms = engine.initMs;
result.ocr.ctc_classes = engine.classes;
result.node_peak_with_ocr_bytes = process.resourceUsage().maxRSS * 1024;
fs.mkdirSync(output, { recursive: true });
for (const name of py.FS.readdir('/results').filter(n => !n.startsWith('.'))) {
  fs.writeFileSync(path.join(output, name), py.FS.readFile('/results/' + name));
}
fs.writeFileSync(path.join(output, 'metrics.json'), JSON.stringify(result, null, 2));
console.log(JSON.stringify(result, null, 2));
assert(result.pages.mandate.verified);
assert(result.ocr.verified, JSON.stringify(result.ocr.violations));
