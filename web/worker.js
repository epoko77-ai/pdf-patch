// Started as a blob after the document adds connect-src 'none'. The worker inherits it.
// Only pre-fetched, digest-checked bytes may satisfy Pyodide's binary loader.
let py;
async function boot({ base, buffers, wheel }) {
  const url = name => new URL(name, base).href;
  const runtime = url('runtime/');
  const assets = new Map(Object.entries(buffers).map(([name, value]) => [url(name), value]));
  function data(name) {
    const value = assets.get(url(name));
    if (!value) throw Error('Missing boot asset: ' + name);
    return new Uint8Array(value);
  }
  self.fetch = async (input, options) => {
    const address = input instanceof Request ? input.url : String(input);
    const bytes = assets.get(address);
    if (!bytes || (options?.method ?? 'GET') !== 'GET') throw Error('Unexpected runtime request');
    return new Response(bytes, { headers: { 'Content-Type': address.endsWith('.wasm')
      ? 'application/wasm' : 'application/octet-stream' } });
  };
  importScripts(url('runtime/pyodide.js'));
  py = await loadPyodide({ indexURL: runtime, env: { PDF_PATCH_FONT_DIRS: '/app/pdf_patch/assets/fonts' } });
  await py.loadPackage(['numpy', 'opencv-python', 'fonttools', 'pillow', 'micropip', runtime + wheel]);
  py.FS.mkdir('/app');
  py.unpackArchive(data('python.zip'), 'zip', { extractDir: '/app' });
  const ort = await import(url('runtime/ort.wasm.min.mjs'));
  const { createOCR } = await import(url('ocr.mjs'));
  const engine = await createOCR(ort, runtime, data('runtime/ort-wasm-simd-threaded.wasm'),
    data('models/PP-OCRv6_det_small.onnx'), data('models/korean_PP-OCRv5_rec_mobile.onnx'));
  self.run_ocr_model = engine.run;
  py.runPython("import sys; sys.path.insert(0, '/app'); import editor");
  assets.clear();
  self.fetch = async () => { throw Error('Network closed'); };
}

async function handle(message) {
  const { op } = message;
  if (op === 'boot') {
    await boot(message);
    return { bytes: py.FS.readFile('/app/pdf_patch/assets/fonts/NanumGothic-Regular.ttf').buffer };
  }
  if (op === 'open') {
    py.runPython('editor.reset()');
    py.FS.writeFile('/tmp/input.pdf', new Uint8Array(message.pdf));
  }
  if (op === 'open' || op === 'page') {
    py.globals.set('page_number', op === 'open' ? 0 : message.page);
    const info = JSON.parse(await py.runPythonAsync('await editor.inspect_page(page_number)'));
    return { info, bytes: py.FS.readFile('/tmp/preview.png').buffer };
  }
  if (op === 'export') {
    py.globals.set('values_json', JSON.stringify(message.values));
    py.runPython('editor.export(values_json)');
    return { bytes: py.FS.readFile('/tmp/filled.pdf').buffer };
  }
  throw Error('Unknown editor operation');
}

let queue = Promise.resolve();
self.onmessage = ({ data }) => {
  queue = queue.then(async () => {
    try {
      const result = await handle(data);
      self.postMessage({ id: data.id, ...result }, result.bytes ? [result.bytes] : []);
    } catch (e) {
      self.postMessage({ id: data.id, error: String(e.message ?? e) });
    }
  });
};
