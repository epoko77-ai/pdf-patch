const $ = selector => document.querySelector(selector);
const file = $('#file'), drop = $('#drop'), status = $('#status');
let ready = false, busy = true, current, sourceName, imageURL, worker, sequence = 0;
let values = new Map();
const pending = new Map();

function call(op, args = {}, transfer = []) {
  return new Promise((resolve, reject) => {
    const id = ++sequence;
    pending.set(id, { resolve, reject });
    worker.postMessage({ op, id, ...args }, transfer);
  });
}
function controls(working) {
  busy = working;
  file.disabled = !ready || busy;
  $('#save').disabled = busy || !values.size;
  $('#prev').disabled = busy || !current?.page;
  $('#next').disabled = busy || !current || current.page + 1 >= current.pages;
  $('#fields').inert = busy;
}
async function boot() {
  const base = new URL('./', location.href);
  async function read(name) {
    const address = new URL(name, base);
    if (address.origin !== location.origin) throw Error('외부 리소스 요청을 거부했습니다.');
    const response = await fetch(address, { mode: 'same-origin', redirect: 'error' });
    if (!response.ok) throw Error(name + ' (' + response.status + ')');
    return response;
  }
  const { preloads, pymupdf } = await (await read('manifest.json')).json();
  const buffers = Object.fromEntries(await Promise.all(Object.entries(preloads).map(async ([name, digest]) => {
    const bytes = await (await read(name)).arrayBuffer();
    const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
    if (Array.from(hash, byte => byte.toString(16).padStart(2, '0')).join('') !== digest) throw Error('파일 무결성 검사 실패 · ' + name);
    return [name, bytes];
  })));
  const csp = document.createElement('meta');
  csp.httpEquiv = 'Content-Security-Policy';
  csp.content = "connect-src 'none'";
  document.head.append(csp);
  // Blob workers inherit the creating document's CSP. A same-origin URL worker
  // would require a separate CSP response header, which static hosts may omit.
  const url = URL.createObjectURL(new Blob([buffers['worker.js']], { type: 'text/javascript' }));
  delete buffers['worker.js'];
  try {
    worker = new Worker(url, { name: 'pdf-patch' });
    worker.onmessage = ({ data }) => {
      const request = pending.get(data.id);
      if (!request) return;
      pending.delete(data.id);
      if (data.error) request.reject(Error(data.error)); else request.resolve(data);
    };
    worker.onerror = e => {
      ready = false;
      controls(true);
      status.textContent = e.message || 'PDF 작업자가 중단되었습니다. 페이지를 다시 여세요.';
      for (const request of pending.values()) request.reject(Error(status.textContent));
      pending.clear();
    };
    const { bytes } = await call('boot', { base: base.href, buffers, wheel: pymupdf }, Object.values(buffers));
    const uiFont = await new FontFace('Nanum Gothic', bytes).load();
    document.fonts.add(uiFont);
  } finally {
    URL.revokeObjectURL(url);
  }
  ready = true;
  controls(false);
  status.textContent = '파일을 선택하거나 위에 놓으세요.';
  performance.mark('pdf-patch-ready');
  document.documentElement.dataset.ready = 'true';
}

async function show(message) {
  const { info, bytes } = message;
  const url = URL.createObjectURL(new Blob([bytes], { type: 'image/png' }));
  const preview = $('#preview');
  preview.src = url;
  if (imageURL) URL.revokeObjectURL(imageURL);
  imageURL = url;
  await preview.decode();
  current = info;
  const [width, height] = info.size;
  $('#fields').replaceChildren(...info.fields.map(field => {
    const input = document.createElement('input');
    if (field.kind === 'checkbox') input.type = 'checkbox';
    input.dataset.id = field.id;
    input.setAttribute('aria-label', field.label || field.id);
    input.title = field.label || field.id;
    input.autocomplete = 'off';
    input.spellcheck = false;
    const [x0, y0, x1, y1] = field.rect;
    Object.assign(input.style, { left: x0 / width * 100 + '%', top: y0 / height * 100 + '%',
      width: (x1 - x0) / width * 100 + '%', height: (y1 - y0) / height * 100 + '%' });
    input.value = values.get(field.id) ?? '';
    input.checked = values.has(field.id);
    input.oninput = () => {
      const text = input.type === 'checkbox' ? (input.checked ? 'yes' : '') : input.value;
      if (text) values.set(field.id, text); else values.delete(field.id);
      controls(false);
    };
    return input;
  }));
  $('#editor').hidden = false;
  $('#filename').textContent = sourceName;
  $('#counter').textContent = (info.page + 1) + ' / ' + info.pages;
  document.body.classList.add('open');
  status.textContent = info.fields.length ? '입력할 칸을 선택하세요.' : '이 쪽에서 입력 칸을 찾지 못했습니다.';
}
async function work(label, action) {
  if (!ready || busy) return;
  status.textContent = label;
  controls(true);
  try { await action(); }
  catch (e) { status.textContent = String(e.message ?? e); }
  finally { controls(false); }
}
function open(selected) {
  if (!selected) return;
  return work('입력 칸을 찾는 중…', async () => {
    current = null;
    values = new Map();
    $('#editor').hidden = true;
    sourceName = selected.name;
    const pdf = await selected.arrayBuffer();
    await show(await call('open', { pdf }, [pdf]));
  });
}
file.onchange = () => { open(file.files[0]); file.value = ''; };
drop.ondragover = e => { e.preventDefault(); if (ready && !busy) drop.classList.add('over'); };
drop.ondragleave = () => drop.classList.remove('over');
drop.ondrop = e => { e.preventDefault(); drop.classList.remove('over'); open(e.dataTransfer.files[0]); };
for (const [id, delta] of [['prev', -1], ['next', 1]]) {
  $('#' + id).onclick = () => work('쪽을 여는 중…', async () => {
    await show(await call('page', { page: current.page + delta }));
  });
}
$('#save').onclick = () => work('작성본을 저장하는 중…', async () => {
  const { bytes } = await call('export', { values: Object.fromEntries(values) });
  const url = URL.createObjectURL(new Blob([bytes], { type: 'application/pdf' }));
  const link = document.createElement('a');
  link.href = url;
  link.download = sourceName.replace(/\.pdf$/i, '') + '-작성본.pdf';
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 60000);
  status.textContent = '작성본을 다운로드했습니다.';
});
boot().catch(e => { status.textContent = '편집기를 열 수 없습니다. ' + e.message; });
