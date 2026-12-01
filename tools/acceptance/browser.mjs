// User actions go through Playwright. Read-only probes inspect field metadata
// and, while a rejected draft is still open, the committed PDF.
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

export const here = path.dirname(fileURLToPath(import.meta.url));
export const root = path.resolve(here, '../..');
export const python = process.env.PDF_PATCH_PYTHON || path.join(root, '.venv/bin/python');
export const filenames = [null, '1-native-hancom-form.pdf', '2-scan-with-ocr-layer.pdf',
  '3-scan-image-only.pdf', '4-plain-document.pdf', '5-xobject-text.pdf', '6-paragraph.pdf',
  '7-unfixable.pdf', '8-scan-line.pdf', 'chrome-saved.pdf', 'hancom-form-02.pdf'];
export const samples = path.join(root, 'src/pdf_patch/assets/samples');
export const fieldValues = [
  { key: 'applicant-name', at: [267, 184], text: '김민수' },
  { key: 'address', at: [254, 212], text: '서울시 중구' },
  { key: 'contact', at: [463, 231], text: '010-2345-6789' },
];

export function oracle(op, args, edition) {
  const proc = spawnSync(python, ['-BI', path.join(here, 'pdf_oracle.py'), op], {
    input: JSON.stringify(args), encoding: 'utf8', timeout: 120000,
    env: edition === 'web' ? { ...process.env, PDF_PATCH_FONT_DIRS: path.join(root, 'src/pdf_patch/assets/fonts') } : process.env,
  });
  if (proc.error) throw proc.error;
  assert.equal(proc.status, 0, proc.stderr || proc.stdout);
  return JSON.parse(proc.stdout);
}

export function reason(error) {
  return String(error.message || error).replace(/\u001b\[[\d;]*m/g, '').replace(/\?t=[\w-]+/g, '?t=…');
}

// Record the input to glyph painting, including the exact optical and hidden
// boxes selected by the gesture. Both transports expose the same request.
export async function observeScanEdit(page) {
  let desktop;
  const observe = req => {
    if (new URL(req.url()).pathname === '/api/edit-text' && req.method() === 'POST')
      desktop = req.postDataJSON();
  };
  page.on('request', observe);
  await page.evaluate(() => {
    const post = Worker.prototype.postMessage;
    window.accScanEdit = undefined;
    Worker.prototype.postMessage = function (job, ...args) {
      if (job?.path === '/api/edit-text') {
        window.accScanEdit = JSON.parse(new TextDecoder().decode(job.bytes));
        Worker.prototype.postMessage = post;
      }
      return post.call(this, job, ...args);
    };
    window.accEndScanObserver = () => { Worker.prototype.postMessage = post; };
  });
  return async () => {
    page.off('request', observe);
    const web = await page.evaluate(() => { window.accEndScanObserver(); return window.accScanEdit; });
    assert.ok(desktop || web, 'missing scan paint replay input');
    return desktop || web;
  };
}

export async function choose(page, selector, filename) {
  const [picker] = await Promise.all([
    page.waitForEvent('filechooser'),
    page.locator(selector).click(),
  ]);
  await picker.setFiles(filename);
  if (selector === '#switch-pdf' && await page.locator('#switch-confirm').isVisible())
    await page.locator('#switch-continue').click();
}

function loadedImage(selector) {
  const el = document.querySelector(selector);
  return el?.complete && el.naturalWidth && el.getBoundingClientRect().height > 0;
}

// Hash decoded pixels of the actual visible page image, excluding DOM field boxes.
// The PDF oracle independently tests exact exterior equality after download.
function imageDigest({ rect, size, different }) {
  const img = document.querySelector('.page[data-p="1"] > img');
  if (!img?.complete || !img.naturalWidth) return false;
  const sx = img.naturalWidth / size[0], sy = img.naturalHeight / size[1];
  const canvas = document.createElement('canvas');
  canvas.width = Math.max(1, Math.ceil((rect[2] - rect[0]) * sx));
  canvas.height = Math.max(1, Math.ceil((rect[3] - rect[1]) * sy));
  const ctx = canvas.getContext('2d');
  ctx.drawImage(img, -Math.floor(rect[0] * sx), -Math.floor(rect[1] * sy));
  let hash = 2166136261;
  for (const byte of ctx.getImageData(0, 0, canvas.width, canvas.height).data) {
    hash = Math.imul(hash ^ byte, 16777619);
  }
  return different === undefined ? String(hash) : String(hash) !== different;
}

export class Journey {
  constructor(page, directory, fixtures, timeout, result, realFixtures) {
    Object.assign(this, { page, directory, fixtures, timeout, result, realFixtures });
    this.currentStep = 'open browser';
  }

  async step(label, fn) {
    const started = performance.now();
    this.currentStep = label;
    try { return await fn(); }
    catch (error) { throw new Error(label + ' — ' + reason(error), { cause: error }); }
    finally { this.result.timings.steps.push({ step: label, ms: Math.round(performance.now() - started) }); }
  }

  async attempt(label, fn) {
    try { await this.step(label, fn); }
    catch (error) { this.result.failures.push(reason(error)); }
  }

  async idle() {
    if (this.result.edition === 'desktop') await this.page.waitForLoadState('networkidle', { timeout: this.timeout });
  }

  async open(number, evidenceLabel = number) {
    if (this.evidence) await this.paperEvidence('after');
    let src = path.join(number >= 9 ? this.realFixtures : this.fixtures, filenames[number]);
    if (number === 8 && !existsSync(src)) {
      src = path.join(here, 'fixtures', filenames[number]);
    }
    const oldSheet = this.src === src ? await this.page.locator('.page[data-p="1"]').elementHandle() : null;
    this.plan = oracle('plan', { src, number, item: this.result.item });
    this.src = src;
    const page = this.page;
    const switcher = page.locator('#switch-pdf');
    await choose(page, await switcher.isVisible() ? '#switch-pdf' : '#open-pdf', src);
    // The filename alone is already true while a second copy of fixture 6 loads.
    if (oldSheet) await page.waitForFunction(sheet => !sheet.isConnected, oldSheet, { timeout: this.timeout });
    await this.loaded(path.basename(src));
    if (!this.evidence) {
      const coach = page.locator('#coach');
      await coach.waitFor();
      assert.match(await coach.innerText(), /글자를 누르면 고치고, 빈칸을 누르면 채웁니다/);
      await page.locator('#dismiss-coach').click();
    }
    assert.ok(!await page.locator('#coach').isVisible(), 'coach repeated after dismissal');
    const regions = { ...this.plan.targets };
    if (this.plan.paragraph_box) regions.body = this.plan.paragraph_box;
    if ([5, 6, 8].includes(this.result.item)) regions.applicant = [134, 170, 538, 246];
    if (this.result.item === 6) regions.signature = [335, 505, 540, 550];
    this.evidence = { number: evidenceLabel, regions };
    await this.paperEvidence('before');
  }

  async paperEvidence(phase) {
    // Save comparable UI crops even when an editor never opens or export fails.
    const { number, regions } = this.evidence;
    for (const [name, rect] of Object.entries(regions)) {
      const uri = await this.page.locator('.page[data-p="1"] > img').evaluate((img, { size, rect }) => {
        if (!img.complete || !img.naturalWidth) throw Error('page image not ready for evidence');
        const sx = img.naturalWidth / size[0], sy = img.naturalHeight / size[1];
        const canvas = document.createElement('canvas');
        const x = Math.max(0, Math.floor((rect[0] - 8) * sx));
        const y = Math.max(0, Math.floor((rect[1] - 8) * sy));
        canvas.width = Math.min(img.naturalWidth, Math.ceil((rect[2] + 8) * sx)) - x;
        canvas.height = Math.min(img.naturalHeight, Math.ceil((rect[3] + 8) * sy)) - y;
        canvas.getContext('2d').drawImage(img, -x, -y);
        return canvas.toDataURL('image/png');
      }, { rect, size: this.plan.sizes[0] });
      await fs.writeFile(path.join(this.directory, 'ui-' + number + '-' + name + '-' + phase + '.png'),
        Buffer.from(uri.split(',')[1], 'base64'));
    }
  }

  async loaded(name) {
    const page = this.page;
    await page.waitForFunction(n => document.querySelector('#doc-name')?.textContent === n &&
      !document.querySelector('#workspace').hidden && !document.querySelector('#switch-pdf').disabled,
    name, { timeout: this.timeout });
    await page.waitForFunction(loadedImage, '.page[data-p="1"] > img', { timeout: this.timeout });
    await this.idle();
  }

  async clickPaper(rect, clickCount = 1) {
    const sheet = this.page.locator('.page[data-p="1"]');
    const box = await sheet.boundingBox();
    const [w, h] = this.plan.sizes[0];
    const x = (rect[0] + rect[2]) / 2 * box.width / w;
    const y = (rect[1] + rect[3]) / 2 * box.height / h;
    // Clicking the sheet permits its real topmost descendant to receive the event.
    await sheet.click({ position: { x, y }, clickCount });
  }

  async readDigest(rect) {
    const hash = await this.page.evaluate(imageDigest, { rect, size: this.plan.sizes[0] });
    assert.ok(hash, 'source page image has not decoded');
    return hash;
  }

  async repainted(rect, hash) {
    await this.page.waitForFunction(imageDigest, { rect, size: this.plan.sizes[0], different: hash },
      { timeout: this.timeout });
    await this.idle();
  }

  async replaceText(input, value) {
    await input.press('ControlOrMeta+a');
    // Chromium inserts composed Hangul as Unicode text, as an IME would.
    await this.page.keyboard.insertText(value);
    assert.equal(await input.inputValue(), value, 'text did not reach the editor');
    await input.press('Enter');
  }

  async printed(key, old, text, options = {}) {
    const page = this.page;
    const rect = this.plan.targets[key];
    const input = page.locator('.printed-entry');
    const hash = await this.readDigest(rect);
    if (options.ocr) {
      // Observe before the click so an unusually fast OCR result cannot hide its loading state.
      await page.evaluate(() => {
        window.accSawReading = false;
        const observer = new MutationObserver(() => {
          const entry = document.querySelector('.printed-entry');
          const status = document.querySelector('#status');
          if ((entry?.readOnly && entry.offsetWidth && /글자 읽는 중/.test(entry.placeholder)) ||
              (status?.offsetWidth && /글자 읽는 중/.test(status.textContent))) {
            window.accSawReading = true;
            observer.disconnect();
          }
        });
        observer.observe(document.body, { attributes: true, childList: true, subtree: true });
      });
    }
    await this.clickPaper(rect);
    await input.waitFor({ timeout: this.timeout });
    await page.waitForFunction(() => {
      const el = document.querySelector('.printed-entry');
      return el && !el.readOnly && el.value.trim();
    }, null, { timeout: this.timeout });
    const initial = await input.inputValue();
    this.result.observations.push({ word: key, prefill: initial });
    if (options.ocr) {
      assert.ok(await page.evaluate(() => window.accSawReading), 'missing visible 글자 읽는 중 OCR status');
      // Recognition mistakes are editable. Check that the populated editor actually
      // covers the clicked word, not an unrelated field elsewhere on the page.
      const editor = await input.boundingBox(), paper = await page.locator('.page[data-p="1"]').boundingBox();
      const sx = paper.width / this.plan.sizes[0][0], sy = paper.height / this.plan.sizes[0][1];
      const x = paper.x + (rect[0] + rect[2]) / 2 * sx, y = paper.y + (rect[1] + rect[3]) / 2 * sy;
      assert.ok(editor.x <= x && x <= editor.x + editor.width && editor.y <= y && y <= editor.y + editor.height,
        'OCR prefill is outside the clicked word');
    } else if (options.suffix) {
      assert.ok([old, old + options.suffix].includes(initial), 'incorrect amount prefill: ' + initial);
    } else {
      assert.equal(initial, old, 'printed editor must prefill the clicked word');
    }
    const scanEdit = options.scan && await observeScanEdit(page);
    await this.replaceText(input, text + (options.suffix && initial === old + options.suffix ? options.suffix : ''));
    await input.waitFor({ state: 'hidden', timeout: this.timeout });
    await this.repainted(rect, hash);
    return { key, rect, page: 1, old, text, ...options, ...(scanEdit && { scan_edit: await scanEdit() }) };
  }

  async offers() {
    const { rows, issues, metadataError } = await this.page.evaluate(async sizes => {
      const request = window.pdfPatchTransport?.request || fetch;
      const token = new URL(location.href).searchParams.get('t') || '';
      let fields = [], metadataError;
      try {
        const res = await request('/api/info', { headers: { 'X-Token': token } });
        if (!res.ok) throw Error('HTTP ' + res.status);
        fields = (await res.json()).fields || [];
      } catch (error) { metadataError = String(error); }
      const visible = [...document.querySelectorAll('.page .f[data-id]')].filter(el =>
        el.offsetWidth && !el.querySelector('button')?.disabled && !el.classList.contains('locked'));
      const options = [...document.querySelector('#field-list').options].filter(o => !o.disabled && !o.hidden);
      const ids = new Set([...visible.map(el => el.dataset.id), ...options.map(o => o.value)]);
      const rows = [], issues = [];
      for (const id of ids) {
        const f = fields.find(f => f.id === id);
        const overlay = visible.find(el => el.dataset.id === id);
        if (!f && !overlay) { issues.push('UI offers unmapped field ' + id); continue; }
        let rect = f?.display_rect, page = f?.page;
        if (overlay) {
          const sheet = overlay.closest('.page'), paper = sheet.getBoundingClientRect();
          const box = overlay.getBoundingClientRect();
          page = Number(sheet.dataset.p);
          const [width, height] = sizes[page - 1];
          rect = [(box.left - paper.left) * width / paper.width, (box.top - paper.top) * height / paper.height,
            (box.right - paper.left) * width / paper.width, (box.bottom - paper.top) * height / paper.height];
        }
        rows.push({ id, page, rect, purpose: f?.purpose,
          label: options.find(o => o.value === id)?.textContent || overlay?.title || f?.label });
      }
      return { rows, issues, metadataError };
    }, this.plan.sizes);
    if (metadataError) this.result.observations.push({ field_metadata_unavailable: metadataError });
    this.result.failures.push(...issues);
    return rows;
  }

  fieldAt(rows, at) {
    const hits = rows.filter(({ page, rect: [l, t, r, b] }) =>
      page === 1 && l <= at[0] && at[0] <= r && t <= at[1] && at[1] <= b);
    assert.equal(hits.length, 1, 'expected one offered applicant field at ' + at + ', found ' + hits.length);
    return hits[0];
  }

  async fill(field, key, text) {
    const { id, rect } = field;
    const page = this.page;
    const hash = await this.readDigest(rect);
    await this.clickPaper(rect);
    await page.waitForFunction(id => document.querySelector('#field-list').value === id &&
      document.querySelector('#entry').offsetWidth > 0, id, { timeout: this.timeout });
    const input = page.locator('#entry');
    assert.equal(await input.inputValue(), '', 'applicant field must start blank');
    await this.replaceText(input, text);
    await page.locator('.f.filled[data-id="' + id + '"]').waitFor({ timeout: this.timeout });
    await this.repainted(rect, hash);
    return { key, page: 1, rect, text };
  }

  async save(label, targets) {
    const page = this.page;
    const dest = path.join(this.directory, label + '.pdf');
    // Some files open a pre-submission dialog. Register the real download listener
    // before clicking so an immediate Blob download is never missed.
    const download = page.waitForEvent('download', { timeout: this.timeout });
    download.catch(() => {}); // A failed initiating click may finish the item first.
    const dialog = page.locator('#check-download');
    const first = Promise.race([download.then(() => 'download'),
      dialog.waitFor({ timeout: this.timeout }).then(() => 'check')]);
    first.catch(() => {});
    await page.locator('#download').click();
    if (await first === 'check') await dialog.click();
    await (await download).saveAs(dest);
    const result = oracle('verify', { src: this.src, dest, targets, directory: this.directory }, this.result.edition);
    this.result.pdfs.push({ file: path.basename(dest), ...result });
    for (const error of result.errors) this.result.failures.push(label + ' — ' + error);
    if (await page.locator('#dialog[open]').isVisible()) await page.locator('#dialog-close').click();
    await this.idle();
    return dest;
  }

  async committedPdf() {
    // The download button would try to submit the rejected draft again.
    const bytes = await this.page.evaluate(async () => {
      const request = window.pdfPatchTransport?.request || fetch;
      const token = new URL(location.href).searchParams.get('t') || '';
      const response = await request('/api/download', { headers: { 'X-Token': token } });
      if (!response.ok) throw Error('Cannot read committed PDF (HTTP ' + response.status + ')');
      return Array.from(new Uint8Array(await response.arrayBuffer()));
    });
    return Buffer.from(bytes);
  }

  async crop(name, selector) {
    const loc = this.page.locator(selector).first();
    await loc.screenshot({ path: path.join(this.directory, name + '.png'), timeout: this.timeout });
  }
}
