import assert from 'node:assert/strict';
import { setTimeout as delay } from 'node:timers/promises';
import test from 'node:test';
import { createPageEditor } from '../src/pdf_patch/ui_static/printed.js';
import * as scan from '../src/pdf_patch/ui_static/scan.js';

function deferred() {
  let resolve;
  const promise = new Promise(done => { resolve = done; });
  return { resolve, promise };
}

// The real pointer and editor controllers run against a 400 x 600 point sheet.
class Element extends EventTarget {
  constructor(tag, className = '') {
    super();
    Object.assign(this, { tagName: tag.toUpperCase(), className, style: {}, attrs: {}, offsetWidth: 180, offsetHeight: 54,
      children: [], value: '', classList: { contains: () => false } });
  }
  get isConnected() { return this === document.body || !!this.parentNode?.isConnected; }
  append(...children) {
    for (const child of children) { child.parentNode = this; this.children.push(child); }
  }
  remove() {
    if (this.parentNode) this.parentNode.children.splice(this.parentNode.children.indexOf(this), 1);
    this.parentNode = null;
  }
  querySelector(selector) {
    for (const child of this.children) {
      if (selector.startsWith('.') ? child.className.split(' ').includes(selector.slice(1)) :
          child.tagName === selector.toUpperCase()) return child;
      const match = child.querySelector(selector);
      if (match) return match;
    }
    return null;
  }
  closest() { return null; }
  focus() { document.activeElement = this; }
  select() {}
  setAttribute(k, v) { this.attrs[k] = v; }
  getAttribute(k) { return this.attrs[k]; }
  removeAttribute(k) { delete this.attrs[k]; }
  getBoundingClientRect() { return { left: 0, top: 0, width: 400, height: 600 }; }
}

function paper(post, changed = () => {}, busy = () => false, action = work => work()) {
  globalThis.document = { body: new Element('body'), createElement: tag => new Element(tag),
    getElementById: () => null };
  const messages = [];
  const app = createPageEditor({
    state: () => ({ mode: 1, busy: busy(), info: { doc_id: 1, version: 0, sizes: [[400, 600]], scanned_pages: [1] } }),
    t: key => key, status: (msg, error) => messages.push([msg, error]), post, changed,
    lang: () => 'ko', transport: () => null, commitEditor: () => app.commit(), action,
  }, scan);
  const sheet = new Element('div');
  document.body.append(sheet);
  app.bind(sheet, 1);
  function click(x, y) {
    for (const name of ['pointerdown', 'click']) {
      const event = Object.assign(new Event(name), { detail: 1, button: 0, clientX: x, clientY: y });
      sheet.dispatchEvent(event);
    }
  }
  function key(name) {
    sheet.querySelector('.printed-entry').onkeydown({ key: name, preventDefault() {}, stopPropagation() {} });
  }
  return { app, sheet, click, key, messages };
}

test('slow hit test responds immediately, unrecognized ink inserts at the click', async () => {
  const hit = deferred(), read = deferred(), saved = deferred();
  const { app, sheet, click, key, messages } = paper(async (route, body) => {
    if (route === 'words') return { words: [] };
    if (route === 'hit') return hit.promise;
    if (route === 'read-region') return read.promise;
    assert.equal(route, 'blank');
    assert.deepEqual([body.page, body.x, body.y, body.value], [1, 73, 110, '새 글']);
    assert.equal(body.rect[0], body.x);
    assert.equal((body.rect[1] + body.rect[3]) / 2, body.y);
    return {};
  }, saved.resolve);
  const start = performance.now();
  click(73, 110);
  assert.ok(sheet.querySelector('.paper-pending').querySelector('progress'));
  assert.ok(performance.now() - start < 1000);
  await delay(350);
  assert.equal(sheet.querySelector('.paper-pending').hidden, false);
  hit.resolve({ ink: true });
  await delay(0);
  assert.equal(sheet.querySelector('.printed-entry').readOnly, true);
  assert.ok(sheet.querySelector('.printed-ocr-progress'));
  read.resolve({ words: [{ text: 'distant', rect: [150, 155, 178, 169] }] });
  await delay(0);
  const input = sheet.querySelector('.printed-entry');
  assert.equal(input, document.activeElement);
  assert.equal(input.getAttribute('aria-label'), '새 글 입력');
  assert.equal(input.value, '');
  assert.ok(messages.at(-1)[0].includes('찾지 못했습니다'));
  assert.equal(app.dirty(), false);
  input.value = '새 글';
  key('Enter');
  await saved.promise;
  assert.equal(sheet.querySelector('.printed-entry'), null);
  app.close();
});

test('an empty OCR reply to a dismissed click cannot replace a newer prefill', async () => {
  const read = deferred();
  const writes = [];
  const { app, sheet, click, key } = paper(async route => {
    if (route === 'words') return { words: [{ text: 'Hello', rect: [160, 180, 195, 194] }] };
    if (route === 'hit') return { ink: true };
    if (route === 'read-region') return read.promise;
    writes.push(route);
  });
  click(70, 110);
  await delay(310);
  assert.ok(sheet.querySelector('.printed-entry').readOnly);
  click(170, 189);
  await delay(310);
  read.resolve({ words: [] });
  await delay(0);
  assert.equal(sheet.querySelector('.printed-entry').value, 'Hello');
  key('Escape');
  assert.equal(sheet.querySelector('.printed-entry'), null);
  assert.deepEqual(writes, []);
  app.close();
});

test('tight crop recovers a word at the pointer and rejects a lone border glyph', async () => {
  for (const text of ['L734', '|']) {
    const crops = [];
    const { app, sheet, click, key } = paper(async (route, body) => {
      if (route === 'words') return { words: [] };
      if (route === 'hit') return { ink: true };
      assert.equal(route, 'read-region');
      crops.push(body.rect);
      return { words: crops.length === 1 ? [] : [{ text, rect: [95, 90, 130, 110] }] };
    });
    click(105, 100);
    await delay(310);
    assert.deepEqual(crops, [[5, 35, 205, 165], [45, 68, 165, 132]]);
    const input = sheet.querySelector('.printed-entry');
    assert.equal(input.value, text === '|' ? '' : text);
    assert.equal(input.getAttribute('aria-label'), text === '|' ? '새 글 입력' : 'ui.printedText');
    key('Escape');
    assert.equal(app.dirty(), false);
    app.close();
  }
});

test('paper inside a coarse optical title box opens a clean insertion draft', async () => {
  const calls = [];
  const { app, sheet, click, key } = paper(async route => {
    calls.push(route);
    if (route === 'words') return { words: [{ text: 'TITLE', line: 'ocr-3', rect: [60, 100, 390, 290] }] };
    assert.equal(route, 'hit');
    return { ink: false };
  });
  click(70, 113);
  await delay(310);
  const input = sheet.querySelector('.printed-entry');
  assert.equal(input.getAttribute('aria-label'), '새 글 입력');
  assert.equal(input.value, '');
  key('Escape');
  assert.deepEqual(calls, ['words', 'hit']);
  app.close();
});

test('a click during a write survives the previous editor closing', async t => {
  const original = globalThis.MouseEvent;
  globalThis.MouseEvent = class extends Event {
    constructor(type, init) {
      super(type, init);
      Object.assign(this, { detail: init.detail, clientX: init.clientX, clientY: init.clientY });
    }
  };
  t.after(() => { globalThis.MouseEvent = original; });
  let busy = true, resume;
  const { app, sheet, click, key } = paper(async route => {
    if (route === 'words') return { words: [{ text: 'Next', rect: [160, 180, 195, 194] }] };
    assert.fail(route);
  }, () => {}, () => busy, work => busy ? (resume = work) : work());
  click(171, 185);
  assert.ok(sheet.querySelector('.paper-pending').querySelector('progress'));
  app.close();
  busy = false;
  resume();
  await delay(330);
  assert.equal(sheet.querySelector('.printed-entry').value, 'Next');
  assert.equal(sheet.querySelector('.paper-pending'), null);
  key('Escape');
  app.close();
});
