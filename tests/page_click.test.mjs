import assert from 'node:assert/strict';
import { setTimeout as delay } from 'node:timers/promises';
import test from 'node:test';
import { createPageEditor } from '../src/pdf_patch/ui_static/printed.js';
import * as scan from '../src/pdf_patch/ui_static/scan.js';

test('blank draft uses the printed height in the clicked column', () => {
  const words = [{text: 'Name', rect: [30, 60, 55, 75]}, {text: 'Date', rect: [74, 89, 90, 95]}];
  const rect = scan.blankRect([50, 100], words, [400, 600]);
  assert.equal(rect[3] - rect[1], 19.5);
});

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

function paper(post, changed = () => {}, busy = () => false, action = work => work(), pageInfo = {}, measure = () => ({samples: []})) {
  globalThis.document = { body: new Element('body'), createElement: tag => new Element(tag),
    getElementById: () => null };
  const messages = [];
  const app = createPageEditor({
    state: () => ({ mode: 1, busy: busy(), info: { doc_id: 1, version: 0, sizes: [[400, 600]],
      scanned_pages: [1], ...pageInfo } }),
    t: key => key, status: (msg, error) => messages.push([msg, error]),
    post: async (route, body) => route === 'line-style' ? measure(body) : post(route, body), changed,
    lang: () => 'ko', transport: () => null, commitEditor: () => app.commit(), action,
  }, scan);
  const sheet = new Element('div');
  document.body.append(sheet);
  app.bind(sheet, 1);
  function click(x, y) {
    for (const name of ['pointerdown', 'click']) {
      const [clientX, clientY] = name === 'click' ? [Math.floor(x), Math.floor(y)] : [x, y];
      const event = Object.assign(new Event(name), { detail: 1, button: 0, clientX, clientY });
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

test('blank paper on a scan page probes ink, sizes from nearest printed line, and insets commit', async () => {
  const hits = [], blanks = [];
  const saved = deferred();
  const { app, sheet, click, key, messages } = paper(async (route, body) => {
    if (route === 'words') {
      return {
        words: [
          { text: 'BIG', line: 'ocr-0-0', rect: [10, 10, 390, 90] },
          { text: '성명', line: 'ocr-1-0', rect: [40, 188, 120, 212] },
        ],
      };
    }
    if (route === 'hit') { hits.push(body.rect); return { ink: false }; }
    assert.equal(route, 'blank');
    blanks.push(body);
    return {};
  }, saved.resolve);
  const start = performance.now();
  click(200, 200);
  assert.ok(sheet.querySelector('.paper-pending').querySelector('progress'));
  assert.ok(performance.now() - start < 1000);
  await delay(310);
  assert.deepEqual(hits, [[198, 198, 202, 202]]);
  const input = sheet.querySelector('.printed-entry');
  assert.equal(input, document.activeElement);
  assert.equal(input.getAttribute('aria-label'), 'ui.blankText');
  assert.equal(input.value, '');
  assert.equal(input.style.minHeight, '0');
  assert.equal(input.style.boxSizing, 'border-box');
  // Height sized from nearest 24 pt printed line (24 * 1.3 = 31.2 pt), not default 13 pt.
  assert.ok(Math.abs(parseFloat(input.style.height) - 100 * 31.2 / 600) < 1e-4);
  assert.equal(messages.at(-1)[0], 'ui.printedKeys');
  input.value = '홍길동';
  key('Enter');
  await saved.promise;
  assert.equal(blanks.length, 1);
  assert.equal(blanks[0].x, 200);
  assert.equal(blanks[0].y, 200);
  assert.equal(blanks[0].rect[0], 200);
  assert.equal((blanks[0].rect[1] + blanks[0].rect[3]) / 2, 200);
  assert.ok(blanks[0].rect[2] - blanks[0].rect[0] < 200);
  assert.ok(blanks[0].rect[3] - blanks[0].rect[1] < 31.2);
  app.close();
});

test('oversized optical box with layer_rect probes ink for both blank paper and printed ink', async () => {
  let ink = false;
  const hits = [];
  const { app, sheet, click, key } = paper(async (route, body) => {
    if (route === 'words') {
      return {
        words: [
          { text: 'FAIRBANKS', line: 'ocr-3-0', rect: [60, 80, 360, 260], layer_rect: [60, 80, 360, 260] },
          { text: 'Author', line: 'ocr-4-0', rect: [60, 300, 140, 320] },
        ],
      };
    }
    assert.equal(route, 'hit');
    hits.push(body.rect);
    return { ink };
  });
  click(89, 116);
  await delay(310);
  assert.deepEqual(hits, [[83, 110, 95, 122]]);
  const blankInput = sheet.querySelector('.printed-entry');
  assert.equal(blankInput.getAttribute('aria-label'), '새 글 입력');
  assert.equal(blankInput.value, '');
  // Ignores 180 pt coarse box and adopts nearest 20 pt line (20 * 1.3 = 26 pt).
  assert.ok(Math.abs(parseFloat(blankInput.style.height) - 100 * 26 / 600) < 1e-4);
  key('Escape');

  ink = true;
  click(150, 150);
  await delay(310);
  assert.equal(hits.length, 2);
  const wordInput = sheet.querySelector('.printed-entry');
  assert.equal(wordInput.getAttribute('aria-label'), 'ui.printedText');
  assert.equal(wordInput.value, 'FAIRBANKS');
  key('Escape');
  app.close();
});

test('textless cover insertion falls back to fixed edit-text when blank returns no_room', async () => {
  const routes = [];
  const saved = deferred();
  const { app, sheet, click, key } = paper(async (route, body) => {
    routes.push([route, body]);
    if (route === 'words') return { words: [] };
    if (route === 'hit') return { ink: true };
    if (route === 'read-region') return { words: [] };
    if (route === 'blank') throw Object.assign(new Error('no_room'), { code: 'no_room' });
    assert.equal(route, 'edit-text');
    assert.equal(body.scope, 'fixed');
    assert.equal(body.value, '새 글');
    return {};
  }, saved.resolve);
  click(73, 110);
  await delay(310);
  const input = sheet.querySelector('.printed-entry');
  assert.equal(input.getAttribute('aria-label'), '새 글 입력');
  input.value = '새 글';
  key('Enter');
  await saved.promise;
  assert.equal(sheet.querySelector('.printed-entry'), null);
  const names = routes.map(([r]) => r);
  assert.ok(names.includes('blank') && names.includes('edit-text'));
  assert.equal(names.indexOf('edit-text'), names.indexOf('blank') + 1);
  app.close();
});

test('a native headline over a raster backdrop opens at the clicked word', async () => {
  const calls = [];
  const { sheet, click } = paper(async route => {
    calls.push(route);
    assert.equal(route, 'words');
    return { words: [{ rect: [32, 120, 152, 148], line: 'text-1', text: '개인정보' }] };
  }, undefined, undefined, undefined, { scanned_pages: [], backdrop_pages: [1] });
  click(92, 134);
  await delay(350);
  const input = sheet.querySelector('.printed-entry');
  assert.equal(input.value, '개인정보');
  assert.equal(input.getAttribute('aria-label'), 'ui.printedText');
  assert.equal(parseFloat(input.style.left), 8);
  assert.equal(parseFloat(input.style.top), 20);
  assert.deepEqual(calls, ['words']);
});

test('clicking vector outlines explains why the lettering cannot be edited', async () => {
  for (const scanned_pages of [[], [1]]) {
    const { sheet, click, messages } = paper(async () => ({
      words: [{ rect: [30, 65, 80, 96], line: 'outline', text: null, outline: true }],
    }), undefined, undefined, undefined, { scanned_pages });
    click(52, 80);
    await delay(350);
    assert.equal(sheet.querySelector('.printed-entry'), null);
    assert.ok(messages.some(([msg]) => msg.includes('벡터 윤곽선')));
  }
});

test('flat scanned paper accepts typing before the first page-word request finishes', async () => {
  const words = deferred(), saved = deferred(), routes = [];
  const { app, sheet, click, key } = paper(async (route, body) => {
    routes.push(route);
    if (route === 'words?prefetch=1&hover=1') return words.promise;
    assert.equal(route, 'blank');
    assert.deepEqual([body.x, body.y, body.value], [163.375, 12.75, 'Test 42']);
    return {};
  }, saved.resolve);
  const img = new Element('img');
  Object.assign(img, { complete: true, naturalWidth: 800, naturalHeight: 1200 });
  sheet.append(img);
  const create = document.createElement;
  document.createElement = tag => tag !== 'canvas' ? create(tag) : {
    getContext: () => ({ drawImage() {}, getImageData(x, y, w, h) {
      const data = new Uint8ClampedArray(4*w*h);
      for (let i = 0; i < w*h; i++) data.set([164 + i%2, 201, 207, 255], i*4);
      return { data };
    } }),
  };
  const hover = () => sheet.dispatchEvent(Object.assign(new Event('pointermove'), { clientX: 163, clientY: 12, buttons: 0 }));
  hover();
  assert.deepEqual(routes, []);
  click(163.375, 12.75);
  await delay(0);
  hover();
  const input = sheet.querySelector('.printed-entry');
  assert.equal(input, document.activeElement);
  assert.equal(input.getAttribute('aria-label'), 'ui.blankText');
  input.value = 'Test 42';
  words.resolve({ words: [] });
  await delay(310);
  assert.equal(sheet.querySelector('.printed-entry'), input);
  key('Enter');
  await saved.promise;
  assert.deepEqual(routes, ['words?prefetch=1&hover=1', 'blank']);
  app.close();
});

test('the first word click starts a single foreground read after an idle hover', async () => {
  const response = deferred(), routes = [];
  const { app, sheet, click } = paper(async route => {
    routes.push(route);
    return response.promise;
  });
  sheet.dispatchEvent(Object.assign(new Event('pointermove'), { clientX: 104, clientY: 98, buttons: 0 }));
  assert.deepEqual(routes, []);
  click(104, 98);
  await delay(310);
  assert.deepEqual(routes, ['words']);
  response.resolve({ words: [{ rect: [82, 90, 122, 105], text: 'word', line: 'text-1' }] });
  await delay(0);
  assert.equal(sheet.querySelector('.printed-entry').value, 'word');
  app.close();
});

test('regional OCR keeps a highlighted word rectangle when all four edges match', async () => {
  const saved = deferred(), rect = [80, 90, 130, 105];
  const { app, sheet, click, key } = paper(async (route, body) => {
    if (route === 'words') return { words: [{ text: null, rect, line: 'ink-1' }] };
    if (route === 'hit') return { ink: true };
    if (route === 'read-region') return { words: [{ text: 'under', rect: [80.2, 89.6, 130.1, 104.9] }] };
    assert.equal(route, 'edit-text');
    assert.deepEqual(body.rect, rect);
    return {};
  }, saved.resolve);
  const hover = sheet.querySelector('.word-hover');
  hover.hidden = false;
  hover.getBoundingClientRect = () => ({ left: 80, top: 90, right: 130, bottom: 105 });
  click(105, 97);
  await delay(320);
  const input = sheet.querySelector('.printed-entry');
  assert.equal(input.value, 'under');
  input.value = 'Xnderunder';
  key('Enter');
  await saved.promise;
  app.close();
});

test('use the full printed word when OCR reads only its upper half and a neighbour confirms the baseline', async () => {
  const saved = deferred(), first = [42, 71, 73, 89], second = [79, 71, 111, 89];
  const { app, sheet, click, key } = paper(async (route, body) => {
    if (route === 'words') return { words: [first, second].map(rect => ({ rect, text: null, line: 'ink-0' })) };
    if (route === 'hit') return { ink: true };
    if (route === 'read-region') return { words: [
      { text: '접수', rect: [43, 73, 71, 81] }, { text: '서류', rect: [81, 73, 110, 88] },
    ] };
    assert.equal(route, 'edit-text');
    assert.deepEqual(body.rect, first);
    return {};
  }, saved.resolve);
  click(57, 80);
  await delay(320);
  const input = sheet.querySelector('.printed-entry');
  assert.equal(input.value, '접수');
  input.value = '접수신청서';
  key('Enter');
  await saved.promise;
  app.close();
});

test('a connected ink run spanning two words keeps only the corroborated token', async () => {
  let reads = 0;
  const saved = deferred();
  const { app, sheet, click, key } = paper(async (route, body) => {
    if (route === 'words') return { words: [{ text: null, rect: [35, 90, 130, 110], line: 'ink-1' }] };
    if (route === 'hit') return { ink: true };
    if (route === 'read-region') {
      ++reads;
      return { words: reads === 1 ? [
        { text: 'First', rect: [37, 92, 65, 108] }, { text: 'Last', rect: [82, 92, 129, 109] },
      ] : [{ text: 'Last', rect: [84, 91, 126, 108] }] };
    }
    assert.equal(route, 'edit-text');
    assert.deepEqual(body.rect, [84, 92, 126, 108]);
    return {};
  }, saved.resolve);
  click(101, 100);
  await delay(320);
  const input = sheet.querySelector('.printed-entry');
  assert.equal(input.value, 'Last');
  input.value = 'Middle';
  key('Enter');
  await saved.promise;
  assert.equal(reads, 2);
  app.close();
});

test('cold Enter waits for its measured line even when words arrive first', async () => {
  const measurement = deferred(), saved = deferred();
  const style = {source_revision: 'original', display_rect: [70,72,103,84], baseline_offset: 6,
    class_heights: {cap: null}, samples: [{height:12, color:[26,52,128], stroke:1}]};
  const requests = [];
  const {app,sheet,key} = paper(async () => assert.fail('unexpected background request'));
  const ctrl = scan.createScan({state:()=>({info:{scanned_pages:[1]},mode:1}),
    post:async (route, body) => {
      if (route === 'line-style') return measurement.promise;
      requests.push(route);
      assert.deepEqual(body.line_style, style);
      assert.ok(body.rect[3]-body.rect[1] > 20);
      assert.equal(sheet.querySelector('.printed-entry').style.color, 'rgb(26,52,128)');
      if (route === 'blank') throw Object.assign(Error('no room'), {code:'no_room'});
      assert.equal(body.blank_fallback,true);
      return {};
    }, action:fn=>fn(), t:k=>k, status(){}, changed:saved.resolve});
  const input = ctrl.openBlank(sheet,1,[83,104],[83,98,303,110],[400,600]);
  input.value = '42';
  key('Enter');
  ctrl.cachePageWords('1/0',1,[{rect:[25,54,55,62],text:'Late'}]);
  await delay(0);
  assert.deepEqual(requests,[]);
  measurement.resolve(style);
  await saved.promise;
  assert.deepEqual(requests,['blank','edit-text']);
  ctrl.close();
  app.close();
});

test('a cold blank accepts typing while its form field is still being identified', async () => {
  const lookup = deferred(), saved = deferred();
  const { sheet, key } = paper(() => assert.fail('unexpected paper request'));
  const field = new Element('button');
  const controller = scan.createScan({
    state: () => ({info: {doc_id: 1, version: 0, scanned_pages: [1]}, mode: 1}),
    findBlankField: () => lookup.promise,
    applyBlankField: (target, value) => {
      assert.equal(target, field);
      saved.resolve(value);
      return true;
    },
    post: async route => assert.equal(route, 'cancel-line-style'),
    t: key => key, status() {}, action: work => work(),
  });
  const input = controller.openBlank(sheet, 1, [40, 90], [40, 80, 260, 100], [400, 600]);
  assert.equal(document.activeElement, input);
  input.value = '신청인';
  key('Enter');
  lookup.resolve(field);
  assert.equal(await saved.promise, '신청인');
  controller.close();
});
