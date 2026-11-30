// Exercise the feedback deadline with a deterministic browser clock.
import assert from 'node:assert/strict';
import test from 'node:test';
import vm from 'node:vm';
import { watchNoRoom } from './layout_items.mjs';

const ko = '공간이 부족합니다. 문구를 줄여 주세요.';
function observe(text, at, { hidden = false, offscreen = false, initial = '' } = {}) {
  let handler, frame, now = 1000;
  const notice = { innerText: initial, checkVisibility: () => !hidden,
    getBoundingClientRect: () => ({ width: 40, height: 20, left: 0, right: 40,
      top: offscreen ? 1200 : 0, bottom: offscreen ? 1220 : 20 }) };
  const window = {};
  vm.runInNewContext('(' + watchNoRoom.toString() + ')()', { window, innerWidth: 1280, innerHeight: 920,
    document: { querySelectorAll: () => [notice], addEventListener: (name, callback) => { handler = callback; },
      removeEventListener() {} }, performance: { now: () => now }, requestAnimationFrame: fn => { frame = fn; } });
  now += 14500; // OCR and typing can take longer than the commit deadline.
  handler({ key: 'Enter' });
  now += at;
  notice.innerText = text;
  frame();
  if (window.acceptanceNoRoom === undefined) {
    now += 5001;
    frame();
  }
  return window.acceptanceNoRoom;
}

test('space diagnosis and suggestion by the five-second deadline', () => {
  assert.equal(observe(ko, 5000)?.elapsed_ms, 5000);
  assert.equal(observe('no_room: use a shorter replacement.', 140)?.elapsed_ms, 140);
  assert.equal(observe(ko, 5001), null);
});

test('unrelated, stale, invisible and incomplete notices cannot pass', () => {
  for (const text of ['no_room', '짧게 입력하세요.', '일시적인 오류가 발생했습니다. 다시 시도하세요.']) {
    assert.equal(observe(text, 140), null);
  }
  for (const options of [{ hidden: true }, { offscreen: true }, { initial: ko }]) {
    assert.equal(observe(ko, 140, options), null);
  }
});
