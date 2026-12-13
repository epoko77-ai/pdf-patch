import assert from 'node:assert/strict';
import path from 'node:path';
import { choose, filenames } from './browser.mjs';

const replacement = '새로운 사업 계획을 제출하세요.';

async function rewrite(j, control) {
  const editor = j.page.locator('textarea.printed-entry');
  await j.clickPaper(j.plan.targets.first, 3);
  await editor.waitFor({ timeout: 5000 });
  assert.equal((await editor.inputValue()).replace(/\s+/gu, ' ').trim(), j.plan.prefill);
  const apply = j.page.getByRole('button', { name: '적용', exact: true }).and(
    j.page.locator('.printed-block-editor button'));
  assert.ok(await apply.isVisible(), 'Paragraph editor has no visible Apply button');
  const before = await j.readDigest(j.plan.targets.paragraph);
  await editor.fill(replacement);
  if (control === 'button') await apply.click();
  else await editor.press(control + '+Enter');
  await editor.waitFor({ state: 'hidden', timeout: j.timeout });
  await j.repainted(j.plan.targets.paragraph, before);
}

// Record the user-visible first page, independently of Playwright's polling,
// file chooser, coach dismissal and screenshot time.
function watchOpen(filename) {
  const measure = window.openMeasurement = { longestFrame: 0 };
  let last;
  document.querySelector('#file-input').addEventListener('change', () => {
    measure.start = last = performance.now();
    function frame(now) {
      measure.longestFrame = Math.max(measure.longestFrame, now - last);
      last = now;
      const img = document.querySelector('.page > img');
      if (document.querySelector('#doc-name').textContent === filename && img?.complete && img.naturalWidth &&
          !document.querySelector('#switch-pdf').disabled) {
        measure.end = now;
        measure.ready = performance.getEntriesByName('pdf-patch-ready').at(-1)?.startTime;
      } else requestAnimationFrame(frame);
    }
    requestAnimationFrame(frame);
  }, { once: true, capture: true });
}

export async function chromeParagraph(j) {
  const ocr = [];
  j.page.context().on('request', req => {
    if (/\/(models\/|runtime\/ort|ocr\.mjs)/.test(req.url())) ocr.push(req.url());
  });
  await j.page.evaluate(watchOpen, filenames[9]);
  await j.open(9);
  const m = await j.page.evaluate(() => window.openMeasurement);
  const elapsed = m.end - Math.max(m.start, m.ready || 0);
  j.result.observations.push({ first_page_after_ready_ms: elapsed, ocr_requests: ocr });
  assert.ok(elapsed < 5000, 'First native page was not visible within five seconds of editor readiness');
  assert.deepEqual(ocr, []);
  await j.step('Grow the input over 김영희', async () => {
    await j.clickPaper(j.plan.targets.name);
    const input = j.page.locator('.printed-entry');
    await input.waitFor();
    assert.equal(await input.inputValue(), '김영희');
    const initial = await input.boundingBox();
    assert.ok(initial.width >= 199 && await input.evaluate(e => parseFloat(getComputedStyle(e).fontSize)) >= 16);
    await input.fill('박철수 수석전문관 및 관련 부서의 문서 담당자');
    const grown = await input.boundingBox();
    assert.ok(grown.width > initial.width && Math.abs(initial.x - grown.x) <= 1);
    await input.press('Escape');
  });
  await j.step('Triple-click the Skia paragraph and apply with Command+Enter', () => rewrite(j, 'Meta'));
  await j.save('chrome-paragraph', [{ key: 'paragraph', page: 1, checklist: 16, rect: j.plan.targets.paragraph,
    old: '부서에서는', text: replacement, second: j.plan.second }]);
}

export async function switchAfterEdit(j) {
  await j.open(9);
  await j.step('Apply the two-line edit using the visible button', () => rewrite(j, 'button'));
  await j.step('Open the Hancom PDF with a responsive window', async () => {
    const { page } = j;
    let nativeDialog = false;
    page.on('dialog', () => { nativeDialog = true; });
    await page.evaluate(watchOpen, filenames[10]);
    await choose(page, '#switch-pdf', path.join(j.realFixtures, filenames[10]));
    await page.waitForFunction(() => window.openMeasurement.end, null, { timeout: 10000 });
    const m = await page.evaluate(() => window.openMeasurement);
    j.result.observations.push({ switch_ms: m.end - m.start, longest_frame_ms: m.longestFrame });
    assert.ok(m.end - m.start < 10000 && m.longestFrame < 1000 && !nativeDialog,
      'The second document exceeded the budget or blocked the window');
    assert.ok(await page.locator('#undo').isDisabled());
    await j.crop('after-switch', '.page[data-p="1"]');
    j.evidence = null;
  });
}
