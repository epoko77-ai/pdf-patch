import { observeScanEdit } from './browser.mjs';
import assert from 'node:assert/strict';
import path from 'node:path';

const normalized = text => text.trim().replace(/\s+/gu, ' ');
const editorSelector = 'textarea:visible, [contenteditable="true"]:visible, [contenteditable="plaintext-only"]:visible';
const editorValue = editor => editor.evaluate(el => el.value ?? el.innerText);

async function selectParagraph(j) {
  const { page, plan } = j;
  const editor = page.locator(editorSelector);
  await j.clickPaper(plan.edit.first, 3);
  try {
    await editor.waitFor({ timeout: 5000 });
    if (normalized(await editorValue(editor)) === normalized(plan.edit.prefill)) return;
  } catch (error) {
    if (error.name !== 'TimeoutError') throw error;
  }
  // Either gesture is sufficient. Retry with a real drag across all lines if
  // the edition only selected a word or line on the triple click.
  await page.keyboard.press('Escape');
  const sheet = page.locator('.page[data-p="1"]');
  await sheet.scrollIntoViewIfNeeded();
  const box = await sheet.boundingBox();
  const [w, h] = plan.sizes[0];
  function point(rect, dx) {
    return [box.x + (rect[0] + (rect[2] - rect[0]) * dx) * box.width / w,
      box.y + (rect[1] + rect[3]) / 2 * box.height / h];
  }
  await page.mouse.move(...point(plan.edit.first, .1));
  await page.mouse.down();
  await page.mouse.move(...point(plan.edit.last, .9), { steps: 14 });
  await page.mouse.up();
}

async function typeBlock(j, item) {
  const { page, plan: { edit } } = j;
  const editor = page.locator(editorSelector);
  await editor.waitFor({ timeout: j.timeout });
  await page.waitForFunction(el => el.isConnected && !el.readOnly && (el.value ?? el.innerText).trim(),
    await editor.elementHandle(), { timeout: j.timeout });
  const initial = await editorValue(editor);
  j.result.observations.push({ multiline_prefill: initial });
  assert.equal(normalized(initial), normalized(edit.prefill), 'incomplete or unordered multi-line prefill');
  let replacement = edit.new;
  if (item === 13) {
    // Retain the actual editor's paragraph breaks and non-breaking spaces.
    replacement = initial;
    for (const [old, text] of edit.edits) {
      assert.ok(replacement.includes(old), 'missing page edit target ' + old);
      replacement = replacement.replace(old, text);
    }
  }
  const hash = await j.readDigest(edit.region);
  await editor.fill(replacement);
  assert.equal(normalized(await editorValue(editor)), normalized(replacement));
  await editor.press('ControlOrMeta+Enter');
  await editor.waitFor({ state: 'hidden', timeout: j.timeout });
  await j.repainted(edit.region, hash);
}

export async function wholeParagraph(j) {
  await j.step('Open the three-line Korean paragraph', () => j.open(6));
  await j.step('Select the entire paragraph', () => selectParagraph(j));
  await j.step('Replace the multi-line prefill and apply', () => typeBlock(j, 12));
  await j.step('Check text, geometry and unaffected pixels', () =>
    j.save('whole-paragraph', [{ key: 'whole-paragraph', page: 1, checklist: 12 }]));
}

export async function wholePage(j) {
  await j.step('Open the plain document', () => j.open(4));
  await j.step('Choose 모든 텍스트 편집', async () => {
    const name = /모든\s*텍스트\s*편집/;
    const action = j.page.getByRole('button', { name }).or(j.page.getByRole('menuitem', { name }));
    if (!await action.isVisible()) await j.page.locator('#advanced > summary').click();
    await action.click();
  });
  await j.step('Edit two paragraphs in the full-page editor', () => typeBlock(j, 13));
  await j.step('Check every paragraph and the gaps between them', () =>
    j.save('whole-page', [{ key: 'whole-page', page: 1, checklist: 13 }]));
}

// This runs in Chromium. Measure from the actual Enter keydown through the
// first frame showing both the space diagnosis and a specific suggestion.
export function watchNoRoom() {
  const reason = /no[_ ]room|(?:exceeds?|insufficient|not enough).{0,30}(?:space|width|room)|too (?:long|wide) to fit|does(?:n't| not) fit|(?:공간|너비|폭|자리).{0,18}(?:부족|없|모자|넘|초과|좁)|들어갈 수 없|들어가지 않/i;
  const suggestion = /short(?:er|en)|(?:expand|widen|enlarge).{0,20}(?:region|area)|(?:짧게|짧은|줄이|줄여|줄인|줄일|넓히|넓혀|넓은)|\d+\s*자\s*(?:이내|이하)|축소/i;
  function notices() {
    const messages = [];
    for (const el of document.querySelectorAll('[role=alert], [role=status], [aria-live], dialog[open], [role=dialog], [role=alertdialog], .edit-error, .error')) {
      const r = el.getBoundingClientRect();
      if (!el.checkVisibility({ opacityProperty: true, visibilityProperty: true }) || !r.width || !r.height ||
          r.right <= 0 || r.left >= innerWidth || r.bottom <= 0 || r.top >= innerHeight) continue;
      const text = el.innerText;
      if (reason.test(text) && suggestion.test(text)) messages.push(text);
    }
    return messages;
  }
  const previous = new Set(notices());
  window.acceptanceNoRoom = undefined;
  document.addEventListener('keydown', function submitted(event) {
    if (event.key !== 'Enter') return;
    document.removeEventListener('keydown', submitted, true);
    const start = performance.now();
    function sample() {
      const elapsed = performance.now() - start;
      const text = notices().find(message => !previous.has(message));
      if (elapsed > 5000) window.acceptanceNoRoom = null;
      else if (text) window.acceptanceNoRoom = { text, elapsed_ms: elapsed };
      else requestAnimationFrame(sample);
    }
    requestAnimationFrame(sample);
  }, true);
}

async function scanTrial(j, fits) {
  if (!fits) await j.page.keyboard.press('Escape');
  await j.open(8, fits ? '8-shift' : '8-no-room');
  const { page, plan: { edit } } = j;
  const full = [0, 0, ...j.plan.sizes[0]];
  const hash = await j.readDigest(full);
  await j.clickPaper(edit.rect);
  const editor = page.locator('.printed-entry');
  await editor.waitFor({ timeout: j.timeout });
  await page.waitForFunction(() => {
    const el = document.querySelector('.printed-entry');
    return el && !el.readOnly && !el.disabled;
  }, null, { timeout: j.timeout });
  j.result.observations.push({ trial: fits ? 'shift' : 'no_room', ocr_prefill: await editor.inputValue() });
  await editor.fill(fits ? edit.new : edit.new.repeat(12));
  if (fits) {
    const scanEdit = await observeScanEdit(page);
    await editor.press('Enter');
    await editor.waitFor({ state: 'hidden', timeout: j.timeout });
    await j.repainted(full, hash);
    await j.save('scan-line', [{ key: 'scan-line', page: 1, checklist: 14, scan_edit: await scanEdit() }]);
  } else {
    await page.evaluate(watchNoRoom);
    await editor.press('Enter');
    await page.waitForFunction(() => window.acceptanceNoRoom !== undefined, null, { timeout: 5500 });
    const notice = await page.evaluate(() => window.acceptanceNoRoom);
    assert.ok(notice, 'no visible no_room explanation with a suggestion within 5 s of Enter');
    j.result.observations.push({ no_room: notice });
    await page.screenshot({ path: path.join(j.directory, 'no-room.png') });
    assert.equal(await j.readDigest(full), hash, 'rejected scan edit altered page pixels');
    assert.ok(await page.locator('#undo').isDisabled(), 'rejected scan edit created an undo step');
  }
}

export async function scanLine(j) {
  await j.attempt('Shift both trailing words into available paper', () => scanTrial(j, true));
  await j.attempt('Reject a replacement wider than the page within five seconds', () => scanTrial(j, false));
}
