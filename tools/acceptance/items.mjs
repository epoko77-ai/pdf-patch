import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { choose, fieldValues, filenames, oracle, samples } from './browser.mjs';

async function editTitle(j, number) {
  await j.step('Open ' + filenames[number], () => j.open(number));
  const target = await j.step('Click 위임장, check prefill, enter 확인서', () =>
    j.printed('title', '위임장', '확인서', { match_style: number === 1, scan: number !== 1, ocr: number === 3 }));
  await j.step('Download and inspect title', () => j.save('edited', [target]));
}

async function plainDocument(j) {
  await j.step('Open plain document', () => j.open(4));
  const edits = [];
  await j.attempt('Change amount', async () => {
    edits.push(await j.printed('amount', '1,250,000,000원', '1,300,000,000원', { suffix: '입니다.' }));
  });
  await j.attempt('Change name', async () => {
    edits.push(await j.printed('name', '홍길동', '김민수'));
  });
  if (edits.length) await j.step('Inspect amount and name in download', () => j.save('plain', edits));
}

async function applicantForm(j, number) {
  await j.open(number);
  const page = j.page;
  await page.locator('#ocr-progress').waitFor({ state: 'hidden', timeout: j.timeout });
  const rows = await j.offers();
  const audit = oracle('offers', { src: j.src, offered: rows });
  j.result.observations.push({ fixture: filenames[number], offered: rows, ...audit });
  if (audit.unexpected.length) {
    const ids = audit.unexpected.map(f => f.id).join(', ');
    j.result.failures.push(filenames[number] + ' offers ' + audit.unexpected.length + ' ineligible fields (' + ids + ')');
  }
  const targets = [];
  for (const { key, at, text } of fieldValues) {
    await j.attempt('Fill ' + key + ' in form ' + number, async () => {
      targets.push(await j.fill(j.fieldAt(rows, at), 'form' + number + '-' + key, text));
    });
  }
  if (targets.length) await j.step('Inspect form ' + number + ' download', () => j.save('form-' + number, targets));
}

async function seal(j) {
  const page = j.page;
  await page.locator('#mark').click();
  await page.locator('#dialog-mark').waitFor();
  await choose(page, '#seal-file', path.join(samples, 'sample-seal.jpg'));
  await page.locator('#placement-box').waitFor({ timeout: j.timeout });
  await page.waitForFunction(() => document.querySelector('#placement-page').naturalWidth > 0, null,
    { timeout: j.timeout });
  // Measure the actual preview against its full-page image, before pressing Apply.
  const rect = await page.evaluate(([w, h]) => {
    const p = document.querySelector('#placement-page').getBoundingClientRect();
    const r = document.querySelector('#placement-box').getBoundingClientRect();
    return [(r.left - p.left) / p.width * w, (r.top - p.top) / p.height * h,
      (r.right - p.left) / p.width * w, (r.bottom - p.top) / p.height * h];
  }, j.plan.sizes[0]);
  assert.ok(rect.every(Number.isFinite) && rect[0] >= 335 && rect[2] <= 545 &&
    rect[1] >= 502 && rect[3] <= 551 && rect[2] > rect[0] && rect[3] > rect[1],
  'seal preview did not target the applicant signature: ' + rect);
  const hash = await j.readDigest(rect);
  await page.locator('#confirm-mark').click();
  await page.locator('#dialog').waitFor({ state: 'hidden' });
  await j.repainted(rect, hash);
  return { key: 'seal', page: 1, rect, seal: true };
}

async function combined(j) {
  await j.step('Open Hancom form', () => j.open(1));
  const [name] = fieldValues;
  const field = j.fieldAt(await j.offers(), name.at);
  const filled = await j.step('Fill applicant name', () => j.fill(field, name.key, name.text));
  const edited = await j.step('Edit title in same session', () => j.printed('title', '위임장', '확인서'));
  const marked = await j.step('Choose seal photo and confirm placement', () => seal(j));
  await j.step('Inspect all three changes in one download', () => j.save('combined', [filled, edited, marked]));
}

async function advanced(j, selector) {
  await j.page.locator('#advanced > summary').click();
  await j.page.locator('#advanced-options ' + selector).click();
}

async function mode(j, n) {
  await advanced(j, '[data-mode="' + n + '"]');
  await j.page.locator({ 2: '#agency-heading', 3: '#receipt', 4: '#machine', 5: '#batch-panel' }[n]).waitFor();
  assert.equal(await j.page.locator('#advanced [aria-current="page"]').getAttribute('data-mode'), String(n));
  assert.ok(await j.page.locator('#back-editor').isVisible(), 'missing return to editor');
}

async function back(j) {
  await j.page.locator('#back-editor').click();
  await j.page.locator('#back-editor').waitFor({ state: 'hidden' });
}

async function receipt(j) {
  const page = j.page;
  await mode(j, 3);
  await j.crop('before', '#receipt .drop-zone');
  await j.attempt('Verify both sample submissions', async () => {
    const button = page.locator('#receipt').getByRole('button', { name: '샘플로 해보기', exact: true });
    await button.click();
    for (const [id, verdict] of [['#example-filled', 'PASS'], ['#example-changed', 'FAIL']]) {
      await page.locator(id).click({ timeout: j.timeout });
      await page.waitForFunction(v => document.querySelector('#verdict').textContent.trim() === v, verdict,
        { timeout: j.timeout });
      if (verdict === 'FAIL') await page.locator('#receipt-sheet .region').first().waitFor();
      await j.crop(verdict.toLowerCase(), '#verdict');
      const pending = page.waitForEvent('download');
      const [file] = await Promise.all([pending, page.locator('#report-download').click()]);
      const destination = path.join(j.directory, verdict.toLowerCase() + '.json');
      await file.saveAs(destination);
      const report = JSON.parse(await readFile(destination, 'utf8'));
      assert.equal(report.ok, verdict === 'PASS', 'verdict disagrees with downloaded report');
      if (verdict === 'FAIL') assert.ok(report.regions?.length, 'FAIL report has no located change');
    }
  });
  await j.attempt('Verify a policy-free PDF and follow the offered next step', async () => {
    await choose(page, '#submission-file', path.join(j.fixtures, filenames[4]));
    await page.locator('#no-policy').waitFor({ timeout: j.timeout });
    const help = await page.locator('#no-policy p').innerText();
    assert.match(help, /규칙|정책/);
    assert.match(help, /검증할 수 없|검증.*불가/);
    assert.match(help, /서식 설정/);
    await j.crop('after', '#no-policy');
    await page.locator('#no-policy').getByRole('button', { name: /서식 설정/ }).click();
    await j.loaded(filenames[4]);
    await page.locator('#agency-heading').waitFor();
  });
}

async function hasAction(j, screen, selector) {
  // Keep the search inside the screen. Header, navigation and theme buttons cannot
  // satisfy a missing next step in an otherwise empty panel.
  const action = j.page.locator(selector).first();
  await action.waitFor();
  assert.ok(await action.isEnabled(), screen + ' has a disabled next step');
  assert.ok((await action.innerText()).trim() || await action.getAttribute('aria-label'),
    screen + ' has an unnamed next step');
  j.result.observations.push({ screen, action: (await action.innerText()).trim() || selector });
}

async function stateAndNavigation(j) {
  const page = j.page;
  await hasAction(j, 'Home', '#start-view #open-pdf');
  await hasAction(j, 'Try scanned sample', '#start-view #sample');
  assert.equal(await page.locator('#start-view button:visible').count(), 2);
  for (const [n, name, selector] of [
    [2, 'Design', '#agency-heading #design-sample'], [3, 'Receipt', '#receipt #verify-sample'],
    [4, 'Machine review', '#machine #review-open'], [5, 'Batch', '#batch-panel #batch-open'],
  ]) {
    await j.attempt('Next step on ' + name, async () => {
      await mode(j, n);
      await hasAction(j, name, selector);
      await back(j);
      await page.locator('#open-pdf').waitFor();
    });
  }
  await j.step('Open the form and select applicant name', () => j.open(1));
  await hasAction(j, 'Edit & fill', '#editor-actions #download');
  assert.ok(!await page.locator('#tools').isVisible());
  for (const expanded of [true, false]) {
    await advanced(j, '#to-tools');
    assert.equal(await page.locator('#tools').isVisible(), expanded);
  }
  await advanced(j, '#start-draw');
  await hasAction(j, 'Draw a field', '#back-editor');
  assert.ok(await page.locator('body').evaluate(el => el.classList.contains('draw-mode')));
  await back(j);
  for (const [name, selector] of [['recipe', '#save-recipe'], ['theme', '#dialog-theme button']]) {
    await advanced(j, '#' + name);
    await hasAction(j, name, selector);
    await page.locator('#dialog-close').click();
    await page.locator('#dialog').waitFor({ state: 'hidden' });
  }
  const field = j.fieldAt(await j.offers(), fieldValues[0].at);
  const key = 'history-name', value = fieldValues[0].text;
  const initial = await j.readDigest(field.rect);
  await j.clickPaper(field.rect);
  const input = page.locator('#entry');
  await input.waitFor();
  assert.equal(await page.locator('#field-list').inputValue(), field.id);
  await input.click();
  await page.keyboard.insertText(value);
  await j.step('Keep the in-progress entry across KO → EN → KO', async () => {
    const originalLabel = await page.locator('#download').innerText();
    for (const lang of ['en', 'ko']) {
      await advanced(j, '#language');
      await page.keyboard.press(lang === 'en' ? 'ArrowDown' : 'ArrowUp');
      await page.keyboard.press('Enter');
      await page.waitForFunction(l => document.documentElement.lang === l, lang);
      assert.equal(await input.inputValue(), value, 'draft lost on language switch');
      assert.ok(await input.isVisible(), 'open entry closed on language switch');
      await page.waitForFunction(() => document.activeElement === document.getElementById('entry'));
      assert.ok(await input.evaluate(el => el === document.activeElement), 'open entry lost keyboard focus');
      assert.equal(await page.locator('#field-list').inputValue(), field.id, 'selected field lost');
      assert.equal(await page.locator('#doc-name').innerText(), filenames[1]);
      const label = await page.locator('#download').innerText();
      if (lang === 'en') assert.notEqual(label, originalLabel, 'download control was not translated');
      else assert.equal(label, originalLabel);
    }
  });
  await j.step('Commit, undo, and redo with exact preview restoration', async () => {
    await input.press('Enter');
    const filled = page.locator('.f.filled[data-id="' + field.id + '"]');
    await filled.waitFor();
    await j.repainted(field.rect, initial);
    const committed = await j.readDigest(field.rect);
    await page.locator('#undo').click();
    await filled.waitFor({ state: 'hidden' });
    await j.repainted(field.rect, committed);
    assert.equal(await j.readDigest(field.rect), initial, 'undo did not restore original ink');
    await page.locator('#redo').click();
    await filled.waitFor();
    await j.repainted(field.rect, initial);
    assert.equal(await j.readDigest(field.rect), committed, 'redo did not restore committed ink');
    await j.save('redone', [{ key, page: 1, rect: field.rect, text: value }]);
  });
  await j.attempt('Undo and redo a printed edit while keeping the filled name', async () => {
    const filled = await j.readDigest(field.rect);
    const title = j.plan.targets.title, original = await j.readDigest(title);
    const editedTarget = await j.printed('title', '위임장', '확인서');
    const edited = await j.readDigest(title);
    await page.locator('#undo').click();
    await j.repainted(title, edited);
    assert.equal(await j.readDigest(title), original);
    assert.equal(await j.readDigest(field.rect), filled);
    await page.locator('#redo').click();
    await j.repainted(title, original);
    assert.equal(await j.readDigest(title), edited);
    assert.equal(await j.readDigest(field.rect), filled);
    await j.save('redone-combined', [editedTarget, { key: 'mixed-name', page: 1, rect: field.rect, text: value }]);
  });
  // Check the loaded paths too. Follow each action and verify its destination.
  await j.attempt('Review fields → rules → publish → applicant preview', async () => {
    await mode(j, 2);
    await hasAction(j, 'Design with form', '#issuer #applicant');
    const preview = page.locator('#applicant'), publish = page.locator('#publish');
    assert.ok(await publish.isDisabled(), 'publishing requires an accepted applicant field');
    await preview.click();
    await page.locator('#editor').waitFor();
    await preview.click();
    assert.ok(await publish.isDisabled(), 'trying a suggestion implicitly accepted it');

    await page.locator('#field-list').selectOption(field.id);
    await page.locator('#accepted').check();
    await page.locator('#required').check();
    await page.locator('#rule-name').fill('신청인 성명');
    await page.locator('#properties button[type=submit]').click();
    await hasAction(j, 'Reviewed applicant rule', '#publish');
    await publish.click();
    await page.locator('#issued-download').waitFor();
    const [download] = await Promise.all([
      page.waitForEvent('download'), page.locator('#template-download').click(),
    ]);
    const file = path.join(j.directory, 'template.json');
    await download.saveAs(file);
    const template = JSON.parse(await readFile(file, 'utf8'));
    assert.deepEqual(template.fields_ui.map(f => [f.id, f.name, f.role, f.required]),
      [[field.id, '신청인 성명', 'applicant', true]]);
    await preview.click();
    await input.waitFor();
    assert.equal(await page.locator('#field-list').inputValue(), field.id);
    assert.equal(await page.locator('.field-target:enabled').count(), 1);
    await input.fill('미리보기');
    await j.crop('applicant-preview', '#entry-guide');
    await preview.click();
    await page.locator('#issued-download').waitFor();
    await page.locator('#accept').click();
    await preview.click();
    await input.waitFor();
    assert.equal(await page.locator('.field-target:enabled').count(), await page.locator('#field-list option').count());
    await preview.click();
  });
  await j.attempt('Machine review → choose PDF', async () => {
    await mode(j, 4);
    await hasAction(j, 'Review with form', '#machine #review-open');
    const [picker] = await Promise.all([page.waitForEvent('filechooser'), page.locator('#review-open').click()]);
    await picker.setFiles([]);
  });
  await j.attempt('Batch → enter roster', async () => {
    await mode(j, 5);
    await page.locator('#batch-current').click();
    await page.locator('#batch-paste').waitFor();
    await hasAction(j, 'Batch with form', '#batch-read');
  });
}

export const items = [
  ['Hancom title', j => editTitle(j, 1)],
  ['Scan with OCR layer', j => editTitle(j, 2)],
  ['Image-only scan with on-demand OCR', j => editTitle(j, 3)],
  ['Amount and name in plain document', plainDocument],
  ['Applicant fields on native and scanned forms', async j => {
    for (const n of [1, 3]) await j.attempt('Applicant form ' + n, () => applicantForm(j, n));
  }],
  ['Fill, edit and seal in one revision', combined],
  ['Receipt samples and policy-free submission', receipt],
  ['Next steps, undo/redo and KO/EN state', stateAndNavigation],
];
