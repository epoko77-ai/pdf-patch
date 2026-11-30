import assert from 'node:assert/strict';

async function trial(j, number, label) {
  await j.open(number);
  const { at: [x, y], text } = j.plan.edit;
  const offers = await j.offers();
  assert.ok(!offers.some(({ page, rect: [l, t, r, b] }) =>
    page === 1 && l <= x && x <= r && t <= y && y <= b), 'click lies in an offered field');
  const hash = await j.readDigest(j.plan.targets.blank);
  await j.clickPaper([x, y, x, y]);

  const input = j.page.locator('.page[data-p="1"] :is(input, textarea):focus');
  await input.waitFor({ timeout: j.timeout });
  assert.ok(await input.isEditable(), 'click must open an editable text box');
  assert.equal(await input.inputValue(), '', 'paper click must start with an empty draft');
  await j.page.keyboard.insertText(text);
  assert.equal(await input.inputValue(), text);
  // Measure the actual typed box in PDF points before Enter dismisses it.
  const rect = await input.evaluate((el, [w, h]) => {
    const paper = el.closest('.page').getBoundingClientRect(), box = el.getBoundingClientRect();
    return [Math.max(0, (box.left - paper.left) * w / paper.width),
      Math.max(0, (box.top - paper.top) * h / paper.height),
      Math.min(w, (box.right - paper.left) * w / paper.width),
      Math.min(h, (box.bottom - paper.top) * h / paper.height)];
  }, j.plan.sizes[0]);
  j.result.observations.push({ fixture: number, click_pt: [x, y], editor_rect_pt: rect, text });
  await j.page.keyboard.press('Enter');
  await j.repainted(j.plan.targets.blank, hash);
  await j.save(label, [{ checklist: 15, fixture: number, key: label, page: 1, rect }]);
}

export async function blankTyping(j) {
  for (const [number, label] of [[3, 'blank-scan'], [4, 'blank-vector']]) {
    await j.attempt('Click blank paper, type and check ' + label, () => trial(j, number, label));
  }
}
