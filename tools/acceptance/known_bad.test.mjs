// Unit and synthetic-fixture tests for the known-bad acceptance oracle guard.
// Never reads out/, corpus/raw, or any gitignored path.
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import {
  buildVerifyTarget,
  classifyAllRowTransition,
  classifyVerdict,
  deduplicateBySha256,
  evaluateAllRows,
  evaluateGuard,
  formatAllRowsSummary,
  formatSummary,
  gradeCandidate,
  isKnownBadCandidate,
  isScanRow,
  parseAllowList,
  parseCliArgs,
  parseJsonl,
} from './known_bad.mjs';

const knownBadCli = fileURLToPath(new URL('./known_bad.mjs', import.meta.url));
const sha = text => createHash('sha256').update(text).digest('hex');

test('isKnownBadCandidate selects only failed scan rows with download and pdf block', () => {
  const base = {
    status: 'FAIL',
    route: 'scan_image_only',
    download: '1-web-single.pdf',
    pdf: { errors: ['fidelity: ink height'] },
  };
  assert.equal(isKnownBadCandidate(base), true);
  assert.equal(isKnownBadCandidate({ ...base, route: 'scan_with_text_layer' }), true);
  assert.equal(isKnownBadCandidate({ ...base, status: 'PASS' }), false);
  assert.equal(isKnownBadCandidate({ ...base, status: 'EXPLAINED' }), false);
  assert.equal(isKnownBadCandidate({ ...base, route: 'native_text' }), false);
  assert.equal(isKnownBadCandidate({ ...base, download: undefined }), false);
  assert.equal(isKnownBadCandidate({ ...base, pdf: null }), false);
});

test('buildVerifyTarget rebuilds word, regional OCR, scanEdit and editorRect fields', () => {
  const doc = 'synthetic/doc-a.pdf';
  const plans = {
    [doc]: {
      actions: [
        {
          action: 'single',
          page: 1,
          route: 'scan_image_only',
          source: 'regional OCR in UI',
          old: 'OLD',
          value: 'PLANVAL',
          rect: [10, 20, 50, 32],
          allowed: [10, 20, 50, 32],
          at: [30, 26],
        },
        {
          action: 'long',
          page: 2,
          route: 'scan_with_text_layer',
          source: 'PDF words',
          old: 'WORD',
          value: 'XORDWORD',
          rect: [10, 20, 50, 32],
          allowed: [10, 20, 50, 32],
          at: [30, 26],
        },
      ],
    },
  };

  const regionalRow = {
    document: doc,
    edition: 'web',
    action: 'single',
    page: 1,
    value: 'ROWVAL',
    prefill: 'OCRPREFILL',
    scanEdit: { page: 1, rect: [11, 21, 49, 31], value: 'EDITVAL' },
    editorRect: [9, 19, 51, 33],
    pdf: { errors: ['fidelity: ink height'] },
  };
  const rebuiltRegional = buildVerifyTarget(regionalRow, plans);
  assert.equal(rebuiltRegional.old, 'OCRPREFILL');
  assert.equal(rebuiltRegional.value, 'EDITVAL');
  assert.deepEqual(rebuiltRegional.scan_edit, regionalRow.scanEdit);
  assert.deepEqual(rebuiltRegional.allowed, [9, 19, 51, 33]);
  // Plan object must not be mutated.
  assert.equal(plans[doc].actions[0].old, 'OLD');
  assert.equal(plans[doc].actions[0].value, 'PLANVAL');

  const nonRegionalRow = {
    document: doc,
    edition: 'desktop',
    action: 'long',
    page: 2,
    value: 'OVERRIDE',
    prefill: 'IGNORED_PREFILL',
    pdf: { errors: ['fidelity: baseline'] },
  };
  const rebuiltLong = buildVerifyTarget(nonRegionalRow, plans);
  assert.equal(rebuiltLong.old, 'WORD');
  assert.equal(rebuiltLong.value, 'OVERRIDE');
  assert.equal(rebuiltLong.scan_edit, undefined);
});

test('buildVerifyTarget uses generalized --sources blank style when at matches, otherwise freezes', () => {
  const doc = 'synthetic/any-arbitrary-document.pdf';
  const correctedStyle = { primary: null, cover: true, peers: [] };
  const stalePlanStyle = { primary: { rect: [1, 2, 3, 4], text: 'L' }, cover: false, peers: [] };
  const sources = {
    plans: {
      [doc]: {
        actions: [
          { action: 'blank', page: 2, at: [56.5, 85.2], source_style: correctedStyle },
        ],
      },
    },
  };

  // Case 1: --sources matches `at` -> overrides stale plan.source_style without calling freeze.
  let freezeCalls = 0;
  const matched = buildVerifyTarget(
    { document: doc, edition: 'web', action: 'blank', page: 2, editorRect: [55, 74, 124, 96], pdf: { errors: ['err'] } },
    { [doc]: { actions: [{ action: 'blank', page: 2, at: [56.5, 85.2], source_style: stalePlanStyle }] } },
    { sources, srcPath: '/abs/doc.pdf', freeze: () => { freezeCalls++; return {}; } },
  );
  assert.deepEqual(matched.source_style, correctedStyle);
  assert.deepEqual(matched.allowed, [55, 74, 124, 96]);
  assert.equal(freezeCalls, 0);

  // Case 2: --sources has a different `at` and plan has no source_style -> calls freeze with historical pdf.
  const freezeArgs = [];
  const frozenStyle = { primary: { rect: [10, 10, 40, 20], text: 'REF' }, cover: false, peers: [] };
  const historicalPdf = { blank_reference: { rect: [10, 10, 40, 20], text: 'REF' }, errors: ['fidelity: stroke width'] };
  const unfrozen = buildVerifyTarget(
    { document: doc, edition: 'desktop', action: 'blank', page: 2, editorRect: [100, 100, 170, 122], pdf: historicalPdf },
    { [doc]: { actions: [{ action: 'blank', page: 2, at: [101, 111], rect: [100, 100, 170, 122] }] } },
    {
      sources,
      srcPath: '/abs/doc.pdf',
      freeze: (req, ed) => {
        freezeArgs.push({ req, ed });
        return frozenStyle;
      },
    },
  );
  assert.deepEqual(unfrozen.source_style, frozenStyle);
  assert.equal(freezeArgs.length, 1);
  assert.equal(freezeArgs[0].ed, 'desktop');
  assert.equal(freezeArgs[0].req.src, '/abs/doc.pdf');
  assert.deepEqual(freezeArgs[0].req.historical, historicalPdf);

  // Case 3: No --sources, plan already has source_style -> keeps plan.source_style without calling freeze.
  const kept = buildVerifyTarget(
    { document: doc, edition: 'web', action: 'blank', page: 2, pdf: { errors: ['err'] } },
    { [doc]: { actions: [{ action: 'blank', page: 2, at: [101, 111], source_style: stalePlanStyle }] } },
    { sources: null, freeze: () => { throw new Error('freeze should not run'); } },
  );
  assert.deepEqual(kept.source_style, stalePlanStyle);

  // Case 4: Missing plan action throws clearly.
  assert.throws(
    () => buildVerifyTarget({ document: doc, action: 'blank', page: 9 }, { [doc]: { actions: [] } }),
    /Missing plan action/,
  );
});

test('deduplicateBySha256 keeps first occurrence in order and counts duplicates', () => {
  const a = sha('pdf-a');
  const b = sha('pdf-b');
  const c = sha('pdf-c');
  const { unique, duplicates } = deduplicateBySha256([
    { id: 1, sha256: a },
    { id: 2, sha256: b },
    { id: 3, sha256: a },
    { id: 4, sha256: c },
    { id: 5, sha256: b },
  ]);
  assert.deepEqual(unique.map(x => x.id), [1, 2, 4]);
  assert.equal(duplicates, 2);
});

test('parseAllowList validates required fields and evaluateGuard enforces exit logic', () => {
  const h1 = sha('pass-1');
  const h2 = sha('pass-2');
  const h3 = sha('still-bad');
  const h4 = sha('errored');

  const allow = parseAllowList([
    { sha256: h1.toUpperCase(), reason: 'Crop shows crisp match', evidence: 'evidence/h1-after.png' },
  ]);
  assert.equal(allow.size, 1);
  assert.equal(allow.get(h1).evidence, 'evidence/h1-after.png');

  // Supports wrapped { allowed: [...] } and evidence_path alias.
  const wrapped = parseAllowList({
    allowed: [{ sha256: h2, reason: 'Verified manually', evidence_path: 'crops/h2.png' }],
  });
  assert.equal(wrapped.get(h2).evidence, 'crops/h2.png');

  // Rejects entries missing reason, evidence, sha256, or containing duplicates.
  assert.throws(() => parseAllowList([{ sha256: h1, evidence: 'x.png' }]), /missing a non-empty "reason"/);
  assert.throws(() => parseAllowList([{ sha256: h1, reason: 'ok' }]), /missing a non-empty evidence path/);
  assert.throws(() => parseAllowList([{ reason: 'ok', evidence: 'x.png' }]), /missing a non-empty "sha256"/);
  assert.throws(
    () => parseAllowList([
      { sha256: h1, reason: 'a', evidence: '1.png' },
      { sha256: h1, reason: 'b', evidence: '2.png' },
    ]),
    /Duplicate sha256/,
  );

  // Only STILL_FAILS -> exit 0.
  assert.equal(evaluateGuard([{ sha256: h3, verdict: 'STILL_FAILS' }], new Map()).exitCode, 0);

  // NOW_PASSES covered by allow list -> exit 0.
  const allowedEval = evaluateGuard(
    [
      { sha256: h3, verdict: 'STILL_FAILS' },
      { sha256: h1, verdict: 'NOW_PASSES' },
    ],
    allow,
  );
  assert.equal(allowedEval.exitCode, 0);
  assert.equal(allowedEval.counts.allowedNowPasses, 1);
  assert.equal(allowedEval.counts.unallowedNowPasses, 0);

  // NOW_PASSES missing from allow list -> exit 1.
  const unallowedEval = evaluateGuard(
    [
      { sha256: h1, verdict: 'NOW_PASSES' },
      { sha256: h2, verdict: 'NOW_PASSES' },
    ],
    allow,
  );
  assert.equal(unallowedEval.exitCode, 1);
  assert.equal(unallowedEval.counts.allowedNowPasses, 1);
  assert.equal(unallowedEval.counts.unallowedNowPasses, 1);

  // ERROR row -> exit 1 even with zero NOW_PASSES.
  const errEval = evaluateGuard(
    [
      { sha256: h3, verdict: 'STILL_FAILS' },
      { sha256: h4, verdict: 'ERROR', error: 'probe failed' },
    ],
    allow,
  );
  assert.equal(errEval.exitCode, 1);
  assert.equal(errEval.counts.errors, 1);
});

test('formatSummary renders counts, escaped NOW_PASSES table, empty state, and ERROR section', () => {
  const hAllowed = sha('allowed-pass');
  const hUnallowed = sha('unallowed-pass');
  const hErr = sha('err-row');
  const allowMap = parseAllowList([
    { sha256: hAllowed, reason: 'Clean crop | verified', evidence: 'crops/allowed.png' },
  ]);
  const rows = [
    { report: 'r1', index: 1, document: 'd1.pdf', edition: 'web', action: 'single', sha256: sha('s1'), verdict: 'STILL_FAILS', previous_errors: ['a'], current_errors: ['a'] },
    { report: 'r1', index: 2, document: 'd2.pdf', edition: 'desktop', action: 'blank', sha256: hAllowed, verdict: 'NOW_PASSES', previous_errors: ['err | 1'], current_errors: [] },
    { report: 'r2', index: 7, document: 'd3.pdf', edition: 'web', action: 'long', sha256: hUnallowed, verdict: 'NOW_PASSES', previous_errors: ['fidelity: ink height', 'fidelity: baseline'], current_errors: [] },
    { report: 'r2', index: 9, document: 'd4.pdf', edition: 'web', action: 'single', sha256: hErr, verdict: 'ERROR', previous_errors: ['x'], current_errors: [], error: 'boom | trace' },
  ];
  const evaluation = evaluateGuard(rows, allowMap);
  const md = formatSummary(evaluation, { oracle: '/worktree/under-test', allowMap, duplicates: 3, resumed: 1 });

  assert.match(md, /- Oracle: `\/worktree\/under-test`/);
  assert.match(md, /- Guard result: \*\*FAIL\*\*/);
  assert.match(md, /- Graded outputs: 4 \(3 duplicate PDFs skipped\) \(1 resumed from jsonl\)/);
  assert.match(md, /- STILL_FAILS: 1/);
  assert.match(md, /- NOW_PASSES: 2 \(allowed: 1, unallowed: 1\)/);
  assert.match(md, /- ERROR: 1/);
  assert.match(md, /\| r1 \| 2 \| d2\.pdf \| desktop \| blank \| `[0-9a-f]{64}` \| yes \| err \\\| 1 \| Clean crop \\\| verified \(crops\/allowed\.png\) \|/);
  assert.match(md, /\| r2 \| 7 \| d3\.pdf \| web \| long \| `[0-9a-f]{64}` \| no \| fidelity: ink height; fidelity: baseline \| — \|/);
  assert.match(md, /## ERROR/);
  assert.match(md, /boom \\\| trace/);

  const cleanEval = evaluateGuard([rows[0]], allowMap);
  const cleanMd = formatSummary(cleanEval, { oracle: '/worktree/clean', allowMap });
  assert.match(cleanMd, /- Guard result: \*\*PASS\*\*/);
  assert.match(cleanMd, /_None\._/);
  assert.doesNotMatch(cleanMd, /## ERROR/);
});

test('gradeCandidate, classifyVerdict, parseJsonl and parseCliArgs handle normal and edge cases', () => {
  assert.equal(classifyVerdict({ currentErrors: [] }), 'NOW_PASSES');
  assert.equal(classifyVerdict({ currentErrors: ['x'] }), 'STILL_FAILS');
  assert.equal(classifyVerdict({ error: 'boom' }), 'ERROR');
  assert.equal(classifyVerdict({ currentErrors: null }), 'ERROR');

  const baseJob = {
    report: 'run-1',
    index: 3,
    document: 'synthetic/a.pdf',
    edition: 'web',
    action: 'single',
    page: 1,
    sha256: sha('doc'),
    srcPath: '/tmp/src.pdf',
    destPath: '/tmp/dest.pdf',
    row: { document: 'synthetic/a.pdf', edition: 'web', action: 'single', page: 1, pdf: { errors: ['old err'] } },
    plan: { action: 'single', page: 1, old: 'A', value: 'B', rect: [0, 0, 10, 10], allowed: [0, 0, 10, 10], at: [5, 5] },
  };
  const stillBad = gradeCandidate(baseJob, { pdfProbe: () => ({ errors: ['still bad'] }) });
  assert.equal(stillBad.verdict, 'STILL_FAILS');
  assert.deepEqual(stillBad.previous_errors, ['old err']);
  assert.deepEqual(stillBad.current_errors, ['still bad']);

  const nowPass = gradeCandidate(baseJob, { pdfProbe: () => ({ errors: [] }) });
  assert.equal(nowPass.verdict, 'NOW_PASSES');

  const errored = gradeCandidate(baseJob, { pdfProbe: () => { throw new Error('python exploded'); } });
  assert.equal(errored.verdict, 'ERROR');
  assert.match(errored.error, /python exploded/);

  assert.deepEqual(parseJsonl('{"a":1}\n\n{"b":2}\n'), [{ a: 1 }, { b: 2 }]);
  assert.throws(() => parseJsonl('{"a":1}\nnot-json\n'), /Invalid JSONL at line 2/);

  const parsed = parseCliArgs(['--oracle', 'wt', '--jobs', '4', '--limit', '10', '--reports', 'a/*.json'], { cwd: '/repo', defaultRoot: '/repo' });
  assert.equal(parsed.oracleDir, '/repo/wt');
  assert.equal(parsed.jobs, 4);
  assert.equal(parsed.limit, 10);
  assert.throws(() => parseCliArgs(['--jobs', '0']), /--jobs must be a positive integer/);
  assert.throws(() => parseCliArgs(['--limit=-1']), /--limit must be a positive integer/);
  assert.throws(() => parseCliArgs(['--limit', '0']), /--limit must be a positive integer/);
  assert.throws(() => parseCliArgs(['stray-positional.json']), /Unexpected positional arguments/);
});

test('CLI dynamically imports --oracle, deduplicates, applies --sources, checks --allow, and resumes with --jobs 2', async t => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'known-bad-test-'));
  t.after(() => fs.rm(dir, { recursive: true, force: true }));

  const fakeOracle = path.join(dir, 'fake-oracle');
  const probeLog = path.join(dir, 'probe-calls.jsonl');
  await fs.mkdir(path.join(fakeOracle, 'tools/acceptance'), { recursive: true });
  await fs.writeFile(
    path.join(fakeOracle, 'tools/acceptance/live_sweep.mjs'),
    `
import fs from 'node:fs';
export function pdfProbe(op, request, edition) {
  fs.appendFileSync(${JSON.stringify(probeLog)}, JSON.stringify({ op, edition, dest: request.dest, source_style: request.target?.source_style }) + '\\n');
  if (op === 'freeze') {
    return { primary: { rect: [1, 1, 10, 10], text: 'FROZEN' }, cover: false, peers: [] };
  }
  if (op === 'verify') {
    const content = fs.readFileSync(request.dest, 'utf8');
    if (content.includes('NOW_GOOD')) return { errors: [] };
    if (request.target?.source_style?.cover === true) return { errors: ['still fails on cover check'] };
    return { errors: ['fidelity: ink height'] };
  }
  throw new Error('unexpected op ' + op);
}
`,
    'utf8',
  );

  // Synthetic source PDFs and two archived reports with a duplicate download PDF across reports.
  const srcDocA = path.join(dir, 'src-a.pdf');
  const srcDocB = path.join(dir, 'src-b.pdf');
  await fs.writeFile(srcDocA, '%PDF-1.4 synthetic A');
  await fs.writeFile(srcDocB, '%PDF-1.4 synthetic B');

  const r1Dir = path.join(dir, 'reports/2026-12-01');
  const r2Dir = path.join(dir, 'reports/2026-12-02');
  await fs.mkdir(r1Dir, { recursive: true });
  await fs.mkdir(r2Dir, { recursive: true });

  const nowGoodBytes = '%PDF-1.4 NOW_GOOD output';
  const dupBadBytes = '%PDF-1.4 DUP_BAD output';
  const blankCoverBytes = '%PDF-1.4 BLANK_COVER output';
  const blankFreezeBytes = '%PDF-1.4 BLANK_FREEZE output';

  await fs.writeFile(path.join(r2Dir, '1-web-single.pdf'), nowGoodBytes);
  await fs.writeFile(path.join(r2Dir, '2-web-blank.pdf'), blankCoverBytes);
  await fs.writeFile(path.join(r2Dir, '3-desktop-single.pdf'), dupBadBytes);
  await fs.writeFile(path.join(r1Dir, '1-desktop-single.pdf'), dupBadBytes); // duplicate sha256!
  await fs.writeFile(path.join(r1Dir, '2-web-blank.pdf'), blankFreezeBytes);

  const report2 = {
    plans: {
      [srcDocA]: {
        actions: [
          { action: 'single', page: 1, route: 'scan_image_only', source: 'offline OCR', old: 'OLD', value: 'NEW', rect: [0, 0, 20, 10], allowed: [0, 0, 20, 10], at: [10, 5] },
          { action: 'blank', page: 2, route: 'scan_image_only', source: 'blank paper', old: '', value: 'Test 42', rect: [50, 50, 120, 72], allowed: [50, 50, 120, 72], at: [51, 61], source_style: { primary: null, cover: false, peers: [] } },
        ],
      },
    },
    results: [
      { edition: 'web', document: srcDocA, page: 1, route: 'scan_image_only', action: 'single', status: 'FAIL', download: '1-web-single.pdf', pdf: { errors: ['fidelity: ink height'] } },
      { edition: 'web', document: srcDocA, page: 2, route: 'scan_image_only', action: 'blank', status: 'FAIL', download: '2-web-blank.pdf', editorRect: [50, 50, 120, 72], pdf: { errors: ['no source type reference for blank insertion'] } },
      { edition: 'desktop', document: srcDocA, page: 1, route: 'scan_image_only', action: 'single', status: 'FAIL', download: '3-desktop-single.pdf', pdf: { errors: ['fidelity: stroke width'] } },
      // Non-scan and PASS rows must be ignored.
      { edition: 'web', document: srcDocA, page: 1, route: 'native_text', action: 'single', status: 'FAIL', download: '1-web-single.pdf', pdf: { errors: ['err'] } },
      { edition: 'web', document: srcDocA, page: 1, route: 'scan_image_only', action: 'single', status: 'PASS', download: '1-web-single.pdf', pdf: { errors: [] } },
    ],
  };
  const report1 = {
    plans: {
      [srcDocA]: report2.plans[srcDocA],
      [srcDocB]: {
        actions: [
          { action: 'blank', page: 1, route: 'scan_image_only', source: 'blank paper', old: '', value: 'Test 42', rect: [10, 10, 80, 32], allowed: [10, 10, 80, 32], at: [11, 21] },
        ],
      },
    },
    results: [
      { edition: 'desktop', document: srcDocA, page: 1, route: 'scan_image_only', action: 'single', status: 'FAIL', download: '1-desktop-single.pdf', pdf: { errors: ['fidelity: stroke width'] } },
      { edition: 'web', document: srcDocB, page: 1, route: 'scan_image_only', action: 'blank', status: 'FAIL', download: '2-web-blank.pdf', editorRect: [10, 10, 80, 32], pdf: { errors: ['fidelity: baseline'] } },
    ],
  };
  await fs.writeFile(path.join(r2Dir, 'report.json'), JSON.stringify(report2));
  await fs.writeFile(path.join(r1Dir, 'report.json'), JSON.stringify(report1));

  const sourcesPath = path.join(dir, 'sources.json');
  await fs.writeFile(
    sourcesPath,
    JSON.stringify({
      plans: {
        [srcDocA]: {
          actions: [{ action: 'blank', page: 2, at: [51, 61], source_style: { primary: null, cover: true, peers: [] } }],
        },
      },
    }),
  );

  const outDir = path.join(dir, 'out');
  const firstRun = spawnSync(
    process.execPath,
    [
      knownBadCli,
      '--oracle', fakeOracle,
      '--reports', path.join(dir, 'reports/*/report.json'),
      '--sources', sourcesPath,
      '--jobs', '2',
      '--output', outDir,
    ],
    { encoding: 'utf8' },
  );
  assert.equal(firstRun.status, 1, firstRun.stderr || firstRun.stdout);

  const rows = parseJsonl(await fs.readFile(path.join(outDir, 'known_bad.jsonl'), 'utf8'));
  assert.equal(rows.length, 4, '4 unique outputs (1 duplicate skipped)');
  const bySha = new Map(rows.map(r => [r.sha256, r]));
  assert.equal(bySha.get(sha(nowGoodBytes)).verdict, 'NOW_PASSES');
  assert.equal(bySha.get(sha(blankCoverBytes)).verdict, 'STILL_FAILS');
  assert.deepEqual(bySha.get(sha(blankCoverBytes)).current_errors, ['still fails on cover check']);
  assert.equal(bySha.get(sha(dupBadBytes)).report, '2026-12-02', 'newest report wins dedup');
  assert.equal(bySha.get(sha(blankFreezeBytes)).verdict, 'STILL_FAILS');

  const callsAfterFirst = parseJsonl(await fs.readFile(probeLog, 'utf8'));
  // 4 verify calls + 1 freeze call (only for blankFreezeBytes, NOT blankCoverBytes which matched --sources).
  assert.equal(callsAfterFirst.filter(c => c.op === 'verify').length, 4);
  assert.equal(callsAfterFirst.filter(c => c.op === 'freeze').length, 1);

  const summary1 = await fs.readFile(path.join(outDir, 'summary.md'), 'utf8');
  assert.match(summary1, /Guard result: \*\*FAIL\*\*/);
  assert.match(summary1, /NOW_PASSES: 1 \(allowed: 0, unallowed: 1\)/);
  assert.match(summary1, new RegExp(sha(nowGoodBytes)));

  // Second run: same --output with --allow covering NOW_PASSES -> resumes (0 new probe calls) and exits 0.
  const allowPath = path.join(dir, 'allow.json');
  await fs.writeFile(
    allowPath,
    JSON.stringify([
      { sha256: sha(nowGoodBytes), reason: 'Reviewed crop confirms exact glyph match', evidence: 'crops/now-good.png' },
    ]),
  );
  const secondRun = spawnSync(
    process.execPath,
    [
      knownBadCli,
      '--oracle', fakeOracle,
      '--reports', path.join(dir, 'reports/*/report.json'),
      '--sources', sourcesPath,
      '--allow', allowPath,
      '--jobs', '2',
      '--output', outDir,
    ],
    { encoding: 'utf8' },
  );
  assert.equal(secondRun.status, 0, secondRun.stderr || secondRun.stdout);
  const callsAfterResume = parseJsonl(await fs.readFile(probeLog, 'utf8'));
  assert.equal(callsAfterResume.length, callsAfterFirst.length, 'resumed run must not re-grade existing sha256 rows');
  const summary2 = await fs.readFile(path.join(outDir, 'summary.md'), 'utf8');
  assert.match(summary2, /Guard result: \*\*PASS\*\*/);
  assert.match(summary2, /NOW_PASSES: 1 \(allowed: 1, unallowed: 0\)/);
  assert.match(summary2, /4 resumed from jsonl/);
});

test('all-rows helpers classify transitions, aggregate per route/edition, format summary, and validate CLI flags', () => {
  assert.equal(isScanRow({ route: 'scan_image_only' }), true);
  assert.equal(isScanRow({ route: 'scan_with_text_layer' }), true);
  assert.equal(isScanRow({ route: 'native_text' }), false);
  assert.equal(isScanRow(null), false);

  assert.deepEqual(classifyAllRowTransition({ oldStatus: 'PASS', currentErrors: [] }), { newStatus: 'PASS', transition: 'PASS->PASS' });
  assert.deepEqual(classifyAllRowTransition({ oldStatus: 'PASS', currentErrors: ['err'] }), { newStatus: 'FAIL', transition: 'PASS->FAIL' });
  assert.deepEqual(classifyAllRowTransition({ oldStatus: 'FAIL', currentErrors: ['err'] }), { newStatus: 'FAIL', transition: 'FAIL->FAIL' });
  assert.deepEqual(classifyAllRowTransition({ oldStatus: 'FAIL', currentErrors: [] }), { newStatus: 'PASS', transition: 'FAIL->PASS' });
  assert.deepEqual(
    classifyAllRowTransition({ oldStatus: 'FAIL', currentErrors: ['prefill timeout'], hasDownload: false }),
    { newStatus: 'FAIL', transition: 'FAIL->FAIL (no download)' },
  );
  assert.deepEqual(
    classifyAllRowTransition({ oldStatus: 'PASS', currentErrors: [], hasDownload: false }),
    { newStatus: 'ERROR', transition: 'ERROR' },
  );
  assert.deepEqual(
    classifyAllRowTransition({ oldStatus: 'PASS', error: 'boom' }),
    { newStatus: 'ERROR', transition: 'ERROR' },
  );

  const rows = [
    { index: 1, edition: 'web', route: 'scan_image_only', document: 'a.pdf', page: 1, action: 'single', old_status: 'PASS', new_status: 'PASS', transition: 'PASS->PASS', has_download: true, crops: ['1-before.png'], current_errors: [], previous_errors: [] },
    { index: 2, edition: 'web', route: 'scan_image_only', document: 'a.pdf', page: 2, action: 'long', old_status: 'PASS', new_status: 'FAIL', transition: 'PASS->FAIL', has_download: true, crops: ['2-before.png', '2-after.png'], current_errors: ['moved ink | altered'], previous_errors: [] },
    { index: 3, edition: 'desktop', route: 'scan_with_text_layer', document: 'b.pdf', page: 1, action: 'single', old_status: 'FAIL', new_status: 'FAIL', transition: 'FAIL->FAIL (no download)', has_download: false, crops: [], current_errors: ['prefill'], previous_errors: ['prefill'] },
    { index: 4, edition: 'desktop', route: 'scan_with_text_layer', document: 'b.pdf', page: 2, action: 'long', old_status: 'FAIL', new_status: 'PASS', transition: 'FAIL->PASS', has_download: true, crops: ['4-after.png'], current_errors: [], previous_errors: ['old layout diff'] },
  ];
  const evaluation = evaluateAllRows(rows);
  assert.equal(evaluation.exitCode, 0);
  assert.equal(evaluation.total, 4);
  assert.equal(evaluation.oldTotals.PASS, 2);
  assert.equal(evaluation.oldTotals.FAIL, 2);
  assert.equal(evaluation.newTotals.PASS, 2);
  assert.equal(evaluation.newTotals.FAIL, 2);
  assert.equal(evaluation.flippedToFail.length, 1);
  assert.equal(evaluation.flippedToPass.length, 1);
  assert.equal(evaluation.noDownload.length, 1);
  assert.equal(Object.keys(evaluation.byRoute).length, 2);

  const md = formatAllRowsSummary(evaluation, { oracle: '/wt/oracle', reportPath: '/r/report.json', resumed: 1 });
  assert.match(md, /# All-rows scan regrade/);
  assert.match(md, /Old verdicts: PASS 2 · FAIL 2/);
  assert.match(md, /New verdicts: PASS 2 · FAIL 2 · ERROR 0/);
  assert.match(md, /Flipped PASS -> FAIL: 1/);
  assert.match(md, /Flipped FAIL -> PASS: 1/);
  assert.match(md, /\| 2 \| web \| a\.pdf \| 2 \| scan_image_only \| long \| 2-before\.png, 2-after\.png \| moved ink \\\| altered \|/);
  assert.match(md, /## Flipped FAIL -> PASS/);
  assert.match(md, /old layout diff/);

  // CLI argument validation for --all-rows / --report.
  assert.throws(() => parseCliArgs(['--all-rows']), /--all-rows requires --report/);
  assert.throws(() => parseCliArgs(['--report', 'some-dir']), /--report is only valid with --all-rows/);
  const parsed = parseCliArgs(['--all-rows', '--report', 'sweep-dir', '--jobs', '2'], { cwd: '/repo', defaultRoot: '/repo' });
  assert.equal(parsed.allRows, true);
  assert.equal(parsed.reportArg, '/repo/sweep-dir');
});

test('CLI --all-rows --report regrades all scan rows (PASS and FAIL), preserves no-download FAILs, and resumes', async t => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'all-rows-test-'));
  t.after(() => fs.rm(dir, { recursive: true, force: true }));

  const fakeOracle = path.join(dir, 'fake-oracle');
  const probeLog = path.join(dir, 'probe-calls.jsonl');
  await fs.mkdir(path.join(fakeOracle, 'tools/acceptance'), { recursive: true });
  await fs.writeFile(
    path.join(fakeOracle, 'tools/acceptance/live_sweep.mjs'),
    `
import fs from 'node:fs';
export function pdfProbe(op, request, edition) {
  fs.appendFileSync(${JSON.stringify(probeLog)}, JSON.stringify({ op, edition, dest: request.dest }) + '\\n');
  if (op === 'verify') {
    const body = fs.readFileSync(request.dest, 'utf8');
    if (body.includes('SHOULD_FAIL')) return { errors: ['exterior component invariant failed'] };
    return { errors: [] };
  }
  throw new Error('unexpected op ' + op);
}
`,
    'utf8',
  );

  const srcDoc = path.join(dir, 'scan-doc.pdf');
  await fs.writeFile(srcDoc, '%PDF-1.4 synthetic source');

  const sweepDir = path.join(dir, 'sweep');
  await fs.mkdir(sweepDir, { recursive: true });
  await fs.writeFile(path.join(sweepDir, '1-web-single.pdf'), '%PDF-1.4 GOOD');
  await fs.writeFile(path.join(sweepDir, '2-web-long.pdf'), '%PDF-1.4 SHOULD_FAIL');
  await fs.writeFile(path.join(sweepDir, '3-desktop-single.pdf'), '%PDF-1.4 SHOULD_FAIL');

  const report = {
    plans: {
      [srcDoc]: {
        actions: [
          { action: 'single', page: 1, route: 'scan_image_only', source: 'offline OCR', old: 'A', value: 'B', rect: [0, 0, 10, 10], allowed: [0, 0, 10, 10], at: [5, 5] },
          { action: 'long', page: 2, route: 'scan_image_only', source: 'offline OCR', old: 'A', value: 'BA', rect: [0, 0, 10, 10], allowed: [0, 0, 10, 10], at: [5, 5] },
        ],
      },
    },
    results: [
      { edition: 'web', document: srcDoc, page: 1, route: 'scan_image_only', action: 'single', status: 'PASS', download: '1-web-single.pdf', crops: ['1-before.png', '1-after.png'], pdf: { errors: [] } },
      { edition: 'web', document: srcDoc, page: 2, route: 'scan_image_only', action: 'long', status: 'PASS', download: '2-web-long.pdf', crops: ['2-before.png', '2-after.png'], pdf: { errors: [] } },
      { edition: 'desktop', document: srcDoc, page: 1, route: 'scan_image_only', action: 'single', status: 'FAIL', download: '3-desktop-single.pdf', crops: ['3-before.png', '3-after.png'], pdf: { errors: ['old fail'] } },
      // Scan FAIL row without download must be kept without crashing.
      { edition: 'desktop', document: srcDoc, page: 2, route: 'scan_with_text_layer', action: 'long', status: 'FAIL', reason: 'prefill mismatch' },
      // Native row must be excluded from scan regrade.
      { edition: 'web', document: srcDoc, page: 1, route: 'native_text', action: 'single', status: 'PASS', download: '1-web-single.pdf', pdf: { errors: [] } },
    ],
  };
  await fs.writeFile(path.join(sweepDir, 'report.json'), JSON.stringify(report));

  const outDir = path.join(dir, 'out');
  const run1 = spawnSync(
    process.execPath,
    [knownBadCli, '--all-rows', '--report', sweepDir, '--oracle', fakeOracle, '--jobs', '2', '--output', outDir],
    { encoding: 'utf8' },
  );
  assert.equal(run1.status, 0, run1.stderr || run1.stdout);

  const records = parseJsonl(await fs.readFile(path.join(outDir, 'all_rows.jsonl'), 'utf8'));
  assert.equal(records.length, 4, 'all 4 scan rows graded (native row excluded)');
  const byIdx = new Map(records.map(r => [r.index, r]));
  assert.equal(byIdx.get(1).transition, 'PASS->PASS');
  assert.equal(byIdx.get(2).transition, 'PASS->FAIL');
  assert.equal(byIdx.get(3).transition, 'FAIL->FAIL');
  assert.equal(byIdx.get(4).transition, 'FAIL->FAIL (no download)');
  assert.deepEqual(byIdx.get(2).crops, [path.join(sweepDir, '2-before.png'), path.join(sweepDir, '2-after.png')]);

  const summary = await fs.readFile(path.join(outDir, 'summary.md'), 'utf8');
  assert.match(summary, /Flipped PASS -> FAIL: 1/);
  assert.match(summary, /exterior component invariant failed/);

  const calls1 = parseJsonl(await fs.readFile(probeLog, 'utf8')).length;
  assert.equal(calls1, 3, '3 downloadable scan rows verified');

  // Resume on same --output -> 0 additional probe calls.
  const run2 = spawnSync(
    process.execPath,
    [knownBadCli, '--all-rows', '--report', sweepDir, '--oracle', fakeOracle, '--jobs', '2', '--output', outDir],
    { encoding: 'utf8' },
  );
  assert.equal(run2.status, 0, run2.stderr || run2.stdout);
  const calls2 = parseJsonl(await fs.readFile(probeLog, 'utf8')).length;
  assert.equal(calls2, calls1, 'resumed --all-rows run must not re-grade completed rows');
});
