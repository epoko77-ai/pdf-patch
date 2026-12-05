#!/usr/bin/env node
// Reusable "known-bad outputs must still fail" guard for the acceptance oracle.
// Re-grades archived failed scan outputs using the target worktree's live_sweep.mjs pdfProbe.
import { fork } from 'node:child_process';
import { createHash } from 'node:crypto';
import { appendFileSync, existsSync, realpathSync } from 'node:fs';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';

const here = path.dirname(fileURLToPath(import.meta.url));
export const defaultOracleRoot = path.resolve(here, '../..');
const defaultReportsGlob = 'out/live-sweep/*/report.json';
const posix = process.platform !== 'win32';

export const helpText = `node tools/acceptance/known_bad.mjs [--oracle WORKTREE] [--reports 'out/live-sweep/*/report.json'] [--sources FILE] [--jobs N] [--output DIR] [--allow allow.json] [--limit N]
node tools/acceptance/known_bad.mjs --all-rows --report DIR [--oracle WORKTREE] [--sources FILE] [--jobs N] [--output DIR]

Re-grades historical FAIL scan outputs from archived live-sweep reports against an acceptance oracle,
or with --all-rows --report DIR re-grades EVERY scan row (PASS and FAIL) of one report.
In known-bad mode, exits 0 only if no output errored and every NOW_PASSES output is listed in --allow.
In --all-rows mode, exits 0 only if no output errored.

Options:
  --oracle WORKTREE   Worktree whose tools/acceptance/live_sweep.mjs and .venv run the probe (default: this worktree)
  --reports GLOB      Report JSON path or glob; repeatable (default: '${defaultReportsGlob}')
  --all-rows          Re-grade EVERY scan row (PASS and FAIL) of a single report (requires --report)
  --report PATH       Single live-sweep report directory or report.json path for --all-rows mode
  --sources FILE      Optional replay-source JSON with corrected blank source_style plans
  --jobs N            Parallel worker count (default: 1)
  --output DIR        Directory for jsonl and summary.md; resumable (default: out/known-bad/<timestamp>)
  --allow FILE        JSON list of reviewer-accepted NOW_PASSES outputs ({ sha256, reason, evidence })
  --limit N           Maximum number of distinct outputs/rows to grade
  -h, --help          Show this help text`;

export function formatError(error) {
  return String(error?.message || error).replace(/\u001b\[[\d;]*m/g, '').trim();
}

export function isScanRow(row) {
  return Boolean(row && typeof row.route === 'string' && row.route.startsWith('scan_'));
}

export function isKnownBadCandidate(row) {
  return Boolean(
    isScanRow(row) &&
    row.status === 'FAIL' &&
    row.download &&
    row.pdf,
  );
}

export function samePoint(a, b) {
  return (
    Array.isArray(a) &&
    Array.isArray(b) &&
    a.length === 2 &&
    b.length === 2 &&
    typeof a[0] === 'number' &&
    typeof a[1] === 'number' &&
    a[0] === b[0] &&
    a[1] === b[1]
  );
}

export function findCorrectedSourceStyle(sources, document, page, at) {
  const actions = sources?.plans?.[document]?.actions;
  if (!Array.isArray(actions)) return null;
  const match = actions.find(
    a => a && a.action === 'blank' && a.page === page && a.source_style && samePoint(at, a.at),
  );
  return match ? match.source_style : null;
}

export function buildVerifyTarget(row, reportPlans, { sources = null, srcPath = null, freeze = null } = {}) {
  const plan = reportPlans?.[row.document]?.actions?.find(
    a => a && a.action === row.action && a.page === row.page,
  );
  if (!plan) {
    throw new Error(`Missing plan action for ${row.document} page ${row.page} (${row.action})`);
  }
  const target = { ...plan };
  if (row.value) target.value = row.value;
  if (target.source === 'regional OCR in UI' && row.prefill) target.old = row.prefill;
  if (row.scanEdit) {
    target.scan_edit = row.scanEdit;
    target.value = row.scanEdit.value;
  }
  if (row.editorRect) target.allowed = row.editorRect;
  if (row.action === 'blank') {
    const corrected = findCorrectedSourceStyle(sources, row.document, target.page, target.at);
    if (corrected) {
      target.source_style = corrected;
    }
    if (!target.source_style) {
      if (typeof freeze !== 'function') {
        throw new Error(`Blank target for ${row.document} page ${row.page} requires a freeze callback`);
      }
      target.source_style = freeze(
        { src: srcPath ?? path.resolve(row.document), target, historical: row.pdf },
        row.edition,
      );
    }
  }
  return target;
}

export function deduplicateBySha256(candidates) {
  const seen = new Set();
  const unique = [];
  let duplicates = 0;
  for (const item of candidates) {
    if (seen.has(item.sha256)) {
      duplicates++;
      continue;
    }
    seen.add(item.sha256);
    unique.push(item);
  }
  return { unique, duplicates };
}

export function parseAllowList(raw) {
  const entries = Array.isArray(raw) ? raw : Array.isArray(raw?.allowed) ? raw.allowed : null;
  if (!entries) {
    throw new Error('Allow list must be a JSON array or an object with an "allowed" array');
  }
  const map = new Map();
  for (const [i, entry] of entries.entries()) {
    if (!entry || typeof entry !== 'object') {
      throw new Error(`Allow list entry #${i + 1} must be an object`);
    }
    const sha256 = typeof entry.sha256 === 'string' ? entry.sha256.trim().toLowerCase() : '';
    const reason = typeof entry.reason === 'string' ? entry.reason.trim() : '';
    const evidenceRaw = entry.evidence ?? entry.evidence_path ?? entry.evidencePath;
    const evidence = typeof evidenceRaw === 'string' ? evidenceRaw.trim() : '';
    if (!sha256) throw new Error(`Allow list entry #${i + 1} is missing a non-empty "sha256"`);
    if (!reason) throw new Error(`Allow list entry #${i + 1} (${sha256}) is missing a non-empty "reason"`);
    if (!evidence) throw new Error(`Allow list entry #${i + 1} (${sha256}) is missing a non-empty evidence path`);
    if (map.has(sha256)) throw new Error(`Duplicate sha256 in allow list: ${sha256}`);
    map.set(sha256, { sha256, reason, evidence });
  }
  return map;
}

export function classifyVerdict({ currentErrors, error }) {
  if (error) return 'ERROR';
  if (!Array.isArray(currentErrors)) return 'ERROR';
  return currentErrors.length === 0 ? 'NOW_PASSES' : 'STILL_FAILS';
}

export function classifyAllRowTransition({ oldStatus, currentErrors, error, hasDownload = true }) {
  if (error) return { newStatus: 'ERROR', transition: 'ERROR' };
  if (!hasDownload) {
    if (oldStatus === 'PASS') return { newStatus: 'ERROR', transition: 'ERROR' };
    return { newStatus: oldStatus, transition: `${oldStatus}->${oldStatus} (no download)` };
  }
  if (!Array.isArray(currentErrors)) return { newStatus: 'ERROR', transition: 'ERROR' };
  const newStatus = currentErrors.length === 0 ? 'PASS' : 'FAIL';
  return { newStatus, transition: `${oldStatus}->${newStatus}` };
}

export function gradeCandidate(job, { pdfProbe, sources = null }) {
  const previousErrors = Array.isArray(job.row?.pdf?.errors) ? job.row.pdf.errors : [];
  const base = {
    report: job.report,
    index: job.index,
    document: job.document,
    edition: job.edition,
    action: job.action,
    page: job.page,
    route: job.route ?? job.row?.route ?? '',
    old_status: job.oldStatus ?? job.row?.status ?? 'FAIL',
    sha256: job.sha256 ?? null,
    crops: Array.isArray(job.crops) ? job.crops : [],
    previous_errors: previousErrors,
  };
  if (job.noDownload) {
    const { newStatus, transition } = classifyAllRowTransition({
      oldStatus: base.old_status,
      hasDownload: false,
    });
    return {
      ...base,
      current_errors: previousErrors.length ? previousErrors : [job.row?.reason || 'no download PDF'],
      new_status: newStatus,
      transition,
      verdict: newStatus === 'ERROR' ? 'ERROR' : 'STILL_FAILS',
      ...(newStatus === 'ERROR' ? { error: 'PASS row is missing its download PDF' } : {}),
    };
  }
  try {
    const reportPlans = job.reportPlans ?? { [job.document]: { actions: job.plan ? [job.plan] : [] } };
    const effectiveSources = job.correctedSourceStyle
      ? {
          plans: {
            [job.document]: {
              actions: [{ action: 'blank', page: job.page, at: job.plan.at, source_style: job.correctedSourceStyle }],
            },
          },
        }
      : sources;
    const target = buildVerifyTarget(job.row, reportPlans, {
      sources: effectiveSources,
      srcPath: job.srcPath,
      freeze: (req, ed) => pdfProbe('freeze', req, ed),
    });
    const checked = pdfProbe('verify', { src: job.srcPath, dest: job.destPath, target }, job.edition);
    if (!checked || !Array.isArray(checked.errors)) {
      throw new Error('Oracle verify probe did not return an errors array');
    }
    const { newStatus, transition } = classifyAllRowTransition({
      oldStatus: base.old_status,
      currentErrors: checked.errors,
      hasDownload: true,
    });
    return {
      ...base,
      current_errors: checked.errors,
      new_status: newStatus,
      transition,
      verdict: classifyVerdict({ currentErrors: checked.errors }),
    };
  } catch (error) {
    return {
      ...base,
      current_errors: [],
      new_status: 'ERROR',
      transition: 'ERROR',
      verdict: 'ERROR',
      error: formatError(error).slice(-1000),
    };
  }
}

export function parseJsonl(text) {
  const rows = [];
  const lines = text.split(/\r?\n/);
  for (const [i, raw] of lines.entries()) {
    const line = raw.trim();
    if (!line) continue;
    try {
      rows.push(JSON.parse(line));
    } catch (error) {
      throw new Error(`Invalid JSONL at line ${i + 1}: ${formatError(error)}`);
    }
  }
  return rows;
}

export function evaluateGuard(rows, allowMap = new Map()) {
  const stillFails = [];
  const nowPasses = [];
  const allowedNowPasses = [];
  const unallowedNowPasses = [];
  const errors = [];
  for (const row of rows) {
    if (row.verdict === 'STILL_FAILS') {
      stillFails.push(row);
    } else if (row.verdict === 'NOW_PASSES') {
      nowPasses.push(row);
      const key = typeof row.sha256 === 'string' ? row.sha256.toLowerCase() : '';
      if (allowMap.has(key)) allowedNowPasses.push(row);
      else unallowedNowPasses.push(row);
    } else {
      errors.push(row);
    }
  }
  const counts = {
    total: rows.length,
    stillFails: stillFails.length,
    nowPasses: nowPasses.length,
    allowedNowPasses: allowedNowPasses.length,
    unallowedNowPasses: unallowedNowPasses.length,
    errors: errors.length,
  };
  const exitCode = unallowedNowPasses.length === 0 && errors.length === 0 ? 0 : 1;
  return { counts, stillFails, nowPasses, allowedNowPasses, unallowedNowPasses, errors, exitCode };
}

function escapeCell(value) {
  return String(value ?? '').replaceAll('|', '\\|').replace(/\s+/gu, ' ').trim();
}

export function formatSummary(evaluation, { oracle = '', allowMap = new Map(), duplicates = 0, resumed = 0 } = {}) {
  const { counts, nowPasses, errors, exitCode } = evaluation;
  const lines = [
    '# Known-bad oracle guard',
    '',
    `- Oracle: \`${oracle || defaultOracleRoot}\``,
    `- Guard result: **${exitCode === 0 ? 'PASS' : 'FAIL'}**`,
    `- Graded outputs: ${counts.total}${duplicates ? ` (${duplicates} duplicate PDFs skipped)` : ''}${resumed ? ` (${resumed} resumed from jsonl)` : ''}`,
    `- STILL_FAILS: ${counts.stillFails}`,
    `- NOW_PASSES: ${counts.nowPasses} (allowed: ${counts.allowedNowPasses}, unallowed: ${counts.unallowedNowPasses})`,
    `- ERROR: ${counts.errors}`,
    '',
    '## NOW_PASSES',
    '',
  ];
  if (nowPasses.length === 0) {
    lines.push('_None._');
  } else {
    lines.push(
      '| Report | Index | Document | Edition | Action | SHA-256 | Allowed | Previous errors | Reason / Evidence |',
      '|---|---:|---|---|---|---|---|---|---|',
    );
    for (const row of nowPasses) {
      const key = typeof row.sha256 === 'string' ? row.sha256.toLowerCase() : '';
      const entry = allowMap.get(key);
      const prev = Array.isArray(row.previous_errors) ? row.previous_errors.join('; ') : '';
      const note = entry ? `${entry.reason} (${entry.evidence})` : '—';
      const cells = [
        row.report,
        row.index,
        row.document,
        row.edition,
        row.action,
        '`' + row.sha256 + '`',
        entry ? 'yes' : 'no',
        prev,
        note,
      ];
      lines.push('| ' + cells.map(escapeCell).join(' | ') + ' |');
    }
  }
  if (errors.length > 0) {
    lines.push(
      '',
      '## ERROR',
      '',
      '| Report | Index | Document | Edition | Action | SHA-256 | Error |',
      '|---|---:|---|---|---|---|---|',
    );
    for (const row of errors) {
      const cells = [
        row.report,
        row.index,
        row.document,
        row.edition,
        row.action,
        '`' + row.sha256 + '`',
        row.error || 'unknown error',
      ];
      lines.push('| ' + cells.map(escapeCell).join(' | ') + ' |');
    }
  }
  return lines.join('\n') + '\n';
}

export function evaluateAllRows(rows) {
  const sorted = [...rows].sort((a, b) => (a.index ?? 0) - (b.index ?? 0));
  const oldTotals = { PASS: 0, FAIL: 0 };
  const newTotals = { PASS: 0, FAIL: 0, ERROR: 0 };
  const byRoute = {};
  const flippedToFail = [];
  const flippedToPass = [];
  const errors = [];
  const noDownload = [];

  for (const row of sorted) {
    const oldStatus = row.old_status || 'FAIL';
    const newStatus = row.new_status || (row.verdict === 'ERROR' ? 'ERROR' : row.verdict === 'NOW_PASSES' ? 'PASS' : 'FAIL');
    const edition = row.edition || 'unknown';
    const route = row.route || 'unknown';

    oldTotals[oldStatus] = (oldTotals[oldStatus] || 0) + 1;
    newTotals[newStatus] = (newTotals[newStatus] || 0) + 1;

    const edMap = (byRoute[edition] ??= {});
    const bucket = (edMap[route] ??= {
      old: { PASS: 0, FAIL: 0 },
      new: { PASS: 0, FAIL: 0, ERROR: 0 },
      flippedToFail: 0,
      flippedToPass: 0,
    });
    bucket.old[oldStatus] = (bucket.old[oldStatus] || 0) + 1;
    bucket.new[newStatus] = (bucket.new[newStatus] || 0) + 1;

    if (newStatus === 'ERROR') {
      errors.push(row);
    } else if (row.transition?.includes('no download')) {
      noDownload.push(row);
    } else if (oldStatus === 'PASS' && newStatus === 'FAIL') {
      flippedToFail.push(row);
      bucket.flippedToFail++;
    } else if (oldStatus === 'FAIL' && newStatus === 'PASS') {
      flippedToPass.push(row);
      bucket.flippedToPass++;
    }
  }

  return {
    total: sorted.length,
    oldTotals,
    newTotals,
    byRoute,
    flippedToFail,
    flippedToPass,
    noDownload,
    errors,
    exitCode: errors.length === 0 ? 0 : 1,
  };
}

export function formatAllRowsSummary(evaluation, { oracle = '', reportPath = '', resumed = 0 } = {}) {
  const { total, oldTotals, newTotals, byRoute, flippedToFail, flippedToPass, noDownload, errors } = evaluation;
  const lines = [
    '# All-rows scan regrade',
    '',
    `- Oracle: \`${oracle || defaultOracleRoot}\``,
    `- Report: \`${reportPath}\``,
    `- Scan rows graded: ${total}${resumed ? ` (${resumed} resumed from jsonl)` : ''}${noDownload.length ? ` (${noDownload.length} pre-download failures retained)` : ''}`,
    `- Old verdicts: PASS ${oldTotals.PASS || 0} · FAIL ${oldTotals.FAIL || 0}`,
    `- New verdicts: PASS ${newTotals.PASS || 0} · FAIL ${newTotals.FAIL || 0} · ERROR ${newTotals.ERROR || 0}`,
    `- Flipped PASS -> FAIL: ${flippedToFail.length}`,
    `- Flipped FAIL -> PASS: ${flippedToPass.length}`,
    '',
    '## Counts by edition and route',
    '',
    '| Edition | Route | Old PASS | Old FAIL | New PASS | New FAIL | New ERROR | PASS→FAIL | FAIL→PASS |',
    '|---|---|---:|---:|---:|---:|---:|---:|---:|',
  ];
  for (const edition of Object.keys(byRoute).sort()) {
    for (const route of Object.keys(byRoute[edition]).sort()) {
      const b = byRoute[edition][route];
      lines.push(
        '| ' +
          [
            edition,
            route,
            b.old.PASS || 0,
            b.old.FAIL || 0,
            b.new.PASS || 0,
            b.new.FAIL || 0,
            b.new.ERROR || 0,
            b.flippedToFail,
            b.flippedToPass,
          ]
            .map(escapeCell)
            .join(' | ') +
          ' |',
      );
    }
  }

  lines.push('', '## Flipped PASS -> FAIL', '');
  if (flippedToFail.length === 0) {
    lines.push('_None._');
  } else {
    lines.push(
      '| Index | Edition | Document | Page | Route | Action | Crops | Reason |',
      '|---:|---|---|---:|---|---|---|---|',
    );
    for (const row of flippedToFail) {
      const cropsText = Array.isArray(row.crops) && row.crops.length ? row.crops.join(', ') : '—';
      const errs = Array.isArray(row.current_errors) ? row.current_errors.join('; ') : '';
      lines.push(
        '| ' +
          [row.index, row.edition, row.document, row.page, row.route, row.action, cropsText, errs]
            .map(escapeCell)
            .join(' | ') +
          ' |',
      );
    }
  }

  if (flippedToPass.length > 0) {
    lines.push(
      '',
      '## Flipped FAIL -> PASS',
      '',
      '| Index | Edition | Document | Page | Route | Action | Crops | Previous errors |',
      '|---:|---|---|---:|---|---|---|---|',
    );
    for (const row of flippedToPass) {
      const cropsText = Array.isArray(row.crops) && row.crops.length ? row.crops.join(', ') : '—';
      const prev = Array.isArray(row.previous_errors) ? row.previous_errors.join('; ') : '';
      lines.push(
        '| ' +
          [row.index, row.edition, row.document, row.page, row.route, row.action, cropsText, prev]
            .map(escapeCell)
            .join(' | ') +
          ' |',
      );
    }
  }

  if (errors.length > 0) {
    lines.push(
      '',
      '## ERROR',
      '',
      '| Index | Edition | Document | Page | Route | Action | Error |',
      '|---:|---|---|---:|---|---|---|',
    );
    for (const row of errors) {
      lines.push(
        '| ' +
          [row.index, row.edition, row.document, row.page, row.route, row.action, row.error || 'unknown error']
            .map(escapeCell)
            .join(' | ') +
          ' |',
      );
    }
  }

  return lines.join('\n') + '\n';
}

export function parseCliArgs(argv, { cwd = process.cwd(), defaultRoot = defaultOracleRoot } = {}) {
  const { values, positionals } = parseArgs({
    args: argv,
    allowPositionals: true,
    options: {
      oracle: { type: 'string' },
      reports: { type: 'string', multiple: true },
      'all-rows': { type: 'boolean' },
      report: { type: 'string' },
      sources: { type: 'string' },
      jobs: { type: 'string' },
      output: { type: 'string' },
      allow: { type: 'string' },
      limit: { type: 'string' },
      help: { type: 'boolean', short: 'h' },
    },
  });
  if (positionals.length > 0) {
    throw new Error(
      `Unexpected positional arguments: ${positionals.slice(0, 3).join(' ')} (quote --reports globs like --reports '${defaultReportsGlob}')`,
    );
  }
  if (values.help) return { help: true };
  const allRows = Boolean(values['all-rows']);
  const reportArg = values.report ? path.resolve(cwd, values.report) : null;
  if (allRows && !reportArg) {
    throw new Error('--all-rows requires --report <dir-or-report.json>');
  }
  if (!allRows && reportArg) {
    throw new Error('--report is only valid with --all-rows (use --reports for known-bad mode)');
  }
  const jobs = values.jobs === undefined ? 1 : Number(values.jobs);
  if (!Number.isSafeInteger(jobs) || jobs < 1) {
    throw new Error('--jobs must be a positive integer');
  }
  const limit = values.limit === undefined ? Infinity : Number(values.limit);
  if (values.limit !== undefined && (!Number.isSafeInteger(limit) || limit < 1)) {
    throw new Error('--limit must be a positive integer');
  }
  const oracleDir = values.oracle ? path.resolve(cwd, values.oracle) : defaultRoot;
  const reportsPatterns = values.reports?.length ? values.reports : [defaultReportsGlob];
  const reportsBaseDir = values.reports?.length ? cwd : defaultRoot;
  const outputDir = values.output
    ? path.resolve(cwd, values.output)
    : path.join(defaultRoot, allRows ? 'out/all-rows' : 'out/known-bad', new Date().toISOString().replace(/:/g, '-') + '-' + process.pid);
  const allowPath = values.allow ? path.resolve(cwd, values.allow) : null;
  const sourcesPath = values.sources ? path.resolve(cwd, values.sources) : null;
  return { help: false, allRows, reportArg, oracleDir, reportsPatterns, reportsBaseDir, jobs, outputDir, allowPath, sourcesPath, limit };
}

export async function loadOracle(oracleDir) {
  const entry = path.resolve(oracleDir, 'tools/acceptance/live_sweep.mjs');
  await fs.access(entry);
  const mod = await import(pathToFileURL(entry).href);
  if (typeof mod.pdfProbe !== 'function') {
    throw new Error(`Oracle module ${entry} does not export pdfProbe`);
  }
  return mod.pdfProbe;
}

export function resolveDocumentPath(docPath, { reportFile, oracleDir, worktreeRoot = defaultOracleRoot, cwd = process.cwd() } = {}) {
  if (path.isAbsolute(docPath)) return docPath;
  const candidates = [
    path.resolve(cwd, docPath),
    path.resolve(worktreeRoot, docPath),
    ...(oracleDir ? [path.resolve(oracleDir, docPath)] : []),
    ...(reportFile ? [path.resolve(path.dirname(reportFile), docPath)] : []),
  ];
  if (reportFile) {
    try {
      const realReport = realpathSync(reportFile);
      candidates.push(path.resolve(realReport, '../../../..', docPath));
    } catch {
      // Ignore realpath failures on missing report files.
    }
  }
  for (const candidate of candidates) {
    if (existsSync(candidate)) return candidate;
  }
  return path.resolve(worktreeRoot, docPath);
}

async function expandReports(patterns, baseDir) {
  const found = new Set();
  for (const pattern of patterns) {
    for await (const match of fs.glob(pattern, { cwd: baseDir })) {
      const full = path.resolve(baseDir, match);
      try {
        if ((await fs.stat(full)).isFile()) found.add(full);
      } catch {
        // Ignore broken symlinks or vanished files during scan.
      }
    }
  }
  // Newest timestamped reports first (matches out/collab/audit.mjs).
  return [...found].sort().reverse();
}

async function sha256File(filePath) {
  const bytes = await fs.readFile(filePath);
  return createHash('sha256').update(bytes).digest('hex');
}

async function collectCandidates(reportFiles, { limit, oracleDir, sources }) {
  const seenSha = new Set();
  const unique = [];
  let duplicates = 0;
  let missingDownloads = 0;
  for (const reportFile of reportFiles) {
    if (unique.length >= limit) break;
    const report = JSON.parse(await fs.readFile(reportFile, 'utf8'));
    const reportName = path.basename(path.dirname(reportFile));
    const reportDir = path.dirname(reportFile);
    for (const [k, row] of (report.results || []).entries()) {
      if (unique.length >= limit) break;
      if (!isKnownBadCandidate(row)) continue;
      const destPath = path.resolve(reportDir, row.download);
      if (!existsSync(destPath)) {
        missingDownloads++;
        continue;
      }
      const sha256 = await sha256File(destPath);
      if (seenSha.has(sha256)) {
        duplicates++;
        continue;
      }
      seenSha.add(sha256);
      const plan = report.plans?.[row.document]?.actions?.find(
        a => a.action === row.action && a.page === row.page,
      );
      const correctedSourceStyle =
        row.action === 'blank' && plan
          ? findCorrectedSourceStyle(sources, row.document, plan.page, plan.at)
          : null;
      const srcPath = resolveDocumentPath(row.document, { reportFile, oracleDir });
      unique.push({
        report: reportName,
        index: k + 1,
        document: row.document,
        edition: row.edition,
        action: row.action,
        page: row.page,
        sha256,
        srcPath,
        destPath,
        row,
        plan: plan ?? null,
        correctedSourceStyle,
      });
    }
  }
  return { unique, duplicates, missingDownloads };
}

async function collectAllScanRows(reportPathInput, { limit, oracleDir, sources }) {
  let reportFile = reportPathInput;
  const st = await fs.stat(reportFile);
  if (st.isDirectory()) {
    reportFile = path.join(reportFile, 'report.json');
  }
  const report = JSON.parse(await fs.readFile(reportFile, 'utf8'));
  const reportName = path.basename(path.dirname(reportFile));
  const reportDir = path.dirname(reportFile);
  const jobs = [];
  for (const [k, row] of (report.results || []).entries()) {
    if (jobs.length >= limit) break;
    if (!isScanRow(row)) continue;
    const plan = report.plans?.[row.document]?.actions?.find(
      a => a.action === row.action && a.page === row.page,
    );
    const correctedSourceStyle =
      row.action === 'blank' && plan
        ? findCorrectedSourceStyle(sources, row.document, plan.page, plan.at)
        : null;
    const srcPath = resolveDocumentPath(row.document, { reportFile, oracleDir });
    const crops = Array.isArray(row.crops)
      ? row.crops.map(name => path.resolve(reportDir, name))
      : [];
    const destPath = row.download ? path.resolve(reportDir, row.download) : null;
    const hasDownload = Boolean(destPath && existsSync(destPath));
    const sha256 = hasDownload ? await sha256File(destPath) : null;
    jobs.push({
      report: reportName,
      index: k + 1,
      document: row.document,
      edition: row.edition,
      action: row.action,
      page: row.page,
      route: row.route,
      oldStatus: row.status,
      sha256,
      srcPath,
      destPath,
      crops,
      noDownload: !hasDownload,
      row,
      plan: plan ?? null,
      correctedSourceStyle,
    });
  }
  return { reportFile, jobs };
}

function killWorker(child) {
  if (!child || !child.pid) return;
  if (posix) {
    try { process.kill(-child.pid, 'SIGKILL'); }
    catch {
      try { child.kill('SIGKILL'); } catch {}
    }
  } else {
    try { child.kill('SIGKILL'); } catch {}
  }
  child.stdout?.destroy();
  child.stderr?.destroy();
  if (child.connected) {
    try { child.disconnect(); } catch {}
  }
}

async function runWithWorkerPool(pending, { jobs, oracleDir, onResult }) {
  const workerCount = Math.min(jobs, pending.length);
  const modulePath = fileURLToPath(import.meta.url);
  let cursor = 0;
  let aborted = false;
  const activeWorkers = new Set();

  const onSignal = signal => {
    aborted = true;
    for (const child of activeWorkers) killWorker(child);
    process.exit(signal === 'SIGINT' ? 130 : 143);
  };
  process.once('SIGINT', onSignal);
  process.once('SIGTERM', onSignal);

  async function spawnWorker() {
    while (!aborted && cursor < pending.length) {
      const child = fork(modulePath, ['--known-bad-worker'], {
        detached: posix,
        silent: true,
        execArgv: [],
      });
      activeWorkers.add(child);
      let stderr = '';
      child.stdout?.resume();
      child.stderr?.setEncoding('utf8');
      child.stderr?.on('data', chunk => { stderr = (stderr + chunk).slice(-2048); });

      let ready = false;
      let currentJob = null;
      let shuttingDown = false;

      const workerDone = new Promise((resolve, reject) => {
        const dispatchNext = () => {
          if (aborted) {
            shuttingDown = true;
            killWorker(child);
            return;
          }
          if (cursor >= pending.length) {
            shuttingDown = true;
            if (child.connected) child.send({ type: 'shutdown' });
            return;
          }
          currentJob = pending[cursor++];
          child.send({ type: 'grade', job: currentJob });
        };

        child.on('message', msg => {
          if (msg.type === 'ready') {
            ready = true;
            dispatchNext();
          } else if (msg.type === 'init_error') {
            shuttingDown = true;
            reject(new Error(`Worker failed to load oracle: ${msg.error}`));
          } else if (msg.type === 'result') {
            currentJob = null;
            onResult(msg.row);
            dispatchNext();
          }
        });

        child.once('error', error => {
          if (!ready) reject(error);
          else resolve({ crashed: true, reason: formatError(error) });
        });

        child.once('exit', (code, signal) => {
          activeWorkers.delete(child);
          if (!ready && !shuttingDown) {
            reject(new Error(`Worker exited during startup (${signal ?? code}): ${stderr.trim()}`));
            return;
          }
          if (currentJob && !aborted) {
            const failed = currentJob;
            currentJob = null;
            const detail = `worker exited unexpectedly (${signal ?? code})${stderr.trim() ? ': ' + stderr.trim() : ''}`;
            onResult({
              report: failed.report,
              index: failed.index,
              document: failed.document,
              edition: failed.edition,
              action: failed.action,
              page: failed.page,
              route: failed.route ?? failed.row?.route ?? '',
              old_status: failed.oldStatus ?? failed.row?.status ?? 'FAIL',
              sha256: failed.sha256 ?? null,
              crops: Array.isArray(failed.crops) ? failed.crops : [],
              previous_errors: Array.isArray(failed.row?.pdf?.errors) ? failed.row.pdf.errors : [],
              current_errors: [],
              new_status: 'ERROR',
              transition: 'ERROR',
              verdict: 'ERROR',
              error: detail.slice(-1000),
            });
            resolve({ crashed: true });
            return;
          }
          resolve({ crashed: false });
        });

        child.send({ type: 'init', oracleDir });
      });

      try {
        await workerDone;
      } finally {
        activeWorkers.delete(child);
        if (child.exitCode === null && child.signalCode === null) killWorker(child);
      }
      if (cursor >= pending.length) break;
    }
  }

  try {
    await Promise.all(Array.from({ length: workerCount }, () => spawnWorker()));
  } finally {
    aborted = true;
    process.off('SIGINT', onSignal);
    process.off('SIGTERM', onSignal);
    for (const child of activeWorkers) killWorker(child);
  }
}

async function runWorker() {
  let pdfProbe = null;
  process.on('message', async msg => {
    if (msg.type === 'init') {
      try {
        pdfProbe = await loadOracle(msg.oracleDir);
        process.send({ type: 'ready' });
      } catch (error) {
        process.send({ type: 'init_error', error: formatError(error) }, () => process.exit(1));
      }
    } else if (msg.type === 'grade') {
      const row = gradeCandidate(msg.job, { pdfProbe });
      process.send({ type: 'result', row });
    } else if (msg.type === 'shutdown') {
      process.exit(0);
    }
  });
}

async function main() {
  const opts = parseCliArgs(process.argv.slice(2));
  if (opts.help) {
    console.log(helpText);
    return;
  }

  // Validate oracle entry exists before scanning/resuming.
  await fs.access(path.resolve(opts.oracleDir, 'tools/acceptance/live_sweep.mjs'));

  const allowMap = opts.allowPath
    ? parseAllowList(JSON.parse(await fs.readFile(opts.allowPath, 'utf8')))
    : new Map();
  let sources = null;
  if (opts.sourcesPath) {
    sources = JSON.parse(await fs.readFile(opts.sourcesPath, 'utf8'));
    if (!sources || typeof sources !== 'object' || typeof sources.plans !== 'object') {
      throw new Error(`Invalid --sources file ${opts.sourcesPath}: expected a JSON object with a "plans" map`);
    }
  }

  if (opts.allRows) {
    const { reportFile, jobs } = await collectAllScanRows(opts.reportArg, {
      limit: opts.limit,
      oracleDir: opts.oracleDir,
      sources,
    });
    await fs.mkdir(opts.outputDir, { recursive: true });
    const jsonlPath = path.join(opts.outputDir, 'all_rows.jsonl');
    const summaryPath = path.join(opts.outputDir, 'summary.md');

    const completedByIndex = new Map();
    if (existsSync(jsonlPath)) {
      const existing = parseJsonl(await fs.readFile(jsonlPath, 'utf8'));
      for (const row of existing) {
        if (row && Number.isSafeInteger(row.index)) {
          completedByIndex.set(row.index, row);
        }
      }
    }

    const pending = jobs.filter(item => !completedByIndex.has(item.index));
    const resumed = jobs.length - pending.length;
    const totalTarget = jobs.length;
    let completedCount = resumed;

    const recordResult = row => {
      appendFileSync(jsonlPath, JSON.stringify(row) + '\n', 'utf8');
      completedByIndex.set(row.index, row);
      completedCount++;
      console.log(
        `[${completedCount}/${totalTarget}] ${row.transition} ${row.edition} ${row.route} ${row.action} ${row.document} (#${row.index})`,
      );
    };

    const noDlJobs = pending.filter(j => j.noDownload);
    const probeJobs = pending.filter(j => !j.noDownload);
    for (const job of noDlJobs) {
      recordResult(gradeCandidate(job, { pdfProbe: null }));
    }
    if (probeJobs.length > 0) {
      if (opts.jobs === 1) {
        const pdfProbe = await loadOracle(opts.oracleDir);
        for (const job of probeJobs) {
          recordResult(gradeCandidate(job, { pdfProbe }));
        }
      } else {
        await runWithWorkerPool(probeJobs, {
          jobs: opts.jobs,
          oracleDir: opts.oracleDir,
          onResult: recordResult,
        });
      }
    } else if (!existsSync(jsonlPath)) {
      await fs.writeFile(jsonlPath, '', 'utf8');
    }

    const allGraded = [...completedByIndex.values()];
    const evaluation = evaluateAllRows(allGraded);
    const summary = formatAllRowsSummary(evaluation, {
      oracle: opts.oracleDir,
      reportPath: reportFile,
      resumed,
    });
    await fs.writeFile(summaryPath + '.tmp', summary, 'utf8');
    await fs.rename(summaryPath + '.tmp', summaryPath);
    console.log(
      `All-rows summary: total=${evaluation.total} old(PASS=${evaluation.oldTotals.PASS || 0}, FAIL=${evaluation.oldTotals.FAIL || 0}) -> new(PASS=${evaluation.newTotals.PASS || 0}, FAIL=${evaluation.newTotals.FAIL || 0}, ERROR=${evaluation.newTotals.ERROR || 0}) flipped(PASS->FAIL=${evaluation.flippedToFail.length}, FAIL->PASS=${evaluation.flippedToPass.length})`,
    );
    console.log(summaryPath);
    process.exitCode = evaluation.exitCode;
    return;
  }

  const reportFiles = await expandReports(opts.reportsPatterns, opts.reportsBaseDir);
  if (reportFiles.length === 0) {
    throw new Error(`No archived reports matched: ${opts.reportsPatterns.join(', ')}`);
  }

  await fs.mkdir(opts.outputDir, { recursive: true });
  const jsonlPath = path.join(opts.outputDir, 'known_bad.jsonl');
  const summaryPath = path.join(opts.outputDir, 'summary.md');

  const completedBySha = new Map();
  if (existsSync(jsonlPath)) {
    const existing = parseJsonl(await fs.readFile(jsonlPath, 'utf8'));
    for (const row of existing) {
      if (row && typeof row.sha256 === 'string') {
        completedBySha.set(row.sha256.toLowerCase(), row);
      }
    }
  }

  const { unique, duplicates, missingDownloads } = await collectCandidates(reportFiles, {
    limit: opts.limit,
    oracleDir: opts.oracleDir,
    sources,
  });
  if (missingDownloads > 0) {
    console.error(`Note: skipped ${missingDownloads} report rows whose download PDF is missing on disk.`);
  }

  const pending = unique.filter(item => !completedBySha.has(item.sha256.toLowerCase()));
  const resumed = unique.length - pending.length;
  const totalTarget = unique.length;
  let completedCount = resumed;

  const recordResult = row => {
    appendFileSync(jsonlPath, JSON.stringify(row) + '\n', 'utf8');
    completedBySha.set(row.sha256.toLowerCase(), row);
    completedCount++;
    console.log(
      `[${completedCount}/${totalTarget}] ${row.verdict} ${row.edition} ${row.action} ${row.document} (${row.report}#${row.index})`,
    );
  };

  if (pending.length > 0) {
    if (opts.jobs === 1) {
      const pdfProbe = await loadOracle(opts.oracleDir);
      for (const job of pending) {
        const row = gradeCandidate(job, { pdfProbe });
        recordResult(row);
      }
    } else {
      await runWithWorkerPool(pending, {
        jobs: opts.jobs,
        oracleDir: opts.oracleDir,
        onResult: recordResult,
      });
    }
  } else if (!existsSync(jsonlPath)) {
    await fs.writeFile(jsonlPath, '', 'utf8');
  }

  const allRows = [...completedBySha.values()];
  const evaluation = evaluateGuard(allRows, allowMap);
  const summary = formatSummary(evaluation, {
    oracle: opts.oracleDir,
    allowMap,
    duplicates,
    resumed,
  });
  await fs.writeFile(summaryPath + '.tmp', summary, 'utf8');
  await fs.rename(summaryPath + '.tmp', summaryPath);

  console.log(
    `Summary: total=${evaluation.counts.total} STILL_FAILS=${evaluation.counts.stillFails} NOW_PASSES=${evaluation.counts.nowPasses} (allowed=${evaluation.counts.allowedNowPasses}, unallowed=${evaluation.counts.unallowedNowPasses}) ERROR=${evaluation.counts.errors}`,
  );
  console.log(summaryPath);
  process.exitCode = evaluation.exitCode;
}

if (process.argv[2] === '--known-bad-worker' && process.send) {
  await runWorker();
} else if (process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href) {
  await main();
}
