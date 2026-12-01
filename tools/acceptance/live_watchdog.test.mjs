import assert from 'node:assert/strict';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { supervised } from './live_watchdog.mjs';

test('a blocked worker and a crashed worker both leave the next action runnable', async t => {
  const directory = await mkdtemp(path.join(os.tmpdir(), 'live-watchdog-'));
  t.after(() => rm(directory, { recursive: true, force: true }));
  const file = path.join(directory, 'synthetic.mjs');
  await writeFile(file, `
    process.once('message', job => {
      if (job === 'crash') process.exit(17);
      if (job === 'hang') {
        process.send({ stage: 'PDF oracle' }, () => Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0));
      } else process.send({ result: { status: 'PASS' } }, () => process.exit(0));
    });
  `);
  const stages = [];
  const run = job => supervised(file, job, next => stages.push(next), 1200).done;
  await assert.rejects(run('hang'), /hang at PDF oracle/);
  assert.deepEqual(stages, ['PDF oracle']);
  await assert.rejects(run('crash'), /worker exited at startup \(17\)/);
  assert.deepEqual(await run('healthy'), { status: 'PASS' });
});

test('teardown reaps a helper that inherited a completed worker’s output pipe', {
  skip: process.platform === 'win32',
}, async t => {
  const directory = await mkdtemp(path.join(os.tmpdir(), 'live-inherited-pipe-'));
  t.after(() => rm(directory, { recursive: true, force: true }));
  const file = path.join(directory, 'inherited.mjs');
  await writeFile(file, `
    import { spawn } from 'node:child_process';
    process.once('message', () => {
      const helper = spawn(process.execPath, ['-e', 'setTimeout(() => {}, 1500)'], { stdio: 'inherit' });
      helper.once('spawn', () => process.send({ result: { pid: helper.pid } }, () => process.exit(0)));
    });
  `);
  const { pid } = await supervised(file, {}, () => {}, 1200).done;
  // Allow init to reap the killed orphan.
  const deadline = performance.now() + 1000;
  while (performance.now() < deadline) {
    try { process.kill(pid, 0); }
    catch (err) { assert.equal(err.code, 'ESRCH'); return; }
    await new Promise(done => setTimeout(done, 20));
  }
  assert.fail('inherited-pipe helper survived worker teardown');
});
