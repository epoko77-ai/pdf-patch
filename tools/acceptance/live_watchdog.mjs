// The clock and the last reported UI stage live outside Playwright and Python.
// A synchronous PDF probe or an inherited pipe in teardown cannot stop this timer.
import { fork, spawn } from 'node:child_process';
import { subscribe } from 'node:diagnostics_channel';

const posix = process.platform !== 'win32';

function killTree(pid) {
  if (!pid) return;
  if (!posix) {
    const killer = spawn('taskkill', ['/pid', String(pid), '/t', '/f'], { stdio: 'ignore', windowsHide: true });
    killer.on('error', error => console.error('taskkill:', error.message));
    killer.unref();
    return;
  }
  try { process.kill(-pid, 'SIGKILL'); }
  catch (error) {
    if (error.code === 'ESRCH') return;
    // Report a supervisor permission error without losing the action checkpoint.
    console.error('Cannot terminate process group', pid, error.message);
    try { process.kill(pid, 'SIGKILL'); }
    catch (leaderError) {
      if (leaderError.code !== 'ESRCH') console.error('Cannot terminate process', pid, leaderError.message);
    }
  }
}

// Playwright detaches Chromium and the video recorder into process groups of
// their own. Register their real OS handles before launch, including failures
// before the browser connects. Do not derive process IDs from PDF diagnostics.
export function trackChildren() {
  subscribe('child_process', ({ process: child }) => {
    child.once('spawn', () => {
      process.send({ spawned: child.pid });
      child.once('exit', (code, signal) => process.send({ exited: child.pid,
        executable: child.spawnfile, code, signal }));
    });
  });
}

export function supervised(module, job, onStage, timeout = 175000) {
  const child = fork(module, ['--worker'], { detached: posix, silent: true, execArgv: [] });
  const children = new Set(), abnormalExits = [];
  let stage = 'startup', diagnostics = '', result, killReason;
  child.stdout.resume();
  child.stderr.setEncoding('utf8');
  child.stderr.on('data', chunk => { diagnostics = (diagnostics + chunk).slice(-4096); });
  const kill = () => {
    for (const pid of children) killTree(pid);
    killTree(child.pid);
    child.stderr.destroy();
    child.stdout.destroy();
    if (child.connected) child.disconnect();
    child.unref();
  };
  const done = new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      killReason = 'hang at ' + stage;
      kill();
      reject(Error(killReason));
    }, timeout);
    child.on('message', message => {
      if (killReason) {
        if (message.spawned) killTree(message.spawned);
        return;
      }
      if (message.spawned) children.add(message.spawned);
      if (message.exited) {
        children.delete(message.exited);
        if (message.signal || message.code) abnormalExits.push(message);
      }
      if (message.stage) { stage = message.stage; onStage(stage); }
      if ('result' in message) result = message.result;
    });
    child.on('error', error => { clearTimeout(timer); kill(); reject(error); });
    // exit, unlike close, does not await all inherited stdout/stderr handles.
    child.once('exit', (code, signal) => {
      clearTimeout(timer);
      if (killReason) return;
      // The group leader may already have reaped all its direct children
      // while a grandchild still holds stdout or a desktop session open.
      kill();
      if (code === 0 && result !== undefined) {
        if (result.status === 'FAIL' && abnormalExits.length) result.processExits = abnormalExits;
        resolve(result);
      } else {
        reject(Error('worker exited at ' + stage + ' (' + (signal ?? code) + ') ' + diagnostics.trim()));
      }
    });
    child.send(job);
  });
  return { done, kill };
}
