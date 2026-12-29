import assert from 'node:assert/strict';
import { build } from 'esbuild';

const bundle = await build({
  entryPoints: ['src/lib/downloadPolling.ts'], platform: 'node', format: 'esm', bundle: true, write: false,
});
const { pollDownload } = await import('data:text/javascript;base64,' +
  Buffer.from(bundle.outputFiles[0].contents).toString('base64'));

const timers = new Map();
function fire(delay) {
  assert.equal(timers.size, 1, 'only one pending request deadline or retry');
  const [[callback, ms]] = timers;
  assert.equal(ms, delay);
  timers.delete(callback);
  return callback();
}

const original = { setTimeout, clearTimeout };
globalThis.setTimeout = (fn, ms) => {
  const handle = () => fn();
  timers.set(handle, ms);
  return handle;
};
globalThis.clearTimeout = fn => timers.delete(fn);
try {
  const observed = [];
  const start = fetch => pollDownload('a', fetch,
    job => observed.push(job.status), seconds => observed.push(seconds), () => observed.push('missing'));
  const replies = [
    { job_id: 'other', status: 'complete' }, { job_id: 'a', status: 'invalid' },
    new Error(), new Error(), new Error(), { job_id: 'a', status: 'running' }, new Error(),
    Object.assign(new Error(), { status: 404 }),
  ];
  start(async () => {
    const reply = replies.shift();
    if (reply instanceof Error) throw reply;
    return reply;
  });
  for (const delay of [500, 1000, 2000, 4000, 8000, 8000, 500, 1000]) await fire(delay);
  assert.deepEqual(observed, [1, 2, 4, 8, 8, 'running', 1, 'missing']);
  assert.equal(timers.size, 0);

  observed.length = 0;
  const stop = start((id, signal) => new Promise((_, reject) => {
    signal.addEventListener('abort', () => reject(signal.reason));
  }));
  const pending = fire(500);
  fire(10000);
  await pending;
  assert.deepEqual(observed, [1]);
  stop();
  assert.equal(timers.size, 0);

  let resolve, signal;
  const cancel = start((id, s) => new Promise(done => { resolve = done; signal = s; }));
  const late = fire(500);
  cancel();
  assert.equal(signal.aborted, true);
  assert.equal(timers.size, 0);
  resolve({ job_id: 'a', status: 'complete' });
  await late;
  assert.deepEqual(observed, [1]);

  for (const status of ['cancelled', 'error', 'complete']) {
    start(async job_id => ({ job_id, status }));
    await fire(500);
    assert.equal(observed.at(-1), status);
    assert.equal(timers.size, 0);
  }
  for (const fail of [false, true]) {
    const dispose = pollDownload('a', async job_id => {
      if (fail) throw new Error('offline');
      return { job_id, status: 'running' };
    }, () => dispose(), () => dispose(), assert.fail);
    await fire(500);
    assert.equal(timers.size, 0, 'callback disposal must prevent rescheduling');
  }

  for (const status of [400, 401, 403, 404, 410, 501, 408, 425, 429, 500, 502, 503, 504]) {
    const events = [];
    const dispose = pollDownload('a', async () => {
      throw Object.assign(new Error(), { status });
    }, assert.fail, () => events.push('retry'), code => events.push(code));
    await fire(500);
    const retry = [408, 425, 429, 500, 502, 503, 504].includes(status);
    assert.deepEqual(events, [retry ? 'retry' : status]);
    assert.equal(timers.size, Number(retry));
    dispose();
  }
  console.log('PASS download polling backoff, recovery, timeout, disposal and terminal states');
} finally {
  Object.assign(globalThis, original);
}
