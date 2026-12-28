/**
 * Deterministic verification for the live RAM/VRAM monitor.
 * Uses mocked telemetry, a fake clock, and deferred promises; no backend,
 * browser, network, model files, or real timers are used.
 * Run: node scripts/verify-device-monitor.mjs
 */
import assert from 'node:assert/strict';
import { build } from 'esbuild';

const bundled = await build({
  entryPoints: ['src/lib/deviceMonitor.ts'],
  bundle: true,
  format: 'esm',
  platform: 'node',
  write: false,
  logLevel: 'silent',
});
const lib = await import(
  `data:text/javascript;base64,${Buffer.from(bundled.outputFiles[0].text).toString('base64')}`
);

const {
  DEVICE_POLL_INTERVAL_MS,
  DEVICE_REQUEST_TIMEOUT_MS,
  LOW_REMAINING_PCT,
  CRITICAL_REMAINING_PCT,
  DeviceMonitorController,
  createMonitorState,
  formatBinaryBytes,
  monitorView,
  monitorWarnings,
  parseDeviceSample,
  sampleFromHealth,
  withFallback,
  withLiveSample,
  withMonitorError,
} = lib;

const GiB = 1024 ** 3;
const MiB = 1024 ** 2;
const KiB = 1024;
const devicePayload = (overrides = {}) => ({
  ram: { total_bytes: 16 * GiB, available_bytes: 8 * GiB },
  vram: { available: true, name: 'Synthetic RTX 4090', total_bytes: 24 * GiB, free_bytes: 18 * GiB, detail: '' },
  gpu: { available: true, name: 'Synthetic RTX 4090', detail: '' },
  ...overrides,
});

let passed = 0;
async function check(name, fn) {
  await fn();
  passed += 1;
  console.log(`PASS ${name}`);
}
const flush = async () => {
  for (let i = 0; i < 12; i += 1) await Promise.resolve();
};

function deferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function createClock(start = 0) {
  let now = start;
  let nextId = 1;
  const tasks = new Map();
  const schedule = (fn, delay, interval) => {
    const id = nextId++;
    tasks.set(id, { id, fn, due: now + delay, interval });
    return id;
  };
  return {
    now: () => now,
    setTimeout: (fn, delay) => schedule(fn, delay, null),
    clearTimeout: id => tasks.delete(id),
    setInterval: (fn, delay) => schedule(fn, delay, delay),
    clearInterval: id => tasks.delete(id),
    pending: () => tasks.size,
    async advance(ms) {
      const target = now + ms;
      for (;;) {
        let next = null;
        for (const task of tasks.values()) {
          if (task.due <= target && (!next || task.due < next.due || (task.due === next.due && task.id < next.id))) {
            next = task;
          }
        }
        if (!next) break;
        now = next.due;
        if (next.interval == null) tasks.delete(next.id);
        else next.due += next.interval;
        next.fn();
        await flush();
      }
      now = target;
      await flush();
    },
  };
}

function controllerHarness({ fallback = null, start = 1000 } = {}) {
  const clock = createClock(start);
  const calls = [];
  const requests = [];
  const fetchDevice = signal => {
    calls.push({ signal, at: clock.now() });
    const request = deferred();
    requests.push(request);
    return request.promise;
  };
  const controller = new DeviceMonitorController({
    fetchDevice,
    fallback,
    now: clock.now,
    timers: clock,
  });
  return { clock, calls, requests, controller, fetchDevice };
}

await check('binary units are 1024-based and zero is not unknown', () => {
  assert.equal(formatBinaryBytes(0), '0 B');
  assert.equal(formatBinaryBytes(512), '512 B');
  assert.equal(formatBinaryBytes(KiB), '1.00 KiB');
  assert.equal(formatBinaryBytes(1536 * MiB), '1.50 GiB');
  assert.equal(formatBinaryBytes(2 * GiB), '2.00 GiB');
  assert.equal(formatBinaryBytes(0.5 * GiB), '512.00 MiB');
  assert.equal(formatBinaryBytes(null), 'unknown');
  assert.equal(formatBinaryBytes(undefined), 'unknown');
  assert.equal(formatBinaryBytes(Number.NaN), 'unknown');
  assert.equal(formatBinaryBytes(Number.POSITIVE_INFINITY), 'unknown');
  assert.equal(formatBinaryBytes(-1), 'unknown');
});

await check('normalizes RAM and first GPU VRAM with binary labels and used bars', () => {
  const sample = parseDeviceSample(devicePayload(), 1234);
  assert.ok(sample);
  assert.equal(sample.capturedAt, 1234);
  assert.equal(sample.ram.status, 'known');
  assert.equal(sample.ram.label, 'System RAM');
  assert.equal(sample.ram.freeBytes, 8 * GiB);
  assert.equal(sample.ram.usedBytes, 8 * GiB);
  assert.equal(sample.ram.remainingPct, 50);
  assert.equal(sample.ram.usedPct, 50);
  assert.equal(sample.ram.level, 'normal');
  assert.match(sample.vram.label, /GPU VRAM \(Synthetic RTX 4090\)/);
  assert.equal(sample.vram.freeBytes, 18 * GiB);
  assert.equal(sample.vram.usedBytes, 6 * GiB);
  assert.equal(sample.vram.remainingPct, 75);
  assert.equal(sample.vram.usedPct, 25);
  const view = monitorView(createMonitorState(sample));
  assert.equal(view.ram.valueText, '8.00 GiB available of 16.00 GiB');
  assert.equal(view.ram.barLabel, 'System RAM used');
  assert.equal(view.ram.usedPct, 50);
  assert.equal(view.vram.valueText, '18.00 GiB free of 24.00 GiB');
  assert.match(view.vram.label, /Synthetic RTX 4090/);
});

await check('zero remaining is known critical and distinct from unknown', () => {
  const sample = parseDeviceSample(devicePayload({
    ram: { total_bytes: 8 * GiB, available_bytes: 0 },
    vram: { available: true, name: 'GPU-Zero', total_bytes: 4 * GiB, free_bytes: 0, detail: '' },
  }), 10);
  assert.equal(sample.ram.status, 'known');
  assert.equal(sample.ram.freeBytes, 0);
  assert.equal(sample.ram.remainingPct, 0);
  assert.equal(sample.ram.usedPct, 100);
  assert.equal(sample.ram.level, 'critical');
  assert.equal(sample.vram.status, 'known');
  assert.equal(sample.vram.freeBytes, 0);
  assert.equal(sample.vram.level, 'critical');
  const view = monitorView(withLiveSample(createMonitorState(), sample));
  assert.equal(view.ram.valueText, '0 B available of 8.00 GiB');
  assert.equal(view.vram.valueText, '0 B free of 4.00 GiB');
  assert.equal(view.warnings.length, 2);
  assert.match(view.warnings[0].text, /Critical System RAM: 0% remaining/);
  assert.match(view.warnings[1].text, /Critical GPU VRAM: 0% remaining/);
});

await check('invalid, missing, negative and non-finite telemetry becomes unknown', () => {
  const sample = parseDeviceSample(devicePayload({
    ram: { total_bytes: '16 GiB', available_bytes: Number.NaN },
    vram: { available: true, name: 'Bad GPU', total_bytes: 0, free_bytes: -5, detail: '' },
  }), 11);
  assert.equal(sample.ram.status, 'unknown');
  assert.equal(sample.ram.freeBytes, null);
  assert.equal(sample.ram.usedPct, null);
  assert.equal(sample.ram.level, null);
  assert.equal(sample.vram.status, 'unknown');
  assert.equal(sample.vram.level, null);
  const view = monitorView(withLiveSample(createMonitorState(), sample));
  assert.equal(view.ram.valueText, 'Unknown');
  assert.equal(view.vram.valueText, 'Unknown');
  assert.equal(view.warnings.length, 0);
  assert.equal(view.ram.usedPct, null);

  for (const bad of [null, undefined, 'nope', 42, [], {}, { ram: null, vram: null }]) {
    assert.equal(parseDeviceSample(bad, 12), null, `expected invalid payload ${JSON.stringify(bad)}`);
  }
});

await check('vram unavailable is shown as unavailable without an unknown zero or warning', () => {
  const sample = parseDeviceSample(devicePayload({
    vram: { available: false, name: null, total_bytes: null, free_bytes: null, detail: 'nvidia-smi missing' },
    gpu: { available: false, name: null, detail: 'no GPU' },
  }), 13);
  assert.equal(sample.vram.status, 'unavailable');
  assert.equal(sample.ram.status, 'known');
  const view = monitorView(withLiveSample(createMonitorState(), sample));
  assert.equal(view.vram.label, 'GPU VRAM');
  assert.equal(view.vram.valueText, 'Unavailable');
  assert.equal(view.warnings.length, 0);
});

await check('GPU name falls back to gpu.name then generic label and trims blanks', () => {
  const fromGpu = parseDeviceSample(devicePayload({
    vram: { available: true, name: '  ', total_bytes: 8 * GiB, free_bytes: 4 * GiB, detail: '' },
    gpu: { available: true, name: '  Fallback GPU  ', detail: '' },
  }), 14);
  assert.equal(fromGpu.vram.label, 'GPU VRAM (Fallback GPU)');
  const generic = parseDeviceSample(devicePayload({
    vram: { available: true, name: null, total_bytes: 8 * GiB, free_bytes: 4 * GiB, detail: '' },
    gpu: { available: false, name: null, detail: '' },
  }), 15);
  assert.equal(generic.vram.label, 'GPU VRAM');
});

await check('free above total and non-finite totals stay unknown', () => {
  const sample = parseDeviceSample(devicePayload({
    ram: { total_bytes: 4 * GiB, available_bytes: 9 * GiB },
    vram: { available: true, name: 'Clamp GPU', total_bytes: Number.POSITIVE_INFINITY, free_bytes: 1 },
  }), 16);
  assert.equal(sample.ram.status, 'unknown');
  assert.equal(sample.ram.usedPct, null);
  assert.equal(sample.ram.remainingPct, null);
  assert.equal(sample.vram.status, 'unknown');
});

await check('thresholds are inclusive: <=15% low, <=5% critical', () => {
  const sampleAt = pct => parseDeviceSample(devicePayload({
    ram: { total_bytes: 100 * GiB, available_bytes: pct * GiB },
    vram: { available: true, name: 'GPU', total_bytes: 100 * GiB, free_bytes: pct * GiB, detail: '' },
  }), 20);
  assert.equal(sampleAt(15.01).ram.level, 'normal');
  assert.equal(sampleAt(15).ram.level, 'low');
  assert.equal(sampleAt(5.01).ram.level, 'low');
  assert.equal(sampleAt(5).ram.level, 'critical');
  assert.equal(sampleAt(5).vram.level, 'critical');
  assert.equal(LOW_REMAINING_PCT, 15);
  assert.equal(CRITICAL_REMAINING_PCT, 5);
  const low = monitorView(withLiveSample(createMonitorState(), sampleAt(15)));
  assert.equal(low.warnings.length, 2);
  assert.match(low.warnings[0].text, /Low System RAM: 15% remaining/);
  assert.match(low.warnings[1].text, /Low GPU VRAM: 15% remaining/);
  const critical = monitorView(withLiveSample(createMonitorState(), sampleAt(5)));
  assert.match(critical.warnings[0].text, /Critical System RAM: 5% remaining/);
});

await check('health is initial fallback only and never emits stale warnings', () => {
  const health = {
    ram: { total_bytes: 16 * GiB, available_bytes: 1 * GiB },
    vram: { available: true, name: 'Health GPU', total_bytes: 8 * GiB, free_bytes: 1 * GiB, detail: '' },
    gpu: { available: true, name: 'Health GPU', detail: '' },
  };
  assert.equal(sampleFromHealth(null), null);
  assert.equal(sampleFromHealth({}), null);
  const fallback = sampleFromHealth(health);
  assert.ok(fallback);
  assert.equal(fallback.capturedAt, null);
  const initial = createMonitorState(fallback);
  assert.equal(initial.phase, 'loading');
  assert.equal(initial.sample, fallback);
  const initialView = monitorView(initial);
  assert.equal(initialView.ram.valueText, '1.00 GiB available of 16.00 GiB');
  assert.equal(initialView.warnings.length, 0);
  assert.equal(initialView.ram.warning, null);
  assert.equal(initialView.stale, true);

  const liveSample = parseDeviceSample(devicePayload(), 50);
  const live = withLiveSample(initial, liveSample);
  assert.equal(live.phase, 'live');
  assert.equal(live.sample, liveSample);
  assert.equal(live.hasLiveSample, true);
  assert.equal(withFallback(live, fallback), live);
  assert.equal(monitorView(live).warnings.length, 0);

  const stale = withMonitorError(live);
  assert.equal(stale.phase, 'stale');
  assert.equal(stale.sample, liveSample);
  const staleView = monitorView(stale);
  assert.equal(staleView.stale, true);
  assert.equal(staleView.stateLabel, 'Stale');
  assert.equal(staleView.warnings.length, 0);
  assert.equal(staleView.ram.warning, null);

  const noDataError = withMonitorError(createMonitorState());
  const errorView = monitorView(noDataError);
  assert.equal(errorView.stateLabel, 'Telemetry unavailable');
  assert.equal(errorView.ram, null);
  assert.equal(errorView.vram, null);
  assert.equal(errorView.warnings.length, 0);
});

await check('controller samples immediately and polls every 5 seconds without overlap', async () => {
  assert.equal(DEVICE_POLL_INTERVAL_MS, 5000);
  const h = controllerHarness();
  h.controller.start();
  assert.equal(h.calls.length, 1);
  assert.equal(h.calls[0].at, 1000);
  assert.equal(h.calls[0].signal.aborted, false);
  assert.equal(h.controller.getState().refreshing, true);

  // No polling tick or second request before the 5 second interval.
  await h.clock.advance(3999);
  assert.equal(h.calls.length, 1);
  h.requests[0].resolve(devicePayload());
  await flush();
  assert.equal(h.controller.getState().phase, 'live');
  assert.equal(h.controller.getState().refreshing, false);

  await h.clock.advance(1001);
  assert.equal(h.calls.length, 2);
  assert.equal(h.calls[1].at, 6000);
  h.requests[1].resolve(devicePayload({ ram: { total_bytes: 16 * GiB, available_bytes: 10 * GiB } }));
  await flush();
  assert.equal(h.controller.getState().sample.ram.freeBytes, 10 * GiB);

  // Explicit refresh samples now and is ignored while a request is in flight.
  h.controller.refresh();
  assert.equal(h.calls.length, 3);
  h.controller.refresh();
  assert.equal(h.calls.length, 3);
  assert.equal(h.controller.getState().refreshing, true);
  h.requests[2].reject(new Error('HTTP 503'));
  await flush();
  const stale = h.controller.getState();
  assert.equal(stale.phase, 'stale');
  assert.equal(stale.sample.ram.freeBytes, 10 * GiB);
  assert.equal(monitorView(stale).warnings.length, 0);
  assert.equal(monitorView(stale).stateLabel, 'Stale');

  h.controller.stop();
  assert.equal(h.clock.pending(), 0);
});

await check('hung requests time out and a late first response cannot overwrite active request 2', async () => {
  assert.equal(DEVICE_REQUEST_TIMEOUT_MS, 4000);
  const h = controllerHarness();
  h.controller.start();
  const first = h.requests[0];
  const firstSignal = h.calls[0].signal;
  await h.clock.advance(DEVICE_REQUEST_TIMEOUT_MS);
  assert.equal(firstSignal.aborted, true);
  assert.equal(h.controller.getState().phase, 'error');
  assert.equal(h.controller.getState().refreshing, false);
  assert.equal(monitorView(h.controller.getState()).stateLabel, 'Telemetry unavailable');

  // Resolve the timed-out first fetch while request 2 is active, ignoring abort.
  await h.clock.advance(1000);
  assert.equal(h.calls.length, 2);
  const second = h.requests[1];
  const secondSignal = h.calls[1].signal;
  assert.equal(h.calls[1].at, 6000);
  assert.equal(secondSignal.aborted, false);
  assert.equal(h.controller.getState().refreshing, true);
  first.resolve(devicePayload({ ram: { total_bytes: 16 * GiB, available_bytes: 1 * GiB } }));
  await flush();
  const afterLate = h.controller.getState();
  assert.equal(afterLate.phase, 'error');
  assert.equal(afterLate.sample, null);
  assert.equal(afterLate.refreshing, true);
  assert.equal(secondSignal.aborted, false);
  assert.equal(monitorView(afterLate).stateLabel, 'Telemetry unavailable');

  // Request 2 still owns the active slot and its fresh success becomes live.
  second.resolve(devicePayload());
  await flush();
  const recovered = h.controller.getState();
  assert.equal(recovered.phase, 'live');
  assert.equal(recovered.refreshing, false);
  assert.equal(recovered.sample.ram.remainingPct, 50);
  assert.equal(monitorView(recovered).warnings.length, 0);
  h.controller.stop();
  assert.equal(h.clock.pending(), 0);
});

await check('invalid telemetry responses fail quietly without wiping the last good sample', async () => {
  const h = controllerHarness();
  h.controller.start();
  h.requests[0].resolve(devicePayload());
  await flush();
  const good = h.controller.getState().sample;
  h.controller.refresh();
  h.requests[1].resolve({});
  await flush();
  const state = h.controller.getState();
  assert.equal(state.phase, 'stale');
  assert.equal(state.sample, good);
  assert.equal(monitorView(state).warnings.length, 0);
  assert.equal(state.refreshing, false);
  h.controller.stop();
});

await check('hiding pauses and aborts, showing resumes immediately, and stop ignores late results', async () => {
  const h = controllerHarness();
  h.controller.start();
  h.requests[0].resolve(devicePayload());
  await flush();
  const liveSample = h.controller.getState().sample;

  h.controller.setVisible(false);
  assert.equal(h.controller.getState().phase, 'stale');
  assert.equal(monitorView(h.controller.getState()).stateLabel, 'Stale');
  await h.clock.advance(20000);
  assert.equal(h.calls.length, 1);

  h.controller.setVisible(true);
  assert.equal(h.calls.length, 2);
  assert.equal(h.calls[1].at, 21000);
  assert.equal(h.controller.getState().phase, 'stale');
  assert.equal(h.controller.getState().refreshing, true);
  const resumed = h.requests[1];
  const resumedSignal = h.calls[1].signal;
  h.controller.setVisible(false);
  assert.equal(resumedSignal.aborted, true);
  assert.equal(h.controller.getState().phase, 'stale');
  assert.equal(h.controller.getState().sample, liveSample);
  assert.equal(h.controller.getState().refreshing, false);
  assert.equal(monitorView(h.controller.getState()).warnings.length, 0);
  resumed.resolve(devicePayload({ ram: { total_bytes: 16 * GiB, available_bytes: 1 * GiB } }));
  await flush();
  assert.equal(h.controller.getState().sample, liveSample);
  assert.equal(monitorView(h.controller.getState()).warnings.length, 0);

  h.controller.setVisible(true);
  assert.equal(h.calls.length, 3);
  const sample = h.requests[2];
  const sampleSignal = h.calls[2].signal;
  h.controller.stop();
  assert.equal(sampleSignal.aborted, true);
  assert.equal(h.clock.pending(), 0);
  await h.clock.advance(20000);
  assert.equal(h.calls.length, 3);
  sample.resolve(devicePayload({ ram: { total_bytes: 16 * GiB, available_bytes: 1 * GiB } }));
  await flush();
  assert.equal(h.controller.getState().sample, liveSample);
  assert.equal(monitorView(h.controller.getState()).warnings.length, 0);
});

await check('visibility hide marks retained sample stale, suppresses warnings, and pending resume waits for fresh success', async () => {
  const h = controllerHarness();
  h.controller.start();
  const criticalPayload = devicePayload({
    ram: { total_bytes: 16 * GiB, available_bytes: 0 },
    vram: { available: true, name: 'Synthetic RTX 4090', total_bytes: 24 * GiB, free_bytes: 0, detail: '' },
  });
  h.requests[0].resolve(criticalPayload);
  await flush();
  const live = h.controller.getState();
  assert.equal(live.phase, 'live');
  assert.equal(monitorView(live).warnings.length, 2);
  const liveSample = live.sample;

  const seen = [];
  h.controller.subscribe(state => seen.push(monitorWarnings(state).length));
  h.controller.setVisible(false);
  assert.deepEqual(seen, [0]);
  const hidden = h.controller.getState();
  assert.equal(hidden.phase, 'stale');
  assert.equal(hidden.sample, liveSample);
  assert.equal(hidden.hasLiveSample, true);
  assert.equal(hidden.refreshing, false);
  const hiddenView = monitorView(hidden);
  assert.equal(hiddenView.stateLabel, 'Stale');
  assert.equal(hiddenView.stale, true);
  assert.equal(hiddenView.warnings.length, 0);
  assert.equal(hiddenView.ram.warning, null);
  assert.equal(hiddenView.vram.warning, null);
  assert.equal(h.clock.pending(), 0);
  await h.clock.advance(20000);
  assert.equal(h.calls.length, 1);

  // Resuming shows the retained sample as stale while the fresh request is pending.
  h.controller.setVisible(true);
  assert.equal(h.calls.length, 2);
  assert.equal(h.calls[1].at, 21000);
  const pending = h.controller.getState();
  assert.equal(pending.phase, 'stale');
  assert.equal(pending.refreshing, true);
  assert.equal(pending.sample, liveSample);
  assert.equal(monitorView(pending).stateLabel, 'Stale');
  assert.equal(monitorView(pending).warnings.length, 0);
  assert.equal(h.clock.pending(), 2);
  await h.clock.advance(DEVICE_REQUEST_TIMEOUT_MS - 1);
  assert.equal(h.calls.length, 2);
  assert.equal(h.controller.getState().refreshing, true);

  // Only a fresh success leaves pending/stale and restores live warnings.
  h.requests[1].resolve(devicePayload());
  await flush();
  const recovered = h.controller.getState();
  assert.equal(recovered.phase, 'live');
  assert.equal(recovered.refreshing, false);
  assert.notEqual(recovered.sample, liveSample);
  assert.equal(recovered.sample.ram.remainingPct, 50);
  assert.equal(monitorView(recovered).stateLabel, 'Live');
  assert.equal(monitorView(recovered).stale, false);
  assert.equal(monitorView(recovered).warnings.length, 0);

  h.controller.refresh();
  h.requests[2].resolve(criticalPayload);
  await flush();
  assert.equal(monitorView(h.controller.getState()).warnings.length, 2);
  h.controller.stop();
  assert.equal(h.clock.pending(), 0);
});

await check('controller starts hidden without sampling and resumes on visible', async () => {
  const h = controllerHarness();
  h.controller.setVisible(false);
  h.controller.start();
  await h.clock.advance(15000);
  assert.equal(h.calls.length, 0);
  assert.equal(h.clock.pending(), 0);
  h.controller.setVisible(true);
  assert.equal(h.calls.length, 1);
  assert.equal(h.clock.pending(), 2); // request timeout + poll interval
  h.requests[0].resolve(devicePayload());
  await flush();
  h.controller.stop();
  assert.equal(h.clock.pending(), 0);
});

await check('controller installs fallback only before the first live sample', async () => {
  const h = controllerHarness();
  const fallback = sampleFromHealth({
    ram: { total_bytes: 8 * GiB, available_bytes: 2 * GiB },
    vram: { available: true, name: 'Fallback GPU', total_bytes: 4 * GiB, free_bytes: 1 * GiB, detail: '' },
  });
  h.controller.setFallback(fallback);
  assert.equal(h.controller.getState().sample, fallback);
  assert.equal(monitorView(h.controller.getState()).warnings.length, 0);

  h.controller.start();
  h.requests[0].resolve(devicePayload());
  await flush();
  const liveSample = h.controller.getState().sample;
  h.controller.setFallback(null);
  assert.equal(h.controller.getState().sample, liveSample);
  h.controller.setFallback(fallback);
  assert.equal(h.controller.getState().sample, liveSample);
  h.controller.stop();
});

console.log(`\n${passed} device monitor checks passed`);
