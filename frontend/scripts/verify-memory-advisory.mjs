/**
 * Mocked-state verification for the model picker memory advisory.
 * No backend, network, or model files are used.
 * Run: node scripts/verify-memory-advisory.mjs
 */
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { build } from 'esbuild';

const bundled = await build({
  entryPoints: ['src/lib/advisory.ts'],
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
  ADVISORY_DEBOUNCE_MS,
  AdvisoryCoordinator,
  advisoryDisplay,
  advisoryPayload,
  advisoryReasons,
  advisorySkipReason,
  describeAdvisoryError,
  formatBinaryBytes,
  isKnownInt,
  isResidentModelBlocked,
  modelKind,
} = lib;

const GiB = 1024 ** 3;
const MiB = 1024 ** 2;
const model = {
  path: '/models/Qwen3-8B-Q4_K_M.gguf',
  name: 'Qwen3-8B-Q4_K_M.gguf',
  format: 'gguf',
  size_bytes: 5 * GiB,
  modified_at: 0,
  exists: true,
};
const eligibility = (overrides = {}) => ({
  model,
  nCtx: 4096,
  nGpuLayers: -1,
  attachedAdapters: [],
  ...overrides,
});

function response(status, body) {
  return { ok: status >= 200 && status < 300, status, json: async () => body };
}

function installFetch(handler) {
  const calls = [];
  globalThis.fetch = async (url, options) => {
    calls.push({ url, options });
    return handler(url, options, calls.length);
  };
  return calls;
}

const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
let passed = 0;
async function check(name, fn) {
  await fn();
  passed += 1;
  console.log(`PASS ${name}`);
}

// Binary unit labeling
await check('binary units are 1024-based and labeled', () => {
  assert.equal(formatBinaryBytes(2 * GiB), '2.00 GiB');
  assert.equal(formatBinaryBytes(1536 * MiB), '1.50 GiB');
  assert.equal(formatBinaryBytes(2 * GiB - 0.5 * GiB), '1.50 GiB');
  assert.equal(formatBinaryBytes(512 * MiB), '512.00 MiB');
  assert.equal(formatBinaryBytes(-3 * GiB), '-3.00 GiB');
  assert.equal(formatBinaryBytes(null), 'unknown');
  assert.equal(formatBinaryBytes(undefined), 'unknown');
});

// Skip unsupported configurations
await check('skips active adapters, non-GGUF, projectors, stale records and unknown settings', () => {
  const adapter = { path: '/adapters/lora.gguf', enabled: true };
  assert.match(advisorySkipReason(eligibility({ attachedAdapters: [adapter] })) || '', /adapters/i);
  assert.match(advisorySkipReason(eligibility({ loadedAdapterCount: 1 })) || '', /adapters/i);
  assert.equal(advisorySkipReason(eligibility({ attachedAdapters: [{ ...adapter, enabled: false }] })), null);
  assert.match(advisorySkipReason(eligibility({ model: { ...model, format: 'safetensors' } })) || '', /GGUF/i);
  assert.match(advisorySkipReason(eligibility({ model: { ...model, exists: false } })) || '', /no longer present/i);
  assert.match(advisorySkipReason(eligibility({ model: { ...model, name: 'mmproj-model.gguf' } })) || '', /GGUF/i);
  assert.equal(modelKind({ ...model, name: 'exploration.gguf' }), 'model');
  assert.equal(modelKind({ ...model, name: 'model-00001-of-00002.gguf' }), 'model');
  assert.equal(modelKind({ ...model, name: 'model-00002-of-00002.gguf' }), 'extra-shard');
  assert.match(advisorySkipReason(eligibility({ nCtx: null })) || '', /n_ctx/i);
  assert.match(advisorySkipReason(eligibility({ nGpuLayers: NaN })) || '', /n_gpu_layers/i);
  assert.equal(isKnownInt(4096), true);
  assert.equal(isKnownInt(4.5), false);
  assert.equal(isKnownInt(null), false);
  assert.equal(advisoryPayload(eligibility({ nCtx: null })), null);
  assert.deepEqual(advisoryPayload(eligibility()), {
    model_path: model.path,
    n_ctx: 4096,
    n_gpu_layers: -1,
  });
});

// Contract shape and advisory within budget
await check('within-budget estimate labels advisory memory, free VRAM and headroom', async () => {
  const estimate = {
    status: 'advisory_within_reported_budget',
    reasons: [],
    components: { estimated_total_bytes: 10 * GiB, kv_cache_bytes: 2 * GiB, weight_proxy_bytes: 5 * GiB },
    free_vram_bytes: 16 * GiB,
    advisory_headroom_bytes: 6 * GiB,
    disclaimer: 'Advisory estimate only.',
  };
  const calls = installFetch(async () => response(200, estimate));
  const coordinator = new AdvisoryCoordinator();
  const states = [];
  coordinator.schedule(advisoryPayload(eligibility()), {
    onStart: () => states.push('start'),
    onSuccess: value => states.push(value),
    onError: error => states.push(error),
  }, 5);
  await wait(25);
  coordinator.cancel();
  assert.equal(calls.length, 1);
  assert.equal(calls[0].url, '/api/models/memory-estimate');
  assert.deepEqual(JSON.parse(calls[0].options.body), {
    model_path: model.path, n_ctx: 4096, n_gpu_layers: -1,
  });
  assert.equal(calls[0].options.method, 'POST');
  assert.equal(states[0], 'start');
  const display = advisoryDisplay(states[1]);
  assert.equal(display.statusLabel, 'Advisory within reported budget');
  assert.equal(display.headroomLabel, 'Projected headroom');
  assert.equal(display.headroomBytes, 6 * GiB);
  assert.equal(formatBinaryBytes(display.headroomBytes), '6.00 GiB');
  assert.equal(formatBinaryBytes(states[1].components.estimated_total_bytes), '10.00 GiB');
  assert.equal(formatBinaryBytes(states[1].free_vram_bytes), '16.00 GiB');
  assert.equal(formatBinaryBytes(states[1].components.kv_cache_bytes), '2.00 GiB');
});

// Insufficient memory shows projected shortage, not a file-size verdict
await check('insufficient_memory reports projected shortage in binary units', () => {
  const estimate = {
    status: 'insufficient_memory',
    reasons: [],
    components: { estimated_total_bytes: 13 * GiB, kv_cache_bytes: 3 * GiB },
    free_vram_bytes: 8 * GiB,
    advisory_headroom_bytes: -5 * GiB,
  };
  const display = advisoryDisplay(estimate);
  assert.equal(display.statusLabel, 'Projected shortage');
  assert.equal(display.headroomLabel, 'Projected shortage');
  assert.equal(formatBinaryBytes(display.headroomBytes), '5.00 GiB');
});

// Unknown estimates and missing hardware reasons
await check('unknown estimates and missing hardware produce clear reasons', () => {
  const unknown = {
    status: 'unknown',
    reasons: ['missing cache_type_k', 'partial GPU offload is unsupported'],
    components: { estimated_total_bytes: null, kv_cache_bytes: null },
    free_vram_bytes: null,
    advisory_headroom_bytes: null,
  };
  const display = advisoryDisplay(unknown, { vram: { available: false, detail: 'nvidia-smi unavailable' } });
  assert.equal(display.statusLabel, 'Advisory unknown');
  assert.equal(display.headroomLabel, null);
  assert.ok(display.reasons.includes('missing cache_type_k'));
  assert.ok(display.reasons.includes('partial GPU offload is unsupported'));
  assert.ok(display.reasons.includes('nvidia-smi unavailable'));
  const noHardware = advisoryReasons({ ...unknown, reasons: [] }, null);
  assert.ok(noHardware.some(reason => /Free VRAM is unavailable/i.test(reason)));
  assert.ok(noHardware.some(reason => /KV cache size is unknown/i.test(reason)));
  const emptyReasons = advisoryReasons({ ...unknown, reasons: [] }, { vram: { available: true } });
  assert.ok(emptyReasons.some(reason => /Free VRAM is unavailable/i.test(reason)));
  const generic = advisoryReasons({ ...unknown, reasons: [], free_vram_bytes: 8 * GiB }, { vram: { available: true } });
  assert.ok(generic.some(reason => /runtime settings/i.test(reason)));
  assert.equal(generic.length, 1, 'generic reason avoids duplicate cache explanation');
});

// Missing endpoint and network failure
await check('missing endpoint and network errors are explained', async () => {
  assert.match(describeAdvisoryError(Object.assign(new Error('Not Found'), { status: 404 })), /endpoint is unavailable/i);
  assert.match(describeAdvisoryError(Object.assign(new Error('Model is not in discovered model records'), { status: 404 })), /not in discovered model records/i);
  assert.match(describeAdvisoryError(new TypeError('Failed to fetch')), /Cannot reach/i);
  assert.match(describeAdvisoryError(Object.assign(new Error('boom'), { status: 500 })), /server error/i);
  const calls = installFetch(async () => response(404, { detail: 'Not Found' }));
  const coordinator = new AdvisoryCoordinator();
  let error = null;
  coordinator.schedule(advisoryPayload(eligibility()), {
    onStart: () => {},
    onSuccess: () => {},
    onError: e => { error = describeAdvisoryError(e); },
  }, 5);
  await wait(25);
  coordinator.cancel();
  assert.equal(calls.length, 1);
  assert.match(error || '', /endpoint is unavailable/i);
});

// Debounce coalesces rapid input changes
await check('debounce coalesces rapid changes into one request', async () => {
  const calls = installFetch(async () => response(200, {
    status: 'unknown',
    reasons: ['missing runtime_overhead_bytes'],
    components: { estimated_total_bytes: null, kv_cache_bytes: null },
    free_vram_bytes: null,
    advisory_headroom_bytes: null,
  }));
  const coordinator = new AdvisoryCoordinator();
  for (const nCtx of [2048, 4096, 8192]) {
    coordinator.schedule(advisoryPayload(eligibility({ nCtx })), {
      onStart: () => {}, onSuccess: () => {}, onError: () => {},
    }, 20);
  }
  await wait(50);
  coordinator.cancel();
  assert.equal(calls.length, 1);
  assert.equal(JSON.parse(calls[0].options.body).n_ctx, 8192);
});

// Stale responses ignored
await check('stale responses are ignored after a newer request', async () => {
  let resolveFirst;
  const firstPending = new Promise(resolve => { resolveFirst = resolve; });
  const calls = installFetch(async (_url, options, index) => {
    if (index === 1) return firstPending;
    return response(200, {
      status: 'advisory_within_reported_budget',
      reasons: [],
      components: { estimated_total_bytes: 9 * GiB, kv_cache_bytes: 1 * GiB },
      free_vram_bytes: 12 * GiB,
      advisory_headroom_bytes: 3 * GiB,
    });
  });
  const coordinator = new AdvisoryCoordinator();
  let last = null;
  const handlers = {
    onStart: () => {},
    onSuccess: value => { last = value; },
    onError: () => {},
  };
  coordinator.schedule(advisoryPayload(eligibility({ nCtx: 2048 })), handlers, 5);
  await wait(20);
  assert.equal(calls.length, 1);
  coordinator.schedule(advisoryPayload(eligibility({ nCtx: 8192 })), handlers, 5);
  await wait(20);
  assert.equal(calls.length, 2);
  assert.equal(last.advisory_headroom_bytes, 3 * GiB);
  assert.equal(JSON.parse(calls[1].options.body).n_ctx, 8192);
  resolveFirst(response(200, {
    status: 'insufficient_memory',
    reasons: [],
    components: { estimated_total_bytes: 20 * GiB, kv_cache_bytes: 4 * GiB },
    free_vram_bytes: 8 * GiB,
    advisory_headroom_bytes: -12 * GiB,
  }));
  await wait(20);
  coordinator.cancel();
  assert.equal(last.advisory_headroom_bytes, 3 * GiB, 'stale response must not overwrite newer result');
  assert.equal(calls.length, 2, 'advisory must never trigger a model load');
});

// Picker source invariants
await check('picker never renders a file-size fit verdict and preserves explicit load', () => {
  const picker = readFileSync('src/components/ModelPicker.tsx', 'utf8');
  assert.ok(!/fitLabel\(/.test(picker), 'file-size fit badge removed');
  assert.ok(!/fit-badge \$\{model\.fit/.test(picker), 'file-size fit badge removed');
  assert.ok(/File size is a weight proxy only, not a fit verdict/.test(picker));
  assert.ok(/onClick=\{onLoad\}/.test(picker), 'explicit Load button preserved');
  assert.ok(!/onLoad\(\)/.test(picker.replace(/onLoad=\{\(\) => void handleLoadModel\(\)\}/g, '')), 'no automatic load call');
  assert.ok(ADVISORY_DEBOUNCE_MS > 0);
});

// Shared settings contract: exact byte conversion and dirty-only patches
const settingsBundle = await build({
  entryPoints: ['src/lib/settingsAssumptions.ts'],
  bundle: true,
  format: 'esm',
  platform: 'node',
  write: false,
  logLevel: 'silent',
});
const settingsLib = await import(
  `data:text/javascript;base64,${Buffer.from(settingsBundle.outputFiles[0].text).toString('base64')}`
);
const {
  ADVISORY_CACHE_TYPES,
  MIB_BYTES,
  UNSET,
  buildAdvisoryPatch,
  draftsFromSettings,
  formatBytesAsMib,
  parseMibToBytes,
} = settingsLib;

const UNSET_SETTINGS = {
  hf_opt_in: false,
  file_tools_enabled: false,
  vllm_opt_in: false,
  setup_complete: false,
  skill_router_enabled: true,
  memory_estimate_cache_type_k: null,
  memory_estimate_cache_type_v: null,
  memory_estimate_runtime_overhead_bytes: null,
  memory_estimate_reserve_bytes: null,
};

await check('MiB fields convert to exact bytes and distinguish blank from zero', () => {
  assert.deepEqual([...ADVISORY_CACHE_TYPES], ['f16', 'bf16', 'f32', 'q8_0', 'q4_0']);
  assert.equal(MIB_BYTES, 1048576);
  assert.equal(formatBytesAsMib(null), '');
  assert.equal(formatBytesAsMib(undefined), '');
  assert.equal(formatBytesAsMib(0), '0');
  assert.equal(formatBytesAsMib(256 * MiB), '256');
  const oddBytes = 256 * MiB + 1;
  const exactMib = formatBytesAsMib(oddBytes);
  assert.equal(exactMib, '256.00000095367431640625');
  assert.deepEqual(parseMibToBytes(exactMib), { ok: true, bytes: oddBytes });
  assert.equal(formatBytesAsMib(Number.MAX_SAFE_INTEGER), '8589934591.99999904632568359375');
  assert.deepEqual(parseMibToBytes(formatBytesAsMib(Number.MAX_SAFE_INTEGER)), {
    ok: true, bytes: Number.MAX_SAFE_INTEGER,
  });
  assert.deepEqual(parseMibToBytes(''), { ok: true, bytes: null });
  assert.deepEqual(parseMibToBytes('  '), { ok: true, bytes: null });
  assert.deepEqual(parseMibToBytes('0'), { ok: true, bytes: 0 });
  assert.deepEqual(parseMibToBytes('0.00000095367431640625'), { ok: true, bytes: 1 });
  for (const bad of ['-1', '1e3', 'abc', '0.1', '1.00000000000000000001', '9000000000']) {
    assert.equal(parseMibToBytes(bad).ok, false, `expected rejection for ${bad}`);
  }
});

await check('dirty-only patch preserves untouched byte precision and clears explicit nulls', () => {
  const stored = {
    ...UNSET_SETTINGS,
    memory_estimate_cache_type_k: 'f16',
    memory_estimate_runtime_overhead_bytes: 256 * MiB + 1,
  };
  const drafts = draftsFromSettings(stored);
  assert.equal(drafts.memory_estimate_cache_type_k, 'f16');
  assert.equal(drafts.memory_estimate_cache_type_v, UNSET);
  assert.equal(drafts.memory_estimate_runtime_overhead_bytes, '256.00000095367431640625');
  assert.equal(drafts.memory_estimate_reserve_bytes, '');

  const edited = { ...drafts, memory_estimate_cache_type_v: 'bf16', memory_estimate_reserve_bytes: '0' };
  const { patch, errors } = buildAdvisoryPatch(edited, {
    memory_estimate_cache_type_v: true,
    memory_estimate_reserve_bytes: true,
  });
  assert.deepEqual(errors, {});
  assert.deepEqual(patch, {
    memory_estimate_cache_type_v: 'bf16',
    memory_estimate_reserve_bytes: 0,
  }, 'untouched exact-byte overhead and cache_type_k are omitted');

  const cleared = buildAdvisoryPatch(
    { ...drafts, memory_estimate_cache_type_k: UNSET, memory_estimate_runtime_overhead_bytes: '' },
    { memory_estimate_cache_type_k: true, memory_estimate_runtime_overhead_bytes: true },
  );
  assert.deepEqual(cleared.errors, {});
  assert.deepEqual(cleared.patch, {
    memory_estimate_cache_type_k: null,
    memory_estimate_runtime_overhead_bytes: null,
  });

  const invalid = buildAdvisoryPatch(
    { ...drafts, memory_estimate_cache_type_v: 'q4_1', memory_estimate_reserve_bytes: '-5' },
    { memory_estimate_cache_type_v: true, memory_estimate_reserve_bytes: true },
  );
  assert.equal(invalid.patch.memory_estimate_cache_type_v, undefined);
  assert.equal(invalid.patch.memory_estimate_reserve_bytes, undefined);
  assert.match(invalid.errors.memory_estimate_cache_type_v, /f16, bf16, f32, q8_0, q4_0/);
  assert.match(invalid.errors.memory_estimate_reserve_bytes, /nonnegative decimal/i);
});

// Hook harness: a minimal React hooks runtime so useMemoryEstimate can be
// driven deterministically without a DOM or live backend.
const REACT_STUB = `
  let idx = 0, states = [], refs = [], effects = [], pending = [];
  export function __reset() { idx = 0; }
  export function useState(init) {
    const i = idx++;
    if (!(i in states)) states[i] = typeof init === 'function' ? init() : init;
    return [states[i], value => { states[i] = typeof value === 'function' ? value(states[i]) : value; }];
  }
  export function useRef(init) {
    const i = idx++;
    if (!(i in refs)) refs[i] = { current: init };
    return refs[i];
  }
  export function useEffect(fn, deps) {
    const i = idx++;
    const prev = effects[i];
    const changed = !prev || !deps || !prev.deps || deps.length !== prev.deps.length
      || deps.some((d, j) => !Object.is(d, prev.deps[j]));
    if (changed) pending.push({ i, fn, deps });
  }
  export function __run() {
    idx = 0;
    const list = pending; pending = [];
    for (const { i, fn, deps } of list) {
      effects[i] && effects[i].cleanup && effects[i].cleanup();
      effects[i] = { deps, cleanup: fn() };
    }
  }
  export function __state() { return states; }
`;
const hookBundle = await build({
  stdin: {
    contents: `
      export { useMemoryEstimate } from './src/hooks/useMemoryEstimate';
      export { __reset, __run, __state } from 'react-stub';
    `,
    resolveDir: process.cwd(),
    loader: 'ts',
  },
  bundle: true,
  format: 'esm',
  platform: 'node',
  write: false,
  logLevel: 'silent',
  plugins: [{
    name: 'react-stub',
    setup(b) {
      b.onResolve({ filter: /^react$|^react-stub$/ }, () => ({ path: 'react-stub', namespace: 'stub' }));
      b.onLoad({ filter: /.*/, namespace: 'stub' }, () => ({ contents: REACT_STUB, loader: 'js' }));
    },
  }],
});
const hookLib = await import(
  `data:text/javascript;base64,${Buffer.from(hookBundle.outputFiles[0].text).toString('base64')}`
);

function makePublicServer() {
  let settings = { ...UNSET_SETTINGS };
  let resident = false;
  let settingsFailures = 0;
  return {
    setResident(value) { resident = value; },
    failNextSettingsSave() { settingsFailures += 1; },
    currentSettings() { return { ...settings }; },
    async handler(url, options) {
      if (url === '/api/settings' && (!options?.method || options.method === 'GET')) {
        return response(200, { ...settings });
      }
      if (url === '/api/settings' && options.method === 'POST') {
        if (settingsFailures > 0) {
          settingsFailures -= 1;
          return response(500, { detail: 'database locked' });
        }
        const patch = JSON.parse(options.body);
        for (const [key, value] of Object.entries(patch)) {
          if (key in settings) settings[key] = value;
        }
        return response(200, { ...settings });
      }
      if (url === '/api/models/memory-estimate' && options.method === 'POST') {
        const payload = JSON.parse(options.body);
        const reasons = [];
        if (settings.memory_estimate_cache_type_k === null) reasons.push('cache_type_k is unavailable');
        if (settings.memory_estimate_cache_type_v === null) reasons.push('cache_type_v is unavailable');
        if (settings.memory_estimate_runtime_overhead_bytes === null) reasons.push('runtime_overhead_bytes is unavailable');
        if (settings.memory_estimate_reserve_bytes === null) reasons.push('reserve_bytes is unavailable');
        if (resident) reasons.push('A resident model affects free VRAM. Headroom requires an unloaded baseline.');
        if (reasons.length > 0) {
          return response(200, {
            status: 'unknown', reasons,
            components: { estimated_total_bytes: null, kv_cache_bytes: null, weight_proxy_bytes: 5 * GiB },
            free_vram_bytes: 16 * GiB, advisory_headroom_bytes: null,
            assumptions: [], disclaimer: 'Advisory estimate only.',
          });
        }
        return response(200, {
          status: 'advisory_within_reported_budget', reasons: [],
          components: {
            estimated_total_bytes: 10 * GiB, kv_cache_bytes: 2 * GiB, weight_proxy_bytes: 5 * GiB,
            runtime_overhead_bytes: settings.memory_estimate_runtime_overhead_bytes,
            reserve_bytes: settings.memory_estimate_reserve_bytes,
          },
          free_vram_bytes: 16 * GiB, advisory_headroom_bytes: 6 * GiB,
          traced: {
            cache_type_k: settings.memory_estimate_cache_type_k,
            cache_type_v: settings.memory_estimate_cache_type_v,
            runtime_overhead_bytes: settings.memory_estimate_runtime_overhead_bytes,
            reserve_bytes: settings.memory_estimate_reserve_bytes,
            n_parallel: 1,
          },
          assumptions: ['single standard dense GGUF model with full GPU offload'],
          disclaimer: 'Advisory estimate only.',
        });
      }
      return response(404, { detail: `unexpected ${options?.method || 'GET'} ${url}` });
    },
  };
}

await check('mocked public settings and estimates refresh on settings, resident load and unload', async () => {
  const server = makePublicServer();
  const calls = installFetch(server.handler);
  const initial = await (await fetch('/api/settings')).json();
  assert.deepEqual(Object.keys(initial).filter(k => k.startsWith('memory_estimate_')), [
    'memory_estimate_cache_type_k',
    'memory_estimate_cache_type_v',
    'memory_estimate_runtime_overhead_bytes',
    'memory_estimate_reserve_bytes',
  ]);
  assert.deepEqual(initial.memory_estimate_runtime_overhead_bytes, null);

  const render = (refreshKey) => {
    hookLib.__reset();
    hookLib.useMemoryEstimate({
      model, nCtx: 4096, nGpuLayers: -1, attachedAdapters: [], refreshKey, enabled: true,
    });
    hookLib.__run();
    return hookLib.__state()[0];
  };

  // Unset assumptions -> unknown estimate, no headroom.
  let state = render(0);
  assert.equal(state.loading, true);
  assert.equal(state.estimate, null, 'no numeric verdict before the first response');
  await wait(ADVISORY_DEBOUNCE_MS + 40);
  state = hookLib.__state()[0];
  assert.equal(state.estimate.status, 'unknown');
  assert.equal(state.estimate.advisory_headroom_bytes, null);
  assert.ok(state.estimate.reasons.some(r => /cache_type_k/.test(r)));

  // Failed save preserves settings and dirty drafts remain reusable.
  const drafts = {
    ...draftsFromSettings(initial),
    memory_estimate_cache_type_k: 'f16',
    memory_estimate_cache_type_v: 'q8_0',
    memory_estimate_runtime_overhead_bytes: '256',
    memory_estimate_reserve_bytes: '0',
  };
  const dirty = {
    memory_estimate_cache_type_k: true,
    memory_estimate_cache_type_v: true,
    memory_estimate_runtime_overhead_bytes: true,
    memory_estimate_reserve_bytes: true,
  };
  const { patch } = buildAdvisoryPatch(drafts, dirty);
  assert.deepEqual(patch, {
    memory_estimate_cache_type_k: 'f16',
    memory_estimate_cache_type_v: 'q8_0',
    memory_estimate_runtime_overhead_bytes: 256 * MiB,
    memory_estimate_reserve_bytes: 0,
  });
  server.failNextSettingsSave();
  const failed = await fetch('/api/settings', { method: 'POST', body: JSON.stringify(patch) });
  assert.equal(failed.status, 500);
  assert.equal(server.currentSettings().memory_estimate_cache_type_k, null);
  assert.deepEqual(buildAdvisoryPatch(drafts, dirty).patch, patch, 'dirty drafts survive a failed save');

  // Successful settings save -> refreshKey changes while path/config stay identical.
  const saved = await fetch('/api/settings', { method: 'POST', body: JSON.stringify(patch) });
  assert.equal(saved.status, 200);
  state = render(1);
  assert.equal(state.loading, true);
  assert.equal(state.estimate, null, 'stale numeric verdict cleared immediately on refresh');
  await wait(ADVISORY_DEBOUNCE_MS + 40);
  state = hookLib.__state()[0];
  assert.equal(state.estimate.status, 'advisory_within_reported_budget');
  assert.equal(state.estimate.advisory_headroom_bytes, 6 * GiB);
  assert.equal(state.estimate.traced.cache_type_v, 'q8_0');
  assert.equal(state.estimate.traced.reserve_bytes, 0);

  // Load a resident model (same path and config) -> headroom withheld.
  server.setResident(true);
  state = render(2);
  assert.equal(state.loading, true);
  assert.equal(state.estimate, null, 'numeric headroom cleared when model becomes resident');
  await wait(ADVISORY_DEBOUNCE_MS + 40);
  state = hookLib.__state()[0];
  assert.equal(state.estimate.status, 'unknown');
  assert.equal(state.estimate.advisory_headroom_bytes, null);
  assert.equal(isResidentModelBlocked(state.estimate), true);

  // Unload -> numeric verdict restored without changing path or config.
  server.setResident(false);
  state = render(3);
  assert.equal(state.loading, true);
  assert.equal(state.estimate, null);
  await wait(ADVISORY_DEBOUNCE_MS + 40);
  state = hookLib.__state()[0];
  assert.equal(state.estimate.status, 'advisory_within_reported_budget');
  assert.equal(state.estimate.advisory_headroom_bytes, 6 * GiB);

  const estimateCalls = calls.filter(call => call.url === '/api/models/memory-estimate');
  assert.equal(estimateCalls.length, 4);
  for (const call of estimateCalls) {
    assert.deepEqual(JSON.parse(call.options.body), { model_path: model.path, n_ctx: 4096, n_gpu_layers: -1 });
  }
});

await check('UI wiring matches load path, explains assumptions and resident model', () => {
  const app = readFileSync('src/App.tsx', 'utf8');
  assert.ok(/const loadTargetPath = config\.model_path\.trim\(\) \|\| selectedModel\?\.path \|\| null;/.test(app));
  assert.ok(/const modelPath = loadTargetPath;/.test(app), 'Load uses the shared target path');
  assert.ok(/selectedPath=\{loadTargetPath \?\? undefined\}/.test(app), 'advisory uses the same target path');
  assert.ok(/refreshKey=\{advisoryRefreshKey\}/.test(app));
  assert.ok(/onSettingsChanged=\{refreshRuntime\}/.test(app));
  assert.ok(/bumpAdvisory\(\);/.test(app), 'refresh is bumped on settings and inference status changes');
  assert.ok(/bumpAdvisory\(\);[\s\S]*bumpAdvisory\(\);[\s\S]*bumpAdvisory\(\);/.test(app), 'settings, load and unload bump refresh');

  const settingsPanel = readFileSync('src/components/SettingsPanel.tsx', 'utf8');
  assert.ok(/Advisory assumptions only/.test(settingsPanel));
  assert.ok(/never change model launch settings/.test(settingsPanel));
  assert.ok(/resident in VRAM/.test(settingsPanel));
  assert.ok(/onSettingsChanged\?\.\(\)/.test(settingsPanel), 'successful save refreshes advisory');
  assert.ok(/Keep dirty drafts and errors intact/.test(settingsPanel), 'failed save preserves dirty work');
  assert.ok(/ADVISORY_CACHE_TYPES\.map/.test(settingsPanel));
  assert.ok(/placeholder="Unset \(blank\)"/.test(settingsPanel));

  const hook = readFileSync('src/hooks/useMemoryEstimate.ts', 'utf8');
  assert.ok(/refreshKey/.test(hook));
  assert.ok(/setState\(\{ estimate: null, loading: true, skipReason: null, error: null \}\);/.test(hook));

  const picker = readFileSync('src/components/ModelPicker.tsx', 'utf8');
  assert.ok(/ADVISORY_ASSUMPTIONS_NOTE/.test(picker));
  assert.ok(/RESIDENT_MODEL_NOTE/.test(picker));
});

console.log(`\n${passed} mocked-state checks passed`);
