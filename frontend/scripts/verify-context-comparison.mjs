/**
 * Mocked-state verification for contextComparison.
 * No backend, network, or model files are used.
 * Run: node scripts/verify-context-comparison.mjs
 */
import assert from 'node:assert/strict';
import { build } from 'esbuild';

const bundled = await build({
  entryPoints: ['src/lib/contextComparison.ts'],
  bundle: true,
  format: 'esm',
  platform: 'node',
  write: false,
  logLevel: 'silent',
});
const { contextComparison, contextRecommendation } = await import(
  `data:text/javascript;base64,${Buffer.from(bundled.outputFiles[0].text).toString('base64')}`
);

const GiB = 1024 ** 3;
const MiB = 1024 ** 2;

function estimate(overrides = {}) {
  return {
    status: 'advisory_within_reported_budget',
    reasons: [],
    components: {
      estimated_total_bytes: 10 * GiB,
      kv_cache_bytes: 2 * GiB,
    },
    free_vram_bytes: 16 * GiB,
    advisory_headroom_bytes: 6 * GiB,
    allocated_kv_tokens: 8192,
    traced: { n_ctx: 8192 },
    ...overrides,
  };
}

let passed = 0;
function check(name, fn) {
  fn();
  passed += 1;
  console.log(`PASS ${name}`);
}

check('halves and quarters scale KV linearly and hold non-KV and free VRAM fixed', () => {
  const result = contextComparison(estimate());
  assert.deepEqual(result, [
    { tokens: 4096, kvBytes: 1 * GiB, headroomBytes: 7 * GiB },
    { tokens: 2048, kvBytes: 512 * MiB, headroomBytes: 7680 * MiB },
  ]);
  assert.ok(result[0].tokens > result[1].tokens, 'descending order');
  assert.ok(result.every(point => point.tokens < 8192), 'never returns the full or larger context');
});

check('only contexts at or above the editor minimum are returned', () => {
  for (const [n, expected] of [[512, [256, 128]], [256, [128]], [128, []]]) {
    const sample = estimate({ allocated_kv_tokens: n, traced: { n_ctx: n } });
    assert.deepEqual(contextComparison(sample).map(point => point.tokens), expected);
  }
});

check('odd and non-quarter contexts never produce fractional contexts', () => {
  const perToken = 4096;
  const makeOdd = nCtx => {
    const kv = nCtx * perToken;
    const total = kv + 2 * GiB;
    const free = total + 1 * GiB;
    return estimate({
      allocated_kv_tokens: nCtx,
      traced: { n_ctx: nCtx },
      components: { estimated_total_bytes: total, kv_cache_bytes: kv },
      free_vram_bytes: free,
      advisory_headroom_bytes: 1 * GiB,
    });
  };

  const n2050 = makeOdd(2050);
  const result = contextComparison(n2050);
  assert.deepEqual(result.map(point => point.tokens), [1025], 'half is exact, quarter is fractional');
  assert.equal(result[0].kvBytes, 1025 * perToken);
  assert.equal(result[0].headroomBytes, 1 * GiB + 1025 * perToken);

  const n2046 = makeOdd(2046);
  assert.deepEqual(contextComparison(n2046).map(point => point.tokens), [1023]);

  assert.deepEqual(contextComparison(makeOdd(4095)), [], 'odd context has no exact half or quarter');
});

check('zero free VRAM is valid and still yields comparisons', () => {
  const zeroFree = estimate({
    status: 'insufficient_memory',
    free_vram_bytes: 0,
    advisory_headroom_bytes: -10 * GiB,
  });
  const result = contextComparison(zeroFree);
  assert.deepEqual(result, [
    { tokens: 4096, kvBytes: 1 * GiB, headroomBytes: -9 * GiB },
    { tokens: 2048, kvBytes: 512 * MiB, headroomBytes: -8704 * MiB },
  ]);
});

check('a shortage can become positive at smaller contexts', () => {
  const shortage = estimate({
    status: 'insufficient_memory',
    free_vram_bytes: 9 * GiB,
    advisory_headroom_bytes: -1 * GiB,
  });
  const result = contextComparison(shortage);
  assert.deepEqual(result, [
    { tokens: 4096, kvBytes: 1 * GiB, headroomBytes: 0 },
    { tokens: 2048, kvBytes: 512 * MiB, headroomBytes: 512 * MiB },
  ]);
  assert.equal(result[0].headroomBytes, 0);
  assert.ok(result[1].headroomBytes > 0, 'shortage becomes positive');
});

check('zero headroom within budget is consistent and valid', () => {
  const breakEven = estimate({
    free_vram_bytes: 10 * GiB,
    advisory_headroom_bytes: 0,
  });
  assert.deepEqual(contextComparison(breakEven), [
    { tokens: 4096, kvBytes: 1 * GiB, headroomBytes: 1 * GiB },
    { tokens: 2048, kvBytes: 512 * MiB, headroomBytes: 1536 * MiB },
  ]);
});

check('rejects inconsistent allocations, accounting, and statuses', () => {
  // Shared KV pool must match traced.n_ctx.
  assert.deepEqual(contextComparison(estimate({ allocated_kv_tokens: 4096 })), []);
  assert.deepEqual(contextComparison(estimate({ allocated_kv_tokens: 16384 })), []);

  // Non-integer bytes per token is ambiguous.
  const fractionalRate = estimate({
    components: { estimated_total_bytes: 10 * GiB, kv_cache_bytes: 2 * GiB + 1 },
  });
  assert.deepEqual(contextComparison(fractionalRate), []);

  // Headroom must equal free - total.
  assert.deepEqual(contextComparison(estimate({ advisory_headroom_bytes: 6 * GiB + 1 })), []);
  assert.deepEqual(contextComparison(estimate({
    free_vram_bytes: 17 * GiB,
    advisory_headroom_bytes: 6 * GiB,
  })), []);

  // Status must agree with headroom sign.
  assert.deepEqual(contextComparison(estimate({ status: 'insufficient_memory' })), []);
  assert.deepEqual(contextComparison(estimate({
    status: 'advisory_within_reported_budget',
    free_vram_bytes: 9 * GiB,
    advisory_headroom_bytes: -1 * GiB,
  })), []);

  // Non-KV memory must be nonnegative.
  assert.deepEqual(contextComparison(estimate({
    components: { estimated_total_bytes: 10 * GiB, kv_cache_bytes: 11 * GiB },
  })), []);
});

check('rejects unknown, invalid, non-integer, unsafe, and non-numeric inputs', () => {
  assert.deepEqual(contextComparison(estimate({ status: 'unknown' })), []);
  assert.deepEqual(contextComparison(estimate({ traced: null })), []);
  assert.deepEqual(contextComparison(estimate({ traced: {} })), []);
  assert.deepEqual(contextComparison(null), []);
  assert.deepEqual(contextComparison(undefined), []);

  for (const [label, overrides] of [
    ['allocated_kv_tokens null', { allocated_kv_tokens: null }],
    ['allocated_kv_tokens undefined', { allocated_kv_tokens: undefined }],
    ['allocated_kv_tokens zero', { allocated_kv_tokens: 0 }],
    ['free_vram_bytes null', { free_vram_bytes: null }],
    ['free_vram_bytes undefined', { free_vram_bytes: undefined }],
    ['free_vram_bytes NaN', { free_vram_bytes: NaN }],
    ['free_vram_bytes Infinity', { free_vram_bytes: Infinity }],
    ['free_vram_bytes negative', {
      free_vram_bytes: -1,
      advisory_headroom_bytes: -1 - 10 * GiB,
      status: 'insufficient_memory',
    }],
    ['free_vram_bytes fractional', { free_vram_bytes: 16 * GiB + 0.5 }],
    ['advisory_headroom_bytes null', { advisory_headroom_bytes: null }],
    ['advisory_headroom_bytes NaN', { advisory_headroom_bytes: NaN }],
    ['traced.n_ctx null', { traced: { n_ctx: null } }],
    ['traced.n_ctx fractional', { traced: { n_ctx: 8192.5 } }],
    ['traced.n_ctx negative', { traced: { n_ctx: -8192 }, allocated_kv_tokens: -8192 }],
    ['traced.n_ctx unsafe', { traced: { n_ctx: Number.MAX_SAFE_INTEGER + 2 } }],
    ['kv_cache_bytes null', { components: { estimated_total_bytes: 10 * GiB, kv_cache_bytes: null } }],
    ['kv_cache_bytes zero', { components: { estimated_total_bytes: 10 * GiB, kv_cache_bytes: 0 } }],
    ['kv_cache_bytes fractional', {
      components: { estimated_total_bytes: 10 * GiB, kv_cache_bytes: 2 * GiB + 0.5 },
    }],
    ['kv_cache_bytes unsafe', {
      components: { estimated_total_bytes: 2 ** 53, kv_cache_bytes: 2 ** 53 },
      free_vram_bytes: 2 ** 53,
      advisory_headroom_bytes: 0,
    }],
    ['estimated_total_bytes null', {
      components: { estimated_total_bytes: null, kv_cache_bytes: 2 * GiB },
    }],
    ['estimated_total_bytes NaN', {
      components: { estimated_total_bytes: NaN, kv_cache_bytes: 2 * GiB },
    }],
    ['estimated_total_bytes zero', {
      components: { estimated_total_bytes: 0, kv_cache_bytes: 0 },
    }],
    ['components missing', { components: undefined }],
  ]) {
    assert.deepEqual(contextComparison(estimate(overrides)), [], `expected rejection: ${label}`);
  }
});

check('shortage guidance uses only validated comparisons and distinguishes zero', () => {
  const short = bytes => estimate({
    status: 'insufficient_memory', free_vram_bytes: 10 * GiB - bytes, advisory_headroom_bytes: -bytes,
  });
  assert.match(contextRecommendation(short(MiB)), /Try 4,096 tokens/);
  assert.match(contextRecommendation(short(GiB)), /Try 2,048 tokens/);
  assert.match(contextRecommendation(short(1.5 * GiB)), /headroom is zero/);
  assert.match(contextRecommendation(short(2 * GiB)), /512.00 MiB short/);
  assert.equal(contextRecommendation({ ...short(GiB), allocated_kv_tokens: 0 }), null);
  assert.equal(contextRecommendation(estimate()), null);
});

check('unknown guidance points to relevant actions without inventing values', () => {
  const unknown = reasons => contextRecommendation(estimate({ status: 'unknown', reasons }));
  assert.match(unknown(['memory_estimate_cache_type_k is unset']), /Settings/);
  assert.match(unknown(['free VRAM is unavailable']), /device monitor/);
  assert.match(unknown(['unsupported architecture']), /compatibility/);
  assert.match(unknown(["unsupported cache format: iq4"]), /Settings/);
  assert.doesNotMatch(unknown(["unsupported cache format: iq4"]), /compatibility/);
  assert.doesNotMatch(unknown(['missing geometry']), /Settings/);
  assert.equal(unknown(['A resident model affects free VRAM']), null);
  assert.doesNotMatch(unknown([null, 7]), /[0-9]/);
});

console.log(`\n${passed} mocked-state checks passed`);
