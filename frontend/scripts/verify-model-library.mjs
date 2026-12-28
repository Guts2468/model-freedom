import assert from 'node:assert/strict';
import { build } from 'esbuild';

const result = await build({
  entryPoints: ['src/lib/modelLibrary.ts'], platform: 'node', format: 'esm', bundle: true, write: false,
});
const lib = await import('data:text/javascript;base64,' + Buffer.from(result.outputFiles[0].contents).toString('base64'));
let passed = 0;
function check(name, run) {
  run();
  console.log('PASS', name);
  passed++;
}

const model = { name: 'B', path: '/first/b.gguf', size_bytes: 99, current_size_bytes: 20,
  format: 'gguf', modified_at: 3, metadata: { architecture: 'Qwen', quantization: 'Q4_K_M' } };
const records = [model, { ...model, name: 'A', path: '/second/a.bin', format: 'pytorch',
  current_size_bytes: 40, modified_at: 1 }, { ...model, name: 'C', path: '/lost/c.gguf',
  inventory_status: 'missing', current_size_bytes: null, modified_at: 2 }];
const names = overrides => lib.filterAndSortModels(records, {
  query: '', status: 'all', format: 'all', sortBy: 'name', direction: 'asc', ...overrides,
}).map(row => row.name);

check('current logical sizes omit missing paths and report uncertainty', () => {
  const summary = lib.getLogicalSizeSummary([...records, { ...model, current_size_bytes: null },
    { ...model, current_size_bytes: undefined }, { ...model, inventory_status: 'unavailable' }]);
  assert.equal(summary.totalBytes, 159);
  assert.equal(summary.unknownCount, 1);
  assert.match(lib.formatByteSize(1024 ** 3), /GiB/);
});
check('search combines path, architecture and quantization', () => {
  assert.deepEqual(names({ query: 'first QWEN q4' }), ['B']);
  assert.deepEqual(names({ status: 'missing', format: 'gguf' }), ['C']);
  assert.deepEqual(names({ format: 'pytorch' }), ['A']);
});
check('sort uses current size, name and date without mutating source', () => {
  assert.deepEqual(names({}), ['A', 'B', 'C']);
  assert.deepEqual(names({ sortBy: 'size', status: 'present' }), ['B', 'A']);
  assert.deepEqual(names({ sortBy: 'date', direction: 'desc' }), ['B', 'C', 'A']);
  assert.equal(records[0].name, 'B');
});
check('explicit null size is unknown, absent falls back, and unknown sorts last both ways', () => {
  const base = { format: 'gguf', modified_at: 3, metadata: {} };
  const unknown = { ...base, name: 'Unknown', path: '/unknown.gguf', size_bytes: 10, current_size_bytes: null };
  const fallback = { ...base, name: 'Fallback', path: '/fallback.gguf', size_bytes: 150, current_size_bytes: undefined };
  const small = { ...base, name: 'Small', path: '/small.gguf', size_bytes: 999, current_size_bytes: 20 };
  const large = { ...base, name: 'Large', path: '/large.gguf', size_bytes: 5, current_size_bytes: 100 };
  const list = [unknown, large, fallback, small];
  const bySize = direction => lib.filterAndSortModels(list, {
    query: '', status: 'all', format: 'all', sortBy: 'size', direction,
  }).map(row => row.name);
  assert.equal(lib.getDisplaySizeBytes(unknown), null);
  assert.equal(lib.getDisplaySizeBytes(fallback), 150);
  assert.deepEqual(bySize('asc'), ['Small', 'Large', 'Fallback', 'Unknown']);
  assert.deepEqual(bySize('desc'), ['Fallback', 'Large', 'Small', 'Unknown']);
});
check('digest comparisons require a complete expected value', () => {
  const hex = 'ab'.repeat(32);
  for (const [expected, actual, state] of [['', hex, 'empty'], ['xyz', hex, 'invalid'],
    [hex, null, 'pending'], [hex.toUpperCase(), hex, 'match'], [hex, '0'.repeat(64), 'mismatch']]) {
    assert.equal(lib.compareExpectedDigest(expected, actual), state);
  }
});
console.log(passed + ' library checks passed');
