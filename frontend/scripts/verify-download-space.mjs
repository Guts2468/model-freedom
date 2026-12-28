/**
 * Pure verification for Hub download-space planning.
 * No backend, network, browser, or model files are used.
 * Run: node scripts/verify-download-space.mjs
 */
import assert from 'node:assert/strict';
import { build } from 'esbuild';

const result = await build({
  entryPoints: ['src/lib/downloadSpace.ts'],
  platform: 'node',
  format: 'esm',
  bundle: true,
  write: false,
  logLevel: 'silent',
});
const lib = await import(
  'data:text/javascript;base64,' + Buffer.from(result.outputFiles[0].contents).toString('base64')
);

const GiB = 1024 ** 3;
const HEX = 'ab'.repeat(32);
let passed = 0;
function check(name, run) {
  run();
  console.log('PASS', name);
  passed++;
}

check('available bytes drive projections when the field is present', () => {
  const snapshot = lib.managedSpaceSnapshot(100 * GiB, 60 * GiB);
  assert.equal(snapshot.status, 'known');
  assert.equal(snapshot.source, 'available');
  assert.equal(snapshot.rawFreeBytes, 100 * GiB);
  assert.equal(snapshot.availableBytes, 60 * GiB);
  assert.match(snapshot.rawText, /Free on disk.*100\.00 GiB/);
  assert.match(snapshot.availableText, /Available.*60\.00 GiB/);
  assert.doesNotMatch(snapshot.availableText, /reservations unknown/i);
  assert.equal(lib.variantSpaceProjection(snapshot.availableBytes, 70 * GiB).canDownload, false);
  assert.equal(lib.variantSpaceProjection(snapshot.availableBytes, 50 * GiB).canDownload, true);
});

check('raw free is a fallback only when available bytes are absent', () => {
  const snapshot = lib.managedSpaceSnapshot(100 * GiB, undefined);
  assert.equal(snapshot.status, 'known');
  assert.equal(snapshot.source, 'raw_fallback');
  assert.equal(snapshot.availableBytes, 100 * GiB);
  assert.match(snapshot.rawText, /Free on disk.*100\.00 GiB/);
  assert.match(snapshot.availableText, /Available \(reservations unknown\).*100\.00 GiB/);
  assert.equal(lib.variantSpaceProjection(snapshot.availableBytes, 90 * GiB).canDownload, true);
});

check('present but null or invalid available bytes stay unknown and never fall back', () => {
  for (const available of [null, '60', -1, 1.5, Number.NaN, Number.POSITIVE_INFINITY]) {
    const snapshot = lib.managedSpaceSnapshot(100 * GiB, available);
    assert.equal(snapshot.source, 'available');
    assert.equal(snapshot.status, 'unknown');
    assert.equal(snapshot.availableBytes, null);
    assert.equal(snapshot.rawFreeBytes, 100 * GiB);
    assert.match(snapshot.rawText, /100\.00 GiB/);
    assert.match(snapshot.availableText, /Available.*unknown/);
    assert.equal(lib.variantSpaceProjection(snapshot.availableBytes, 1).status, 'unknown');
    assert.equal(lib.variantSpaceProjection(snapshot.availableBytes, 1).canDownload, true);
  }
  const rawInvalid = lib.managedSpaceSnapshot(Number.MAX_SAFE_INTEGER + 1, 10 * GiB);
  assert.equal(rawInvalid.availableBytes, 10 * GiB);
  assert.equal(rawInvalid.rawFreeBytes, null);
  assert.match(rawInvalid.rawText, /Free on disk.*unknown/);
});

check('missing and invalid space values remain unknown without blocking', () => {
  const snapshot = lib.managedSpaceSnapshot(undefined, undefined);
  assert.equal(snapshot.status, 'unknown');
  assert.equal(snapshot.source, 'raw_fallback');
  assert.equal(lib.variantSpaceProjection(0, 1).status, 'shortage');
  assert.equal(lib.variantSpaceProjection(1, 1).leftBytes, 0);
  for (const [free, size] of [[null, 10], [10, 0], [10, -1], [10, 1.5], [10, undefined], [10, Number.MAX_SAFE_INTEGER + 1]]) {
    const projection = lib.variantSpaceProjection(free, size);
    assert.equal(projection.status, 'unknown');
    assert.equal(projection.canDownload, true);
  }
});

check('startup projection appears only for a valid expected digest', () => {
  for (const digest of [undefined, null, '', 'xyz', 'ab'.repeat(31), 'zz'.repeat(32)]) {
    assert.equal(lib.verifiedStartupSpaceProjection(500, 100, digest), null);
  }
  assert.ok(lib.verifiedStartupSpaceProjection(500, 100, HEX));
  assert.ok(lib.verifiedStartupSpaceProjection(500, 100, `  ${HEX.toUpperCase()}  `));
});

check('startup needs download plus an extra copy with no replacement credit', () => {
  const projection = lib.verifiedStartupSpaceProjection(250, 100, HEX);
  assert.equal(projection.status, 'available');
  assert.equal(projection.downloadBytes, 100);
  assert.equal(projection.extraCopyBytes, 100);
  assert.equal(projection.requiredBytes, 200);
  assert.equal(projection.leftBytes, 50);
  assert.equal(projection.shortageBytes, null);
  assert.equal(projection.blocking, false);
  assert.match(projection.advisory, /extra copy/i);
  assert.match(projection.advisory, /no credit for replacing/i);
  assert.match(projection.advisory, /does not block download/i);
  assert.equal(lib.verifiedStartupSpaceProjection(200, 100, HEX).leftBytes, 0);
});

check('startup shortage is advisory and never blocks download', () => {
  const projection = lib.verifiedStartupSpaceProjection(150, 100, HEX);
  assert.equal(projection.status, 'shortage');
  assert.equal(projection.requiredBytes, 200);
  assert.equal(projection.shortageBytes, 50);
  assert.equal(projection.leftBytes, null);
  assert.equal(projection.blocking, false);
  assert.match(projection.label, /50 B short/);
  assert.match(projection.advisory, /does not block download/i);
  // Download planning uses available bytes alone; startup shortage cannot disable it.
  assert.equal(lib.variantSpaceProjection(150, 100).canDownload, true);
});

check('startup projection handles unknown or unsafe numbers without overflowing', () => {
  const validAvailable = 10 ** 15;
  for (const available of [null, undefined, '5', -1, 1.5, Number.NaN, Number.POSITIVE_INFINITY, Number.MAX_SAFE_INTEGER + 1]) {
    const projection = lib.verifiedStartupSpaceProjection(available, 100, HEX);
    assert.equal(projection.status, 'unknown');
    assert.equal(projection.requiredBytes, 200);
    assert.equal(projection.blocking, false);
  }
  for (const size of [null, undefined, 0, -1, 1.5, Number.NaN, Number.MAX_SAFE_INTEGER, Number.MAX_SAFE_INTEGER + 1]) {
    const projection = lib.verifiedStartupSpaceProjection(validAvailable, size, HEX);
    assert.equal(projection.status, 'unknown');
    assert.equal(projection.requiredBytes, null);
    assert.equal(projection.blocking, false);
  }
  const half = Math.floor(Number.MAX_SAFE_INTEGER / 2) + 1;
  assert.equal(lib.verifiedStartupSpaceProjection(Number.MAX_SAFE_INTEGER, half, HEX).status, 'unknown');
  const boundary = lib.verifiedStartupSpaceProjection(Number.MAX_SAFE_INTEGER, 1, HEX);
  assert.equal(boundary.status, 'available');
  assert.equal(boundary.requiredBytes, 2);
  assert.equal(boundary.leftBytes, Number.MAX_SAFE_INTEGER - 2);
});

console.log(passed + ' download-space checks passed');