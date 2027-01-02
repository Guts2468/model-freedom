/**
 * Static mocked-state verification for the chat template compatibility advisory.
 * No backend, network, model files, or template execution are used.
 * Run: node scripts/verify-template-compatibility.mjs
 */
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { build } from 'esbuild';

const bundled = await build({
  entryPoints: ['src/lib/templateCompatibility.ts'],
  bundle: true,
  format: 'esm',
  platform: 'node',
  write: false,
  logLevel: 'silent',
});
const { templateCompatibility } = await import(
  'data:text/javascript;base64,' + Buffer.from(bundled.outputFiles[0].text).toString('base64')
);
const model = (template, extra = {}) => ({
  format: 'gguf', path: '/tiny.gguf', name: 'tiny.gguf', exists: true,
  metadata: { 'tokenizer.chat_template': template }, ...extra,
});
const advise = (template, extra) => templateCompatibility(model(template, extra));
const chatml = '<|im_start|>user\nSECRET<|im_end|>';
const inst = "[INST] [/INST] {{ raise_exception('Conversation roles must alternate user/assistant') }} "
  + "{{ raise_exception('Only user and assistant roles are supported!') }}";
assert.equal(advise(inst).restrictions.length, 2);
assert.equal(advise(chatml).family, 'ChatML');
assert.deepEqual(advise(chatml).roles, ['user']);
assert.deepEqual(advise(chatml).restrictions, []);
assert.ok(!JSON.stringify(advise(chatml)).includes('SECRET'));
assert.equal(advise(chatml + inst).family, 'Unknown');
assert.equal(advise(chatml + '{# [INST] [/INST] #}').family, 'ChatML');
for (const value of [undefined, null, [], {}, '', 'x'.repeat(200001) + chatml]) {
  assert.equal(advise(value).family, 'Unknown');
}
for (const inventory_status of ['missing', 'changed', 'unavailable']) {
  assert.equal(advise(chatml, { inventory_status }).family, 'Unknown');
}
assert.equal(templateCompatibility(model(inst), true).family, 'Unknown');
assert.equal(advise(inst, { name: 'mmproj-test.gguf' }), null);
assert.equal(advise(inst, { format: 'safetensors' }), null);
assert.equal(templateCompatibility(null), null);
for (const path of process.argv.slice(2)) {
  const result = advise(JSON.parse(readFileSync(path, 'utf8')));
  console.log(result.family, result.roles, result.restrictions.length);
}
console.log('Template compatibility checks passed');
