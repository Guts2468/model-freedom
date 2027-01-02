import type { ModelRecord } from '../types';
import { modelKind } from './advisory';

const families = [
  ['ChatML', '<|im_start|>', '<|im_end|>'],
  ['Llama 3', '<|start_header_id|>', '<|end_header_id|>'],
  ['Llama 2 / Mistral [INST]', '[INST]', '[/INST]'],
  ['Gemma', '<start_of_turn>', '<end_of_turn>'],
  ['Gemma 4', '<|turn>', '<turn|>'],
  ['Phi-3', '<|user|>', '<|assistant|>', '<|end|>'],
  ['Zephyr', '<|user|>', '<|assistant|>', '<|endoftext|>'],
  ['Granite', '<|start_of_role|>', '<|end_of_role|>'],
  ['Command R', '<|START_OF_TURN_TOKEN|>', '<|END_OF_TURN_TOKEN|>'],
  ['DeepSeek', '<｜User｜>', '<｜Assistant｜>'],
  ['DeepSeek', '<|User|>', '<|Assistant|>'],
  ['Alpaca', '### Instruction:', '### Response:'],
  ['Vicuna', 'USER:', 'ASSISTANT:'],
] as const;

function unknown(guidance: string) {
  return { family: 'Unknown', roles: [] as string[], restrictions: [] as string[], guidance };
}

/** Read only the bounded, flat GGUF metadata supplied by discovery. Never render Jinja. */
export function templateCompatibility(model: ModelRecord | null, changed = false) {
  if (!model || modelKind(model) !== 'model') return null;
  if (changed || model.exists === false || (model.inventory_status && model.inventory_status !== 'present')) {
    return unknown('Rescan this file before relying on its chat template.');
  }
  const metadata = model.metadata ?? {};
  const raw = metadata['tokenizer.chat_template'];
  if (typeof raw !== 'string' || raw.length > 200_000 || !raw.trim()) {
    return unknown('No usable embedded template found. Check the model card for the recommended chat format.');
  }
  if (Object.keys(metadata).some(key => key.startsWith('tokenizer.chat_template.') && metadata[key] !== raw)) {
    return unknown('Multiple templates found. Verify which one the server selects.');
  }
  // Scan comments once, including malformed metadata with many unmatched openers.
  const parts: string[] = [];
  let offset = 0;
  for (let start = raw.indexOf('{#'); start !== -1; start = raw.indexOf('{#', offset)) {
    const end = raw.indexOf('#}', start + 2);
    if (end === -1) return unknown('Incomplete template metadata. Rescan the file.');
    parts.push(raw.slice(offset, start));
    offset = end + 2;
  }
  const template = [...parts, raw.slice(offset)].join(' ');
  const matches = families.filter(([, ...tokens]) => tokens.every(token => template.includes(token)));
  if (matches.length !== 1) return unknown('Check the model card. The embedded format is ambiguous or unrecognized.');

  const roles = ['system', 'developer', 'user', 'assistant', 'tool', 'function'].filter(role =>
    template.includes("'" + role + "'") || template.includes('"' + role + '"')
    || template.includes('<|im_start|>' + role) || template.includes('<|start_header_id|>' + role)
    || template.includes('<|' + role + '|>') || template.includes('<start_of_turn>' + role));
  // Only report explicit rejection messages. Role mentions alone do not establish support.
  const guards = Array.from(template.matchAll(/\braise_exception\s*\(\s*['"]([^'"]{1,300})['"]/gi), m => m[1]).join('\n');
  const restrictions: string[] = [];
  if (/roles must alternate|must alternate (?:between )?user/i.test(guards)) {
    restrictions.push('Alternate user and assistant turns.');
  }
  if (/only user and assistant roles are supported/i.test(guards)) {
    restrictions.push('The template expects user and assistant roles only. Try a chat without tools or a separate system prompt.');
  } else if (/system (?:role|messages?|prompts?) (?:is |are )?not supported/i.test(guards)) {
    restrictions.push('Try a chat without a separate system prompt.');
  } else if (/system (?:role|message) (?:must be|is only allowed as) (?:the )?first/i.test(guards)) {
    restrictions.push('Put the system message first.');
  }
  return {
    family: matches[0][0], roles, restrictions,
    guidance: 'Only common role checks are detected. Other restrictions and server overrides may apply. Verify with a short chat.',
  };
}
