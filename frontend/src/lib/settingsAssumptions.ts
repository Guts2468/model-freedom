import type { Settings, SettingsUpdate } from '../types';

/** Advisory KV cache format choices exposed in Settings. Unset means no assumption. */
export const ADVISORY_CACHE_TYPES = [
  'f16',
  'fp16',
  'f32',
  'fp32',
  'bf16',
  'q8_0',
  'q4_0',
  'q4_1',
  'q5_0',
  'q5_1',
] as const;
export type AdvisoryCacheType = (typeof ADVISORY_CACHE_TYPES)[number];
export const UNSET = 'unset';
export const MIB_BYTES = 1024 * 1024;
const MAX_SAFE_BYTES = BigInt(Number.MAX_SAFE_INTEGER);
const FIVE_POW_20 = 5n ** 20n;

export type AdvisorySettingKey =
  | 'memory_estimate_cache_type_k'
  | 'memory_estimate_cache_type_v'
  | 'memory_estimate_runtime_overhead_bytes'
  | 'memory_estimate_reserve_bytes';

export const ADVISORY_SETTING_KEYS: AdvisorySettingKey[] = [
  'memory_estimate_cache_type_k',
  'memory_estimate_cache_type_v',
  'memory_estimate_runtime_overhead_bytes',
  'memory_estimate_reserve_bytes',
];

export interface AdvisoryDrafts {
  memory_estimate_cache_type_k: string;
  memory_estimate_cache_type_v: string;
  memory_estimate_runtime_overhead_bytes: string;
  memory_estimate_reserve_bytes: string;
}

export type AdvisoryDirty = Partial<Record<AdvisorySettingKey, boolean>>;
export type AdvisoryErrors = Partial<Record<AdvisorySettingKey, string>>;

export type ParsedMib =
  | { ok: true; bytes: number | null }
  | { ok: false; error: string };

/** Exact decimal MiB text for an integer byte count (2^20 denominator terminates in 20 digits). */
export function formatBytesAsMib(bytes: number | null | undefined): string {
  if (bytes === null || bytes === undefined) return '';
  if (!Number.isSafeInteger(bytes) || bytes < 0) return '';
  const n = BigInt(bytes);
  const whole = n >> 20n;
  const fraction = (n & 0xfffffn) * FIVE_POW_20;
  if (fraction === 0n) return whole.toString();
  const digits = fraction.toString().padStart(20, '0').replace(/0+$/, '');
  return `${whole}.${digits}`;
}

/**
 * Convert a MiB input string to exact integer bytes.
 * Blank means unset (null); "0" means an explicit zero-byte assumption.
 */
export function parseMibToBytes(input: string): ParsedMib {
  const text = input.trim();
  if (text === '') return { ok: true, bytes: null };
  if (!/^\d+(?:\.\d+)?$/.test(text)) {
    return { ok: false, error: 'Enter a nonnegative decimal number of MiB, or leave blank to unset.' };
  }
  const [whole, fraction = ''] = text.split('.');
  if (fraction.length > 20) {
    return { ok: false, error: 'More than 20 decimal places cannot be expressed in exact bytes.' };
  }
  const scale = 10n ** BigInt(fraction.length);
  const scaled = BigInt(whole + fraction) * BigInt(MIB_BYTES);
  if (scaled % scale !== 0n) {
    return { ok: false, error: 'Value is not an exact integer number of bytes.' };
  }
  const bytes = scaled / scale;
  if (bytes > MAX_SAFE_BYTES) {
    return { ok: false, error: 'Value exceeds the maximum safe byte count (Number.MAX_SAFE_INTEGER).' };
  }
  return { ok: true, bytes: Number(bytes) };
}

export function draftsFromSettings(settings: Settings | null): AdvisoryDrafts {
  return {
    memory_estimate_cache_type_k: settings?.memory_estimate_cache_type_k ?? UNSET,
    memory_estimate_cache_type_v: settings?.memory_estimate_cache_type_v ?? UNSET,
    memory_estimate_runtime_overhead_bytes: formatBytesAsMib(settings?.memory_estimate_runtime_overhead_bytes),
    memory_estimate_reserve_bytes: formatBytesAsMib(settings?.memory_estimate_reserve_bytes),
  };
}

/**
 * Build a POST /api/settings patch containing only dirty advisory keys.
 * Untouched keys are omitted so backend-preserved byte values keep full precision.
 */
export function buildAdvisoryPatch(
  drafts: AdvisoryDrafts,
  dirty: AdvisoryDirty,
): { patch: SettingsUpdate; errors: AdvisoryErrors } {
  const patch: SettingsUpdate = {};
  const errors: AdvisoryErrors = {};
  for (const key of ADVISORY_SETTING_KEYS) {
    if (!dirty[key]) continue;
    const raw = drafts[key];
    if (key === 'memory_estimate_cache_type_k' || key === 'memory_estimate_cache_type_v') {
      if (raw === UNSET || raw === '') {
        patch[key] = null;
      } else if ((ADVISORY_CACHE_TYPES as readonly string[]).includes(raw)) {
        patch[key] = raw;
      } else {
        errors[key] = `Choose one of: ${ADVISORY_CACHE_TYPES.join(', ')}, or Unset.`;
      }
      continue;
    }
    const parsed = parseMibToBytes(raw);
    if (!parsed.ok) {
      errors[key] = parsed.error;
    } else {
      patch[key] = parsed.bytes;
    }
  }
  return { patch, errors };
}
