import { formatBinaryBytes, isResidentModelBlocked } from './advisory';
import type { MemoryEstimate } from '../types';

export interface ContextComparisonPoint {
  tokens: number;
  kvBytes: number;
  headroomBytes: number;
}

function isSafeInteger(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value);
}

/**
 * Compare the current estimate against exact half and quarter context sizes.
 *
 * The KV cache is scaled linearly from the shared allocated pool, while
 * non-KV memory and free VRAM stay fixed. Unknown, invalid, or ambiguous
 * estimates yield no comparison points.
 */
export function contextComparison(estimate: MemoryEstimate): ContextComparisonPoint[] {
  if (!estimate || typeof estimate !== 'object') {
    return [];
  }
  const { status, components, traced } = estimate;
  if (status !== 'insufficient_memory' && status !== 'advisory_within_reported_budget') {
    return [];
  }

  const nCtx = traced?.n_ctx;
  const allocated = estimate.allocated_kv_tokens;
  const kv = components?.kv_cache_bytes;
  const total = components?.estimated_total_bytes;
  const free = estimate.free_vram_bytes;
  const headroom = estimate.advisory_headroom_bytes;

  if (
    !isSafeInteger(nCtx) ||
    !isSafeInteger(allocated) ||
    !isSafeInteger(kv) ||
    !isSafeInteger(total) ||
    !isSafeInteger(free) ||
    !isSafeInteger(headroom)
  ) {
    return [];
  }

  if (nCtx < 1 || allocated !== nCtx || kv < 1 || total < kv || free < 0 || kv % allocated !== 0) {
    return [];
  }
  if (headroom !== free - total || (status === 'insufficient_memory') !== (headroom < 0)) {
    return [];
  }

  // Each candidate is a subset of an already validated safe-integer total.
  const points: ContextComparisonPoint[] = [];
  for (const divisor of [2, 4]) {
    const tokens = nCtx / divisor;
    if (!Number.isInteger(tokens) || tokens < 128) continue;
    const kvBytes = kv / divisor;
    points.push({ tokens, kvBytes, headroomBytes: free - (total - kv + kvBytes) });
  }
  return points;
}

export function contextRecommendation(
  estimate: MemoryEstimate,
  points = contextComparison(estimate),
): string | null {
  if (estimate?.status === 'unknown') {
    // ModelPicker already explains the unloaded baseline for resident models.
    if (isResidentModelBlocked(estimate)) return null;
    const reasons = Array.isArray(estimate.reasons)
      ? estimate.reasons.filter(r => typeof r === 'string').join(' ') : '';
    const tips: string[] = [];
    if (/unsupported(?! cache format)|not supported|geometry|architecture|split GGUF/i.test(reasons)) {
      tips.push('Check model compatibility. A single dense GGUF with full GPU offload is required.');
    }
    if (/memory_estimate_|cache[ _](type|format)|runtime.overhead|reserve.bytes|missing assumptions/i.test(reasons)) {
      tips.push('In Settings, check the K/V cache types, runtime overhead and reserve against your launch configuration.');
    }
    if (/free VRAM|nvidia-smi|telemetry/i.test(reasons)) {
      tips.push('Check GPU memory reporting in the device monitor, then refresh the estimate.');
    }
    return tips.join(' ') || 'Check the requirements below before relying on a memory estimate.';
  }
  if (estimate?.status !== 'insufficient_memory' || !points.length) return null;

  const positive = points.find(point => point.headroomBytes > 0);
  if (positive) {
    return `Try ${positive.tokens.toLocaleString('en-US')} tokens. This is the largest size compared here with projected headroom (${formatBinaryBytes(positive.headroomBytes)}).`;
  }
  const smallest = points[points.length - 1];
  const tokens = smallest.tokens.toLocaleString('en-US');
  return smallest.headroomBytes === 0
    ? `At ${tokens} tokens, projected headroom is zero. Free more VRAM before loading.`
    : `Even at ${tokens} tokens, the estimate is ${formatBinaryBytes(-smallest.headroomBytes)} short. Free VRAM or choose a smaller model.`;
}
