import { api } from '../api/client';
import type { HealthStatus, LoRAAdapter, MemoryEstimate, ModelRecord } from '../types';

export const ADVISORY_DEBOUNCE_MS = 300;

export const ADVISORY_ASSUMPTIONS_NOTE =
  'Assumptions fill missing estimate inputs only; they are not model launch flags. Load Model uses the actual provider/config flags (such as --cache-type-k/-ctk and --cache-type-v/-ctv), which take precedence for a loaded model.';

export const RESIDENT_MODEL_NOTE =
  'A resident model already occupies VRAM, so free VRAM is not an unloaded baseline and projected headroom is withheld. Unload the model to get a headroom verdict.';

export function isResidentModelBlocked(estimate: MemoryEstimate): boolean {
  return (Array.isArray(estimate.reasons) ? estimate.reasons : [])
    .some(reason => /resident model|unloaded baseline|free vram already/i.test(reason));
}

export type ModelKind = 'model' | 'safetensors' | 'adapter' | 'projector' | 'extra-shard';

export function modelKind(model: ModelRecord): ModelKind {
  if (model.format !== 'gguf') {
    return 'safetensors';
  }
  const lower = model.name.toLowerCase();
  if (lower.startsWith('mmproj') || lower.startsWith('mtp-')) {
    return 'projector';
  }
  if (/(?:^|[._ -])(?:lora|adapter)(?:[._ -]|$)/.test(lower)) {
    return 'adapter';
  }
  const shard = lower.match(/-(\d{5})-of-(\d{5})\.gguf$/);
  if (shard && Number(shard[1]) > 1) {
    return 'extra-shard';
  }
  return 'model';
}

/** Binary (1024-based) units with explicit labels so GiB never means 10^9 bytes. */
export function formatBinaryBytes(bytes: number | null | undefined): string {
  if (typeof bytes !== 'number' || !Number.isFinite(bytes)) {
    return 'unknown';
  }
  const sign = bytes < 0 ? '-' : '';
  let value = Math.abs(bytes);
  const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB'];
  let index = 0;
  while (value >= 1024 && index < units.length - 1) {
    value /= 1024;
    index += 1;
  }
  const digits = index === 0 ? 0 : 2;
  return `${sign}${value.toFixed(digits)} ${units[index]}`;
}

export function contextGuidance(estimate: MemoryEstimate): string | null {
  const tokens = estimate.allocated_kv_tokens;
  const bytes = estimate.components?.kv_cache_bytes;
  if (estimate.status === 'unknown' || !tokens || !bytes ||
      !Number.isSafeInteger(tokens) || !Number.isSafeInteger(bytes) ||
      tokens < 1 || bytes < 1 || bytes % tokens !== 0) return null;

  const rate = formatBinaryBytes((bytes / tokens) * 1024);
  const cost = `KV cache for ${tokens.toLocaleString('en-US')} allocated tokens averages ${rate} per 1,024 tokens.`;
  if (estimate.status !== 'insufficient_memory') return cost;
  const headroom = estimate.advisory_headroom_bytes;
  return cost + (typeof headroom === 'number' && -headroom >= bytes
    ? ' Even removing the entire cache would leave no headroom. Free VRAM or choose a smaller model.'
    : ' Reduce context to lower cache use, or free VRAM before loading.');
}

export function isKnownInt(value: unknown): value is number {
  return typeof value === 'number' && Number.isInteger(value) && Number.isFinite(value);
}

export interface AdvisoryEligibility {
  model: ModelRecord | null;
  nCtx: number | null;
  nGpuLayers: number | null;
  attachedAdapters: LoRAAdapter[];
  loadedAdapterCount?: number;
  /** Changes even when path and config stay identical (settings save, load/unload). */
  refreshKey?: number | string;
}

/** Return a human-readable reason to skip the estimate, or null when eligible. */
export function advisorySkipReason({
  model,
  nCtx,
  nGpuLayers,
  attachedAdapters,
  loadedAdapterCount = 0,
}: AdvisoryEligibility): string | null {
  if (!model) {
    return 'Select a local GGUF model to see an advisory memory breakdown.';
  }
  if (model.exists === false) {
    return 'Selected model file is no longer present; rescan models before estimating.';
  }
  if (model.format !== 'gguf' || modelKind(model) !== 'model') {
    return 'Advisory covers a single dense GGUF base model; this selection is not a loadable GGUF base model.';
  }
  if (attachedAdapters.some(adapter => adapter.enabled !== false) || loadedAdapterCount > 0) {
    return 'Advisory is skipped while LoRA adapters are attached; the estimate covers a single base model with no adapters.';
  }
  if (!isKnownInt(nCtx) || !isKnownInt(nGpuLayers)) {
    return 'Advisory needs known integer n_ctx and n_gpu_layers from the model configuration; set both in Models → Configuration.';
  }
  return null;
}

export interface AdvisoryPayload {
  model_path: string;
  n_ctx: number;
  n_gpu_layers: number;
}

export function advisoryPayload(
  eligibility: AdvisoryEligibility,
): AdvisoryPayload | null {
  if (advisorySkipReason(eligibility) || !eligibility.model) {
    return null;
  }
  return {
    model_path: eligibility.model.path,
    n_ctx: eligibility.nCtx as number,
    n_gpu_layers: eligibility.nGpuLayers as number,
  };
}

export function describeAdvisoryError(error: unknown): string {
  const status = typeof error === 'object' && error !== null && 'status' in error
    ? Number((error as { status?: unknown }).status)
    : NaN;
  const message = error instanceof Error ? error.message : String(error);
  if ((status === 404 || /HTTP 404/i.test(message)) && /^(not found|http 404)$/i.test(message)) {
    return 'Memory-estimate endpoint is unavailable on this backend (POST /api/models/memory-estimate).';
  }
  if (status === 404) {
    return `Advisory estimate unavailable: ${message}`;
  }
  if (/failed to fetch|networkerror|fetch failed/i.test(message)) {
    return 'Cannot reach POST /api/models/memory-estimate; the local backend may be offline.';
  }
  if (status >= 500 || /HTTP 5\d\d/i.test(message)) {
    return `Memory-estimate endpoint returned a server error (${message}).`;
  }
  return `Advisory estimate failed: ${message}`;
}

function mentionsAny(text: string, words: string[]): boolean {
  const lower = text.toLowerCase();
  return words.some(word => lower.includes(word));
}

/** Surface backend reasons plus concrete hardware/runtime gaps when omitted. */
export function advisoryReasons(
  estimate: MemoryEstimate,
  health?: HealthStatus | null,
): string[] {
  const reasons = [...(Array.isArray(estimate.reasons) ? estimate.reasons : [])];
  const add = (reason: string) => {
    if (!reasons.includes(reason)) reasons.push(reason);
  };

  if (estimate.free_vram_bytes === null) {
    if (health?.vram?.available === false) {
      add(health.vram.detail || 'No GPU/VRAM telemetry available; free VRAM is unknown.');
    } else if (!mentionsAny(reasons.join(' '), ['vram', 'gpu', 'hardware', 'device'])) {
      add('Free VRAM is unavailable; hardware telemetry is missing, so projected headroom cannot be calculated.');
    }
  }
  if (estimate.status === 'unknown') {
    if (reasons.length === 0) {
      add('Required runtime settings (context, cache types, overhead, reserve) or hardware details are unavailable.');
    }
    if (
      estimate.components?.kv_cache_bytes === null &&
      !mentionsAny(reasons.join(' '), ['kv', 'cache', 'context', 'geometry'])
    ) {
      add('KV cache size is unknown; effective n_ctx, cache types and GGUF geometry are required.');
    }
  }
  return reasons;
}

export interface AdvisoryDisplay {
  statusLabel: string;
  statusClass: 'fits' | 'tight' | 'too-large';
  headroomLabel: 'Projected headroom' | 'Projected shortage' | null;
  headroomBytes: number | null;
  reasons: string[];
}

export function advisoryDisplay(
  estimate: MemoryEstimate,
  health?: HealthStatus | null,
): AdvisoryDisplay {
  const rawHeadroom = estimate.advisory_headroom_bytes;
  const headroom = typeof rawHeadroom === 'number' && Number.isFinite(rawHeadroom)
    ? rawHeadroom
    : null;
  const reasons = advisoryReasons(estimate, health);
  if (estimate.status === 'advisory_within_reported_budget') {
    return {
      statusLabel: 'Advisory within reported budget',
      statusClass: 'fits',
      headroomLabel: 'Projected headroom',
      headroomBytes: headroom,
      reasons,
    };
  }
  if (estimate.status === 'insufficient_memory') {
    return {
      statusLabel: 'Projected shortage',
      statusClass: 'too-large',
      headroomLabel: 'Projected shortage',
      headroomBytes: headroom === null ? null : Math.abs(headroom),
      reasons,
    };
  }
  return {
    statusLabel: 'Advisory unknown',
    statusClass: 'tight',
    headroomLabel: null,
    headroomBytes: null,
    reasons,
  };
}

/**
 * Debounces estimate requests and discards responses from superseded requests.
 * A single coordinator owns one in-flight request at a time.
 */
export class AdvisoryCoordinator {
  private timer: ReturnType<typeof setTimeout> | null = null;
  private controller: AbortController | null = null;
  private seq = 0;

  schedule(
    payload: AdvisoryPayload | null,
    handlers: {
      onStart: () => void;
      onSuccess: (estimate: MemoryEstimate) => void;
      onError: (error: unknown) => void;
    },
    debounceMs = ADVISORY_DEBOUNCE_MS,
  ): void {
    this.cancel();
    if (!payload) return;
    const seq = ++this.seq;
    this.timer = setTimeout(() => {
      this.timer = null;
      const controller = new AbortController();
      this.controller = controller;
      handlers.onStart();
      api.memoryEstimate(payload, controller.signal).then(
        result => {
          if (seq !== this.seq || controller.signal.aborted) return;
          handlers.onSuccess(result);
        },
        error => {
          if (seq !== this.seq || controller.signal.aborted) return;
          handlers.onError(error);
        },
      );
    }, debounceMs);
  }

  cancel(): void {
    if (this.timer !== null) {
      clearTimeout(this.timer);
      this.timer = null;
    }
    if (this.controller !== null) {
      this.controller.abort();
      this.controller = null;
    }
    this.seq += 1;
  }
}
