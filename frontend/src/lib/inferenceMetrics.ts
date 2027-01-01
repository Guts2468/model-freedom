export interface InferenceTimings {
  predicted_per_second?: unknown;
  prompt_ms?: unknown;
  prompt_per_second?: unknown;
  predicted_n?: unknown;
  predicted_ms?: unknown;
  prompt_n?: unknown;
}

export interface InferenceRunTelemetry {
  prompt_tokens?: unknown;
  context_budget?: unknown;
  timings?: InferenceTimings | null;
}

/** Latest diagnostics for one chat; only `completed` metrics come from a finished run. */
export interface InferenceMetrics {
  chatId: number;
  firstAnswerMs: number | null;
  completed: boolean;
  promptTokens: number | null;
  contextBudget: number | null;
  predictedPerSecond: number | null;
  promptPerSecond: number | null;
}

function finiteNonNegative(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : null;
}

function finitePositive(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) && value > 0 ? value : null;
}

/**
 * Prefer a finite positive provider rate; otherwise derive tokens/second from
 * count and elapsed milliseconds. Never synthesize counts from stream chunks.
 */
function resolveTokensPerSecond(providerRate: unknown, count: unknown, elapsedMs: unknown): number | null {
  const provider = finitePositive(providerRate);
  if (provider !== null) return provider;
  const tokens = Number.isSafeInteger(count) ? finitePositive(count) : null;
  const ms = finitePositive(elapsedMs);
  if (tokens === null || ms === null) return null;
  const derived = (tokens * 1000) / ms;
  return finitePositive(derived);
}

export function liveInferenceMetrics(chatId: number, firstAnswerMs: number | null): InferenceMetrics {
  return {
    chatId,
    firstAnswerMs: finiteNonNegative(firstAnswerMs),
    completed: false,
    promptTokens: null,
    contextBudget: null,
    predictedPerSecond: null,
    promptPerSecond: null,
  };
}

export function completedInferenceMetrics(
  chatId: number,
  firstAnswerMs: number | null,
  telemetry: InferenceRunTelemetry,
): InferenceMetrics {
  const timings = telemetry.timings && typeof telemetry.timings === 'object'
    ? telemetry.timings
    : {};
  return {
    chatId,
    firstAnswerMs: finiteNonNegative(firstAnswerMs),
    completed: true,
    promptTokens: Number.isSafeInteger(telemetry.prompt_tokens) ? finiteNonNegative(telemetry.prompt_tokens) : null,
    contextBudget: Number.isSafeInteger(telemetry.context_budget) ? finitePositive(telemetry.context_budget) : null,
    predictedPerSecond: resolveTokensPerSecond(
      timings.predicted_per_second,
      timings.predicted_n,
      timings.predicted_ms,
    ),
    promptPerSecond: resolveTokensPerSecond(
      timings.prompt_per_second,
      timings.prompt_n,
      timings.prompt_ms,
    ),
  };
}
