import { formatBinaryBytes as formatBytes } from './advisory';
import type { HealthStatus } from '../types';

export const DEVICE_POLL_INTERVAL_MS = 5000;
export const DEVICE_REQUEST_TIMEOUT_MS = 4000;
export const LOW_REMAINING_PCT = 15;
export const CRITICAL_REMAINING_PCT = 5;

export type MemoryKind = 'ram' | 'vram';
export type MemoryLevel = 'normal' | 'low' | 'critical';
export type MemoryReadingStatus = 'known' | 'unknown' | 'unavailable';
export type MonitorPhase = 'loading' | 'live' | 'stale' | 'error';
export type WarningSeverity = 'low' | 'critical';

export interface MemoryReading {
  kind: MemoryKind;
  label: string;
  shortLabel: string;
  accessLabel: 'available' | 'free';
  status: MemoryReadingStatus;
  totalBytes: number | null;
  freeBytes: number | null;
  usedBytes: number | null;
  remainingPct: number | null;
  usedPct: number | null;
  level: MemoryLevel | null;
}

export interface DeviceSample {
  ram: MemoryReading;
  vram: MemoryReading;
  /** null for the initial health fallback; epoch ms for live /api/device samples. */
  capturedAt: number | null;
}

export interface MemoryWarning {
  kind: MemoryKind;
  severity: WarningSeverity;
  remainingPct: number;
  text: string;
}

export interface DeviceMonitorState {
  sample: DeviceSample | null;
  phase: MonitorPhase;
  refreshing: boolean;
  hasLiveSample: boolean;
}

export interface MeterView {
  label: string;
  valueText: string;
  status: MemoryReadingStatus;
  usedPct: number | null;
  remainingPct: number | null;
  barLabel: string | null;
  warning: MemoryWarning | null;
}

export interface DeviceMonitorView {
  phase: MonitorPhase;
  stateLabel: string;
  stale: boolean;
  ready: boolean;
  refreshing: boolean;
  ram: MeterView | null;
  vram: MeterView | null;
  warnings: MemoryWarning[];
}

export interface DeviceTimer {
  setTimeout(fn: () => void, ms: number): unknown;
  clearTimeout(id: unknown): void;
  setInterval(fn: () => void, ms: number): unknown;
  clearInterval(id: unknown): void;
}

export interface DeviceMonitorOptions {
  fetchDevice: (signal: AbortSignal) => Promise<unknown>;
  fallback?: DeviceSample | null;
  now?: () => number;
  timers?: DeviceTimer;
}

/** Binary (1024-based) units, with zero kept distinct from unknown/invalid. */
export function formatBinaryBytes(bytes: number | null | undefined): string {
  return typeof bytes === 'number' && bytes >= 0 ? formatBytes(bytes) : 'unknown';
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function nonEmptyString(value: unknown): string | null {
  if (typeof value !== 'string') return null;
  const trimmed = value.trim();
  return trimmed || null;
}

function readMemory(raw: unknown, kind: MemoryKind, label: string, freeKey: 'available_bytes' | 'free_bytes'): MemoryReading {
  const source = isRecord(raw) ? raw : {};
  const total = source.total_bytes;
  const free = source[freeKey];
  const totalBytes = typeof total === 'number' && Number.isFinite(total) && total > 0 ? total : null;
  const rawFree = typeof free === 'number' && Number.isFinite(free) && free >= 0 ? free : null;
  const shortLabel = kind === 'ram' ? 'System RAM' : 'GPU VRAM';
  const accessLabel = kind === 'ram' ? 'available' : 'free';

  if (totalBytes === null || rawFree === null || rawFree > totalBytes) {
    return {
      kind,
      label,
      shortLabel,
      accessLabel,
      status: 'unknown',
      totalBytes: null,
      freeBytes: null,
      usedBytes: null,
      remainingPct: null,
      usedPct: null,
      level: null,
    };
  }

  const freeBytes = rawFree;
  const usedBytes = totalBytes - freeBytes;
  const remainingPct = (freeBytes / totalBytes) * 100;
  const usedPct = 100 - remainingPct;
  const level: MemoryLevel = remainingPct <= CRITICAL_REMAINING_PCT
    ? 'critical'
    : remainingPct <= LOW_REMAINING_PCT
      ? 'low'
      : 'normal';

  return {
    kind,
    label,
    shortLabel,
    accessLabel,
    status: 'known',
    totalBytes,
    freeBytes,
    usedBytes,
    remainingPct,
    usedPct,
    level,
  };
}

function unavailableReading(label: string): MemoryReading {
  return {
    kind: 'vram',
    label,
    shortLabel: 'GPU VRAM',
    accessLabel: 'free',
    status: 'unavailable',
    totalBytes: null,
    freeBytes: null,
    usedBytes: null,
    remainingPct: null,
    usedPct: null,
    level: null,
  };
}

/** Parse GET /api/device telemetry. Invalid top-level payloads return null. */
export function parseDeviceSample(payload: unknown, capturedAt: number | null): DeviceSample | null {
  if (!isRecord(payload)) return null;
  const hasRam = isRecord(payload.ram);
  const hasVram = isRecord(payload.vram);
  if (!hasRam && !hasVram) return null;

  const vramRaw = hasVram ? payload.vram as Record<string, unknown> : {};
  const gpuRaw = isRecord(payload.gpu) ? payload.gpu : {};
  const gpuName = nonEmptyString(vramRaw.name) ?? nonEmptyString(gpuRaw.name);
  const vramLabel = gpuName ? `GPU VRAM (${gpuName})` : 'GPU VRAM';
  const ram = readMemory(payload.ram, 'ram', 'System RAM', 'available_bytes');
  const vram = vramRaw.available === false
    ? unavailableReading(vramLabel)
    : readMemory(vramRaw, 'vram', vramLabel, 'free_bytes');

  return { ram, vram, capturedAt };
}

type HealthTelemetry = Pick<Partial<HealthStatus>, 'ram' | 'vram' | 'gpu'> | null | undefined;

/** Health is only an initial/fallback snapshot; it never carries live warnings. */
export function sampleFromHealth(health: HealthTelemetry): DeviceSample | null {
  if (!isRecord(health)) return null;
  if (!isRecord(health.ram) && !isRecord(health.vram)) return null;
  return parseDeviceSample(health, null);
}

export function createMonitorState(fallback: DeviceSample | null = null): DeviceMonitorState {
  return { sample: fallback, phase: 'loading', refreshing: false, hasLiveSample: false };
}

export function withLiveSample(_state: DeviceMonitorState, sample: DeviceSample): DeviceMonitorState {
  return { sample, phase: 'live', refreshing: false, hasLiveSample: true };
}

export function withMonitorError(state: DeviceMonitorState): DeviceMonitorState {
  return {
    ...state,
    phase: state.sample ? 'stale' : 'error',
    refreshing: false,
  };
}

export function withFallback(state: DeviceMonitorState, fallback: DeviceSample | null): DeviceMonitorState {
  if (state.hasLiveSample || state.sample === fallback) return state;
  return { ...state, sample: fallback };
}

export function monitorWarnings(state: DeviceMonitorState): MemoryWarning[] {
  if (state.phase !== 'live' || !state.sample) return [];
  const warnings: MemoryWarning[] = [];
  for (const reading of [state.sample.ram, state.sample.vram]) {
    if (reading.status !== 'known' || reading.level === null || reading.level === 'normal' || reading.remainingPct === null) {
      continue;
    }
    const severity: WarningSeverity = reading.level === 'critical' ? 'critical' : 'low';
    const pct = reading.remainingPct > 0 && reading.remainingPct < 1 ? '<1' : Math.round(reading.remainingPct);
    warnings.push({
      kind: reading.kind,
      severity,
      remainingPct: reading.remainingPct,
      text: `${severity === 'critical' ? 'Critical' : 'Low'} ${reading.shortLabel}: ${pct}% remaining`,
    });
  }
  return warnings;
}

function meterView(reading: MemoryReading, warning: MemoryWarning | null): MeterView {
  const known = reading.status === 'known' && reading.totalBytes !== null && reading.freeBytes !== null;
  let valueText: string;
  if (known) {
    valueText = `${formatBinaryBytes(reading.freeBytes)} ${reading.accessLabel} of ${formatBinaryBytes(reading.totalBytes)}`;
  } else if (reading.status === 'unavailable') {
    valueText = 'Unavailable';
  } else {
    valueText = 'Unknown';
  }
  return {
    label: reading.label,
    valueText,
    status: reading.status,
    usedPct: known ? reading.usedPct : null,
    remainingPct: known ? reading.remainingPct : null,
    barLabel: known ? `${reading.label} used` : null,
    warning,
  };
}

export function monitorView(state: DeviceMonitorState): DeviceMonitorView {
  const warnings = monitorWarnings(state);
  const warningFor = (kind: MemoryKind) => warnings.find(warning => warning.kind === kind) ?? null;
  const stateLabel = state.phase === 'live'
    ? 'Live'
    : state.phase === 'stale'
      ? 'Stale'
      : state.phase === 'error'
        ? 'Telemetry unavailable'
        : 'Checking…';

  return {
    phase: state.phase,
    stateLabel,
    stale: state.phase !== 'live',
    ready: state.sample !== null,
    refreshing: state.refreshing,
    ram: state.sample ? meterView(state.sample.ram, warningFor('ram')) : null,
    vram: state.sample ? meterView(state.sample.vram, warningFor('vram')) : null,
    warnings,
  };
}

const defaultTimers: DeviceTimer = {
  setTimeout: (fn, ms) => globalThis.setTimeout(fn, ms),
  clearTimeout: id => globalThis.clearTimeout(id as ReturnType<typeof globalThis.setTimeout>),
  setInterval: (fn, ms) => globalThis.setInterval(fn, ms),
  clearInterval: id => globalThis.clearInterval(id as ReturnType<typeof globalThis.setInterval>),
};

interface ActiveRequest {
  controller: AbortController;
  timeoutId: unknown;
}

/** Framework-free polling coordinator; the React hook only binds lifecycle/visibility. */
export class DeviceMonitorController {
  private readonly fetchDevice: (signal: AbortSignal) => Promise<unknown>;
  private readonly now: () => number;
  private readonly timers: DeviceTimer;
  private readonly listeners = new Set<(state: DeviceMonitorState) => void>();
  private state: DeviceMonitorState;
  private visible = true;
  private started = false;
  private active: ActiveRequest | null = null;
  private intervalId: unknown = null;

  constructor(options: DeviceMonitorOptions) {
    this.fetchDevice = options.fetchDevice;
    this.now = options.now ?? (() => Date.now());
    this.timers = options.timers ?? defaultTimers;
    this.state = createMonitorState(options.fallback ?? null);
  }

  getState(): DeviceMonitorState {
    return this.state;
  }

  subscribe(listener: (state: DeviceMonitorState) => void): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  private setState(next: DeviceMonitorState): void {
    if (next === this.state) return;
    this.state = next;
    for (const listener of [...this.listeners]) listener(this.state);
  }

  setFallback(fallback: DeviceSample | null): void {
    this.setState(withFallback(this.state, fallback));
  }

  start(): void {
    if (this.started) return;
    this.started = true;
    if (this.visible) {
      this.pollNow();
      this.startInterval();
    }
  }

  stop(): void {
    this.started = false;
    this.clearIntervalTimer();
    this.abortActive();
  }

  setVisible(visible: boolean): void {
    if (this.visible === visible) return;
    this.visible = visible;
    if (!this.started) return;
    if (!visible) {
      this.clearIntervalTimer();
      const retainAsStale = this.state.phase === 'live' && this.state.sample !== null;
      const wasRefreshing = this.state.refreshing;
      this.abortActive();
      if (retainAsStale || wasRefreshing) {
        this.setState({
          ...this.state,
          phase: retainAsStale ? 'stale' : this.state.phase,
          refreshing: false,
        });
      }
    } else {
      this.pollNow();
      this.startInterval();
    }
  }

  refresh(): void {
    if (!this.visible) return;
    this.pollNow();
  }

  private startInterval(): void {
    if (this.intervalId !== null) return;
    this.intervalId = this.timers.setInterval(() => {
      if (this.visible) this.pollNow();
    }, DEVICE_POLL_INTERVAL_MS);
  }

  private clearIntervalTimer(): void {
    if (this.intervalId === null) return;
    this.timers.clearInterval(this.intervalId);
    this.intervalId = null;
  }

  private abortActive(): void {
    const active = this.active;
    if (!active) return;
    this.active = null;
    this.timers.clearTimeout(active.timeoutId);
    active.controller.abort();
    if (this.state.refreshing) {
      this.state = { ...this.state, refreshing: false };
    }
  }

  private pollNow(): void {
    if (!this.visible || this.active) return;
    const controller = new AbortController();
    const request: ActiveRequest = { controller, timeoutId: null };
    this.active = request;
    this.setState({ ...this.state, refreshing: true });

    request.timeoutId = this.timers.setTimeout(() => {
      if (this.active !== request) return;
      controller.abort();
      this.active = null;
      this.setState(withMonitorError(this.state));
    }, DEVICE_REQUEST_TIMEOUT_MS);

    let pending: Promise<unknown>;
    try {
      pending = Promise.resolve(this.fetchDevice(controller.signal));
    } catch (error) {
      pending = Promise.reject(error);
    }

    pending.then(
      payload => {
        if (this.active !== request) return;
        this.timers.clearTimeout(request.timeoutId);
        this.active = null;
        const sample = parseDeviceSample(payload, this.now());
        if (!sample) {
          this.setState(withMonitorError(this.state));
          return;
        }
        this.setState(withLiveSample(this.state, sample));
      },
      () => {
        if (this.active !== request) return;
        this.timers.clearTimeout(request.timeoutId);
        this.active = null;
        this.setState(withMonitorError(this.state));
      },
    );
  }
}
