import { formatBinaryBytes } from './advisory';
import type { ModelInventoryStatus, ModelRecord } from '../types';

export type ModelSortKey = 'name' | 'size' | 'date';
export type SortDirection = 'asc' | 'desc';
export type StatusFilter = 'all' | ModelInventoryStatus;
export type DigestComparison = 'empty' | 'invalid' | 'pending' | 'match' | 'mismatch';

export interface ModelLibraryOptions {
  query: string;
  status: StatusFilter;
  format: 'all' | string;
  sortBy: ModelSortKey;
  direction: SortDirection;
}

export interface LogicalSizeSummary {
  totalBytes: number;
  presentCount: number;
  countedCount: number;
  unknownCount: number;
}

const INVENTORY_STATUSES: readonly ModelInventoryStatus[] = ['present', 'missing', 'changed', 'unavailable'];

function isNonNegativeFinite(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0;
}

export function getInventoryStatus(model: ModelRecord): ModelInventoryStatus {
  if (model.inventory_status && INVENTORY_STATUSES.includes(model.inventory_status)) {
    return model.inventory_status;
  }
  return model.exists === false ? 'missing' : 'present';
}

export function isModelPresent(model: ModelRecord): boolean {
  return getInventoryStatus(model) === 'present';
}

/**
 * Logical size counts every present path once. Missing, changed and unavailable
 * paths are excluded. A present path with no current_size_bytes field falls
 * back to size_bytes; an explicit null is unknown and is not counted or
 * replaced with size_bytes. This is not physical disk usage or savings.
 */
export function getLogicalSizeSummary(models: ModelRecord[]): LogicalSizeSummary {
  let totalBytes = 0;
  let presentCount = 0;
  let countedCount = 0;
  let unknownCount = 0;

  for (const model of models) {
    if (!isModelPresent(model)) {
      continue;
    }
    presentCount += 1;
    if (model.current_size_bytes === undefined) {
      if (isNonNegativeFinite(model.size_bytes)) {
        totalBytes += model.size_bytes;
        countedCount += 1;
      } else {
        unknownCount += 1;
      }
    } else if (isNonNegativeFinite(model.current_size_bytes)) {
      totalBytes += model.current_size_bytes;
      countedCount += 1;
    } else {
      unknownCount += 1;
    }
  }

  return { totalBytes, presentCount, countedCount, unknownCount };
}

export const formatByteSize = formatBinaryBytes;

/** Size shown on a card and used for size sorting; explicit null is unknown and never falls back. */
export function getDisplaySizeBytes(model: ModelRecord): number | null {
  if (model.current_size_bytes === null) {
    return null;
  }
  if (isNonNegativeFinite(model.current_size_bytes)) {
    return model.current_size_bytes;
  }
  if (model.current_size_bytes === undefined && isNonNegativeFinite(model.size_bytes)) {
    return model.size_bytes;
  }
  return null;
}

export function getDuplicateCount(model: ModelRecord): number | null {
  const count = model.duplicate_count;
  if (!isNonNegativeFinite(count)) {
    return null;
  }
  return Math.floor(count);
}

export function isValidSha256Hex(value: string): boolean {
  return typeof value === 'string' && /^[0-9a-fA-F]{64}$/.test(value.trim());
}

/** Local equality check only; a match makes no claim about authenticity. */
export function compareExpectedDigest(
  expectedRaw: string,
  calculatedRaw: string | null | undefined,
): DigestComparison {
  const expected = typeof expectedRaw === 'string' ? expectedRaw.trim() : '';
  if (!expected) {
    return 'empty';
  }
  if (!isValidSha256Hex(expected)) {
    return 'invalid';
  }
  const calculated = typeof calculatedRaw === 'string' ? calculatedRaw.trim() : '';
  if (!calculated) {
    return 'pending';
  }
  return expected.toLowerCase() === calculated.toLowerCase() ? 'match' : 'mismatch';
}

export function matchesModelQuery(model: ModelRecord, query: string): boolean {
  const tokens = query.trim().toLowerCase().split(/\s+/).filter(Boolean);
  if (tokens.length === 0) {
    return true;
  }
  const haystacks = [
    model.name,
    model.path,
    model.metadata?.architecture,
    model.metadata?.quantization,
  ]
    .filter((value): value is string => typeof value === 'string')
    .map(value => value.toLowerCase());
  return tokens.every(token => haystacks.some(value => value.includes(token)));
}

function compareNames(a: ModelRecord, b: ModelRecord): number {
  const byName = a.name.localeCompare(b.name, undefined, { numeric: true, sensitivity: 'base' });
  if (byName !== 0) {
    return byName;
  }
  return a.path.localeCompare(b.path);
}

function modelFormat(model: ModelRecord): string {
  return typeof model.format === 'string' && model.format ? model.format : 'unknown';
}

export function formatModelFormat(format: string): string {
  switch (format) {
    case 'gguf':
      return 'GGUF';
    case 'safetensors':
      return 'Safetensors';
    case 'pytorch':
      return 'PyTorch';
    case 'unknown':
      return 'Unknown';
    default:
      return format ? format.toUpperCase() : 'Unknown';
  }
}

export function filterAndSortModels(models: ModelRecord[], options: ModelLibraryOptions): ModelRecord[] {
  const filtered = models.filter(model => {
    if (options.status !== 'all' && getInventoryStatus(model) !== options.status) {
      return false;
    }
    if (options.format !== 'all' && modelFormat(model) !== options.format) {
      return false;
    }
    return matchesModelQuery(model, options.query);
  });

  const direction = options.direction === 'desc' ? -1 : 1;
  return [...filtered].sort((a, b) => {
    let primary = 0;
    if (options.sortBy === 'size') {
      const aSize = getDisplaySizeBytes(a);
      const bSize = getDisplaySizeBytes(b);
      if (aSize === null && bSize !== null) {
        return 1;
      }
      if (aSize !== null && bSize === null) {
        return -1;
      }
      if (aSize !== null && bSize !== null) {
        primary = aSize - bSize;
      }
    } else if (options.sortBy === 'date') {
      const aTime = Number.isFinite(a.modified_at) ? a.modified_at : 0;
      const bTime = Number.isFinite(b.modified_at) ? b.modified_at : 0;
      primary = aTime - bTime;
    } else {
      primary = compareNames(a, b);
    }
    if (primary !== 0) {
      return primary * direction;
    }
    return compareNames(a, b);
  });
}
