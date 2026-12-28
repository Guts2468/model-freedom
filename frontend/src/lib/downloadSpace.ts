import { formatBinaryBytes } from './advisory';
import { isValidSha256Hex } from './modelLibrary';

export type VariantSpaceStatus = 'available' | 'shortage' | 'unknown';
export type ManagedSpaceSource = 'available' | 'raw_fallback';

export interface ManagedSpaceSnapshot {
  status: 'known' | 'unknown';
  source: ManagedSpaceSource;
  rawFreeBytes: number | null;
  availableBytes: number | null;
  rawText: string;
  availableText: string;
}

export interface VariantSpaceProjection {
  status: VariantSpaceStatus;
  leftBytes: number | null;
  shortageBytes: number | null;
  canDownload: boolean;
  label: string;
  reason: string | null;
}

export interface VerifiedStartupSpaceProjection {
  status: VariantSpaceStatus;
  downloadBytes: number | null;
  extraCopyBytes: number | null;
  requiredBytes: number | null;
  leftBytes: number | null;
  shortageBytes: number | null;
  label: string;
  advisory: string;
  blocking: false;
}

export const VERIFIED_STARTUP_ADVISORY =
  'Estimate includes an extra copy and gives no credit for replacing files. A startup shortage does not block download.';

function isKnownFreeBytes(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0;
}

function isKnownSizeBytes(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value > 0;
}

/**
 * Snapshot of managed download storage; zero is valid, missing/invalid is unknown.
 * Available bytes (after reservations) are authoritative when present; raw free bytes
 * are used only when the available field is absent. A present null available value
 * stays unknown rather than silently falling back to raw free space.
 */
export function managedSpaceSnapshot(rawFreeBytes: unknown, availableBytes?: unknown): ManagedSpaceSnapshot {
  const rawFree = isKnownFreeBytes(rawFreeBytes) ? rawFreeBytes : null;
  const source: ManagedSpaceSource = availableBytes === undefined ? 'raw_fallback' : 'available';
  const candidate = source === 'available' ? availableBytes : rawFreeBytes;
  const available = isKnownFreeBytes(candidate) ? candidate : null;
  const rawText = `Free on disk: ${rawFree !== null ? formatBinaryBytes(rawFree) : 'unknown'}`;
  const availableText = source === 'available'
    ? `Available: ${available !== null ? formatBinaryBytes(available) : 'unknown'}`
    : `Available (reservations unknown): ${available !== null ? formatBinaryBytes(available) : 'unknown'}`;
  return {
    status: available !== null ? 'known' : 'unknown',
    source,
    rawFreeBytes: rawFree,
    availableBytes: available,
    rawText,
    availableText,
  };
}

/** Per-variant disk projection; never claims a verdict when free space or size is unknown. */
export function variantSpaceProjection(freeBytes: unknown, sizeBytes: unknown): VariantSpaceProjection {
  const availableBytes = freeBytes;
  if (!isKnownFreeBytes(availableBytes) || !isKnownSizeBytes(sizeBytes)) {
    return {
      status: 'unknown',
      leftBytes: null,
      shortageBytes: null,
      canDownload: true,
      label: 'unknown',
      reason: null,
    };
  }
  if (sizeBytes > availableBytes) {
    const shortageBytes = sizeBytes - availableBytes;
    return {
      status: 'shortage',
      leftBytes: null,
      shortageBytes,
      canDownload: false,
      label: `${formatBinaryBytes(shortageBytes)} short`,
      reason: 'download disabled: not enough managed disk space',
    };
  }
  const leftBytes = availableBytes - sizeBytes;
  return {
    status: 'available',
    leftBytes,
    shortageBytes: null,
    canDownload: true,
    label: `${formatBinaryBytes(leftBytes)} left`,
    reason: null,
  };
}

/**
 * Extra space needed when a valid expected digest will be verified at startup:
 * the download plus an equal extra copy, with no credit for replacing an existing file.
 * This projection is advisory only and never blocks downloading.
 */
export function verifiedStartupSpaceProjection(
  availableBytes: unknown,
  sizeBytes: unknown,
  expectedSha256: unknown,
): VerifiedStartupSpaceProjection | null {
  if (typeof expectedSha256 !== 'string' || !isValidSha256Hex(expectedSha256)) {
    return null;
  }
  const size = isKnownSizeBytes(sizeBytes) && sizeBytes <= Number.MAX_SAFE_INTEGER / 2
    ? sizeBytes : null;
  const requiredBytes = size === null ? null : size * 2;
  const { status, label, shortageBytes, leftBytes } = variantSpaceProjection(availableBytes, requiredBytes);
  return {
    status, label, shortageBytes, leftBytes, requiredBytes,
    downloadBytes: size,
    extraCopyBytes: size,
    advisory: VERIFIED_STARTUP_ADVISORY,
    blocking: false,
  };
}

export function formatVariantSize(sizeBytes: unknown): string {
  return isKnownSizeBytes(sizeBytes) ? formatBinaryBytes(sizeBytes) : 'unknown size';
}