import { formatBinaryBytes } from './advisory';

export type VariantSpaceStatus = 'available' | 'shortage' | 'unknown';

export interface ManagedSpaceSnapshot {
  status: 'known' | 'unknown';
  freeBytes: number | null;
  text: string;
}

export interface VariantSpaceProjection {
  status: VariantSpaceStatus;
  leftBytes: number | null;
  shortageBytes: number | null;
  canDownload: boolean;
  label: string;
  reason: string | null;
}

function isKnownFreeBytes(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0;
}

function isKnownSizeBytes(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value > 0;
}

/** Snapshot of managed download storage; zero is valid, missing/invalid is unknown. */
export function managedSpaceSnapshot(freeBytes: unknown): ManagedSpaceSnapshot {
  if (!isKnownFreeBytes(freeBytes)) {
    return { status: 'unknown', freeBytes: null, text: 'unknown' };
  }
  return {
    status: 'known',
    freeBytes,
    text: `${formatBinaryBytes(freeBytes)} free`,
  };
}

/** Per-variant disk projection; never claims a verdict when free space or size is unknown. */
export function variantSpaceProjection(freeBytes: unknown, sizeBytes: unknown): VariantSpaceProjection {
  const snapshot = managedSpaceSnapshot(freeBytes);
  if (snapshot.status !== 'known' || snapshot.freeBytes === null || !isKnownSizeBytes(sizeBytes)) {
    return {
      status: 'unknown',
      leftBytes: null,
      shortageBytes: null,
      canDownload: true,
      label: 'unknown',
      reason: null,
    };
  }
  if (sizeBytes > snapshot.freeBytes) {
    const shortageBytes = sizeBytes - snapshot.freeBytes;
    return {
      status: 'shortage',
      leftBytes: null,
      shortageBytes,
      canDownload: false,
      label: `${formatBinaryBytes(shortageBytes)} short`,
      reason: 'download disabled: not enough managed disk space',
    };
  }
  const leftBytes = snapshot.freeBytes - sizeBytes;
  return {
    status: 'available',
    leftBytes,
    shortageBytes: null,
    canDownload: true,
    label: `${formatBinaryBytes(leftBytes)} left`,
    reason: null,
  };
}

export function formatVariantSize(sizeBytes: unknown): string {
  return isKnownSizeBytes(sizeBytes) ? formatBinaryBytes(sizeBytes) : 'unknown size';
}
