import { useMemo, useRef, useState } from 'react';
import { api } from '../api/client';
import {
  compareExpectedDigest,
  filterAndSortModels,
  formatByteSize,
  formatModelFormat,
  getDisplaySizeBytes,
  getDuplicateCount,
  getInventoryStatus,
  getLogicalSizeSummary,
  isModelPresent,
  isValidSha256Hex,
  type DigestComparison,
  type ModelSortKey,
  type SortDirection,
  type StatusFilter,
} from '../lib/modelLibrary';
import type { ModelInventoryStatus, ModelRecord } from '../types';

interface ModelListProps {
  models: ModelRecord[];
  onSelect: (model: ModelRecord) => void;
  onChanged: () => Promise<void> | void;
  selectedPath?: string;
}

type BusyState =
  | { kind: 'refresh' }
  | { kind: 'scan' }
  | { kind: 'delete'; path: string }
  | { kind: 'hash'; path: string };

const FORMAT_OPTIONS = ['gguf', 'safetensors', 'pytorch', 'unknown'];
const STATUS_LABELS: Record<ModelInventoryStatus, string> = {
  present: 'Present',
  missing: 'Missing',
  changed: 'Changed',
  unavailable: 'Unavailable',
};
const STATUS_NOTES: Record<Exclude<ModelInventoryStatus, 'present'>, string> = {
  missing: 'Missing from disk — this path cannot be selected or hashed. Remove it from the index if it is no longer needed.',
  changed: 'Size or modification time changed. Scan again to update this entry before selecting or hashing it.',
  unavailable: 'Unavailable — this path cannot currently be accessed. Selection and hashing are disabled.',
};

function describeError(error: unknown, fallback: string): string {
  if (error instanceof Error && error.message.trim()) {
    return error.message.trim();
  }
  if (typeof error === 'string' && error.trim()) {
    return error.trim();
  }
  return fallback;
}

function digestComparisonText(comparison: DigestComparison, present: boolean): string {
  switch (comparison) {
    case 'invalid':
      return 'Invalid expected digest — enter exactly 64 hexadecimal characters.';
    case 'pending':
      return present
        ? 'No calculated digest yet — use Calculate SHA-256 to compare.'
        : 'No calculated digest is available for this path.';
    case 'match':
      return 'Match — the calculated digest equals the expected digest. This checks equality only and does not establish authenticity.';
    case 'mismatch':
      return 'Mismatch — the calculated digest differs from the expected digest.';
    default:
      return 'Optional: enter 64 hexadecimal characters to compare with the calculated SHA-256.';
  }
}

export function ModelList({ models, onSelect, onChanged, selectedPath }: ModelListProps) {
  const [query, setQuery] = useState('');
  const [statusFilter, setStatusFilter] = useState<StatusFilter>('all');
  const [formatFilter, setFormatFilter] = useState('all');
  const [sortBy, setSortBy] = useState<ModelSortKey>('name');
  const [direction, setDirection] = useState<SortDirection>('asc');
  const [expectedDigests, setExpectedDigests] = useState<Record<string, string>>({});
  const [busy, setBusy] = useState<BusyState | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [announcement, setAnnouncement] = useState('');
  const [pendingDigests, setPendingDigests] = useState<Set<string>>(() => new Set());
  const busyRef = useRef(false);

  const formatOptions = useMemo(() => {
    const seen = new Set<string>(FORMAT_OPTIONS);
    for (const model of models) {
      if (typeof model.format === 'string' && model.format) {
        seen.add(model.format);
      }
    }
    return Array.from(seen);
  }, [models]);

  const sizeSummary = useMemo(() => getLogicalSizeSummary(models), [models]);
  const visibleModels = useMemo(
    () => filterAndSortModels(models, { query, status: statusFilter, format: formatFilter, sortBy, direction }),
    [models, query, statusFilter, formatFilter, sortBy, direction],
  );
  const hasActiveFilters = query.trim() !== '' || statusFilter !== 'all' || formatFilter !== 'all';

  const beginBusy = (next: BusyState): boolean => {
    if (busyRef.current) {
      return false;
    }
    busyRef.current = true;
    setBusy(next);
    setError(null);
    setAnnouncement('');
    return true;
  };

  const endBusy = () => {
    busyRef.current = false;
    setBusy(null);
  };

  const clearFilters = () => {
    setQuery('');
    setStatusFilter('all');
    setFormatFilter('all');
  };

  const reloadInventory = async () => {
    await onChanged();
    setPendingDigests(new Set());
  };

  const handleRefresh = async () => {
    if (!beginBusy({ kind: 'refresh' })) {
      return;
    }
    try {
      await reloadInventory();
      setAnnouncement('Model library refreshed.');
    } catch (e) {
      setError(`Refresh failed: ${describeError(e, 'Unable to refresh the model library.')}`);
    } finally {
      endBusy();
    }
  };

  const handleScan = async () => {
    if (!beginBusy({ kind: 'scan' })) {
      return;
    }
    let scanned = false;
    try {
      await api.scan();
      scanned = true;
      setAnnouncement('Scan complete. Refreshing the model library…');
      await reloadInventory();
      setAnnouncement('Scan complete. Model library refreshed.');
    } catch (e) {
      const detail = describeError(e, 'Unable to scan for models.');
      setError(scanned ? `Scan completed, but refreshing the library failed: ${detail}` : `Scan failed: ${detail}`);
    } finally {
      endBusy();
    }
  };

  const handleDelete = async (model: ModelRecord) => {
    if (!beginBusy({ kind: 'delete', path: model.path })) {
      return;
    }
    let removed = false;
    try {
      await api.deleteModel(model.path);
      removed = true;
      setExpectedDigests(prev => {
        if (!(model.path in prev)) {
          return prev;
        }
        const next = { ...prev };
        delete next[model.path];
        return next;
      });
      setAnnouncement(`Removed ${model.name} from the index. The file on disk was not deleted.`);
      await reloadInventory();
      setAnnouncement(`Removed ${model.name} from the index and refreshed the library. No file was deleted.`);
    } catch (e) {
      const detail = describeError(e, 'Unable to remove the model from the index.');
      setError(removed
        ? `Removed ${model.name} from the index, but refreshing the library failed: ${detail}`
        : `Failed to remove ${model.name} from the index: ${detail}`);
    } finally {
      endBusy();
    }
  };

  const handleCalculateHash = async (model: ModelRecord) => {
    if (!isModelPresent(model) || !beginBusy({ kind: 'hash', path: model.path })) {
      return;
    }
    let calculatedDigest: string | null = null;
    try {
      const result = await api.verifyModel(model.path);
      const digest = typeof result?.sha256 === 'string' ? result.sha256.trim() : '';
      if (!isValidSha256Hex(digest)) {
        throw new Error('The server did not return a valid 64-character hexadecimal SHA-256 digest.');
      }
      calculatedDigest = digest;
      // A failed reload must not restore the old match for this path.
      setPendingDigests(paths => new Set(paths).add(model.path));
      setAnnouncement(`SHA-256 calculated for ${model.name}. Refreshing the model library…`);
      await reloadInventory();
      setAnnouncement(`SHA-256 calculated for ${model.name}. Model library refreshed.`);
    } catch (e) {
      if (e instanceof Error && 'status' in e && e.status === 409) {
        setPendingDigests(paths => new Set(paths).add(model.path));
      }
      const detail = describeError(e, 'Unable to calculate SHA-256.');
      setError(calculatedDigest
        ? `SHA-256 calculated for ${model.name}, but refreshing the library failed: ${detail}`
        : `SHA-256 calculation failed for ${model.name}: ${detail}`);
    } finally {
      endBusy();
    }
  };

  const handleSelect = (model: ModelRecord) => {
    if (!isModelPresent(model)) {
      return;
    }
    onSelect(model);
  };

  const formatDate = (timestamp: number) => {
    if (!Number.isFinite(timestamp)) {
      return 'Unknown date';
    }
    return new Date(timestamp * 1000).toLocaleDateString();
  };

  return (
    <div className={`model-list${busy ? ' is-busy' : ''}`} aria-busy={busy !== null}>
      <div className="model-list-header">
        <div className="model-list-heading">
          <h3>Discovered Models ({models.length})</h3>
          <p className="model-size-summary">
            <span>Present: <strong>{sizeSummary.presentCount}</strong></span>
            <span aria-hidden="true"> · </span>
            <span>
              Logical size (present paths): <strong>{formatByteSize(sizeSummary.totalBytes)}</strong>
            </span>
            {sizeSummary.unknownCount > 0 && (
              <span className="model-size-unknown">
                {' '}— {sizeSummary.unknownCount} present {sizeSummary.unknownCount === 1 ? 'path has' : 'paths have'} unknown current size (excluded)
              </span>
            )}
          </p>
          <p className="model-size-note">
            Logical size sums current bytes for each present path, falling back to indexed size only when the current-size field is absent. It is not physical disk usage or savings.
          </p>
        </div>
        <div className="scan-controls">
          <button
            type="button"
            className="secondary"
            onClick={() => void handleRefresh()}
            disabled={busy !== null}
            aria-busy={busy?.kind === 'refresh'}
          >
            Refresh
          </button>
          <button
            type="button"
            className="secondary"
            onClick={() => void handleScan()}
            disabled={busy !== null}
            aria-busy={busy?.kind === 'scan'}
          >
            Scan
          </button>
          {busy?.kind === 'refresh' && <span className="model-busy" role="status">Refreshing library…</span>}
          {busy?.kind === 'scan' && <span className="model-busy" role="status">Scanning and refreshing…</span>}
        </div>
      </div>

      <p className="model-sr-only" role="status" aria-live="polite">{announcement}</p>
      {error && <div className="model-list-error" role="alert">{error}</div>}

      <div className="model-controls" role="group" aria-label="Model library search, filters, and sorting">
        <div className="model-control model-control-search">
          <label htmlFor="model-library-search">Search models</label>
          <input
            id="model-library-search"
            type="search"
            value={query}
            onChange={event => setQuery(event.target.value)}
            placeholder="Name, path, architecture, or quantization"
            autoComplete="off"
          />
        </div>
        <div className="model-control">
          <label htmlFor="model-status-filter">Status</label>
          <select
            id="model-status-filter"
            value={statusFilter}
            onChange={event => setStatusFilter(event.target.value as StatusFilter)}
          >
            <option value="all">All statuses</option>
            <option value="present">Present</option>
            <option value="missing">Missing</option>
            <option value="changed">Changed</option>
            <option value="unavailable">Unavailable</option>
          </select>
        </div>
        <div className="model-control">
          <label htmlFor="model-format-filter">Format</label>
          <select
            id="model-format-filter"
            value={formatFilter}
            onChange={event => setFormatFilter(event.target.value)}
          >
            <option value="all">All formats</option>
            {formatOptions.map(format => (
              <option key={format} value={format}>{formatModelFormat(format)}</option>
            ))}
          </select>
        </div>
        <div className="model-control">
          <label htmlFor="model-sort">Sort by</label>
          <select
            id="model-sort"
            value={sortBy}
            onChange={event => setSortBy(event.target.value as ModelSortKey)}
          >
            <option value="name">Name</option>
            <option value="size">Size</option>
            <option value="date">Date</option>
          </select>
        </div>
        <div className="model-control">
          <label htmlFor="model-sort-direction">Direction</label>
          <select
            id="model-sort-direction"
            value={direction}
            onChange={event => setDirection(event.target.value as SortDirection)}
          >
            <option value="asc">Ascending</option>
            <option value="desc">Descending</option>
          </select>
        </div>
      </div>

      <div className="model-results-line">
        <span aria-live="polite">
          Showing {visibleModels.length} of {models.length} {models.length === 1 ? 'model' : 'models'}
        </span>
        {hasActiveFilters && visibleModels.length > 0 && (
          <button type="button" className="model-link-button" onClick={clearFilters}>Clear filters</button>
        )}
      </div>

      {models.length === 0 ? (
        <div className="no-models">No models found. Add a scan root or browse to a GGUF file, then click Scan. Heretic/abliterated bases can be picked with Browse even if they do not appear in dropdowns.</div>
      ) : visibleModels.length === 0 ? (
        <div className="no-models">
          <p>No models match the current search and filters.</p>
          <button type="button" className="secondary" onClick={clearFilters}>Clear filters</button>
        </div>
      ) : (
        <ul className="model-grid">
          {visibleModels.map((model, index) => {
            const status = getInventoryStatus(model);
            const present = status === 'present';
            const isSelected = present && model.path === selectedPath;
            const isHashing = busy?.kind === 'hash' && busy.path === model.path;
            const inventoryStale = isHashing || pendingDigests.has(model.path);
            const duplicateCount = busy?.kind === 'hash' || pendingDigests.size ? null : getDuplicateCount(model);
            const calculatedDigest = !inventoryStale && present && model.sha256 && isValidSha256Hex(model.sha256)
              ? model.sha256.trim() : null;
            const expectedDigest = expectedDigests[model.path] ?? '';
            const comparison = compareExpectedDigest(expectedDigest, calculatedDigest);
            const isDeleting = busy?.kind === 'delete' && busy.path === model.path;
            const displaySizeBytes = getDisplaySizeBytes(model);
            const expectedId = `model-expected-digest-${index}`;
            const comparisonId = `model-digest-comparison-${index}`;
            const metadata = model.metadata;

            return (
              <li
                key={model.path}
                className={`model-card status-${status}${isSelected ? ' selected' : ''}`}
                data-status={status}
                aria-busy={isHashing || isDeleting}
              >
                <div className="model-card-header">
                  <h4 className="model-name">
                    <button
                      type="button"
                      className="model-select-button"
                      onClick={() => handleSelect(model)}
                      disabled={!present}
                      aria-label={`Select ${model.name}`}
                      aria-pressed={isSelected}
                      title={present ? `Select ${model.name}` : `${STATUS_LABELS[status]} models cannot be selected.`}
                    >
                      {model.name}
                    </button>
                  </h4>
                  <div className="model-badges">
                    <span className={`model-badge model-status-badge status-${status}`}>{STATUS_LABELS[status]}</span>
                    <span className="model-badge model-format-badge">{formatModelFormat(model.format)}</span>
                    {calculatedDigest && duplicateCount !== null && duplicateCount > 0 && (
                      <span
                        className="model-badge model-duplicate-badge"
                        title="Number of other current paths with the same digest; this path is excluded."
                      >
                        Matching paths: {duplicateCount}
                      </span>
                    )}
                  </div>
                </div>

                {status !== 'present' && (
                  <p className={`model-status-note status-${status}`}>{STATUS_NOTES[status]}</p>
                )}

                <div className="model-meta">
                  <span className="model-size">{displaySizeBytes === null ? 'Unknown size' : formatByteSize(displaySizeBytes)}</span>
                  <span className="model-date">{formatDate(model.modified_at)}</span>
                </div>
                {(metadata?.quantization || metadata?.architecture || metadata?.context_length) && (
                  <div className="model-details">
                    {metadata.quantization && <span>Quant: {metadata.quantization}</span>}
                    {metadata.architecture && <span>Arch: {metadata.architecture}</span>}
                    {metadata.context_length && <span>Ctx: {metadata.context_length}</span>}
                  </div>
                )}
                <div className="model-path">
                  <span className="model-path-label">Path:</span>{' '}
                  <span className="model-path-value">{model.path}</span>
                </div>

                <div className="model-digest-section">
                  {calculatedDigest && (
                    <div className="model-digest-line">
                      <span className="model-field-label">SHA-256:</span>{' '}
                      <code className="model-digest-value">{calculatedDigest}</code>
                    </div>
                  )}
                  <div className="model-digest-form">
                    <label htmlFor={expectedId}>Expected SHA-256 (optional)</label>
                    <div className="model-digest-input-row">
                      <input
                        id={expectedId}
                        type="text"
                        value={expectedDigest}
                        onChange={event => setExpectedDigests(prev => ({ ...prev, [model.path]: event.target.value }))}
                        placeholder="64 hexadecimal characters"
                        autoComplete="off"
                        spellCheck={false}
                        aria-invalid={comparison === 'invalid'}
                        aria-describedby={comparisonId}
                      />
                      <button
                        type="button"
                        className="secondary"
                        onClick={() => void handleCalculateHash(model)}
                        disabled={!present || busy !== null}
                        title={present
                          ? 'Explicitly read this file to calculate SHA-256. Hashing never runs automatically.'
                          : `${STATUS_LABELS[status]} models cannot be hashed.`}
                      >
                        Calculate SHA-256
                      </button>
                    </div>
                    <p
                      id={comparisonId}
                      className={`model-digest-comparison ${comparison}`}
                      data-comparison={comparison}
                      aria-live="polite"
                    >
                      {digestComparisonText(comparison, present)}
                    </p>
                  </div>
                </div>

                <div className="model-card-actions">
                  <button
                    type="button"
                    className="danger"
                    onClick={() => void handleDelete(model)}
                    disabled={busy !== null}
                    title="Remove this path from the index only. The file on disk is never deleted."
                  >
                    Remove from index
                  </button>
                  {isHashing && <span className="model-busy" role="status">Calculating SHA-256…</span>}
                  {isDeleting && <span className="model-busy" role="status">Removing from index…</span>}
                </div>
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}
