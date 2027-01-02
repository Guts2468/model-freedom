import { useEffect, useState } from 'react';
import { api } from '../api/client';
import type { ComparisonMeasurement, ComparisonRun } from '../types';
import './benchmark.css';

interface BenchmarkDashboardProps {
  loaded: boolean;
  busy?: boolean;
  onBusyChange?: (busy: boolean) => void;
}

function errorMessage(error: unknown, fallback: string): string {
  if (error instanceof Error && error.message.trim()) return error.message.trim();
  if (typeof error === 'string' && error.trim()) return error.trim();
  return fallback;
}

function formatNumber(value: number | null | undefined, digits = 2): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—';
  return value.toFixed(digits);
}

function formatInteger(value: number | null | undefined): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—';
  return String(value);
}

function formatCreatedAt(value: string | null | undefined): string {
  if (!value) return 'Not recorded';
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return date.toLocaleString();
}

function qualitySummary(run: ComparisonRun) {
  const measured = Array.isArray(run.measured) ? run.measured : [];
  let passed = 0;
  let failed = 0;
  let skipped = 0;
  for (const item of measured) {
    if (item.status === 'pass') passed += 1;
    else if (item.status === 'fail') failed += 1;
    else skipped += 1;
  }
  const scored = passed + failed;
  return {
    passed,
    failed,
    skipped,
    total: measured.length,
    scored,
    rate: scored > 0 ? passed / scored : null,
  };
}

function statusLabel(status: ComparisonMeasurement['status']): string {
  if (status === 'pass') return 'Pass';
  if (status === 'fail') return 'Fail';
  if (status === 'skipped') return 'Skipped';
  return status;
}

function RunDetails({ run }: { run: ComparisonRun }) {
  const quality = qualitySummary(run);
  const measured = Array.isArray(run.measured) ? run.measured : [];
  const adapters = Array.isArray(run.adapters) ? run.adapters : [];

  return (
    <article className="bench-comparison-card" aria-label={`${run.mode === 'live' ? 'Live' : 'Offline example'} run ${run.id}`}>
      <header className="bench-comparison-card-header">
        <h5>{run.model || 'Unknown model'}</h5>
        <span className={`bench-badge bench-badge-${run.mode === 'live' ? 'live' : 'fixture'}`}>
          {run.mode === 'live' ? 'Live' : 'Offline example'}
        </span>
      </header>

      <dl className="bench-config-grid">
        <div>
          <dt>Model</dt>
          <dd>{run.model || '—'}</dd>
        </div>
        <div>
          <dt>Created</dt>
          <dd>{formatCreatedAt(run.created_at)}</dd>
        </div>
        <div>
          <dt>Context (n_ctx)</dt>
          <dd>{formatInteger(run.n_ctx)}</dd>
        </div>
        <div>
          <dt>Temperature</dt>
          <dd>{formatNumber(run.temperature)}</dd>
        </div>
        <div>
          <dt>Max tokens</dt>
          <dd>{formatInteger(run.max_tokens)}</dd>
        </div>
        <div>
          <dt>Adapters</dt>
          <dd>{adapters.length > 0 ? adapters.join(', ') : 'None'}</dd>
        </div>
      </dl>

      <div className="bench-quality" aria-label={`Quality for ${run.id}`}>
        <h5>Quality (skips excluded)</h5>
        <p className="bench-quality-rate">
          {quality.rate === null ? '—' : `${(quality.rate * 100).toFixed(1)}%`}
        </p>
        <p className="bench-quality-meta">
          {quality.passed} passed · {quality.failed} failed · {quality.skipped} skipped
          {quality.scored === 0 ? ' · no scored tasks' : ` · ${quality.passed}/${quality.scored} scored`}
        </p>
      </div>

      <div className="bench-tasks">
        <h5>Timing per task</h5>
        {measured.length === 0 ? (
          <p className="bench-muted">No measurements recorded.</p>
        ) : (
          <div className="bench-table-scroll">
            <table className="bench-task-table">
              <thead>
                <tr>
                  <th scope="col">Task</th>
                  <th scope="col">Status</th>
                  <th scope="col">TTFT (s)</th>
                  <th scope="col">Gen tok/s</th>
                  <th scope="col">Prompt tok/s</th>
                  <th scope="col">Detail</th>
                </tr>
              </thead>
              <tbody>
                {measured.map((item, index) => (
                  <tr key={`${item.task_id}-${index}`}>
                    <td>{item.task_id || '—'}</td>
                    <td>
                      <span className={`bench-status bench-status-${item.status}`}>
                        {statusLabel(item.status)}
                      </span>
                    </td>
                    <td>{formatNumber(item.ttft_s, 3)}</td>
                    <td>{formatNumber(item.generation_tokens_per_second)}</td>
                    <td>{formatNumber(item.prompt_tokens_per_second)}</td>
                    <td className="bench-detail">{item.detail ?? '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </article>
  );
}

export function BenchmarkDashboard({ loaded, busy: parentBusy = false, onBusyChange }: BenchmarkDashboardProps) {
  const [runs, setRuns] = useState<ComparisonRun[]>([]);
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [confirmLive, setConfirmLive] = useState(false);
  const [loading, setLoading] = useState(false);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [reloadKey, setReloadKey] = useState(0);

  useEffect(() => {
    if (!loaded) setConfirmLive(false);
  }, [loaded]);

  const busy = parentBusy || running || loading;

  const updateBusy = (value: boolean) => {
    setRunning(value);
    onBusyChange?.(value);
  };

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    api.evals
      .comparisons()
      .then(result => {
        if (cancelled) return;
        const nextRuns = Array.isArray(result?.runs) ? result.runs : [];
        setRuns(nextRuns);
        setSelectedIds(prev => prev.filter(id => nextRuns.some(run => run.id === id)));
      })
      .catch(err => {
        if (cancelled) return;
        setError(
          `Could not load benchmark comparisons: ${errorMessage(
            err,
            'Unknown error',
          )}. Check that the local backend is running, then retry.`,
        );
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [reloadKey]);

  const toggleSelection = (id: string) => {
    setSelectedIds(prev => {
      if (prev.includes(id)) return prev.filter(item => item !== id);
      if (prev.length >= 2) return prev;
      return [...prev, id];
    });
  };

  const runLive = async () => {
    if (!loaded || !confirmLive || busy) return;
    updateBusy(true);
    setError(null);
    try {
      const result = await api.evals.runComparison();
      const next = [result, ...runs.filter(run => run.mode === 'live' && run.id !== result.id).slice(0, 19),
        ...runs.filter(run => run.mode === 'fixture')];
      setRuns(next);
      setSelectedIds(current => [result.id, ...current.filter(id => next.some(run => run.id === id))].slice(0, 2));
      setConfirmLive(false);
    } catch (err) {
      setError(
        `Live benchmark failed: ${errorMessage(
          err,
          'Unknown error',
        )}. Check that a model is loaded and the local backend is healthy, then try again.`,
      );
    } finally {
      updateBusy(false);
    }
  };

  const selectedRuns = selectedIds
    .map(id => runs.find(run => run.id === id))
    .filter((run): run is ComparisonRun => Boolean(run));

  return (
    <section className="benchmark-dashboard" aria-labelledby="benchmark-dashboard-title">
      <div className="benchmark-dashboard-head">
        <div>
          <h4 id="benchmark-dashboard-title">Benchmark comparisons</h4>
          <p className="bench-muted">
            Two offline examples plus up to the last 20 live runs from this backend session. Warmup is excluded,
            prompts are synthetic, and live runs use direct inference with no tools, hooks, or chats.
          </p>
        </div>
        <button type="button" onClick={() => setReloadKey(key => key + 1)} disabled={busy}>
          Refresh
        </button>
      </div>

      <div className="bench-live-controls">
        <label className="bench-confirm-label">
          <input
            type="checkbox"
            checked={confirmLive}
            disabled={!loaded || busy}
            onChange={event => setConfirmLive(event.target.checked)}
          />
          <span>Run live inference benchmark against the currently loaded model</span>
        </label>
        <button
          type="button"
          className="bench-live-button"
          onClick={() => void runLive()}
          disabled={!loaded || !confirmLive || busy}
        >
          {running ? 'Running live benchmark…' : 'Run live benchmark'}
        </button>
        {!loaded && <p className="bench-muted">Load a local model to enable live benchmarks. Offline examples remain available.</p>}
      </div>

      {error && (
        <div className="bench-error" role="alert">
          <span>{error}</span>
          <button type="button" onClick={() => setReloadKey(key => key + 1)} disabled={busy}>
            Retry loading
          </button>
        </div>
      )}

      <fieldset className="bench-run-picker">
        <legend>Select up to two runs to compare side by side</legend>
        {loading && runs.length === 0 ? (
          <p className="bench-muted">Loading benchmark comparisons…</p>
        ) : runs.length === 0 ? (
          <p className="bench-muted">No comparison runs yet. Run a live benchmark or check back after a session run.</p>
        ) : (
          <ul className="bench-run-list">
            {runs.map(run => {
              const checked = selectedIds.includes(run.id);
              const disabled = !checked && selectedIds.length >= 2;
              const quality = qualitySummary(run);
              return (
                <li key={run.id}>
                  <label className={`bench-run-option${checked ? ' is-selected' : ''}`}>
                    <input
                      type="checkbox"
                      checked={checked}
                      disabled={disabled}
                      onChange={() => toggleSelection(run.id)}
                    />
                    <span className="bench-run-option-main">
                      <strong>{run.model || 'Unknown model'}</strong>
                      <span className={`bench-badge bench-badge-${run.mode === 'live' ? 'live' : 'fixture'}`}>
                        {run.mode === 'live' ? 'Live' : 'Offline example'}
                      </span>
                    </span>
                    <span className="bench-run-option-meta">
                      {formatCreatedAt(run.created_at)} ·{' '}
                      {quality.rate === null ? '—' : `${(quality.rate * 100).toFixed(1)}%`} quality
                    </span>
                  </label>
                </li>
              );
            })}
          </ul>
        )}
      </fieldset>

      {selectedRuns.length > 0 && (
        <div className="bench-comparison">
          <div className="bench-comparison-heading">
            <h4>Selected comparison</h4>
            <button type="button" onClick={() => setSelectedIds([])} disabled={busy}>
              Clear selection
            </button>
          </div>
          <div className="bench-comparison-grid">
            {selectedRuns.map(run => (
              <RunDetails key={run.id} run={run} />
            ))}
          </div>
          {selectedRuns.length === 1 && (
            <p className="bench-muted">Select one more run to compare side by side.</p>
          )}
        </div>
      )}
    </section>
  );
}
