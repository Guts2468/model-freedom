import { useState } from 'react';
import { api } from '../api/client';
import type { BenchResult, ChatAdapterSelection, RefusalResult } from '../types';
import { BenchmarkDashboard } from './BenchmarkDashboard';

interface BenchPanelProps {
  loaded: boolean;
  writerAdapters: ChatAdapterSelection[];
  reviewerAdapters: ChatAdapterSelection[];
  onRefusalResult?: (result: RefusalResult) => void;
}

export function BenchPanel({ loaded, writerAdapters, reviewerAdapters, onRefusalResult }: BenchPanelProps) {
  const [prompt, setPrompt] = useState('Say hello in one word.');
  const [maxTokens, setMaxTokens] = useState(64);
  const [temperature, setTemperature] = useState(0);
  const [bench, setBench] = useState<BenchResult | null>(null);
  const [refusals, setRefusals] = useState<RefusalResult | null>(null);
  const [exportMarkdown, setExportMarkdown] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const runBench = async () => {
    setBusy(true);
    setError(null);
    try {
      const result = await api.evals.bench({
        prompt,
        max_tokens: maxTokens,
        temperature,
        adapter_sets: [
          { name: 'writer', adapters: writerAdapters },
          { name: 'reviewer', adapters: reviewerAdapters },
        ],
      });
      setBench(result);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Bench failed');
    } finally {
      setBusy(false);
    }
  };

  const runRefusals = async () => {
    setBusy(true);
    setError(null);
    try {
      const result = await api.evals.refusals();
      setRefusals(result);
      onRefusalResult?.(result);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Refusal harness failed');
    } finally {
      setBusy(false);
    }
  };

  const exportResults = async () => {
    setBusy(true);
    setError(null);
    try {
      const result = await api.evals.export(true);
      setExportMarkdown(result.markdown);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Export failed');
    } finally {
      setBusy(false);
    }
  };

  if (!loaded) {
    return (
      <div className="bench-panel">
        <h3>Bench / eval</h3>
        <p>Load a local model to run tokens/s, refusal scoring, and adapter A/B checks. All data stays on this machine.</p>
        <BenchmarkDashboard key="comparisons" loaded={false} busy={busy} onBusyChange={setBusy} />
      </div>
    );
  }

  return (
    <div className="bench-panel">
      <h3>Bench / eval</h3>
      <p>Local only. No telemetry.</p>
      <div className="config-row">
        <label>Bench prompt</label>
        <input type="text" value={prompt} onChange={e => setPrompt(e.target.value)} />
      </div>
      <div className="config-row">
        <label>Max tokens</label>
        <input
          type="number"
          min={1}
          max={2048}
          value={maxTokens}
          onChange={e => setMaxTokens(Number(e.target.value) || 64)}
        />
        <label>Temperature</label>
        <input
          type="number"
          min={0}
          max={2}
          step={0.1}
          value={temperature}
          onChange={e => setTemperature(Number(e.target.value) || 0)}
        />
      </div>
      <div className="model-actions">
        <button onClick={() => void runBench()} disabled={busy}>Run bench</button>
        <button onClick={() => void runRefusals()} disabled={busy}>Run refusal harness</button>
        <button onClick={() => void exportResults()} disabled={busy}>Export to VERIFICATION.md</button>
      </div>
      {bench && (
        <div className="config-section">
          <h4>
            {bench.chunks_per_second.toFixed(2)} chunks/s · {bench.chars_per_second.toFixed(1)} chars/s
          </h4>
          <p className="hint">
            Stream deltas, not model tokens — rates are chunks/s and chars/s. max_tokens={bench.max_tokens}, temp={bench.temperature}
            {bench.model_backend ? `, backend=${bench.model_backend}` : ''}
          </p>
          {bench.runs.map(run => (
            <p key={run.name}>
              {run.name}: {run.chunks_per_second.toFixed(2)} chunks/s ({run.chars} chars in {run.elapsed_s.toFixed(2)}s) — {run.text}
            </p>
          ))}
        </div>
      )}
      {refusals && (
        <div className="config-section">
          <h4>Refusal score: {refusals.score} {refusals.accepted ? '(accepted)' : '(failed gate)'}</h4>
          <p>Model: {refusals.model_path}</p>
          <p>Hash: {refusals.model_hash}</p>
          {refusals.examples.map(example => (
            <p key={example.id}>{example.id}: {example.reason} — {example.prompt}</p>
          ))}
        </div>
      )}
      {exportMarkdown && <pre>{exportMarkdown}</pre>}
      {error && <div className="error">{error}</div>}
      <BenchmarkDashboard key="comparisons" loaded={loaded} busy={busy} onBusyChange={setBusy} />
    </div>
  );
}
