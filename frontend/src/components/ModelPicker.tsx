import { useEffect, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { api } from '../api/client';
import { pickDirectory, pickGgufFile } from '../desktopBridge';
import { contextComparison } from '../lib/contextComparison';
import { useMemoryEstimate } from '../hooks/useMemoryEstimate';
import {
  ADVISORY_ASSUMPTIONS_NOTE,
  RESIDENT_MODEL_NOTE,
  advisoryDisplay,
  contextGuidance,
  formatBinaryBytes,
  isResidentModelBlocked,
  modelKind,
} from '../lib/advisory';
import type { HealthStatus, InferenceStatus, HFModel, LoRAAdapter, MemoryEstimate, ModelRecord, Settings } from '../types';
import { DirectoryBrowser } from './DirectoryBrowser';
import { parseScaleDraft } from './ChatInterface';

interface ModelPickerProps {
  models: ModelRecord[];
  selectedPath?: string;
  settings: Settings | null;
  loadedPath?: string;
  loadedFileChanged?: boolean;
  onInferenceStatus?: (status: InferenceStatus) => void;
  /** Increments on settings changes and model load/unload, even with identical path/config. */
  refreshKey?: number | string;
  loading: boolean;
  /** Effective n_ctx / n_gpu_layers from the loaded or configured runtime. */
  nCtx: number | null;
  nGpuLayers: number | null;
  health?: HealthStatus | null;
  loadedAdapterCount?: number;
  adapters: LoRAAdapter[];
  attachedAdapters: LoRAAdapter[];
  onSelect: (model: ModelRecord) => void;
  onLoad: () => void;
  onRefresh: () => Promise<void> | void;
  onOpenHub: () => void;
  onSettingsChanged: () => Promise<void> | void;
  onToggleAdapter: (adapter: LoRAAdapter) => void;
  onSetAdapterScale: (path: string, scale: number) => void;
}

interface PanelPosition {
  left: number;
  top: number;
  width: number;
  maxHeight: number;
}

function AdvisoryBreakdown({ estimate, health }: { estimate: MemoryEstimate; health?: HealthStatus | null }) {
  const display = advisoryDisplay(estimate, health);
  const guidance = contextGuidance(estimate);
  const comparisons = contextComparison(estimate);
  const components = estimate.components || { estimated_total_bytes: null, kv_cache_bytes: null };
  const headroomText = display.headroomBytes === null
    ? 'unknown'
    : formatBinaryBytes(display.headroomBytes);
  const extraComponents: Array<{ label: string; value: number | null | undefined }> = [
    { label: 'Weight proxy (file size only)', value: components.weight_proxy_bytes },
    { label: 'KV cache', value: components.kv_cache_bytes },
    { label: 'Adapter bytes', value: components.adapter_bytes },
    { label: 'Runtime overhead', value: components.runtime_overhead_bytes },
    { label: 'Reserve', value: components.reserve_bytes },
  ];
  return (
    <div className="advisory-breakdown" role="status">
      <div className="advisory-headline">
        <span className={`fit-badge ${display.statusClass}`}>{display.statusLabel}</span>
      </div>
      <dl className="advisory-grid">
        <div>
          <dt>Advisory memory</dt>
          <dd>{formatBinaryBytes(components.estimated_total_bytes)}</dd>
        </div>
        <div>
          <dt>Free VRAM</dt>
          <dd>{formatBinaryBytes(estimate.free_vram_bytes)}</dd>
        </div>
        {display.headroomLabel && (
          <div>
            <dt>{display.headroomLabel}</dt>
            <dd>{headroomText}</dd>
          </div>
        )}
      </dl>
      <dl className="advisory-grid advisory-components">
        {extraComponents
          .filter(item => item.value !== undefined && item.value !== null)
          .map(item => (
            <div key={item.label}>
              <dt>{item.label}</dt>
              <dd>{formatBinaryBytes(item.value)}</dd>
            </div>
          ))}
      </dl>
      {guidance && <p className="muted advisory-note">{guidance}</p>}
      {comparisons.length > 0 && (
        <div>
          <table className="context-comparison">
            <caption>Smaller context estimates</caption>
            <thead>
              <tr><th scope="col">Tokens</th><th scope="col">KV cache</th><th scope="col">VRAM balance</th></tr>
            </thead>
            <tbody>
              {comparisons.map(({ tokens, kvBytes, headroomBytes }) => (
                <tr key={tokens}>
                  <th scope="row">{tokens.toLocaleString('en-US')}</th>
                  <td>{formatBinaryBytes(kvBytes)}</td>
                  <td className={headroomBytes < 0 ? 'shortage' : undefined}>
                    {formatBinaryBytes(Math.abs(headroomBytes))} {headroomBytes < 0 ? 'short' : 'left'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="muted advisory-note">Only KV cache size changes in this comparison. Your settings stay the same.</p>
        </div>
      )}
      {display.reasons.length > 0 && (
        <ul className="advisory-reasons">
          {display.reasons.map(reason => <li key={reason}>{reason}</li>)}
        </ul>
      )}
      {isResidentModelBlocked(estimate) && (
        <p className="muted advisory-note">{RESIDENT_MODEL_NOTE}</p>
      )}
      {estimate.traced && (
        <details className="advisory-details">
          <summary>Assumptions used (traced)</summary>
          <dl className="advisory-grid">
            <div>
              <dt>Cache K / V</dt>
              <dd>{estimate.traced.cache_type_k ?? 'unknown'} / {estimate.traced.cache_type_v ?? 'unknown'}</dd>
            </div>
            <div>
              <dt>Runtime overhead</dt>
              <dd>{formatBinaryBytes(estimate.traced.runtime_overhead_bytes)}</dd>
            </div>
            <div>
              <dt>Reserve</dt>
              <dd>{formatBinaryBytes(estimate.traced.reserve_bytes)}</dd>
            </div>
            <div>
              <dt>n_parallel</dt>
              <dd>{estimate.traced.n_parallel ?? 'unknown'}</dd>
            </div>
          </dl>
        </details>
      )}
      {Array.isArray(estimate.assumptions) && estimate.assumptions.length > 0 && (
        <details className="advisory-details">
          <summary>Modeling assumptions</summary>
          <ul className="advisory-reasons">
            {estimate.assumptions.map(item => <li key={item}>{item}</li>)}
          </ul>
        </details>
      )}
      <p className="muted advisory-disclaimer">
        {estimate.disclaimer || 'Advisory estimate only; not a guarantee that the model will fit, load, or run.'}
        {' '}Load stays a manual action. {ADVISORY_ASSUMPTIONS_NOTE}
      </p>
    </div>
  );
}

export function ModelPicker({
  models,
  selectedPath,
  settings,
  loadedPath,
  loadedFileChanged,
  onInferenceStatus,
  refreshKey = 0,
  loading,
  nCtx,
  nGpuLayers,
  health,
  loadedAdapterCount = 0,
  adapters,
  attachedAdapters,
  onSelect,
  onLoad,
  onRefresh,
  onOpenHub,
  onSettingsChanged,
  onToggleAdapter,
  onSetAdapterScale,
}: ModelPickerProps) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState('');
  const [hfQuery, setHfQuery] = useState('');
  const [hfResults, setHfResults] = useState<HFModel[]>([]);
  const [typedPath, setTypedPath] = useState('');
  const [browser, setBrowser] = useState<'gguf' | 'directory' | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [scaleDrafts, setScaleDrafts] = useState<Record<string, string>>({});
  const containerRef = useRef<HTMLDivElement>(null);
  const panelRef = useRef<HTMLDivElement>(null);
  const [panelPos, setPanelPos] = useState<PanelPosition | null>(null);

  useEffect(() => {
    if (!open || loading || !onInferenceStatus) return;
    let active = true;
    let timer: number | undefined;
    async function refresh() {
      try {
        const status = await api.inferenceStatus();
        if (active) onInferenceStatus?.(status);
      } catch {
        // Retain the previous status while the local server is unavailable.
      } finally {
        if (active) timer = window.setTimeout(refresh, 3000);
      }
    }
    void refresh();
    return () => {
      active = false;
      window.clearTimeout(timer);
    };
  }, [open, loading, onInferenceStatus]);

  const updatePosition = () => {
    const anchor = containerRef.current;
    if (!anchor) return;
    const rect = anchor.getBoundingClientRect();
    const margin = 8;
    const width = Math.min(560, window.innerWidth - margin * 2);
    const left = Math.max(margin, Math.min(rect.left, window.innerWidth - width - margin));
    const spaceBelow = window.innerHeight - rect.bottom - margin * 2;
    const spaceAbove = rect.top - margin * 2;
    const dropUp = spaceBelow < 320 && spaceAbove > spaceBelow;
    const available = Math.max(140, dropUp ? spaceAbove : spaceBelow);
    const maxHeight = Math.min(600, available);
    // Always set an explicit top: the stylesheet gives .model-picker-panel a
    // default `top: calc(100% + 8px)` and, with a `bottom` only override, both
    // apply and push the panel below the viewport.
    const top = dropUp
      ? Math.max(margin, rect.top - margin - maxHeight)
      : rect.bottom + margin;
    setPanelPos({ left, top, width, maxHeight });
  };

  const toggleOpen = () => {
    if (!open) {
      updatePosition();
    }
    setOpen(value => !value);
  };

  // Keep the portaled panel anchored inside the viewport when the window is
  // resized (including minimized windows) or the page scrolls.
  useEffect(() => {
    if (!open) return;
    updatePosition();
    const onResize = () => updatePosition();
    const onScroll = () => updatePosition();
    window.addEventListener('resize', onResize);
    window.addEventListener('scroll', onScroll, true);
    return () => {
      window.removeEventListener('resize', onResize);
      window.removeEventListener('scroll', onScroll, true);
    };
  }, [open]);

  // Close when clicking anywhere outside the trigger or the portaled panel.
  useEffect(() => {
    if (!open) return;
    const onPointerDown = (event: MouseEvent) => {
      const target = event.target as Node;
      const insideTrigger = containerRef.current?.contains(target);
      const insidePanel = panelRef.current?.contains(target);
      if (!insideTrigger && !insidePanel) {
        setOpen(false);
      }
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        setOpen(false);
      }
    };
    document.addEventListener('mousedown', onPointerDown);
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('mousedown', onPointerDown);
      document.removeEventListener('keydown', onKeyDown);
    };
  }, [open]);

  const selected = models.find(model => model.path === selectedPath) || null;
  const advisory = useMemoryEstimate({
    model: selected,
    nCtx,
    nGpuLayers,
    attachedAdapters,
    loadedAdapterCount,
    refreshKey,
    enabled: open,
  });
  const present = useMemo(() => models.filter(model => model.exists !== false), [models]);
  const loadable = useMemo(() => present.filter(model => modelKind(model) === 'model'), [present]);
  const hiddenSafetensors = present.filter(model => modelKind(model) === 'safetensors').length;
  const hiddenOther = present.filter(model => {
    const kind = modelKind(model);
    return kind === 'adapter' || kind === 'projector' || kind === 'extra-shard';
  }).length;
  const filtered = useMemo(() => {
    const needle = query.trim().toLowerCase();
    const list = needle
      ? loadable.filter(model => `${model.name} ${model.path}`.toLowerCase().includes(needle))
      : loadable;
    return [...list].sort((a, b) => a.name.localeCompare(b.name));
  }, [loadable, query]);

  const registerAndSelect = async (path: string) => {
    setBusy(true);
    setError(null);
    try {
      const result = await api.registerModel(path);
      await onRefresh();
      onSelect(result.model);
      setOpen(false);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to register model');
    } finally {
      setBusy(false);
    }
  };

  const selectFolder = async (folder: string) => {
    setBusy(true);
    setError(null);
    try {
      await api.addScanRoot(folder);
      await api.scan();
      await onRefresh();
      // Resolves to the single GGUF inside the folder (or explains why it
      // cannot be loaded, e.g. a safetensors-only Hugging Face folder).
      const result = await api.registerModel(folder);
      await onRefresh();
      onSelect(result.model);
      setOpen(false);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to load model folder');
    } finally {
      setBusy(false);
    }
  };

  const browseFile = async () => {
    const native = await pickGgufFile();
    if (native) {
      await registerAndSelect(native);
      return;
    }
    setBrowser('gguf');
  };

  const browseFolder = async () => {
    const native = await pickDirectory();
    if (native) {
      await selectFolder(native);
      return;
    }
    setBrowser('directory');
  };

  const commitScaleDraft = (path: string, fallback: number) => {
    const draft = scaleDrafts[path];
    if (draft === undefined) return;
    const value = parseScaleDraft(draft, fallback);
    setScaleDrafts(prev => {
      const next = { ...prev };
      delete next[path];
      return next;
    });
    if (value !== fallback) onSetAdapterScale(path, value);
  };

  const enableHub = async () => {
    setBusy(true);
    setError(null);
    try {
      await api.updateSettings({ hf_opt_in: true });
      await onSettingsChanged();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to enable Hugging Face access');
    } finally {
      setBusy(false);
    }
  };

  const searchHub = async () => {
    if (!hfQuery.trim()) {
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const data = await api.hf.search(hfQuery.trim());
      setHfResults(data.models || []);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Hugging Face search failed');
    } finally {
      setBusy(false);
    }
  };

  const panel = open && panelPos ? createPortal(
    <div
      ref={panelRef}
      className="model-picker-panel"
      style={{
        position: 'fixed',
        left: panelPos.left,
        top: panelPos.top,
        bottom: 'auto',
        width: panelPos.width,
        maxHeight: panelPos.maxHeight,
        right: 'auto',
      }}
    >
      <input
        value={query}
        onChange={event => setQuery(event.target.value)}
        placeholder="Search local models"
      />

      <section className="advisory-section" aria-label="Memory advisory">
        <h4>
          Memory advisory · {selected ? selected.path : 'selected local GGUF'}
          {' '}({loadedPath ? `resident model: ${loadedPath}${loadedFileChanged ? ' (file changed on disk)' : ''}` : 'no resident model'})
        </h4>
        {selected && !advisory.skipReason && (
          <div className="estimate-refresh">
            <span className="muted" role="status">
              {advisory.expired ? 'Estimate expired.' : advisory.estimate ? 'Snapshot expires after 60 seconds.' : ''}
            </span>
            <button type="button" className="secondary" disabled={advisory.loading} onClick={advisory.refresh}>
              Refresh estimate
            </button>
          </div>
        )}
        {!selected ? (
          <p className="muted">Select a local GGUF model to see an advisory memory breakdown.</p>
        ) : advisory.skipReason ? (
          <p className="muted advisory-reason">{advisory.skipReason}</p>
        ) : advisory.loading ? (
          <p className="muted">Computing advisory estimate…</p>
        ) : advisory.error ? (
          <div className="error advisory-error">{advisory.error}</div>
        ) : advisory.estimate ? (
          <AdvisoryBreakdown estimate={advisory.estimate} health={health} />
        ) : null}
      </section>

      <section>
        <h4>Local models</h4>
        {filtered.length === 0 ? (
          <p className="muted">No local GGUF files detected yet.</p>
        ) : (
          filtered.map(model => (
            <button
              key={model.path}
              className={`picker-row ${model.path === selectedPath ? 'selected' : ''}`}
              onClick={() => {
                onSelect(model);
                setOpen(false);
              }}
            >
              <span>{model.name}</span>
              <span className="muted picker-meta">
                <span title="File size is a weight proxy only, not a fit verdict.">
                  {model.metadata?.quantization || model.format} · {formatBinaryBytes(model.size_bytes)} file
                </span>
              </span>
            </button>
          ))
        )}
        <p className="muted picker-hidden-note">
          File size is a weight proxy only, not a fit verdict. Use the memory advisory above for projected memory and headroom.
        </p>
        {(hiddenSafetensors > 0 || hiddenOther > 0) && (
          <p className="muted picker-hidden-note">
            {hiddenSafetensors > 0 && `${hiddenSafetensors} safetensors file${hiddenSafetensors === 1 ? '' : 's'} hidden — llama-server needs GGUF. `}
            {hiddenOther > 0 && `${hiddenOther} adapter/projector/extra-shard file${hiddenOther === 1 ? '' : 's'} hidden.`}
          </p>
        )}
      </section>

      <section>
        <h4>
          Adapters (LoRA)
          {attachedAdapters.filter(adapter => adapter.enabled).length > 0
            ? ` · ${attachedAdapters.filter(adapter => adapter.enabled).length} attached`
            : ''}
        </h4>
        {adapters.length === 0 ? (
          <p className="muted">No adapters in your inventory yet. Import them on the Adapters tab.</p>
        ) : (
          adapters.map(adapter => {
            const attached = attachedAdapters.find(item => item.path === adapter.path);
            const checked = !!attached?.enabled;
            const scale = attached?.scale ?? attached?.alpha ?? adapter.scale ?? adapter.alpha ?? 1;
            const draft = scaleDrafts[adapter.path];
            const adapterName = adapter.name || adapter.path.split('/').pop();
            return (
              <div key={adapter.path} className="picker-adapter-row">
                <label>
                  <input
                    type="checkbox"
                    checked={checked}
                    onChange={() => onToggleAdapter(adapter)}
                  />
                  <span>{adapterName}</span>
                </label>
                {adapter.role && <span className="muted">{adapter.role}</span>}
                {checked && (
                  <>
                    <span
                      className="adapter-scale-label"
                      title="LoRA strength (scale): 0 turns the adapter off; 1 applies it at full trained strength; 0.33 blends roughly one third of the adapter into the base model. When stacking several adapters keep their sum near 1.0 so they don't drown out the base model."
                    >
                      Strength <span className="info-dot" aria-hidden="true">?</span>
                    </span>
                    <input
                      type="number"
                      className="adapter-scale"
                      min={0}
                      max={2}
                      step="any"
                      value={draft ?? String(scale)}
                      title="LoRA strength (scale): 0 = off, 1 = full trained strength, 0.33 ≈ one third blended in. With several adapters, keep the sum near 1.0."
                      aria-label={`LoRA strength for ${adapterName}`}
                      onChange={event => setScaleDrafts(prev => ({ ...prev, [adapter.path]: event.target.value }))}
                      onBlur={() => commitScaleDraft(adapter.path, scale)}
                      onKeyDown={event => {
                        if (event.key === 'Enter') commitScaleDraft(adapter.path, scale);
                      }}
                    />
                  </>
                )}
              </div>
            );
          })
        )}
        <p className="muted">Enabled adapters load with the model when you press Load.</p>
      </section>

      <section>
        <h4>Hugging Face</h4>
        {!settings?.hf_opt_in ? (
          <button className="primary" onClick={() => void enableHub()} disabled={busy}>
            Enable Hugging Face search
          </button>
        ) : (
          <div className="picker-search">
            <input
              value={hfQuery}
              onChange={event => setHfQuery(event.target.value)}
              placeholder="Search Hugging Face"
            />
            <button onClick={() => void searchHub()} disabled={busy || !hfQuery.trim()}>Search</button>
            {hfResults.map(item => (
              <button key={item.id} className="picker-row" onClick={onOpenHub}>
                {item.id}
              </button>
            ))}
          </div>
        )}
      </section>

      <section>
        <h4>Custom path</h4>
        <p className="muted">Browse a GGUF file, pick a model folder, or type an absolute path. A folder must contain one GGUF model; safetensors folders need conversion to GGUF first.</p>
        <div className="picker-search">
          <button onClick={() => void browseFile()} disabled={busy}>Browse GGUF</button>
          <button onClick={() => void browseFolder()} disabled={busy}>Browse folder</button>
        </div>
        <div className="picker-search">
          <input
            value={typedPath}
            onChange={event => setTypedPath(event.target.value)}
            placeholder="/absolute/path/to/model.gguf or folder"
          />
          <button onClick={() => void registerAndSelect(typedPath.trim())} disabled={busy || !typedPath.trim()}>
            Use path
          </button>
        </div>
      </section>
      {error && <div className="error">Error: {error}</div>}
    </div>,
    document.body,
  ) : null;

  const advisoryTitle = advisory.estimate
    ? `${advisoryDisplay(advisory.estimate, health).statusLabel} · advisory memory ${formatBinaryBytes(advisory.estimate.components?.estimated_total_bytes)} · free VRAM ${formatBinaryBytes(advisory.estimate.free_vram_bytes)}`
    : advisory.skipReason || advisory.error || 'Open for memory advisory';

  return (
    <div className="model-picker" ref={containerRef}>
      <button className="secondary model-picker-toggle" onClick={toggleOpen} title={advisoryTitle}>
        {selected ? selected.name : 'Select model'}
      </button>
      {selected && (loadedFileChanged || selected.path !== loadedPath) && (
        <button className="primary" onClick={onLoad} disabled={loading}>
          {loading ? 'Loading...' : 'Load'}
        </button>
      )}
      {panel}
      {browser && (
        <DirectoryBrowser
          title={browser === 'gguf' ? 'Choose a GGUF file' : 'Choose a model folder'}
          mode={browser}
          onClose={() => setBrowser(null)}
          onPick={path => {
            setBrowser(null);
            if (browser === 'gguf') {
              void registerAndSelect(path);
            } else {
              void selectFolder(path);
            }
          }}
        />
      )}
    </div>
  );
}
