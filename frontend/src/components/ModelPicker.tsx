import { useEffect, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { api } from '../api/client';
import { pickDirectory, pickGgufFile } from '../desktopBridge';
import type { HFModel, LoRAAdapter, ModelRecord, Settings } from '../types';
import { DirectoryBrowser } from './DirectoryBrowser';

interface ModelPickerProps {
  models: ModelRecord[];
  selectedPath?: string;
  settings: Settings | null;
  loadedPath?: string;
  loading: boolean;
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

function formatSize(bytes: number): string {
  const gb = bytes / (1024 * 1024 * 1024);
  if (gb >= 1) {
    return `${gb.toFixed(2)} GB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function fitLabel(fit?: string): string {
  if (fit === 'fits') return 'Fits GPU';
  if (fit === 'too-large') return 'Too large';
  return 'Tight fit';
}

type ModelKind = 'model' | 'safetensors' | 'adapter' | 'projector' | 'extra-shard';

function modelKind(model: ModelRecord): ModelKind {
  if (model.format !== 'gguf') {
    return 'safetensors';
  }
  const lower = model.name.toLowerCase();
  if (lower.startsWith('mmproj') || lower.startsWith('mtp-')) {
    return 'projector';
  }
  if (lower.includes('lora') || lower.includes('adapter')) {
    return 'adapter';
  }
  const shard = lower.match(/-(\d{5})-of-(\d{5})\.gguf$/);
  if (shard && Number(shard[1]) > 1) {
    return 'extra-shard';
  }
  return 'model';
}

export function ModelPicker({
  models,
  selectedPath,
  settings,
  loadedPath,
  loading,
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
  const containerRef = useRef<HTMLDivElement>(null);
  const panelRef = useRef<HTMLDivElement>(null);
  const [panelPos, setPanelPos] = useState<PanelPosition | null>(null);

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
                <span className={`fit-badge ${model.fit || 'tight'}`}>{fitLabel(model.fit)}</span>
                {model.metadata?.quantization || model.format} · {formatSize(model.size_bytes)}
              </span>
            </button>
          ))
        )}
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
          {attachedAdapters.length > 0 ? ` · ${attachedAdapters.length} attached` : ''}
        </h4>
        {adapters.length === 0 ? (
          <p className="muted">No adapters in your inventory yet. Import them on the Adapters tab.</p>
        ) : (
          adapters.map(adapter => {
            const attached = attachedAdapters.find(item => item.path === adapter.path);
            const checked = !!attached;
            const scale = attached?.scale ?? attached?.alpha ?? adapter.scale ?? adapter.alpha ?? 1;
            return (
              <div key={adapter.path} className="picker-adapter-row">
                <label>
                  <input
                    type="checkbox"
                    checked={checked}
                    onChange={() => onToggleAdapter(adapter)}
                  />
                  <span>{adapter.name || adapter.path.split('/').pop()}</span>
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
                      step={0.05}
                      value={scale}
                      title="LoRA strength (scale): 0 = off, 1 = full trained strength, 0.33 ≈ one third blended in. With several adapters, keep the sum near 1.0."
                      onChange={event => onSetAdapterScale(adapter.path, Number(event.target.value))}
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

  return (
    <div className="model-picker" ref={containerRef}>
      <button className="secondary model-picker-toggle" onClick={toggleOpen}>
        {selected ? selected.name : 'Select model'}
      </button>
      {selected && selected.path !== loadedPath && (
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
