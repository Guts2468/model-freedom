import { useEffect, useMemo, useRef, useState } from 'react';
import { api } from '../api/client';
import { pickDirectory, pickGgufFile } from '../desktopBridge';
import type { HFModel, ModelRecord, Settings } from '../types';
import { DirectoryBrowser } from './DirectoryBrowser';

interface ModelPickerProps {
  models: ModelRecord[];
  selectedPath?: string;
  settings: Settings | null;
  loadedPath?: string;
  loading: boolean;
  onSelect: (model: ModelRecord) => void;
  onLoad: () => void;
  onRefresh: () => Promise<void> | void;
  onOpenHub: () => void;
  onSettingsChanged: () => Promise<void> | void;
}

function formatSize(bytes: number): string {
  const gb = bytes / (1024 * 1024 * 1024);
  if (gb >= 1) {
    return `${gb.toFixed(2)} GB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function isFineTuned(model: ModelRecord): boolean {
  const haystack = `${model.path} ${model.name}`.toLowerCase();
  return haystack.includes('lora') || haystack.includes('adapter') || haystack.includes('finetun');
}

export function ModelPicker({
  models,
  selectedPath,
  settings,
  loadedPath,
  loading,
  onSelect,
  onLoad,
  onRefresh,
  onOpenHub,
  onSettingsChanged,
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
  const [panel, setPanel] = useState<{ dropUp: boolean; maxHeight: number }>({ dropUp: false, maxHeight: 480 });

  const toggleOpen = () => {
    if (!open && containerRef.current) {
      const rect = containerRef.current.getBoundingClientRect();
      // Measure the nearest clipping ancestor rather than the viewport: the
      // chat container clips overflow below the top bar and status banner.
      let bounds = { top: 0, bottom: window.innerHeight };
      let node = containerRef.current.parentElement;
      while (node) {
        const style = window.getComputedStyle(node);
        if (/(hidden|auto|scroll|clip)/.test(`${style.overflow} ${style.overflowY}`)) {
          const nodeRect = node.getBoundingClientRect();
          bounds = { top: nodeRect.top, bottom: nodeRect.bottom };
          break;
        }
        node = node.parentElement;
      }
      const spaceBelow = bounds.bottom - rect.bottom - 8;
      const spaceAbove = rect.top - bounds.top - 8;
      const dropUp = spaceBelow < 360 && spaceAbove > spaceBelow;
      setPanel({
        dropUp,
        maxHeight: Math.max(0, Math.min(520, dropUp ? spaceAbove : spaceBelow)),
      });
    }
    setOpen(value => !value);
  };

  // Close the picker when clicking anywhere outside it or pressing Escape.
  useEffect(() => {
    if (!open) return;
    const onPointerDown = (event: MouseEvent) => {
      if (containerRef.current && !containerRef.current.contains(event.target as Node)) {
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
  const filtered = useMemo(() => {
    const needle = query.trim().toLowerCase();
    if (!needle) {
      return models;
    }
    return models.filter(model => `${model.name} ${model.path}`.toLowerCase().includes(needle));
  }, [models, query]);
  const localModels = filtered.filter(model => !isFineTuned(model));
  const fineTuned = filtered.filter(isFineTuned);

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
      setBusy(true);
      try {
        await api.addScanRoot(native);
        await api.scan();
        await onRefresh();
      } catch (e) {
        setError(e instanceof Error ? e.message : 'Failed to add folder');
      } finally {
        setBusy(false);
      }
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
      {open && (
        <div
          className={`model-picker-panel ${panel.dropUp ? 'drop-up' : ''}`}
          style={{ maxHeight: panel.maxHeight }}
        >
          <input
            value={query}
            onChange={event => setQuery(event.target.value)}
            placeholder="Search local models"
          />

          <section>
            <h4>Local models</h4>
            {localModels.length === 0 ? (
              <p className="muted">No local GGUF files detected yet.</p>
            ) : (
              localModels.map(model => (
                <button
                  key={model.path}
                  className={`picker-row ${model.path === selectedPath ? 'selected' : ''}`}
                  onClick={() => {
                    onSelect(model);
                    setOpen(false);
                  }}
                >
                  <span>{model.name}</span>
                  <span className="muted">
                    {model.metadata?.quantization || model.format} · {formatSize(model.size_bytes)}
                  </span>
                </button>
              ))
            )}
          </section>

          <section>
            <h4>Fine-tuned / local-exported</h4>
            {fineTuned.length === 0 ? (
              <p className="muted">No fine-tuned or exported models indexed.</p>
            ) : (
              fineTuned.map(model => (
                <button
                  key={model.path}
                  className={`picker-row ${model.path === selectedPath ? 'selected' : ''}`}
                  onClick={() => {
                    onSelect(model);
                    setOpen(false);
                  }}
                >
                  <span>{model.name}</span>
                  <span className="muted">{formatSize(model.size_bytes)}</span>
                </button>
              ))
            )}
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
            <p className="muted">Heretic and abliterated models stay on this local path. Browse a file or type an absolute path.</p>
            <div className="picker-search">
              <button onClick={() => void browseFile()} disabled={busy}>Browse GGUF</button>
              <button onClick={() => void browseFolder()} disabled={busy}>Browse folder</button>
            </div>
            <div className="picker-search">
              <input
                value={typedPath}
                onChange={event => setTypedPath(event.target.value)}
                placeholder="/absolute/path/to/model.gguf"
              />
              <button onClick={() => void registerAndSelect(typedPath.trim())} disabled={busy || !typedPath.trim()}>
                Use path
              </button>
            </div>
          </section>
          {error && <div className="error">Error: {error}</div>}
        </div>
      )}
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
              void (async () => {
                setBusy(true);
                setError(null);
                try {
                  await api.addScanRoot(path);
                  await api.scan();
                  await onRefresh();
                } catch (e) {
                  setError(e instanceof Error ? e.message : 'Failed to add folder');
                } finally {
                  setBusy(false);
                }
              })();
            }
          }}
        />
      )}
    </div>
  );
}
