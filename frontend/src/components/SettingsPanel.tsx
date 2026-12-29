import { useState, useEffect, useRef } from 'react';
import { api } from '../api/client';
import type { LayoutConfig, NavTab, Settings } from '../types';
import { pickDirectory } from '../desktopBridge';
import {
  ADVISORY_CACHE_TYPES,
  UNSET,
  buildAdvisoryPatch,
  draftsFromSettings,
  type AdvisoryDirty,
  type AdvisoryDrafts,
  type AdvisoryErrors,
  type AdvisorySettingKey,
} from '../lib/settingsAssumptions';
import { DirectoryBrowser } from './DirectoryBrowser';

function focusableElements(root: HTMLElement): HTMLElement[] {
  const selector = 'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';
  return Array.from(root.querySelectorAll<HTMLElement>(selector)).filter(
    element => !element.hasAttribute('disabled') && element.getAttribute('aria-hidden') !== 'true',
  );
}


interface SettingsPanelProps {
  onClose: () => void;
  layout: LayoutConfig;
  onLayoutChange: (patch: Partial<LayoutConfig>) => void;
  onSettingsChanged?: () => Promise<void> | void;
}

const ADVISORY_EXPLANATION =
  'Advisory assumptions only: these values feed the offline memory estimate when no matching launch flags are available. They never change model launch settings. Load Model uses the actual provider/config flags (for example --cache-type-k/-ctk and --cache-type-v/-ctv), which take precedence for a loaded model. Blank means unset (the estimate stays unknown); 0 is an explicit zero-byte assumption. While a model is resident in VRAM, free VRAM already includes its allocation, so the backend withholds a headroom verdict until you unload it.';

const NAV_OPTIONS: Array<{ id: NavTab; label: string }> = [
  { id: 'hub', label: 'Model hub' },
  { id: 'models', label: 'Models' },
  { id: 'library', label: 'Library (files)' },
  { id: 'adapters', label: 'Adapters' },
  { id: 'bench', label: 'Bench' },
  { id: 'profiles', label: 'Profiles' },
  { id: 'skills', label: 'Skills & Hooks' },
];

export function SettingsPanel({ onClose, layout, onLayoutChange, onSettingsChanged }: SettingsPanelProps) {
  const [settings, setSettings] = useState<Settings | null>(null);
  const [scanRoots, setScanRoots] = useState<string[]>([]);
  const [newRoot, setNewRoot] = useState<string>('');
  const [hfOptIn, setHfOptIn] = useState(false);
  const [fileToolsEnabled, setFileToolsEnabled] = useState(false);
  const [vllmOptIn, setVllmOptIn] = useState(false);
  const [advisoryDrafts, setAdvisoryDrafts] = useState<AdvisoryDrafts>(() => draftsFromSettings(null));
  const [advisoryDirty, setAdvisoryDirty] = useState<AdvisoryDirty>({});
  const [advisoryErrors, setAdvisoryErrors] = useState<AdvisoryErrors>({});
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [hfQuery, setHfQuery] = useState('');
  const [hfResults, setHfResults] = useState<Array<{ id: string }>>([]);
  const [browserOpen, setBrowserOpen] = useState(false);
  const panelRef = useRef<HTMLDivElement>(null);
  const browserLayerRef = useRef<HTMLDivElement | null>(null);
  const onCloseRef = useRef(onClose);
  const browserOpenRef = useRef(browserOpen);
  const browseButtonRef = useRef<HTMLButtonElement>(null);
  onCloseRef.current = onClose;
  useEffect(() => {
    if (browserOpenRef.current && !browserOpen) {
      const button = browseButtonRef.current;
      (button && !button.disabled ? button : panelRef.current)?.focus();
    }
    browserOpenRef.current = browserOpen;
  }, [browserOpen]);

  useEffect(() => {
    let active = true;
    void fetchSettings(() => active);
    void fetchScanRoots();
    return () => { active = false; };
  }, []);

  useEffect(() => {
    const previouslyFocused = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    panelRef.current?.focus();
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        event.stopPropagation();
        if (browserOpenRef.current) {
          setBrowserOpen(false);
          return;
        }
        onCloseRef.current();
        return;
      }
      if (event.key !== 'Tab') return;
      // The nested DirectoryBrowser traps its own Tab focus lifecycle.
      if (browserOpenRef.current) return;
      const container = panelRef.current;
      if (!container) return;
      const items = focusableElements(container);
      if (items.length === 0) return;
      const first = items[0];
      const last = items[items.length - 1];
      const activeEl = document.activeElement;
      if (event.shiftKey) {
        if (activeEl === first || activeEl === container || !container.contains(activeEl)) {
          event.preventDefault();
          last.focus();
        }
      } else if (activeEl === last || activeEl === container || !container.contains(activeEl)) {
        event.preventDefault();
        first.focus();
      }
    };
    const blockPointer = (event: Event) => {
      const container = browserOpenRef.current ? browserLayerRef.current : panelRef.current;
      if (!container) return;
      const target = event.target;
      if (target instanceof Node && !container.contains(target)) {
        event.preventDefault();
        event.stopPropagation();
      }
    };
    document.addEventListener('keydown', onKeyDown, true);
    document.addEventListener('pointerdown', blockPointer, true);
    document.addEventListener('click', blockPointer, true);
    return () => {
      document.removeEventListener('keydown', onKeyDown, true);
      document.removeEventListener('pointerdown', blockPointer, true);
      document.removeEventListener('click', blockPointer, true);
      previouslyFocused?.focus();
    };
  }, []);

  const applySettings = (data: Settings) => {
    setSettings(data);
    setHfOptIn(!!data.hf_opt_in);
    setFileToolsEnabled(!!data.file_tools_enabled);
    setVllmOptIn(!!data.vllm_opt_in);
    setAdvisoryDrafts(draftsFromSettings(data));
    setAdvisoryDirty({});
    setAdvisoryErrors({});
  };

  const fetchSettings = async (active: () => boolean) => {
    try {
      const data = await api.settings();
      if (!active()) return;
      applySettings(data);
    } catch (e) {
      if (active()) setError(e instanceof Error ? e.message : 'Failed to fetch settings');
    } finally {
      if (active()) setLoading(false);
    }
  };

  const setAdvisoryField = (key: AdvisorySettingKey, value: string) => {
    setAdvisoryDrafts(prev => ({ ...prev, [key]: value }));
    setAdvisoryDirty(prev => ({ ...prev, [key]: true }));
    setAdvisoryErrors(prev => {
      if (!prev[key]) return prev;
      const next = { ...prev };
      delete next[key];
      return next;
    });
  };

  const fetchScanRoots = async () => {
    try {
      const data = await api.scanRoots();
      setScanRoots(data.roots || []);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to fetch scan roots');
    }
  };


  const handleHfSearch = async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await api.hf.search(hfQuery.trim());
      setHfResults(data.models || []);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Hugging Face search failed');
    } finally {
      setLoading(false);
    }
  };

  const handleSaveSettings = async () => {
    const { patch, errors } = buildAdvisoryPatch(advisoryDrafts, advisoryDirty);
    if (Object.keys(errors).length > 0) {
      setAdvisoryErrors(errors);
      setError('Fix the highlighted advisory inputs before saving.');
      return;
    }
    setLoading(true);
    setError(null);
    setAdvisoryErrors({});
    try {
      if (settings && hfOptIn !== !!settings.hf_opt_in) patch.hf_opt_in = hfOptIn;
      if (settings && fileToolsEnabled !== !!settings.file_tools_enabled) patch.file_tools_enabled = fileToolsEnabled;
      if (settings && vllmOptIn !== !!settings.vllm_opt_in) patch.vllm_opt_in = vllmOptIn;
      const updated = await api.updateSettings(patch);
      applySettings(updated);
      await onSettingsChanged?.();
    } catch (e) {
      // Keep dirty drafts and errors intact so a failed save never discards edits.
      setError(e instanceof Error ? e.message : 'Save settings failed');
    } finally {
      setLoading(false);
    }
  };

  const handleAddRoot = async () => {
    if (!newRoot.trim()) return;
    setLoading(true);
    setError(null);
    try {
      await api.addScanRoot(newRoot.trim());
      const data = await api.scanRoots();
      setScanRoots(data.roots || []);
      setNewRoot('');
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Add scan root failed');
    } finally {
      setLoading(false);
    }
  };

  const handleScan = async () => {
    setLoading(true);
    setError(null);
    try {
      await api.scan();
      alert('Scan complete');
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Scan failed');
    } finally {
      setLoading(false);
    }
  };

  return (
    <>
      <div
        className="settings-backdrop"
        aria-hidden="true"
        style={{ position: 'fixed', inset: 0, zIndex: 999, background: 'rgba(0, 0, 0, 0.45)' }}
        onPointerDown={event => event.preventDefault()}
      />
      <div
      className="settings-panel"
      ref={panelRef}
      role="dialog"
      aria-modal="true"
      aria-labelledby="settings-title"
      tabIndex={-1}
    >
      <div className="settings-header">
        <h3 id="settings-title">Settings</h3>
        <button onClick={onClose} aria-label="Close settings">✕</button>
      </div>
      
      <div className="settings-section">
        <h4>Hugging Face Integration</h4>
        <label>
          <input
            type="checkbox"
            disabled={loading || !settings}
            checked={hfOptIn}
            onChange={e => setHfOptIn(e.target.checked)}
          />
          Enable Hugging Face Hub access (opt-in)
        </label>
        {hfOptIn && (
          <div className="hf-search">
            <input
              type="text"
              value={hfQuery}
              onChange={e => setHfQuery(e.target.value)}
              placeholder="Search models..."
            />
            <button onClick={handleHfSearch} disabled={loading || !hfQuery.trim()}>Search</button>
            {hfResults.map(item => (
              <div key={item.id}>{item.id}</div>
            ))}
          </div>
        )}
      </div>

      <div className="settings-section">
        <h4>vLLM backend</h4>
        <label>
          <input
            type="checkbox"
            disabled={loading || !settings}
            checked={vllmOptIn}
            onChange={e => setVllmOptIn(e.target.checked)}
          />
          Enable optional vLLM HTTP backend (requires quantized weights on 16 GB VRAM)
        </label>
      </div>

      <div className="settings-section">
        <h4>File Tools</h4>
        <label>
          <input
            type="checkbox"
            disabled={loading || !settings}
            checked={fileToolsEnabled}
            onChange={e => setFileToolsEnabled(e.target.checked)}
          />
          Enable file read/write access
        </label>
        <div className="config-row">
          <label>File tools must be enabled separately</label>
        </div>
      </div>

      <div className="settings-section">
        <h4>Model Discovery Scan Roots</h4>
        <ul>
          {scanRoots.map((root, index) => (
            <li key={index}>{root}</li>
          ))}
        </ul>
        <div className="add-root">
          <input
            type="text"
            value={newRoot}
            onChange={e => setNewRoot(e.target.value)}
            placeholder="Absolute path"
          />
          <button onClick={handleAddRoot} disabled={loading}>Add Root</button>
          <button
            ref={browseButtonRef}
            onClick={async () => {
              const native = await pickDirectory();
              if (native) {
                setNewRoot(native);
                setLoading(true);
                try {
                  await api.addScanRoot(native);
                  const data = await api.scanRoots();
                  setScanRoots(data.roots || []);
                  setNewRoot('');
                } catch (e) {
                  setError(e instanceof Error ? e.message : 'Add scan root failed');
                } finally {
                  setLoading(false);
                }
              } else {
                setBrowserOpen(true);
              }
            }}
            disabled={loading}
          >
            Browse
          </button>
        </div>
        {browserOpen && (
          <div className="directory-browser-layer" ref={browserLayerRef} style={{ position: 'relative', zIndex: 1002 }}>
          <DirectoryBrowser
            title="Choose a scan root"
            mode="directory"
            onClose={() => setBrowserOpen(false)}
            onPick={async path => {
              setBrowserOpen(false);
              setLoading(true);
              try {
                await api.addScanRoot(path);
                const data = await api.scanRoots();
                setScanRoots(data.roots || []);
              } catch (e) {
                setError(e instanceof Error ? e.message : 'Add scan root failed');
              } finally {
                setLoading(false);
              }
            }}
          />
          </div>
        )}
        <button onClick={handleScan} disabled={loading} className="secondary">Scan Now</button>
      </div>

      <div className="settings-section">
        <h4>Sidebar &amp; layout</h4>
        <div className="config-row">
          <label htmlFor="layout-sidebar-width">Sidebar width: {layout.sidebarWidth}px</label>
          <input
            id="layout-sidebar-width"
            type="range"
            min={200}
            max={460}
            step={10}
            value={layout.sidebarWidth}
            aria-label="Sidebar width"
            onChange={e => onLayoutChange({ sidebarWidth: Number(e.target.value) })}
          />
        </div>
        <div className="config-row">
          <label htmlFor="layout-recents-scale">Chat list text size: {Math.round(layout.recentsScale * 100)}%</label>
          <input
            id="layout-recents-scale"
            type="range"
            min={0.7}
            max={1.2}
            step={0.05}
            value={layout.recentsScale}
            aria-label="Chat list text size"
            onChange={e => onLayoutChange({ recentsScale: Number(e.target.value) })}
          />
        </div>
        <label>
          <input
            type="checkbox"
            checked={layout.showProjects}
            onChange={e => onLayoutChange({ showProjects: e.target.checked })}
          />
          Show Projects section in sidebar
        </label>
        <label>
          <input
            type="checkbox"
            checked={layout.showRecents}
            onChange={e => onLayoutChange({ showRecents: e.target.checked })}
          />
          Show Recents (chat list) section in sidebar
        </label>
        <div className="layout-nav-toggles">
          <span className="muted">Visible sidebar tabs:</span>
          {NAV_OPTIONS.map(option => (
            <label key={option.id}>
              <input
                type="checkbox"
                checked={!layout.hiddenNav.includes(option.id)}
                onChange={e =>
                  onLayoutChange({
                    hiddenNav: e.target.checked
                      ? layout.hiddenNav.filter(id => id !== option.id)
                      : [...layout.hiddenNav, option.id],
                  })
                }
              />
              {option.label}
            </label>
          ))}
        </div>
        <button
          type="button"
          onClick={() => onLayoutChange({ sidebarWidth: 260, recentsScale: 1, showProjects: true, showRecents: true, hiddenNav: [] })}
        >
          Reset layout
        </button>
      </div>

      <div className="settings-section advisory-settings">
        <h4>Memory Advisory Assumptions</h4>
        <p className="muted advisory-settings-explanation">{ADVISORY_EXPLANATION}</p>
        <div className="advisory-setting-row">
          <label htmlFor="advisory-cache-k">KV cache type K</label>
          <select
            id="advisory-cache-k"
            value={advisoryDrafts.memory_estimate_cache_type_k}
            onChange={e => setAdvisoryField('memory_estimate_cache_type_k', e.target.value)}
            disabled={loading}
          >
            <option value={UNSET}>Unset (no assumption)</option>
            {ADVISORY_CACHE_TYPES.map(type => (
              <option key={type} value={type}>{type}</option>
            ))}
            {advisoryDrafts.memory_estimate_cache_type_k !== UNSET &&
              !ADVISORY_CACHE_TYPES.includes(advisoryDrafts.memory_estimate_cache_type_k as typeof ADVISORY_CACHE_TYPES[number]) && (
                <option value={advisoryDrafts.memory_estimate_cache_type_k}>
                  {advisoryDrafts.memory_estimate_cache_type_k} (from server)
                </option>
              )}
          </select>
          <button
            type="button"
            className="secondary"
            onClick={() => setAdvisoryField('memory_estimate_cache_type_k', UNSET)}
            disabled={loading || advisoryDrafts.memory_estimate_cache_type_k === UNSET}
          >
            Clear
          </button>
          {advisoryErrors.memory_estimate_cache_type_k && (
            <span className="error">{advisoryErrors.memory_estimate_cache_type_k}</span>
          )}
        </div>
        <div className="advisory-setting-row">
          <label htmlFor="advisory-cache-v">KV cache type V</label>
          <select
            id="advisory-cache-v"
            value={advisoryDrafts.memory_estimate_cache_type_v}
            onChange={e => setAdvisoryField('memory_estimate_cache_type_v', e.target.value)}
            disabled={loading}
          >
            <option value={UNSET}>Unset (no assumption)</option>
            {ADVISORY_CACHE_TYPES.map(type => (
              <option key={type} value={type}>{type}</option>
            ))}
            {advisoryDrafts.memory_estimate_cache_type_v !== UNSET &&
              !ADVISORY_CACHE_TYPES.includes(advisoryDrafts.memory_estimate_cache_type_v as typeof ADVISORY_CACHE_TYPES[number]) && (
                <option value={advisoryDrafts.memory_estimate_cache_type_v}>
                  {advisoryDrafts.memory_estimate_cache_type_v} (from server)
                </option>
              )}
          </select>
          <button
            type="button"
            className="secondary"
            onClick={() => setAdvisoryField('memory_estimate_cache_type_v', UNSET)}
            disabled={loading || advisoryDrafts.memory_estimate_cache_type_v === UNSET}
          >
            Clear
          </button>
          {advisoryErrors.memory_estimate_cache_type_v && (
            <span className="error">{advisoryErrors.memory_estimate_cache_type_v}</span>
          )}
        </div>
        <div className="advisory-setting-row">
          <label htmlFor="advisory-overhead">Runtime overhead (MiB)</label>
          <input
            id="advisory-overhead"
            type="text"
            inputMode="decimal"
            value={advisoryDrafts.memory_estimate_runtime_overhead_bytes}
            onChange={e => setAdvisoryField('memory_estimate_runtime_overhead_bytes', e.target.value)}
            placeholder="Unset (blank)"
            disabled={loading}
          />
          <button
            type="button"
            className="secondary"
            onClick={() => setAdvisoryField('memory_estimate_runtime_overhead_bytes', '')}
            disabled={loading || advisoryDrafts.memory_estimate_runtime_overhead_bytes === ''}
          >
            Clear
          </button>
          {advisoryErrors.memory_estimate_runtime_overhead_bytes && (
            <span className="error">{advisoryErrors.memory_estimate_runtime_overhead_bytes}</span>
          )}
        </div>
        <div className="advisory-setting-row">
          <label htmlFor="advisory-reserve">Reserve (MiB)</label>
          <input
            id="advisory-reserve"
            type="text"
            inputMode="decimal"
            value={advisoryDrafts.memory_estimate_reserve_bytes}
            onChange={e => setAdvisoryField('memory_estimate_reserve_bytes', e.target.value)}
            placeholder="Unset (blank)"
            disabled={loading}
          />
          <button
            type="button"
            className="secondary"
            onClick={() => setAdvisoryField('memory_estimate_reserve_bytes', '')}
            disabled={loading || advisoryDrafts.memory_estimate_reserve_bytes === ''}
          >
            Clear
          </button>
          {advisoryErrors.memory_estimate_reserve_bytes && (
            <span className="error">{advisoryErrors.memory_estimate_reserve_bytes}</span>
          )}
        </div>
      </div>

      <div className="settings-section">
        <h4>Privacy & Telemetry</h4>
        <p className="privacy-notice">✓ No telemetry collected
        <br />✓ All processing local
        <br />✓ No forced system prompts
        <br />✓ User controls all prompts</p>
      </div>

      <div className="settings-actions">
        <button onClick={handleSaveSettings} className="primary" disabled={loading}>Save Settings</button>
        <button onClick={onClose}>Close</button>
      </div>
      {error && <div className="error">Error: {error}</div>}
    </div>
    </>
  );
}
