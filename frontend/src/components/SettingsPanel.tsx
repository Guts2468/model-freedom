import { useState, useEffect } from 'react';
import { api } from '../api/client';
import type { LayoutConfig, NavTab, Settings } from '../types';
import { pickDirectory } from '../desktopBridge';
import { DirectoryBrowser } from './DirectoryBrowser';

interface SettingsPanelProps {
  onClose: () => void;
  layout: LayoutConfig;
  onLayoutChange: (patch: Partial<LayoutConfig>) => void;
}

const NAV_OPTIONS: Array<{ id: NavTab; label: string }> = [
  { id: 'hub', label: 'Model hub' },
  { id: 'models', label: 'Models' },
  { id: 'library', label: 'Library (files)' },
  { id: 'adapters', label: 'Adapters' },
  { id: 'bench', label: 'Bench' },
  { id: 'profiles', label: 'Profiles' },
  { id: 'skills', label: 'Skills & Hooks' },
];

export function SettingsPanel({ onClose, layout, onLayoutChange }: SettingsPanelProps) {
  const [, setSettings] = useState<Settings | null>(null);
  const [scanRoots, setScanRoots] = useState<string[]>([]);
  const [newRoot, setNewRoot] = useState<string>('');
  const [hfOptIn, setHfOptIn] = useState(false);
  const [fileToolsEnabled, setFileToolsEnabled] = useState(false);
  const [vllmOptIn, setVllmOptIn] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [hfQuery, setHfQuery] = useState('');
  const [hfResults, setHfResults] = useState<Array<{ id: string }>>([]);
  const [browserOpen, setBrowserOpen] = useState(false);

  useEffect(() => {
    fetchSettings();
    fetchScanRoots();
  }, []);

  const fetchSettings = async () => {
    try {
      const data = await api.settings();
      setSettings(data);
      setHfOptIn(!!data.hf_opt_in);
      setFileToolsEnabled(!!data.file_tools_enabled);
      setVllmOptIn(!!data.vllm_opt_in);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to fetch settings');
    }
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
    setLoading(true);
    setError(null);
    try {
      await api.updateSettings({ hf_opt_in: hfOptIn, file_tools_enabled: fileToolsEnabled, vllm_opt_in: vllmOptIn });
      const data = await api.settings();
      setSettings(data);
    } catch (e) {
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
    <div className="settings-panel">
      <div className="settings-header">
        <h3>Settings</h3>
        <button onClick={onClose}>✕</button>
      </div>
      
      <div className="settings-section">
        <h4>Hugging Face Integration</h4>
        <label>
          <input
            type="checkbox"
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
        )}
        <button onClick={handleScan} disabled={loading} className="secondary">Scan Now</button>
      </div>

      <div className="settings-section">
        <h4>Sidebar &amp; layout</h4>
        <div className="config-row">
          <label>Sidebar width: {layout.sidebarWidth}px</label>
          <input
            type="range"
            min={200}
            max={460}
            step={10}
            value={layout.sidebarWidth}
            onChange={e => onLayoutChange({ sidebarWidth: Number(e.target.value) })}
          />
        </div>
        <div className="config-row">
          <label>Chat list text size: {Math.round(layout.recentsScale * 100)}%</label>
          <input
            type="range"
            min={0.7}
            max={1.2}
            step={0.05}
            value={layout.recentsScale}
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
  );
}
