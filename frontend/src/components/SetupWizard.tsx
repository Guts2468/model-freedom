import { useEffect, useState } from 'react';
import { api } from '../api/client';
import { pickDirectory, pickGgufFile } from '../desktopBridge';
import type { HealthStatus } from '../types';
import { DirectoryBrowser } from './DirectoryBrowser';

interface SetupWizardProps {
  onComplete: (modelPath?: string) => void;
}

export function SetupWizard({ onComplete }: SetupWizardProps) {
  const [step, setStep] = useState<1 | 2 | 3>(1);
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [scanRoots, setScanRoots] = useState<string[]>([]);
  const [modelPath, setModelPath] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [browser, setBrowser] = useState<'directory' | 'gguf' | null>(null);

  const refresh = async () => {
    const [healthData, roots] = await Promise.all([api.health(), api.scanRoots()]);
    setHealth(healthData);
    setScanRoots(roots.roots || healthData.scan_roots || []);
  };

  useEffect(() => {
    refresh().catch(e => setError(e instanceof Error ? e.message : 'Failed to load setup status'));
  }, []);

  const addRoot = async (root: string) => {
    setBusy(true);
    setError(null);
    try {
      await api.addScanRoot(root);
      await api.scan();
      await refresh();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to add scan root');
    } finally {
      setBusy(false);
    }
  };

  const browseRoot = async () => {
    const native = await pickDirectory();
    if (native) {
      await addRoot(native);
      return;
    }
    setBrowser('directory');
  };

  const registerModel = async (path: string) => {
    setBusy(true);
    setError(null);
    try {
      const result = await api.registerModel(path);
      setModelPath(result.model.path);
      await refresh();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to register model');
    } finally {
      setBusy(false);
    }
  };

  const browseModel = async () => {
    const native = await pickGgufFile();
    if (native) {
      await registerModel(native);
      return;
    }
    setBrowser('gguf');
  };

  const finish = async () => {
    setBusy(true);
    setError(null);
    try {
      await api.updateSettings({ setup_complete: true });
      onComplete(modelPath || undefined);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to save setup');
    } finally {
      setBusy(false);
    }
  };

  const llamaReady = !!health?.llama_server?.available;
  const gpuLabel = health?.gpu?.available ? health.gpu.name || health.gpu.detail : health?.gpu?.detail || 'No GPU detected';
  const rootsReady = scanRoots.length > 0;
  const modelsFound = (health?.model_count || 0) > 0;

  return (
    <div className="setup-wizard">
      <div className="setup-card">
        <h2>Set up Model Freedom</h2>
        <p>Local-first setup. Nothing leaves this machine.</p>
        <ol className="setup-steps">
          <li className={step === 1 ? 'active' : ''}>1. Dependency check</li>
          <li className={step === 2 ? 'active' : ''}>2. Add a scan root</li>
          <li className={step === 3 ? 'active' : ''}>3. Pick a base model</li>
        </ol>

        {step === 1 && (
          <div className="setup-section">
            <h3>Runtime status</h3>
            <ul className="status-list">
              <li>Backend: {health?.status === 'ok' ? 'healthy' : 'waiting'}</li>
              <li>llama-server: {llamaReady ? `available (${health?.llama_server?.path})` : 'not found on PATH'}</li>
              <li>GPU: {gpuLabel}</li>
              <li>Scan roots: {rootsReady ? scanRoots.join(', ') : 'none configured'}</li>
              <li>Indexed models: {health?.model_count ?? 0}</li>
              <li>Database: {health?.database_path || 'unknown'}</li>
            </ul>
            {!llamaReady && (
              <p className="setup-guidance">
                Install llama.cpp so <code>llama-server</code> is on PATH, then continue. You can still index models without it.
              </p>
            )}
            <button className="primary" onClick={() => setStep(2)}>Continue</button>
          </div>
        )}

        {step === 2 && (
          <div className="setup-section">
            <h3>Add a model folder</h3>
            {!rootsReady && (
              <p className="setup-guidance">
                No scan roots are configured yet. Browse to the folder that holds your GGUF files, including heretic or abliterated bases that may not appear in dropdowns.
              </p>
            )}
            <ul>
              {scanRoots.map(root => (
                <li key={root}>{root}</li>
              ))}
            </ul>
            <button onClick={() => void browseRoot()} disabled={busy}>Browse for folder</button>
            <div className="setup-nav">
              <button onClick={() => setStep(1)}>Back</button>
              <button className="primary" onClick={() => setStep(3)} disabled={!rootsReady}>Continue</button>
            </div>
          </div>
        )}

        {step === 3 && (
          <div className="setup-section">
            <h3>Pick a base GGUF</h3>
            {!modelsFound && !modelPath && (
              <p className="setup-guidance">
                No GGUF files are indexed yet. Browse to the base model file directly — typing a raw path is optional.
              </p>
            )}
            {modelPath && <p>Selected: {modelPath}</p>}
            <button onClick={() => void browseModel()} disabled={busy}>Browse for GGUF</button>
            <div className="setup-nav">
              <button onClick={() => setStep(2)}>Back</button>
              <button className="primary" onClick={() => void finish()} disabled={busy}>
                {modelPath ? 'Finish setup' : 'Skip for now'}
              </button>
            </div>
          </div>
        )}

        {error && <div className="error">Error: {error}</div>}
      </div>

      {browser && (
        <DirectoryBrowser
          title={browser === 'directory' ? 'Choose a scan root' : 'Choose a GGUF file'}
          mode={browser}
          onClose={() => setBrowser(null)}
          onPick={path => {
            setBrowser(null);
            if (browser === 'directory') {
              void addRoot(path);
            } else {
              void registerModel(path);
            }
          }}
        />
      )}
    </div>
  );
}
