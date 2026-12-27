import { Fragment, useEffect, useState } from 'react';
import { api } from '../api/client';
import { pickDirectory, pickGgufFile } from '../desktopBridge';
import type { AdapterFormat, AdapterRole, LoRAAdapter } from '../types';
import { DirectoryBrowser } from './DirectoryBrowser';

const ROLES: AdapterRole[] = ['writer', 'reviewer', 'critic', 'general'];
const FORMATS: AdapterFormat[] = ['gguf', 'peft_safetensors'];

type Result = { kind: 'ok' | 'error'; message: string };

interface AdapterManagerProps {
  backend: string;
  baseModel: string;
  onInventoryChanged?: (adapters: LoRAAdapter[]) => void;
  onAddToModel?: (adapter: LoRAAdapter) => void;
  attachedPaths?: string[];
}

export function AdapterManager({ backend, baseModel, onInventoryChanged, onAddToModel, attachedPaths = [] }: AdapterManagerProps) {
  const [adapters, setAdapters] = useState<LoRAAdapter[]>([]);
  const [name, setName] = useState('');
  const [role, setRole] = useState<AdapterRole>('general');
  const [format, setFormat] = useState<AdapterFormat>('gguf');
  const [path, setPath] = useState('');
  const [adapterBase, setAdapterBase] = useState(baseModel);
  const [overrideValidate, setOverrideValidate] = useState(false);
  const [importResult, setImportResult] = useState<Result | null>(null);
  const [rowResults, setRowResults] = useState<Record<string, Result>>({});
  const [validatingKey, setValidatingKey] = useState<string | null>(null);
  const [convertId, setConvertId] = useState<number | null>(null);
  const [baseConfigDir, setBaseConfigDir] = useState('');
  const [outfile, setOutfile] = useState('');
  const [convertedPath, setConvertedPath] = useState<string | null>(null);
  const [browser, setBrowser] = useState<'gguf' | 'directory' | 'base' | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const refresh = async () => {
    const listed = await api.adapters.list();
    setAdapters(listed);
    onInventoryChanged?.(listed);
  };

  useEffect(() => {
    refresh().catch(e => setError(e instanceof Error ? e.message : 'Failed to list adapters'));
  }, []);

  const browsePath = async () => {
    if (format === 'gguf') {
      const native = await pickGgufFile();
      if (native) {
        setPath(native);
        return;
      }
      setBrowser('gguf');
      return;
    }
    const native = await pickDirectory();
    if (native) {
      setPath(native);
      return;
    }
    setBrowser('directory');
  };

  const importAdapter = async () => {
    if (!name.trim() || !path.trim()) {
      setError('Name and path are required');
      return;
    }
    setBusy(true);
    setError(null);
    setImportResult(null);
    try {
      const created = await api.adapters.import({
        name: name.trim(),
        path: path.trim(),
        role,
        base_model: adapterBase.trim(),
        format,
      });
      const adapterId = Number(created.id);
      try {
        const result = await api.adapters.validate({
          adapter_id: adapterId,
          backend,
          base_model: baseModel || adapterBase.trim() || undefined,
        });
        setImportResult({ kind: 'ok', message: `Imported and validated ${created.name} on ${result.backend}. Attach it from the chat composer's + menu (or the Models tab).` });
      } catch (e) {
        const detail = e instanceof Error ? e.message : 'Validate failed';
        setImportResult({ kind: 'error', message: detail });
        if (!overrideValidate) {
          await api.adapters.remove(adapterId);
          setError(`Import rolled back: ${detail}. Enable override to keep an adapter that fails validation.`);
          await refresh();
          return;
        }
      }
      setName('');
      setPath('');
      await refresh();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Import failed');
    } finally {
      setBusy(false);
    }
  };

  const validateExisting = async (adapter: LoRAAdapter) => {
    if (adapter.id == null) {
      return;
    }
    const key = String(adapter.id);
    setValidatingKey(key);
    setError(null);
    try {
      const result = await api.adapters.validate({
        adapter_id: Number(adapter.id),
        backend,
        base_model: baseModel || adapter.base_model || undefined,
      });
      setRowResults(prev => ({
        ...prev,
        [key]: { kind: 'ok', message: `Valid on ${result.backend}. Ready to attach to a model.` },
      }));
    } catch (e) {
      setRowResults(prev => ({
        ...prev,
        [key]: { kind: 'error', message: e instanceof Error ? e.message : 'Validate failed' },
      }));
    } finally {
      setValidatingKey(null);
    }
  };

  const convert = async () => {
    if (convertId == null || !baseConfigDir.trim()) {
      setError('Pick a PEFT adapter and a local base config directory');
      return;
    }
    setBusy(true);
    setError(null);
    setConvertedPath(null);
    try {
      const converted = await api.adapters.convert(convertId, {
        base_config_dir: baseConfigDir.trim(),
        outfile: outfile.trim() || undefined,
      });
      setConvertedPath(converted.path);
      await refresh();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Convert failed');
    } finally {
      setBusy(false);
    }
  };

  const remove = async (adapter: LoRAAdapter) => {
    if (adapter.id == null) {
      return;
    }
    if (!window.confirm(`Delete adapter ${adapter.name || adapter.id}?`)) {
      return;
    }
    setBusy(true);
    setError(null);
    try {
      await api.adapters.remove(Number(adapter.id));
      await refresh();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Delete failed');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="adapter-manager">
      <h2>Adapters</h2>
      <div className="adapter-hint">
        <strong>How adapters are used:</strong> imported adapters are only an inventory — they are not loaded
        automatically. To use one, click <em>Add to model</em> on the row below (or use the model picker in
        the chat composer) and then press <em>Load</em>. For a loaded model, unload and reload it with the adapter.
        <br />
        <strong>Strength (LoRA scale):</strong> vLLM selects the adapter without applying this scale. On backends supporting scale, 0 turns an adapter off, 1 applies it at full trained strength, and
        0.33 blends roughly one third of it into the base model. When stacking several adapters keep their sum
        near 1.0 so they don&apos;t drown out the base model.
      </div>

      {adapters.length === 0 ? (
        <p className="muted">No adapters imported yet. Use the Import form below.</p>
      ) : (
        <table className="adapter-table">
          <thead>
            <tr>
              <th>Name</th>
              <th>Role</th>
              <th>Base model</th>
              <th>Format</th>
              <th>Rank</th>
              <th title="Imported scale. The active composer scale may differ.">Imported scale</th>
              <th>Path</th>
              <th>Created</th>
              <th></th>
            </tr>
          </thead>
          <tbody>
            {adapters.map(adapter => {
              const key = String(adapter.id ?? adapter.path);
              const attached = attachedPaths.includes(adapter.path);
              const result = rowResults[key];
              const validating = validatingKey === key;
              return (
                <Fragment key={key}>
                  <tr>
                    <td>{adapter.name}</td>
                    <td>{adapter.role || 'general'}</td>
                    <td>{adapter.base_model || '—'}</td>
                    <td>{adapter.format || '—'}</td>
                    <td>{adapter.rank ?? '—'}</td>
                    <td>{adapter.scale ?? adapter.alpha ?? '—'}</td>
                    <td className="adapter-path">{adapter.path}</td>
                    <td>{adapter.created_at || '—'}</td>
                    <td className="adapter-actions">
                      {onAddToModel && (
                        attached ? (
                          <span className="attached-badge">In model ✓</span>
                        ) : (
                          <button className="primary" onClick={() => onAddToModel(adapter)} disabled={busy}>Add to model</button>
                        )
                      )}
                      <button onClick={() => void validateExisting(adapter)} disabled={validating}>
                        {validating ? 'Checking…' : 'Validate'}
                      </button>
                      {adapter.format === 'peft_safetensors' && adapter.id != null && (
                        <button onClick={() => setConvertId(Number(adapter.id))} disabled={busy}>Convert</button>
                      )}
                      <button className="danger" onClick={() => void remove(adapter)} disabled={busy}>Delete</button>
                    </td>
                  </tr>
                  {result && (
                    <tr className={`adapter-result ${result.kind}`}>
                      <td colSpan={9}>
                        {result.kind === 'ok' ? '✓ ' : '✗ '}
                        {result.message}
                      </td>
                    </tr>
                  )}
                </Fragment>
              );
            })}
          </tbody>
        </table>
      )}

      <section className="adapter-form">
        <h3>Import</h3>
        <div className="config-row">
          <label>Name</label>
          <input value={name} onChange={e => setName(e.target.value)} />
        </div>
        <div className="config-row">
          <label>Role</label>
          <select value={role} onChange={e => setRole(e.target.value as AdapterRole)}>
            {ROLES.map(item => <option key={item} value={item}>{item}</option>)}
          </select>
        </div>
        <div className="config-row">
          <label>Format</label>
          <select value={format} onChange={e => setFormat(e.target.value as AdapterFormat)}>
            {FORMATS.map(item => <option key={item} value={item}>{item}</option>)}
          </select>
        </div>
        <div className="config-row">
          <label>Base model</label>
          <input value={adapterBase} onChange={e => setAdapterBase(e.target.value)} />
        </div>
        <div className="config-row">
          <label>Path</label>
          <input value={path} onChange={e => setPath(e.target.value)} placeholder="Absolute GGUF file or PEFT directory" />
          <button onClick={() => void browsePath()} disabled={busy}>Browse</button>
        </div>
        <label>
          <input type="checkbox" checked={overrideValidate} onChange={e => setOverrideValidate(e.target.checked)} />
          Keep the adapter if validation fails
        </label>
        <button className="primary" onClick={() => void importAdapter()} disabled={busy}>Import adapter</button>
        {importResult && (
          <div className={`adapter-result ${importResult.kind}`}>
            {importResult.kind === 'ok' ? '✓ ' : '✗ '}
            {importResult.message}
          </div>
        )}
      </section>

      <section className="adapter-form">
        <h3>Convert PEFT → GGUF</h3>
        <p className="muted">Conversion uses a local base config directory and does not contact Hugging Face.</p>
        <div className="config-row">
          <label>Adapter id</label>
          <input
            type="number"
            value={convertId ?? ''}
            onChange={e => setConvertId(e.target.value ? Number(e.target.value) : null)}
          />
        </div>
        <div className="config-row">
          <label>Base config dir</label>
          <input value={baseConfigDir} onChange={e => setBaseConfigDir(e.target.value)} />
          <button
            onClick={async () => {
              const native = await pickDirectory();
              if (native) {
                setBaseConfigDir(native);
                return;
              }
              setBrowser('base');
            }}
            disabled={busy}
          >
            Browse
          </button>
        </div>
        <div className="config-row">
          <label>Outfile (optional)</label>
          <input value={outfile} onChange={e => setOutfile(e.target.value)} />
        </div>
        <button onClick={() => void convert()} disabled={busy}>Convert</button>
        {convertedPath && <p>Wrote {convertedPath}</p>}
      </section>

      {browser && (
        <DirectoryBrowser
          title={browser === 'gguf' ? 'Choose a GGUF adapter' : 'Choose a directory'}
          mode={browser === 'gguf' ? 'gguf' : 'directory'}
          onClose={() => setBrowser(null)}
          onPick={picked => {
            if (browser === 'base') {
              setBaseConfigDir(picked);
            } else {
              setPath(picked);
            }
            setBrowser(null);
          }}
        />
      )}
      {error && <div className="error">Error: {error}</div>}
    </div>
  );
}
