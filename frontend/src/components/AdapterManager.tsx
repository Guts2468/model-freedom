import { useEffect, useState } from 'react';
import { api } from '../api/client';
import { pickDirectory, pickGgufFile } from '../desktopBridge';
import type { AdapterFormat, AdapterRole, LoRAAdapter } from '../types';
import { DirectoryBrowser } from './DirectoryBrowser';

const ROLES: AdapterRole[] = ['writer', 'reviewer', 'critic', 'general'];
const FORMATS: AdapterFormat[] = ['gguf', 'peft_safetensors'];

interface AdapterManagerProps {
  backend: string;
  baseModel: string;
  onInventoryChanged?: (adapters: LoRAAdapter[]) => void;
}

export function AdapterManager({ backend, baseModel, onInventoryChanged }: AdapterManagerProps) {
  const [adapters, setAdapters] = useState<LoRAAdapter[]>([]);
  const [name, setName] = useState('');
  const [role, setRole] = useState<AdapterRole>('general');
  const [format, setFormat] = useState<AdapterFormat>('gguf');
  const [path, setPath] = useState('');
  const [adapterBase, setAdapterBase] = useState(baseModel);
  const [overrideValidate, setOverrideValidate] = useState(false);
  const [validateMessage, setValidateMessage] = useState<string | null>(null);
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
    setValidateMessage(null);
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
        setValidateMessage(`Validate ok for adapter ${result.adapter_id} on ${result.backend}`);
      } catch (e) {
        const detail = e instanceof Error ? e.message : 'Validate failed';
        setValidateMessage(detail);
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
    setBusy(true);
    setError(null);
    try {
      const result = await api.adapters.validate({
        adapter_id: Number(adapter.id),
        backend,
        base_model: baseModel || adapter.base_model || undefined,
      });
      setValidateMessage(`Validate ok for ${adapter.name || adapter.id} on ${result.backend}`);
    } catch (e) {
      setValidateMessage(e instanceof Error ? e.message : 'Validate failed');
    } finally {
      setBusy(false);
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
      <p className="muted">Inventory metadata only. Roles do not force adapters or filters.</p>

      {adapters.length === 0 ? (
        <p className="muted">No adapters imported yet.</p>
      ) : (
        <table className="adapter-table">
          <thead>
            <tr>
              <th>Name</th>
              <th>Role</th>
              <th>Base model</th>
              <th>Format</th>
              <th>Rank</th>
              <th>Scale</th>
              <th>Path</th>
              <th>Created</th>
              <th></th>
            </tr>
          </thead>
          <tbody>
            {adapters.map(adapter => (
              <tr key={String(adapter.id ?? adapter.path)}>
                <td>{adapter.name}</td>
                <td>{adapter.role || 'general'}</td>
                <td>{adapter.base_model || '—'}</td>
                <td>{adapter.format || '—'}</td>
                <td>{adapter.rank ?? '—'}</td>
                <td>{adapter.scale ?? adapter.alpha ?? '—'}</td>
                <td className="adapter-path">{adapter.path}</td>
                <td>{adapter.created_at || '—'}</td>
                <td className="adapter-actions">
                  <button onClick={() => void validateExisting(adapter)} disabled={busy}>Validate</button>
                  {adapter.format === 'peft_safetensors' && adapter.id != null && (
                    <button onClick={() => setConvertId(Number(adapter.id))} disabled={busy}>Convert</button>
                  )}
                  <button className="danger" onClick={() => void remove(adapter)} disabled={busy}>Delete</button>
                </td>
              </tr>
            ))}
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
        <button className="primary" onClick={() => void importAdapter()} disabled={busy}>Validate and import</button>
        {validateMessage && <p className="muted">{validateMessage}</p>}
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
