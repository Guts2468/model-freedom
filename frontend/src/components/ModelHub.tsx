import { useEffect, useRef, useState } from 'react';
import { api } from '../api/client';
import type { DownloadJob, HFModel, HubVariant, InferenceParameters, RecommendedModel, Settings } from '../types';

interface ModelHubProps {
  settings: Settings | null;
  llamaAvailable: boolean;
  parameters: InferenceParameters;
  onSettingsChanged: () => Promise<void> | void;
  onLoaded: () => Promise<void> | void;
  onOpenChat: () => void;
  onSelectPath: (path: string) => void;
}

function formatSize(bytes: number): string {
  if (!bytes) {
    return 'unknown size';
  }
  const gb = bytes / (1024 * 1024 * 1024);
  if (gb >= 1) {
    return `${gb.toFixed(2)} GB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function ModelHub({
  settings,
  llamaAvailable,
  parameters,
  onSettingsChanged,
  onLoaded,
  onOpenChat,
  onSelectPath,
}: ModelHubProps) {
  const [recommended, setRecommended] = useState<RecommendedModel[]>([]);
  const [query, setQuery] = useState('');
  const [results, setResults] = useState<HFModel[]>([]);
  const [activeRepo, setActiveRepo] = useState<string | null>(null);
  const [variants, setVariants] = useState<HubVariant[]>([]);
  const [job, setJob] = useState<DownloadJob | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const loadedJobId = useRef<string | null>(null);

  useEffect(() => {
    api.hf.recommended().then(data => setRecommended(data.models || [])).catch(e => {
      setError(e instanceof Error ? e.message : 'Failed to load recommended models');
    });
  }, []);

  useEffect(() => {
    if (!job || job.status === 'complete' || job.status === 'error' || job.status === 'cancelled') {
      return;
    }
    const timer = window.setInterval(() => {
      void api.hf.downloadStatus(job.job_id).then(setJob).catch(e => {
        setError(e instanceof Error ? e.message : 'Failed to poll download');
      });
    }, 500);
    return () => window.clearInterval(timer);
  }, [job]);

  useEffect(() => {
    if (job?.status !== 'complete' || loadedJobId.current === job.job_id) {
      return;
    }
    loadedJobId.current = job.job_id;
    void (async () => {
      try {
        await onLoaded();
        if (!llamaAvailable) {
          setError('llama-server is not available, so the downloaded model cannot be loaded.');
          return;
        }
        await api.loadModel(job.path, parameters, [], 'llama_server');
        onSelectPath(job.path);
        await onLoaded();
        onOpenChat();
      } catch (e) {
        setError(e instanceof Error ? e.message : 'Load after download failed');
      }
    })();
  }, [job, llamaAvailable, onLoaded, onOpenChat, parameters]);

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

  const search = async () => {
    if (!query.trim()) {
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const data = await api.hf.search(query.trim());
      setResults(data.models || []);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Search failed');
    } finally {
      setBusy(false);
    }
  };

  const openRepo = async (repoId: string) => {
    if (!settings?.hf_opt_in) {
      setError('Enable Hugging Face access to fetch quantization variants.');
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const data = await api.hf.variants(repoId);
      setActiveRepo(repoId);
      setVariants(data.variants || []);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to load variants');
    } finally {
      setBusy(false);
    }
  };

  const download = async (filename: string) => {
    if (!activeRepo) {
      return;
    }
    if (job && (job.status === 'queued' || job.status === 'running')) {
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const started = await api.hf.download(activeRepo, filename);
      setJob(started);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Download failed to start');
    } finally {
      setBusy(false);
    }
  };

  const cancel = async () => {
    if (!job) {
      return;
    }
    try {
      const cancelled = await api.hf.cancelDownload(job.job_id);
      setJob(cancelled);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Cancel failed');
    }
  };

  const progress = job?.total_bytes ? Math.min(100, Math.round((job.bytes_downloaded / job.total_bytes) * 100)) : 0;

  return (
    <div className="model-hub">
      <h2>Model hub</h2>
      <p className="muted">Local-first. Hugging Face stays off until you opt in. Custom and heretic models can be opened from Select model.</p>
      {!llamaAvailable && (
        <div className="error">llama-server is not available. Downloads can still finish, but loading into Chat needs llama-server on PATH.</div>
      )}
      {!settings?.hf_opt_in && (
        <div className="hub-optin">
          <p>Hugging Face search and downloads are disabled.</p>
          <button className="primary" onClick={() => void enableHub()} disabled={busy}>Enable Hugging Face access</button>
        </div>
      )}

      <section>
        <h3>Recommended</h3>
        <div className="hub-grid">
          {recommended.map(model => (
            <button key={model.repo_id} className="hub-card" onClick={() => void openRepo(model.repo_id)}>
              <strong>{model.display_name}</strong>
              <span className="muted">{model.param_size}</span>
              <span>{model.description}</span>
            </button>
          ))}
        </div>
      </section>

      {settings?.hf_opt_in && (
        <section>
          <h3>Hugging Face search</h3>
          <div className="picker-search">
            <input value={query} onChange={event => setQuery(event.target.value)} placeholder="Search models" />
            <button onClick={() => void search()} disabled={busy || !query.trim()}>Search</button>
          </div>
          {results.map(item => (
            <button key={item.id} className="picker-row" onClick={() => void openRepo(item.id)}>
              {item.id}
            </button>
          ))}
        </section>
      )}

      {activeRepo && (
        <section>
          <h3>Variants for {activeRepo}</h3>
          {variants.map(variant => (
            <div key={variant.filename} className="variant-row">
              <div>
                <strong>{variant.quantization || variant.filename}</strong>
                <div className="muted">{variant.filename} · {formatSize(variant.size_bytes)}</div>
              </div>
              <span className={`fit-badge ${variant.fit}`}>{variant.fit}</span>
              <button className="primary" onClick={() => void download(variant.filename)} disabled={busy || job?.status === 'queued' || job?.status === 'running'}>Download</button>
            </div>
          ))}
        </section>
      )}

      {job && (
        <section className="download-job">
          <h3>Download {job.filename}</h3>
          <p>Status: {job.status}</p>
          <div className="progress-bar"><div style={{ width: `${progress}%` }} /></div>
          <p className="muted">{job.bytes_downloaded} / {job.total_bytes ?? '?'} bytes</p>
          {(job.status === 'queued' || job.status === 'running') && (
            <button className="danger" onClick={() => void cancel()}>Cancel</button>
          )}
          {job.error && <div className="error">{job.error}</div>}
        </section>
      )}
      {error && <div className="error">Error: {error}</div>}
    </div>
  );
}
