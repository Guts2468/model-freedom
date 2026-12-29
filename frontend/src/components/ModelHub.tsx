import { useEffect, useRef, useState } from 'react';
import { httpStatus, isActiveDownload, pollDownload, type DownloadView } from '../lib/downloadPolling';
import { api } from '../api/client';
import { formatBinaryBytes } from '../lib/advisory';
import {
  formatVariantSize,
  managedSpaceSnapshot,
  variantSpaceProjection,
  verifiedStartupSpaceProjection,
} from '../lib/downloadSpace';
import type { HFModel, HubVariant, InferenceParameters, RecommendedModel, Settings } from '../types';
import { isValidSha256Hex } from '../lib/modelLibrary';

const EXPECTED_SHA256_ERROR = 'Expected SHA-256 must be exactly 64 hexadecimal characters (0-9, a-f).';

/** Checksum drafts are scoped to one repository + filename pair. */
function checksumFieldKey(repoId: string, filename: string): string {
  return `${repoId}\u0000${filename}`;
}

/** Blank means no expected checksum; any other non-blank value must be 64 ASCII hex characters. */
function expectedSha256Error(value: string): string | null {
  const trimmed = value.trim();
  if (!trimmed) {
    return null;
  }
  return isValidSha256Hex(trimmed) ? null : EXPECTED_SHA256_ERROR;
}

interface ModelHubProps {
  settings: Settings | null;
  llamaAvailable: boolean;
  parameters: InferenceParameters;
  onSettingsChanged: () => Promise<void> | void;
  onLoaded: () => Promise<void> | void;
  onOpenChat: () => void;
  onSelectPath: (path: string) => void;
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
  const [spaceSnapshot, setSpaceSnapshot] = useState(() => managedSpaceSnapshot(undefined));
  const [spaceLoading, setSpaceLoading] = useState(false);
  const [loadAfterDownload, setLoadAfterDownload] = useState(true);
  const [submittedLoadAfterDownload, setSubmittedLoadAfterDownload] = useState(true);
  const [job, setJob] = useState<DownloadView | null>(null);
  const [retrySeconds, setRetrySeconds] = useState(0);
  const activeJobId = isActiveDownload(job) ? job.job_id : null;
  const [expectedChecksums, setExpectedChecksums] = useState<Record<string, string>>({});
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [submittedDigest, setSubmittedDigest] = useState('');
  const downloadedDigest = job?.sha256 && isValidSha256Hex(job.sha256) ? job.sha256.trim().toLowerCase() : null;
  const checksumVerified = job?.status === 'complete' && job.checksum_verified === true
    && !!submittedDigest && downloadedDigest === submittedDigest;
  const handledJobId = useRef<string | null>(null);
  const variantRequestRef = useRef(0);
  const spaceRevision = useRef(0);
  const optedIn = !!settings?.hf_opt_in;
  const optedInRef = useRef(optedIn);

  // Space is shared across repositories. A transfer invalidates only the
  // balance, so an in-flight repository switch can still populate its rows.
  const invalidateSpace = () => {
    spaceRevision.current += 1;
    setSpaceSnapshot(managedSpaceSnapshot(undefined));
  };

  const refreshLocalSpace = () => {
    if (!optedInRef.current) return;
    invalidateSpace();
    const revision = spaceRevision.current;
    void api.hf.space().then(data => {
      if (revision === spaceRevision.current && optedInRef.current) {
        setSpaceSnapshot(managedSpaceSnapshot(data.managed_free_bytes, data.managed_available_bytes));
      }
    }).catch(() => { /* Keep the estimate unknown on older or unavailable servers. */ });
  };

  useEffect(() => {
    optedInRef.current = optedIn;
    if (optedIn) {
      return;
    }
    variantRequestRef.current += 1;
    spaceRevision.current += 1;
    setActiveRepo(null);
    setVariants([]);
    setExpectedChecksums({});
    setSpaceSnapshot(managedSpaceSnapshot(undefined));
    setSpaceLoading(false);
    setBusy(false);
  }, [optedIn]);

  useEffect(() => () => {
    variantRequestRef.current += 1;
    spaceRevision.current += 1;
  }, []);

  useEffect(() => {
    if (!job || isActiveDownload(job)) {
      return;
    }
    refreshLocalSpace();
  }, [job]);

  useEffect(() => {
    api.hf.recommended().then(data => setRecommended(data.models || [])).catch(e => {
      setError(e instanceof Error ? e.message : 'Failed to load recommended models');
    });
  }, []);

  function unavailableJob(id: string, status: number) {
    setJob(current => current?.job_id === id && isActiveDownload(current) ? {
      ...current,
      status: 'unavailable',
      httpStatus: status,
    } : current);
  }

  useEffect(() => {
    setRetrySeconds(0);
    if (!activeJobId) return;
    return pollDownload(activeJobId, api.hf.downloadStatus, next => {
      setRetrySeconds(0);
      setJob(current => current?.job_id === activeJobId && isActiveDownload(current) ? next : current);
    }, setRetrySeconds, status => unavailableJob(activeJobId, status));
  }, [activeJobId]);

  useEffect(() => {
    if (job?.status !== 'complete' || job.error || handledJobId.current === job.job_id) {
      return;
    }
    if (submittedDigest && !checksumVerified) {
      setError('The server did not confirm the expected SHA-256. Automatic loading was blocked.');
      return;
    }
    handledJobId.current = job.job_id;
    void (async () => {
      try {
        await onLoaded();
        if (!submittedLoadAfterDownload || job.indexed === false) return;
        if (!llamaAvailable) {
          setError('llama-server is not available, so the downloaded model cannot be loaded.');
          return;
        }
        if (submittedDigest) {
          invalidateSpace();
          try {
            await api.loadVerifiedDownload(job.job_id, parameters);
          } finally {
            refreshLocalSpace();
          }
        } else {
          await api.loadModel(job.path, parameters, [], 'llama_server');
        }
        onSelectPath(job.path);
        await onLoaded();
        onOpenChat();
      } catch (e) {
        setError(e instanceof Error ? e.message : 'Load after download failed');
      }
    })();
  }, [job, submittedDigest, checksumVerified, llamaAvailable, onLoaded, onOpenChat, parameters, submittedLoadAfterDownload]);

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

  const loadVariants = async (repoId: string, mode: 'open' | 'refresh') => {
    if (!optedInRef.current) {
      if (mode === 'open') {
        setError('Enable Hugging Face access to fetch quantization variants.');
      }
      return;
    }
    const requestId = variantRequestRef.current + 1;
    variantRequestRef.current = requestId;
    const revision = ++spaceRevision.current;
    if (mode === 'open') {
      setBusy(true);
      setActiveRepo(repoId);
      setVariants([]);
    }
    setSpaceSnapshot(managedSpaceSnapshot(undefined));
    setSpaceLoading(true);
    setError(null);
    try {
      const data = await api.hf.variants(repoId);
      // Ignore superseded repo responses and anything that finishes after opt-out.
      if (requestId !== variantRequestRef.current || !optedInRef.current) {
        return;
      }
      setActiveRepo(repoId);
      setVariants(Array.isArray(data?.variants) ? data.variants : []);
      if (revision === spaceRevision.current) {
        setSpaceSnapshot(managedSpaceSnapshot(data?.managed_free_bytes, data?.managed_available_bytes));
      }
    } catch (e) {
      if (requestId !== variantRequestRef.current || !optedInRef.current) {
        return;
      }
      setError(e instanceof Error ? e.message : mode === 'refresh' ? 'Failed to refresh disk space' : 'Failed to load variants');
    } finally {
      if (requestId === variantRequestRef.current) {
        setSpaceLoading(false);
        if (mode === 'open') {
          setBusy(false);
        }
      }
    }
  };

  const openRepo = async (repoId: string) => {
    await loadVariants(repoId, 'open');
  };

  const refreshSpace = async () => {
    if (!activeRepo) {
      return;
    }
    await loadVariants(activeRepo, 'refresh');
  };

  const download = async (filename: string) => {
    if (!optedInRef.current) {
      setError('Enable Hugging Face access to download models.');
      return;
    }
    if (!activeRepo) {
      return;
    }
    if (isActiveDownload(job)) {
      return;
    }
    const variant = variants.find(item => item.filename === filename);
    if (spaceLoading || !variant || !variantSpaceProjection(spaceSnapshot.availableBytes, variant.size_bytes).canDownload) {
      return;
    }
    const rawChecksum = expectedChecksums[checksumFieldKey(activeRepo, filename)] ?? '';
    if (expectedSha256Error(rawChecksum)) {
      return;
    }
    const expectedSha256 = rawChecksum.trim();
    const loadAfterDownloadChoice = loadAfterDownload;
    invalidateSpace();
    setBusy(true);
    setError(null);
    try {
      const started = await api.hf.download(activeRepo, filename, { expectedSha256 });
      invalidateSpace();
      setSubmittedDigest(expectedSha256.toLowerCase());
      setSubmittedLoadAfterDownload(loadAfterDownloadChoice);
      setJob(started);
    } catch (e) {
      refreshLocalSpace();
      setError(e instanceof Error ? e.message : 'Download failed to start');
    } finally {
      setBusy(false);
    }
  };

  const cancel = async () => {
    if (!isActiveDownload(job)) return;
    try {
      const cancelled = await api.hf.cancelDownload(job.job_id);
      setJob(current => current?.job_id === job.job_id && cancelled.job_id === job.job_id && isActiveDownload(current) ? cancelled : current);
    } catch (e) {
      if (httpStatus(e) === 404) unavailableJob(job.job_id, 404);
      else setError(e instanceof Error ? e.message : 'Cancel failed');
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

      {activeRepo && optedIn && (
        <section className="hub-variants" aria-labelledby="hub-variants-heading">
          <h3 id="hub-variants-heading">Variants for {activeRepo}</h3>
          <div
            className={`hub-space-snapshot ${spaceSnapshot.status}`}
            role="group"
            aria-label="Managed disk space"
            aria-busy={spaceLoading}
          >
            <div className="hub-space-details" role="status" aria-live="polite">
              {spaceLoading ? (
                <span className="hub-space-text">
                  Managed storage <strong className="hub-space-value">Checking…</strong>
                </span>
              ) : (
                <>
                  <span className={`hub-space-text hub-space-available ${spaceSnapshot.status}`}>
                    {spaceSnapshot.availableText}
                  </span>
                  <span className="hub-space-text hub-space-raw">{spaceSnapshot.rawText}</span>
                </>
              )}
            </div>
            <button
              type="button"
              className="secondary hub-space-refresh"
              onClick={() => void refreshSpace()}
              disabled={spaceLoading || busy}
              title="Refresh managed disk space"
            >
              <span aria-hidden="true">↻</span> Refresh space
            </button>
          </div>
          <div className="hub-load-option">
            <input
              id="hub-load-after-download"
              type="checkbox"
              checked={loadAfterDownload}
              onChange={event => setLoadAfterDownload(event.target.checked)}
              aria-describedby="hub-load-after-download-hint"
            />
            <label htmlFor="hub-load-after-download">Load after download</label>
            <span id="hub-load-after-download-hint" className="hub-load-hint">
              Turn off to save the file and keep your current model active.
            </span>
          </div>
          {variants.map((variant, index) => {
            const projection = variantSpaceProjection(spaceSnapshot.availableBytes, variant.size_bytes);
            const spaceHintId = `hub-variant-space-${index}`;
            const startupHintId = `hub-variant-startup-${index}`;
            const shortageTitle = projection.status === 'shortage' && projection.reason
              ? `${projection.label}: ${projection.reason}`
              : undefined;
            const checksumKey = checksumFieldKey(activeRepo, variant.filename);
            const expectedChecksum = expectedChecksums[checksumKey] ?? '';
            const checksumError = expectedSha256Error(expectedChecksum);
            const checksumInputId = `hub-variant-sha-${index}`;
            const checksumErrorId = `${checksumInputId}-error`;
            const startupProjection = verifiedStartupSpaceProjection(
              spaceSnapshot.availableBytes,
              variant.size_bytes,
              expectedChecksum,
            );
            return (
              <div key={variant.filename} className="variant-row" data-space={projection.status}>
                <div className="variant-info">
                  <strong>{variant.quantization || variant.filename}</strong>
                  <div className="muted">{variant.filename} · {formatVariantSize(variant.size_bytes)}</div>
                  <div
                    id={spaceHintId}
                    className={`variant-space ${projection.status}`}
                    title={projection.status === 'unknown' ? 'Available managed disk space or file size is unknown.' : undefined}
                  >
                    <span className="variant-space-label">After download:</span>{' '}
                    <span className="variant-space-value">{spaceLoading ? 'Checking…' : projection.label}</span>
                    {projection.status === 'shortage' && projection.reason && (
                      <span className="variant-space-reason"> — {projection.reason}</span>
                    )}
                  </div>
                  {startupProjection && (
                    <div
                      id={startupHintId}
                      className={`variant-startup-space ${startupProjection.status}`}
                      role="note"
                      aria-label="Verified startup space projection (advisory)"
                    >
                      <span className="variant-startup-label">Verified startup:</span>{' '}
                      <span className="variant-startup-value">{spaceLoading ? 'Checking…' : startupProjection.label}</span>
                      {!spaceLoading && (
                        <span className="variant-startup-detail">
                          {startupProjection.requiredBytes !== null
                            && startupProjection.downloadBytes !== null
                            && startupProjection.extraCopyBytes !== null
                            ? ` Needs ${formatBinaryBytes(startupProjection.requiredBytes)} (${formatBinaryBytes(startupProjection.downloadBytes)} download + ${formatBinaryBytes(startupProjection.extraCopyBytes)} extra copy).`
                            : ' Required space is unknown.'}
                        </span>
                      )}
                      <span className="variant-startup-advisory">
                        {spaceLoading ? '' : ` ${startupProjection.advisory}`}
                      </span>
                    </div>
                  )}
                  <div className="variant-checksum">
                    <label htmlFor={checksumInputId}>Expected SHA-256 (optional)</label>
                    <input
                      id={checksumInputId}
                      type="text"
                      value={expectedChecksum}
                      onChange={event => {
                        const value = event.target.value;
                        setExpectedChecksums(previous => ({ ...previous, [checksumKey]: value }));
                      }}
                      placeholder="Paste 64 hex characters from a trusted source"
                      autoComplete="off"
                      autoCapitalize="none"
                      spellCheck={false}
                      aria-invalid={checksumError ? true : undefined}
                      aria-describedby={checksumError ? `${spaceHintId} ${checksumErrorId}` : spaceHintId}
                    />
                    {checksumError && (
                      <div id={checksumErrorId} className="variant-checksum-error" role="alert">
                        {checksumError}
                      </div>
                    )}
                  </div>
                </div>
                <div className="variant-actions">
                  <span className={`fit-badge ${variant.fit}`} title="Memory fit (separate from managed disk space)">{variant.fit}</span>
                  <button
                    type="button"
                    className="primary"
                    onClick={() => void download(variant.filename)}
                    disabled={busy || spaceLoading || isActiveDownload(job) || !projection.canDownload || !!checksumError}
                    aria-describedby={startupProjection ? `${spaceHintId} ${startupHintId}` : spaceHintId}
                    title={shortageTitle}
                  >
                    Download
                  </button>
                </div>
              </div>
            );
          })}
        </section>
      )}

      {job && (
        <section className="download-job">
          <h3>Download {job.filename}</h3>
          <p>Status: {job.status}</p>
          {job.status === 'unavailable' && (
            <p role="alert">Download status unavailable (HTTP {job.httpStatus}). Check Models for the file before starting another download.</p>
          )}
          {!submittedLoadAfterDownload && <p className="muted">Download only. This job will not load a model.</p>}
          <div className="progress-bar"><div style={{ width: `${progress}%` }} /></div>
          <p className="muted">{job.bytes_downloaded} / {job.total_bytes ?? '?'} bytes</p>
          {job.status === 'complete' && (
            <div className="download-checksum" role="group" aria-label="Downloaded file checksum">
              <p className="download-checksum-line">
                SHA-256:{' '}
                {downloadedDigest ? <code className="download-checksum-digest">{downloadedDigest}</code> : 'not reported'}
              </p>
              <p className="download-checksum-line">
                Checksum:{' '}
                <strong className={checksumVerified ? 'checksum-verified' : 'checksum-unverified'}>
                  {checksumVerified ? 'Transfer verified' : 'Unverified'}
                </strong>
              </p>
            </div>
          )}
          {isActiveDownload(job) && retrySeconds > 0 && (
            <p role="status">Could not check progress. Retrying in {retrySeconds} s.</p>
          )}
          {isActiveDownload(job) && (
            <button className="danger" onClick={() => void cancel()}>Cancel</button>
          )}
          {job.status === 'complete' && job.indexed === false && (
            <p role="alert">File saved but missing from Models. Check the file and run Scan in Models.</p>
          )}
          {job.error && <div className="error">{job.error}</div>}
        </section>
      )}
      {error && <div className="error">Error: {error}</div>}
    </div>
  );
}
