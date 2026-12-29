import type { DownloadJob } from '../types';

export type DownloadView = DownloadJob | (Omit<DownloadJob, 'status'> & {
  status: 'unavailable';
  httpStatus: number;
});

export function isActiveDownload(job: DownloadView | null): job is DownloadJob & { status: 'queued' | 'running' } {
  return job?.status === 'queued' || job?.status === 'running';
}

export function httpStatus(error: unknown): number | undefined {
  if (error && typeof error === 'object' && 'status' in error &&
      typeof error.status === 'number' && error.status >= 400 && error.status <= 599) {
    return error.status;
  }
}

/** A status request never starts, cancels or resumes a transfer. */
export function pollDownload(
  id: string,
  fetchStatus: (id: string, signal: AbortSignal) => Promise<DownloadJob>,
  onStatus: (job: DownloadJob) => void,
  onRetry: (seconds: number) => void,
  onUnavailable: (status: number) => void,
) {
  let stopped = false;
  let retrySeconds = 1;
  let controller: AbortController | undefined;
  let timer = setTimeout(poll, 500);

  async function poll() {
    const request = new AbortController();
    controller = request;
    const { signal } = request;
    const timeout = setTimeout(() => request.abort(), 10000);
    timer = timeout;
    let next: DownloadJob;
    try {
      next = await fetchStatus(id, signal);
      if (stopped) return;
      if (signal.aborted || next.job_id !== id ||
          !['queued', 'running', 'complete', 'error', 'cancelled'].includes(next.status)) {
        throw new Error('Invalid download status');
      }
    } catch (error) {
      if (stopped) return;
      const status = httpStatus(error);
      if (status && ![408, 425, 429, 500, 502, 503, 504].includes(status)) {
        onUnavailable(status);
        return;
      }
      onRetry(retrySeconds);
      if (stopped) return;
      timer = setTimeout(poll, retrySeconds * 1000);
      retrySeconds = Math.min(8, retrySeconds * 2);
      return;
    } finally {
      clearTimeout(timeout);
    }
    retrySeconds = 1;
    onStatus(next);
    if (!stopped && isActiveDownload(next)) timer = setTimeout(poll, 500);
  }

  return () => {
    stopped = true;
    clearTimeout(timer);
    controller?.abort();
  };
}
