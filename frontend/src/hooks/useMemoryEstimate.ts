import { useEffect, useRef, useState } from 'react';
import {
  AdvisoryCoordinator,
  advisoryPayload,
  advisorySkipReason,
  describeAdvisoryError,
  type AdvisoryEligibility,
  type AdvisoryPayload,
} from '../lib/advisory';
import type { MemoryEstimate } from '../types';

export const ADVISORY_EXPIRY_MS = 60_000;

export interface MemoryEstimateState {
  estimate: MemoryEstimate | null;
  loading: boolean;
  skipReason: string | null;
  error: string | null;
}

export interface MemoryEstimateResult extends MemoryEstimateState {
  refresh: () => void;
  expired: boolean;
}

const EMPTY: MemoryEstimateState = {
  estimate: null,
  loading: false,
  skipReason: null,
  error: null,
};

export function useMemoryEstimate(
  eligibility: AdvisoryEligibility & { enabled: boolean },
): MemoryEstimateResult {
  const { model, nCtx, nGpuLayers, attachedAdapters, loadedAdapterCount = 0, enabled, refreshKey = 0 } = eligibility;
  const [state, setState] = useState<MemoryEstimateState>(EMPTY);
  const [expired, setExpired] = useState(false);
  const coordinatorRef = useRef<AdvisoryCoordinator | null>(null);
  if (!coordinatorRef.current) {
    coordinatorRef.current = new AdvisoryCoordinator();
  }
  const expiryTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const latestRef = useRef<{
    enabled: boolean;
    skipReason: string | null;
    payload: AdvisoryPayload | null;
  }>({ enabled: false, skipReason: null, payload: null });

  const clearExpiry = () => {
    if (expiryTimerRef.current !== null) {
      clearTimeout(expiryTimerRef.current);
      expiryTimerRef.current = null;
    }
  };

  const skipReason = advisorySkipReason({ model, nCtx, nGpuLayers, attachedAdapters, loadedAdapterCount });
  const payload = advisoryPayload({ model, nCtx, nGpuLayers, attachedAdapters, loadedAdapterCount });
  const adaptersKey = attachedAdapters
    .map(adapter => `${adapter.path}:${adapter.enabled !== false ? 1 : 0}`)
    .join('|');

  const start = (request: typeof latestRef.current) => {
    const coordinator = coordinatorRef.current!;
    clearExpiry();
    setExpired(false);
    coordinator.cancel();
    if (!request.enabled) {
      setState(EMPTY);
      return;
    }
    if (request.skipReason || !request.payload) {
      setState({
        estimate: null,
        loading: false,
        skipReason: request.skipReason ?? 'Advisory is unavailable for this selection.',
        error: null,
      });
      return;
    }
    // Clear any previous numeric verdict immediately, including during the
    // debounce window before onStart fires, so a refresh never shows stale numbers.
    setState({ estimate: null, loading: true, skipReason: null, error: null });
    coordinator.schedule(request.payload, {
      onStart: () => setState(prev => ({ ...prev, loading: true, error: null })),
      onSuccess: estimate => {
        setState({ estimate, loading: false, skipReason: null, error: null });
        setExpired(false);
        clearExpiry();
        expiryTimerRef.current = setTimeout(() => {
          expiryTimerRef.current = null;
          setState(prev => ({ ...prev, estimate: null, loading: false, error: null }));
          setExpired(true);
        }, ADVISORY_EXPIRY_MS);
      },
      onError: error => {
        clearExpiry();
        setExpired(false);
        setState({
          estimate: null,
          loading: false,
          skipReason: null,
          error: describeAdvisoryError(error),
        });
      },
    });
  };

  useEffect(() => {
    const coordinator = coordinatorRef.current!;
    return () => {
      coordinator.cancel();
      clearExpiry();
    };
  }, []);

  useEffect(() => {
    latestRef.current = { enabled, skipReason, payload };
    start(latestRef.current);
  }, [
    enabled,
    skipReason,
    adaptersKey,
    payload?.model_path,
    payload?.n_ctx,
    payload?.n_gpu_layers,
    refreshKey,
  ]);

  const refresh = () => start(latestRef.current);

  return { ...state, refresh, expired };
}
