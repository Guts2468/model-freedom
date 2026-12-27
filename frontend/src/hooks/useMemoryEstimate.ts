import { useEffect, useRef, useState } from 'react';
import {
  AdvisoryCoordinator,
  advisoryPayload,
  advisorySkipReason,
  describeAdvisoryError,
  type AdvisoryEligibility,
} from '../lib/advisory';
import type { MemoryEstimate } from '../types';

export interface MemoryEstimateState {
  estimate: MemoryEstimate | null;
  loading: boolean;
  skipReason: string | null;
  error: string | null;
}

const EMPTY: MemoryEstimateState = {
  estimate: null,
  loading: false,
  skipReason: null,
  error: null,
};

export function useMemoryEstimate(
  eligibility: AdvisoryEligibility & { enabled: boolean },
): MemoryEstimateState {
  const { model, nCtx, nGpuLayers, attachedAdapters, loadedAdapterCount = 0, enabled, refreshKey = 0 } = eligibility;
  const [state, setState] = useState<MemoryEstimateState>(EMPTY);
  const coordinatorRef = useRef<AdvisoryCoordinator | null>(null);
  if (!coordinatorRef.current) {
    coordinatorRef.current = new AdvisoryCoordinator();
  }

  useEffect(() => {
    const coordinator = coordinatorRef.current!;
    return () => coordinator.cancel();
  }, []);

  const skipReason = advisorySkipReason({ model, nCtx, nGpuLayers, attachedAdapters, loadedAdapterCount });
  const payload = advisoryPayload({ model, nCtx, nGpuLayers, attachedAdapters, loadedAdapterCount });
  const adaptersKey = attachedAdapters
    .map(adapter => `${adapter.path}:${adapter.enabled !== false ? 1 : 0}`)
    .join('|');

  useEffect(() => {
    const coordinator = coordinatorRef.current!;
    if (!enabled) {
      coordinator.cancel();
      setState(EMPTY);
      return;
    }
    if (skipReason || !payload) {
      coordinator.cancel();
      setState({
        estimate: null,
        loading: false,
        skipReason: skipReason ?? 'Advisory is unavailable for this selection.',
        error: null,
      });
      return;
    }
    // Clear any previous numeric verdict immediately, including during the
    // debounce window before onStart fires, so a refresh never shows stale numbers.
    setState({ estimate: null, loading: true, skipReason: null, error: null });
    coordinator.schedule(payload, {
      onStart: () => setState(prev => ({ ...prev, loading: true, error: null })),
      onSuccess: estimate => setState({ estimate, loading: false, skipReason: null, error: null }),
      onError: error => setState({
        estimate: null,
        loading: false,
        skipReason: null,
        error: describeAdvisoryError(error),
      }),
    });
  }, [
    enabled,
    skipReason,
    adaptersKey,
    payload?.model_path,
    payload?.n_ctx,
    payload?.n_gpu_layers,
    refreshKey,
  ]);

  return state;
}
