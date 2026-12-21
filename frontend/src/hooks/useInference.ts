import { useState, useCallback, useEffect } from 'react';
import { api } from '../api/client';
import type { InferenceParameters, LoRAAdapter, ServingBackend } from '../types';

export interface InferenceState {
  backendAvailable: boolean;
  loaded: boolean;
  modelPath?: string;
  adapters: unknown[];
  backend?: string;
}

export function useInference() {
  const [state, setState] = useState<InferenceState>({
    backendAvailable: false,
    loaded: false,
    adapters: [],
  });
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const fetchStatus = useCallback(async () => {
    setError(null);
    try {
      const data = await api.inferenceStatus();
      setState({
        backendAvailable: data.backend_available,
        loaded: data.loaded,
        modelPath: data.model_path,
        adapters: data.adapters,
        backend: data.backend,
      });
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to fetch inference status');
    }
  }, []);

  const loadModel = useCallback(async (
    modelPath: string,
    parameters: InferenceParameters,
    loras: LoRAAdapter[],
    backend?: ServingBackend,
    port?: number,
  ) => {
    setLoading(true);
    setError(null);
    try {
      const data = await api.loadModel(modelPath, parameters, loras, backend, port);
      setState(prev => ({ ...prev, loaded: data.loaded, modelPath, adapters: data.adapters, backend: data.backend }));
      return data;
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Load model failed');
      return null;
    } finally {
      setLoading(false);
    }
  }, []);

  const unloadModel = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      await api.unloadModel();
      setState(prev => ({ ...prev, loaded: false, modelPath: undefined, adapters: [] }));
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Unload model failed');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => { fetchStatus(); }, [fetchStatus]);

  return { ...state, loading, error, fetchStatus, loadModel, unloadModel };
}
