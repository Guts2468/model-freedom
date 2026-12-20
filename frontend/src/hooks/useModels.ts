import { useState, useEffect, useCallback } from 'react';
import { api } from '../api/client';
import type { ModelRecord } from '../types';

export function useModels() {
  const [models, setModels] = useState<ModelRecord[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const fetchModels = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await api.models();
      setModels(data);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to fetch models');
    } finally {
      setLoading(false);
    }
  }, []);

  const scan = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      await api.scan();
      await fetchModels();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Scan failed');
    } finally {
      setLoading(false);
    }
  }, [fetchModels]);

  const deleteModel = useCallback(async (path: string) => {
    setError(null);
    try {
      await api.deleteModel(path);
      setModels(prev => prev.filter(model => model.path !== path));
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Delete failed');
    }
  }, []);

  useEffect(() => { fetchModels(); }, [fetchModels]);

  return { models, loading, error, fetchModels, scan, deleteModel };
}
