import { useState, useCallback, useEffect } from 'react';
import { api } from '../api/client';
import type { Settings } from '../types';

export function useSettings() {
  const [settings, setSettings] = useState<Settings | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const fetchSettings = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await api.settings();
      setSettings(data);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to fetch settings');
    } finally {
      setLoading(false);
    }
  }, []);

  const updateSettings = useCallback(async (newSettings: Partial<Settings>) => {
    setError(null);
    try {
      const data = await api.updateSettings(newSettings);
      setSettings(data);
      return data;
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Update settings failed');
      return null;
    }
  }, []);

  useEffect(() => { fetchSettings(); }, [fetchSettings]);

  return { settings, loading, error, fetchSettings, updateSettings };
}
