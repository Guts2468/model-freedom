import { useState, useCallback } from 'react';
import { api } from '../api/client';
import type { FileEntry } from '../types';

export function useFiles() {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const list = useCallback(async (path: string): Promise<FileEntry[] | null> => {
    setLoading(true);
    setError(null);
    try {
      const data = await api.files.list(path);
      return data.entries as FileEntry[];
    } catch (e) {
      setError(e instanceof Error ? e.message : 'List files failed');
      return null;
    } finally {
      setLoading(false);
    }
  }, []);

  const read = useCallback(async (path: string) => {
    setLoading(true);
    setError(null);
    try {
      const data = await api.files.read(path);
      return data.content;
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Read file failed');
      return null;
    } finally {
      setLoading(false);
    }
  }, []);

  const write = useCallback(async (path: string, content: string) => {
    setLoading(true);
    setError(null);
    try {
      await api.files.write(path, content);
      return true;
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Write file failed');
      return false;
    } finally {
      setLoading(false);
    }
  }, []);

  return { loading, error, list, read, write };
}
