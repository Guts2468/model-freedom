import { useState, useEffect, useCallback } from 'react';
import { api } from '../api/client';
import type { Profile } from '../types';

export function useProfiles() {
  const [profiles, setProfiles] = useState<Profile[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const fetchProfiles = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await api.profiles();
      setProfiles(data);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to fetch profiles');
    } finally {
      setLoading(false);
    }
  }, []);

  const createProfile = useCallback(async (profile: Omit<Profile, 'id'>) => {
    setError(null);
    try {
      const newProfile = await api.createProfile(profile);
      setProfiles(prev => [...prev, newProfile]);
      return newProfile;
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Create profile failed');
      return null;
    }
  }, []);

  const deleteProfile = useCallback(async (id: number) => {
    setError(null);
    try {
      await api.deleteProfile(id);
      setProfiles(prev => prev.filter(profile => profile.id !== id));
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Delete profile failed');
    }
  }, []);

  useEffect(() => { fetchProfiles(); }, [fetchProfiles]);

  return { profiles, loading, error, fetchProfiles, createProfile, deleteProfile };
}
