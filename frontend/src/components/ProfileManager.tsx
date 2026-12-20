import { useState, useEffect } from 'react';
import { api } from '../api/client';
import type { Profile, EditorState } from '../types';

interface ProfileManagerProps {
  onLoadProfile: (profile: any) => void;
  currentConfig?: EditorState;
}

export function ProfileManager({ onLoadProfile, currentConfig }: ProfileManagerProps) {
  const [profiles, setProfiles] = useState<Profile[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [newProfileName, setNewProfileName] = useState('');
  const [newProfileModel, setNewProfileModel] = useState('');
  const [models, setModels] = useState<any[]>([]);

  useEffect(() => {
    fetchProfiles();
    fetchModels();
  }, []);

  const fetchProfiles = async () => {
    try {
      const data = await api.profiles();
      setProfiles(data);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to fetch profiles');
    }
  };

  const fetchModels = async () => {
    try {
      const data = await api.models();
      setModels(data);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to fetch models');
    }
  };

  const handleCreateProfile = async () => {
    if (!newProfileName.trim() || !newProfileModel || !currentConfig) return;
    setLoading(true);
    setError(null);
    try {
      const parameters = {
        n_ctx: currentConfig.n_ctx,
        temperature: currentConfig.temperature,
        top_p: currentConfig.top_p,
        top_k: currentConfig.top_k,
        repeat_penalty: currentConfig.repeat_penalty,
        frequency_penalty: currentConfig.frequency_penalty,
        presence_penalty: currentConfig.presence_penalty,
        mirostat: currentConfig.mirostat_mode,
        mirostat_tau: currentConfig.mirostat_tau,
        mirostat_eta: currentConfig.mirostat_eta,
        rope_scaling: currentConfig.rope_freq_scale,
        rope_freq_base: currentConfig.rope_freq_base,
        n_gpu_layers: currentConfig.n_gpu_layers,
        n_batch: currentConfig.n_batch,
        threads: currentConfig.n_threads,
      };
      await api.createProfile({
        name: newProfileName,
        model_path: newProfileModel,
        system_prompt: currentConfig.system_prompt,
        prompt_template: currentConfig.prompt_template,
        parameters,
        loras: currentConfig.lora_adapters,
      });
      await fetchProfiles();
      setNewProfileName('');
      setNewProfileModel('');
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Create profile failed');
    } finally {
      setLoading(false);
    }
  };

  const handleDelete = async (id: number) => {
    setLoading(true);
    setError(null);
    try {
      await api.deleteProfile(id);
      await fetchProfiles();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Delete failed');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="profile-manager">
      <div className="profile-header">
        <h3>Model Profiles ({profiles.length})</h3>
      </div>

      <div className="profile-create">
        <input
          type="text"
          value={newProfileName}
          onChange={e => setNewProfileName(e.target.value)}
          placeholder="Profile name"
        />
        <select value={newProfileModel} onChange={e => setNewProfileModel(e.target.value)}>
          <option value="">Select base model</option>
          {models.map(m => (
            <option key={m.path} value={m.path}>{m.name}</option>
          ))}
        </select>
        <button onClick={handleCreateProfile} disabled={loading || !newProfileName.trim() || !newProfileModel}>Save Profile</button>
      </div>

      {loading && <div className="loading">Loading...</div>}
      {error && <div className="error">Error: {error}</div>}

      <div className="profile-list">
        {profiles.length === 0 ? (
          <div className="no-profiles">No profiles saved.</div>
        ) : (
          profiles.map(profile => (
            <div key={profile.id} className="profile-card">
              <div className="profile-info">
                <div className="profile-name">{profile.name}</div>
                <div className="profile-model">{profile.model_path.split('/').pop()}</div>
              </div>
              <div className="profile-actions">
                <button onClick={() => onLoadProfile(profile)}>Load</button>
                <button onClick={() => handleDelete(profile.id)} className="danger">Delete</button>
              </div>
            </div>
          ))
        )}
      </div>
    </div>
  );
}
