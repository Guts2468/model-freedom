import { useState, useEffect } from 'react';
import { api } from '../api/client';
import type { Profile, EditorState, ServingProfile } from '../types';

interface ProfileManagerProps {
  onLoadProfile: (profile: any) => void;
  onApplied?: (status: any) => void;
  currentConfig?: EditorState;
}

function parametersFromConfig(config: EditorState) {
  return {
    n_ctx: config.n_ctx,
    temperature: config.temperature,
    top_p: config.top_p,
    top_k: config.top_k,
    repeat_penalty: config.repeat_penalty,
    frequency_penalty: config.frequency_penalty,
    presence_penalty: config.presence_penalty,
    mirostat: config.mirostat_mode,
    mirostat_tau: config.mirostat_tau,
    mirostat_eta: config.mirostat_eta,
    rope_scaling: config.rope_freq_scale,
    rope_freq_base: config.rope_freq_base,
    n_gpu_layers: config.n_gpu_layers,
    n_batch: config.n_batch,
    threads: config.n_threads,
  };
}

export function ProfileManager({ onLoadProfile, onApplied, currentConfig }: ProfileManagerProps) {
  const [profiles, setProfiles] = useState<Profile[]>([]);
  const [servingProfiles, setServingProfiles] = useState<ServingProfile[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [newProfileName, setNewProfileName] = useState('');
  const [newProfileModel, setNewProfileModel] = useState('');
  const [models, setModels] = useState<any[]>([]);

  useEffect(() => {
    fetchProfiles();
    fetchServingProfiles();
    fetchModels();
  }, []);

  const fetchServingProfiles = async () => {
    try {
      setServingProfiles(await api.servingProfiles.list());
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to fetch serving profiles');
    }
  };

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
      const parameters = parametersFromConfig(currentConfig);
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

  const handleSaveServingProfile = async () => {
    if (!currentConfig || !newProfileModel) return;
    setLoading(true);
    setError(null);
    try {
      const adapter_slots = currentConfig.lora_adapters
        .filter(a => a.enabled)
        .map((a, index) => ({ ...a, slot: index, scale: a.scale ?? a.alpha }));
      await api.servingProfiles.create({
        name: newProfileName.trim() || `${newProfileModel.split('/').pop()} serving`,
        backend: currentConfig.backend,
        base_model: newProfileModel,
        adapter_slots,
        parameters: parametersFromConfig(currentConfig),
        launch_flags: [],
        port: currentConfig.port,
      });
      await fetchServingProfiles();
      setNewProfileName('');
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Save serving profile failed');
    } finally {
      setLoading(false);
    }
  };

  const handleApplyServingProfile = async (id: number) => {
    setLoading(true);
    setError(null);
    try {
      const result = await api.servingProfiles.apply(id);
      onApplied?.(result.status);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Apply failed');
    } finally {
      setLoading(false);
    }
  };

  const handleDeleteServing = async (id: number) => {
    setLoading(true);
    setError(null);
    try {
      await api.servingProfiles.remove(id);
      await fetchServingProfiles();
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

      <div className="profile-header">
        <h3>Serving Profiles ({servingProfiles.length})</h3>
      </div>
      <p className="hint">
        A serving profile stores backend + base model + adapter slots + load parameters and can be launched
        without touching the current editor state.
      </p>
      <div className="profile-create">
        <button
          onClick={handleSaveServingProfile}
          disabled={loading || !currentConfig || !newProfileModel}
          title={!newProfileModel ? 'Pick a base model above first' : undefined}
        >
          Save current config as serving profile
        </button>
      </div>
      <div className="profile-list">
        {servingProfiles.length === 0 ? (
          <div className="no-profiles">No serving profiles saved.</div>
        ) : (
          servingProfiles.map(profile => (
            <div key={profile.id} className="profile-card">
              <div className="profile-info">
                <div className="profile-name">{profile.name}</div>
                <div className="profile-model">
                  {profile.backend} · {profile.base_model.split('/').pop()} · {profile.adapter_slots?.length ?? 0} adapter(s) · port {profile.port}
                </div>
              </div>
              <div className="profile-actions">
                <button onClick={() => handleApplyServingProfile(profile.id)} disabled={loading}>Apply</button>
                <button onClick={() => handleDeleteServing(profile.id)} className="danger" disabled={loading}>Delete</button>
              </div>
            </div>
          ))
        )}
      </div>
    </div>
  );
}
