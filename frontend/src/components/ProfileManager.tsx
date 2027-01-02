import { useState, useEffect, useMemo } from 'react';
import { api } from '../api/client';
import type { Profile, EditorState, ServingProfile, SkillRecord } from '../types';

interface ProfileManagerProps {
  onLoadProfile: (profile: any) => void;
  onLoadFailed?: () => void;
  onApplied?: (status: any) => void;
  currentConfig?: EditorState;
  skills: SkillRecord[];
  onNewChatWithProfile: (profile: Profile) => void;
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

const FALLBACK_PARAMETERS = {
  n_ctx: 4096,
  temperature: 0.7,
  top_p: 0.95,
  top_k: 40,
  repeat_penalty: 1.1,
  frequency_penalty: 0,
  presence_penalty: 0,
  mirostat: 0,
  mirostat_tau: 5,
  mirostat_eta: 0.1,
  rope_scaling: 1,
  rope_freq_base: 10000,
  n_gpu_layers: -1,
  n_batch: 512,
  threads: 4,
};

const emptyForm = {
  name: '',
  icon: '',
  description: '',
  model: '',
  systemPrompt: '',
  temperature: 0.7,
  topP: 0.95,
  nCtx: 4096,
  skills: [] as string[],
};

export type ProfileFormState = typeof emptyForm;

/** Build the POST/PATCH payload without dropping the editor's custom prompt template. */
export function profilePayloadFromForm(
  form: ProfileFormState,
  base?: Profile,
  currentConfig?: EditorState,
) {
  const config = currentConfig;
  const baseParameters = base?.parameters ?? (config ? parametersFromConfig(config) : FALLBACK_PARAMETERS);
  const parameters = {
    ...baseParameters,
    n_ctx: form.nCtx,
    temperature: form.temperature,
    top_p: form.topP,
  };
  const loras = base?.loras ?? config?.lora_adapters.filter(adapter => adapter.enabled) ?? [];
  return {
    name: form.name.trim(),
    icon: form.icon.trim(),
    description: form.description.trim(),
    model_path: form.model,
    system_prompt: form.systemPrompt,
    prompt_template: base?.prompt_template ?? currentConfig?.prompt_template ?? '',
    skills: form.skills,
    parameters,
    loras,
  };
}

export function ProfileManager({ onLoadProfile, onApplied, onLoadFailed, currentConfig, skills, onNewChatWithProfile }: ProfileManagerProps) {
  const [profiles, setProfiles] = useState<Profile[]>([]);
  const [servingProfiles, setServingProfiles] = useState<ServingProfile[]>([]);
  const [models, setModels] = useState<any[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [form, setForm] = useState({ ...emptyForm });
  const [editingId, setEditingId] = useState<number | null>(null);
  const [skillFilter, setSkillFilter] = useState('');

  useEffect(() => {
    void fetchProfiles();
    void fetchServingProfiles();
    void fetchModels();
    // eslint-disable-next-line react-hooks/exhaustive-deps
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
      setProfiles(await api.profiles());
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to fetch profiles');
    }
  };

  const fetchModels = async () => {
    try {
      setModels(await api.models());
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to fetch models');
    }
  };

  const filteredSkills = useMemo(() => {
    const needle = skillFilter.trim().toLowerCase();
    const list = needle
      ? skills.filter(skill => `${skill.name} ${skill.id} ${skill.description || ''}`.toLowerCase().includes(needle))
      : skills;
    return list;
  }, [skills, skillFilter]);

  const resetForm = () => {
    setForm({ ...emptyForm });
    setEditingId(null);
    setSkillFilter('');
  };

  const startEdit = (profile: Profile) => {
    setEditingId(profile.id);
    setForm({
      name: profile.name,
      icon: profile.icon || '',
      description: profile.description || '',
      model: profile.model_path,
      systemPrompt: profile.system_prompt || '',
      temperature: profile.parameters?.temperature ?? 0.7,
      topP: profile.parameters?.top_p ?? 0.95,
      nCtx: profile.parameters?.n_ctx ?? 4096,
      skills: profile.skills || [],
    });
    setSkillFilter('');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const toggleFormSkill = (id: string) => {
    setForm(prev => ({
      ...prev,
      skills: prev.skills.includes(id) ? prev.skills.filter(item => item !== id) : [...prev.skills, id],
    }));
  };

  const buildProfilePayload = (base?: Profile) => profilePayloadFromForm(form, base, currentConfig);

  const handleSave = async () => {
    if (!form.name.trim() || !form.model) {
      setError('Profile name and base model are required');
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const editing = editingId != null ? profiles.find(item => item.id === editingId) : undefined;
      const payload = buildProfilePayload(editing);
      if (editingId != null) {
        await api.updateProfile(editingId, payload);
      } else {
        await api.createProfile(payload);
      }
      await fetchProfiles();
      resetForm();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Save profile failed');
    } finally {
      setLoading(false);
    }
  };

  const handleDuplicate = async (profile: Profile) => {
    setLoading(true);
    setError(null);
    try {
      await api.createProfile({ ...profile, id: undefined, name: `${profile.name} copy` });
      await fetchProfiles();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Duplicate failed');
    } finally {
      setLoading(false);
    }
  };

  const handleDelete = async (id: number) => {
    setLoading(true);
    setError(null);
    try {
      await api.deleteProfile(id);
      if (editingId === id) resetForm();
      await fetchProfiles();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Delete failed');
    } finally {
      setLoading(false);
    }
  };

  const handleSaveServingProfile = async () => {
    if (!currentConfig || !form.model) return;
    setLoading(true);
    setError(null);
    try {
      const adapter_slots = currentConfig.lora_adapters
        .filter(a => a.enabled)
        .map((a, index) => ({ ...a, slot: index, scale: a.scale ?? a.alpha }));
      await api.servingProfiles.create({
        name: `${form.name.trim() || form.model.split('/').pop()} serving`,
        backend: currentConfig.backend,
        base_model: form.model,
        adapter_slots,
        parameters: parametersFromConfig(currentConfig),
        launch_flags: [],
        port: currentConfig.port,
      });
      await fetchServingProfiles();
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
      onLoadFailed?.();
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
        <h3>Custom Profiles ({profiles.length})</h3>
      </div>
      <p className="hint">
        A profile is a saved assistant setup: icon, name, system prompt, base model, sampling values, adapters and
        default skills. Apply one to load it into the editor, or start a new chat directly with its prompt and
        skills.
      </p>

      <div className="profile-form">
        <h4>{editingId != null ? 'Edit profile' : 'New profile'}</h4>
        <div className="profile-form-grid">
          <div className="config-row">
            <label>Icon</label>
            <input
              value={form.icon}
              onChange={e => setForm(prev => ({ ...prev, icon: e.target.value.slice(0, 4) }))}
              placeholder="🤖"
              maxLength={4}
            />
          </div>
          <div className="config-row">
            <label>Name</label>
            <input
              value={form.name}
              onChange={e => setForm(prev => ({ ...prev, name: e.target.value }))}
              placeholder="e.g. Coding Partner"
            />
          </div>
          <div className="config-row">
            <label>Base model</label>
            <select value={form.model} onChange={e => setForm(prev => ({ ...prev, model: e.target.value }))}>
              <option value="">Select base model</option>
              {models.map(m => (
                <option key={m.path} value={m.path}>{m.name}</option>
              ))}
            </select>
          </div>
          <div className="config-row">
            <label>Description</label>
            <input
              value={form.description}
              onChange={e => setForm(prev => ({ ...prev, description: e.target.value }))}
              placeholder="What is this assistant for?"
            />
          </div>
        </div>

        <div className="config-row">
          <label>System prompt (persona and rules)</label>
          <textarea
            rows={4}
            value={form.systemPrompt}
            onChange={e => setForm(prev => ({ ...prev, systemPrompt: e.target.value }))}
            placeholder="You are a concise local coding assistant. Use tools only when needed…"
          />
        </div>

        <div className="profile-form-grid">
          <div className="config-row">
            <label>Temperature</label>
            <input
              type="number"
              min={0}
              max={2}
              step={0.05}
              value={form.temperature}
              onChange={e => setForm(prev => ({ ...prev, temperature: Number(e.target.value) }))}
            />
          </div>
          <div className="config-row">
            <label>Top-p</label>
            <input
              type="number"
              min={0}
              max={1}
              step={0.01}
              value={form.topP}
              onChange={e => setForm(prev => ({ ...prev, topP: Number(e.target.value) }))}
            />
          </div>
          <div className="config-row">
            <label>Context (n_ctx)</label>
            <input
              type="number"
              min={128}
              step={128}
              value={form.nCtx}
              onChange={e => setForm(prev => ({ ...prev, nCtx: Number(e.target.value) }))}
            />
          </div>
        </div>

        <div className="config-row">
          <label>
            Default skills {form.skills.length ? `(${form.skills.length} selected)` : ''}
            <input
              className="profile-skill-filter"
              value={skillFilter}
              onChange={e => setSkillFilter(e.target.value)}
              placeholder="Filter skills…"
            />
          </label>
          <div className="profile-skill-list">
            {filteredSkills.map(skill => (
              <label key={skill.id} className="profile-skill-option" title={skill.description || skill.id}>
                <input
                  type="checkbox"
                  checked={form.skills.includes(skill.id)}
                  onChange={() => toggleFormSkill(skill.id)}
                />
                <span>{skill.name}</span>
              </label>
            ))}
            {filteredSkills.length === 0 && <span className="muted">No skills match.</span>}
          </div>
        </div>

        <div className="profile-form-actions">
          <button className="primary" onClick={() => void handleSave()} disabled={loading || !form.name.trim() || !form.model}>
            {editingId != null ? 'Save changes' : 'Create profile'}
          </button>
          {editingId != null && (
            <button onClick={resetForm} disabled={loading}>Cancel</button>
          )}
        </div>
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
                <div className="profile-name">
                  <span className="profile-icon">{profile.icon || '🤖'}</span> {profile.name}
                </div>
                {profile.description && <div className="profile-description">{profile.description}</div>}
                <div className="profile-model">
                  {profile.model_path.split('/').pop()} · temp {profile.parameters?.temperature ?? '?'} · ctx{' '}
                  {profile.parameters?.n_ctx ?? '?'}
                  {profile.skills?.length ? ` · ${profile.skills.length} skill(s)` : ''}
                  {profile.loras?.length ? ` · ${profile.loras.length} adapter(s)` : ''}
                </div>
              </div>
              <div className="profile-actions">
                <button onClick={() => onNewChatWithProfile(profile)} title="Start a new chat with this profile">
                  New chat
                </button>
                <button onClick={() => onLoadProfile(profile)} title="Load into model editor">Load</button>
                <button onClick={() => startEdit(profile)}>Edit</button>
                <button onClick={() => void handleDuplicate(profile)} disabled={loading}>Duplicate</button>
                <button onClick={() => void handleDelete(profile.id)} className="danger">Delete</button>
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
          onClick={() => void handleSaveServingProfile()}
          disabled={loading || !currentConfig || !form.model}
          title={!form.model ? 'Pick a base model in the profile form above first' : undefined}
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
                <button onClick={() => void handleApplyServingProfile(profile.id)} disabled={loading}>Apply</button>
                <button onClick={() => void handleDeleteServing(profile.id)} className="danger" disabled={loading}>Delete</button>
              </div>
            </div>
          ))
        )}
      </div>
    </div>
  );
}
