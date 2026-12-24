import type { InferenceParameters } from '../types';

const BASE_URL = '/api';

async function request<T>(endpoint: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`${BASE_URL}${endpoint}`, {
    headers: { 'Content-Type': 'application/json', ...options?.headers },
    ...options,
  });
  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: response.statusText }));
    throw new Error(error.detail || `HTTP ${response.status}`);
  }
  if (response.status === 204) {
    return undefined as T;
  }
  return response.json();
}

export const api = {
  health: () => request<import('../types').HealthStatus>('/health'),
  device: () => request<import('../types').DeviceStatus>('/device'),
  settings: () => request<import('../types').Settings>('/settings'),
  updateSettings: (s: { hf_opt_in?: boolean; file_tools_enabled?: boolean; vllm_opt_in?: boolean; setup_complete?: boolean }) => request<import('../types').Settings>('/settings', { method: 'POST', body: JSON.stringify(s) }),

  scanRoots: () => request<{ roots: string[] }>('/scan-roots'),
  addScanRoot: (root: string) => request<{ roots: string[] }>('/scan-roots', { method: 'POST', body: JSON.stringify({ path: root }) }),
  scan: () => request<{ found: number; total: number }>('/scan', { method: 'POST' }),
  models: () => request<import('../types').ModelRecord[]>('/models'),
  registerModel: (path: string) => request<{ model: import('../types').ModelRecord; roots: string[] }>('/models/register', { method: 'POST', body: JSON.stringify({ path }) }),
  browse: (path?: string) => request<{ path: string; parent: string | null; entries: Array<{ name: string; path: string; is_dir: boolean; size_bytes: number }> }>(`/fs/browse${path ? `?path=${encodeURIComponent(path)}` : ''}`),
  deleteModel: (path: string) => request<void>('/models', { method: 'DELETE', body: JSON.stringify({ path }) }),
  verifyModel: (path: string) => request<{ sha256: string }>('/models/verify', { method: 'POST', body: JSON.stringify({ path }) }),

  profiles: () => request<import('../types').Profile[]>('/profiles'),
  createProfile: (p: any) => request<import('../types').Profile>('/profiles', { method: 'POST', body: JSON.stringify(p) }),
  getProfile: (id: number) => request<import('../types').Profile>(`/profiles/${id}`),
  deleteProfile: (id: number) => request<void>(`/profiles/${id}`, { method: 'DELETE' }),

  chats: () => request<import('../types').ChatSession[]>('/chats'),
  createChat: (title: string) => request<import('../types').ChatSession>('/chats', { method: 'POST', body: JSON.stringify({ title }) }),
  getChat: (id: number) => request<import('../types').ChatSession>(`/chats/${id}`),
  appendMessage: (id: number, role: string, content: string) => request<import('../types').ChatSession>(`/chats/${id}/messages`, { method: 'POST', body: JSON.stringify({ role, content }) }),
  exportChat: (id: number) => request<{ title: string; messages: any[] }>(`/chats/${id}/export`),
  importChat: (payload: any) => request<import('../types').ChatSession>('/chats/import', { method: 'POST', body: JSON.stringify(payload) }),
  deleteChat: (id: number) => request<void>(`/chats/${id}`, { method: 'DELETE' }),

  loadModel: (modelPath: string, parameters: any, loras: any[], backend?: string, port?: number) =>
    request<import('../types').InferenceStatus>('/inference/load', {
      method: 'POST',
      body: JSON.stringify({ model_path: modelPath, parameters, loras, backend, port }),
    }),
  unloadModel: () => request<{ unloaded: boolean }>('/inference/unload', { method: 'POST' }),
  inferenceStatus: () => request<import('../types').InferenceStatus>('/inference/status'),
  chatStream: async (payload: { message: string; system_prompt?: string; history?: Array<{ role: string; content: string }>; parameters?: InferenceParameters; adapters?: Array<{ id: number | string; scale: number; slot?: number }> }) => {
    const response = await fetch(`${BASE_URL}/chat/stream`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!response.ok) {
      const error = await response.json().catch(() => ({ detail: response.statusText }));
      throw new Error(error.detail || `HTTP ${response.status}`);
    }
    return response;
  },

  adapters: {
    list: () => request<import('../types').LoRAAdapter[]>('/adapters'),
    import: (payload: import('../types').AdapterImportPayload) => request<import('../types').LoRAAdapter>('/adapters', { method: 'POST', body: JSON.stringify(payload) }),
    validate: (payload: import('../types').AdapterValidatePayload) => request<import('../types').AdapterValidateResult>('/adapters/validate', { method: 'POST', body: JSON.stringify(payload) }),
    convert: (id: number, payload: { base_config_dir: string; outfile?: string }) => request<import('../types').LoRAAdapter>(`/adapters/${id}/convert`, { method: 'POST', body: JSON.stringify(payload) }),
    remove: (id: number) => request<void>(`/adapters/${id}`, { method: 'DELETE' }),
  },

  servingProfiles: {
    list: () => request<import('../types').ServingProfile[]>('/serving-profiles'),
    create: (payload: Record<string, unknown>) => request<import('../types').ServingProfile>('/serving-profiles', { method: 'POST', body: JSON.stringify(payload) }),
    get: (id: number) => request<import('../types').ServingProfile>(`/serving-profiles/${id}`),
    remove: (id: number) => request<void>(`/serving-profiles/${id}`, { method: 'DELETE' }),
    apply: (id: number) => request<{ profile_id: number; status: import('../types').InferenceStatus }>(`/serving-profiles/${id}/apply`, { method: 'POST' }),
  },

  evals: {
    bench: (payload: Record<string, unknown>) => request<import('../types').BenchResult>('/evals/bench', { method: 'POST', body: JSON.stringify(payload) }),
    refusals: () => request<import('../types').RefusalResult>('/evals/refusals'),
    export: (writeVerification = false) => request<{ markdown: string; wrote_verification: boolean }>('/evals/export', { method: 'POST', body: JSON.stringify({ write_verification: writeVerification }) }),
  },

  files: {
    list: (path: string) => request<{ entries: any[] }>(`/files?path=${encodeURIComponent(path)}`),
    read: (path: string) => request<{ content: string }>(`/files/read?path=${encodeURIComponent(path)}`),
    write: (path: string, content: string) => request<{ path: string; size_bytes: number }>('/files/write', { method: 'POST', body: JSON.stringify({ path, content }) }),
  },

  hf: {
    search: (query: string) => request<{ models: import('../types').HFModel[] }>(`/hub/search?query=${encodeURIComponent(query)}`),
    recommended: () => request<{ models: import('../types').RecommendedModel[] }>('/hub/recommended'),
    variants: (repoId: string) => request<{ repo_id: string; variants: import('../types').HubVariant[] }>(`/hub/repo/${repoId}/variants`),
    download: (repoId: string, filename: string, destination?: string) =>
      request<import('../types').DownloadJob>('/hub/download', {
        method: 'POST',
        body: JSON.stringify({ repo_id: repoId, filename, destination }),
      }),
    downloadStatus: (jobId: string) => request<import('../types').DownloadJob>(`/hub/downloads/${jobId}`),
    cancelDownload: (jobId: string) => request<import('../types').DownloadJob>(`/hub/downloads/${jobId}/cancel`, { method: 'POST' }),
  },
};
