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
  settings: () => request<import('../types').Settings>('/settings'),
  updateSettings: (s: { hf_opt_in?: boolean; file_tools_enabled?: boolean }) => request<import('../types').Settings>('/settings', { method: 'POST', body: JSON.stringify(s) }),
  
  scanRoots: () => request<{ roots: string[] }>('/scan-roots'),
  addScanRoot: (root: string) => request<{ roots: string[] }>('/scan-roots', { method: 'POST', body: JSON.stringify({ path: root }) }),
  scan: () => request<{ found: number; total: number }>('/scan', { method: 'POST' }),
  models: () => request<import('../types').ModelRecord[]>('/models'),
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
  
  loadModel: (modelPath: string, parameters: any, loras: any[]) => request<import('../types').InferenceStatus>('/inference/load', { method: 'POST', body: JSON.stringify({ model_path: modelPath, parameters, loras }) }),
  unloadModel: () => request<{ unloaded: boolean }>('/inference/unload', { method: 'POST' }),
  inferenceStatus: () => request<import('../types').InferenceStatus>('/inference/status'),
  chatStream: async (payload: { message: string; system_prompt?: string; history?: Array<{ role: string; content: string }>; parameters?: InferenceParameters }) => {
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
  
  files: {
    list: (path: string) => request<{ entries: any[] }>(`/files?path=${encodeURIComponent(path)}`),
    read: (path: string) => request<{ content: string }>(`/files/read?path=${encodeURIComponent(path)}`),
    write: (path: string, content: string) => request<{ path: string; size_bytes: number }>('/files/write', { method: 'POST', body: JSON.stringify({ path, content }) }),
  },
  
  hf: {
    search: (query: string) => request<{ models: any[] }>(`/hub/search?query=${encodeURIComponent(query)}`),
    download: (repoId: string, filename: string, destination: string) => request<{ path: string; size_bytes: number }>('/hub/download', { method: 'POST', body: JSON.stringify({ repo_id: repoId, filename, destination }) }),
  },
};
