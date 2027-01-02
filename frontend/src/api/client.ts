import type { CompiledContext, InferenceParameters, SettingsUpdate, TaskState } from '../types';

const BASE_URL = '/api';

async function request<T>(endpoint: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`${BASE_URL}${endpoint}`, {
    ...options,
    headers: { 'Content-Type': 'application/json', ...options?.headers },
  });
  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: response.statusText }));
    throw Object.assign(new Error(error.detail || `HTTP ${response.status}`), { status: response.status });
  }
  if (response.status === 204) {
    return undefined as T;
  }
  return response.json();
}

export const api = {
  health: () => request<import('../types').HealthStatus>('/health'),
  device: (signal?: AbortSignal) => request<import('../types').DeviceStatus>('/device', signal ? { signal } : undefined),
  settings: () => request<import('../types').Settings>('/settings'),
  updateSettings: (s: SettingsUpdate) => request<import('../types').Settings>('/settings', {
    method: 'POST',
    headers: { 'X-Settings-Fields': Object.entries(s).filter(([, value]) => value !== undefined).map(([key]) => key).join(',') },
    body: JSON.stringify(s),
  }),

  scanRoots: () => request<{ roots: string[] }>('/scan-roots'),
  addScanRoot: (root: string) => request<{ roots: string[] }>('/scan-roots', { method: 'POST', body: JSON.stringify({ path: root }) }),
  scan: () => request<{ found: number; total: number }>('/scan', { method: 'POST' }),
  models: () => request<import('../types').ModelRecord[]>('/models'),
  registerModel: (path: string) => request<{ model: import('../types').ModelRecord; roots: string[] }>('/models/register', { method: 'POST', body: JSON.stringify({ path }) }),
  browse: (path?: string) => request<{ path: string; parent: string | null; entries: Array<{ name: string; path: string; is_dir: boolean; size_bytes: number }> }>(`/fs/browse${path ? `?path=${encodeURIComponent(path)}` : ''}`),
  deleteModel: (path: string) => request<void>('/models', { method: 'DELETE', body: JSON.stringify({ path }) }),
  verifyModel: (path: string) => request<{ sha256: string }>('/models/verify', { method: 'POST', body: JSON.stringify({ path }) }),
  memoryEstimate: (payload: { model_path: string; n_ctx: number; n_gpu_layers: number }, signal?: AbortSignal) =>
    request<import('../types').MemoryEstimate>('/models/memory-estimate', {
      method: 'POST',
      body: JSON.stringify(payload),
      signal,
    }),

  profiles: () => request<import('../types').Profile[]>('/profiles'),
  createProfile: (p: any) => request<import('../types').Profile>('/profiles', { method: 'POST', body: JSON.stringify(p) }),
  updateProfile: (id: number, p: any) => request<import('../types').Profile>(`/profiles/${id}`, { method: 'PATCH', body: JSON.stringify(p) }),
  getProfile: (id: number) => request<import('../types').Profile>(`/profiles/${id}`),
  deleteProfile: (id: number) => request<void>(`/profiles/${id}`, { method: 'DELETE' }),

  chats: () => request<import('../types').ChatSession[]>('/chats'),
  createChat: (title: string, projectId?: number | null, skills?: string[]) => request<import('../types').ChatSession>('/chats', { method: 'POST', body: JSON.stringify({ title, project_id: projectId ?? null, skills }) }),
  getChat: (id: number) => request<import('../types').ChatSession>(`/chats/${id}`),
  updateChat: (id: number, fields: { title?: string; project_id?: number | null; skills?: string[] }) => request<import('../types').ChatSession>(`/chats/${id}`, { method: 'PATCH', body: JSON.stringify(fields) }),
  appendMessage: (id: number, role: string, content: string, reasoning = '') => request<import('../types').ChatSession>(`/chats/${id}/messages`, { method: 'POST', body: JSON.stringify({ role, content, reasoning }) }),
  truncateMessages: (chatId: number, messageId: number) => request<void>(`/chats/${chatId}/messages/${messageId}`, { method: 'DELETE' }),
  exportChat: (id: number) => request<{ title: string; messages: any[] }>(`/chats/${id}/export`),
  importChat: (payload: any) => request<import('../types').ChatSession>('/chats/import', { method: 'POST', body: JSON.stringify(payload) }),
  deleteChat: (id: number) => request<void>(`/chats/${id}`, { method: 'DELETE' }),
  addAttachment: (chatId: number, path: string) => request<import('../types').ChatAttachment>(`/chats/${chatId}/attachments`, { method: 'POST', body: JSON.stringify({ path }) }),
  removeAttachment: (chatId: number, attachmentId: number) => request<void>(`/chats/${chatId}/attachments/${attachmentId}`, { method: 'DELETE' }),
  getChatState: (chatId: number) => request<TaskState>(`/chats/${chatId}/state`),
  patchChatState: (chatId: number, fields: Partial<TaskState>) => request<TaskState>(`/chats/${chatId}/state`, { method: 'PATCH', body: JSON.stringify(fields) }),
  compactChat: (chatId: number) => request<{ summary: { content: string; tokens: number } | null; state: TaskState; summary_updated: boolean; tokens: number; reason?: string }>(`/chats/${chatId}/compact`, { method: 'POST' }),
  getChatContext: (chatId: number, message = '') => request<CompiledContext>(`/chats/${chatId}/context?message=${encodeURIComponent(message)}`),

  projects: {
    list: () => request<import('../types').Project[]>('/projects'),
    create: (name: string, description = '', path = '') => request<import('../types').Project>('/projects', { method: 'POST', body: JSON.stringify({ name, description, path }) }),
    update: (id: number, fields: { name?: string; description?: string; path?: string }) => request<import('../types').Project>(`/projects/${id}`, { method: 'PATCH', body: JSON.stringify(fields) }),
    remove: (id: number) => request<void>(`/projects/${id}`, { method: 'DELETE' }),
  },

  skills: {
    list: () => request<import('../types').SkillRecord[]>('/skills'),
    save: (payload: { id?: string; name: string; description: string; content: string }) => request<import('../types').SkillRecord>('/skills', { method: 'POST', body: JSON.stringify(payload) }),
    remove: (id: string) => request<void>(`/skills/${encodeURIComponent(id)}`, { method: 'DELETE' }),
    importSources: () => request<import('../types').SkillImportSource[]>('/skills/import-sources'),
    importFrom: (path: string, overwrite = false) => request<import('../types').SkillImportResult>('/skills/import', { method: 'POST', body: JSON.stringify({ path, overwrite }) }),
  },

  hooks: {
    list: () => request<import('../types').HookRecord[]>('/hooks'),
    create: (payload: { name?: string; event: string; command: string; enabled?: boolean; timeout_s?: number }) => request<import('../types').HookRecord>('/hooks', { method: 'POST', body: JSON.stringify(payload) }),
    update: (id: string, fields: Partial<{ name: string; event: string; command: string; enabled: boolean; timeout_s: number }>) => request<import('../types').HookRecord>(`/hooks/${id}`, { method: 'PATCH', body: JSON.stringify(fields) }),
    remove: (id: string) => request<void>(`/hooks/${id}`, { method: 'DELETE' }),
  },

  loadModel: (modelPath: string, parameters: any, loras: any[], backend?: string, port?: number) =>
    request<import('../types').InferenceStatus>('/inference/load', {
      method: 'POST',
      body: JSON.stringify({ model_path: modelPath, parameters, loras, backend, port }),
    }),
  loadVerifiedDownload: (jobId: string, parameters: InferenceParameters) =>
    request<import('../types').InferenceStatus>('/inference/load/verified', {
      method: 'POST',
      body: JSON.stringify({ job_id: jobId, parameters }),
    }),
  unloadModel: () => request<{ unloaded: boolean }>('/inference/unload', { method: 'POST' }),
  inferenceStatus: async () => {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 8000);
    try {
      return await request<import('../types').InferenceStatus>('/inference/status', { signal: controller.signal });
    } finally {
      clearTimeout(timeout);
    }
  },
  chatStream: async (payload: { message: string; system_prompt?: string; history?: Array<{ role: string; content: string }>; parameters?: InferenceParameters; adapters?: Array<{ id: number | string; scale: number; slot?: number }>; chat_id?: number; skills?: string[]; use_tools?: boolean; rerun_from_message_id?: number; expected_transcript_version?: number }, signal?: AbortSignal) => {
    const response = await fetch(`${BASE_URL}/chat/stream`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal,
    });
    if (!response.ok) {
      const error = await response.json().catch(() => ({ detail: response.statusText }));
      throw Object.assign(new Error(error.detail || `HTTP ${response.status}`), { status: response.status });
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
    comparisons: () => request<import('../types').ComparisonRunList>('/evals/comparisons'),
    runComparison: () => request<import('../types').ComparisonRun>('/evals/comparisons', {
      method: 'POST',
      body: JSON.stringify({ confirm_live: true }),
    }),
  },

  files: {
    list: (path: string) => request<{ entries: any[] }>(`/files?path=${encodeURIComponent(path)}`),
    read: (path: string) => request<{ content: string }>(`/files/read?path=${encodeURIComponent(path)}`),
    write: (path: string, content: string) => request<{ path: string; size_bytes: number }>('/files/write', { method: 'POST', body: JSON.stringify({ path, content }) }),
  },

  hf: {
    search: (query: string, signal?: AbortSignal) => request<{ models: import('../types').HFModel[] }>(`/hub/search?query=${encodeURIComponent(query)}`, { signal }),
    recommended: () => request<{ models: import('../types').RecommendedModel[] }>('/hub/recommended'),
    space: () => request<{ managed_free_bytes: number | null; managed_available_bytes: number | null }>('/hub/space'),
    variants: (repoId: string) => request<{
      repo_id: string;
      variants: import('../types').HubVariant[];
      /** Raw managed free bytes on the device. */
      managed_free_bytes?: number | null;
      /** Available bytes after outstanding reservations; null/absent means unknown/fallback. */
      managed_available_bytes?: number | null;
    }>(`/hub/repo/${repoId}/variants`),
    download: (repoId: string, filename: string, { destination, expectedSha256 }: { destination?: string; expectedSha256?: string } = {}) => {
      const checksum = typeof expectedSha256 === 'string' ? expectedSha256.trim() : '';
      return request<import('../types').DownloadJob>(checksum ? '/hub/download/verified' : '/hub/download', {
        method: 'POST',
        body: JSON.stringify({
          repo_id: repoId,
          filename,
          destination,
          ...(checksum ? { expected_sha256: checksum } : {}),
        }),
      });
    },
    downloadStatus: (jobId: string, signal?: AbortSignal) => request<import('../types').DownloadJob>(`/hub/downloads/${jobId}`, { signal }),
    cancelDownload: (jobId: string) => request<import('../types').DownloadJob>(`/hub/downloads/${jobId}/cancel`, { method: 'POST' }),
  },
};
