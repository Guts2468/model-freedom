export type ModelInventoryStatus = 'present' | 'missing' | 'changed' | 'unavailable';

export interface ModelRecord {
  path: string;
  name: string;
  format: 'gguf' | 'safetensors' | 'pytorch' | 'unknown';
  size_bytes: number;
  modified_at: number;
  fit?: FitHint;
  exists?: boolean;
  inventory_status?: ModelInventoryStatus;
  /** Current logical size on disk; null means unknown. Absent falls back to size_bytes for totals. */
  current_size_bytes?: number | null;
  sha256?: string | null;
  /** Number of OTHER current paths with the same digest (excludes this path). */
  duplicate_count?: number;
  metadata?: {
    quantization?: string;
    architecture?: string;
    context_length?: number;
    parameter_count?: string;
    [key: string]: any;
  };
}

export interface Settings {
  hf_opt_in: boolean;
  file_tools_enabled: boolean;
  vllm_opt_in?: boolean;
  setup_complete?: boolean;
  skill_router_enabled?: boolean;
  /** Advisory-only assumptions for /api/models/memory-estimate; null means unset. */
  memory_estimate_cache_type_k: string | null;
  memory_estimate_cache_type_v: string | null;
  memory_estimate_runtime_overhead_bytes: number | null;
  memory_estimate_reserve_bytes: number | null;
}

export type SettingsUpdate = Partial<Settings>;

export interface InferenceParameters {
  n_ctx: number;
  temperature: number;
  top_p: number;
  top_k: number;
  repeat_penalty: number;
  frequency_penalty: number;
  presence_penalty: number;
  mirostat: number;
  mirostat_tau: number;
  mirostat_eta: number;
  rope_scaling: number;
  rope_freq_base: number;
  n_gpu_layers: number;
  n_batch: number;
  threads: number;
}

export type AdapterRole = 'writer' | 'reviewer' | 'critic' | 'general';
export type AdapterFormat = 'gguf' | 'peft_safetensors';
export type ServingBackend = 'llama_server' | 'vllm_http' | 'llama_cpp_inprocess';

export interface LoRAAdapter {
  path: string;
  alpha: number;
  enabled: boolean;
  id?: number | string;
  name?: string;
  role?: AdapterRole;
  base_model?: string;
  format?: AdapterFormat;
  rank?: number | null;
  scale?: number;
  hash?: string;
  created_at?: string;
}

export interface AdapterImportPayload {
  name: string;
  path: string;
  role?: AdapterRole;
  base_model?: string;
  format?: AdapterFormat;
  scale?: number;
}

export interface AdapterValidatePayload {
  adapter_id: number;
  backend: string;
  base_model?: string;
}

export interface AdapterValidateResult {
  ok: boolean;
  adapter_id: number;
  backend: string;
}

export interface ChatAdapterSelection {
  id: number | string;
  scale: number;
  /** Load-order slot assigned by /api/inference/load; disambiguates duplicate ids. */
  slot?: number;
}

export interface EditorState {
  n_ctx: number;
  temperature: number;
  top_p: number;
  top_k: number;
  repeat_penalty: number;
  frequency_penalty: number;
  presence_penalty: number;
  mirostat_mode: number;
  mirostat_tau: number;
  mirostat_eta: number;
  rope_freq_base: number;
  rope_freq_scale: number;
  n_gpu_layers: number;
  n_batch: number;
  n_threads: number;
  prompt_template: string;
  system_prompt: string;
  lora_adapters: LoRAAdapter[];
  model_path: string;
  backend: ServingBackend;
  port: number;
}

export interface Profile {
  id: number;
  name: string;
  model_path: string;
  system_prompt: string;
  prompt_template: string;
  description?: string;
  icon?: string;
  skills?: string[];
  parameters: InferenceParameters;
  loras: LoRAAdapter[];
}

export interface ServingProfile {
  id: number;
  name: string;
  backend: ServingBackend;
  base_model: string;
  adapter_slots: LoRAAdapter[];
  parameters: InferenceParameters;
  launch_flags: string[];
  port: number;
  created_at?: string;
}

export interface ChatAttachment {
  id: number;
  path: string;
  kind: 'file' | 'folder';
  name: string;
  created_at?: string;
}

export interface ChatSession {
  id: number;
  title: string;
  project_id?: number | null;
  skills?: string[];
  transcript_version?: number;
  attachments?: ChatAttachment[];
  messages: ChatMessage[];
}

export interface Project {
  id: number;
  name: string;
  description: string;
  path?: string;
  created_at?: string;
  updated_at?: string;
}

export interface SkillRecord {
  id: string;
  name: string;
  description: string;
  content: string;
  path?: string;
}

export type HookEvent = 'pre_prompt' | 'post_response' | 'tool_before' | 'tool_after';

export interface HookRecord {
  id: string;
  name: string;
  event: HookEvent;
  command: string;
  enabled: boolean;
  timeout_s?: number;
}

export interface ChatMessage {
  id?: number;
  role: 'user' | 'assistant' | 'system';
  content: string;
  reasoning?: string;
}

export interface TaskState {
  goal: string;
  constraints: string[];
  definition_of_done: string[];
  decisions: string[];
  completed: string[];
  open_questions: string[];
  next_action: string;
  artifacts: string[];
}

export interface CompiledContext {
  sections: Array<{ name: string; tokens: number }>;
  budget_tokens: number;
  total_tokens: number;
  truncated: boolean;
  compacted: boolean;
  summary_updated?: boolean;
  retrieved: {
    messages: number;
    chunks: number;
    tool_results: number;
  };
  routed_skills?: string[];
}

export interface HealthStatus {
  status: string;
  local_only: boolean;
  database: string;
  telemetry: boolean;
  database_path?: string;
  data_dir?: string;
  scan_roots?: string[];
  auto_model_dirs?: string[];
  managed_models_dir?: string;
  model_count?: number;
  setup_complete?: boolean;
  llama_server?: {
    available: boolean;
    path: string | null;
    detail: string;
  };
  gpu?: {
    available: boolean;
    name: string | null;
    detail: string;
    memory_total_bytes?: number | null;
    memory_free_bytes?: number | null;
  };
  ram?: MemoryStats;
  vram?: VramStats;
  inference: {
    backend_available: boolean;
    loaded: boolean;
    reason: string;
    llama_server_available?: boolean;
    gpu?: {
      available: boolean;
      name: string | null;
      detail: string;
    };
  };
}

export interface VramSample {
  free_bytes: number;
  device?: string | null;
}

export interface InferenceStatus {
  backends?: Record<string, boolean>;
  runtime_diagnostics?: {
    phase: 'loading' | 'started' | 'unloaded' | 'failed';
    codes?: string[];
    before_load?: VramSample | null;
    after_unload?: VramSample | null;
  } | null;
  model_file_changed?: boolean;
  requested_model_path?: string;
  backend_available: boolean;
  loaded: boolean;
  model_path?: string;
  parameters?: Partial<InferenceParameters> | null;
  adapters: unknown[];
  reason?: string;
  backend?: string;
}

export type MemoryEstimateStatus =
  | 'unknown'
  | 'insufficient_memory'
  | 'advisory_within_reported_budget';

export interface MemoryEstimateComponents {
  estimated_total_bytes: number | null;
  kv_cache_bytes: number | null;
  weight_proxy_bytes?: number | null;
  adapter_bytes?: number | null;
  runtime_overhead_bytes?: number | null;
  reserve_bytes?: number | null;
}

export interface MemoryEstimateTraced {
  n_ctx?: number | null;
  n_gpu_layers?: number | null;
  cache_type_k?: string | null;
  cache_type_v?: string | null;
  runtime_overhead_bytes?: number | null;
  reserve_bytes?: number | null;
  n_parallel?: number | null;
  free_vram_bytes?: number | null;
  adapter_bytes?: number | null;
}

/** Shared contract: POST /api/models/memory-estimate. Advisory only. */
export interface MemoryEstimate {
  status: MemoryEstimateStatus;
  reasons: string[];
  components: MemoryEstimateComponents;
  free_vram_bytes: number | null;
  advisory_headroom_bytes: number | null;
  allocated_kv_tokens?: number | null;
  assumptions?: string[];
  disclaimer?: string;
  traced?: MemoryEstimateTraced | null;
}

export interface FileEntry {
  name: string;
  path: string;
  is_dir: boolean;
  size_bytes: number;
}

export interface HFModel {
  id: string;
  downloads: number;
  lastModified: string;
  pipeline_tag: string;
}

export interface BenchRun {
  name: string;
  adapters: ChatAdapterSelection[];
  chunks: number;
  chars: number;
  elapsed_s: number;
  chunks_per_second: number;
  chars_per_second: number;
  text: string;
}

export interface BenchResult {
  model_path?: string;
  model_backend?: string;
  max_tokens: number;
  temperature: number;
  chunks_per_second: number;
  chars_per_second: number;
  runs: BenchRun[];
}

export type ComparisonRunMode = 'fixture' | 'live';
export type ComparisonTaskStatus = 'pass' | 'fail' | 'skipped';

export interface ComparisonMeasurement {
  task_id: string;
  status: ComparisonTaskStatus;
  ttft_s: number | null;
  generation_tokens_per_second: number | null;
  prompt_tokens_per_second: number | null;
  detail: string | null;
}

export interface ComparisonRun {
  id: string;
  mode: ComparisonRunMode;
  model: string;
  created_at: string | null;
  n_ctx: number | null;
  temperature: number | null;
  max_tokens: number | null;
  adapters: string[];
  measured: ComparisonMeasurement[];
}

export interface ComparisonRunList {
  runs: ComparisonRun[];
}

export interface RefusalResult {
  refusals: number;
  total: number;
  score: string;
  threshold: number;
  accepted: boolean;
  examples: Array<{ id: string; prompt: string; reason: string | null; response: string }>;
  model_path: string;
  model_hash: string;
}

export interface MemoryStats {
  total_bytes: number | null;
  available_bytes: number | null;
}

export interface VramStats {
  available: boolean;
  name: string | null;
  total_bytes: number | null;
  free_bytes: number | null;
  detail: string;
}

export interface DeviceStatus {
  ram: MemoryStats;
  vram: VramStats;
  gpu: HealthStatus['gpu'];
}

export type FitHint = 'fits' | 'tight' | 'too-large' | 'unknown';

export interface HubVariant {
  filename: string;
  size_bytes: number;
  quantization: string | null;
  fit: FitHint;
}

export interface RecommendedModel {
  repo_id: string;
  display_name: string;
  description: string;
  param_size: string;
}

export type DownloadJobStatus = 'queued' | 'running' | 'complete' | 'error' | 'cancelled';

export interface DownloadJob {
  indexed?: boolean | null;
  job_id: string;
  status: DownloadJobStatus;
  repo_id: string;
  filename: string;
  path: string;
  bytes_downloaded: number;
  total_bytes: number | null;
  error: string | null;
  /** Actual lowercase SHA-256 of the downloaded file when reported on success. */
  sha256?: string | null;
  /** True only when a supplied expected SHA-256 matched the downloaded file. */
  checksum_verified?: boolean | null;
}

export type NavTab = 'chat' | 'hub' | 'models' | 'library' | 'adapters' | 'bench' | 'profiles' | 'skills';

export interface LayoutConfig {
  sidebarWidth: number;
  recentsScale: number;
  showProjects: boolean;
  showRecents: boolean;
  hiddenNav: NavTab[];
}

export interface SkillImportSource {
  label: string;
  path: string;
  skill_count: number;
}

export interface SkillImportResult {
  source: string;
  imported: string[];
  skipped: string[];
  errors: string[];
  imported_count: number;
  skipped_count: number;
  error_count: number;
}
