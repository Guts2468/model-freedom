export interface ModelRecord {
  path: string;
  name: string;
  format: 'gguf' | 'safetensors' | 'pytorch' | 'unknown';
  size_bytes: number;
  modified_at: number;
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
}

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

export interface LoRAAdapter {
  path: string;
  alpha: number;
  enabled: boolean;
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
}

export interface Profile {
  id: number;
  name: string;
  model_path: string;
  system_prompt: string;
  prompt_template: string;
  parameters: InferenceParameters;
  loras: LoRAAdapter[];
}

export interface ChatSession {
  id: number;
  title: string;
  messages: ChatMessage[];
}

export interface ChatMessage {
  id?: number;
  role: 'user' | 'assistant' | 'system';
  content: string;
}

export interface HealthStatus {
  status: string;
  local_only: boolean;
  database: string;
  telemetry: boolean;
  inference: {
    backend_available: boolean;
    loaded: boolean;
    reason: string;
  };
}

export interface InferenceStatus {
  backend_available: boolean;
  loaded: boolean;
  model_path?: string;
  adapters: string[];
  reason?: string;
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
