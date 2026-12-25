import type { ModelRecord, EditorState, LoRAAdapter, AdapterRole, ServingBackend } from '../types';
import { pickGgufFile } from '../desktopBridge';
import { api } from '../api/client';
import { DirectoryBrowser } from './DirectoryBrowser';
import { useState } from 'react';

interface ModelConfigEditorProps {
  model: ModelRecord | null;
  config: EditorState;
  onConfigChange: (config: EditorState) => void;
  inventory?: LoRAAdapter[];
}

const ROLES: AdapterRole[] = ['writer', 'reviewer', 'critic', 'general'];

export function ModelConfigEditor({ model, config, onConfigChange, inventory = [] }: ModelConfigEditorProps) {
  const [browserOpen, setBrowserOpen] = useState(false);
  const handleChange = (key: keyof EditorState, value: unknown) => {
    onConfigChange({ ...config, [key]: value });
  };

  const handleLoRAChange = (index: number, field: keyof LoRAAdapter, value: unknown) => {
    const newAdapters = [...config.lora_adapters];
    newAdapters[index] = { ...newAdapters[index], [field]: value };
    onConfigChange({ ...config, lora_adapters: newAdapters });
  };

  const addLoRA = () => {
    onConfigChange({
      ...config,
      lora_adapters: [
        ...config.lora_adapters,
        { path: '', alpha: 1.0, scale: 1.0, enabled: true, role: 'general', name: '', id: config.lora_adapters.length },
      ],
    });
  };

  const removeLoRA = (index: number) => {
    const newAdapters = config.lora_adapters.filter((_, i) => i !== index);
    onConfigChange({ ...config, lora_adapters: newAdapters });
  };

  return (
    <div className="config-editor">
      <h3>Model Configuration{model ? `: ${model.name}` : ''}</h3>

      <div className="config-section">
        <h4>Serving</h4>
        <div className="config-row">
          <label>Model path (browse to a local heretic/abliterated GGUF)</label>
          <div className="path-picker-row">
            <input
              type="text"
              value={config.model_path}
              onChange={e => handleChange('model_path', e.target.value)}
              placeholder="/absolute/path/to/heretic-model.gguf"
            />
            <button
              type="button"
              onClick={async () => {
                const native = await pickGgufFile();
                if (native) {
                  try {
                    const result = await api.registerModel(native);
                    handleChange('model_path', result.model.path);
                  } catch {
                    handleChange('model_path', native);
                  }
                } else {
                  setBrowserOpen(true);
                }
              }}
            >
              Browse
            </button>
          </div>
          {browserOpen && (
            <DirectoryBrowser
              title="Choose a GGUF file"
              mode="gguf"
              onClose={() => setBrowserOpen(false)}
              onPick={async path => {
                setBrowserOpen(false);
                try {
                  const result = await api.registerModel(path);
                  handleChange('model_path', result.model.path);
                } catch {
                  handleChange('model_path', path);
                }
              }}
            />
          )}
        </div>
        <div className="config-row">
          <label>Backend</label>
          <select value={config.backend} onChange={e => handleChange('backend', e.target.value as ServingBackend)}>
            <option value="llama_server">llama-server (primary)</option>
            <option value="llama_cpp_inprocess">llama-cpp in-process (legacy)</option>
            <option value="vllm_http">vLLM HTTP (opt-in)</option>
          </select>
        </div>
        <div className="config-row">
          <label>Port</label>
          <input type="number" value={config.port} onChange={e => handleChange('port', parseInt(e.target.value, 10))} min={1} max={65535} />
        </div>
      </div>

      <div className="config-section">
        <h4>Context & Sampling</h4>
        <div className="config-row">
          <label>Context Window (n_ctx)</label>
          <input type="number" value={config.n_ctx} onChange={e => handleChange('n_ctx', parseInt(e.target.value))} min={128} max={1048576} />
        </div>
        <div className="config-row">
          <label>Temperature</label>
          <input type="number" value={config.temperature} onChange={e => handleChange('temperature', parseFloat(e.target.value))} step={0.01} min={0} max={2} />
        </div>
        <div className="config-row">
          <label>Top-p</label>
          <input type="number" value={config.top_p} onChange={e => handleChange('top_p', parseFloat(e.target.value))} step={0.01} min={0} max={1} />
        </div>
        <div className="config-row">
          <label>Top-k</label>
          <input type="number" value={config.top_k} onChange={e => handleChange('top_k', parseInt(e.target.value))} min={0} max={100000} />
        </div>
      </div>

      <div className="config-section">
        <h4>Penalties</h4>
        <div className="config-row">
          <label>Repeat Penalty</label>
          <input type="number" value={config.repeat_penalty} onChange={e => handleChange('repeat_penalty', parseFloat(e.target.value))} step={0.01} min={0} max={3} />
        </div>
        <div className="config-row">
          <label>Frequency Penalty</label>
          <input type="number" value={config.frequency_penalty} onChange={e => handleChange('frequency_penalty', parseFloat(e.target.value))} step={0.01} min={-2} max={2} />
        </div>
        <div className="config-row">
          <label>Presence Penalty</label>
          <input type="number" value={config.presence_penalty} onChange={e => handleChange('presence_penalty', parseFloat(e.target.value))} step={0.01} min={-2} max={2} />
        </div>
      </div>

      <div className="config-section">
        <h4>Mirostat</h4>
        <div className="config-row">
          <label>Mode</label>
          <select value={config.mirostat_mode} onChange={e => handleChange('mirostat_mode', parseInt(e.target.value))}>
            <option value={0}>Disabled</option>
            <option value={1}>Mirostat 1.0</option>
            <option value={2}>Mirostat 2.0</option>
          </select>
        </div>
        <div className="config-row">
          <label>Tau</label>
          <input type="number" value={config.mirostat_tau} onChange={e => handleChange('mirostat_tau', parseFloat(e.target.value))} step={0.01} />
        </div>
        <div className="config-row">
          <label>Eta</label>
          <input type="number" value={config.mirostat_eta} onChange={e => handleChange('mirostat_eta', parseFloat(e.target.value))} step={0.01} />
        </div>
      </div>

      <div className="config-section">
        <h4>RoPE</h4>
        <div className="config-row">
          <label>Freq Base</label>
          <input type="number" value={config.rope_freq_base} onChange={e => handleChange('rope_freq_base', parseFloat(e.target.value))} step={1000} />
        </div>
        <div className="config-row">
          <label>Freq Scale</label>
          <input type="number" value={config.rope_freq_scale} onChange={e => handleChange('rope_freq_scale', parseFloat(e.target.value))} step={0.01} />
        </div>
      </div>

      <div className="config-section">
        <h4>Performance</h4>
        <div className="config-row">
          <label>GPU Layers (n_gpu_layers)</label>
          <input type="number" value={config.n_gpu_layers} onChange={e => handleChange('n_gpu_layers', parseInt(e.target.value))} min={-1} max={100000} />
        </div>
        <div className="config-row">
          <label>Batch Size (n_batch)</label>
          <input type="number" value={config.n_batch} onChange={e => handleChange('n_batch', parseInt(e.target.value))} min={1} max={65536} />
        </div>
        <div className="config-row">
          <label>Threads</label>
          <input type="number" value={config.n_threads} onChange={e => handleChange('n_threads', parseInt(e.target.value))} min={1} max={1024} />
        </div>
      </div>

      <div className="config-section">
        <h4>Prompt Template</h4>
        <textarea value={config.prompt_template} onChange={e => handleChange('prompt_template', e.target.value)} rows={4} placeholder="Enter prompt template with {system}, {user}, {assistant} placeholders" />
      </div>

      <div className="config-section">
        <h4>System Prompt</h4>
        <textarea value={config.system_prompt} onChange={e => handleChange('system_prompt', e.target.value)} rows={4} placeholder="System prompt (user-controlled, no forced defaults)" />
      </div>

      <div className="config-section">
        <h4>LoRA Adapters</h4>
        <p className="section-hint">
          Attach adapters to this model below. Pick from your imported inventory (each button adds that adapter
          with Enabled ticked), set its Scale (0.1 – 1.0; 0.33 balances several adapters), then press
          <strong> Load Model</strong>. Adapters are served by llama-server alongside the base model.
        </p>
        {inventory.length > 0 ? (
          <div className="inventory-picks">
            <span className="inventory-picks-label">Add from adapter inventory:</span>
            {inventory.map(adapter => (
              <button
                key={String(adapter.id ?? adapter.path)}
                type="button"
                onClick={() => onConfigChange({
                  ...config,
                  lora_adapters: [
                    ...config.lora_adapters,
                    {
                      ...adapter,
                      enabled: true,
                      alpha: adapter.scale ?? adapter.alpha ?? 1,
                      scale: adapter.scale ?? adapter.alpha ?? 1,
                    },
                  ],
                })}
              >
                ＋ Add {adapter.name || adapter.path}
              </button>
            ))}
          </div>
        ) : (
          <p className="muted">
            No adapters in your inventory yet. Import one in the <strong>Adapters</strong> tab first.
          </p>
        )}
        {config.lora_adapters.map((adapter, index) => (
          <div key={index} className="lora-adapter">
            <input type="text" value={adapter.name || ''} onChange={e => handleLoRAChange(index, 'name', e.target.value)} placeholder="Adapter name" />
            <input type="text" value={adapter.path} onChange={e => handleLoRAChange(index, 'path', e.target.value)} placeholder="LoRA adapter path" />
            <select value={adapter.role || 'general'} onChange={e => handleLoRAChange(index, 'role', e.target.value)}>
              {ROLES.map(role => <option key={role} value={role}>{role}</option>)}
            </select>
            <input type="number" value={adapter.scale ?? adapter.alpha} onChange={e => {
              const scale = parseFloat(e.target.value);
              const newAdapters = [...config.lora_adapters];
              newAdapters[index] = { ...newAdapters[index], scale, alpha: scale };
              onConfigChange({ ...config, lora_adapters: newAdapters });
            }} step={0.1} placeholder="Scale" />
            <label>
              <input type="checkbox" checked={adapter.enabled} onChange={e => handleLoRAChange(index, 'enabled', e.target.checked)} /> Enabled
            </label>
            <button onClick={() => removeLoRA(index)}>Remove</button>
          </div>
        ))}
        <button onClick={addLoRA}>Add LoRA Adapter manually</button>
      </div>
    </div>
  );
}
