import { useState, useEffect } from 'react';
import { ModelList } from './components/ModelList';
import { ModelConfigEditor } from './components/ModelConfigEditor';
import { ChatInterface } from './components/ChatInterface';
import { FileBrowser } from './components/FileBrowser';
import { SettingsPanel } from './components/SettingsPanel';
import { ProfileManager } from './components/ProfileManager';
import { BenchPanel } from './components/BenchPanel';
import { SetupWizard } from './components/SetupWizard';
import { api } from './api/client';
import type { ModelRecord, EditorState, InferenceParameters, LoRAAdapter } from './types';

const DEFAULT_CONFIG: EditorState = {
  n_ctx: 4096,
  temperature: 0.7,
  top_p: 0.95,
  top_k: 40,
  repeat_penalty: 1.1,
  frequency_penalty: 0.0,
  presence_penalty: 0.0,
  mirostat_mode: 0,
  mirostat_tau: 5.0,
  mirostat_eta: 0.1,
  rope_freq_base: 10000.0,
  rope_freq_scale: 1.0,
  n_gpu_layers: -1,
  n_batch: 512,
  n_threads: 4,
  prompt_template: '',
  system_prompt: '',
  lora_adapters: [],
  model_path: '',
  backend: 'llama_server',
  port: 18081,
};

function editorToParams(editor: EditorState): InferenceParameters {
  return {
    n_ctx: editor.n_ctx,
    temperature: editor.temperature,
    top_p: editor.top_p,
    top_k: editor.top_k,
    repeat_penalty: editor.repeat_penalty,
    frequency_penalty: editor.frequency_penalty,
    presence_penalty: editor.presence_penalty,
    mirostat: editor.mirostat_mode,
    mirostat_tau: editor.mirostat_tau,
    mirostat_eta: editor.mirostat_eta,
    rope_scaling: editor.rope_freq_scale,
    rope_freq_base: editor.rope_freq_base,
    n_gpu_layers: editor.n_gpu_layers,
    n_batch: editor.n_batch,
    threads: editor.n_threads,
  };
}

function paramsToEditor(params: InferenceParameters, template: string, system: string, loras: LoRAAdapter[], modelPath = ''): EditorState {
  return {
    n_ctx: params.n_ctx,
    temperature: params.temperature,
    top_p: params.top_p,
    top_k: params.top_k,
    repeat_penalty: params.repeat_penalty,
    frequency_penalty: params.frequency_penalty,
    presence_penalty: params.presence_penalty,
    mirostat_mode: params.mirostat,
    mirostat_tau: params.mirostat_tau,
    mirostat_eta: params.mirostat_eta,
    rope_freq_base: params.rope_freq_base,
    rope_freq_scale: params.rope_scaling,
    n_gpu_layers: params.n_gpu_layers,
    n_batch: params.n_batch,
    n_threads: params.threads,
    prompt_template: template,
    system_prompt: system,
    lora_adapters: loras,
    model_path: modelPath,
    backend: 'llama_server',
    port: 18081,
  };
}

function enabledAdapters(config: EditorState) {
  // slot must be the position in the list actually handed to /api/inference/load,
  // which is the enabled adapters in declaration order.
  return config.lora_adapters
    .filter(adapter => adapter.enabled)
    .map((adapter, index) => ({
      id: adapter.id ?? index,
      slot: index,
      scale: adapter.scale ?? adapter.alpha,
    }));
}

export default function App() {
  const [models, setModels] = useState<ModelRecord[]>([]);
  const [selectedModel, setSelectedModel] = useState<ModelRecord | null>(null);
  const [config, setConfig] = useState<EditorState>(DEFAULT_CONFIG);
  const [showSettings, setShowSettings] = useState(false);
  const [activeTab, setActiveTab] = useState<'chat' | 'files' | 'profiles' | 'bench'>('chat');
  const [inferenceStatus, setInferenceStatus] = useState<any>({ backend_available: false, loaded: false, adapters: [] });
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [showSetup, setShowSetup] = useState(false);

  useEffect(() => {
    fetchModels();
    fetchInferenceStatus();
    checkSetup();
  }, []);

  const checkSetup = async () => {
    try {
      const settings = await api.settings();
      setShowSetup(!settings.setup_complete);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to check setup status');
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

  const fetchInferenceStatus = async () => {
    try {
      const data = await api.inferenceStatus();
      setInferenceStatus(data);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to fetch inference status');
    }
  };

  const handleModelSelect = (model: ModelRecord) => {
    setSelectedModel(model);
    setConfig(prev => ({ ...prev, model_path: model.path }));
  };

  const handleLoadModel = async () => {
    const modelPath = config.model_path.trim() || selectedModel?.path;
    if (!modelPath) return;
    setLoading(true);
    setError(null);
    try {
      const params = editorToParams(config);
      const loras = config.lora_adapters.filter(a => a.enabled).map((a, index) => ({
        path: a.path,
        alpha: a.scale ?? a.alpha,
        scale: a.scale ?? a.alpha,
        enabled: a.enabled,
        id: a.id ?? index,
        slot: index,
        name: a.name,
        role: a.role || 'general',
      }));
      const result = await api.loadModel(modelPath, params, loras, config.backend, config.port);
      setInferenceStatus(result);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Load model failed');
    } finally {
      setLoading(false);
    }
  };

  const handleUnloadModel = async () => {
    setLoading(true);
    setError(null);
    try {
      await api.unloadModel();
      setInferenceStatus({ backend_available: false, loaded: false, adapters: [] });
      await fetchInferenceStatus();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Unload failed');
    } finally {
      setLoading(false);
    }
  };

  const handleLoadProfile = (profile: any) => {
    setSelectedModel(models.find(m => m.path === profile.model_path) || null);
    setConfig(paramsToEditor(profile.parameters, profile.prompt_template || '', profile.system_prompt || '', profile.loras || [], profile.model_path || ''));
  };

  const inferenceStatusClass = inferenceStatus.backend_available ? 'available' : 'unavailable';
  const inferenceStatusText = inferenceStatus.backend_available ? '🟢 Inference Ready' : '🔴 Inference Unavailable';
  const requestAdapters = enabledAdapters(config);
  const writerAdapters = requestAdapters.filter((_, index) => (config.lora_adapters.filter(a => a.enabled)[index]?.role || 'general') === 'writer');
  const reviewerAdapters = requestAdapters.filter((_, index) => (config.lora_adapters.filter(a => a.enabled)[index]?.role || 'general') === 'reviewer');

  return (
    <div className="app">
      <header className="app-header">
        <h1>Model Freedom</h1>
        <div className="header-controls">
          <span className={"inference-status " + inferenceStatusClass}>
            {inferenceStatusText}
          </span>
          {inferenceStatus.loaded && (
            <span className="model-loaded">📦 {inferenceStatus.model_path?.split('/').pop()}</span>
          )}
          <button onClick={() => setShowSettings(true)}>⚙ Settings</button>
        </div>
      </header>

      <main className="app-main">
        <aside className="sidebar">
          <ModelList models={models} onSelect={handleModelSelect} onChanged={fetchModels} selectedPath={selectedModel?.path} />
        </aside>

        <div className="content">
          <ModelConfigEditor
            model={selectedModel}
            config={config}
            onConfigChange={setConfig}
          />

          <div className="model-actions">
            {inferenceStatus.loaded ? (
              <button onClick={handleUnloadModel} className="danger">Unload Model</button>
            ) : (
              <button onClick={handleLoadModel} disabled={!(config.model_path.trim() || selectedModel) || loading} className="primary">
                {loading ? 'Loading...' : 'Load Model'}
              </button>
            )}
          </div>

          <div className="tab-bar">
            <button className={activeTab === 'chat' ? 'active' : ''} onClick={() => setActiveTab('chat')}>Chat</button>
            <button className={activeTab === 'files' ? 'active' : ''} onClick={() => setActiveTab('files')}>Files</button>
            <button className={activeTab === 'profiles' ? 'active' : ''} onClick={() => setActiveTab('profiles')}>Profiles</button>
            <button className={activeTab === 'bench' ? 'active' : ''} onClick={() => setActiveTab('bench')}>Bench</button>
          </div>

          <div className="tab-content">
            {activeTab === 'chat' && (
              <ChatInterface
                modelPath={inferenceStatus.model_path}
                parameters={editorToParams(config)}
                systemPrompt={config.system_prompt}
                loaded={inferenceStatus.loaded}
                adapters={requestAdapters}
              />
            )}
            {activeTab === 'files' && (
              <FileBrowser />
            )}
            {activeTab === 'profiles' && (
              <ProfileManager
                onLoadProfile={handleLoadProfile}
                onApplied={setInferenceStatus}
                currentConfig={config}
              />
            )}
            {activeTab === 'bench' && (
              <BenchPanel
                loaded={inferenceStatus.loaded}
                writerAdapters={writerAdapters.length ? writerAdapters : requestAdapters.slice(0, 1)}
                reviewerAdapters={reviewerAdapters.length ? reviewerAdapters : requestAdapters.slice(1, 2)}
              />
            )}
          </div>
        </div>
      </main>

      {showSetup && (
        <SetupWizard
          onComplete={modelPath => {
            setShowSetup(false);
            if (modelPath) {
              setConfig(prev => ({ ...prev, model_path: modelPath }));
            }
            void fetchModels();
          }}
        />
      )}
      {showSettings && (
        <SettingsPanel onClose={() => { setShowSettings(false); void fetchModels(); }} />
      )}
      {error && <div className="error-banner">{error}</div>}
    </div>
  );
}
