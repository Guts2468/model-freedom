import { useState, useEffect, useRef, type CSSProperties } from 'react';
import { ModelList } from './components/ModelList';
import { ModelConfigEditor } from './components/ModelConfigEditor';
import { ChatInterface, parseScaleDraft } from './components/ChatInterface';
import { FileBrowser } from './components/FileBrowser';
import { SettingsPanel } from './components/SettingsPanel';
import { ProfileManager } from './components/ProfileManager';
import { BenchPanel } from './components/BenchPanel';
import { ModelHub, type ModelHubHandle } from './components/ModelHub';
import { ModelPicker } from './components/ModelPicker';
import { RuntimeHealth } from './components/RuntimeHealth';
import { StatusBanner } from './components/StatusBanner';
import { AdapterManager } from './components/AdapterManager';
import { RefusalChip } from './components/RefusalChip';
import { SkillsPanel } from './components/SkillsPanel';
import { useChat } from './hooks/useChat';
import { api } from './api/client';
import { pickDirectory } from './desktopBridge';
import { isKnownInt } from './lib/advisory';
import type { InferenceStatus, ModelRecord, EditorState, InferenceParameters, LoRAAdapter, HealthStatus, Settings, RefusalResult, Project, SkillRecord, LayoutConfig, NavTab, Profile } from './types';

const DEFAULT_LAYOUT: LayoutConfig = {
  sidebarWidth: 260,
  recentsScale: 1,
  showProjects: true,
  showRecents: true,
  hiddenNav: [],
};

const LAYOUT_STORAGE_KEY = 'model-freedom.layout.v1';

const NAV_ITEMS: Array<{ id: NavTab; label: string; icon: string }> = [
  { id: 'hub', label: 'Model hub', icon: '◈' },
  { id: 'models', label: 'Models', icon: '▤' },
  { id: 'library', label: 'Library (files)', icon: '🗀' },
  { id: 'adapters', label: 'Adapters', icon: '⧉' },
  { id: 'bench', label: 'Bench', icon: '◎' },
  { id: 'profiles', label: 'Profiles', icon: '❏' },
  { id: 'skills', label: 'Skills & Hooks', icon: '⚡' },
];

function loadLayout(): LayoutConfig {
  try {
    const raw = localStorage.getItem(LAYOUT_STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as Partial<LayoutConfig>;
      return {
        sidebarWidth: Math.min(460, Math.max(200, Number(parsed.sidebarWidth) || DEFAULT_LAYOUT.sidebarWidth)),
        recentsScale: Math.min(1.2, Math.max(0.7, Number(parsed.recentsScale) || DEFAULT_LAYOUT.recentsScale)),
        showProjects: parsed.showProjects !== false,
        showRecents: parsed.showRecents !== false,
        hiddenNav: Array.isArray(parsed.hiddenNav) ? (parsed.hiddenNav as Tab[]) : [],
      };
    }
  } catch {
    /* ignore malformed layout */
  }
  return { ...DEFAULT_LAYOUT };
}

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

type Tab = 'chat' | 'hub' | 'models' | 'library' | 'adapters' | 'bench' | 'profiles' | 'skills';

const TAB_TITLES: Record<Tab, string> = {
  chat: 'Chat',
  hub: 'Model hub',
  models: 'Models',
  library: 'Library',
  adapters: 'Adapters',
  bench: 'Bench',
  profiles: 'Profiles',
  skills: 'Skills & Hooks',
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

/** Do not discard saved skill IDs while the skills catalog is still loading. */
export function resolveSkillIds(
  ids: string[],
  catalog: { id: string }[],
  skillsLoaded: boolean,
): string[] {
  if (!skillsLoaded) return [...ids];
  if (catalog.length === 0) return [];
  const known = new Set(catalog.map(skill => skill.id));
  return ids.filter(id => known.has(id));
}

/** Paths currently attached to the model config (enabled adapters only). */
export function enabledAdapterPaths(adapters: LoRAAdapter[]): string[] {
  return adapters.filter(adapter => adapter.enabled).map(adapter => adapter.path);
}

/** Add or re-enable a configured adapter without duplicating or reordering retained rows. */
export function applyAddAdapterToModel(prev: EditorState, adapter: LoRAAdapter): EditorState {
  const existing = prev.lora_adapters.find(item => item.path === adapter.path);
  if (existing) {
    if (existing.enabled) {
      return prev;
    }
    return {
      ...prev,
      lora_adapters: prev.lora_adapters.map(item =>
        item.path === adapter.path ? { ...item, enabled: true } : item,
      ),
    };
  }
  const scale = adapter.scale ?? adapter.alpha ?? 1;
  return {
    ...prev,
    lora_adapters: [
      ...prev.lora_adapters,
      { ...adapter, enabled: true, alpha: scale, scale },
    ],
  };
}

/** Effective LoRA payload sent to /api/inference/load, in enabled declaration order. */
export function requestAdaptersFromConfig(config: EditorState) {
  return config.lora_adapters
    .filter(adapter => adapter.enabled)
    .map((adapter, index) => ({
      path: adapter.path,
      alpha: adapter.scale ?? adapter.alpha,
      scale: adapter.scale ?? adapter.alpha,
      enabled: adapter.enabled,
      id: adapter.id ?? index,
      slot: index,
      name: adapter.name,
      role: adapter.role || 'general',
    }));
}

export default function App() {
  const [models, setModels] = useState<ModelRecord[]>([]);
  const [selectedModel, setSelectedModel] = useState<ModelRecord | null>(null);
  const [config, setConfig] = useState<EditorState>(DEFAULT_CONFIG);
  const [layout, setLayout] = useState<LayoutConfig>(() => loadLayout());
  const updateLayout = (patch: Partial<LayoutConfig>) => {
    setLayout(prev => {
      const next = { ...prev, ...patch };
      try { localStorage.setItem(LAYOUT_STORAGE_KEY, JSON.stringify(next)); } catch { /* ignore */ }
      return next;
    });
  };
  const [advisoryRefreshKey, setAdvisoryRefreshKey] = useState(0);
  const bumpAdvisory = () => setAdvisoryRefreshKey(key => key + 1);
  const hubRef = useRef<ModelHubHandle>(null);
  const settingsRevision = useRef(0);
  const [showSettings, setShowSettings] = useState(false);
  const [activeTab, setActiveTab] = useState<Tab>('chat');
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [pickerOpen, setPickerOpen] = useState(false);
  const [inferenceStatus, setInferenceStatus] = useState<InferenceStatus>({ backend_available: false, loaded: false, adapters: [] });
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [settings, setSettings] = useState<Settings | null>(null);
  const [refusalResult, setRefusalResult] = useState<RefusalResult | null>(null);
  const [inventoryAdapters, setInventoryAdapters] = useState<LoRAAdapter[]>([]);
  const [notice, setNotice] = useState<string | null>(null);
  const [projects, setProjects] = useState<Project[]>([]);
  const [selectedProjectId, setSelectedProjectId] = useState<number | null>(null);
  const [expandedProjects, setExpandedProjects] = useState<number[]>([]);
  const [showNewProject, setShowNewProject] = useState(false);
  const [newProjectName, setNewProjectName] = useState('');
  const [newProjectPath, setNewProjectPath] = useState('');
  const [libraryStartPath, setLibraryStartPath] = useState<string | null>(null);
  const [skills, setSkills] = useState<SkillRecord[]>([]);
  const [skillsLoaded, setSkillsLoaded] = useState(false);
  const [requestedSkills, setSelectedSkills] = useState<string[]>([]);
  // Chat creation and catalog loading can finish in either order.
  const selectedSkills = resolveSkillIds(requestedSkills, skills, skillsLoaded);
  const skillsCatalogPromiseRef = useRef<Promise<SkillRecord[] | null> | null>(null);
  const chat = useChat();

  const loadSkillsCatalog = () => {
    const request = Promise.resolve()
      .then(() => api.skills.list())
      .then(loaded => {
        setSkills(loaded);
        setSkillsLoaded(true);
        return loaded;
      })
      .catch(e => {
        setError(e instanceof Error ? e.message : 'Failed to load skills');
        return null;
      });
    skillsCatalogPromiseRef.current = request;
    return request;
  };

  useEffect(() => {
    fetchModels();
    fetchInferenceStatus();
    void refreshRuntime();
    api.adapters.list().then(setInventoryAdapters).catch(() => {});
    api.projects.list().then(setProjects).catch(() => {});
    void loadSkillsCatalog();
    void chat.fetchChats();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    setSelectedSkills(resolveSkillIds(chat.currentChat?.skills ?? [], skills, skillsLoaded));
    // Restore only when the conversation identity changes, not on each token.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [chat.currentChat?.id]);

  useEffect(() => {
    if (skillsLoaded && selectedSkills.length !== requestedSkills.length) {
      setSelectedSkills(current => resolveSkillIds(current, skills, true));
    }
  }, [skills, skillsLoaded, requestedSkills, selectedSkills.length]);

  const fetchSkills = async () => {
    try {
      const loaded = await api.skills.list();
      setSkills(loaded);
      setSkillsLoaded(true);
      skillsCatalogPromiseRef.current = Promise.resolve(loaded);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to load skills');
    }
  };

  const refreshRuntime = async (saved?: Settings) => {
    const revision = ++settingsRevision.current;
    bumpAdvisory();
    try {
      const next = saved ?? await api.settings();
      if (revision === settingsRevision.current) setSettings(next);
    } catch (e) {
      if (revision === settingsRevision.current) {
        setError(e instanceof Error ? e.message : 'Failed to load settings');
      }
    }
    if (revision !== settingsRevision.current) return;
    try {
      const nextHealth = await api.health();
      if (revision === settingsRevision.current) setHealth(nextHealth);
    } catch (e) {
      if (revision === settingsRevision.current) {
        setError(e instanceof Error ? e.message : 'Failed to load runtime status');
      }
    }
  };

  const inventoryRevision = useRef(0);
  const changedPaths = useRef(new Set<string>());
  const statusRevision = useRef(0);
  const refreshLibrary = async () => {
    const revision = ++inventoryRevision.current;
    const observed = changedPaths.current;
    changedPaths.current = new Set();
    try {
      const records = await api.models();
      if (revision === inventoryRevision.current) {
        setModels(records.map(record => changedPaths.current.has(record.path)
          ? { ...record, inventory_status: 'changed' } : record));
      }
    } catch (error) {
      for (const path of observed) changedPaths.current.add(path);
      throw error;
    }
  };

  const fetchModels = async () => {
    try {
      await refreshLibrary();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to fetch models');
    }
  };

  const acceptStatus = (next: InferenceStatus) => {
    statusRevision.current++;
    setInferenceStatus(next);
    if (next.model_file_changed) {
      // Reloading resets the provider signature, but cannot refresh discovery metadata.
      if (next.model_path) changedPaths.current.add(next.model_path);
      if (next.requested_model_path) changedPaths.current.add(next.requested_model_path);
      setModels(records => records.map(record =>
        (record.path === next.model_path || record.path === next.requested_model_path)
          && record.inventory_status !== 'changed' ? { ...record, inventory_status: 'changed' } : record));
    }
  };

  // One polling loop for the open picker and resident local server.
  const monitorServer = inferenceStatus.backend === 'llama_server' && !!inferenceStatus.model_path
    && !inferenceStatus.runtime_diagnostics?.codes?.includes('unexpected_exit');
  useEffect(() => {
    if (loading || (!pickerOpen && !monitorServer)) return;
    let active = true;
    let timer: number;
    async function refresh() {
      try {
        if (!document.hidden) {
          const revision = statusRevision.current;
          const next = await api.inferenceStatus();
          if (active && revision === statusRevision.current) acceptStatus(next);
        }
      } catch {
        // Keep the last known status through transient local API failures.
      } finally {
        if (active) timer = window.setTimeout(refresh, pickerOpen ? 3000 : 10000);
      }
    }
    if (pickerOpen) void refresh();
    else timer = window.setTimeout(refresh, 10000);
    return () => {
      active = false;
      window.clearTimeout(timer);
    };
  }, [loading, pickerOpen, monitorServer, inferenceStatus.model_path]);

  const fetchInferenceStatus = async () => {
    const revision = ++statusRevision.current;
    bumpAdvisory();
    try {
      const data = await api.inferenceStatus();
      if (revision === statusRevision.current) acceptStatus(data);
    } catch (e) {
      if (revision === statusRevision.current) setError(e instanceof Error ? e.message : 'Failed to fetch inference status');
    }
  };

  const handleModelSelect = (model: ModelRecord) => {
    setSelectedModel(model);
    setConfig(prev => ({ ...prev, model_path: model.path }));
  };

  const addAdapterToModel = (adapter: LoRAAdapter) => {
    setConfig(prev => applyAddAdapterToModel(prev, adapter));
    setNotice(`Added "${adapter.name}" to the model config. Open Models and press Load Model to serve it with this adapter.`);
  };

  const toggleAdapterInModel = (adapter: LoRAAdapter) => {
    setConfig(prev => {
      const existing = prev.lora_adapters.find(item => item.path === adapter.path);
      if (existing) {
        // Keep disabled adapters in place so re-enabling never removes or duplicates them.
        return {
          ...prev,
          lora_adapters: prev.lora_adapters.map(item =>
            item.path === adapter.path ? { ...item, enabled: !item.enabled } : item,
          ),
        };
      }
      const scale = adapter.scale ?? adapter.alpha ?? 1;
      return {
        ...prev,
        lora_adapters: [
          ...prev.lora_adapters,
          { ...adapter, enabled: true, alpha: scale, scale },
        ],
      };
    });
  };

  const setAdapterScaleInModel = (path: string, scale: number) => {
    setConfig(prev => ({
      ...prev,
      lora_adapters: prev.lora_adapters.map(adapter => {
        if (adapter.path !== path) return adapter;
        const value = parseScaleDraft(String(scale), adapter.scale ?? adapter.alpha);
        return { ...adapter, scale: value, alpha: value };
      }),
    }));
  };

  // Single source of truth for both Load Model and the advisory target path.
  const loadTargetPath = config.model_path.trim() || selectedModel?.path || null;

  const handleLoadModel = async () => {
    const modelPath = loadTargetPath;
    if (!modelPath) return;
    setLoading(true);
    setError(null);
    try {
      const params = editorToParams(config);
      const loras = requestAdaptersFromConfig(config);
      const result = await api.loadModel(modelPath, params, loras, config.backend, config.port);
      acceptStatus(result);
      bumpAdvisory();
    } catch (e) {
      const message = e instanceof Error ? e.message : 'Load model failed';
      await fetchInferenceStatus();
      setError(message);
    } finally {
      setLoading(false);
    }
  };

  const handleUnloadModel = async () => {
    setLoading(true);
    setError(null);
    try {
      await api.unloadModel();
      acceptStatus({ backend_available: false, loaded: false, adapters: [] });
      bumpAdvisory();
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
    if (Array.isArray(profile.skills)) {
      setSelectedSkills(resolveSkillIds(profile.skills, skills, skillsLoaded));
    }
  };

  const startChat = async (title: string, projectId: number | null, skillIds: string[] = []) => {
    setActiveTab('chat');
    const created = await chat.createChat(title, projectId, skillIds);
    if (!created) return;
    setSelectedSkills(skillIds);
    const project = projects.find(item => item.id === created.project_id);
    if (project) {
      setExpandedProjects(prev => prev.includes(project.id) ? prev : [...prev, project.id]);
      setSelectedProjectId(project.id);
      if (project.path) await chat.attachPaths([project.path], created.id);
    }
  };

  const handleNewChatWithProfile = (profile: Profile) => {
    handleLoadProfile(profile);
    setActiveTab('chat');
    const title = profile.icon ? `${profile.icon} ${profile.name}` : profile.name;
    const requested = profile.skills ?? [];
    const projectId = selectedProjectId;
    const createWithCatalog = (catalog: SkillRecord[] | null) => {
      const ids = catalog === null ? [...requested] : resolveSkillIds(requested, catalog, true);
      return startChat(title, projectId, ids);
    };
    if (skillsLoaded) {
      void createWithCatalog(skills);
      return;
    }
    const pending = skillsCatalogPromiseRef.current ?? loadSkillsCatalog();
    void pending.then(createWithCatalog);
  };

  const handleNewChat = () => void startChat('New chat', selectedProjectId);

  const createProject = async () => {
    const name = newProjectName.trim();
    if (!name) return;
    try {
      const project = await api.projects.create(name, '', newProjectPath.trim());
      setProjects(prev => [...prev, project]);
      setNewProjectName('');
      setNewProjectPath('');
      setShowNewProject(false);
      setExpandedProjects(prev => [...prev, project.id]);
      setSelectedProjectId(project.id);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Create project failed');
    }
  };

  const browseNewProjectFolder = async () => {
    const picked = await pickDirectory();
    if (picked) setNewProjectPath(picked);
  };

  const openProjectFolder = (project: Project) => {
    if (!project.path) return;
    setLibraryStartPath(project.path);
    setActiveTab('library');
  };

  const deleteProject = async (project: Project) => {
    if (!window.confirm(`Delete project "${project.name}"? Its chats will move back to Recents.`)) return;
    try {
      await api.projects.remove(project.id);
      setProjects(prev => prev.filter(item => item.id !== project.id));
      setExpandedProjects(prev => prev.filter(id => id !== project.id));
      if (selectedProjectId === project.id) setSelectedProjectId(null);
      await chat.fetchChats();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Delete project failed');
    }
  };

  const toggleProjectExpanded = (projectId: number) => {
    setExpandedProjects(prev => (prev.includes(projectId) ? prev.filter(id => id !== projectId) : [...prev, projectId]));
  };

  const openChatInProject = async (chatId: number, projectId: number | null) => {
    setActiveTab('chat');
    setSelectedProjectId(projectId);
    const opened = await chat.openChat(chatId);
    setSelectedSkills(opened?.skills ?? []);
  };

  const toggleSkill = (skillId: string) => {
    const next = selectedSkills.includes(skillId)
      ? selectedSkills.filter(id => id !== skillId)
      : [...selectedSkills, skillId];
    setSelectedSkills(next);
    if (chat.currentChat) {
      void chat.patchChat(chat.currentChat.id, { skills: next });
    }
  };

  const toggleFileTools = async () => {
    const revision = settingsRevision.current;
    const next = !settings?.file_tools_enabled;
    try {
      const saved = await api.updateSettings({ file_tools_enabled: next });
      // Preserve the confirmed switch if refresh fails. Never replay unrelated consent.
      if (revision === settingsRevision.current) {
        setSettings(current => current ? { ...current, file_tools_enabled: saved.file_tools_enabled } : saved);
      }
      await refreshRuntime();
    } catch (e) {
      if (revision === settingsRevision.current) {
        setError(e instanceof Error ? e.message : 'Failed to update access mode');
      }
    }
  };

  const backendAvailable = inferenceStatus.backends
    ? (!!inferenceStatus.backends[config.backend]
      || (inferenceStatus.loaded && inferenceStatus.backend === config.backend))
    : (inferenceStatus.loaded || inferenceStatus.backend_available);
  const exited = inferenceStatus.runtime_diagnostics?.codes?.includes('unexpected_exit');
  const loadFailed = inferenceStatus.runtime_diagnostics?.phase === 'failed';
  const unhealthy = !!inferenceStatus.model_path && !inferenceStatus.loaded && !exited;
  const inferenceStatusClass = backendAvailable && !unhealthy && !exited && !loadFailed ? 'available' : 'unavailable';
  const inferenceStatusText = loadFailed ? 'Load failed' : exited ? 'Server stopped' : unhealthy ? 'Server not ready' : backendAvailable ? 'Inference ready' : 'Inference unavailable';
  const loadedModelName = (inferenceStatus.model_path ? String(inferenceStatus.model_path).split('/').pop() : null) || selectedModel?.name || undefined;
  const requestAdapters = enabledAdapters(config);
  const writerAdapters = requestAdapters.filter((_, index) => (config.lora_adapters.filter(a => a.enabled)[index]?.role || 'general') === 'writer');
  const reviewerAdapters = requestAdapters.filter((_, index) => (config.lora_adapters.filter(a => a.enabled)[index]?.role || 'general') === 'reviewer');

  // Use the loaded runtime's actual n_ctx/n_gpu_layers when the selected model
  // is already loaded; otherwise use the effective values from the config editor.
  // Never invent defaults when either value is unknown.
  const residentPath = exited ? undefined : (inferenceStatus.requested_model_path === loadTargetPath
    ? inferenceStatus.requested_model_path : inferenceStatus.model_path);
  const matchesLoaded = !!residentPath && !inferenceStatus.model_file_changed && residentPath === loadTargetPath;
  const loadedParams = matchesLoaded ? inferenceStatus.parameters ?? null : null;
  const effectiveNCtx = isKnownInt(loadedParams?.n_ctx)
    ? loadedParams.n_ctx
    : (isKnownInt(config.n_ctx) ? config.n_ctx : null);
  const effectiveNGpuLayers = isKnownInt(loadedParams?.n_gpu_layers)
    ? loadedParams.n_gpu_layers
    : (isKnownInt(config.n_gpu_layers) ? config.n_gpu_layers : null);

  const modelPicker = (
    <ModelPicker
      models={models}
      selectedPath={loadTargetPath ?? undefined}
      settings={settings}
      loadedPath={residentPath}
      loadedFileChanged={inferenceStatus.model_file_changed}
      onOpenChange={setPickerOpen}
      refreshKey={advisoryRefreshKey}
      loading={loading}
      nCtx={effectiveNCtx}
      nGpuLayers={effectiveNGpuLayers}
      health={health}
      loadedAdapterCount={matchesLoaded ? (inferenceStatus.adapters?.length ?? 0) : 0}
      adapters={inventoryAdapters}
      attachedAdapters={config.lora_adapters}
      onSelect={handleModelSelect}
      onLoad={() => void handleLoadModel()}
      onRefresh={async () => {
        await fetchModels();
        await refreshRuntime();
      }}
      onOpenHub={repoId => {
        setActiveTab('hub');
        hubRef.current?.openRepo(repoId);
      }}
      onSettingsChanged={refreshRuntime}
      onToggleAdapter={toggleAdapterInModel}
      onSetAdapterScale={setAdapterScaleInModel}
    />
  );

  const navItems = NAV_ITEMS.filter(item => !layout.hiddenNav.includes(item.id));

  return (
    <div
      className={`studio ${sidebarOpen ? '' : 'sidebar-collapsed'}`}
      style={{ '--sidebar-width': `${layout.sidebarWidth}px`, '--recents-scale': layout.recentsScale } as CSSProperties}
    >
      <aside className="studio-sidebar">
        <div className="studio-brand">
          <span className="brand-mark">◉</span>
          <span className="brand-name">Model Freedom</span>
          <button className="collapse-btn" onClick={() => setSidebarOpen(v => !v)} title="Collapse sidebar">⏴</button>
        </div>
        <button className="new-chat-btn" onClick={handleNewChat}>＋ New chat</button>
        <nav className="studio-nav">
          {navItems.map(item => (
            <button
              key={item.id}
              className={`nav-item ${activeTab === item.id ? 'active' : ''}`}
              onClick={() => setActiveTab(item.id)}
            >
              <span className="nav-icon">{item.icon}</span>
              {item.label}
            </button>
          ))}
        </nav>
        {layout.showProjects && (
        <div className="sidebar-projects">
          <div className="sidebar-section-header">
            <span className="sidebar-section-label">Projects</span>
            <button
              type="button"
              className="mini-btn"
              onClick={() => setShowNewProject(v => !v)}
              title="New project"
            >＋</button>
          </div>
          {showNewProject && (
            <div className="new-project-form">
              <div className="new-project-row">
                <input
                  value={newProjectName}
                  onChange={e => setNewProjectName(e.target.value)}
                  onKeyDown={event => {
                    if (event.key === 'Enter') {
                      event.preventDefault();
                      void createProject();
                    }
                    if (event.key === 'Escape') setShowNewProject(false);
                  }}
                  placeholder="Project name"
                  autoFocus
                />
              </div>
              <div className="new-project-row">
                <input
                  value={newProjectPath}
                  onChange={e => setNewProjectPath(e.target.value)}
                  onKeyDown={event => {
                    if (event.key === 'Enter') {
                      event.preventDefault();
                      void createProject();
                    }
                    if (event.key === 'Escape') setShowNewProject(false);
                  }}
                  placeholder="Folder path (optional)"
                  title="Optional folder inside a scan root configured in Settings. New chats attach this folder."
                />
                <button type="button" className="mini-btn" onClick={() => void browseNewProjectFolder()} title="Pick a folder">…</button>
                <button type="button" className="primary mini-btn" onClick={() => void createProject()} disabled={!newProjectName.trim()}>Add</button>
              </div>
            </div>
          )}
          {projects.length === 0 && !showNewProject && (
            <div className="muted recents-empty">＋ creates a project folder that groups chats</div>
          )}
          {projects.map(project => {
            const projectChats = chat.chats.filter(item => item.project_id === project.id);
            const expanded = expandedProjects.includes(project.id);
            return (
              <div key={project.id} className="project-block">
                <div className={`project-row ${selectedProjectId === project.id ? 'active' : ''}`}>
                  <button
                    type="button"
                    className="project-name"
                    onClick={() => {
                      toggleProjectExpanded(project.id);
                      setSelectedProjectId(selectedProjectId === project.id ? null : project.id);
                    }}
                    title={project.path ? `Project folder: ${project.path}` : 'Select project and show its chats'}
                  >
                    <span className="project-caret">{expanded ? '▾' : '▸'}</span>
                    <span className="project-folder-icon">📁</span>
                    <span className="project-label">{project.name}</span>
                    <span className="project-count">{projectChats.length}</span>
                  </button>
                  {project.path && (
                    <button
                      type="button"
                      className="mini-btn"
                      title={`Open folder in Library: ${project.path}`}
                      onClick={() => openProjectFolder(project)}
                    >🗀</button>
                  )}
                  <button
                    type="button"
                    className="mini-btn"
                    title={`New chat in ${project.name}`}
                    onClick={() => void startChat('New chat', project.id)}
                  >＋</button>
                  <button
                    type="button"
                    className="mini-btn danger"
                    title="Delete project"
                    onClick={() => void deleteProject(project)}
                  >×</button>
                </div>
                {expanded && (
                  <div className="project-chats">
                    {project.path && (
                      <button
                        type="button"
                        className="project-folder-path"
                        title="Open this project folder in the file Library"
                        onClick={() => openProjectFolder(project)}
                      >
                        <span className="project-folder-icon">📁</span>
                        <span className="project-folder-path-text">{project.path}</span>
                      </button>
                    )}
                    {projectChats.length === 0 && (
                      <div className="muted recents-empty">No chats yet</div>
                    )}
                    {[...projectChats].reverse().map(item => (
                      <button
                        type="button"
                        key={item.id}
                        className={`recent-item nested ${chat.currentChat?.id === item.id && activeTab === 'chat' ? 'active' : ''}`}
                        onClick={() => void openChatInProject(item.id, project.id)}
                      >
                        <span className="recent-title">{item.title || 'Untitled'}</span>
                      </button>
                    ))}
                  </div>
                )}
              </div>
            );
          })}
        </div>
        )}
        {layout.showRecents && (
        <>
        <div className="sidebar-section-label">Recents</div>
        <div className="recents">
          {chat.chats.filter(item => !item.project_id).length === 0 && <div className="muted recents-empty">No unassigned conversations</div>}
          {[...chat.chats].filter(item => !item.project_id).reverse().map(item => (
            <button
              type="button"
              key={item.id}
              className={`recent-item ${chat.currentChat?.id === item.id && activeTab === 'chat' ? 'active' : ''}`}
              onClick={() => void openChatInProject(item.id, null)}
            >
              <span className="recent-title">{item.title || 'Untitled'}</span>
            </button>
          ))}
        </div>
        </>
        )}
        <div className="sidebar-footer">
          <button
            type="button"
            className={`sidebar-tools-toggle ${settings?.file_tools_enabled ? 'on' : ''}`}
            onClick={() => void toggleFileTools()}
            title="File tools let the model list, read, search and write files inside your scan roots; when enabled they are on automatically in every chat. Manage allowed roots in Settings."
          >
            <span className={`dot ${settings?.file_tools_enabled ? 'on' : ''}`} />
            File tools: {settings?.file_tools_enabled ? 'On' : 'Off'}
          </button>
          <div className="user-chip">
            <span className="avatar">H</span>
            <span>
              <span className="user-name">Local user</span>
              <span className="user-sub">Model Freedom</span>
            </span>
          </div>
          <button className="gear-btn" onClick={() => setShowSettings(true)} title="Settings" aria-label="Settings">⚙</button>
        </div>
      </aside>

      <main className="studio-main">
        <header className="studio-topbar">
          <div className="topbar-left">
            <button className="collapse-btn sidebar-toggle" onClick={() => setSidebarOpen(v => !v)} title="Toggle sidebar">☰</button>
            {activeTab !== 'chat' && (
              <button
                className="tool-chip back-chip"
                onClick={() => setActiveTab('chat')}
                title="Back to chat"
              >← Back to chat</button>
            )}
            <h2>{TAB_TITLES[activeTab]}</h2>
          </div>
          <div className="topbar-right">
            <span className={`status-pill ${inferenceStatusClass}`}>
              <span className="dot" /> {inferenceStatusText}
            </span>
            {inferenceStatus.loaded && (
              <span className="model-loaded">▣ {loadedModelName}{inferenceStatus.model_file_changed && ' (file changed on disk)'}</span>
            )}
            {(inferenceStatus.loaded || unhealthy) && (
              <button className="tool-chip danger" onClick={() => void handleUnloadModel()} disabled={loading}>Unload</button>
            )}
            <RefusalChip result={refusalResult} onOpenBench={() => setActiveTab('bench')} />
          </div>
        </header>

        <RuntimeHealth status={inferenceStatus} />
        <StatusBanner health={health} modelCount={models.length} />

        <div className="studio-content">
          {activeTab === 'chat' && (
            <ChatInterface
              chat={chat}
              parameters={editorToParams(config)}
              systemPrompt={config.system_prompt}
              loaded={inferenceStatus.loaded}
              adapters={requestAdapters}
              modelName={loadedModelName}
              modelPicker={modelPicker}
              onOpenAdapters={() => setActiveTab('adapters')}
              adapterCount={requestAdapters.length}
              skills={skills}
              selectedSkills={selectedSkills}
              onToggleSkill={toggleSkill}
              inventoryAdapters={inventoryAdapters}
              attachedAdapters={config.lora_adapters}
              onToggleAdapter={toggleAdapterInModel}
              onSetAdapterScale={setAdapterScaleInModel}
            />
          )}
          {/* ModelHub stays mounted so an in-flight download keeps polling and can auto-load */}
          <div className="panel-scroll" style={{ display: activeTab === 'hub' ? undefined : 'none' }}>
            <ModelHub
              ref={hubRef}
              settings={settings}
              llamaAvailable={!!health?.llama_server?.available}
              parameters={editorToParams(config)}
              onSettingsChanged={refreshRuntime}
              onLoadFailed={fetchInferenceStatus}
              onLoaded={async () => {
                await fetchInferenceStatus();
                await fetchModels();
              }}
              onOpenChat={() => setActiveTab(prev => (prev === 'hub' ? 'chat' : prev))}
              onSelectPath={path => {
                const match = models.find(model => model.path === path);
                if (match) {
                  handleModelSelect(match);
                } else {
                  setConfig(prev => ({ ...prev, model_path: path }));
                }
              }}
            />
          </div>
          {activeTab === 'models' && (
            <div className="panel-scroll advanced-panel">
              <ModelList models={models} onSelect={handleModelSelect} onChanged={refreshLibrary} selectedPath={selectedModel?.path} />
              <ModelConfigEditor
                model={selectedModel}
                config={config}
                onConfigChange={setConfig}
                inventory={inventoryAdapters}
              />
              <div className="model-actions">
                {inferenceStatus.loaded || unhealthy ? (
                  <button onClick={handleUnloadModel} className="danger">Unload Model</button>
                ) : (
                  <button onClick={handleLoadModel} disabled={!(config.model_path.trim() || selectedModel) || loading} className="primary">
                    {loading ? 'Loading...' : 'Load Model'}
                  </button>
                )}
              </div>
            </div>
          )}
          {activeTab === 'library' && (
            <div className="panel-scroll">
              <FileBrowser initialPath={libraryStartPath} onSettingsChanged={() => void refreshRuntime()} />
            </div>
          )}
          {activeTab === 'adapters' && (
            <div className="panel-scroll">
              <AdapterManager
                backend={config.backend}
                baseModel={selectedModel?.path || config.model_path}
                onInventoryChanged={setInventoryAdapters}
                onAddToModel={addAdapterToModel}
                attachedPaths={enabledAdapterPaths(config.lora_adapters)}
              />
            </div>
          )}
          {activeTab === 'bench' && (
            <div className="panel-scroll">
              <BenchPanel
                loaded={inferenceStatus.loaded}
                writerAdapters={writerAdapters.length ? writerAdapters : requestAdapters.slice(0, 1)}
                reviewerAdapters={reviewerAdapters.length ? reviewerAdapters : requestAdapters.slice(1, 2)}
                onRefusalResult={setRefusalResult}
              />
            </div>
          )}
          {activeTab === 'profiles' && (
            <div className="panel-scroll">
              <ProfileManager
                onLoadProfile={handleLoadProfile}
                onApplied={acceptStatus}
                onLoadFailed={fetchInferenceStatus}
                currentConfig={config}
                skills={skills}
                onNewChatWithProfile={handleNewChatWithProfile}
              />
            </div>
          )}
          {activeTab === 'skills' && (
            <div className="panel-scroll">
              <SkillsPanel
                skills={skills}
                onSkillsChanged={fetchSkills}
                selectedSkills={selectedSkills}
                onToggleSkill={toggleSkill}
              />
            </div>
          )}
        </div>
      </main>

      {showSettings && (
        <SettingsPanel
          layout={layout}
          onLayoutChange={updateLayout}
          onSettingsChanged={refreshRuntime}
          onClose={() => { setShowSettings(false); void fetchModels(); void refreshRuntime(); }}
        />
      )}
      {notice && (
        <div className="notice-banner">
          {notice}
          <button onClick={() => setNotice(null)}>×</button>
        </div>
      )}
      {error && <div className="error-banner">{error}<button onClick={() => setError(null)}>×</button></div>}
    </div>
  );
}
