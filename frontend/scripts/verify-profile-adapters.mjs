/**
 * Behavioral verification for profile editor and LoRA adapter consistency.
 * Uses the existing esbuild + hook-runtime pattern; no backend, model files,
 * DOM, network calls, or mounted UI are required.
 * Run: node scripts/verify-profile-adapters.mjs
 */
import assert from 'node:assert/strict';
import { build } from 'esbuild';

const hookRuntime = {
  states: [],
  refs: [],
  index: 0,
  effects: [],
  effectStates: [],
  useState(initial) {
    const i = this.index++;
    if (!(i in this.states)) this.states[i] = typeof initial === 'function' ? initial() : initial;
    return [this.states[i], value => {
      this.states[i] = typeof value === 'function' ? value(this.states[i]) : value;
    }];
  },
  useRef(initial) {
    const i = this.index++;
    if (!(i in this.refs)) this.refs[i] = { current: initial };
    return this.refs[i];
  },
  useMemo(fn) {
    this.index++;
    return fn();
  },
  useCallback(fn) {
    this.index++;
    return fn;
  },
  useEffect(fn, deps) {
    const i = this.index++;
    const prev = this.effectStates[i];
    const changed = !prev || !deps || !prev.deps || deps.length !== prev.deps.length ||
      deps.some((value, j) => !Object.is(value, prev.deps[j]));
    if (!changed) return;
    const state = prev || (this.effectStates[i] = { deps: undefined, cleanup: null });
    this.effects.push(() => {
      if (typeof state.cleanup === 'function') state.cleanup();
      const cleanup = fn();
      state.cleanup = typeof cleanup === 'function' ? cleanup : null;
      state.deps = deps ? [...deps] : undefined;
    });
  },
  reset() {
    this.states = [];
    this.refs = [];
    this.index = 0;
    this.effects = [];
    this.effectStates = [];
  },
};
globalThis.__hookRuntime = hookRuntime;
globalThis.__jsxNodes = [];
globalThis.__api = {};
globalThis.__chat = {};

const stubDeps = `
  const C = () => null;
  export default C;
  export const ModelList = C, ModelConfigEditor = C, ChatInterface = C, FileBrowser = C,
    SettingsPanel = C, ProfileManager = C, BenchPanel = C, ModelHub = C, ModelPicker = C,
    StatusBanner = C, RuntimeHealth = C, AdapterManager = C, RefusalChip = C, SkillsPanel = C;
  export const api = globalThis.__api;
  export const useChat = () => globalThis.__chat;
  export const useDismiss = () => () => {};
  export const pickDirectory = async () => null;
  export const pickFiles = async () => [];
  export const isKnownInt = Number.isInteger;
`;

const bundled = await build({
  stdin: {
    contents: `
      export { default as App, resolveSkillIds, requestAdaptersFromConfig, applyAddAdapterToModel, enabledAdapterPaths } from './src/App.tsx';
      export { ChatInterface, parseScaleDraft } from './src/components/ChatInterface.tsx';
      export { profilePayloadFromForm } from './src/components/ProfileManager.tsx';
    `,
    resolveDir: process.cwd(),
    loader: 'js',
  },
  bundle: true,
  format: 'esm',
  platform: 'node',
  write: false,
  logLevel: 'silent',
  plugins: [{
    name: 'profile-adapter-stubs',
    setup(plugin) {
      plugin.onResolve({ filter: /^react$/ }, () => ({ path: 'react', namespace: 'stub' }));
      plugin.onResolve({ filter: /^react\/jsx-runtime$/ }, () => ({ path: 'jsx-runtime', namespace: 'stub' }));
      plugin.onLoad({ filter: /^react$/, namespace: 'stub' }, () => ({
        contents: `
          export const useState = (...a) => globalThis.__hookRuntime.useState(...a);
          export const useRef = (...a) => globalThis.__hookRuntime.useRef(...a);
          export const useMemo = (...a) => globalThis.__hookRuntime.useMemo(...a);
          export const useCallback = (...a) => globalThis.__hookRuntime.useCallback(...a);
          export const useEffect = (...a) => globalThis.__hookRuntime.useEffect(...a);
        `,
        loader: 'js',
      }));
      plugin.onLoad({ filter: /^jsx-runtime$/, namespace: 'stub' }, () => ({
        contents: `
          export const Fragment = Symbol('Fragment');
          export function jsx(type, props) {
            const node = { type, props };
            globalThis.__jsxNodes.push(node);
            return node;
          }
          export const jsxs = jsx;
        `,
        loader: 'js',
      }));
      plugin.onResolve(
        { filter: /^(\.\.?\/.*(api\/client|desktopBridge|lib\/advisory|hooks\/useChat|hooks\/useDismiss)|react-markdown)$/ },
        () => ({ path: 'dep-stub', namespace: 'stub' }),
      );
      plugin.onResolve({ filter: /^\.\/components\// }, args => {
        const real = args.path.endsWith('ChatInterface') || args.path.endsWith('ProfileManager');
        return real ? undefined : { path: 'component-stub', namespace: 'stub' };
      });
      plugin.onLoad({ filter: /^(dep-stub|component-stub)$/, namespace: 'stub' }, () => ({
        contents: stubDeps,
        loader: 'js',
      }));
    },
  }],
});

const {
  App,
  ChatInterface,
  parseScaleDraft,
  profilePayloadFromForm,
  requestAdaptersFromConfig,
  resolveSkillIds,
  applyAddAdapterToModel,
  enabledAdapterPaths,
} = await import(`data:text/javascript;base64,${Buffer.from(bundled.outputFiles[0].text).toString('base64')}`);

const flush = () => new Promise(resolve => setImmediate(resolve));
let passed = 0;
async function check(name, fn) {
  await fn();
  passed += 1;
  console.log(`PASS ${name}`);
}

function render(Component, props = {}) {
  hookRuntime.index = 0;
  hookRuntime.effects = [];
  globalThis.__jsxNodes = [];
  const root = Component(props);
  return { root, nodes: [...globalThis.__jsxNodes] };
}

function findNode(nodes, predicate) {
  return nodes.find(predicate);
}

function collectProps(nodes, predicate) {
  return nodes.filter(predicate).map(node => node.props);
}

const configWithTemplates = {
  n_ctx: 4096, temperature: 0.7, top_p: 0.95, top_k: 40, repeat_penalty: 1.1,
  frequency_penalty: 0, presence_penalty: 0, mirostat_mode: 0, mirostat_tau: 5,
  mirostat_eta: 0.1, rope_freq_base: 10000, rope_freq_scale: 1, n_gpu_layers: -1,
  n_batch: 512, n_threads: 4, prompt_template: '### Custom\n{system}\n{user}\n',
  system_prompt: 'custom system', model_path: '/models/base.gguf', backend: 'llama_server', port: 18081,
  lora_adapters: [
    { path: '/loras/a.gguf', name: 'A', alpha: 0.8, enabled: true },
    { path: '/loras/b.gguf', name: 'B', alpha: 0.5, enabled: false, scale: 0 },
  ],
};

const form = {
  name: '  Reviewer  ', icon: '', description: '', model: '/models/base.gguf',
  systemPrompt: 'Be concise', temperature: 0, topP: 0.9, nCtx: 8192, skills: ['review'],
};

await check('profile create and edit preserve custom prompt template', () => {
  const created = profilePayloadFromForm(form, undefined, configWithTemplates);
  assert.equal(created.prompt_template, configWithTemplates.prompt_template);
  assert.equal(created.name, 'Reviewer');
  assert.equal(created.parameters.temperature, 0);
  assert.equal(created.skills.length, 1);

  const base = { prompt_template: '### Saved template\n{user}\n', parameters: { n_ctx: 2048 }, loras: [], skills: ['review'] };
  const edited = profilePayloadFromForm(form, base, configWithTemplates);
  assert.equal(edited.prompt_template, base.prompt_template);
});

await check('skill IDs distinguish pending vs loaded-empty catalogs', () => {
  assert.deepEqual(resolveSkillIds(['review', 'concise'], [], false), ['review', 'concise']);
  assert.deepEqual(resolveSkillIds(['review', 'concise'], [], true), []);
  assert.deepEqual(resolveSkillIds(['review', 'concise'], [{ id: 'concise' }], true), ['concise']);
  assert.deepEqual(resolveSkillIds([], [{ id: 'concise' }], true), []);
});

await check('scale validation allows fractional values and zero, rejects bad input', () => {
  assert.equal(parseScaleDraft('0.33', 1), 0.33);
  assert.equal(parseScaleDraft('0.', 1), 0);
  assert.equal(parseScaleDraft('0', 0.8), 0);
  assert.equal(parseScaleDraft('2', 0.8), 2);
  assert.equal(parseScaleDraft('3', 0.8), 0.8);
  assert.equal(parseScaleDraft('-0.1', 0.8), 0.8);
  assert.equal(parseScaleDraft('abc', 0.8), 0.8);
  assert.equal(parseScaleDraft('', 0.8), 0.8);
});

const apiCalls = [];
const chatCalls = [];
let resolveSkillsCatalog;
let skillsCatalogPromise = new Promise(resolve => { resolveSkillsCatalog = resolve; });

Object.assign(globalThis.__chat, {
  chats: [],
  currentChat: null,
  fetchChats: async () => {},
  createChat: async (title, projectId, skillIds) => {
    chatCalls.push({ kind: 'createChat', title, projectId, skillIds });
    globalThis.__chat.currentChat = { id: 99, title, project_id: projectId, skills: skillIds };
    return globalThis.__chat.currentChat;
  },
  attachPaths: async (paths, chatId) => chatCalls.push({ kind: 'attachPaths', paths, chatId }),
  openChat: async () => null,
  patchChat: async () => {},
  streaming: false,
  streamingChatId: null,
  activity: [],
  runStatus: null,
  pendingAttachments: [],
  sendMessage: async () => {},
  rerunMessage: async () => {},
  stopStreaming: () => {},
  exportChat: () => {},
  importChat: async () => {},
  removeAttachment: () => {},
  error: null,
});

Object.assign(globalThis.__api, {
  models: async () => [],
  inferenceStatus: async () => ({ backend_available: false, loaded: false, adapters: [] }),
  settings: async () => ({}),
  health: async () => ({}),
  adapters: { list: async () => [
    { path: '/loras/a.gguf', name: 'A', alpha: 0.8, scale: 0.8, enabled: true },
    { path: '/loras/b.gguf', name: 'B', alpha: 0.5, scale: 0.5, enabled: true },
  ] },
  projects: { list: async () => [{ id: 7, name: 'Work', path: '/work' }], create: async () => ({}), remove: async () => {} },
  skills: { list: () => skillsCatalogPromise },
  loadModel: async (...args) => apiCalls.push({ kind: 'loadModel', args }),
  unloadModel: async () => {},
  updateSettings: async () => ({}),
  servingProfiles: { list: async () => [], create: async () => ({}), apply: async () => ({}), remove: async () => {} },
});

hookRuntime.reset();
let rendered = render(App);
for (const effect of hookRuntime.effects) effect();
await flush();

const propsOf = name => findNode(rendered.nodes, node => node.type?.name === name)?.props;
const profileProps = () => propsOf('ProfileManager');
const chatProps = () => propsOf('ChatInterface');
const showTab = label => {
  const button = label === 'Chat'
    ? findNode(rendered.nodes, node => /back-chip/.test(node.props?.className || ''))
    : findNode(rendered.nodes, node =>
        /nav-item/.test(node.props?.className || '') &&
        Array.isArray(node.props?.children) &&
        node.props.children.includes(label),
      );
  assert.ok(button, `nav button ${label} exists`);
  button.props.onClick();
  rendered = render(App);
};

const profile = {
  id: 3, name: 'Reviewer', model_path: '/models/base.gguf',
  system_prompt: 'Be concise', prompt_template: '### Saved\n{user}\n',
  skills: ['review', 'concise'], parameters: { ...configWithTemplates }, loras: [],
};

await check('delayed skills catalog does not drop profile skills or prompt template', async () => {
  showTab('Profiles');
  profileProps().onLoadProfile(profile);
  rendered = render(App);
  assert.equal(profileProps().currentConfig.prompt_template, profile.prompt_template);
  showTab('Chat');
  assert.deepEqual(chatProps().selectedSkills, ['review', 'concise']);
  resolveSkillsCatalog([{ id: 'review' }, { id: 'concise' }]);
  await flush();
  rendered = render(App);
  assert.deepEqual(chatProps().selectedSkills, ['review', 'concise']);
});

await check('profile chat keeps project attachment while ordinary new chat resets skills', async () => {
  const projectRow = findNode(rendered.nodes, node => node.props?.className === 'project-name' && node.props?.onClick);
  assert.ok(projectRow, 'project row action exists');
  projectRow.props.onClick();
  rendered = render(App);
  showTab('Profiles');
  profileProps().onNewChatWithProfile(profile);
  await flush();
  rendered = render(App);
  assert.deepEqual(chatCalls.find(call => call.kind === 'createChat').skillIds, ['review', 'concise']);
  assert.deepEqual(chatCalls.find(call => call.kind === 'attachPaths').paths, ['/work']);

  const newChatButton = findNode(rendered.nodes, node => /new-chat-btn/.test(node.props?.className || ''));
  assert.ok(newChatButton, 'ordinary new chat button exists');
  newChatButton.props.onClick();
  await flush();
  rendered = render(App);
  assert.deepEqual(chatCalls.filter(call => call.kind === 'createChat').at(-1).skillIds, []);
  assert.deepEqual(chatProps().selectedSkills, []);
});


await check('add-to-model re-enables disabled adapters without reordering or rescaling', () => {
  const disabled = {
    path: '/loras/b.gguf', name: 'B', alpha: 0.33, scale: 0.33, enabled: false,
  };
  const base = {
    ...configWithTemplates,
    lora_adapters: [
      { path: '/loras/a.gguf', name: 'A', alpha: 0.8, scale: 0.8, enabled: true },
      disabled,
    ],
  };
  const fromInventory = { path: '/loras/b.gguf', name: 'B', alpha: 1, scale: 1, enabled: true };
  const next = applyAddAdapterToModel(base, fromInventory);
  assert.equal(next.lora_adapters.length, 2);
  assert.equal(next.lora_adapters[1].path, '/loras/b.gguf');
  assert.equal(next.lora_adapters[1].enabled, true);
  assert.equal(next.lora_adapters[1].scale, 0.33);
  assert.deepEqual(enabledAdapterPaths(next.lora_adapters), ['/loras/a.gguf', '/loras/b.gguf']);
});


await check('enabled attached paths exclude disabled configured adapters', () => {
  assert.deepEqual(enabledAdapterPaths(configWithTemplates.lora_adapters), ['/loras/a.gguf']);
});

await check('catalog resolves before pending chat creation without restoring stale skills', async () => {
  hookRuntime.reset();
  Object.assign(globalThis.__chat, { currentChat: null, chats: [] });
  let resolveCatalog, finishCreate;
  const catalog = new Promise(resolve => { resolveCatalog = resolve; });
  globalThis.__api.skills = { list: () => catalog };
  const originalCreate = globalThis.__chat.createChat;
  const createArgs = [];
  globalThis.__chat.createChat = (...args) => {
    createArgs.push(args);
    return new Promise(resolve => {
      finishCreate = created => {
        globalThis.__chat.currentChat = created;
        resolve(created);
      };
    });
  };
  rendered = render(App);
  for (const effect of hookRuntime.effects) effect();
  showTab('Profiles');
  profileProps().onNewChatWithProfile(profile);
  rendered = render(App);
  assert.deepEqual(chatProps().selectedSkills, ['review', 'concise']);
  assert.equal(createArgs.length, 0);
  resolveCatalog([{ id: 'review' }]);
  await flush();
  rendered = render(App);
  for (const effect of hookRuntime.effects) effect();
  assert.equal(createArgs.length, 1);
  assert.deepEqual(createArgs[0][2], ['review']);
  finishCreate({ id: 100, project_id: null, skills: profile.skills });
  await flush();
  rendered = render(App);
  for (const effect of hookRuntime.effects) effect();
  globalThis.__chat.createChat = originalCreate;
  rendered = render(App);
  assert.deepEqual(chatProps().selectedSkills, ['review']);
});

await check('resolved empty skills catalog clears unknown profile skills once loaded', async () => {
  hookRuntime.reset();
  Object.assign(globalThis.__chat, { currentChat: null, chats: [] });
  let resolveEmpty;
  const emptyCatalog = new Promise(resolve => { resolveEmpty = resolve; });
  globalThis.__api.skills = { list: () => emptyCatalog };
  rendered = render(App);
  for (const effect of hookRuntime.effects) effect();
  await flush();
  rendered = render(App);
  for (const effect of hookRuntime.effects) effect();
  showTab('Profiles');
  profileProps().onLoadProfile(profile);
  rendered = render(App);
  showTab('Chat');
  assert.deepEqual(chatProps().selectedSkills, ['review', 'concise']);
  resolveEmpty([]);
  await flush();
  rendered = render(App);
  for (const effect of hookRuntime.effects) effect();
  rendered = render(App);
  assert.deepEqual(chatProps().selectedSkills, []);
});

await check('disabled adapters stay distinct and re-enabling does not duplicate or auto-load', () => {
  const inventoryNode = rendered.nodes.find(node => node.props?.inventoryAdapters?.length === 2);
  assert.ok(inventoryNode, 'inventory adapters loaded');
  const [adapter] = inventoryNode.props.inventoryAdapters;
  const effective = () => requestAdaptersFromConfig({ lora_adapters: chatProps().attachedAdapters });

  chatProps().onToggleAdapter(adapter);
  rendered = render(App);
  let attached = chatProps().attachedAdapters;
  assert.equal(attached.filter(item => item.path === adapter.path).length, 1);
  assert.equal(attached.find(item => item.path === adapter.path).enabled, true);
  assert.equal(effective().length, 1);

  chatProps().onSetAdapterScale(adapter.path, 0.33);
  rendered = render(App);
  assert.equal(effective()[0].scale, 0.33);

  chatProps().onToggleAdapter(adapter);
  rendered = render(App);
  attached = chatProps().attachedAdapters;
  assert.equal(attached.filter(item => item.path === adapter.path).length, 1);
  assert.equal(attached.find(item => item.path === adapter.path).enabled, false);
  assert.equal(effective().length, 0);

  chatProps().onToggleAdapter(adapter);
  rendered = render(App);
  attached = chatProps().attachedAdapters;
  assert.equal(attached.filter(item => item.path === adapter.path).length, 1);
  const result = effective();
  assert.equal(result.length, 1);
  assert.equal(result[0].scale, 0.33);
  assert.equal(result[0].alpha, 0.33);
  assert.equal(result[0].slot, 0);
  assert.equal(apiCalls.filter(call => call.kind === 'loadModel').length, 0);
});

await check('decimal scale edits keep intermediate input and validate on commit', () => {
  hookRuntime.reset();
  const adapter = { path: '/loras/a.gguf', name: 'A', alpha: 0.8, scale: 0.8, enabled: true };
  const commits = [];
  const chatComponentProps = {
    chat: globalThis.__chat, parameters: configWithTemplates, systemPrompt: '', loaded: false,
    modelPicker: null, onOpenAdapters: () => {}, adapterCount: 1,
    inventoryAdapters: [adapter], attachedAdapters: [adapter],
    onToggleAdapter: () => {}, onSetAdapterScale: (path, value) => commits.push({ path, value }),
  };
  const renderChat = () => {
    const result = render(ChatInterface, chatComponentProps);
    const scaleInput = findNode(result.nodes, node => node.props?.className === 'adapter-scale');
    if (scaleInput) return scaleInput;
    const plusButton = findNode(result.nodes, node => /plus-btn/.test(node.props?.className || ''));
    assert.ok(plusButton, 'composer menu button exists');
    plusButton.props.onClick();
    return findNode(render(ChatInterface, chatComponentProps).nodes, node => node.props?.className === 'adapter-scale');
  };

  let input = renderChat();
  assert.equal(input.props.step, 'any');
  assert.equal(input.props.value, '0.8');
  for (const draft of ['', '0.', '0.3', '0.33']) {
    input.props.onChange({ target: { value: draft } });
    input = renderChat();
    assert.equal(input.props.value, draft);
  }
  assert.equal(commits.length, 0);
  input.props.onBlur();
  assert.deepEqual(commits, [{ path: adapter.path, value: 0.33 }]);

  input = renderChat();
  input.props.onChange({ target: { value: '0' } });
  input = renderChat();
  assert.equal(input.props.value, '0');
  input.props.onKeyDown({ key: 'Enter' });
  assert.equal(commits.at(-1).value, 0);

  input = renderChat();
  input.props.onChange({ target: { value: '5' } });
  input = renderChat();
  input.props.onBlur();
  assert.equal(commits.length, 2); // invalid input did not commit
  assert.equal(commits.at(-1).value, 0);
  assert.equal(apiCalls.filter(call => call.kind === 'loadModel').length, 0);
});

await check('catalog failure preserves profile skills and still creates the chat', async () => {
  hookRuntime.reset();
  Object.assign(globalThis.__chat, { currentChat: null, chats: [] });
  globalThis.__api.skills = { list: () => Promise.reject(new Error('catalog unavailable')) };
  const originalCreate = globalThis.__chat.createChat;
  const createArgs = [];
  globalThis.__chat.createChat = async (...args) => {
    createArgs.push(args);
    const created = { id: 101, title: args[0], project_id: args[1], skills: args[2] };
    globalThis.__chat.currentChat = created;
    return created;
  };
  rendered = render(App);
  for (const effect of hookRuntime.effects) effect();
  await flush();
  rendered = render(App);
  for (const effect of hookRuntime.effects) effect();
  rendered = render(App);
  assert.ok(rendered.nodes.some(node => node.props?.className === 'error-banner'), 'catalog error is shown');
  showTab('Profiles');
  profileProps().onNewChatWithProfile(profile);
  await flush();
  rendered = render(App);
  assert.deepEqual(createArgs.at(-1)[2], ['review', 'concise']);
  assert.deepEqual(chatProps().selectedSkills, ['review', 'concise']);
  globalThis.__chat.createChat = originalCreate;
});

console.log(`${passed} checks passed (headless hook-runtime verification; mounted UI not exercised)`);
