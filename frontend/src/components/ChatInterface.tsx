import { useEffect, useRef, useState, type ReactNode } from 'react';
import ReactMarkdown from 'react-markdown';
import type { UseChatResult } from '../hooks/useChat';
import { useDismiss } from '../hooks/useDismiss';
import { pickDirectory, pickFiles } from '../desktopBridge';
import { api } from '../api/client';
import type { ChatAdapterSelection, CompiledContext, InferenceParameters, LoRAAdapter, SkillRecord, TaskState } from '../types';

const SCALE_HELP =
  "LoRA strength (scale): 0 turns the adapter off; 1 applies it at full trained strength; 0.33 blends roughly one third of the adapter into the base model. When stacking several adapters keep their sum near 1.0 so they don't drown out the base model.";

/** Validate a typed LoRA scale on commit; preserve the previous value on invalid input. */
export function parseScaleDraft(draft: string, fallback: number): number {
  const trimmed = draft.trim();
  if (trimmed === '') return fallback;
  const value = Number(trimmed);
  if (!Number.isFinite(value) || value < 0 || value > 2) return fallback;
  return value;
}

function formatLatency(ms: number): string {
  return ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(2)} s`;
}

function formatRate(rate: number): string {
  return `${Number.parseFloat(rate.toPrecision(4))} tok/s`;
}

function taskDraftFromState(state: TaskState) {
  return {
    goal: state.goal,
    constraints: state.constraints.join('\n'),
    definitionOfDone: state.definition_of_done.join('\n'),
    nextAction: state.next_action,
  };
}

interface ChatInterfaceProps {
  chat: UseChatResult;
  parameters: InferenceParameters;
  systemPrompt: string;
  loaded: boolean;
  adapters?: ChatAdapterSelection[];
  modelName?: string;
  modelPicker: ReactNode;
  onOpenAdapters: () => void;
  adapterCount: number;
  skills?: SkillRecord[];
  selectedSkills?: string[];
  onToggleSkill?: (skillId: string) => void;
  inventoryAdapters?: LoRAAdapter[];
  attachedAdapters?: LoRAAdapter[];
  onToggleAdapter?: (adapter: LoRAAdapter) => void;
  onSetAdapterScale?: (path: string, scale: number) => void;
}

export function ChatInterface({
  chat,
  parameters,
  systemPrompt,
  loaded,
  adapters = [],
  modelName,
  modelPicker,
  onOpenAdapters,
  adapterCount,
  skills = [],
  selectedSkills = [],
  onToggleSkill,
  inventoryAdapters = [],
  attachedAdapters = [],
  onToggleAdapter,
  onSetAdapterScale,
}: ChatInterfaceProps) {
  const {
    currentChat,
    streaming,
    streamingChatId,
    openChat,
    activity,
    runStatus,
    inferenceMetrics,
    pendingAttachments,
    sendMessage,
    rerunMessage,
    stopStreaming,
    exportChat,
    importChat,
    attachPaths,
    removeAttachment,
    error,
  } = chat;
  const [inputValue, setInputValue] = useState('');
  const [copiedIdx, setCopiedIdx] = useState<number | null>(null);
  const [showTransfer, setShowTransfer] = useState(false);
  const [showMenu, setShowMenu] = useState(false);
  const [showPathInput, setShowPathInput] = useState(false);
  const [manualPath, setManualPath] = useState('');
  const [importText, setImportText] = useState('');
  const [contextMeter, setContextMeter] = useState<CompiledContext | null>(null);
  const [contextRefresh, setContextRefresh] = useState(0);
  const [showTask, setShowTask] = useState(false);
  const [taskState, setTaskState] = useState<TaskState | null>(null);
  const [taskDraft, setTaskDraft] = useState({ goal: '', constraints: '', definitionOfDone: '', nextAction: '' });
  const [taskError, setTaskError] = useState('');
  const [scaleDrafts, setScaleDrafts] = useState<Record<string, string>>({});

  const commitScaleDraft = (path: string, fallback: number) => {
    const draft = scaleDrafts[path];
    if (draft === undefined) return;
    const value = parseScaleDraft(draft, fallback);
    setScaleDrafts(prev => {
      const next = { ...prev };
      delete next[path];
      return next;
    });
    if (value !== fallback) onSetAdapterScale?.(path, value);
  };
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const plusMenuRef = useRef<HTMLDivElement>(null);
  const taskPanelRef = useRef<HTMLDivElement>(null);
  useDismiss(plusMenuRef, showMenu, () => setShowMenu(false));
  useDismiss(taskPanelRef, showTask, () => setShowTask(false));

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [currentChat?.messages]);

  useEffect(() => {
    const chatId = currentChat?.id;
    if (!chatId || streaming) {
      if (!chatId) setContextMeter(null);
      return;
    }
    let cancelled = false;
    const timer = window.setTimeout(() => {
      void api.getChatContext(chatId, inputValue)
        .then(result => { if (!cancelled) setContextMeter(result); })
        .catch(() => { if (!cancelled) setContextMeter(null); });
    }, 250);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [currentChat?.id, currentChat?.messages?.length, inputValue, streaming, contextRefresh]);

  useEffect(() => {
    const chatId = currentChat?.id;
    if (!chatId || !showTask) return;
    let cancelled = false;
    void api.getChatState(chatId)
      .then(state => {
        if (cancelled) return;
        setTaskState(state);
        setTaskDraft(taskDraftFromState(state));
        setTaskError('');
      })
      .catch(error => { if (!cancelled) setTaskError(error instanceof Error ? error.message : 'Failed to load task state'); });
    return () => { cancelled = true; };
  }, [currentChat?.id, showTask]);

  const submit = async () => {
    const content = inputValue.trim();
    if (!content || streaming || !loaded) return;
    setInputValue('');
    const ok = await sendMessage(content, parameters, systemPrompt, adapters, selectedSkills);
    if (!ok) {
      // Chat creation failed — restore the draft so the message is not lost.
      setInputValue(content);
    }
  };

  const handleKeyDown = (event: React.KeyboardEvent<HTMLTextAreaElement>) => {
    // keyCode 229 covers Safari/WebKit where the commit Enter can report
    // isComposing as false.
    if (event.nativeEvent.isComposing || event.keyCode === 229) {
      return;
    }
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      void submit();
    }
  };

  const handleAttachFiles = async () => {
    const paths = await pickFiles();
    if (paths.length) {
      await attachPaths(paths);
      return;
    }
    setShowPathInput(true);
  };

  const handleAttachFolder = async () => {
    const path = await pickDirectory();
    if (path) {
      await attachPaths([path]);
      return;
    }
    setShowPathInput(true);
  };

  const submitManualPath = async () => {
    const path = manualPath.trim();
    if (!path) return;
    await attachPaths([path]);
    setManualPath('');
    setShowPathInput(false);
  };

  const saveTask = async () => {
    if (!currentChat) return;
    setTaskError('');
    try {
      const updated = await api.patchChatState(currentChat.id, {
        goal: taskDraft.goal.trim(),
        constraints: taskDraft.constraints.split('\n').map(value => value.trim()).filter(Boolean),
        definition_of_done: taskDraft.definitionOfDone.split('\n').map(value => value.trim()).filter(Boolean),
        next_action: taskDraft.nextAction.trim(),
      });
      setTaskState(updated);
      setTaskDraft(taskDraftFromState(updated));
      setContextRefresh(value => value + 1);
    } catch (error) {
      setTaskError(error instanceof Error ? error.message : 'Failed to save task state');
    }
  };

  const handleExport = async () => {
    if (!currentChat) return;
    const json = await exportChat(currentChat.id);
    if (!json) return;
    const blob = new Blob([json], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `${currentChat.title || 'chat'}.json`;
    link.click();
    URL.revokeObjectURL(url);
  };

  const handleImportJson = async (json: string) => {
    if (!json.trim()) return;
    const imported = await importChat(json);
    if (imported) {
      setImportText('');
      setShowTransfer(false);
    }
  };

  const attachments = currentChat?.attachments || [];
  const contextMeterClass = !contextMeter ? ''
    : contextMeter.total_tokens > contextMeter.budget_tokens ? 'danger'
      : contextMeter.total_tokens > contextMeter.budget_tokens * 0.8 ? 'warning' : '';

  const copyText = async (text: string, index: number) => {
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      const helper = document.createElement('textarea');
      helper.value = text;
      helper.style.position = 'fixed';
      helper.style.opacity = '0';
      document.body.appendChild(helper);
      try {
        helper.select();
        if (!document.execCommand('copy')) return;
      } catch {
        return;
      } finally {
        helper.remove();
      }
    }
    setCopiedIdx(index);
    window.setTimeout(() => setCopiedIdx(current => (current === index ? null : current)), 1500);
  };

  const chatMessages = currentChat?.messages || [];
  let lastAssistantIndex = -1;
  for (let i = chatMessages.length - 1; i >= 0; i -= 1) {
    if (chatMessages[i].role === 'assistant') { lastAssistantIndex = i; break; }
  }
  const streamingElsewhere = streaming && streamingChatId != null && currentChat?.id !== streamingChatId;
  const streamingElsewhereChat = streamingElsewhere
    ? chat.chats.find(item => item.id === streamingChatId)
    : null;
  // A rerun keeps the original assistant message (with id) on screen until the
  // server commits a replacement. Only an unsaved in-progress reply is live.
  const liveAssistant = Boolean(
    streaming
    && !streamingElsewhere
    && lastAssistantIndex >= 0
    && chatMessages[lastAssistantIndex]?.id == null,
  );
  const visibleInferenceMetrics = inferenceMetrics && currentChat?.id === inferenceMetrics.chatId
    ? inferenceMetrics
    : null;
  const hasProviderMetrics = Boolean(
    visibleInferenceMetrics
    && visibleInferenceMetrics.completed
    && (
      visibleInferenceMetrics.promptTokens !== null
      || visibleInferenceMetrics.predictedPerSecond !== null
      || visibleInferenceMetrics.promptPerSecond !== null
    ),
  );

  const composer = (
    <div className="composer">
      {(attachments.length > 0 || pendingAttachments.length > 0) && (
        <div className="attachment-chips">
          <span className="attachment-chips-label">Context:</span>
          {attachments.map(att => (
            <span key={`saved-${att.id}`} className="attachment-chip">
              {att.kind === 'folder' ? '📁' : '📄'} {att.name}
              <button
                type="button"
                className="chip-remove"
                title="Remove from chat context"
                onClick={() => void removeAttachment(att.id)}
              >×</button>
            </span>
          ))}
          {pendingAttachments.map((att, index) => (
            <span key={`pending-${att.path}-${index}`} className="attachment-chip pending">
              {att.kind === 'folder' ? '📁' : '📄'} {att.name}
              <button
                type="button"
                className="chip-remove"
                title="Remove"
                onClick={() => void removeAttachment(-1, att.path)}
              >×</button>
            </span>
          ))}
        </div>
      )}
      {showPathInput && (
        <div className="attach-path-row">
          <input
            value={manualPath}
            onChange={e => setManualPath(e.target.value)}
            placeholder="Absolute path to a file or folder"
            onKeyDown={event => {
              if (event.key === 'Enter') {
                event.preventDefault();
                void submitManualPath();
              }
            }}
          />
          <button type="button" className="primary" onClick={() => void submitManualPath()} disabled={!manualPath.trim()}>Attach</button>
          <button type="button" onClick={() => { setShowPathInput(false); setManualPath(''); }}>Cancel</button>
        </div>
      )}
      <div className="composer-box">
        <textarea
          value={inputValue}
          onChange={e => setInputValue(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder={loaded ? 'Ask anything…' : 'Select and load a model to start chatting'}
          disabled={streaming || !loaded}
          rows={2}
        />
        <div className="composer-toolbar">
          <div className="composer-left">
            <div className="plus-menu-wrap" ref={plusMenuRef}>
              <button
                type="button"
                className={`tool-chip plus-btn ${showMenu ? 'active' : ''}`}
                onClick={() => setShowMenu(v => !v)}
                title="Add files, folders, links, skills or adapters to this chat"
                aria-haspopup="menu"
                aria-expanded={showMenu}
              >+</button>
              {showMenu && (
                <div
                  className="composer-menu"
                  role="menu"
                  onMouseDown={event => {
                    const target = event.target as HTMLElement;
                    if (!target.closest('button, label, input, select, textarea, a')) {
                      setShowMenu(false);
                    }
                  }}
                >
                  <div className="composer-menu-group">
                    <button
                      type="button"
                      role="menuitem"
                      className="composer-menu-item"
                      onClick={() => { setShowMenu(false); void handleAttachFiles(); }}
                    >
                      <span className="menu-icon">📎</span>
                      <span><strong>Files…</strong><span className="menu-hint">Attach files to this chat</span></span>
                    </button>
                    <button
                      type="button"
                      role="menuitem"
                      className="composer-menu-item"
                      onClick={() => { setShowMenu(false); void handleAttachFolder(); }}
                    >
                      <span className="menu-icon">📁</span>
                      <span><strong>Folder…</strong><span className="menu-hint">Attach a whole folder as context</span></span>
                    </button>
                    <button
                      type="button"
                      role="menuitem"
                      className="composer-menu-item"
                      onClick={() => { setShowMenu(false); setShowPathInput(true); }}
                    >
                      <span className="menu-icon">🔗</span>
                      <span><strong>Link or path…</strong><span className="menu-hint">Type an absolute file or folder path</span></span>
                    </button>
                  </div>
                  <div className="composer-menu-sep" />
                  <div className="composer-menu-group">
                    <div className="composer-menu-title">
                      ⚡ Skills{selectedSkills.length ? ` · ${selectedSkills.length} active` : ''}
                    </div>
                    {skills.length === 0 && (
                      <div className="muted menu-empty">No skills yet — add one in Skills &amp; Hooks.</div>
                    )}
                    {skills.map(skill => (
                      <label key={skill.id} className="skill-option" title={skill.description || skill.name}>
                        <input
                          type="checkbox"
                          checked={selectedSkills.includes(skill.id)}
                          onChange={() => onToggleSkill?.(skill.id)}
                        />
                        <span>
                          <strong>{skill.name}</strong>
                          {skill.description && <span className="skill-desc">{skill.description}</span>}
                        </span>
                      </label>
                    ))}
                  </div>
                  <div className="composer-menu-sep" />
                  <div className="composer-menu-group">
                    <div className="composer-menu-title">
                      ⧉ Adapters{adapterCount ? ` · ${adapterCount} attached` : ''}
                    </div>
                    {inventoryAdapters.length === 0 && (
                      <div className="muted menu-empty">No adapters in the inventory yet — import one in the Adapters tab.</div>
                    )}
                    {inventoryAdapters.map(adapter => {
                      const attached = attachedAdapters.find(item => item.path === adapter.path);
                      const checked = !!attached?.enabled;
                      const scale = attached?.scale ?? attached?.alpha ?? adapter.scale ?? adapter.alpha ?? 1;
                      const draft = scaleDrafts[adapter.path];
                      return (
                        <div key={adapter.path} className="picker-adapter-row menu-adapter-row">
                          <label>
                            <input
                              type="checkbox"
                              checked={checked}
                              onChange={() => onToggleAdapter?.(adapter)}
                            />
                            <span>{adapter.name || adapter.path.split('/').pop()}</span>
                          </label>
                          {checked && (
                            <>
                              <span className="adapter-scale-label" title={SCALE_HELP}>
                                Strength <span className="info-dot" aria-hidden="true">?</span>
                              </span>
                              <input
                                type="number"
                                className="adapter-scale"
                                min={0}
                                max={2}
                                step="any"
                                value={draft ?? String(scale)}
                                title={SCALE_HELP}
                                aria-label={`LoRA strength for ${adapter.name || adapter.path.split('/').pop()}`}
                                onChange={event => setScaleDrafts(prev => ({ ...prev, [adapter.path]: event.target.value }))}
                                onBlur={() => commitScaleDraft(adapter.path, scale)}
                                onKeyDown={event => {
                                  if (event.key === 'Enter') commitScaleDraft(adapter.path, scale);
                                }}
                              />
                            </>
                          )}
                        </div>
                      );
                    })}
                    <p className="menu-footnote">Attached adapters load with the model when you press Load.</p>
                  </div>
                  <div className="composer-menu-sep" />
                  <button
                    type="button"
                    role="menuitem"
                    className="composer-menu-item"
                    onClick={() => { setShowMenu(false); onOpenAdapters(); }}
                  >
                    <span className="menu-icon">⧉</span>
                    <span><strong>Manage adapters…</strong><span className="menu-hint">Open the Adapters tab</span></span>
                  </button>
                </div>
              )}
            </div>
          </div>
          <div className="composer-right">
            <div className="composer-model">{modelPicker}</div>
            <button
              type="button"
              className={`send-btn ${streaming ? 'stop' : ''}`}
              onClick={() => streaming ? stopStreaming() : void submit()}
              disabled={!streaming && (!loaded || !inputValue.trim())}
              title={streaming ? 'Stop' : 'Send'}
            >
              {streaming ? '■' : '↑'}
            </button>
          </div>
        </div>
      </div>
      {currentChat && contextMeter && (
        <div className={`context-meter muted ${contextMeterClass}`} role="status">
          Context: {contextMeter.total_tokens} / {contextMeter.budget_tokens} tokens
        </div>
      )}
      {error && <div className="error chat-error">{error}</div>}
    </div>
  );

  if (!loaded && chatMessages.length === 0) {
    return (
      <div className="chat-studio">
        <div className="chat-empty">
          <h2>What can I help you build today?</h2>
          <p className="muted">
            Pick a local GGUF model below, press Load, and start chatting. Everything runs on this machine.
          </p>
          <div className="composer-wrapper">{composer}</div>
        </div>
      </div>
    );
  }

  return (
    <div className="chat-studio">
      <div className="chat-topbar">
        <div className="chat-title">
          {currentChat?.title || 'New chat'}
          {modelName && <span className="chat-model-chip">{modelName}</span>}
        </div>
        <div className="chat-topbar-actions">
          <div className="task-picker" ref={taskPanelRef}>
            <button
              type="button"
              className={`tool-chip ${showTask ? 'active' : ''}`}
              onClick={() => setShowTask(value => !value)}
              disabled={!currentChat}
            >Task</button>
            {showTask && currentChat && (
              <div className="skills-popover task-panel">
                <div className="skills-popover-title">Task state</div>
                <label className="task-field">Goal
                  <textarea rows={2} value={taskDraft.goal} onChange={event => setTaskDraft(prev => ({ ...prev, goal: event.target.value }))} />
                </label>
                <label className="task-field">Constraints (one per line)
                  <textarea rows={3} value={taskDraft.constraints} onChange={event => setTaskDraft(prev => ({ ...prev, constraints: event.target.value }))} />
                </label>
                <label className="task-field">Definition of done (one per line)
                  <textarea rows={3} value={taskDraft.definitionOfDone} onChange={event => setTaskDraft(prev => ({ ...prev, definitionOfDone: event.target.value }))} />
                </label>
                <label className="task-field">Next action
                  <textarea rows={2} value={taskDraft.nextAction} onChange={event => setTaskDraft(prev => ({ ...prev, nextAction: event.target.value }))} />
                </label>
                <button type="button" className="primary" onClick={() => void saveTask()}>Save</button>
                {taskError && <div className="error">{taskError}</div>}
                {([
                  ['decisions', 'Decisions'],
                  ['completed', 'Completed'],
                  ['open_questions', 'Open questions'],
                ] as const).map(([field, label]) => (
                  <div key={field} className="task-readonly">
                    <div className="skills-popover-title">{label}</div>
                    {taskState?.[field].length ? (
                      <ul>{taskState[field].map((item, index) => <li key={`${item}-${index}`}>{item}</li>)}</ul>
                    ) : <div className="muted">None</div>}
                  </div>
                ))}
              </div>
            )}
          </div>
          <button className="tool-chip" onClick={() => void handleExport()} disabled={!currentChat}>Export</button>
          <button className="tool-chip" onClick={() => setShowTransfer(v => !v)}>Import</button>
        </div>
      </div>
      {showTransfer && (
        <div className="chat-transfer">
          <input
            type="file"
            accept="application/json,.json"
            onChange={event => {
              const file = event.target.files?.[0];
              if (!file) return;
              void file.text().then(text => handleImportJson(text));
              event.target.value = '';
            }}
          />
          <textarea
            value={importText}
            onChange={e => setImportText(e.target.value)}
            placeholder="Or paste chat JSON"
            rows={3}
          />
          <button onClick={() => void handleImportJson(importText)} disabled={!importText.trim()}>Import pasted JSON</button>
        </div>
      )}

      <div className="chat-messages">
        {streamingElsewhere && (
          <div className="foreign-stream-banner" role="status">
            <span>
              Response streaming in “{streamingElsewhereChat?.title || 'another chat'}”…
            </span>
            <button
              type="button"
              className="tool-chip"
              onClick={() => { if (streamingChatId != null) void openChat(streamingChatId); }}
            >
              Switch
            </button>
            <button type="button" className="tool-chip danger" onClick={stopStreaming}>Stop</button>
          </div>
        )}
        {(!currentChat || (currentChat.messages || []).length === 0) && (
          <div className="chat-welcome">
            <h2>Ready when you are</h2>
            <p className="muted">Send a message to start a new conversation with {modelName || 'the loaded model'}.</p>
          </div>
        )}
        {(currentChat?.messages || []).map((msg, idx) => (
          <div key={msg.id ?? idx} className={`message ${msg.role}`}>
            <div className="message-role">{msg.role === 'user' ? 'You' : msg.role === 'assistant' ? 'Assistant' : msg.role}</div>
            <div className="message-content">
              <ReactMarkdown>{msg.content}</ReactMarkdown>
            </div>
            {msg.role === 'assistant' && msg.reasoning && (
              <details
                className={`thinking-block ${liveAssistant && idx === lastAssistantIndex ? 'live' : ''}`}
                open={liveAssistant && idx === lastAssistantIndex ? true : undefined}
              >
                <summary>
                  {liveAssistant && idx === lastAssistantIndex ? 'Thinking…' : 'Thinking process'}
                </summary>
                <div className="thinking-content">
                  <ReactMarkdown>{msg.reasoning}</ReactMarkdown>
                </div>
              </details>
            )}
            {msg.role === 'assistant' && (
              <div className="message-actions">
                <button
                  type="button"
                  className="message-action"
                  title="Copy this response"
                  onClick={() => void copyText(msg.content, idx)}
                >
                  {copiedIdx === idx ? '✓ Copied' : 'Copy'}
                </button>
                {idx === lastAssistantIndex && msg.id != null && (
                  <button
                    type="button"
                    className="message-action"
                    title="Rerun this request (regenerate the response)"
                    disabled={streaming || !loaded}
                    onClick={() => void rerunMessage(msg.id as number, parameters, systemPrompt, adapters, selectedSkills)}
                  >
                    ↻ Rerun
                  </button>
                )}
              </div>
            )}
          </div>
        ))}
        {streaming && !streamingElsewhere && (
          <div className="message assistant streaming">
            <div className="message-role">Assistant</div>
            {activity && <div className="tool-activity">{activity}</div>}
            <div className="message-content"><span className="cursor">▌</span></div>
          </div>
        )}
        {!streaming && runStatus && ['partial', 'blocked', 'failed', 'cancelled'].includes(runStatus) && (
          <div className="muted run-status" role="status">Run status: {runStatus}</div>
        )}
        {visibleInferenceMetrics && (visibleInferenceMetrics.firstAnswerMs !== null || hasProviderMetrics) && (
          <div className="inference-metrics" role="status" aria-live="polite">
            {visibleInferenceMetrics.firstAnswerMs !== null && (
              <span title="From sending the chat request to the first nonblank answer, including reasoning time">
                First answer <strong>{formatLatency(visibleInferenceMetrics.firstAnswerMs)}</strong>
              </span>
            )}
            {visibleInferenceMetrics.promptTokens !== null && (
              <span title="Compiled input tokens and the context budget reserved for input">
                Prompt <strong>{visibleInferenceMetrics.promptTokens.toLocaleString('en-US')}
                {visibleInferenceMetrics.contextBudget !== null && ` / ${visibleInferenceMetrics.contextBudget.toLocaleString('en-US')}`} tokens</strong>
              </span>
            )}
            {visibleInferenceMetrics.predictedPerSecond !== null && (
              <span title="Last call to the provider">Generation <strong>{formatRate(visibleInferenceMetrics.predictedPerSecond)}</strong></span>
            )}
            {visibleInferenceMetrics.promptPerSecond !== null && (
              <span title="Last call to the provider">Prompt processing <strong>{formatRate(visibleInferenceMetrics.promptPerSecond)}</strong></span>
            )}
          </div>
        )}
        <div ref={messagesEndRef} />
      </div>

      <div className="composer-wrapper">{composer}</div>
    </div>
  );
}
