import { useEffect, useRef, useState, type ReactNode } from 'react';
import ReactMarkdown from 'react-markdown';
import type { UseChatResult } from '../hooks/useChat';
import { pickDirectory, pickFiles } from '../desktopBridge';
import { api } from '../api/client';
import type { ChatAdapterSelection, CompiledContext, InferenceParameters, SkillRecord, TaskState } from '../types';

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
  fileToolsEnabled: boolean;
  onToggleFileTools: () => void;
  onOpenLibrary: () => void;
  onOpenAdapters: () => void;
  adapterCount: number;
  onNewChat: () => void;
  skills?: SkillRecord[];
  selectedSkills?: string[];
  onToggleSkill?: (skillId: string) => void;
}

export function ChatInterface({
  chat,
  parameters,
  systemPrompt,
  loaded,
  adapters = [],
  modelName,
  modelPicker,
  fileToolsEnabled,
  onToggleFileTools,
  onOpenLibrary,
  onOpenAdapters,
  adapterCount,
  onNewChat,
  skills = [],
  selectedSkills = [],
  onToggleSkill,
}: ChatInterfaceProps) {
  const {
    currentChat,
    streaming,
    activity,
    runStatus,
    pendingAttachments,
    sendMessage,
    stopStreaming,
    exportChat,
    importChat,
    attachPaths,
    removeAttachment,
    error,
  } = chat;
  const [inputValue, setInputValue] = useState('');
  const [showTransfer, setShowTransfer] = useState(false);
  const [showSkills, setShowSkills] = useState(false);
  const [showPathInput, setShowPathInput] = useState(false);
  const [manualPath, setManualPath] = useState('');
  const [importText, setImportText] = useState('');
  const [contextMeter, setContextMeter] = useState<CompiledContext | null>(null);
  const [contextRefresh, setContextRefresh] = useState(0);
  const [showTask, setShowTask] = useState(false);
  const [taskState, setTaskState] = useState<TaskState | null>(null);
  const [taskDraft, setTaskDraft] = useState({ goal: '', constraints: '', definitionOfDone: '', nextAction: '' });
  const [taskError, setTaskError] = useState('');
  const messagesEndRef = useRef<HTMLDivElement>(null);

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
            <button type="button" className="tool-chip" onClick={onNewChat} title="New chat">+</button>
            <button type="button" className="tool-chip" onClick={() => void handleAttachFiles()} title="Add files to this chat">📎 Files</button>
            <button type="button" className="tool-chip" onClick={() => void handleAttachFolder()} title="Add a folder to this chat">📁 Folder</button>
            <button
              type="button"
              className={`tool-chip ${fileToolsEnabled ? 'active' : ''}`}
              onClick={onToggleFileTools}
              title="Toggle file access for tools"
            >
              {fileToolsEnabled ? 'Full access' : 'Restricted access'}
            </button>
            <button type="button" className="tool-chip" onClick={onOpenLibrary} title="Model settings and parameters">
              Tools
            </button>
            <button type="button" className="tool-chip" onClick={onOpenAdapters}>
              Adapters{adapterCount ? ` (${adapterCount})` : ''}
            </button>
            <div className="skills-picker">
              <button
                type="button"
                className={`tool-chip ${selectedSkills.length ? 'active' : ''}`}
                onClick={() => setShowSkills(v => !v)}
                title="Skills injected into the model's system prompt"
              >
                ⚡ Skills{selectedSkills.length ? ` (${selectedSkills.length})` : ''}
              </button>
              {showSkills && (
                <div className="skills-popover">
                  <div className="skills-popover-title">Skills</div>
                  {skills.length === 0 && <div className="muted">No skills found. Add one in the Skills tab.</div>}
                  {skills.map(skill => (
                    <label key={skill.id} className="skill-option" title={skill.description}>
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

  if (!loaded) {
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
          <div className="task-picker">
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
        {(!currentChat || (currentChat.messages || []).length === 0) && (
          <div className="chat-welcome">
            <h2>Ready when you are</h2>
            <p className="muted">Send a message to start a new conversation with {modelName || 'the loaded model'}.</p>
          </div>
        )}
        {(currentChat?.messages || []).map((msg, idx) => (
          <div key={idx} className={`message ${msg.role}`}>
            <div className="message-role">{msg.role === 'user' ? 'You' : msg.role === 'assistant' ? 'Assistant' : msg.role}</div>
            <div className="message-content">
              <ReactMarkdown>{msg.content}</ReactMarkdown>
            </div>
          </div>
        ))}
        {streaming && (
          <div className="message assistant streaming">
            <div className="message-role">Assistant</div>
            {activity && <div className="tool-activity">{activity}</div>}
            <div className="message-content"><span className="cursor">▌</span></div>
          </div>
        )}
        {!streaming && runStatus && ['partial', 'blocked', 'failed', 'cancelled'].includes(runStatus) && (
          <div className="muted run-status" role="status">Run status: {runStatus}</div>
        )}
        <div ref={messagesEndRef} />
      </div>

      <div className="composer-wrapper">{composer}</div>
    </div>
  );
}
