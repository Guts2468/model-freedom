import { useEffect, useRef, useState, type ReactNode } from 'react';
import ReactMarkdown from 'react-markdown';
import type { UseChatResult } from '../hooks/useChat';
import type { ChatAdapterSelection, InferenceParameters } from '../types';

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
}: ChatInterfaceProps) {
  const {
    currentChat,
    streaming,
    sendMessage,
    exportChat,
    importChat,
    error,
  } = chat;
  const [inputValue, setInputValue] = useState('');
  const [showTransfer, setShowTransfer] = useState(false);
  const [importText, setImportText] = useState('');
  const messagesEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [currentChat?.messages]);

  const submit = async () => {
    const content = inputValue.trim();
    if (!content || streaming || !loaded) return;
    setInputValue('');
    const ok = await sendMessage(content, parameters, systemPrompt, adapters);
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

  const composer = (
    <div className="composer">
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
          </div>
          <div className="composer-right">
            <div className="composer-model">{modelPicker}</div>
            <button
              type="button"
              className="send-btn"
              onClick={() => void submit()}
              disabled={streaming || !loaded || !inputValue.trim()}
              title="Send"
            >
              {streaming ? '…' : '↑'}
            </button>
          </div>
        </div>
      </div>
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
            <div className="message-content"><span className="cursor">▌</span></div>
          </div>
        )}
        <div ref={messagesEndRef} />
      </div>

      <div className="composer-wrapper">{composer}</div>
    </div>
  );
}
