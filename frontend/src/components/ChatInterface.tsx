import { useEffect, useRef, useState } from 'react';
import ReactMarkdown from 'react-markdown';
import { useChat } from '../hooks/useChat';
import type { ChatAdapterSelection, InferenceParameters } from '../types';

interface ChatInterfaceProps {
  modelPath?: string;
  parameters: InferenceParameters;
  systemPrompt: string;
  loaded: boolean;
  adapters?: ChatAdapterSelection[];
}

export function ChatInterface({ modelPath, parameters, systemPrompt, loaded, adapters = [] }: ChatInterfaceProps) {
  const {
    chats,
    currentChat,
    error,
    streaming,
    fetchChats,
    createChat,
    openChat,
    sendMessage,
    exportChat,
    importChat,
  } = useChat();
  const [inputValue, setInputValue] = useState('');
  const [exportText, setExportText] = useState('');
  const [importText, setImportText] = useState('');
  const messagesEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    void fetchChats();
  }, [fetchChats]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [currentChat?.messages]);

  const handleSend = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!inputValue.trim() || !currentChat || streaming) return;
    const content = inputValue;
    setInputValue('');
    await sendMessage(content, parameters, systemPrompt, adapters);
  };

  const handleExport = async () => {
    if (!currentChat) return;
    const json = await exportChat(currentChat.id);
    setExportText(json);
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
    const imported = await importChat(json);
    if (imported) {
      setImportText('');
    }
  };

  if (!loaded) {
    return (
      <div className="chat-interface">
        <div className="chat-placeholder">
          <h3>Model not loaded</h3>
          <p>Load a model from the configuration panel to start chatting.</p>
        </div>
      </div>
    );
  }

  return (
    <div className="chat-interface">
      <div className="chat-sidebar">
        <div className="chat-header">
          <h3>Conversations</h3>
          {modelPath && <div className="chat-model">{modelPath.split("/").pop()}</div>}
          <button onClick={() => void createChat('New Chat')}>New Chat</button>
          <button onClick={() => void handleExport()} disabled={!currentChat}>Export</button>
        </div>
        <div className="chat-import">
          <label className="muted">Import chat JSON</label>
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
        {exportText && (
          <textarea className="chat-export" readOnly value={exportText} rows={6} />
        )}
        <div className="chat-list">
          {chats.map(chat => (
            <div
              key={chat.id}
              className={`chat-item ${currentChat?.id === chat.id ? 'active' : ''}`}
              onClick={() => { void openChat(chat.id); }}
            >
              <span>{chat.title}</span>
            </div>
          ))}
        </div>
      </div>
      <div className="chat-main">
        {currentChat ? (
          <>
            <div className="chat-messages">
              {(currentChat.messages || []).map((msg, idx) => (
                <div key={idx} className={`message ${msg.role}`}>
                  <div className="message-role">{msg.role}</div>
                  <div className="message-content">
                    <ReactMarkdown>{msg.content}</ReactMarkdown>
                  </div>
                </div>
              ))}
              {streaming && <div className="message assistant streaming"><div className="message-content"><span className="cursor">▌</span></div></div>}
              <div ref={messagesEndRef} />
            </div>
            <form onSubmit={e => void handleSend(e)} className="chat-input-form">
              <textarea
                value={inputValue}
                onChange={e => setInputValue(e.target.value)}
                placeholder="Type your message..."
                disabled={streaming}
                rows={3}
              />
              <button type="submit" disabled={streaming || !inputValue.trim()}>
                {streaming ? 'Streaming...' : 'Send'}
              </button>
            </form>
          </>
        ) : (
          <div className="chat-placeholder">
            <h3>No conversation selected</h3>
            <p>Create a new chat to start.</p>
          </div>
        )}
      </div>
      {error && <div className="error">{error}</div>}
    </div>
  );
}
