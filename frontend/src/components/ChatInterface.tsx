import { useState, useRef, useEffect } from 'react';
import { api } from '../api/client';
import type { ChatAdapterSelection, InferenceParameters } from '../types';

interface ChatMessage {
  id?: number;
  role: 'user' | 'assistant' | 'system';
  content: string;
}

interface ChatInterfaceProps {
  modelPath?: string;
  parameters: InferenceParameters;
  systemPrompt: string;
  loaded: boolean;
  adapters?: ChatAdapterSelection[];
}

export function ChatInterface({ modelPath, parameters, systemPrompt, loaded, adapters = [] }: ChatInterfaceProps) {
  const [chats, setChats] = useState<any[]>([]);
  const [currentChat, setCurrentChat] = useState<any | null>(null);
  const [inputValue, setInputValue] = useState('');
  const [streaming, setStreaming] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const messagesEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    fetchChats();
  }, []);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [currentChat?.messages]);

  const fetchChats = async () => {
    try {
      const data = await api.chats();
      setChats(data);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to fetch chats');
    }
  };

  const handleNewChat = async () => {
    try {
      const chat = await api.createChat('New Chat');
      setChats(prev => [...prev, chat]);
      setCurrentChat(chat);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Create chat failed');
    }
  };

  const handleSend = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!inputValue.trim() || !currentChat || streaming) return;
    
    const userMessage: ChatMessage = { role: 'user', content: inputValue };
    const updatedMessages = [...(currentChat.messages || []), userMessage];
    setCurrentChat((prev: any) => prev ? { ...prev, messages: updatedMessages } : null);
    setInputValue('');
    setStreaming(true);
    setError(null);
    
    try {
      // Persist user message
      await api.appendMessage(currentChat.id, 'user', inputValue);
      
      // Add empty assistant message for streaming
      const assistantMessage: ChatMessage = { role: 'assistant', content: '' };
      const withAssistant = [...updatedMessages, assistantMessage];
      setCurrentChat((prev: any) => prev ? { ...prev, messages: withAssistant } : null);
      
      const history = (currentChat.messages || []).map((m: any) => ({ role: m.role, content: m.content }));
      const response = await api.chatStream({
        message: inputValue,
        system_prompt: systemPrompt || undefined,
        history,
        parameters,
        adapters,
      });
      
      const reader = response.body?.getReader();
      const decoder = new TextDecoder();
      let assistantContent = '';
      
      if (reader) {
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          const chunk = decoder.decode(value);
          const lines = chunk.split('\n');
          for (const line of lines) {
            if (line.startsWith('data: ')) {
              try {
                const data = JSON.parse(line.slice(6));
                if (data.token !== undefined) {
                  assistantContent += data.token;
                  // Update the assistant message content
                  setCurrentChat((prev: any) => {
                    if (!prev) return null;
                    const msgs = [...prev.messages];
                    const last = msgs[msgs.length - 1];
                    if (last && last.role === 'assistant') {
                      last.content = assistantContent;
                    }
                    return { ...prev, messages: msgs };
                  });
                }
                if (data.done) break;
              } catch { }
            }
          }
        }
      }
      
      // Persist assistant message
      if (assistantContent) {
        await api.appendMessage(currentChat.id, 'assistant', assistantContent);
      }
      
      // Refresh chat from backend
      const refreshed = await api.getChat(currentChat.id);
      setCurrentChat(refreshed);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Send message failed');
    } finally {
      setStreaming(false);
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
          <button onClick={handleNewChat}>New Chat</button>
        </div>
        <div className="chat-list">
          {chats.map(chat => (
            <div key={chat.id} className={`chat-item ${currentChat?.id === chat.id ? 'active' : ''}`} onClick={() => { void api.getChat(chat.id).then(setCurrentChat).catch(e => setError(e instanceof Error ? e.message : 'Load chat failed')); }}>
              <span>{chat.title}</span>
            </div>
          ))}
        </div>
      </div>
      <div className="chat-main">
        {currentChat ? (
          <>
            <div className="chat-messages">
              {(currentChat.messages || []).map((msg: any, idx: number) => (
                <div key={idx} className={`message ${msg.role}`}>
                  <div className="message-role">{msg.role}</div>
                  <div className="message-content">{msg.content}</div>
                </div>
              ))}
              {streaming && <div className="message assistant streaming"><div className="message-content"><span className="cursor">▌</span></div></div>}
              <div ref={messagesEndRef} />
            </div>
            <form onSubmit={handleSend} className="chat-input-form">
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
