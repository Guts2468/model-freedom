import { useState, useCallback } from 'react';
import { api } from '../api/client';
import type { ChatAdapterSelection, ChatSession, InferenceParameters } from '../types';

export interface UseChatResult {
  chats: ChatSession[];
  currentChat: ChatSession | null;
  loading: boolean;
  error: string | null;
  streaming: boolean;
  fetchChats: () => Promise<void>;
  createChat: (title: string) => Promise<ChatSession | null>;
  selectChat: (chat: ChatSession) => void;
  openChat: (id: number) => Promise<void>;
  sendMessage: (
    content: string,
    parameters: InferenceParameters,
    systemPrompt: string,
    adapters?: ChatAdapterSelection[],
  ) => Promise<void>;
  deleteChat: (id: number) => Promise<void>;
  exportChat: (id: number) => Promise<string>;
  importChat: (json: string) => Promise<ChatSession | null>;
}

export function useChat(): UseChatResult {
  const [chats, setChats] = useState<ChatSession[]>([]);
  const [currentChat, setCurrentChat] = useState<ChatSession | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [streaming, setStreaming] = useState(false);

  const fetchChats = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await api.chats();
      setChats(data);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to fetch chats');
    } finally {
      setLoading(false);
    }
  }, []);

  const createChat = useCallback(async (title: string) => {
    setError(null);
    try {
      const newChat = await api.createChat(title);
      setChats(prev => [...prev, newChat]);
      setCurrentChat(newChat);
      return newChat;
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Create chat failed');
      return null;
    }
  }, []);

  const selectChat = useCallback((chat: ChatSession) => {
    setCurrentChat(chat);
  }, []);

  const openChat = useCallback(async (id: number) => {
    setError(null);
    try {
      const chat = await api.getChat(id);
      setCurrentChat(chat);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Load chat failed');
    }
  }, []);

  const sendMessage = useCallback(async (
    content: string,
    parameters: InferenceParameters,
    systemPrompt: string,
    adapters: ChatAdapterSelection[] = [],
  ) => {
    let chat = currentChat;
    setError(null);
    setStreaming(true);
    if (!chat) {
      try {
        const created = await api.createChat('New chat');
        setChats(prev => [...prev, created]);
        setCurrentChat(created);
        chat = created;
      } catch (e) {
        setStreaming(false);
        setError(e instanceof Error ? e.message : 'Create chat failed');
        return;
      }
    }
    const chatId = chat.id;
    const history = (chat.messages || []).map(message => ({ role: message.role, content: message.content }));
    setCurrentChat(prev => prev ? {
      ...prev,
      messages: [...(prev.messages || []), { role: 'user', content }, { role: 'assistant', content: '' }],
    } : prev);
    try {
      await api.appendMessage(chatId, 'user', content);
      const response = await api.chatStream({
        message: content,
        system_prompt: systemPrompt,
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
          for (const line of chunk.split('\n')) {
            if (!line.startsWith('data: ')) continue;
            try {
              const data = JSON.parse(line.slice(6)) as { token?: string };
              if (data.token) {
                assistantContent += data.token;
                const snapshot = assistantContent;
                setCurrentChat(prev => {
                  if (!prev) return null;
                  const messages = [...(prev.messages || [])];
                  const last = messages[messages.length - 1];
                  if (last && last.role === 'assistant') {
                    messages[messages.length - 1] = { ...last, content: snapshot };
                  }
                  return { ...prev, messages };
                });
              }
            } catch {
              // Ignore malformed SSE fragments.
            }
          }
        }
      }
      if (assistantContent) {
        await api.appendMessage(chatId, 'assistant', assistantContent);
      }
      const refreshed = await api.getChat(chatId);
      setCurrentChat(refreshed);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Send message failed');
    } finally {
      setStreaming(false);
    }
  }, [currentChat]);

  const deleteChat = useCallback(async (id: number) => {
    setError(null);
    try {
      await api.deleteChat(id);
      setChats(prev => prev.filter(chat => chat.id !== id));
      if (currentChat?.id === id) setCurrentChat(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Delete chat failed');
    }
  }, [currentChat]);

  const exportChat = useCallback(async (id: number) => {
    setError(null);
    try {
      const chat = await api.exportChat(id);
      return JSON.stringify(chat, null, 2);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Export chat failed');
      return '';
    }
  }, []);

  const importChat = useCallback(async (json: string) => {
    setError(null);
    try {
      const payload = JSON.parse(json) as { title?: string; messages?: Array<{ role: string; content: string }> };
      const newChat = await api.importChat(payload);
      setChats(prev => [...prev, newChat]);
      setCurrentChat(newChat);
      return newChat;
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Import chat failed');
      return null;
    }
  }, []);

  return {
    chats,
    currentChat,
    loading,
    error,
    streaming,
    fetchChats,
    createChat,
    selectChat,
    openChat,
    sendMessage,
    deleteChat,
    exportChat,
    importChat,
  };
}
