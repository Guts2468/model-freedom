import { useState, useCallback, useRef } from 'react';
import { api } from '../api/client';
import {
  completedInferenceMetrics,
  liveInferenceMetrics,
  type InferenceMetrics,
  type InferenceRunTelemetry,
  type InferenceTimings,
} from '../lib/inferenceMetrics';
import type { ChatAdapterSelection, ChatAttachment, ChatSession, InferenceParameters } from '../types';

export interface PendingAttachment {
  path: string;
  name: string;
  kind: 'file' | 'folder';
}

interface ChatStreamEvent {
  token?: string;
  reasoning?: string;
  activity?: string;
  run_id?: number;
  tool_call?: { id: string; name: string; arguments: unknown };
  tool_result?: { id: string; name: string; content_preview: string };
  run_status?: string;
  done?: boolean;
  prompt_tokens?: number;
  context_budget?: number;
  timings?: InferenceTimings;
  detail?: string;
  rerun_committed?: boolean;
  message_id?: number;
  transcript_version?: number;
}

interface GenerateOptions {
  content: string;
  parameters: InferenceParameters;
  systemPrompt: string;
  adapters: ChatAdapterSelection[];
  skills: string[];
  chatOverride?: ChatSession;
  history?: Array<{ role: string; content: string }>;
  appendUser?: boolean;
  rerun?: { fromMessageId: number; expectedVersion: number };
}

export interface UseChatResult {
  chats: ChatSession[];
  currentChat: ChatSession | null;
  loading: boolean;
  error: string | null;
  streaming: boolean;
  streamingChatId: number | null;
  activity: string | null;
  runStatus: string | null;
  inferenceMetrics: InferenceMetrics | null;
  pendingAttachments: PendingAttachment[];
  fetchChats: () => Promise<void>;
  createChat: (title: string, projectId?: number | null, skills?: string[]) => Promise<ChatSession | null>;
  selectChat: (chat: ChatSession) => void;
  openChat: (id: number) => Promise<ChatSession | null>;
  sendMessage: (
    content: string,
    parameters: InferenceParameters,
    systemPrompt: string,
    adapters?: ChatAdapterSelection[],
    skills?: string[],
  ) => Promise<boolean>;
  rerunMessage: (
    assistantMessageId: number,
    parameters: InferenceParameters,
    systemPrompt: string,
    adapters?: ChatAdapterSelection[],
    skills?: string[],
  ) => Promise<boolean>;
  stopStreaming: () => void;
  deleteChat: (id: number) => Promise<void>;
  exportChat: (id: number) => Promise<string>;
  importChat: (json: string) => Promise<ChatSession | null>;
  patchChat: (id: number, fields: { title?: string; project_id?: number | null; skills?: string[] }) => Promise<ChatSession | null>;
  attachPaths: (paths: string[], chatId?: number) => Promise<void>;
  removeAttachment: (attachmentId: number, path?: string) => Promise<void>;
}

function baseName(path: string): string {
  const parts = path.replace(/\/+$/, '').split('/');
  return parts[parts.length - 1] || path;
}

export function useChat(): UseChatResult {
  const [chats, setChats] = useState<ChatSession[]>([]);
  const [currentChat, setCurrentChat] = useState<ChatSession | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [streaming, setStreaming] = useState(false);
  const [streamingChatId, setStreamingChatId] = useState<number | null>(null);
  const [activity, setActivity] = useState<string | null>(null);
  const [runStatus, setRunStatus] = useState<string | null>(null);
  const [pendingAttachments, setPendingAttachments] = useState<PendingAttachment[]>([]);
  const [inferenceMetricsState, setInferenceMetrics] = useState<InferenceMetrics | null>(null);
  // Diagnostics are retained for their own chat but exposed only while that chat is selected.
  const inferenceMetrics = inferenceMetricsState && currentChat?.id === inferenceMetricsState.chatId
    ? inferenceMetricsState
    : null;
  // One reservation for every Send / Rerun operation, acquired before any await
  // and released only after generation and cleanup finish.
  const abortRef = useRef<AbortController | null>(null);
  const flushDisplayRef = useRef<(() => void) | null>(null);
  const runStatusRef = useRef<string | null>(null);
  const runIdRef = useRef<number | null>(null);
  const currentChatRef = useRef<ChatSession | null>(null);
  currentChatRef.current = currentChat;
  const pendingCreateRef = useRef<Promise<ChatSession | null> | null>(null);
  const pendingAttachmentsRef = useRef<PendingAttachment[]>([]);
  pendingAttachmentsRef.current = pendingAttachments;

  const updateRunStatus = useCallback((status: string | null) => {
    runStatusRef.current = status;
    setRunStatus(status);
  }, []);

  const stopStreaming = useCallback(() => {
    const controller = abortRef.current;
    if (!controller) return;
    flushDisplayRef.current?.();
    setInferenceMetrics(prev => prev?.completed ? prev : null);
    controller.abort();
    if (!runStatusRef.current) updateRunStatus('cancelled');
  }, [updateRunStatus]);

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

  const createChat = useCallback(async (title: string, projectId?: number | null, skills?: string[]) => {
    setError(null);
    const selectionBefore = currentChatRef.current;
    let promise!: Promise<ChatSession | null>;
    promise = api.createChat(title, projectId, skills)
      .then(newChat => {
        setChats(prev => [...prev, newChat]);
        // Do not steal focus from a conversation the user opened while creating.
        setCurrentChat(prev => (prev === selectionBefore ? newChat : prev));
        return newChat;
      })
      .catch(e => {
        setError(e instanceof Error ? e.message : 'Create chat failed');
        return null;
      })
      .finally(() => {
        if (pendingCreateRef.current === promise) {
          pendingCreateRef.current = null;
        }
      });
    pendingCreateRef.current = promise;
    return promise;
  }, []);

  const selectChat = useCallback((chat: ChatSession) => {
    setCurrentChat(chat);
  }, []);

  const openChat = useCallback(async (id: number): Promise<ChatSession | null> => {
    setError(null);
    try {
      const chat = await api.getChat(id);
      setCurrentChat(chat);
      return chat;
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Load chat failed');
      return null;
    }
  }, []);

  const patchChat = useCallback(async (
    id: number,
    fields: { title?: string; project_id?: number | null; skills?: string[] },
  ) => {
    setError(null);
    try {
      const updated = await api.updateChat(id, fields);
      setChats(prev => prev.map(item => (item.id === id ? { ...item, ...updated, messages: item.messages } : item)));
      setCurrentChat(prev => (prev && prev.id === id ? { ...prev, ...updated, messages: prev.messages ?? updated.messages } : prev));
      return updated;
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Update chat failed');
      return null;
    }
  }, []);

  const applyAttachment = useCallback((chatId: number, attachment: ChatAttachment) => {
    setCurrentChat(prev => {
      if (!prev || prev.id !== chatId) return prev;
      const current = prev.attachments || [];
      if (current.some(item => item.path === attachment.path)) return prev;
      return { ...prev, attachments: [...current, attachment] };
    });
  }, []);

  const attachPaths = useCallback(async (paths: string[], chatId?: number) => {
    if (!paths.length) return;
    setError(null);
    let chat = currentChatRef.current;
    if (chatId != null) {
      chat = { id: chatId } as ChatSession;
    } else if (pendingCreateRef.current) {
      const pending = await pendingCreateRef.current;
      if (pending) chat = pending;
    }
    const unsaved: PendingAttachment[] = paths.map(path => ({
      path,
      name: baseName(path),
      kind: 'file' as const,
    }));
    if (!chat) {
      // No conversation yet — keep them queued until the chat is created.
      setPendingAttachments(prev => {
        const merged = [...prev];
        for (const item of unsaved) {
          if (!merged.some(existing => existing.path === item.path)) merged.push(item);
        }
        return merged;
      });
      return;
    }
    for (const item of unsaved) {
      try {
        const attachment = await api.addAttachment(chat.id, item.path);
        applyAttachment(chat.id, attachment);
      } catch (e) {
        setError(e instanceof Error ? e.message : `Failed to attach ${item.path}`);
      }
    }
  }, [applyAttachment]);

  const removeAttachment = useCallback(async (attachmentId: number, path?: string) => {
    setError(null);
    if (attachmentId < 0) {
      // queued (pre-chat) attachment
      setPendingAttachments(prev => prev.filter(item => item.path !== path));
      return;
    }
    const chat = currentChatRef.current;
    if (!chat) return;
    try {
      await api.removeAttachment(chat.id, attachmentId);
      setCurrentChat(prev => {
        if (!prev || prev.id !== chat.id) return prev;
        return { ...prev, attachments: (prev.attachments || []).filter(item => item.id !== attachmentId) };
      });
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Remove attachment failed');
    }
  }, []);

  const generate = useCallback(async (options: GenerateOptions): Promise<boolean> => {
    if (abortRef.current) return false;
    const { content, parameters, systemPrompt, adapters, skills, rerun } = options;
    const appendUser = options.appendUser !== false;
    setError(null);
    setStreaming(true);
    setActivity(null);
    updateRunStatus(null);
    setInferenceMetrics(null);
    runIdRef.current = null;
    const controller = new AbortController();
    abortRef.current = controller;
    try {
      let chat = options.chatOverride ?? currentChat;
      // A New chat creation in flight wins over the still-selected old chat:
      // the user clicked New chat and expects the message to go there.
      if (!options.chatOverride && pendingCreateRef.current) {
        const pending = await pendingCreateRef.current;
        if (pending) chat = pending;
      }
      if (controller.signal.aborted) return true;
      if (!chat) {
        // Route through createChat so a concurrent New chat shares this request.
        const created = await createChat('New chat');
        if (!created) return false;
        chat = created;
        if (skills.length > 0) {
          const updated = await patchChat(chat.id, { skills });
          if (updated) chat = updated;
        }
      }
      if (controller.signal.aborted) return true;
      const chatId = chat.id;
      setStreamingChatId(chatId);

      // Flush attachments queued before the conversation existed. A rerun uses
      // the chat's already authorized attachments and never mutates them.
      const queued = pendingAttachmentsRef.current;
      if (queued.length && !rerun) {
        for (const item of queued) {
          if (controller.signal.aborted) return true;
          try {
            const attachment = await api.addAttachment(chatId, item.path);
            applyAttachment(chatId, attachment);
          } catch (e) {
            setError(e instanceof Error ? e.message : `Failed to attach ${item.path}`);
          }
        }
        setPendingAttachments([]);
      }

      const history = options.history ?? (chat.messages || []).map(message => ({ role: message.role, content: message.content }));
      const pendingUser = { role: 'user' as const, content };
      if (appendUser) {
        setCurrentChat(prev => (prev && prev.id === chatId ? {
          ...prev,
          messages: [...(prev.messages || []), pendingUser, { role: 'assistant', content: '', reasoning: '' }],
        } : prev));
      }
      let assistantContent = '';
      let assistantReasoning = '';
      let assistantPersisted = false;
      // Accumulate every delta synchronously. Only the visible transcript is batched.
      let displayStarted = false;
      let frame: number | null = null;
      const paint = () => {
        if (abortRef.current !== controller) return;
        const contentSnapshot = assistantContent;
        const reasoningSnapshot = assistantReasoning;
        setCurrentChat(prev => {
          if (!prev || prev.id !== chatId) return prev;
          // Reopening the same chat can replace the optimistic pair before a frame runs.
          if (!prev.messages || prev.messages[prev.messages.length - 2] !== pendingUser) return prev;
          const messages = [...prev.messages];
          const last = messages[messages.length - 1];
          if (!last || last.role !== 'assistant') return prev;
          messages[messages.length - 1] = { ...last, content: contentSnapshot, reasoning: reasoningSnapshot };
          return { ...prev, messages };
        });
      };

      const flushDisplay = () => {
        if (frame === null) return;
        cancelAnimationFrame(frame);
        frame = null;
        paint();
      };
      flushDisplayRef.current = flushDisplay;

      const publishDelta = () => {
        if (!displayStarted || typeof requestAnimationFrame === 'undefined') {
          displayStarted = true;
          paint();
        } else if (frame === null) {
          const id = requestAnimationFrame(() => {
            if (frame !== id) return;
            frame = null;
            paint();
          });
          frame = id;
        }
      };

      const persistAssistant = async () => {
        if ((assistantContent || assistantReasoning) && !assistantPersisted) {
          await api.appendMessage(chatId, 'assistant', assistantContent, assistantReasoning);
          assistantPersisted = true;
        }
      };
      const refreshChat = async () => {
        const refreshed = await api.getChat(chatId);
        // Only refresh the selected chat if the user is still viewing it.
        setCurrentChat(prev => (prev && prev.id === chatId ? refreshed : prev));
        return refreshed;
      };

      let metricsCommitted = false;
      let metricsInvalid = false;
      let firstAnswerSeen = false;
      let firstAnswerMs: number | null = null;
      let terminalTelemetry: InferenceRunTelemetry | null = null;

      try {
        if (appendUser) await api.appendMessage(chatId, 'user', content);
        const streamRequestedAt = performance.now();
        const response = await api.chatStream({
          message: content,
          system_prompt: systemPrompt,
          history,
          parameters,
          adapters,
          chat_id: chatId,
          skills,
          ...(rerun ? { rerun_from_message_id: rerun.fromMessageId, expected_transcript_version: rerun.expectedVersion } : {}),
        }, controller.signal);
        const reader = response.body?.getReader();
        const decoder = new TextDecoder();
        let buffer = '';
        let rerunOutcome: boolean | null = null;

        const handleEvent = (rawEvent: string) => {
          const lines = rawEvent.split('\n');
          const eventLine = lines.find(line => line.startsWith('event:'));
          const eventType = eventLine ? eventLine.slice(6).trim() : 'message';
          const dataText = lines
            .filter(line => line.startsWith('data:'))
            .map(line => line.slice(5).trimStart())
            .join('\n');
          if (!dataText) return;
          const data = JSON.parse(dataText) as ChatStreamEvent;
          if (!data || typeof data !== 'object') throw new Error('Invalid streaming response');
          if (eventType === 'error') {
            flushDisplay();
            metricsInvalid = true;
            setInferenceMetrics(null);
            setError(data.detail || 'Streaming failed');
            return;
          }
          // After the final status the only valid event is the done marker.
          const unexpectedAfterStatus = terminalTelemetry !== null && (
            data.done !== true || data.run_status !== undefined ||
            data.token !== undefined || data.reasoning !== undefined
          );
          if (metricsCommitted || unexpectedAfterStatus || controller.signal.aborted || data.rerun_committed === false) {
            metricsInvalid = true;
            setInferenceMetrics(null);
          }
          if (data.rerun_committed !== undefined) rerunOutcome = data.rerun_committed;
          if (data.run_id !== undefined) runIdRef.current = data.run_id;
          if (data.activity) setActivity(data.activity);
          if (data.tool_call) setActivity(`Tool: ${data.tool_call.name}`);
          if (data.tool_result) setActivity(`Tool result: ${data.tool_result.name}`);
          if (data.run_status) {
            updateRunStatus(data.run_status);
            if (data.run_status === 'completed') {
              terminalTelemetry = data;
            } else if (['partial', 'blocked', 'failed', 'cancelled', 'error', 'aborted'].includes(data.run_status)) {
              metricsInvalid = true;
              setInferenceMetrics(null);
            }
          }
          // Measure the first visible answer token only; reasoning and blank tokens do not start the clock.
          if (!firstAnswerSeen && !metricsInvalid && !metricsCommitted && typeof data.token === 'string' && /\S/.test(data.token)) {
            firstAnswerSeen = true;
            const elapsed = performance.now() - streamRequestedAt;
            firstAnswerMs = Number.isFinite(elapsed) ? Math.max(0, elapsed) : null;
            if (firstAnswerMs !== null) setInferenceMetrics(liveInferenceMetrics(chatId, firstAnswerMs));
          }
          if (appendUser) {
            if (data.reasoning) assistantReasoning += data.reasoning;
            if (data.token) assistantContent += data.token;
            if (data.reasoning || data.token) publishDelta();
          }
          if (data.done === true) {
            if (!metricsInvalid && terminalTelemetry) {
              metricsCommitted = true;
              setInferenceMetrics(completedInferenceMetrics(chatId, firstAnswerMs, terminalTelemetry));
            } else {
              metricsInvalid = true;
              setInferenceMetrics(null);
            }
          }
        };

        const drainEvents = (flush = false) => {
          buffer = buffer.replace(/\r\n/g, '\n');
          let boundary = buffer.indexOf('\n\n');
          while (boundary >= 0) {
            const rawEvent = buffer.slice(0, boundary);
            buffer = buffer.slice(boundary + 2);
            handleEvent(rawEvent);
            boundary = buffer.indexOf('\n\n');
          }
          if (flush && buffer.trim()) {
            const remaining = buffer;
            buffer = '';
            handleEvent(remaining);
          }
        };

        if (reader) {
          while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            buffer += decoder.decode(value, { stream: true });
            drainEvents();
          }
          buffer += decoder.decode();
          drainEvents(true);
        }
        flushDisplay();
        // A stream that ends without done:true + run_status completed has no completed metrics.
        if (!metricsCommitted) setInferenceMetrics(null);
        if (appendUser) {
          await persistAssistant();
          await refreshChat();
        } else {
          if (rerunOutcome === false) {
            setError(prev => prev || 'Rerun did not complete; original response preserved');
          }
          await refreshChat();
        }
      } catch (e) {
        flushDisplay();
        metricsInvalid = true;
        setInferenceMetrics(null);
        const aborted = controller.signal.aborted || (e instanceof Error && e.name === 'AbortError');
        if (aborted) {
          if (!runStatusRef.current) updateRunStatus('cancelled');
          if (appendUser) {
            try {
              await persistAssistant();
              await refreshChat();
            } catch (persistError) {
              setError(persistError instanceof Error ? persistError.message : 'Failed to save partial answer');
              return false;
            }
          } else {
            // A rerun never mutates the client transcript; resync in case the
            // server committed just before the abort reached it.
            try {
              await refreshChat();
            } catch {
              // Keep the original transcript displayed if refresh fails.
            }
          }
          return true;
        }
        if (rerun) {
          try {
            await refreshChat();
          } catch {
            // Keep the visible transcript if the server is still unavailable.
          }
        }
        setError(e instanceof Error ? e.message : 'Send message failed');
        return false;
      }
      return true;
    } finally {
      flushDisplayRef.current = null;
      if (abortRef.current === controller) abortRef.current = null;
      setStreaming(false);
      setStreamingChatId(null);
      setActivity(null);
    }
  }, [currentChat, createChat, patchChat, applyAttachment, updateRunStatus]);

  const sendMessage = useCallback(async (
    content: string,
    parameters: InferenceParameters,
    systemPrompt: string,
    adapters: ChatAdapterSelection[] = [],
    skills: string[] = [],
  ): Promise<boolean> => generate({ content, parameters, systemPrompt, adapters, skills }), [generate]);

  const rerunMessage = useCallback(async (
    assistantMessageId: number,
    parameters: InferenceParameters,
    systemPrompt: string,
    adapters: ChatAdapterSelection[] = [],
    skills: string[] = [],
  ): Promise<boolean> => {
    if (abortRef.current) return false;
    const chat = currentChatRef.current;
    if (!chat) return false;
    const messages = chat.messages || [];
    const assistantIndex = messages.findIndex(message => message.id === assistantMessageId);
    if (assistantIndex < 0) return false;
    let userIndex = assistantIndex - 1;
    while (userIndex >= 0 && messages[userIndex].role !== 'user') userIndex -= 1;
    if (userIndex < 0) return false;
    const userMessage = messages[userIndex];
    return generate({
      content: userMessage.content,
      parameters,
      systemPrompt,
      adapters,
      skills,
      chatOverride: chat,
      history: messages.slice(0, userIndex).map(message => ({ role: message.role, content: message.content })),
      appendUser: false,
      rerun: { fromMessageId: assistantMessageId, expectedVersion: chat.transcript_version ?? 0 },
    });
  }, [generate]);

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
    streamingChatId,
    activity,
    runStatus,
    inferenceMetrics,
    pendingAttachments,
    fetchChats,
    createChat,
    selectChat,
    openChat,
    sendMessage,
    rerunMessage,
    stopStreaming,
    deleteChat,
    exportChat,
    importChat,
    patchChat,
    attachPaths,
    removeAttachment,
  };
}
