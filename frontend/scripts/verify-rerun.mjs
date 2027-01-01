/**
 * Mocked-state verification for non-destructive chat reruns.
 * No backend, network, or model files are used.
 * Run: node scripts/verify-rerun.mjs
 */
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { build } from 'esbuild';
import { verifyChatIsolation } from './verify-chat-security.mjs';

const hookRuntime = {
  states: [],
  refs: [],
  index: 0,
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
  useCallback(fn) {
    this.index++;
    return fn;
  },
  reset() {
    this.states = [];
    this.refs = [];
    this.index = 0;
  },
};
globalThis.__hookRuntime = hookRuntime;

const animationFrames = new Map();
let nextAnimationFrameId = 1;
const cancelledFrames = [];
globalThis.requestAnimationFrame = callback => {
  const id = nextAnimationFrameId++;
  animationFrames.set(id, callback);
  return id;
};
globalThis.cancelAnimationFrame = id => {
  if (animationFrames.delete(id)) cancelledFrames.push(id);
};
const pendingFrames = () => [...animationFrames.keys()];
const runFrame = (id = pendingFrames()[0]) => {
  const callback = animationFrames.get(id);
  if (!callback) throw new Error(`No pending animation frame ${id}`);
  animationFrames.delete(id);
  callback(0);
};
const peekNextFrame = () => {
  const id = pendingFrames()[0];
  assert.ok(id, 'expected a pending animation frame');
  return { id, callback: animationFrames.get(id) };
};
const resetFrames = () => {
  animationFrames.clear();
  cancelledFrames.length = 0;
};

const bundled = await build({
  entryPoints: ['src/hooks/useChat.ts'],
  bundle: true,
  format: 'esm',
  platform: 'node',
  write: false,
  logLevel: 'silent',
  plugins: [
    {
      name: 'react-hook-stub',
      setup(plugin) {
        plugin.onResolve({ filter: /^react$/ }, () => ({ path: 'react-stub', namespace: 'stub' }));
        plugin.onLoad({ filter: /.*/, namespace: 'stub' }, () => ({
          contents: `
            export const useState = (...args) => globalThis.__hookRuntime.useState(...args);
            export const useRef = (...args) => globalThis.__hookRuntime.useRef(...args);
            export const useCallback = (...args) => globalThis.__hookRuntime.useCallback(...args);
          `,
          loader: 'js',
        }));
      },
    },
  ],
});
const { useChat } = await import(
  `data:text/javascript;base64,${Buffer.from(bundled.outputFiles[0].text).toString('base64')}`
);

const sse = (...events) => events.map(event => `data: ${JSON.stringify(event)}\n\n`).join('');
const errorEvent = detail => `event: error\ndata: ${JSON.stringify({ detail })}\n\n`;

const ORIGINAL = {
  id: 1,
  title: 'Rerun chat',
  skills: ['concise-answers'],
  transcript_version: 3,
  attachments: [{ id: 9, path: '/work/note.txt', kind: 'file', name: 'note.txt' }],
  messages: [
    { id: 1, role: 'user', content: 'first question' },
    { id: 2, role: 'assistant', content: 'FIRST', reasoning: 'FIRST-REASONING' },
    { id: 3, role: 'user', content: 'second question' },
    { id: 4, role: 'assistant', content: 'ORIGINAL', reasoning: 'ORIGINAL-REASONING' },
    { id: 5, role: 'user', content: 'future question' },
    { id: 6, role: 'assistant', content: 'FUTURE', reasoning: 'FUTURE-REASONING' },
  ],
};
const PARAMS = { n_ctx: 4096, temperature: 0.2 };
const clone = value => JSON.parse(JSON.stringify(value));
const tick = () => new Promise(resolve => setImmediate(resolve));

function controlledStream() {
  const encoder = new TextEncoder();
  let controller;
  let ended = false;
  const stream = new ReadableStream({
    start(next) { controller = next; },
  });
  return {
    response: new Response(stream, { status: 200 }),
    push(...events) {
      if (ended) throw new Error('stream already ended');
      controller.enqueue(encoder.encode(sse(...events)));
    },
    pushRaw(text) {
      if (ended) throw new Error('stream already ended');
      controller.enqueue(encoder.encode(text));
    },
    close() {
      if (ended) return;
      ended = true;
      controller.close();
    },
    fail(error) {
      if (ended) return;
      ended = true;
      controller.error(error);
    },
  };
}

function startChat(initialChat) {
  hookRuntime.reset();
  resetFrames();
  const initial = useChat();
  assert.equal(initial.currentChat, null);
  hookRuntime.states[1] = clone(initialChat); // currentChat state slot
  // Re-invoke useChat on reads so state updates from async callbacks are visible.
  return new Proxy({}, {
    get(_target, prop) {
      hookRuntime.index = 0;
      return useChat()[prop];
    },
  });
}

function installFetch(handler) {
  const calls = [];
  globalThis.fetch = async (url, options = {}) => {
    calls.push({ url, options });
    return handler(url, options, calls);
  };
  return calls;
}

const passed = [];
function check(name, fn) {
  return Promise.resolve().then(fn).then(() => {
    passed.push(name);
    console.log(`PASS ${name}`);
  });
}

await check('409 rejection preserves original messages and never calls DELETE', async () => {
  let current = clone(ORIGINAL);
  const calls = installFetch((url, options) => {
    if (options.method === 'DELETE') throw new Error('DELETE must not be called by rerun');
    if (url.endsWith('/api/chat/stream')) {
      return Response.json({ detail: 'No model is loaded' }, { status: 409 });
    }
    if (url.endsWith('/api/chats/1')) return Response.json(current);
    throw new Error(`unexpected request ${options.method} ${url}`);
  });
  const session = startChat(current);
  const ok = await session.rerunMessage(4, PARAMS, 'SYS', [], ['concise-answers']);

  assert.equal(ok, false);
  assert.match(session.error, /No model is loaded/);
  assert.deepEqual(session.currentChat.messages, current.messages);
  assert.equal(session.currentChat.transcript_version, 3);
  assert.equal(session.streaming, false);
  assert.equal(calls.filter(call => call.options.method === 'DELETE').length, 0);
  const streamCall = calls.find(call => call.url.endsWith('/api/chat/stream'));
  assert.ok(streamCall);
  const payload = JSON.parse(streamCall.options.body);
  assert.equal(payload.rerun_from_message_id, 4);
  assert.equal(payload.expected_transcript_version, 3);
  assert.equal(payload.message, 'second question');
  assert.equal(payload.chat_id, 1);
  assert.deepEqual(payload.skills, ['concise-answers']);
  assert.equal(payload.appendUser, undefined);
});

await check('one operation reservation blocks competing send and rerun', async () => {
  let release;
  const gate = new Promise(resolve => { release = resolve; });
  let current = clone(ORIGINAL);
  const calls = installFetch(async (url, options) => {
    if (url.endsWith('/api/chat/stream')) {
      await gate;
      return new Response(errorEvent('Streaming failed') + sse(
        { rerun_committed: false }, { run_status: 'failed' }, { done: true }
      ), { status: 200 });
    }
    if (url.endsWith('/api/chats/1')) return Response.json(current);
    throw new Error(`unexpected request ${options.method} ${url}`);
  });
  const session = startChat(current);
  const pending = session.rerunMessage(4, PARAMS, 'SYS');
  assert.equal(session.streaming, true);
  assert.equal(await session.sendMessage('new message', PARAMS, 'SYS'), false);
  assert.equal(await session.rerunMessage(6, PARAMS, 'SYS'), false);
  release();
  assert.equal(await pending, true);
  assert.equal(session.streaming, false);
  assert.match(session.error, /Streaming failed/);
  assert.deepEqual(session.currentChat.messages, current.messages);
  assert.equal(calls.filter(call => call.url.endsWith('/api/chat/stream')).length, 1);
  assert.equal(calls.filter(call => call.options.method === 'DELETE').length, 0);
});

await check('successful rerun refreshes from committed server state', async () => {
  const replaced = {
    ...clone(ORIGINAL),
    transcript_version: 4,
    messages: ORIGINAL.messages.slice(0, 3).concat([
      { id: 7, role: 'assistant', content: 'REPLACEMENT', reasoning: 'REPLACEMENT-REASONING' },
    ]),
  };
  const calls = installFetch((url, options) => {
    if (options.method === 'DELETE') throw new Error('DELETE must not be called by rerun');
    if (url.endsWith('/api/chat/stream')) {
      return new Response(sse(
        { token: 'REPLACEMENT' },
        { rerun_committed: true, message_id: 7, transcript_version: 4 },
        { run_status: 'completed' },
        { done: true }
      ), { status: 200 });
    }
    if (url.endsWith('/api/chats/1')) return Response.json(replaced);
    throw new Error(`unexpected request ${options.method} ${url}`);
  });
  const session = startChat(ORIGINAL);
  const ok = await session.rerunMessage(4, PARAMS, 'SYS');

  assert.equal(ok, true);
  assert.equal(session.error, null);
  assert.equal(session.streaming, false);
  assert.deepEqual(session.currentChat.messages, replaced.messages);
  assert.equal(session.currentChat.transcript_version, 4);
  assert.equal(calls.filter(call => call.options.method === 'DELETE').length, 0);
});

await check('stopStreaming aborts rerun without deleting original', async () => {
  let signal;
  let resolveStream;
  const gate = new Promise(resolve => { resolveStream = resolve; });
  const calls = installFetch(async (url, options) => {
    if (url.endsWith('/api/chat/stream')) {
      signal = options.signal;
      await gate;
      return Response.json({ detail: 'cancelled' }, { status: 499 });
    }
    if (url.endsWith('/api/chats/1')) return Response.json(ORIGINAL);
    throw new Error(`unexpected request ${options.method} ${url}`);
  });
  const session = startChat(ORIGINAL);
  const pending = session.rerunMessage(4, PARAMS, 'SYS');
  assert.equal(session.streaming, true);
  session.stopStreaming();
  assert.equal(signal.aborted, true);
  resolveStream();
  await pending;
  assert.equal(session.streaming, false);
  assert.deepEqual(session.currentChat.messages, ORIGINAL.messages);
  assert.equal(calls.filter(call => call.options.method === 'DELETE').length, 0);
});

await check('normal send still appends user and persists assistant', async () => {
  const refreshed = {
    ...clone(ORIGINAL),
    transcript_version: 4,
    messages: [...ORIGINAL.messages, { id: 7, role: 'user', content: 'hello' }, { id: 8, role: 'assistant', content: 'NEW' }],
  };
  const calls = installFetch((url, options) => {
    if (url.endsWith('/api/chats/1/messages')) return Response.json(ORIGINAL);
    if (url.endsWith('/api/chat/stream')) {
      return new Response(sse({ token: 'NEW' }, { run_status: 'completed' }, { done: true }), { status: 200 });
    }
    if (url.endsWith('/api/chats/1')) return Response.json(refreshed);
    throw new Error(`unexpected request ${options.method} ${url}`);
  });
  const session = startChat(ORIGINAL);
  const ok = await session.sendMessage('hello', PARAMS, 'SYS');
  assert.equal(ok, true);
  const payload = JSON.parse(calls.find(call => call.url.endsWith('/api/chat/stream')).options.body);
  assert.equal(payload.rerun_from_message_id, undefined);
  assert.equal(payload.expected_transcript_version, undefined);
  assert.equal(payload.message, 'hello');
  assert.equal(calls.filter(call => call.url.endsWith('/api/chats/1/messages') && call.options.method === 'POST').length, 2);
  assert.deepEqual(session.currentChat.messages, refreshed.messages);
});

await check('ordinary send paints first delta immediately and coalesces later deltas', async () => {
  const stream = controlledStream();
  const burst = 'x'.repeat(1000);
  const committed = {
    ...clone(ORIGINAL),
    transcript_version: 4,
    messages: [...ORIGINAL.messages,
      { id: 7, role: 'user', content: 'hello' },
      { id: 8, role: 'assistant', content: 'ABC' + burst + 'D', reasoning: 'RSTU' },
    ],
  };
  const calls = installFetch((url, options) => {
    if (url.endsWith('/api/chats/1/messages') && options.method === 'POST') return Response.json(ORIGINAL);
    if (url.endsWith('/api/chat/stream')) return stream.response;
    if (url.endsWith('/api/chats/1')) return Response.json(committed);
    throw new Error(`unexpected request ${options.method} ${url}`);
  });
  const session = startChat(ORIGINAL);
  const pending = session.sendMessage('hello', PARAMS, 'SYS');
  await tick();

  stream.push({ run_status: 'running' }, { token: 'A', reasoning: 'R' });
  await tick();
  let visible = session.currentChat.messages.at(-1);
  assert.equal(visible.content, 'A');
  assert.equal(visible.reasoning, 'R');
  assert.equal(session.runStatus, 'running');
  assert.equal(pendingFrames().length, 0);

  stream.push({ token: 'B' }, { token: 'C', reasoning: 'S' }, { reasoning: 'T' });
  await tick();
  visible = session.currentChat.messages.at(-1);
  assert.equal(visible.content, 'A');
  assert.equal(visible.reasoning, 'R');
  assert.equal(pendingFrames().length, 1);
  runFrame();
  visible = session.currentChat.messages.at(-1);
  assert.equal(visible.content, 'ABC');
  assert.equal(visible.reasoning, 'RST');
  assert.equal(pendingFrames().length, 0);

  stream.push(...Array.from(burst, token => ({ token })));
  await tick();
  assert.equal(pendingFrames().length, 1);
  stream.push({ token: 'D' }, { reasoning: 'U' });
  await tick();
  assert.equal(session.currentChat.messages.at(-1).content, 'ABC');
  assert.equal(pendingFrames().length, 1);
  stream.close();
  assert.equal(await pending, true);

  visible = session.currentChat.messages.at(-1);
  assert.equal(visible.content, 'ABC' + burst + 'D');
  assert.equal(visible.reasoning, 'RSTU');
  assert.equal(pendingFrames().length, 0);
  assert.equal(cancelledFrames.length, 1);
  const saved = JSON.parse(calls.filter(call => call.url.endsWith('/api/chats/1/messages') && call.options.method === 'POST').at(-1).options.body);
  assert.equal(saved.content, 'ABC' + burst + 'D');
  assert.equal(saved.reasoning, 'RSTU');
  assert.equal(session.streaming, false);
});

await check('EOF flush updates UI before save and refresh and ignores stale frames', async () => {
  const stream = controlledStream();
  const committed = {
    ...clone(ORIGINAL),
    transcript_version: 4,
    messages: [...ORIGINAL.messages,
      { id: 7, role: 'user', content: 'hello' },
      { id: 8, role: 'assistant', content: 'AB-SERVER', reasoning: 'R-SERVER' },
    ],
  };
  let session;
  let saveBody;
  let uiAtSave;
  let framesAtSave;
  let uiAtRefresh;
  let framesAtRefresh;
  installFetch((url, options) => {
    if (url.endsWith('/api/chats/1/messages') && options.method === 'POST') {
      const body = JSON.parse(options.body);
      if (body.role === 'assistant') {
        saveBody = body;
        uiAtSave = session.currentChat.messages.at(-1);
        framesAtSave = pendingFrames();
      }
      return Response.json(ORIGINAL);
    }
    if (url.endsWith('/api/chat/stream')) return stream.response;
    if (url.endsWith('/api/chats/1')) {
      uiAtRefresh = session.currentChat.messages.at(-1);
      framesAtRefresh = pendingFrames();
      return Response.json(committed);
    }
    throw new Error(`unexpected request ${options.method} ${url}`);
  });
  session = startChat(ORIGINAL);
  const pending = session.sendMessage('hello', PARAMS, 'SYS');
  await tick();

  stream.push({ token: 'A' });
  await tick();
  assert.equal(session.currentChat.messages.at(-1).content, 'A');
  stream.push({ token: 'B', reasoning: 'Q' });
  await tick();
  assert.equal(session.currentChat.messages.at(-1).content, 'A');
  assert.equal(session.currentChat.messages.at(-1).reasoning, '');
  assert.equal(pendingFrames().length, 1);
  const stale = peekNextFrame();

  stream.close();
  assert.equal(await pending, true);
  assert.equal(saveBody.content, 'AB');
  assert.equal(saveBody.reasoning, 'Q');
  assert.equal(uiAtSave.content, 'AB');
  assert.equal(uiAtSave.reasoning, 'Q');
  assert.deepEqual(framesAtSave, []);
  assert.equal(uiAtRefresh.content, 'AB');
  assert.equal(uiAtRefresh.reasoning, 'Q');
  assert.deepEqual(framesAtRefresh, []);
  assert.ok(cancelledFrames.includes(stale.id));
  assert.equal(pendingFrames().length, 0);
  assert.equal(session.currentChat.messages.at(-1).content, 'AB-SERVER');
  assert.equal(session.currentChat.messages.at(-1).reasoning, 'R-SERVER');

  stale.callback(0);
  assert.equal(session.currentChat.messages.at(-1).content, 'AB-SERVER');
  assert.equal(session.streaming, false);
});

await check('stopStreaming flushes pending delta before abort, save, and refresh', async () => {
  const stream = controlledStream();
  const committed = {
    ...clone(ORIGINAL),
    transcript_version: 4,
    messages: [...ORIGINAL.messages,
      { id: 7, role: 'user', content: 'hello' },
      { id: 8, role: 'assistant', content: 'AB-PARTIAL', reasoning: 'Q-PARTIAL' },
    ],
  };
  let session;
  let streamSignal;
  let saveBody;
  let uiAtSave;
  let framesAtSave;
  let uiAtRefresh;
  let framesAtRefresh;
  const calls = installFetch((url, options) => {
    if (url.endsWith('/api/chats/1/messages') && options.method === 'POST') {
      const body = JSON.parse(options.body);
      if (body.role === 'assistant') {
        saveBody = body;
        uiAtSave = session.currentChat.messages.at(-1);
        framesAtSave = pendingFrames();
      }
      return Response.json(ORIGINAL);
    }
    if (url.endsWith('/api/chat/stream')) {
      streamSignal = options.signal;
      options.signal.addEventListener('abort', () => {
        stream.fail(Object.assign(new Error('Aborted'), { name: 'AbortError' }));
      }, { once: true });
      return stream.response;
    }
    if (url.endsWith('/api/chats/1')) {
      uiAtRefresh = session.currentChat.messages.at(-1);
      framesAtRefresh = pendingFrames();
      return Response.json(committed);
    }
    throw new Error(`unexpected request ${options.method} ${url}`);
  });
  session = startChat(ORIGINAL);
  const pending = session.sendMessage('hello', PARAMS, 'SYS');
  await tick();

  stream.push({ token: 'A' });
  await tick();
  stream.push({ token: 'B', reasoning: 'Q' });
  await tick();
  assert.equal(session.currentChat.messages.at(-1).content, 'A');
  const stale = peekNextFrame();

  session.stopStreaming();
  assert.equal(session.currentChat.messages.at(-1).content, 'AB');
  assert.equal(session.currentChat.messages.at(-1).reasoning, 'Q');
  assert.equal(pendingFrames().length, 0);
  assert.ok(cancelledFrames.includes(stale.id));
  assert.equal(streamSignal.aborted, true);
  assert.equal(session.runStatus, 'cancelled');

  assert.equal(await pending, true);
  assert.equal(saveBody.content, 'AB');
  assert.equal(saveBody.reasoning, 'Q');
  assert.equal(uiAtSave.content, 'AB');
  assert.equal(uiAtSave.reasoning, 'Q');
  assert.deepEqual(framesAtSave, []);
  assert.equal(uiAtRefresh.content, 'AB');
  assert.equal(uiAtRefresh.reasoning, 'Q');
  assert.deepEqual(framesAtRefresh, []);
  assert.equal(calls.filter(call => call.url.endsWith('/api/chats/1/messages')).length, 2);
  assert.equal(session.currentChat.messages.at(-1).content, 'AB-PARTIAL');
  assert.equal(session.runStatus, 'cancelled');
  assert.equal(session.streaming, false);

  stale.callback(0);
  assert.equal(session.currentChat.messages.at(-1).content, 'AB-PARTIAL');
});

await check('stream failure flushes pending delta before setting error and cancels frame', async () => {
  const stream = controlledStream();
  let session;
  const calls = installFetch((url, options) => {
    if (url.endsWith('/api/chats/1/messages') && options.method === 'POST') return Response.json(ORIGINAL);
    if (url.endsWith('/api/chat/stream')) return stream.response;
    throw new Error(`unexpected request ${options.method} ${url}`);
  });
  session = startChat(ORIGINAL);
  const pending = session.sendMessage('hello', PARAMS, 'SYS');
  await tick();

  stream.push({ token: 'A' });
  await tick();
  stream.push({ token: 'B', reasoning: 'Q' });
  await tick();
  assert.equal(session.currentChat.messages.at(-1).content, 'A');
  const stale = peekNextFrame();

  stream.fail(new Error('stream exploded'));
  assert.equal(await pending, false);
  assert.match(session.error, /stream exploded/);
  assert.equal(session.currentChat.messages.at(-1).content, 'AB');
  assert.equal(session.currentChat.messages.at(-1).reasoning, 'Q');
  assert.equal(pendingFrames().length, 0);
  assert.ok(cancelledFrames.includes(stale.id));
  assert.equal(calls.filter(call => call.url.endsWith('/api/chats/1/messages')).length, 1);
  assert.equal(session.streaming, false);

  stale.callback(0);
  assert.equal(session.currentChat.messages.at(-1).content, 'AB');
});

await check('SSE error event flushes pending delta before error while preserving EOF save', async () => {
  const stream = controlledStream();
  const committed = {
    ...clone(ORIGINAL),
    transcript_version: 4,
    messages: [...ORIGINAL.messages,
      { id: 7, role: 'user', content: 'hello' },
      { id: 8, role: 'assistant', content: 'AB', reasoning: 'Q' },
    ],
  };
  let session;
  let saveBody;
  const calls = installFetch((url, options) => {
    if (url.endsWith('/api/chats/1/messages') && options.method === 'POST') {
      const body = JSON.parse(options.body);
      if (body.role === 'assistant') saveBody = body;
      return Response.json(ORIGINAL);
    }
    if (url.endsWith('/api/chat/stream')) return stream.response;
    if (url.endsWith('/api/chats/1')) return Response.json(committed);
    throw new Error(`unexpected request ${options.method} ${url}`);
  });
  session = startChat(ORIGINAL);
  const pending = session.sendMessage('hello', PARAMS, 'SYS');
  await tick();

  stream.push({ token: 'A' });
  await tick();
  stream.push({ token: 'B', reasoning: 'Q' });
  await tick();
  const stale = peekNextFrame();
  stream.pushRaw(errorEvent('SSE exploded'));
  await tick();
  assert.equal(session.error, 'SSE exploded');
  assert.equal(session.currentChat.messages.at(-1).content, 'AB');
  assert.equal(session.currentChat.messages.at(-1).reasoning, 'Q');
  assert.equal(pendingFrames().length, 0);
  assert.ok(cancelledFrames.includes(stale.id));
  assert.equal(calls.filter(call => call.url.endsWith('/api/chats/1/messages')).length, 1);

  stream.close();
  assert.equal(await pending, true);
  assert.equal(saveBody.content, 'AB');
  assert.equal(saveBody.reasoning, 'Q');
  assert.equal(session.error, 'SSE exploded');
  assert.equal(session.currentChat.messages.at(-1).content, 'AB');
  assert.equal(session.streaming, false);
});

await check('rerun streams tokens and reasoning without frames or transient transcript edits', async () => {
  const stream = controlledStream();
  const replaced = {
    ...clone(ORIGINAL),
    transcript_version: 4,
    messages: ORIGINAL.messages.slice(0, 3).concat([
      { id: 7, role: 'assistant', content: 'REPLACEMENT', reasoning: 'REPLACEMENT-REASONING' },
    ]),
  };
  const calls = installFetch((url, options) => {
    if (options.method === 'DELETE') throw new Error('DELETE must not be called by rerun');
    if (url.endsWith('/api/chat/stream')) return stream.response;
    if (url.endsWith('/api/chats/1')) return Response.json(replaced);
    throw new Error(`unexpected request ${options.method} ${url}`);
  });
  const session = startChat(ORIGINAL);
  const pending = session.rerunMessage(4, PARAMS, 'SYS');
  await tick();

  stream.push({ run_status: 'running' }, { token: 'RE' }, { reasoning: 'NEW-' }, { token: 'PL' });
  await tick();
  assert.equal(pendingFrames().length, 0);
  assert.equal(session.runStatus, 'running');
  assert.deepEqual(session.currentChat.messages, ORIGINAL.messages);

  stream.close();
  assert.equal(await pending, true);
  assert.equal(pendingFrames().length, 0);
  assert.equal(cancelledFrames.length, 0);
  assert.equal(session.error, null);
  assert.deepEqual(session.currentChat.messages, replaced.messages);
  assert.equal(calls.filter(call => call.url.endsWith('/api/chats/1/messages')).length, 0);
  assert.equal(session.streaming, false);
});

function installPerformanceClock() {
  const original = performance.now;
  let current = 0;
  let calls = 0;
  performance.now = () => {
    calls += 1;
    return current;
  };
  return {
    set(value) { current = value; },
    calls() { return calls; },
    restore() { performance.now = original; },
  };
}

await check('inference diagnostics time first nonblank answer and derive rates without per-token work', async () => {
  const clock = installPerformanceClock();
  try {
    const stream = controlledStream();
    const committed = {
      ...clone(ORIGINAL),
      transcript_version: 4,
      messages: [...ORIGINAL.messages,
        { id: 7, role: 'user', content: 'hello' },
        { id: 8, role: 'assistant', content: 'Hello there!', reasoning: 'thinking' },
      ],
    };
    installFetch((url, options) => {
      if (url.endsWith('/api/chats/1/messages') && options.method === 'POST') return Response.json(ORIGINAL);
      if (url.endsWith('/api/chat/stream')) return stream.response;
      if (url.endsWith('/api/chats/1')) return Response.json(committed);
      throw new Error(`unexpected request ${options.method} ${url}`);
    });
    const session = startChat(ORIGINAL);
    clock.set(100);
    const pending = session.sendMessage('hello', PARAMS, 'SYS');
    await tick();
    assert.equal(clock.calls(), 1);

    clock.set(120);
    stream.push({ run_status: 'running' }, { reasoning: 'thinking' }, { token: '  \n\t' }, { token: '' });
    await tick();
    assert.equal(session.inferenceMetrics, null);
    assert.equal(clock.calls(), 1);

    clock.set(137);
    stream.push({ token: 'Hello' });
    await tick();
    const live = session.inferenceMetrics;
    assert.ok(live);
    assert.equal(live.chatId, 1);
    assert.equal(live.firstAnswerMs, 37);
    assert.equal(live.completed, false);
    assert.equal(live.promptTokens, null);
    assert.equal(live.predictedPerSecond, null);
    assert.equal(clock.calls(), 2);

    clock.set(999);
    stream.push({ token: ' there' }, { token: '!' }, { reasoning: 'more' });
    await tick();
    assert.equal(session.inferenceMetrics, live);
    assert.equal(clock.calls(), 2);

    stream.push({
      run_status: 'completed',
      prompt_tokens: 123,
      context_budget: 4096,
      timings: {
        predicted_per_second: 0,
        predicted_n: 10,
        predicted_ms: 500,
        prompt_per_second: 'invalid',
        prompt_n: 6,
        prompt_ms: 250,
      },
    });
    await tick();
    assert.equal(session.inferenceMetrics, live);
    assert.equal(session.inferenceMetrics.completed, false);
    assert.equal(session.inferenceMetrics.promptTokens, null);

    stream.push({ done: true });
    await tick();
    const done = session.inferenceMetrics;
    assert.equal(done.completed, true);
    assert.equal(done.chatId, 1);
    assert.equal(done.firstAnswerMs, 37);
    assert.equal(done.promptTokens, 123);
    assert.equal(done.contextBudget, 4096);
    assert.equal(done.predictedPerSecond, 20);
    assert.equal(done.promptPerSecond, 24);

    stream.close();
    assert.equal(await pending, true);
    assert.deepEqual(session.inferenceMetrics, done);
  } finally {
    clock.restore();
  }
});

await check('completed diagnostics require done:true and completed status and prefer valid provider rates', async () => {
  const clock = installPerformanceClock();
  try {
    const stream = controlledStream();
    installFetch((url, options) => {
      if (url.endsWith('/api/chats/1/messages') && options.method === 'POST') return Response.json(ORIGINAL);
      if (url.endsWith('/api/chat/stream')) return stream.response;
      if (url.endsWith('/api/chats/1')) return Response.json(ORIGINAL);
      throw new Error(`unexpected request ${options.method} ${url}`);
    });
    const session = startChat(ORIGINAL);
    clock.set(40);
    const pending = session.sendMessage('hello', PARAMS, 'SYS');
    await tick();

    clock.set(65);
    stream.push({ token: 'A' });
    await tick();
    assert.equal(session.inferenceMetrics?.firstAnswerMs, 25);
    assert.equal(session.inferenceMetrics.completed, false);
    assert.equal(session.inferenceMetrics.promptTokens, null);

    stream.push({
      run_status: 'completed',
      prompt_tokens: 77,
      context_budget: 2048,
      timings: {
        predicted_per_second: 12.5,
        predicted_n: 10,
        predicted_ms: 1000,
        prompt_per_second: 'fast',
        prompt_n: 5,
        prompt_ms: 0,
      },
    }, { done: true });
    await tick();
    const metrics = session.inferenceMetrics;
    assert.equal(metrics.completed, true);
    assert.equal(metrics.firstAnswerMs, 25);
    assert.equal(metrics.promptTokens, 77);
    assert.equal(metrics.contextBudget, 2048);
    assert.equal(metrics.predictedPerSecond, 12.5);
    assert.equal(metrics.promptPerSecond, null);

    stream.close();
    assert.equal(await pending, true);
  } finally {
    clock.restore();
  }
});

await check('incomplete or out-of-order terminal events discard diagnostics', async () => {
  const status = { run_status: 'completed', prompt_tokens: 10 };
  const done = { done: true };
  for (const ending of [[status], [done, status], [status, done, done], [status, status, done],
                        [status, { token: 'late' }, done], [{ rerun_committed: false }, status, done]]) {
    const stream = controlledStream();
    installFetch(url => url.endsWith('/api/chat/stream') ? stream.response : Response.json(ORIGINAL));
    const session = startChat(ORIGINAL);
    const pending = session.sendMessage('hello', PARAMS, 'SYS');
    stream.push({ token: 'hello' }, ...ending);
    stream.close();
    await pending;
    assert.equal(session.inferenceMetrics, null, JSON.stringify(ending));
  }
});

await check('new send, failed run_status, and SSE errors clear stale inference metrics', async () => {
  const clock = installPerformanceClock();
  try {
    const first = controlledStream();
    let active = first;
    installFetch((url, options) => {
      if (url.endsWith('/api/chats/1/messages') && options.method === 'POST') return Response.json(ORIGINAL);
      if (url.endsWith('/api/chat/stream')) return active.response;
      if (url.endsWith('/api/chats/1')) return Response.json(ORIGINAL);
      throw new Error(`unexpected request ${options.method} ${url}`);
    });
    const session = startChat(ORIGINAL);
    clock.set(0);
    let pending = session.sendMessage('one', PARAMS, 'SYS');
    await tick();
    first.push(
      { token: 'A' },
      { run_status: 'completed', prompt_tokens: 10, context_budget: 100, timings: { predicted_per_second: 5 } },
      { done: true },
    );
    await tick();
    assert.equal(session.inferenceMetrics?.completed, true);
    first.close();
    assert.equal(await pending, true);
    assert.equal(session.inferenceMetrics?.completed, true);

    const second = controlledStream();
    active = second;
    clock.set(100);
    pending = session.sendMessage('two', PARAMS, 'SYS');
    assert.equal(session.inferenceMetrics, null);
    await tick();
    clock.set(140);
    second.push({ token: 'B' });
    await tick();
    assert.equal(session.inferenceMetrics?.firstAnswerMs, 40);
    second.push({ run_status: 'failed', prompt_tokens: 10, context_budget: 100 }, { done: true });
    await tick();
    assert.equal(session.inferenceMetrics, null);
    second.close();
    assert.equal(await pending, true);
    assert.equal(session.inferenceMetrics, null);

    const third = controlledStream();
    active = third;
    clock.set(200);
    pending = session.sendMessage('three', PARAMS, 'SYS');
    await tick();
    clock.set(230);
    third.push({ token: 'C' });
    await tick();
    assert.equal(session.inferenceMetrics?.firstAnswerMs, 30);
    third.pushRaw(errorEvent('SSE exploded'));
    await tick();
    assert.equal(session.inferenceMetrics, null);
    third.close();
    assert.equal(await pending, true);
    assert.equal(session.inferenceMetrics, null);
  } finally {
    clock.restore();
  }
});

await check('stopStreaming abort clears live inference metrics', async () => {
  const clock = installPerformanceClock();
  try {
    const stream = controlledStream();
    let streamSignal;
    installFetch((url, options) => {
      if (url.endsWith('/api/chats/1/messages') && options.method === 'POST') return Response.json(ORIGINAL);
      if (url.endsWith('/api/chat/stream')) {
        streamSignal = options.signal;
        options.signal.addEventListener('abort', () => {
          stream.fail(Object.assign(new Error('Aborted'), { name: 'AbortError' }));
        }, { once: true });
        return stream.response;
      }
      if (url.endsWith('/api/chats/1')) return Response.json(ORIGINAL);
      throw new Error(`unexpected request ${options.method} ${url}`);
    });
    const session = startChat(ORIGINAL);
    clock.set(10);
    const pending = session.sendMessage('hello', PARAMS, 'SYS');
    await tick();
    clock.set(35);
    stream.push({ token: 'A' });
    await tick();
    assert.equal(session.inferenceMetrics?.firstAnswerMs, 25);

    session.stopStreaming();
    assert.equal(session.inferenceMetrics, null);
    assert.equal(streamSignal.aborted, true);
    assert.equal(await pending, true);
    assert.equal(session.inferenceMetrics, null);
  } finally {
    clock.restore();
  }
});

await check('Stop during chat refresh preserves completed diagnostics', async () => {
  const stream = controlledStream();
  let finish;
  installFetch((url, options) => {
    if (url.endsWith('/api/chats/1/messages')) return Response.json(ORIGINAL);
    if (url.endsWith('/api/chat/stream')) return stream.response;
    if (url.endsWith('/api/chats/1')) return new Promise(resolve => { finish = resolve; });
    throw new Error(`unexpected request ${options.method} ${url}`);
  });
  const session = startChat(ORIGINAL);
  const pending = session.sendMessage('hello', PARAMS, 'SYS');
  await tick();
  stream.push({ token: 'A' }, { run_status: 'completed', prompt_tokens: 10 }, { done: true });
  stream.close();
  await tick();
  assert.equal(typeof finish, 'function');
  session.stopStreaming();
  finish(Response.json(ORIGINAL));
  assert.equal(await pending, true);
  assert.equal(session.inferenceMetrics?.completed, true);
});

await check('inference metrics are chat scoped and hidden while another chat is selected', async () => {
  const clock = installPerformanceClock();
  try {
    const stream = controlledStream();
    installFetch((url, options) => {
      if (url.endsWith('/api/chats/1/messages') && options.method === 'POST') return Response.json(ORIGINAL);
      if (url.endsWith('/api/chat/stream')) return stream.response;
      if (url.endsWith('/api/chats/1')) return Response.json(ORIGINAL);
      throw new Error(`unexpected request ${options.method} ${url}`);
    });
    const session = startChat(ORIGINAL);
    clock.set(0);
    const pending = session.sendMessage('hello', PARAMS, 'SYS');
    await tick();
    stream.push(
      { token: 'A' },
      { run_status: 'completed', prompt_tokens: 10, context_budget: 100 },
      { done: true },
    );
    await tick();
    stream.close();
    assert.equal(await pending, true);
    assert.equal(session.inferenceMetrics?.chatId, 1);

    session.selectChat({ ...clone(ORIGINAL), id: 2, title: 'Other chat', messages: [] });
    assert.equal(session.currentChat.id, 2);
    assert.equal(session.inferenceMetrics, null);

    session.selectChat(ORIGINAL);
    assert.equal(session.inferenceMetrics?.chatId, 1);
    assert.equal(session.inferenceMetrics?.completed, true);
  } finally {
    clock.restore();
  }
});

await check('rerun records first answer diagnostics without touching the visible transcript', async () => {
  const clock = installPerformanceClock();
  try {
    const stream = controlledStream();
    const replaced = {
      ...clone(ORIGINAL),
      transcript_version: 4,
      messages: ORIGINAL.messages.slice(0, 3).concat([
        { id: 7, role: 'assistant', content: 'REPLACEMENT', reasoning: 'REPLACEMENT-REASONING' },
      ]),
    };
    installFetch((url, options) => {
      if (url.endsWith('/api/chat/stream')) return stream.response;
      if (url.endsWith('/api/chats/1')) return Response.json(replaced);
      throw new Error(`unexpected request ${options.method} ${url}`);
    });
    const session = startChat(ORIGINAL);
    clock.set(50);
    const pending = session.rerunMessage(4, PARAMS, 'SYS');
    await tick();
    clock.set(75);
    stream.push({ token: '   ' }, { reasoning: 'thinking' }, { token: 'RE' });
    await tick();
    assert.equal(session.inferenceMetrics?.firstAnswerMs, 25);
    assert.equal(session.inferenceMetrics.completed, false);
    assert.equal(pendingFrames().length, 0);
    assert.deepEqual(session.currentChat.messages, ORIGINAL.messages);

    stream.push(
      { run_status: 'completed', prompt_tokens: 11, context_budget: 100, timings: { predicted_per_second: 7 } },
      { done: true },
    );
    await tick();
    assert.equal(session.inferenceMetrics?.completed, true);
    assert.equal(session.inferenceMetrics?.promptTokens, 11);
    assert.equal(session.inferenceMetrics?.predictedPerSecond, 7);
    stream.close();
    assert.equal(await pending, true);
    assert.deepEqual(session.currentChat.messages, replaced.messages);
  } finally {
    clock.restore();
  }
});

await check('inference metrics UI uses the compact class and labels provider metrics last call', async () => {
  const source = await readFile(new URL('../src/components/ChatInterface.tsx', import.meta.url), 'utf8');
  assert.match(source, /className="inference-metrics"/);
  assert.match(source, /Last call/);
  assert.match(source, /currentChat\?\.id === inferenceMetrics\.chatId/);
});

await verifyChatIsolation({
  check, controlledStream, installFetch, startChat, original: ORIGINAL, params: PARAMS, tick, runFrame,
});

console.log(`\n${passed.length} frontend rerun checks passed`);
