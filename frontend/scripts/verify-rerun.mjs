/**
 * Mocked-state verification for non-destructive chat reruns.
 * No backend, network, or model files are used.
 * Run: node scripts/verify-rerun.mjs
 */
import assert from 'node:assert/strict';
import { build } from 'esbuild';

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

function startChat(initialChat) {
  hookRuntime.reset();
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

console.log(`\n${passed.length} frontend rerun checks passed`);
