import assert from 'node:assert/strict';

// Run through verify-rerun.mjs with its isolated hook, frame and fetch harness.
export async function verifyChatIsolation({
  check, controlledStream, installFetch, startChat, original, params, tick, runFrame,
}) {
  await check('pending stream text stays out of other chats and restored transcripts', async () => {
    const stream = controlledStream();
    const calls = installFetch((url, options) => {
      if (url.endsWith('/api/chat/stream')) return stream.response;
      if (url.endsWith('/api/chats/1/messages') && options.method === 'POST') return Response.json(original);
      if (url.endsWith('/api/chats/1')) return Response.json(original);
      throw new Error('Unexpected request: ' + url);
    });
    const session = startChat(original);
    const pending = session.sendMessage('hello', params, 'SYS');
    await tick();
    stream.push({ token: 'first' }, { reasoning: 'private' });
    await tick();
    const other = { ...structuredClone(original), id: 2 };
    session.selectChat(structuredClone(other));
    runFrame();
    assert.deepEqual(session.currentChat, other);

    stream.push({ token: ' second' });
    await tick();
    session.selectChat(structuredClone(original));
    runFrame();
    assert.deepEqual(session.currentChat, original);

    session.selectChat(structuredClone(other));
    stream.push({ reasoning: ' notes' });
    stream.close();
    assert.equal(await pending, true);
    assert.deepEqual(session.currentChat, other);
    const writes = calls.filter(({ url }) => url.endsWith('/messages'));
    assert.deepEqual(writes.map(({ url }) => new URL(url, 'http://localhost').pathname),
      ['/api/chats/1/messages', '/api/chats/1/messages']);
    const reply = JSON.parse(writes[1].options.body);
    assert.equal(reply.content, 'first second');
    assert.equal(reply.reasoning, 'private notes');
  });
}
