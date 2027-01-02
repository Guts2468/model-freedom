from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.routers.evals import create_evals_router

URL = "/api/evals/comparisons"
CONFIRM = {"confirm_live": True}


class Provider:
    def __init__(self):
        self.calls = []
        self.pins = 0
        self.state = dict(loaded=True, model_path="/private/test.gguf", backend="llama_server",
                          parameters=dict(n_ctx=4096, temperature=0),
                          adapters=[dict(id=3, scale=0.0, path="/private/lora")])

    def status(self):
        return self.state

    def pin(self):
        self.pins += 1
        return self, self.status()

    def release(self):
        self.pins -= 1

    def stream_deltas(self, messages, parameters, adapters, pin):
        assert pin is self and self.pins == 1
        assert parameters == dict(temperature=0, max_tokens=256)
        assert adapters == [dict(id=3, scale=0.0)]
        self.calls.append(messages)
        yield "reasoning", "private"
        yield "content", " "
        yield "content", ["ready", '{"ok":true,"n":2}', "private", "KEEP: 4"][(len(self.calls)-1) % 4]
        return dict(predicted_per_second=9, prompt_per_second=50)


@pytest.fixture
def client():
    app = FastAPI()
    app.state.inference = Provider()
    app.include_router(create_evals_router())
    with TestClient(app) as test:
        yield test


def test_offline_and_confirmation(client):
    provider = client.app.state.inference
    runs = client.get(URL).json()["runs"]
    assert [sum(m["status"] == "pass" for m in r["measured"]) for r in runs] == [4, 3]
    for payload in [{}, {"confirm_live": 1}, {"confirm_live": "true"}, {"confirm_live": False},
                    {**CONFIRM, "prompt": "other"}]:
        assert client.post(URL, json=payload).status_code == 422
    for state in [dict(loaded=False), dict(loaded=True, model_file_changed=True),
                  dict(model_file_changed=False, backend="vllm_http")]:
        provider.state.update(state)
        assert client.post(URL, json=CONFIRM).status_code == 409
    assert not provider.calls and not provider.pins


def test_isolated_live_history(client):
    provider = client.app.state.inference
    first = client.post(URL, json=CONFIRM)
    assert first.status_code == 200 and "private" not in first.text
    rows = first.json()["measured"]
    assert [m["status"] for m in rows] == ["pass", "fail", "skipped", "pass"]
    assert rows[0]["generation_tokens_per_second"] == 9 and rows[0]["prompt_tokens_per_second"] == 50
    assert rows[0]["ttft_s"] >= 0 and rows[2]["ttft_s"] is None
    assert len(provider.calls) == 4 and len(provider.calls[-1]) == 3
    for _ in range(20):
        last = client.post(URL, json=CONFIRM).json()
    runs = client.get(URL).json()["runs"]
    assert len(runs) == 22 and runs[0] == last and first.json() not in runs
    assert not provider.pins


def test_busy_and_failure_cleanup(client, monkeypatch):
    provider = client.app.state.inference
    entered, resume = Event(), Event()
    original = provider.stream_deltas

    def broken(*args, **kwargs):
        yield "content", "partial"
        entered.set()
        assert resume.wait(5)
        raise RuntimeError("private")

    monkeypatch.setattr(provider, "stream_deltas", broken)
    with ThreadPoolExecutor() as pool:
        future = pool.submit(client.post, URL, json=CONFIRM)
        try:
            assert entered.wait(5)
            assert client.post(URL, json=CONFIRM).status_code == 409
        finally:
            resume.set()
        response = future.result()
    assert response.status_code == 502 and "private" not in response.text
    assert not provider.pins and len(client.get(URL).json()["runs"]) == 2
    monkeypatch.setattr(provider, "stream_deltas", original)
    assert client.post(URL, json=CONFIRM).status_code == 200


def test_inprocess_rejected_even_without_adapters(client):
    provider = client.app.state.inference
    provider.state.update(backend="llama_cpp_inprocess", adapters=[])
    assert client.post(URL, json=CONFIRM).status_code == 409
    assert not provider.pins and not provider.calls


def test_empty_completion_counts_as_failure_even_after_empty_warmup(client, monkeypatch):
    provider = client.app.state.inference
    original = provider.stream_deltas

    def reasoning_only(*args, **kwargs):
        for kind, text in original(*args, **kwargs):
            if kind == "reasoning" or len(provider.calls) > 2:
                yield kind, text

    monkeypatch.setattr(provider, "stream_deltas", reasoning_only)
    result = client.post(URL, json=CONFIRM)
    assert result.status_code == 200
    rows = result.json()["measured"]
    assert rows[0]["status"] == "fail" and rows[0]["ttft_s"] is None
    assert rows[-1]["status"] == "pass"
    assert client.get(URL).json()["runs"][0] == result.json()


@pytest.mark.parametrize("terminal", [[], ['data:{"error":"private"}', 'data: [DONE]'], ['event: error']])
@pytest.mark.parametrize("backend", ["llama_server", "vllm_http"])
def test_provider_error_discards_partial_output(client, monkeypatch, terminal, backend):
    from app.providers.llama_server import LlamaServerProvider
    from app.providers.vllm_http import VllmHttpProvider

    provider = client.app.state.inference
    provider.state.update(backend=backend, adapters=[])
    lines = ['data: {"choices":[{"delta":{"content":"partial"}}]}', *terminal]

    def partial(*args, **kwargs):
        if backend == "llama_server":
            yield from LlamaServerProvider._deltas_from_sse(None, lines)
        else:
            for token in VllmHttpProvider._tokens_from_sse(None, lines):
                yield "content", token

    monkeypatch.setattr(provider, "stream_deltas", partial)
    result = client.post(URL, json=CONFIRM)
    assert result.status_code == 502 and "private" not in result.text
    assert not provider.pins and len(client.get(URL).json()["runs"]) == 2
