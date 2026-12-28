from types import SimpleNamespace

from app import token_count


class Tokenizer:
    def __init__(self, size):
        self.size = size
        self.calls = 0
        self.http = self
        self.process = None
        self.online = True

    def health(self):
        return {"ok": self.online, "backend": "llama_server", "port": 18188, "model_path": "model.gguf"}

    def post(self, url, **kwargs):
        self.calls += 1
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"tokens": [0] * self.size})


def test_same_port_and_path_but_different_live_tokenizer():
    first, second = Tokenizer(7), Tokenizer(11)
    text = "same summary"
    assert token_count.count_tokens(text, first) == 7
    assert token_count.count_tokens(text, first) == 7
    assert first.calls == 1
    assert token_count.count_tokens(text, second) == 11
    assert second.calls == 1


def test_restarted_server_cannot_reuse_earlier_tokenizer():
    provider = Tokenizer(5)
    provider.process = Tokenizer(0)
    assert token_count.count_tokens("restart", provider) == 5
    provider.process = Tokenizer(0)
    provider.size = 8
    assert token_count.count_tokens("restart", provider) == 8


def test_unavailable_or_unsupported_backend_uses_estimate():
    provider = Tokenizer(12)
    assert token_count.count_tokens("offline", provider) == 12
    provider.online = False
    assert token_count.count_tokens("offline", provider) == 2
    assert token_count.count_tokens("offline", None) == 2
    assert token_count.count_tokens("offline", {"loaded": True, "backend": "vllm_http"}) == 2
    assert provider.calls == 1


def test_status_only_never_reuses_counts_across_restarts(monkeypatch):
    transport = Tokenizer(5)
    monkeypatch.setattr(token_count.httpx, "post", transport.post)
    status = {"loaded": True, "backend": "llama_server", "port": 18188}
    for size, path in [(5, None), (6, None), (7, "first"), (8, "second"), (9, "second")]:
        transport.size = size
        status["model_path"] = path
        assert token_count.count_tokens("status only", status) == size
