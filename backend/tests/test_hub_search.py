import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import create_app


def _response(status_code=200, *, payload=None, content=None):
    request = httpx.Request("GET", "https://huggingface.co/api/models")
    if content is not None:
        return httpx.Response(status_code, request=request, content=content)
    return httpx.Response(status_code, request=request, json=payload)


@pytest.fixture
def stub(monkeypatch):
    calls = []
    state = {}

    def fake_get(url, *args, **kwargs):
        calls.append((url, args, kwargs))
        result = state["result"]
        if isinstance(result, BaseException):
            raise result
        return result

    monkeypatch.setattr(httpx, "get", fake_get)
    return calls, state


@pytest.fixture
def client(tmp_path, stub):
    with TestClient(
        create_app(tmp_path / "test.db", serve_frontend=False)
    ) as test_client:
        yield test_client


def _opt_in(client):
    response = client.post("/api/settings", json={"hf_opt_in": True})
    assert response.status_code == 200


def test_unset_and_explicit_opt_out_return_403_before_upstream(client, stub):
    calls, upstream = stub
    upstream["result"] = _response(payload=[{"id": "org/model"}])

    assert client.get(
        "/api/hub/search", params={"query": "llama", "limit": 5}
    ).status_code == 403
    response = client.post("/api/settings", json={"hf_opt_in": False})
    assert response.status_code == 200
    assert client.get(
        "/api/hub/search", params={"query": "llama", "limit": 5}
    ).status_code == 403
    assert calls == []


def test_whitespace_only_query_returns_422(client, stub):
    calls, upstream = stub
    upstream["result"] = _response(payload=[{"id": "org/model"}])
    _opt_in(client)

    response = client.get(
        "/api/hub/search", params={"query": " \t\n", "limit": 5}
    )

    assert response.status_code == 422
    assert calls == []


@pytest.mark.parametrize(
    ("upstream_result", "expected_status", "secret"),
    [
        (
            httpx.TimeoutException("timeout-secret"),
            504,
            "timeout-secret",
        ),
        (
            httpx.ConnectError("connect-secret"),
            502,
            "connect-secret",
        ),
        (
            _response(content=b'{"json-secret":'),
            502,
            "json-secret",
        ),
        (
            _response(payload={"error": "nonlist-secret"}),
            502,
            "nonlist-secret",
        ),
        (
            _response(429, payload={"error": "rate-secret"}),
            429,
            "rate-secret",
        ),
    ],
    ids=["timeout", "connect", "invalid-json", "non-list", "rate-limit"],
)
def test_upstream_failures_map_without_leaking_details(
    client, stub, upstream_result, expected_status, secret
):
    calls, upstream = stub
    upstream["result"] = upstream_result
    _opt_in(client)

    response = client.get(
        "/api/hub/search", params={"query": "llama", "limit": 5}
    )

    assert response.status_code == expected_status
    assert len(calls) == 1
    assert secret not in response.text


def test_filters_invalid_ids_dedupes_and_honors_limit(client, stub):
    calls, upstream = stub
    upstream["result"] = _response(
        payload=[
            {"id": "org/one", "downloads": True, "lastModified": None, "pipeline_tag": []},
            {"id": ""},
            {"id": "   "},
            {"id": None},
            {"id": 123},
            {"id": "invalid/path/repo"},
            {"name": "org/missing-id"},
            "not-a-dict",
            {"id": "org/two"},
            {"id": "org/one"},
            {"id": "org/three"},
            {"id": "org/four"},
        ]
    )
    _opt_in(client)

    response = client.get(
        "/api/hub/search", params={"query": " llama ", "limit": 3}
    )

    assert response.status_code == 200
    assert len(calls) == 1
    assert calls[0][2]["params"] == {"search": "llama", "limit": 3}
    models = response.json()["models"]
    assert models[0] == {"id": "org/one", "downloads": 0, "lastModified": "", "pipeline_tag": ""}
    assert [model["id"] for model in models] == [
        "org/one",
        "org/two",
        "org/three",
    ]


def test_opt_out_during_search_discards_results(client, monkeypatch):
    _opt_in(client)

    def revoke(*args, **kwargs):
        client.app.state.store.set_setting("hf_opt_in", False)
        return _response(payload=[{"id": "org/hidden"}])

    monkeypatch.setattr(httpx, "get", revoke)
    result = client.get("/api/hub/search", params={"query": "test"})
    assert result.status_code == 403
    assert "org/hidden" not in result.text


def test_opt_out_during_response_parsing_discards_matches(client, stub):
    _opt_in(client)

    class RevokingResponse:
        status_code = 200

        def json(self):
            client.app.state.store.set_setting("hf_opt_in", False)
            return [{"id": "org/hidden"}]

    stub[1]["result"] = RevokingResponse()
    result = client.get("/api/hub/search", params={"query": "test"})
    assert result.status_code == 403
    assert "org/hidden" not in result.text


def test_canonical_repo_search_variants_and_download(client, stub, monkeypatch):
    _opt_in(client)
    stub[1]["result"] = _response(payload=[
        {"id": "org/bad..name"}, {"id": "org/" + "a" * 97}, {"id": "gpt2"},
    ])
    result = client.get("/api/hub/search", params={"query": "test"})
    assert [row["id"] for row in result.json()["models"]] == ["gpt2"]
    stub[1]["result"] = _response(payload={"siblings": []})
    assert client.get("/api/hub/repo/gpt2/variants").status_code == 200
    monkeypatch.setattr(client.app.state.downloads, "start", lambda **kw: {"repo_id": kw["repo_id"]})
    data = {"repo_id": "gpt2", "filename": "tiny.gguf"}
    assert client.post("/api/hub/download", json=data).json() == {"repo_id": "gpt2"}
    assert client.post("/api/hub/download", json={**data, "repo_id": "bad..id"}).status_code == 400
