import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.hooks import normalize_hook
from app.inference import InferenceManager
from app.main import create_app


def tool_message(name: str, arguments: dict[str, Any], call_id: str = "call_1") -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
        ],
    }


def text_message(content: str) -> dict[str, Any]:
    return {"role": "assistant", "content": content}


class FakeInference:
    def __init__(self, handler, *, tools_supported: bool = True):
        self.handler = handler
        self.tools_supported = tools_supported
        self.calls: list[dict[str, Any]] = []

    def status(self):
        return {"loaded": True, "backend": "llama_server"}

    def supports_tools(self):
        return self.tools_supported

    def unload(self):
        return {"loaded": False}

    def complete(self, messages, parameters=None, adapters=None, tools=None, tool_choice="auto"):
        self.calls.append(
            {
                "messages": list(messages),
                "tools": tools,
                "tool_choice": tool_choice,
            }
        )
        message = self.handler(len(self.calls), messages, tools, tool_choice)
        return {"message": message, "timings": {"call": len(self.calls)}}

    def stream(self, messages, parameters=None, adapters=None):
        yield "hello"
        yield " world"


@pytest.fixture()
def client(tmp_path: Path):
    app = create_app(db_path=tmp_path / "mf.db", serve_frontend=False)
    with TestClient(app) as test_client:
        yield test_client, app, tmp_path


def response_events(response) -> list[dict[str, Any]]:
    events = []
    for block in response.text.split("\n\n"):
        data = "\n".join(
            line[5:].lstrip() for line in block.splitlines() if line.startswith("data:")
        )
        if data:
            events.append(json.loads(data))
    return events


def drain(iterator):
    events = []
    while True:
        try:
            events.append(next(iterator))
        except StopIteration as stop:
            assert isinstance(stop.value, dict)
            return events, stop.value


def test_tool_limit_synthesizes_and_persists_partial_run(client):
    test_client, app, tmp_path = client
    work = tmp_path / "work"
    work.mkdir()
    app.state.store.add_scan_root(str(work))
    app.state.store.set_setting("file_tools_enabled", True)

    def handler(call, messages, tools, tool_choice):
        if tools:
            return tool_message("list_directory", {"path": str(work), "round": call}, f"call_{call}")
        return text_message("Partial synthesis")

    fake = FakeInference(handler)
    app.state.inference = fake
    chat = test_client.post("/api/chats", json={"title": "Runtime"}).json()
    response = test_client.post(
        "/api/chat/stream",
        json={"message": "inspect", "chat_id": chat["id"], "history": []},
    )

    assert response.status_code == 200
    events = response_events(response)
    assert "run_id" in events[0]
    run_id = events[0]["run_id"]
    assert "Partial synthesis" in "".join(event.get("token", "") for event in events)
    assert fake.calls[-1]["tools"] is None
    assert fake.calls[-1]["tool_choice"] == "none"
    assert len(fake.calls) == 7

    run = test_client.get(f"/api/agent/runs/{run_id}").json()
    assert run["status"] == "partial"
    assert run["final_text"] == "Partial synthesis"
    kinds = [event["kind"] for event in run["events"]]
    assert "tool_call" in kinds and "tool_result" in kinds and "run_status" in kinds
    assert [event["seq"] for event in run["events"]] == list(range(1, len(kinds) + 1))
    assert any(event.get("run_status") == "partial" for event in events)
    assert events[-1] == {"done": True}


def test_simple_stream_creates_completed_run(client):
    test_client, app, _tmp_path = client
    fake = FakeInference(lambda *_args: text_message("unused"), tools_supported=False)
    app.state.inference = fake
    chat = test_client.post("/api/chats", json={"title": "Simple"}).json()

    response = test_client.post(
        "/api/chat/stream",
        json={"message": "hello", "chat_id": chat["id"], "history": []},
    )
    events = response_events(response)
    assert "run_id" in events[0]
    assert "".join(event.get("token", "") for event in events) == "hello world"
    run = test_client.get(f"/api/agent/runs/{events[0]['run_id']}").json()
    assert run["status"] == "completed"
    assert run["final_text"] == "hello world"


def test_simple_stream_consults_stop_flag(client):
    test_client, app, _tmp_path = client
    fake = FakeInference(lambda *_args: text_message("unused"), tools_supported=False)
    app.state.inference = fake
    chat = test_client.post("/api/chats", json={"title": "Stop simple"}).json()

    def stream(messages, parameters=None, adapters=None):
        yield "first"
        run_id = app.state.store.list_chat_runs(chat["id"])[0]["id"]
        app.state.run_cancellations[run_id] = True
        yield "second"
        yield "third"

    fake.stream = stream
    response = test_client.post(
        "/api/chat/stream",
        json={"message": "hello", "chat_id": chat["id"], "history": []},
    )
    events = response_events(response)
    assert "".join(event.get("token", "") for event in events) == "firstsecond"
    assert any(event.get("activity") == "Cancelled" for event in events)
    run = test_client.get(f"/api/agent/runs/{events[0]['run_id']}").json()
    assert run["status"] == "cancelled"
    assert run["error"] == "Cancelled by user"
    assert run["final_text"] == "firstsecond"


def test_consecutive_errors_persist_blocked_run(client):
    test_client, app, tmp_path = client
    app.state.store.add_scan_root(str(tmp_path))
    app.state.store.set_setting("file_tools_enabled", True)

    def handler(call, messages, tools, tool_choice):
        if tools:
            return tool_message("unknown_tool", {"value": 1})
        return text_message("Blocked synthesis")

    fake = FakeInference(handler)
    app.state.inference = fake
    response = test_client.post("/api/chat/stream", json={"message": "inspect", "history": []})
    events = response_events(response)
    assert "Blocked synthesis" in "".join(event.get("token", "") for event in events)
    run = test_client.get(f"/api/agent/runs/{events[0]['run_id']}").json()
    assert run["status"] == "blocked"


def test_duplicate_call_guard_stops_before_third_identical_call(tmp_path: Path):
    from app.agent_runtime import AgentBudget, run_tool_loop

    def handler(call, messages, tools, tool_choice):
        if tools:
            return tool_message("list_directory", {"path": str(tmp_path)})
        return text_message("Duplicate stopped")

    fake = FakeInference(handler)
    events, result = drain(
        run_tool_loop(
            messages=[{"role": "user", "content": "inspect"}],
            complete=fake.complete,
            roots=[str(tmp_path)],
            hooks=[],
            chat_id=None,
            budget=AgentBudget(max_same_signature=2),
        )
    )
    assert result["status"] == "partial"
    assert result["tool_calls"] == 2
    assert len(fake.calls) == 4
    assert all(call["tools"] is not None for call in fake.calls[:3])
    assert fake.calls[-1]["tools"] is None
    assert "Duplicate stopped" in "".join(event.get("token", "") for event in events)


def test_total_tool_call_budget_stops_mid_round(tmp_path: Path):
    from app.agent_runtime import AgentBudget, run_tool_loop

    def handler(call, messages, tools, tool_choice):
        if tools:
            first = tool_message("list_directory", {"path": str(tmp_path)}, "call_1")
            second = tool_message("list_directory", {"path": str(tmp_path)}, "call_2")
            first["tool_calls"].extend(second["tool_calls"])
            return first
        return text_message("Call budget stopped")

    fake = FakeInference(handler)
    _events, result = drain(
        run_tool_loop(
            messages=[{"role": "user", "content": "inspect"}],
            complete=fake.complete,
            roots=[str(tmp_path)],
            hooks=[],
            chat_id=None,
            budget=AgentBudget(max_tool_calls=1, max_same_signature=10),
        )
    )
    assert result["status"] == "partial"
    assert result["tool_calls"] == 1
    assert result["final_text"] == "Call budget stopped"


def test_wall_clock_budget_still_returns_non_empty_partial(tmp_path: Path):
    from app.agent_runtime import AgentBudget, run_tool_loop

    fake = FakeInference(lambda *_args: text_message("Wall clock stopped"))
    events, result = drain(
        run_tool_loop(
            messages=[{"role": "user", "content": "inspect"}],
            complete=fake.complete,
            roots=[str(tmp_path)],
            hooks=[],
            chat_id=None,
            budget=AgentBudget(max_wall_seconds=0),
        )
    )
    assert result["status"] == "partial"
    assert result["steps"] == 0
    assert result["final_text"]
    assert "".join(event.get("token", "") for event in events)


def test_consecutive_errors_block_and_synthesize(tmp_path: Path):
    from app.agent_runtime import AgentBudget, run_tool_loop

    def handler(call, messages, tools, tool_choice):
        if tools:
            return tool_message("unknown_tool", {"value": 1})
        return text_message("Error summary")

    fake = FakeInference(handler)
    events, result = drain(
        run_tool_loop(
            messages=[{"role": "user", "content": "inspect"}],
            complete=fake.complete,
            roots=[str(tmp_path)],
            hooks=[],
            chat_id=None,
            budget=AgentBudget(max_consecutive_errors=2, max_same_signature=10),
        )
    )
    assert result["status"] == "blocked"
    assert result["tool_calls"] == 2
    assert "Error summary" in "".join(event.get("token", "") for event in events)


def test_cancellation_after_first_tool_uses_non_empty_fallback(tmp_path: Path):
    from app.agent_runtime import AgentBudget, run_tool_loop

    cancelled = False

    def handler(call, messages, tools, tool_choice):
        nonlocal cancelled
        if call == 2:
            cancelled = True
        return tool_message("list_directory", {"path": str(tmp_path), "round": call}, f"call_{call}")

    fake = FakeInference(handler)
    events, result = drain(
        run_tool_loop(
            messages=[{"role": "user", "content": "inspect"}],
            complete=fake.complete,
            roots=[str(tmp_path)],
            hooks=[],
            chat_id=None,
            budget=AgentBudget(),
            is_cancelled=lambda: cancelled,
        )
    )
    assert result["status"] == "cancelled"
    assert result["tool_calls"] == 1
    assert result["final_text"]
    assert all(call["tools"] is not None for call in fake.calls)
    assert any(event.get("activity") == "Cancelled" for event in events)
    assert "".join(event.get("token", "") for event in events)


def test_cancellation_between_call_event_and_execution_prevents_tool_run(tmp_path: Path):
    from app.agent_runtime import AgentBudget, run_tool_loop

    cancelled = False
    fake = FakeInference(
        lambda call, messages, tools, tool_choice: tool_message(
            "list_directory", {"path": str(tmp_path)}
        )
    )
    iterator = run_tool_loop(
        messages=[{"role": "user", "content": "inspect"}],
        complete=fake.complete,
        roots=[str(tmp_path)],
        hooks=[],
        chat_id=None,
        budget=AgentBudget(),
        is_cancelled=lambda: cancelled,
    )
    assert "activity" in next(iterator)
    assert "tool_call" in next(iterator)
    cancelled = True
    events, result = drain(iterator)
    assert result["status"] == "cancelled"
    assert not any("tool_result" in event for event in events)
    assert result["final_text"]


def test_hook_block_is_truthful_and_non_empty(tmp_path: Path):
    from app.agent_runtime import AgentBudget, run_tool_loop

    def handler(call, messages, tools, tool_choice):
        if tools:
            return tool_message("list_directory", {"path": str(tmp_path)})
        return text_message("Hook blocked summary")

    fake = FakeInference(handler)
    hook = normalize_hook({"event": "tool_before", "command": "echo nope >&2; exit 1"})
    _events, result = drain(
        run_tool_loop(
            messages=[{"role": "user", "content": "inspect"}],
            complete=fake.complete,
            roots=[str(tmp_path)],
            hooks=[hook],
            chat_id=None,
            budget=AgentBudget(),
        )
    )
    assert result["status"] == "blocked"
    assert result["final_text"] == "Hook blocked summary"


def test_model_exception_returns_failed_result_with_answer(tmp_path: Path):
    from app.agent_runtime import AgentBudget, run_tool_loop

    def handler(call, messages, tools, tool_choice):
        if tools:
            raise RuntimeError("model exploded")
        return text_message("Failure summary")

    fake = FakeInference(handler)
    events, result = drain(
        run_tool_loop(
            messages=[{"role": "user", "content": "inspect"}],
            complete=fake.complete,
            roots=[str(tmp_path)],
            hooks=[],
            chat_id=None,
            budget=AgentBudget(),
        )
    )
    assert result["status"] == "failed"
    assert "model exploded" in result["error"]
    assert "Failure summary" in "".join(event.get("token", "") for event in events)


def test_run_persistence_endpoints_return_ordered_events_and_newest_runs(client):
    test_client, app, _tmp_path = client
    store = app.state.store
    chat = test_client.post("/api/chats", json={"title": "Runs"}).json()
    first = store.create_run(chat["id"], {"max_steps": 6})
    second = store.create_run(chat["id"], {"max_steps": 6})
    store.add_run_event(first, "activity", {"activity": "Tool: read_file"})
    store.add_run_event(first, "tool_call", {"id": "call_1", "name": "read_file", "arguments": {}})
    store.finish_run(first, "completed", "answer")

    fetched = test_client.get(f"/api/agent/runs/{first}")
    assert fetched.status_code == 200
    run = fetched.json()
    assert run["budget"] == {"max_steps": 6}
    assert [event["seq"] for event in run["events"]] == [1, 2]
    assert run["events"][0]["payload"] == {"activity": "Tool: read_file"}

    listed = test_client.get(f"/api/chats/{chat['id']}/runs")
    assert listed.status_code == 200
    assert [run["id"] for run in listed.json()] == [second, first]
    assert all("events" not in run for run in listed.json())


def test_stop_endpoint_rules(client):
    test_client, app, _tmp_path = client
    store = app.state.store
    finished = store.create_run(None, {})
    store.finish_run(finished, "completed", "done")
    running = store.create_run(None, {})

    assert test_client.post(f"/api/agent/runs/{finished}/stop").json() == {"stopped": False}
    assert test_client.post(f"/api/agent/runs/{running}/stop").json() == {"stopped": True}
    assert app.state.run_cancellations[running] is True
    assert test_client.post("/api/agent/runs/999999/stop").status_code == 404
    assert test_client.get("/api/agent/runs/999999").status_code == 404


def test_inference_manager_forwards_tool_choice():
    class Provider:
        def __init__(self):
            self.tool_choice = None

        def health(self):
            return {"ok": True}

        def complete(self, messages, adapters, scales, params, tools=None, tool_choice="auto"):
            self.tool_choice = tool_choice
            return {"message": text_message("ok"), "timings": None}

    manager = InferenceManager()
    provider = Provider()
    manager.provider = provider
    result = manager.complete([], tools=None, tool_choice="none")
    assert provider.tool_choice == "none"
    assert result["message"]["content"] == "ok"


def test_partial_synthesis_closes_unanswered_tool_calls():
    from app.agent_runtime import AgentBudget, run_tool_loop

    seen: list[tuple[str, list[dict[str, Any]]]] = []

    def complete(messages, tools=None, tool_choice="auto"):
        if tools is not None:
            seen.append(("tool", list(messages)))
            return {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "list_directory", "arguments": json.dumps({"path": "/tmp"})},
                        },
                        {
                            "id": "c2",
                            "type": "function",
                            "function": {"name": "list_directory", "arguments": json.dumps({"path": "/tmp"})},
                        },
                    ],
                },
                "timings": None,
            }
        seen.append(("synthesis", list(messages)))
        return {"message": text_message("partial answer"), "timings": None}

    drain(
        run_tool_loop(
            messages=[{"role": "user", "content": "hi"}],
            complete=complete,
            roots=["/tmp"],
            hooks=[],
            chat_id=None,
            budget=AgentBudget(max_same_signature=1),
        )
    )
    kind, synthesis_messages = seen[-1]
    assert kind == "synthesis"
    assistant_calls = [
        message for message in synthesis_messages
        if message.get("role") == "assistant" and message.get("tool_calls")
    ]
    assert assistant_calls
    requested_ids = {call["id"] for call in assistant_calls[0]["tool_calls"]}
    answered_ids = {
        str(message.get("tool_call_id"))
        for message in synthesis_messages
        if message.get("role") == "tool"
    }
    assert requested_ids <= answered_ids


def test_unanswered_extra_tool_calls_in_open_round_are_normalized():
    from app.agent_runtime import _close_pending_tool_calls

    messages = [
        {"role": "user", "content": "go"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "a", "function": {"name": "x", "arguments": "{}"}},
                {"id": "b", "function": {"name": "y", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "a", "content": "result a"},
        {"role": "user", "content": "next"},
    ]
    normalized = _close_pending_tool_calls(messages)
    tool_ids = [m.get("tool_call_id") for m in normalized if m.get("role") == "tool"]
    assert tool_ids == ["a", "b"]
    assert normalized[-1] == {"role": "user", "content": "next"}


def test_stream_closed_early_finalizes_run(client):
    import asyncio

    from starlette.requests import Request as StarletteRequest

    from app.routers.inference import ChatStreamRequest, create_inference_router

    test_client, app, _tmp_path = client
    fake = FakeInference(lambda *args: text_message("unused"))
    app.state.inference = fake
    chat = test_client.post("/api/chats", json={"title": "Early close"}).json()

    router = create_inference_router()
    endpoint = next(
        route.endpoint for route in router.routes if getattr(route, "path", "") == "/api/chat/stream"
    )
    scope = {
        "type": "http",
        "app": app,
        "method": "POST",
        "path": "/api/chat/stream",
        "headers": [],
    }

    async def receive():
        return {"type": "http.disconnect"}

    request = StarletteRequest(scope, receive)
    payload = ChatStreamRequest(message="hi", chat_id=chat["id"], history=[])
    response = endpoint(request, payload)

    async def take_first_and_abandon():
        generator = response.body_iterator
        first = await generator.__anext__()
        assert "run_id" in first
        await generator.aclose()

    asyncio.run(take_first_and_abandon())

    runs = test_client.get(f"/api/chats/{chat['id']}/runs").json()
    assert runs and runs[0]["status"] != "running"


def test_blocked_run_with_raw_tool_tag_synthesis_uses_fallback_text(tmp_path: Path):
    from app.agent_runtime import AgentBudget, run_tool_loop

    def handler(call, messages, tools, tool_choice):
        if tools:
            return tool_message("list_directory", {"path": f"/outside/root/{call}"}, f"call_{call}")
        # Models sometimes answer a blocked run with raw tool syntax.
        return text_message('<tool_call>\n{"name": "list_directory", "arguments": {"path": "C:\\\\Users"}}\n</tool_call>')

    fake = FakeInference(handler)
    events, result = drain(
        run_tool_loop(
            messages=[{"role": "user", "content": "inspect"}],
            complete=fake.complete,
            roots=[str(tmp_path)],
            hooks=[],
            chat_id=None,
            budget=AgentBudget(max_consecutive_errors=2, max_same_signature=10),
        )
    )
    assert result["status"] == "blocked"
    assert result["error"] and "outside configured roots" in result["error"]
    assert "Allowed roots" in result["error"]
    text = "".join(event.get("token", "") for event in events)
    assert "<tool_call" not in text
    assert "Stopped before completing" in text


def test_tool_loop_streams_reasoning_events(tmp_path: Path):
    from app.agent_runtime import AgentBudget, run_tool_loop

    def handler(call, messages, tools, tool_choice):
        message = text_message("Final answer")
        message["reasoning_content"] = "step-by-step thinking"
        return message

    fake = FakeInference(handler)
    events, result = drain(
        run_tool_loop(
            messages=[{"role": "user", "content": "hi"}],
            complete=fake.complete,
            roots=[str(tmp_path)],
            hooks=[],
            chat_id=None,
            budget=AgentBudget(),
        )
    )
    assert any("step-by-step thinking" in str(event.get("reasoning", "")) for event in events)
    assert result["status"] == "completed"
    assert result["final_text"] == "Final answer"


def test_stop_while_reasoning_is_yielded():
    from app.agent_runtime import run_tool_loop

    stopped = False
    iterator = run_tool_loop(
        messages=[], roots=[], hooks=[], chat_id=None, is_cancelled=lambda: stopped,
        complete=lambda *args, **kwargs: {"message": {"reasoning": "thinking", "content": "late"}},
    )
    while "reasoning" not in next(iterator):
        pass
    stopped = True
    events, result = drain(iterator)
    assert result["status"] == "cancelled"
    assert not any(event.get("token") == "late" for event in events)


def test_final_call_without_timings_does_not_reuse_tool_step_metrics(tmp_path):
    from app.agent_runtime import AgentBudget, run_tool_loop

    responses = iter([
        {"message": tool_message("list_directory", {"path": str(tmp_path)}),
         "timings": {"predicted_per_second": 99}},
        {"message": text_message("done")},
    ])
    _, result = drain(run_tool_loop(
        messages=[{"role": "user", "content": "list"}],
        complete=lambda *a, **kw: next(responses), roots=[str(tmp_path)], hooks=[],
        chat_id=None, budget=AgentBudget(), execute_tool_fn=lambda *a, **kw: "empty",
    ))
    assert result["final_text"] == "done"
    assert result["timings"] is None
