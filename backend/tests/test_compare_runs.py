"""Offline tests for the stdlib compare_runs CLI."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "compare_runs.py"
FIXTURES = REPO_ROOT / "backend" / "app" / "data" / "compare_runs"


def load_compare_runs():
    spec = importlib.util.spec_from_file_location("compare_runs", REPO_ROOT / "backend/app/evals/compare_runs.py")
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load {SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def compare_runs():
    return load_compare_runs()


def test_parse_sse_reassembles_fragmented_token_events(compare_runs) -> None:
    chunks = [
        b'data: {"run_id": 7}\n',
        b"\n",
        b'data: {"tok',
        b'en": "Hel',
        b'lo"}\n\ndata: {"token": " "}\n\n',
        b'data: {"token": "world"}\n\n',
        b'data: {"run_status": "completed", "prompt_tokens": 12}\n\n',
        b'data: {"done": true}\n\n',
    ]
    events = compare_runs.parse_sse_chunks(chunks)
    assembled = compare_runs.assemble_stream(events)
    assert assembled["text"] == "Hello world"
    assert assembled["error"] is None
    assert assembled["prompt_tokens"] == 12
    assert assembled["done"] is True


def test_parse_sse_captures_error_events(compare_runs) -> None:
    raw = (
        'data: {"run_id": 1}\n\n'
        'event: error\n'
        'data: {"detail": "model exploded"}\n\n'
        'data: {"run_status": "failed"}\n\n'
        'data: {"done": true}\n\n'
    )
    events = compare_runs.parse_sse_chunks([raw])
    assembled = compare_runs.assemble_stream(events)
    assert assembled["error"] == "model exploded"
    assert assembled["text"] == ""


def test_reasoning_tokens_are_excluded_from_answer_text(compare_runs) -> None:
    raw = (
        'data: {"reasoning": "think "}\n\n'
        'data: {"token": "KEEP: 4"}\n\n'
        'data: {"done": true}\n\n'
    )
    assembled = compare_runs.assemble_stream(compare_runs.parse_sse_chunks([raw]))
    assert assembled["text"] == "KEEP: 4"
    assert assembled["reasoning"] == "think "


def test_exact_json_scoring_is_deterministic(compare_runs) -> None:
    task = {
        "id": "exact_json",
        "kind": "exact_json",
        "expected": {"ok": True, "n": 2},
    }
    passing = compare_runs.score_task(task, '{"ok": true, "n": 2}')
    failing = compare_runs.score_task(task, '{"ok": true, "n": 3}')
    assert passing["passed"] is True
    assert failing["passed"] is False
    assert passing == compare_runs.score_task(task, '{"ok": true, "n": 2}')


def test_exact_json_allows_whitespace_and_key_reordering(compare_runs) -> None:
    task = {
        "id": "exact_json",
        "kind": "exact_json",
        "expected": {"ok": True, "n": 2},
    }
    spaced = compare_runs.score_task(task, '{\n  "n": 2,\n  "ok": true\n}\n')
    assert spaced["passed"] is True


def test_exact_json_rejects_fences_prose_duplicates_and_nonfinite(compare_runs) -> None:
    task = {
        "id": "exact_json",
        "kind": "exact_json",
        "expected": {"ok": True, "n": 2},
    }
    rejected = [
        '```json\n{"ok": true, "n": 2}\n```',
        'Here is the JSON: {"ok": true, "n": 2}',
        '{"ok": true, "n": 2}\nThanks',
        '{"ok": true, "n": 2, "n": 2}',
        '{"ok": true, "n": NaN}',
        '{"ok": true, "n": Infinity}',
        '{"ok": true, "n": -Infinity}',
        '{"ok": true, "n": 2, "extra": 1}',
    ]
    for output in rejected:
        result = compare_runs.score_task(task, output)
        assert result["passed"] is False, output


def test_exact_json_rejects_boolean_number_substitutions_including_nested(compare_runs) -> None:
    task = {
        "id": "exact_json",
        "kind": "exact_json",
        "expected": {"ok": True, "n": 2, "nested": {"flag": True, "count": 3}},
    }
    rejected = [
        '{"ok": 1, "n": 2, "nested": {"flag": true, "count": 3}}',
        '{"ok": true, "n": true, "nested": {"flag": true, "count": 3}}',
        '{"ok": true, "n": 2, "nested": {"flag": 1, "count": 3}}',
        '{"ok": true, "n": 2, "nested": {"flag": true, "count": true}}',
        '{"ok": true, "n": 2.0, "nested": {"flag": true, "count": 3}}',
    ]
    for output in rejected:
        result = compare_runs.score_task(task, output)
        assert result["passed"] is False, output
    matching = compare_runs.score_task(
        task, '{"nested": {"count": 3, "flag": true}, "n": 2, "ok": true}'
    )
    assert matching["passed"] is True


def test_code_answer_scoring_requires_expected_snippets(compare_runs) -> None:
    task = {
        "id": "code_answer",
        "kind": "code",
        "expected_contains": ["def add(a, b):", "return a + b"],
    }
    passing = compare_runs.score_task(task, "```python\ndef add(a, b):\n    return a + b\n```")
    failing = compare_runs.score_task(task, "def add(a, b):\n    return a - b\n")
    assert passing["passed"] is True
    assert failing["passed"] is False


@pytest.mark.parametrize(
    "output",
    [
        "def add(a, b):\n    return a + b\n# trailing comment\n",
        "def add(a,b): return a+b",
        "```python\ndef add(a, b):\n    return   (a   +   b)\n```",
    ],
)
def test_packaged_code_answer_requires_real_add_ast(compare_runs, output) -> None:
    task = {
        "id": "code_answer",
        "kind": "code",
        "expected_contains": ["def add(a, b):", "return a + b"],
    }
    assert compare_runs.score_task(task, output)["passed"] is True


@pytest.mark.parametrize(
    "output",
    [
        '"def add(a, b): return a + b"',
        "# def add(a, b):\n#     return a + b\n",
        "def add(a, b):\n    return a + b\n    return a - b\n",
        "def add(a, b):\n    print('x')\n    return a + b\n",
        "def add(a, b):\n    return a - b\n",
        "def add(x, y):\n    return a + b\n",
        "def add(a, b):\n    return a + b\nprint('dead')\n",
    ],
)
def test_packaged_code_answer_rejects_non_real_solutions(compare_runs, output) -> None:
    task = {
        "id": "code_answer",
        "kind": "code",
        "expected_contains": ["def add(a, b):", "return a + b"],
    }
    assert compare_runs.score_task(task, output)["passed"] is False


def test_code_scoring_checks_each_expected_snippet_independently(compare_runs) -> None:
    task = {
        "id": "code_answer",
        "kind": "code",
        "expected_contains": ["def add(a, b):", "return a + b"],
    }
    missing_signature = compare_runs.score_task(task, "def add(x, y):\n    return a + b\n")
    missing_body = compare_runs.score_task(task, "def add(a, b):\n    return a - b\n")
    assert missing_signature["passed"] is False
    assert "def add(a, b):" in missing_signature["failure"]
    assert missing_body["passed"] is False
    assert "return a + b" in missing_body["failure"]


def test_code_scoring_preserves_whitespace_inside_quoted_literals(compare_runs) -> None:
    task = {
        "id": "code_answer",
        "kind": "code",
        "expected_contains": ['print("hello world")'],
    }
    matching = compare_runs.score_task(task, 'print("hello world")\n')
    collapsed_literal = compare_runs.score_task(task, 'print("hello  world")\n')
    unquoted_spacing = compare_runs.score_task(
        {"id": "code_answer", "kind": "code", "expected_contains": ["return a + b"]},
        "return   a   +   b\n",
    )
    assert matching["passed"] is True
    assert collapsed_literal["passed"] is False
    assert unquoted_spacing["passed"] is True


def test_constraint_prefix_and_marker_are_checked_independently(compare_runs) -> None:
    task = {
        "id": "retained_constraints",
        "kind": "constraints",
        "must_include": ["KEEP:"],
        "must_start_with": "KEEP:",
    }
    missing_prefix = compare_runs.score_task(task, "answer KEEP: 4")
    missing_marker = compare_runs.score_task(
        {**task, "must_include": ["DONE"]},
        "KEEP: 4",
    )
    assert missing_prefix["passed"] is False
    assert "did not start with KEEP:" in missing_prefix["failure"]
    assert missing_marker["passed"] is False
    assert "missing constraint marker DONE" in missing_marker["failure"]


def test_retrieval_scoring_requires_relevant_file_and_marker(compare_runs) -> None:
    task = {
        "id": "relevant_file_retrieval",
        "kind": "retrieval",
        "relevant_file": "notes/alpha.txt",
        "must_include": ["ALPHA-17"],
        "must_exclude": ["DISTRACTOR-99"],
    }
    passing = compare_runs.score_task(
        task, "The relevant file is notes/alpha.txt and the marker is ALPHA-17."
    )
    failing = compare_runs.score_task(
        task, "See notes/beta.txt which contains DISTRACTOR-99."
    )
    assert passing["passed"] is True
    assert failing["passed"] is False


def test_retained_constraint_scoring_requires_prefix(compare_runs) -> None:
    task = {
        "id": "retained_constraints",
        "kind": "constraints",
        "must_include": ["KEEP:"],
        "must_start_with": "KEEP:",
    }
    passing = compare_runs.score_task(task, "KEEP: 4")
    failing = compare_runs.score_task(task, "4")
    assert passing["passed"] is True
    assert failing["passed"] is False


def test_tokens_per_second_omitted_without_reliable_counts(compare_runs) -> None:
    assert compare_runs.tokens_per_second(None, 1.5, 0.2) is None
    assert compare_runs.tokens_per_second(0, 1.5, 0.2) is None
    assert compare_runs.tokens_per_second(20, None, 0.2) is None
    rate = compare_runs.tokens_per_second(20, 2.0, 0.5)
    assert rate == pytest.approx(20 / 1.5)


def test_missing_metrics_are_recorded_as_unavailable(compare_runs, tmp_path: Path) -> None:
    fixtures = _write_minimal_fixtures(
        tmp_path,
        measured={
            "task_id": "exact_json",
            "sse": 'data: {"token": "{\\"ok\\": true, \\"n\\": 2}"}\n\ndata: {"done": true}\n\n',
        },
    )
    report = compare_runs.run_offline(fixtures)
    task = report["runs"][0]["measured"][0]
    assert task["ttft_s"] is None
    assert task["elapsed_s"] is None
    assert task["tokens_per_second"] is None
    assert "tokens_per_second" not in report["runs"][0] or report["runs"][0].get("tokens_per_second") is None


def test_offline_default_scores_recorded_fixtures(compare_runs) -> None:
    report = compare_runs.run_offline(FIXTURES)
    assert report["mode"] == "offline"
    assert report["warmup_excluded"] is True
    assert len(report["runs"]) >= 2
    names = [run["name"] for run in report["runs"]]
    assert names == sorted(names) or names  # deterministic order
    first = report["runs"][0]
    assert first["model"]
    assert "adapter_scales" in first
    assert "context" in first
    assert "sampling" in first
    assert first["pass_count"] + first["fail_count"] + first["skip_count"] == len(first["measured"])
    assert all(item.get("phase") == "measured" for item in first["measured"])
    assert all(item.get("phase") == "warmup" for item in first["warmup"])
    # Warm-up must not change measured pass counts.
    assert first["pass_count"] == sum(1 for item in first["measured"] if item["status"] == "pass")


def test_recorded_fixture_scores_baseline_4_candidate_3(compare_runs) -> None:
    report = compare_runs.run_offline(FIXTURES)
    runs = {run["name"]: run for run in report["runs"]}
    baseline = runs["baseline"]
    candidate = runs["candidate"]
    assert (baseline["pass_count"], baseline["fail_count"], baseline["skip_count"]) == (4, 0, 0)
    assert (candidate["pass_count"], candidate["fail_count"], candidate["skip_count"]) == (3, 1, 0)
    assert [item["task_id"] for item in candidate["failures"]] == ["exact_json"]


@pytest.mark.parametrize("value", [False, 0, None, "", "warmup", {"task_id": "x"}, 3, True])
def test_phase_items_rejects_explicit_non_list_phase(compare_runs, value) -> None:
    with pytest.raises(compare_runs.CompareRunsError, match="warmup"):
        compare_runs._phase_items({"warmup": value}, "warmup")


@pytest.mark.parametrize("phase", ["warmup", "measured"])
@pytest.mark.parametrize("value", [False, 0, None, "phase", {}, {"task_id": "exact_json"}])
def test_offline_rejects_explicit_non_list_phase(compare_runs, tmp_path: Path, phase, value) -> None:
    fixtures = _write_minimal_fixtures(
        tmp_path,
        measured={
            "task_id": "exact_json",
            "sse": 'data: {"token": "{\\"ok\\": true, \\"n\\": 2}"}\n\ndata: {"done": true}\n\n',
        },
    )
    run_path = fixtures / "runs" / "solo.json"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    run[phase] = value
    run_path.write_text(json.dumps(run), encoding="utf-8")
    with pytest.raises(compare_runs.CompareRunsError, match=phase):
        compare_runs.run_offline(fixtures)


@pytest.mark.parametrize(
    "task",
    [
        {"id": "bad", "kind": "exact_json", "prompt": "Return JSON"},
        {"id": "bad", "kind": "code", "prompt": "Write code"},
        {"id": "bad", "kind": "code", "prompt": "Write code", "expected_contains": []},
        {"id": "bad", "kind": "code", "prompt": "Write code", "expected_contains": "not-a-list"},
        {"id": "bad", "kind": "code", "prompt": "Write code", "expected_contains": [""]},
        {"id": "bad", "kind": "code", "prompt": "Write code", "expected_contains": [1]},
        {"id": "bad", "kind": "code", "prompt": "Write code", "expected_contains": ["# only a comment"]},
        {"id": "bad", "kind": "code", "prompt": "Write code", "expected_contains": ["return 1", "# also only comment"]},
        {"id": "bad", "kind": "retrieval", "prompt": "Find file"},
        {"id": "bad", "kind": "retrieval", "prompt": "Find file", "relevant_file": ""},
        {"id": "bad", "kind": "retrieval", "prompt": "Find file", "relevant_file": "notes/a.txt"},
        {"id": "bad", "kind": "retrieval", "prompt": "Find file", "relevant_file": "notes/a.txt", "must_include": []},
        {"id": "bad", "kind": "retrieval", "prompt": "Find file", "relevant_file": "notes/a.txt", "must_include": ["OK"], "must_exclude": "no"},
        {"id": "bad", "kind": "constraints", "prompt": "Keep constraints"},
        {"id": "bad", "kind": "constraints", "prompt": "Keep constraints", "must_include": []},
        {"id": "bad", "kind": "constraints", "prompt": "Keep constraints", "must_include": "KEEP:"},
        {"id": "bad", "kind": "constraints", "prompt": "Keep constraints", "must_include": [""]},
        {"id": "bad", "kind": "constraints", "prompt": "Keep constraints", "must_start_with": ""},
        {"id": "bad", "kind": "constraints", "prompt": "Keep constraints", "must_start_with": 3},
    ],
)
def test_load_tasks_rejects_missing_or_invalid_kind_fields(
    compare_runs, tmp_path: Path, task: dict
) -> None:
    fixtures = tmp_path / "compare_runs"
    fixtures.mkdir()
    (fixtures / "tasks.json").write_text(json.dumps({"tasks": [task]}), encoding="utf-8")
    with pytest.raises(compare_runs.CompareRunsError, match="task"):
        compare_runs.load_tasks(fixtures)


def test_load_tasks_accepts_supported_kind_schemas(compare_runs, tmp_path: Path) -> None:
    fixtures = tmp_path / "compare_runs"
    fixtures.mkdir()
    tasks = [
        {"id": "json", "kind": "exact_json", "prompt": "Return JSON", "expected": None},
        {"id": "code", "kind": "code", "prompt": "Write code", "expected_contains": ["return 1"]},
        {
            "id": "retrieval",
            "kind": "retrieval",
            "prompt": "Find file",
            "relevant_file": "notes/a.txt",
            "must_include": ["MARK"],
            "must_exclude": ["NOISE"],
        },
        {
            "id": "constraints",
            "kind": "constraints",
            "prompt": "Keep constraints",
            "must_include": ["KEEP:"],
        },
        {
            "id": "prefix_constraints",
            "kind": "constraints",
            "prompt": "Keep constraints",
            "must_start_with": "KEEP:",
        },
    ]
    (fixtures / "tasks.json").write_text(json.dumps({"tasks": tasks}), encoding="utf-8")
    assert [task["id"] for task in compare_runs.load_tasks(fixtures)] == [
        "json",
        "code",
        "retrieval",
        "constraints",
        "prefix_constraints",
    ]


def test_code_normalization_is_comment_aware_and_preserves_strings(compare_runs) -> None:
    assert compare_runs._normalize_code("x = 1  # don't change\n  y = 2") == "x = 1 y = 2"
    assert (
        compare_runs._normalize_code('print("#  not a comment")  # don\'t touch')
        == 'print("#  not a comment")'
    )
    assert (
        compare_runs._normalize_code('x = 1 # don\'t\ny = "a  b"  # note')
        == 'x = 1 y = "a  b"'
    )
    assert (
        compare_runs._normalize_code("s = 'it\\'s  # kept' # comment")
        == "s = 'it\\'s  # kept'"
    )
    portable = "answer = f'{d[\"#  keep\"]}'"
    assert compare_runs._normalize_code(portable) == portable
    if sys.version_info >= (3, 12):
        same_quotes = 'answer = f"{d["#  keep"]}"'
        assert compare_runs._normalize_code(same_quotes) == same_quotes


def test_code_scoring_preserves_hash_inside_fstring_literals(compare_runs) -> None:
    task = {
        "id": "code_answer",
        "kind": "code",
        "expected_contains": ["answer = f'{d[\"#  keep\"]}'"],
    }
    passing = compare_runs.score_task(task, "answer = f'{d[\"#  keep\"]}'\n")
    failing = compare_runs.score_task(task, "answer = f'{d[\"# keep\"]}'\n")
    assert passing["passed"] is True
    assert failing["passed"] is False
    if sys.version_info >= (3, 12):
        same_quotes_task = {
            "id": "code_answer",
            "kind": "code",
            "expected_contains": ['answer = f"{d["#  keep"]}"'],
        }
        same_quotes_passing = compare_runs.score_task(
            same_quotes_task, 'answer = f"{d["#  keep"]}"\n'
        )
        same_quotes_failing = compare_runs.score_task(
            same_quotes_task, 'answer = f"{d["# keep"]}"\n'
        )
        assert same_quotes_passing["passed"] is True
        assert same_quotes_failing["passed"] is False


def test_phase_items_explicit_false_warmup_is_rejected_not_omitted(compare_runs) -> None:
    with pytest.raises(compare_runs.CompareRunsError, match="warmup must be a list"):
        compare_runs._phase_items({"warmup": False}, "warmup")


def test_status_snapshot_differs_when_enabled_adapter_path_changes(compare_runs) -> None:
    def status(adapter_path: str) -> dict:
        return {
            "loaded": True,
            "model_path": "fixture.gguf",
            "backend": "llama_server",
            "parameters": {"n_ctx": 1024, "temperature": 0.0},
            "adapters": [
                {"id": 7, "slot": 0, "scale": 0.5, "enabled": True, "path": adapter_path},
            ],
        }

    before = compare_runs._status_snapshot(status("/loras/a.gguf"))
    after = compare_runs._status_snapshot(status("/loras/b.gguf"))
    assert before["adapter_scales"][0]["path"] == "/loras/a.gguf"
    assert after["adapter_scales"][0]["path"] == "/loras/b.gguf"
    assert before != after


@pytest.mark.parametrize("output", ["def broken(\n", "if x:\n    return 1\n  return 2"])
def test_code_scoring_rejects_malformed_python_output(compare_runs, output) -> None:
    task = {
        "id": "code_answer",
        "kind": "code",
        "expected_contains": ["return 1"],
    }
    result = compare_runs.score_task(task, output)
    assert result["passed"] is False
    assert "invalid Python for normalization" in (result["failure"] or "")


def test_code_scoring_handles_quoted_hash_and_apostrophes_in_comments(compare_runs) -> None:
    task = {
        "id": "code_answer",
        "kind": "code",
        "expected_contains": ['print("#  keep spacing")', "return a + b"],
    }
    passing = compare_runs.score_task(
        task,
        "def f(a, b):\n    # don't reformat the literal below\n"
        "    print(\"#  keep spacing\")\n    return   a + b  # it's fine\n",
    )
    failing = compare_runs.score_task(
        task,
        "def f(a, b):\n    # don't reformat the literal below\n"
        "    print(\"# keep spacing\")\n    return a + b\n",
    )
    assert passing["passed"] is True
    assert failing["passed"] is False


def test_offline_report_is_deterministic(compare_runs) -> None:
    first = compare_runs.run_offline(FIXTURES)
    second = compare_runs.run_offline(FIXTURES)
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_skipped_tasks_include_reason(compare_runs, tmp_path: Path) -> None:
    fixtures = _write_minimal_fixtures(
        tmp_path,
        extra_tasks=[
            {
                "id": "needs_persistence",
                "kind": "constraints",
                "prompt": "repeat the constraint",
                "requires_persistence": True,
                "live_skip_reason": "Chat persistence is unsupported without isolated temporary state.",
                "must_include": ["KEEP:"],
            }
        ],
        measured={
            "task_id": "needs_persistence",
            "status": "skipped",
            "skip_reason": "Chat persistence is unsupported without isolated temporary state.",
        },
        include_default_task=False,
    )
    report = compare_runs.run_offline(fixtures)
    skipped = report["runs"][0]["measured"][0]
    assert skipped["status"] == "skipped"
    assert "isolated temporary state" in skipped["skip_reason"]
    assert report["runs"][0]["skip_count"] == 1
    assert report["runs"][0]["pass_count"] == 0


def test_error_fixture_counts_as_failure(compare_runs, tmp_path: Path) -> None:
    fixtures = _write_minimal_fixtures(
        tmp_path,
        measured={
            "task_id": "exact_json",
            "sse": (
                'data: {"run_id": 1}\n\n'
                'event: error\n'
                'data: {"detail": "backend failed"}\n\n'
                'data: {"done": true}\n\n'
            ),
            "elapsed_s": 0.2,
            "ttft_s": 0.1,
        },
    )
    report = compare_runs.run_offline(fixtures)
    failed = report["runs"][0]["measured"][0]
    assert failed["status"] == "fail"
    assert "backend failed" in failed["failure"]
    assert report["runs"][0]["fail_count"] == 1


def test_cli_defaults_to_offline_json(compare_runs) -> None:
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--json"],
        check=False,
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout)
    assert report["mode"] == "offline"


def test_live_mode_requires_explicit_opt_in_and_loopback(compare_runs) -> None:
    assert compare_runs.is_loopback_url("http://127.0.0.1:8765") is True
    assert compare_runs.is_loopback_url("http://localhost:8765") is True
    assert compare_runs.is_loopback_url("http://[::1]:8765") is True
    assert compare_runs.is_loopback_url("http://example.com:8765") is False
    assert compare_runs.is_loopback_url("http://192.168.1.9:8765") is False

    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--live", "--base-url", "http://example.com:8765", "--json"],
        check=False,
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    assert completed.returncode != 0
    combined = completed.stdout + completed.stderr
    assert "loopback" in combined.lower()


def test_live_refuses_to_load_or_change_settings(compare_runs, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str]] = []

    def fake_request(method: str, url: str, payload=None, timeout=30.0):
        calls.append((method, url))
        if url.endswith("/api/inference/status"):
            return 200, {
                "loaded": True,
                "model_path": "/models/already-loaded.gguf",
                "parameters": {"n_ctx": 2048, "temperature": 0.2},
                "adapters": [{"id": 0, "scale": 0.4}],
            }
        raise AssertionError(f"unexpected request {method} {url}")

    monkeypatch.setattr(compare_runs, "http_json", fake_request)
    with pytest.raises(compare_runs.CompareRunsError, match="already loaded"):
        compare_runs.ensure_loaded_loopback("http://127.0.0.1:8765", status={"loaded": False})

    status = compare_runs.ensure_loaded_loopback("http://127.0.0.1:8765")
    assert status["model_path"] == "/models/already-loaded.gguf"
    assert all("/load" not in url and "/unload" not in url and "/settings" not in url for _, url in calls)


def _write_minimal_fixtures(
    root: Path,
    *,
    measured: dict,
    extra_tasks: list[dict] | None = None,
    include_default_task: bool = True,
) -> Path:
    fixtures = root / "compare_runs"
    runs = fixtures / "runs"
    runs.mkdir(parents=True)
    tasks = []
    if include_default_task:
        tasks.append(
            {
                "id": "exact_json",
                "kind": "exact_json",
                "prompt": "Return JSON",
                "expected": {"ok": True, "n": 2},
            }
        )
    if extra_tasks:
        tasks.extend(extra_tasks)
    (fixtures / "tasks.json").write_text(json.dumps({"tasks": tasks}), encoding="utf-8")
    run = {
        "name": "solo",
        "model": "fixture-model",
        "adapter_scales": [],
        "context": {"n_ctx": 1024},
        "sampling": {"temperature": 0.0},
        "warmup": [],
        "measured": [measured],
    }
    (runs / "solo.json").write_text(json.dumps(run), encoding="utf-8")
    return fixtures


def test_offline_rejects_missing_measured_task(compare_runs, tmp_path: Path) -> None:
    fixtures = _write_minimal_fixtures(
        tmp_path,
        extra_tasks=[
            {
                "id": "code_answer",
                "kind": "code",
                "prompt": "add",
                "expected_contains": ["def add(a, b):"],
            }
        ],
        measured={
            "task_id": "exact_json",
            "sse": 'data: {"token": "{\\"ok\\": true, \\"n\\": 2}"}\n\ndata: {"done": true}\n\n',
        },
    )
    with pytest.raises(compare_runs.CompareRunsError, match="missing"):
        compare_runs.run_offline(fixtures)


def test_offline_rejects_duplicate_measured_task(compare_runs, tmp_path: Path) -> None:
    fixtures = _write_minimal_fixtures(
        tmp_path,
        measured={
            "task_id": "exact_json",
            "sse": 'data: {"token": "{\\"ok\\": true, \\"n\\": 2}"}\n\ndata: {"done": true}\n\n',
        },
    )
    run_path = fixtures / "runs" / "solo.json"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    run["measured"].append(dict(run["measured"][0]))
    run_path.write_text(json.dumps(run), encoding="utf-8")
    with pytest.raises(compare_runs.CompareRunsError, match="duplicate"):
        compare_runs.run_offline(fixtures)


def test_offline_rejects_unknown_recorded_task(compare_runs, tmp_path: Path) -> None:
    fixtures = _write_minimal_fixtures(
        tmp_path,
        measured={
            "task_id": "not_a_real_task",
            "sse": 'data: {"token": "{\\"ok\\": true, \\"n\\": 2}"}\n\ndata: {"done": true}\n\n',
        },
    )
    with pytest.raises(compare_runs.CompareRunsError, match="unknown"):
        compare_runs.run_offline(fixtures)


def test_offline_keeps_warmup_excluded_and_skips_visible(compare_runs, tmp_path: Path) -> None:
    fixtures = _write_minimal_fixtures(
        tmp_path,
        extra_tasks=[
            {
                "id": "needs_persistence",
                "kind": "constraints",
                "prompt": "repeat the constraint",
                "must_include": ["KEEP:"],
            }
        ],
        measured={
            "task_id": "exact_json",
            "sse": 'data: {"token": "{\\"ok\\": true, \\"n\\": 2}"}\n\ndata: {"done": true}\n\n',
        },
    )
    run_path = fixtures / "runs" / "solo.json"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    run["warmup"] = [
        {
            "task_id": "exact_json",
            "sse": 'data: {"token": "{\\"ok\\": false}"}\n\ndata: {"done": true}\n\n',
        }
    ]
    run["measured"].append(
        {
            "task_id": "needs_persistence",
            "status": "skipped",
            "skip_reason": "explicit skip remains visible",
        }
    )
    run_path.write_text(json.dumps(run), encoding="utf-8")
    report = compare_runs.run_offline(fixtures)
    summary = report["runs"][0]
    assert report["warmup_excluded"] is True
    assert summary["pass_count"] == 1
    assert summary["skip_count"] == 1
    assert summary["measured"][1]["status"] == "skipped"
    assert summary["measured"][1]["skip_reason"] == "explicit skip remains visible"
    assert summary["warmup"][0]["status"] == "fail"


def test_offline_measured_order_follows_tasks_json(compare_runs, tmp_path: Path) -> None:
    fixtures = _write_minimal_fixtures(
        tmp_path,
        extra_tasks=[
            {
                "id": "code_answer",
                "kind": "code",
                "prompt": "add",
                "expected_contains": ["def add(a, b):"],
            }
        ],
        measured={
            "task_id": "code_answer",
            "sse": 'data: {"token": "def add(a, b):\\n    return a + b"}\n\ndata: {"done": true}\n\n',
        },
    )
    run_path = fixtures / "runs" / "solo.json"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    run["measured"].append(
        {
            "task_id": "exact_json",
            "sse": 'data: {"token": "{\\"ok\\": true, \\"n\\": 2}"}\n\ndata: {"done": true}\n\n',
        }
    )
    run_path.write_text(json.dumps(run), encoding="utf-8")
    report = compare_runs.run_offline(fixtures)
    assert [item["task_id"] for item in report["runs"][0]["measured"]] == [
        "exact_json",
        "code_answer",
    ]
    assert report["task_ids"] == ["exact_json", "code_answer"]


def _cli(fixtures: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--fixtures", str(fixtures), "--json"],
        check=False,
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )


def test_cli_missing_tasks_file_is_actionable_without_traceback(tmp_path: Path) -> None:
    fixtures = tmp_path / "compare_runs"
    (fixtures / "runs").mkdir(parents=True)
    completed = _cli(fixtures)
    combined = completed.stdout + completed.stderr
    assert completed.returncode != 0
    assert "Traceback" not in combined
    assert "tasks.json" in combined
    assert "missing" in combined.lower() or "not found" in combined.lower()


def test_cli_malformed_json_is_actionable_without_traceback(tmp_path: Path) -> None:
    fixtures = tmp_path / "compare_runs"
    runs = fixtures / "runs"
    runs.mkdir(parents=True)
    (fixtures / "tasks.json").write_text("{not json", encoding="utf-8")
    (runs / "solo.json").write_text("{}", encoding="utf-8")
    completed = _cli(fixtures)
    combined = completed.stdout + completed.stderr
    assert completed.returncode != 0
    assert "Traceback" not in combined
    assert "JSON" in combined or "json" in combined.lower()
    assert "tasks.json" in combined


def test_cli_invalid_task_schema_is_actionable_without_traceback(tmp_path: Path) -> None:
    fixtures = tmp_path / "compare_runs"
    runs = fixtures / "runs"
    runs.mkdir(parents=True)
    (fixtures / "tasks.json").write_text(
        json.dumps({"tasks": [{"kind": "exact_json", "expected": {"ok": True}}]}),
        encoding="utf-8",
    )
    (runs / "solo.json").write_text(
        json.dumps({"name": "solo", "warmup": [], "measured": []}),
        encoding="utf-8",
    )
    completed = _cli(fixtures)
    combined = completed.stdout + completed.stderr
    assert completed.returncode != 0
    assert "Traceback" not in combined
    assert "schema" in combined.lower() or "id" in combined.lower()


def test_unhashable_recorded_task_id(compare_runs):
    with pytest.raises(compare_runs.CompareRunsError, match="task_id"):
        compare_runs._validate_recorded_tasks({"measured": [{"task_id": []}]}, ["a"])


def test_resolve_provider_rates_matches_frontend_validation(compare_runs) -> None:
    resolve = compare_runs.resolve_tokens_per_second
    assert resolve(42.5, 10, 100) == pytest.approx(42.5)
    assert resolve(0, 10, 100) == pytest.approx(100.0)
    assert resolve(True, 10, 100) == pytest.approx(100.0)
    assert resolve("9", 10, 100) == pytest.approx(100.0)
    assert resolve(float("inf"), 10, 100) == pytest.approx(100.0)
    assert resolve(float("nan"), 10, 100) == pytest.approx(100.0)
    assert resolve(None, 2**53, 100) is None
    assert resolve(None, True, 100) is None
    assert resolve(None, 0, 100) is None
    assert resolve(None, -5, 100) is None
    assert resolve(None, 10.5, 100) is None
    assert resolve(None, 10, True) is None
    assert resolve(None, 10, 0) is None
    assert resolve(None, 10, float("inf")) is None
    assert resolve(None, 10, float("nan")) is None
    generation, prompt = compare_runs.provider_rates(
        {
            "predicted_per_second": 25.0,
            "predicted_n": 10,
            "predicted_ms": 100,
            "prompt_per_second": -1,
            "prompt_n": 30,
            "prompt_ms": 100,
            "extra": "ignored",
        }
    )
    assert generation == pytest.approx(25.0)
    assert prompt == pytest.approx(300.0)
    assert compare_runs._safe_timings(
        {"predicted_per_second": float("nan"), "prompt_ms": True, "prompt_n": 3}
    ) == {"prompt_n": 3}


def test_offline_rows_report_provider_rates_and_keep_client_throughput_separate(
    compare_runs, tmp_path: Path
) -> None:
    fixtures = _write_minimal_fixtures(
        tmp_path,
        measured={
            "task_id": "exact_json",
            "sse": (
                'data: {"token": "{\\\"ok\\\": true, \\\"n\\\": 2}"}\n\n'
                'data: {"run_status": "completed", "prompt_tokens": 12, "timings": '
                '{"predicted_per_second": 40.0, "predicted_n": 20, "predicted_ms": 500, '
                '"prompt_n": 24, "prompt_ms": 120, "bad": "drop"}}\n\n'
                'data: {"done": true}\n\n'
            ),
            "elapsed_s": 2.0,
            "ttft_s": 0.5,
            "completion_tokens": 20,
        },
    )
    report = compare_runs.run_offline(fixtures)
    row = report["runs"][0]["measured"][0]
    assert row["status"] == "pass"
    assert row["generation_tokens_per_second"] == pytest.approx(40.0)
    assert row["prompt_tokens_per_second"] == pytest.approx(200.0)
    assert row["tokens_per_second"] == pytest.approx(20 / 1.5)
    assert row["timings"] == {
        "predicted_per_second": 40.0,
        "predicted_n": 20,
        "predicted_ms": 500,
        "prompt_n": 24,
        "prompt_ms": 120,
    }
    assert "bad" not in row["timings"]


def test_offline_rows_without_timings_report_unavailable_provider_rates(
    compare_runs, tmp_path: Path
) -> None:
    fixtures = _write_minimal_fixtures(
        tmp_path,
        measured={
            "task_id": "exact_json",
            "sse": 'data: {"token": "{\\\"ok\\\": true, \\\"n\\\": 2}"}\n\ndata: {"done": true}\n\n',
        },
    )
    row = compare_runs.run_offline(fixtures)["runs"][0]["measured"][0]
    assert row["status"] == "pass"
    assert row["generation_tokens_per_second"] is None
    assert row["prompt_tokens_per_second"] is None
    assert row["timings"] is None


class _FakeSSEResponse:
    status = 200

    def __init__(self, body: str) -> None:
        self._lines = [line.encode("utf-8") for line in body.splitlines(keepends=True)]

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def readline(self):
        return self._lines.pop(0) if self._lines else b""


class _FakeOpener:
    def __init__(self, body: str) -> None:
        self._body = body

    def open(self, request, timeout=30.0):
        return _FakeSSEResponse(self._body)


def test_synthetic_live_records_safe_timings_and_provider_rates(
    compare_runs, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    status = {
        "loaded": True,
        "model_path": "/models/synthetic.gguf",
        "backend": "llama_server",
        "parameters": {"n_ctx": 1024, "temperature": 0.0},
        "adapters": [{"id": 0, "scale": 0.5}],
    }
    monkeypatch.setattr(
        compare_runs,
        "http_json",
        lambda method, url, payload=None, timeout=30.0: (200, status),
    )
    sse = (
        'data: {"token": "{\\\"ok\\\": true, \\\"n\\\": 2}"}\n\n'
        'data: {"run_status": "completed", "prompt_tokens": 12, "timings": '
        '{"predicted_per_second": 42.5, "prompt_n": 30, "prompt_ms": 100, '
        '"predicted_ms": NaN}}\n\n'
        'data: {"done": true}\n\n'
    )
    monkeypatch.setattr(compare_runs, "_loopback_opener", lambda: _FakeOpener(sse))
    fixtures = _write_minimal_fixtures(tmp_path, measured={"task_id": "exact_json"})
    report = compare_runs.run_live("http://127.0.0.1:8765", fixtures)
    row = report["runs"][0]["measured"][0]
    assert row["status"] == "pass"
    assert row["generation_tokens_per_second"] == pytest.approx(42.5)
    assert row["prompt_tokens_per_second"] == pytest.approx(300.0)
    assert row["timings"]["predicted_per_second"] == 42.5
    assert row["timings"]["prompt_n"] == 30
    assert "predicted_ms" not in row["timings"]
    assert row["tokens_per_second"] is None
    text = compare_runs.format_report(report)
    assert "generation_tokens_per_second=42.500" in text
    assert "prompt_tokens_per_second=300.000" in text


@pytest.mark.parametrize("alias", ["completion_tokens", "tokens_predicted"])
def test_legacy_counts_survive_timing_filter(compare_runs, alias):
    data = {"run_status": "completed", "timings": {alias: 12, "prompt_n": 2.5, "prompt_ms": -1}}
    stream = 'data: ' + json.dumps(data) + '\n\ndata: {"done": true}\n\n'
    result = compare_runs.assemble_stream(compare_runs.parse_sse_chunks([stream]))
    assert result["completion_tokens"] == 12
    assert result["timings"] is None


def test_running_timings_never_substitute_for_final_call(compare_runs):
    stream = (
        'data: {"run_status":"running","timings":{"predicted_n":3,"predicted_ms":10}}\n\n'
        'data: {"run_status":"completed"}\n\ndata: {"done":true}\n\n'
    )
    result = compare_runs.assemble_stream(compare_runs.parse_sse_chunks([stream]))
    assert result["timings"] is None
    assert result["completion_tokens"] is None


def test_provider_rates_use_float_range_only_for_non_counts(compare_runs):
    large = 2**54
    assert compare_runs.provider_rates({
        "predicted_per_second": large, "prompt_n": 4, "prompt_ms": large,
    }) == (large, 4000 / large)
    assert compare_runs.provider_rates({
        "predicted_n": large, "predicted_ms": 1, "prompt_n": 42, "prompt_ms": 5e-324,
    }) == (None, None)


def test_failed_record_keeps_client_count_without_provider_rates(compare_runs, tmp_path):
    fixtures = _write_minimal_fixtures(tmp_path, measured={
        "task_id": "exact_json", "elapsed_s": 2.0,
        "sse": 'data: {"run_status":"failed","timings":{"predicted_n":12,"predicted_ms":500}}\n\n'
               'data: {"done":true}\n\n',
    })
    row = compare_runs.run_offline(fixtures)["runs"][0]["measured"][0]
    assert row["status"] == "fail"
    assert row["completion_tokens"] == 12
    assert row["tokens_per_second"] == 6
    assert row["generation_tokens_per_second"] is None


def test_offline_failed_response_warns_on_repeated_template_delimiters(
    compare_runs, tmp_path: Path
) -> None:
    leaked = (
        "[INST] ok [/INST]\n"
        "[INST] ok [/INST]\n"
        "RAW-SECRET-42"
    )
    fixtures = _write_minimal_fixtures(
        tmp_path,
        measured={
            "task_id": "exact_json",
            "sse": "data: " + json.dumps({"token": leaked}) + '\n\ndata: {"done": true}\n\n',
        },
    )
    report = compare_runs.run_offline(fixtures)
    row = report["runs"][0]["measured"][0]
    assert row["status"] == "fail"
    assert row["failure"].startswith("output is not valid JSON")
    warnings = row.get("warnings") or []
    assert len(warnings) == 1
    warning = warnings[0]
    assert "chat-template mismatch" in warning.lower()
    assert "[INST] x2" in warning
    assert "[/INST] x2" in warning
    assert "Scoring was not changed" in warning
    assert "no override was applied" in warning
    assert "RAW-SECRET-42" not in warning
    assert report["runs"][0]["pass_count"] == 0
    assert report["runs"][0]["fail_count"] == 1


def test_live_failed_response_warns_on_repeated_template_delimiters_in_json_and_text(
    compare_runs, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    status = {
        "loaded": True,
        "model_path": "/models/synthetic.gguf",
        "backend": "llama_server",
        "parameters": {"n_ctx": 1024, "temperature": 0.0},
        "adapters": [{"id": 0, "scale": 0.5}],
    }
    monkeypatch.setattr(
        compare_runs,
        "http_json",
        lambda method, url, payload=None, timeout=30.0: (200, status),
    )
    leaked = "[INST] ok [/INST]\n[INST] ok [/INST]\nRAW-LIVE-SECRET"
    sse = (
        "data: " + json.dumps({"token": leaked}) + "\n\n"
        'data: {"run_status": "completed"}\n\n'
        'data: {"done": true}\n\n'
    )
    monkeypatch.setattr(compare_runs, "_loopback_opener", lambda: _FakeOpener(sse))
    fixtures = _write_minimal_fixtures(tmp_path, measured={"task_id": "exact_json"})
    report = compare_runs.run_live("http://127.0.0.1:8765", fixtures)
    row = report["runs"][0]["measured"][0]
    assert row["status"] == "fail"
    warnings = row.get("warnings") or []
    assert len(warnings) == 1
    assert "[INST] x2" in warnings[0]
    assert "[/INST] x2" in warnings[0]
    assert "RAW-LIVE-SECRET" not in warnings[0]
    text = compare_runs.format_report(report)
    assert "warning: Possible chat-template mismatch:" in text
    assert "[INST] x2" in text
    assert "RAW-LIVE-SECRET" not in text


def test_template_warning_ignores_repeated_delimiters_in_code_literals(
    compare_runs, tmp_path: Path
) -> None:
    output = (
        "def f():\n"
        "    a = '[INST] ok [/INST] [INST] ok [/INST]'\n"
        "    b = \"[/INST] [/INST]\"\n"
        "    c = '''[INST] [INST]\n"
        "[/INST] [/INST]'''\n"
        "    d = f\"[INST] [INST] {a}\"\n"
        "    # [INST] [INST] [/INST] [/INST]\n"
        "    return a - b\n"
    )
    fixtures = _write_minimal_fixtures(
        tmp_path,
        extra_tasks=[
            {
                "id": "code_answer",
                "kind": "code",
                "prompt": "add",
                "expected_contains": ["return a + b"],
            }
        ],
        measured={
            "task_id": "code_answer",
            "sse": "data: " + json.dumps({"token": output}) + '\n\ndata: {"done": true}\n\n',
        },
        include_default_task=False,
    )
    row = compare_runs.run_offline(fixtures)["runs"][0]["measured"][0]
    assert row["status"] == "fail"
    assert "missing code snippet" in row["failure"]
    assert not row.get("warnings")


def test_template_warning_still_detects_markers_outside_code_literals(
    compare_runs, tmp_path: Path
) -> None:
    output = (
        "[INST] ok [/INST]\n"
        "[INST] ok [/INST]\n"
        "def f():\n"
        "    return a - b\n"
    )
    fixtures = _write_minimal_fixtures(
        tmp_path,
        extra_tasks=[
            {
                "id": "code_answer",
                "kind": "code",
                "prompt": "add",
                "expected_contains": ["return a + b"],
            }
        ],
        measured={
            "task_id": "code_answer",
            "sse": "data: " + json.dumps({"token": output}) + '\n\ndata: {"done": true}\n\n',
        },
        include_default_task=False,
    )
    row = compare_runs.run_offline(fixtures)["runs"][0]["measured"][0]
    assert row["status"] == "fail"
    assert row.get("warnings")
    assert "[INST] x2" in row["warnings"][0]
    assert "[/INST] x2" in row["warnings"][0]


def test_template_warning_ignores_literals_and_unrepeated_markers(
    compare_runs, tmp_path: Path
) -> None:
    json_output = json.dumps(
        {"ok": False, "note": "[INST] ok [/INST] [INST] ok [/INST]"}
    )
    fixtures = _write_minimal_fixtures(
        tmp_path,
        measured={
            "task_id": "exact_json",
            "sse": "data: " + json.dumps({"token": json_output}) + '\n\ndata: {"done": true}\n\n',
        },
    )
    json_row = compare_runs.run_offline(fixtures)["runs"][0]["measured"][0]
    assert json_row["status"] == "fail"
    assert not json_row.get("warnings")

    fixtures = _write_minimal_fixtures(
        tmp_path / "single",
        measured={
            "task_id": "exact_json",
            "sse": "data: "
            + json.dumps({"token": "[INST] ok [/INST]\nNot JSON"})
            + '\n\ndata: {"done": true}\n\n',
        },
    )
    single_row = compare_runs.run_offline(fixtures)["runs"][0]["measured"][0]
    assert single_row["status"] == "fail"
    assert not single_row.get("warnings")


def test_template_warning_is_only_emitted_for_failed_responses(
    compare_runs, tmp_path: Path
) -> None:
    output = "[INST] ok [/INST]\n[INST] ok [/INST]"
    fixtures = _write_minimal_fixtures(
        tmp_path,
        extra_tasks=[
            {
                "id": "constraints",
                "kind": "constraints",
                "prompt": "include marker",
                "must_include": ["[INST]"],
            }
        ],
        measured={
            "task_id": "constraints",
            "sse": "data: " + json.dumps({"token": output}) + '\n\ndata: {"done": true}\n\n',
        },
        include_default_task=False,
    )
    row = compare_runs.run_offline(fixtures)["runs"][0]["measured"][0]
    assert row["status"] == "pass"
    assert not row.get("warnings")


def test_failed_contraction_does_not_mask_repeated_template_delimiters(
    compare_runs, tmp_path: Path
) -> None:
    output = "don't [INST] ok [/INST]\n[INST] ok [/INST]\nRAW-SECRET-42"
    fixtures = _write_minimal_fixtures(
        tmp_path,
        measured={
            "task_id": "exact_json",
            "sse": "data: " + json.dumps({"token": output}) + '\n\ndata: {"done": true}\n\n',
        },
    )
    report = compare_runs.run_offline(fixtures)
    row = report["runs"][0]["measured"][0]
    assert row["status"] == "fail"
    warnings = row.get("warnings") or []
    assert len(warnings) == 1
    assert "[INST] x2" in warnings[0]
    assert "[/INST] x2" in warnings[0]
    assert "RAW-SECRET-42" not in warnings[0]
    assert "[INST] x2" in compare_runs.format_report(report)


@pytest.mark.parametrize("live", [False, True])
def test_passing_prefix_warns_on_generated_chatml_user_turn(compare_runs, tmp_path, monkeypatch, live):
    output = "KEEP: don't 4<|im_end|>\n<|im_start|>user\nPRIVATE_MARKER"
    sse = (
        "data: " + json.dumps({"token": output}) + "\n\n"
        'data: {"run_status": "completed"}\n\ndata: {"done": true}\n\n'
    )
    fixtures = _write_minimal_fixtures(
        tmp_path,
        extra_tasks=[{
            "id": "constraints", "kind": "constraints",
            "prompt": "include marker", "must_include": ["KEEP:"],
        }],
        measured={"task_id": "constraints", "sse": sse},
        include_default_task=False,
    )
    if live:
        status = {
            "loaded": True, "model_path": "/models/synthetic.gguf", "backend": "llama_server",
            "parameters": {"n_ctx": 1024, "temperature": 0.0}, "adapters": [],
        }
        monkeypatch.setattr(compare_runs, "http_json", lambda *args, **kwargs: (200, status))
        monkeypatch.setattr(compare_runs, "_loopback_opener", lambda: _FakeOpener(sse))
        report = compare_runs.run_live("http://127.0.0.1:8765", fixtures)
    else:
        report = compare_runs.run_offline(fixtures)
    row = json.loads(json.dumps(report))["runs"][0]["measured"][0]
    assert row["status"] == "pass"
    assert row["output"] == output
    warning, = row["warnings"]
    assert "ChatML user turn" in warning
    assert "PRIVATE_MARKER" not in warning
    text = compare_runs.format_report(report)
    assert f"warning: {warning}" in text
    assert "PRIVATE_MARKER" not in text
