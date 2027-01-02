#!/usr/bin/env python3
"""Repeatable local quality comparison against fixed synthetic tasks.

Default mode scores recorded offline fixtures. Live benchmarking is opt-in,
loopback-only, and talks only to an already loaded model.
"""

from __future__ import annotations

import argparse
import ast
import codecs
import io
import ipaddress
import json
import math
import sys
import time
import tokenize
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlparse

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_FIXTURES = SCRIPT_DIR.parent / "data" / "compare_runs"
DEFAULT_BASE_URL = "http://127.0.0.1:8765"
LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}


class CompareRunsError(RuntimeError):
    """User-facing comparison failure."""


class _RefuseRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001
        raise CompareRunsError(f"Refusing HTTP redirect to {newurl}")


def _loopback_opener():
    """Build a direct opener; loopback traffic must not use env proxies."""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), _RefuseRedirects)


def is_loopback_url(url: str) -> bool:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        return False
    host = parsed.hostname
    if not host:
        return False
    if host in LOOPBACK_HOSTS:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


_MALFORMED_EVENT = "__compare_runs_malformed__"


def _malformed_event(detail: str) -> dict[str, Any]:
    return {"event": _MALFORMED_EVENT, "data": {"detail": detail}, "raw": detail}


class _SSEParser:
    """Incrementally decode bytes and dispatch only complete SSE events."""

    def __init__(self) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")()
        self._buffer = ""
        self._event_name = "message"
        self._data_lines: list[str] = []
        self._errors: list[str] = []
        self._failed = False
        self._finalized = False

    def _drain_errors(self, events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if self._errors:
            events.extend(_malformed_event(detail) for detail in self._errors)
            self._errors.clear()
        return events

    def _pop_line(self, *, final: bool = False) -> tuple[str, bool]:
        for index, character in enumerate(self._buffer):
            if character == "\n":
                line = self._buffer[:index]
                self._buffer = self._buffer[index + 1 :]
                return line, True
            if character == "\r":
                if index + 1 == len(self._buffer) and not final:
                    return "", False
                line = self._buffer[:index]
                if index + 1 < len(self._buffer) and self._buffer[index + 1] == "\n":
                    self._buffer = self._buffer[index + 2 :]
                else:
                    self._buffer = self._buffer[index + 1 :]
                return line, True
        return "", False

    def _flush(self) -> list[dict[str, Any]]:
        if not self._data_lines and self._event_name == "message":
            return []
        raw = "\n".join(self._data_lines)
        payload: Any = None
        parse_error: str | None = None
        if raw:
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError as error:
                payload = {"raw": raw}
                parse_error = f"Malformed JSON in SSE event: {error.msg}: {raw[:160]}"
        event = {"event": self._event_name, "data": payload, "raw": raw}
        if parse_error:
            event["parse_error"] = parse_error
        self._event_name = "message"
        self._data_lines = []
        return [event]

    def _process_line(self, line: str) -> list[dict[str, Any]]:
        if line == "":
            return self._flush()
        if line.startswith(":"):
            return []
        field, separator, value = line.partition(":")
        if not separator:
            value = ""
        if value.startswith(" "):
            value = value[1:]
        if field == "event":
            self._event_name = value or "message"
        elif field == "data":
            self._data_lines.append(value)
        return []

    def feed(self, chunk: bytes | str) -> list[dict[str, Any]]:
        if self._finalized:
            raise CompareRunsError("Cannot feed an SSE parser after finalization")
        if self._failed:
            return self._drain_errors([])
        try:
            if isinstance(chunk, bytes):
                text = self._decoder.decode(chunk, final=False)
            else:
                # Finish any pending byte sequence before accepting text input.
                text = self._decoder.decode(b"", final=True)
                self._decoder.reset()
                text += str(chunk)
        except UnicodeDecodeError as error:
            self._failed = True
            self._errors.append(f"Malformed UTF-8 in SSE stream: {error}")
            return self._drain_errors([])
        self._buffer += text
        events: list[dict[str, Any]] = []
        while True:
            line, found = self._pop_line()
            if not found:
                break
            events.extend(self._process_line(line))
        return self._drain_errors(events)

    def finalize(self) -> list[dict[str, Any]]:
        if self._finalized:
            return []
        self._finalized = True
        if self._failed:
            return self._drain_errors([])
        events: list[dict[str, Any]] = []
        try:
            self._buffer += self._decoder.decode(b"", final=True)
        except UnicodeDecodeError as error:
            self._failed = True
            self._errors.append(f"Malformed UTF-8 in SSE stream: {error}")
            return self._drain_errors(events)
        while True:
            line, found = self._pop_line(final=True)
            if not found:
                break
            events.extend(self._process_line(line))
        if self._buffer:
            leftover = self._buffer
            self._buffer = ""
            events.extend(self._process_line(leftover))
        if self._data_lines or self._event_name != "message":
            pending = self._flush()
            if pending:
                pending[-1]["parse_error"] = "Malformed SSE: incomplete event at end of stream"
                events.extend(pending)
            else:
                self._errors.append("Malformed SSE: incomplete event at end of stream")
        return self._drain_errors(events)


def parse_sse_chunks(chunks: Iterable[bytes | str]) -> list[dict[str, Any]]:
    """Parse SSE frames from arbitrarily fragmented byte/text chunks."""
    parser = _SSEParser()
    events: list[dict[str, Any]] = []
    for chunk in chunks:
        events.extend(parser.feed(chunk))
    events.extend(parser.finalize())
    return events


def _error_detail(data: Any, event: dict[str, Any]) -> str:
    if isinstance(data, dict):
        for key in ("detail", "error", "message"):
            if data.get(key):
                return str(data[key])
        if set(data) == {"raw"}:
            return str(data["raw"])
        return str(data)
    return str(data or event.get("raw") or "stream error")


def assemble_stream(events: Iterable[dict[str, Any]]) -> dict[str, Any]:
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    server_error: str | None = None
    malformed: str | None = None
    done = False
    done_seen = False
    done_false = False
    cancelled = False
    partial = False
    bad_run_status: str | None = None
    terminal_run_status_seen = False
    prompt_tokens: int | None = None
    timings: dict[str, Any] | None = None
    run_status: str | None = None
    completion_tokens: int | None = None

    for event in events:
        name = str(event.get("event") or "message")
        data = event.get("data")
        if done_seen and malformed is None:
            malformed = "Malformed SSE: event received after done"
        if (
            terminal_run_status_seen
            and not (isinstance(data, dict) and len(data) == 1 and data.get("done") is True)
            and malformed is None
        ):
            malformed = "Malformed SSE: event received after terminal run_status"
        parse_error = event.get("parse_error")
        if parse_error and malformed is None:
            malformed = str(parse_error)
        if name == _MALFORMED_EVENT:
            detail = _error_detail(data, event)
            if malformed is None:
                malformed = detail
            continue
        if name == "error":
            detail = _error_detail(data, event)
            if server_error is None:
                server_error = detail
            continue
        if not isinstance(data, dict):
            if malformed is None:
                malformed = "Malformed SSE: event data must be a JSON object"
            continue

        error_value = data.get("error")
        if error_value and server_error is None:
            server_error = str(error_value)
        if data.get("token"):
            text_parts.append(str(data["token"]))
        if data.get("reasoning"):
            reasoning_parts.append(str(data["reasoning"]))
        activity = str(data.get("activity") or "").lower()
        if data.get("cancelled") is True or activity in {"cancelled", "canceled"}:
            cancelled = True
        if data.get("partial") is True:
            partial = True

        if "run_status" in data or "status" in data:
            status_value = data.get("run_status", data.get("status"))
            status_text = str(status_value) if status_value is not None else ""
            run_status = status_text or None
            if not status_text and malformed is None:
                malformed = "Malformed SSE: empty run status"
            elif status_text not in {"completed", "running"} and bad_run_status is None:
                bad_run_status = status_text
            if status_text and status_text != "running":
                terminal_run_status_seen = True
            if status_text not in {"", "completed"} and data.get("detail") and server_error is None:
                server_error = str(data["detail"])
            if isinstance(data.get("prompt_tokens"), int):
                prompt_tokens = data["prompt_tokens"]
            if status_text in {"completed", "failed", "cancelled", "partial"} and isinstance(data.get("timings"), dict):
                timings = _safe_timings(data["timings"]) if status_text == "completed" else None
                completion_tokens = _reliable_completion_tokens(data["timings"])
        if isinstance(data.get("completion_tokens"), int):
            completion_tokens = data["completion_tokens"]
        if "done" in data and not isinstance(data["done"], bool) and malformed is None:
            malformed = "Malformed SSE: done must be a boolean"
        if data.get("done") is False:
            done_false = True
        if data.get("done") is True:
            if done_seen and malformed is None:
                malformed = "Malformed SSE: multiple done events"
            done = True
            done_seen = True

    error = server_error if server_error is not None else malformed
    if error is None:
        if cancelled:
            error = "Stream was cancelled"
        elif partial:
            error = "Stream ended with partial output"
        elif bad_run_status is not None:
            error = f"Stream ended with run status '{bad_run_status}'"
        elif done_false:
            error = "Stream reported done=false"
        elif not done:
            error = "Stream ended before done"
        elif run_status is not None and run_status != "completed":
            error = f"Stream ended with run status '{run_status}'"

    return {
        "text": "".join(text_parts),
        "reasoning": "".join(reasoning_parts),
        "error": error,
        "server_error": server_error,
        "malformed": malformed,
        "done": done,
        "prompt_tokens": prompt_tokens,
        "timings": timings,
        "run_status": run_status,
        "completion_tokens": completion_tokens,
    }


MAX_SAFE_INTEGER = 2**53 - 1
SAFE_TIMING_KEYS = (
    "predicted_per_second",
    "prompt_ms",
    "prompt_per_second",
    "predicted_n",
    "predicted_ms",
    "prompt_n",
)


def _finite_positive(value: Any) -> bool:
    return type(value) in (int, float) and 0 < value <= sys.float_info.max


def _safe_integer(value: Any) -> bool:
    return type(value) in (int, float) and 0 <= value <= MAX_SAFE_INTEGER and int(value) == value


def _safe_timings(timings: Any) -> dict[str, Any] | None:
    """Only retain supported, nonnegative provider measurements."""
    if not isinstance(timings, dict):
        return None
    safe = {}
    for key in SAFE_TIMING_KEYS:
        value = timings.get(key)
        if type(value) not in (int, float) or not 0 <= value <= sys.float_info.max:
            continue
        if key.endswith("_n") and not _safe_integer(value):
            continue
        safe[key] = value
    return safe or None


def resolve_tokens_per_second(
    provider_rate: Any,
    count: Any,
    elapsed_ms: Any,
) -> float | None:
    """Mirror frontend inferenceMetrics.ts resolveTokensPerSecond validation."""
    if _finite_positive(provider_rate):
        return provider_rate
    if _safe_integer(count) and count > 0 and _finite_positive(elapsed_ms):
        derived = (count * 1000) / elapsed_ms
        if _finite_positive(derived):
            return derived
    return None


def provider_rates(timings: Any) -> tuple[float | None, float | None]:
    safe = _safe_timings(timings) or {}
    generation = resolve_tokens_per_second(
        safe.get("predicted_per_second"),
        safe.get("predicted_n"),
        safe.get("predicted_ms"),
    )
    prompt = resolve_tokens_per_second(
        safe.get("prompt_per_second"),
        safe.get("prompt_n"),
        safe.get("prompt_ms"),
    )
    return generation, prompt


def _reliable_completion_tokens(timings: dict[str, Any] | None) -> int | None:
    if not timings:
        return None
    for key in ("predicted_n", "completion_tokens", "tokens_predicted"):
        value = timings.get(key)
        if _safe_integer(value) and value > 0:
            return int(value)
    return None


def _strip_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    return stripped


def _reject_duplicate_keys(pairs: list[tuple[Any, Any]]) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    for key, value in pairs:
        if key in parsed:
            raise ValueError(f"duplicate key: {key}")
        parsed[key] = value
    return parsed


def _reject_json_constant(name: str) -> Any:
    raise ValueError(f"invalid JSON constant: {name}")


def _extract_json_value(text: str) -> Any:
    candidate = text.strip(" \t\r\n")
    if not candidate:
        raise ValueError("output is empty")
    return json.loads(
        candidate,
        object_pairs_hook=_reject_duplicate_keys,
        parse_constant=_reject_json_constant,
    )


def _json_exact_equal(actual: Any, expected: Any) -> bool:
    if isinstance(actual, bool) or isinstance(expected, bool):
        return type(actual) is bool and type(expected) is bool and actual == expected
    if isinstance(actual, dict) or isinstance(expected, dict):
        if type(actual) is not dict or type(expected) is not dict:
            return False
        if actual.keys() != expected.keys():
            return False
        return all(_json_exact_equal(actual[key], expected[key]) for key in expected)
    if isinstance(actual, list) or isinstance(expected, list):
        if type(actual) is not list or type(expected) is not list:
            return False
        if len(actual) != len(expected):
            return False
        return all(_json_exact_equal(left, right) for left, right in zip(actual, expected))
    if type(actual) is not type(expected):
        return False
    return actual == expected


def _normalize_code(text: str) -> str:
    """Collapse gaps between Python tokens, keeping literal spelling intact."""
    out: list[str] = []
    previous_end = None
    ignored = {
        tokenize.COMMENT, tokenize.INDENT, tokenize.DEDENT,
        tokenize.NL, tokenize.NEWLINE, tokenize.ENDMARKER,
    }
    try:
        for token in tokenize.generate_tokens(io.StringIO(_strip_fences(text)).readline):
            if token.type in ignored:
                continue
            if token.type == tokenize.ERRORTOKEN:
                raise CompareRunsError(f"invalid Python for normalization: {token.string!r}")
            if previous_end is not None and token.start != previous_end:
                out.append(" ")
            out.append(token.string)
            previous_end = token.end
    except (tokenize.TokenError, SyntaxError) as error:
        raise CompareRunsError(f"invalid Python for normalization: {error}") from error
    return "".join(out)


PACKAGED_CODE_ANSWER_SNIPPETS = ["def add(a, b):", "return a + b"]
_MAX_CODE_ANSWER_SOURCE = 8192
_MAX_CODE_ANSWER_NODES = 200
_MAX_CODE_ANSWER_DEPTH = 25


def _is_packaged_code_answer_task(task: dict[str, Any]) -> bool:
    return (
        task.get("id") == "code_answer"
        and str(task.get("kind") or "") == "code"
        and task.get("expected_contains") == PACKAGED_CODE_ANSWER_SNIPPETS
    )


def _bounded_ast_reasons(source: str) -> list[str]:
    """Validate the packaged add(a, b) task with bounded AST analysis, no execution."""
    if len(source) > _MAX_CODE_ANSWER_SOURCE:
        return [f"code_answer source exceeds {_MAX_CODE_ANSWER_SOURCE} characters"]
    try:
        tree = ast.parse(source, mode="exec")
    except (SyntaxError, ValueError, MemoryError, RecursionError) as error:
        return [f"invalid Python for code_answer: {error}"]

    reasons: list[str] = []
    node_count = 0
    stack: list[tuple[ast.AST, int]] = [(tree, 0)]
    while stack:
        node, depth = stack.pop()
        node_count += 1
        if node_count > _MAX_CODE_ANSWER_NODES:
            reasons.append("code_answer AST exceeds node bound")
            break
        if depth > _MAX_CODE_ANSWER_DEPTH:
            reasons.append("code_answer AST exceeds depth bound")
            break
        for child in ast.iter_child_nodes(node):
            stack.append((child, depth + 1))
    if reasons:
        return reasons

    body = tree.body
    if len(body) != 1 or not isinstance(body[0], ast.FunctionDef) or body[0].name != "add":
        return ["missing code snippet: def add(a, b): (expected a single real add function)"]
    function = body[0]
    if function.decorator_list:
        return ["decorators are not allowed on add in code_answer"]
    args = function.args
    valid_args = (
        not args.posonlyargs
        and len(args.args) == 2
        and [arg.arg for arg in args.args] == ["a", "b"]
        and not args.defaults
        and args.vararg is None
        and not args.kwonlyargs
        and args.kwarg is None
    )
    if not valid_args:
        return ["missing code snippet: def add(a, b): (expected two parameters a and b)"]
    if len(function.body) != 1 or not isinstance(function.body[0], ast.Return):
        return ["missing code snippet: return a + b (expected the function body to return only a + b)"]
    value = function.body[0].value
    if not (
        isinstance(value, ast.BinOp)
        and isinstance(value.left, ast.Name)
        and value.left.id == "a"
        and isinstance(value.op, ast.Add)
        and isinstance(value.right, ast.Name)
        and value.right.id == "b"
    ):
        return ["missing code snippet: return a + b"]
    return []


def score_task(task: dict[str, Any], output: str) -> dict[str, Any]:
    kind = str(task.get("kind") or "")
    text = output or ""
    reasons: list[str] = []

    try:
        _validate_task_fields(task, str(task.get("id") or ""), Path("<task>"))
    except CompareRunsError as error:
        reasons.append(str(error))

    if reasons:
        pass
    elif kind == "exact_json":
        try:
            parsed = _extract_json_value(text)
        except (json.JSONDecodeError, TypeError, ValueError) as error:
            reasons.append(f"output is not valid JSON: {error}")
        else:
            if not _json_exact_equal(parsed, task.get("expected")):
                reasons.append("JSON did not match the expected value")
    elif kind == "code":
        if _is_packaged_code_answer_task(task):
            reasons.extend(_bounded_ast_reasons(_strip_fences(text)))
        else:
            try:
                normalized = _normalize_code(text)
            except CompareRunsError as error:
                reasons.append(str(error))
            else:
                for snippet in task.get("expected_contains") or []:
                    snippet_text = str(snippet)
                    try:
                        normalized_snippet = _normalize_code(snippet_text)
                    except CompareRunsError as error:
                        reasons.append(
                            f"invalid expected code snippet {snippet_text!r}: {error}"
                        )
                        continue
                    if not normalized_snippet:
                        reasons.append(
                            f"vacuous expected code snippet after normalization: {snippet_text!r}"
                        )
                    elif normalized_snippet not in normalized:
                        reasons.append(f"missing code snippet: {snippet}")
    elif kind == "retrieval":
        relevant = str(task.get("relevant_file") or "")
        if relevant and relevant not in text:
            reasons.append(f"missing relevant file {relevant}")
        for marker in task.get("must_include") or []:
            if str(marker) not in text:
                reasons.append(f"missing marker {marker}")
        for marker in task.get("must_exclude") or []:
            if str(marker) in text:
                reasons.append(f"included distractor {marker}")
    elif kind == "constraints":
        stripped = text.strip()
        prefix = task.get("must_start_with")
        if prefix and not stripped.startswith(str(prefix)):
            reasons.append(f"output did not start with {prefix}")
        for marker in task.get("must_include") or []:
            if str(marker) not in text:
                reasons.append(f"missing constraint marker {marker}")
    else:
        reasons.append(f"unsupported task kind: {kind}")

    passed = not reasons
    return {
        "task_id": task.get("id"),
        "kind": kind,
        "passed": passed,
        "failure": None if passed else "; ".join(reasons),
    }

def tokens_per_second(
    completion_tokens: int | None,
    elapsed_s: float | None,
    ttft_s: float | None,
) -> float | None:
    if type(completion_tokens) is not int or not 0 < completion_tokens <= MAX_SAFE_INTEGER:
        return None
    if not isinstance(elapsed_s, (int, float)) or elapsed_s <= 0:
        return None
    generation_s = float(elapsed_s)
    if isinstance(ttft_s, (int, float)) and ttft_s >= 0:
        generation_s = float(elapsed_s) - float(ttft_s)
    if generation_s <= 0:
        return None
    return completion_tokens / generation_s


SUPPORTED_TASK_KINDS = {"exact_json", "code", "retrieval", "constraints"}

_CHAT_TEMPLATE_DELIMITER_GROUPS = (
    (("[INST]", "[/INST]"), True),
    (("<|im_start|>", "<|im_end|>"), False),
    (("<start_of_turn>", "<end_of_turn>"), False),
    (("<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"), False),
    (("<|user|>", "<|assistant|>", "<|system|>", "<|end|>"), False),
    (("<<SYS>>", "<</SYS>>"), False),
)


def _blank_spans(chars: list[str], spans: Iterable[tuple[int, int]]) -> str:
    for start, end in spans:
        for index in range(max(0, start), min(end, len(chars))):
            if chars[index] not in "\r\n":
                chars[index] = " "
    return "".join(chars)


def _mask_quoted_literals(text: str, *, mask_comments: bool = False) -> str:
    """Blank quoted/backtick literals, and optionally comments, in raw text."""
    spans: list[tuple[int, int]] = []
    index = 0
    length = len(text)
    while index < length:
        character = text[index]
        if mask_comments and character == "#":
            end = index
            while end < length and text[end] not in "\r\n":
                end += 1
            spans.append((index, end))
            index = end
            continue
        if character in {'"', "'", "`"}:
            if (
                character == "'"
                and 0 < index < length - 1
                and text[index - 1].isalnum()
                and text[index + 1].isalnum()
            ):
                index += 1
                continue
            quote = character
            triple = (
                index + 2 < length
                and text[index + 1] == quote
                and text[index + 2] == quote
            )
            end = index + (3 if triple else 1)
            while end < length:
                if text[end] == "\\":
                    end += 2
                    continue
                if triple:
                    if (
                        end + 2 < length
                        and text[end] == quote
                        and text[end + 1] == quote
                        and text[end + 2] == quote
                    ):
                        end += 3
                        break
                elif text[end] == quote:
                    end += 1
                    break
                elif text[end] in "\r\n":
                    break
                end += 1
            spans.append((index, end))
            index = end
            continue
        index += 1
    return _blank_spans(list(text), spans)


def _mask_python_literals(text: str) -> str:
    """Blank Python strings/comments while preserving code delimiters."""
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
    except (tokenize.TokenError, SyntaxError, IndentationError):
        return _mask_quoted_literals(text, mask_comments=True)
    lines = text.splitlines(keepends=True)
    line_starts = [0]
    for line in lines:
        line_starts.append(line_starts[-1] + len(line))

    def offset(position: tuple[int, int]) -> int:
        row, column = position
        if row <= 0:
            return 0
        if row - 1 >= len(line_starts):
            return len(text)
        return min(line_starts[row - 1] + column, len(text))

    masked_types = {tokenize.STRING, tokenize.COMMENT}
    for name in ("FSTRING_START", "FSTRING_MIDDLE", "FSTRING_END"):
        token_type = getattr(tokenize, name, None)
        if token_type is not None:
            masked_types.add(token_type)
    spans = [
        (offset(token.start), offset(token.end))
        for token in tokens
        if token.type in masked_types
    ]
    return _blank_spans(list(text), spans)


def _chat_template_mismatch_warnings(kind: str, output: str) -> list[str]:
    """Detect conservative evidence of leaked chat-template control tokens."""
    if not output:
        return []
    source = _strip_fences(output) if kind == "code" else output
    scanned = _mask_python_literals(source) if kind == "code" else _mask_quoted_literals(source)
    repeated: dict[str, int] = {}
    for group, require_all in _CHAT_TEMPLATE_DELIMITER_GROUPS:
        counts = {delimiter: scanned.count(delimiter) for delimiter in group}
        repeated_in_group = {
            delimiter: count for delimiter, count in counts.items() if count >= 2
        }
        if not repeated_in_group:
            continue
        if require_all and kind == "code" and len(repeated_in_group) != len(group):
            # Avoid flagging repeated Python list expressions such as [INST] as a leak.
            continue
        repeated.update(repeated_in_group)
    if not repeated:
        return []
    evidence = ", ".join(
        f"{delimiter} x{count}" for delimiter, count in repeated.items()
    )
    return [
        "Possible chat-template mismatch: failed response repeats leaked instruction "
        f"delimiters ({evidence}). Check that the loaded model's chat template matches "
        "the server's prompt formatting, then rerun. Scoring was not changed and no "
        "override was applied."
    ]


def _attach_chat_template_warnings(
    result: dict[str, Any],
    task: dict[str, Any] | None,
    output: str,
) -> dict[str, Any]:
    if result.get("status") != "fail":
        # Prefix-only scoring can pass before the model invents a new user turn.
        if (result.get("status") == "pass" and task and task.get("kind") == "constraints"
                and "<|im_start|>user" in output
                and "<|im_end|>\n<|im_start|>user\n" in _mask_quoted_literals(output.replace("\r\n", "\n"))):
            result["warnings"] = [
                "Possible chat-template mismatch: the response starts another ChatML user turn. "
                "Check the template and stop tokens. The constraint score is unchanged."
            ]
        return result
    warnings = _chat_template_mismatch_warnings(
        str((task or {}).get("kind") or ""),
        output,
    )
    if warnings:
        result["warnings"] = warnings
    return result


def _validate_string_list_field(
    task: dict[str, Any],
    field: str,
    task_id: str,
    path: Path,
    *,
    allow_empty: bool = False,
) -> list[str]:
    value = task.get(field)
    if not isinstance(value, list):
        raise CompareRunsError(
            f"Invalid task schema in {path}: task {task_id} requires {field} to be a list of strings"
        )
    if not value and not allow_empty:
        raise CompareRunsError(
            f"Invalid task schema in {path}: task {task_id} requires a nonempty {field} list"
        )
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise CompareRunsError(
                f"Invalid task schema in {path}: task {task_id} {field} must contain nonempty strings"
            )
    return value


def _validate_code_expected_snippet(snippet: str, task_id: str, path: Path) -> None:
    try:
        normalized = _normalize_code(snippet)
    except CompareRunsError as error:
        raise CompareRunsError(
            f"Invalid task schema in {path}: task {task_id} expected_contains is not valid Python: {error}"
        ) from error
    if not normalized:
        raise CompareRunsError(
            f"Invalid task schema in {path}: task {task_id} expected_contains must not be comment-only or vacuous after normalization"
        )


def _validate_task_fields(task: dict[str, Any], task_id: str, path: Path) -> None:
    kind = task["kind"]
    if kind == "exact_json":
        if "expected" not in task:
            raise CompareRunsError(
                f"Invalid task schema in {path}: task {task_id} requires an expected value"
            )
    elif kind == "code":
        snippets = _validate_string_list_field(task, "expected_contains", task_id, path)
        for snippet in snippets:
            _validate_code_expected_snippet(snippet, task_id, path)
    elif kind == "retrieval":
        relevant = task.get("relevant_file")
        if not isinstance(relevant, str) or not relevant.strip():
            raise CompareRunsError(
                f"Invalid task schema in {path}: task {task_id} requires a nonempty relevant_file string"
            )
        _validate_string_list_field(task, "must_include", task_id, path)
        if "must_exclude" in task:
            _validate_string_list_field(
                task, "must_exclude", task_id, path, allow_empty=True
            )
    elif kind == "constraints":
        markers: list[str] = []
        if "must_include" in task:
            markers = _validate_string_list_field(
                task, "must_include", task_id, path, allow_empty=True
            )
        prefix = task.get("must_start_with")
        if "must_start_with" in task and (
            not isinstance(prefix, str) or not prefix.strip()
        ):
            raise CompareRunsError(
                f"Invalid task schema in {path}: task {task_id} must_start_with must be a nonempty string"
            )
        if not markers and not isinstance(prefix, str):
            raise CompareRunsError(
                f"Invalid task schema in {path}: task {task_id} requires must_include or must_start_with"
            )


def _read_json(path: Path) -> Any:
    if not path.is_file():
        raise CompareRunsError(f"Missing file: {path}")
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as error:
        raise CompareRunsError(f"Could not read {path}: {error}") from error
    try:
        return json.loads(raw)
    except json.JSONDecodeError as error:
        raise CompareRunsError(f"Malformed JSON in {path}: {error.msg}") from error


def load_tasks(fixtures_dir: Path) -> list[dict[str, Any]]:
    path = fixtures_dir / "tasks.json"
    payload = _read_json(path)
    if not isinstance(payload, dict):
        raise CompareRunsError(f"Invalid task schema in {path}: expected a JSON object")
    tasks = payload.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise CompareRunsError(f"No tasks found in {path}")
    seen: set[str] = set()
    validated: list[dict[str, Any]] = []
    for index, task in enumerate(tasks):
        if not isinstance(task, dict):
            raise CompareRunsError(f"Invalid task schema in {path}: task {index} must be an object")
        task_id = task.get("id")
        if not isinstance(task_id, str) or not task_id.strip():
            raise CompareRunsError(f"Invalid task schema in {path}: task {index} is missing a string id")
        if task_id in seen:
            raise CompareRunsError(f"Invalid task schema in {path}: duplicate task id {task_id}")
        kind = task.get("kind")
        if kind not in SUPPORTED_TASK_KINDS:
            raise CompareRunsError(
                f"Invalid task schema in {path}: task {task_id} has unsupported kind {kind!r}"
            )
        _validate_task_fields(task, task_id, path)
        seen.add(task_id)
        validated.append(task)
    return validated


def load_recorded_runs(fixtures_dir: Path) -> list[dict[str, Any]]:
    runs_dir = fixtures_dir / "runs"
    if not runs_dir.is_dir():
        raise CompareRunsError(f"Recorded runs directory missing: {runs_dir}")
    runs = []
    for path in sorted(runs_dir.glob("*.json")):
        payload = _read_json(path)
        if not isinstance(payload, dict):
            raise CompareRunsError(f"Invalid recorded run schema in {path}: expected a JSON object")
        runs.append(payload)
    if not runs:
        raise CompareRunsError(f"No recorded runs in {runs_dir}")
    return runs


def _phase_items(recorded: dict[str, Any], phase: str) -> list[dict[str, Any]]:
    if phase not in recorded:
        return []
    items = recorded[phase]
    if not isinstance(items, list):
        raise CompareRunsError(
            f"Invalid recorded run schema for {recorded.get('name')!r}: {phase} must be a list"
        )
    validated: list[dict[str, Any]] = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise CompareRunsError(
                f"Invalid recorded run schema for {recorded.get('name')!r}: {phase}[{index}] must be an object"
            )
        validated.append(item)
    return validated


def _validate_recorded_tasks(
    recorded: dict[str, Any],
    task_ids: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    known = set(task_ids)
    run_name = recorded.get("name") or "unnamed"
    warmup = _phase_items(recorded, "warmup")
    measured = _phase_items(recorded, "measured")

    def collect(items: list[dict[str, Any]], phase: str) -> dict[str, dict[str, Any]]:
        found: dict[str, dict[str, Any]] = {}
        for item in items:
            task_id = item.get("task_id")
            if not isinstance(task_id, str) or not task_id.strip():
                raise CompareRunsError(f"Recorded run {run_name} requires a nonempty {phase} task_id string")
            if task_id not in known:
                raise CompareRunsError(
                    f"Recorded run {run_name} has unknown {phase} task {task_id!r}"
                )
            if task_id in found:
                raise CompareRunsError(
                    f"Recorded run {run_name} has duplicate {phase} task {task_id}"
                )
            found[str(task_id)] = item
        return found

    collect(warmup, "warmup")
    measured_by_id = collect(measured, "measured")
    missing = [task_id for task_id in task_ids if task_id not in measured_by_id]
    if missing:
        raise CompareRunsError(
            f"Recorded run {run_name} is missing measured tasks: {', '.join(missing)}"
        )
    ordered_measured = [measured_by_id[task_id] for task_id in task_ids]
    return warmup, ordered_measured


def _stream_failure(
    assembled: dict[str, Any],
    recorded_status: Any = None,
    recorded_failure: Any = None,
    require_completed_status: bool = False,
) -> str | None:
    """Return a failure for any stream that is not terminally successful."""
    for key in ("server_error", "error", "malformed"):
        value = assembled.get(key)
        if value:
            return str(value)
    status = str(recorded_status or "").lower()
    if status and status not in {"pass", "passed", "complete", "completed", "success", "skipped"}:
        return str(recorded_failure or f"Recorded stream status '{status}'")
    if assembled.get("cancelled"):
        return "Stream was cancelled"
    if assembled.get("partial"):
        return "Stream ended with partial output"
    if assembled.get("done") is not True:
        return "Stream ended before done"
    run_status = assembled.get("run_status")
    if run_status is not None and str(run_status) != "completed":
        return f"Stream ended with run status '{run_status}'"
    if require_completed_status and str(run_status or "") != "completed":
        return "Stream did not report run_status 'completed'"
    return None


def _score_recorded_item(
    task: dict[str, Any] | None,
    item: dict[str, Any],
    phase: str,
) -> dict[str, Any]:
    task_id = item.get("task_id")
    result: dict[str, Any] = {
        "task_id": task_id,
        "phase": phase,
        "ttft_s": item.get("ttft_s"),
        "elapsed_s": item.get("elapsed_s"),
        "completion_tokens": item.get("completion_tokens"),
        "prompt_tokens": item.get("prompt_tokens"),
        "timings": _safe_timings(item.get("timings")),
        "generation_tokens_per_second": None,
        "prompt_tokens_per_second": None,
    }
    if item.get("status") == "skipped" or (task and task.get("offline_skip_reason") and item.get("sse") is None):
        result["status"] = "skipped"
        result["skip_reason"] = item.get("skip_reason") or (task or {}).get("offline_skip_reason") or "skipped"
        result["tokens_per_second"] = None
        return result
    if task is None:
        result["status"] = "fail"
        result["failure"] = f"unknown task {task_id}"
        result["tokens_per_second"] = None
        return result

    assembled = assemble_stream(parse_sse_chunks([item.get("sse") or ""]))
    result["output"] = assembled["text"]
    result["error"] = assembled["error"]
    if result["prompt_tokens"] is None:
        result["prompt_tokens"] = assembled.get("prompt_tokens")
    completion_tokens = item.get("completion_tokens")
    if completion_tokens is None:
        completion_tokens = assembled.get("completion_tokens")
    result["completion_tokens"] = completion_tokens
    result["tokens_per_second"] = tokens_per_second(
        completion_tokens if isinstance(completion_tokens, int) else None,
        item.get("elapsed_s") if isinstance(item.get("elapsed_s"), (int, float)) else None,
        item.get("ttft_s") if isinstance(item.get("ttft_s"), (int, float)) else None,
    )
    failure = _stream_failure(
        assembled,
        item.get("status"),
        item.get("failure") or item.get("error"),
    )
    if failure:
        result["status"] = "fail"
        result["failure"] = failure
        return _attach_chat_template_warnings(result, task, assembled["text"])
    timings = assembled.get("timings") or result["timings"]
    result["timings"] = timings
    generation_rate, prompt_rate = provider_rates(timings)
    result["generation_tokens_per_second"] = generation_rate
    result["prompt_tokens_per_second"] = prompt_rate
    scored = score_task(task, assembled["text"])
    result["status"] = "pass" if scored["passed"] else "fail"
    result["failure"] = scored["failure"]
    return _attach_chat_template_warnings(result, task, assembled["text"])


def _summarize_run(run_meta: dict[str, Any], warmup: list[dict[str, Any]], measured: list[dict[str, Any]]) -> dict[str, Any]:
    pass_count = sum(1 for item in measured if item["status"] == "pass")
    fail_count = sum(1 for item in measured if item["status"] == "fail")
    skip_count = sum(1 for item in measured if item["status"] == "skipped")
    failures = [
        {"task_id": item["task_id"], "failure": item.get("failure")}
        for item in measured
        if item["status"] == "fail"
    ]
    reliable_rates = [
        item["tokens_per_second"]
        for item in measured
        if isinstance(item.get("tokens_per_second"), (int, float))
    ]
    summary = {
        "name": run_meta.get("name"),
        "model": run_meta.get("model"),
        "adapter_scales": run_meta.get("adapter_scales") or [],
        "context": run_meta.get("context") or {},
        "sampling": run_meta.get("sampling") or {},
        "warmup": warmup,
        "measured": measured,
        "pass_count": pass_count,
        "fail_count": fail_count,
        "skip_count": skip_count,
        "failures": failures,
    }
    if reliable_rates:
        summary["tokens_per_second"] = sum(reliable_rates) / len(reliable_rates)
    else:
        summary["tokens_per_second"] = None
    return summary


def run_offline(fixtures_dir: Path | str = DEFAULT_FIXTURES) -> dict[str, Any]:
    fixtures = Path(fixtures_dir)
    task_list = load_tasks(fixtures)
    tasks = {task["id"]: task for task in task_list}
    task_ids = [task["id"] for task in task_list]
    reports = []
    for recorded in load_recorded_runs(fixtures):
        warmup_items, measured_items = _validate_recorded_tasks(recorded, task_ids)
        warmup = [
            _score_recorded_item(tasks.get(item.get("task_id")), item, "warmup")
            for item in warmup_items
        ]
        measured = [
            _score_recorded_item(tasks.get(item.get("task_id")), item, "measured")
            for item in measured_items
        ]
        reports.append(_summarize_run(recorded, warmup, measured))
    reports.sort(key=lambda item: str(item.get("name") or ""))
    return {
        "mode": "offline",
        "fixtures": str(fixtures),
        "warmup_excluded": True,
        "task_ids": list(tasks),
        "runs": reports,
    }


def http_json(method: str, url: str, payload: dict[str, Any] | None = None, timeout: float = 30.0) -> tuple[int, Any]:
    if not is_loopback_url(url):
        raise CompareRunsError(f"Refusing non-loopback URL: {url}")
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=data, method=method)
    request.add_header("Accept", "application/json")
    if data is not None:
        request.add_header("Content-Type", "application/json")
    opener = _loopback_opener()
    try:
        with opener.open(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
            parsed = json.loads(body) if body else None
            return int(response.status), parsed
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise CompareRunsError(f"HTTP {error.code} from {url}: {detail}") from error
    except urllib.error.URLError as error:
        raise CompareRunsError(f"Could not reach {url}: {error.reason}") from error


def ensure_loaded_loopback(base_url: str, status: dict[str, Any] | None = None) -> dict[str, Any]:
    if not is_loopback_url(base_url):
        raise CompareRunsError(f"Live benchmarking is loopback-only, got {base_url}")
    if status is None:
        _code, status = http_json("GET", base_url.rstrip("/") + "/api/inference/status")
    if not isinstance(status, dict) or not status.get("loaded"):
        raise CompareRunsError(
            "Live benchmarking requires an already loaded model; this tool never loads or unloads models."
        )
    return status


def _live_skip_reason(task: dict[str, Any]) -> str | None:
    if task.get("live_skip_reason"):
        return str(task["live_skip_reason"])
    if task.get("requires_persistence"):
        return "Chat persistence is unsupported on the live app store; isolated temporary state is required."
    if task.get("kind") == "retrieval":
        return (
            "Live retrieval is skipped because attaching synthetic files would write chats "
            "on the running app store and file tools stay disabled."
        )
    return None


def _response_lines(response: Any) -> Iterable[bytes | str]:
    """Yield lines promptly, with a byte-wise fallback for minimal responses."""
    readline = getattr(response, "readline", None)
    if callable(readline):
        while True:
            line = readline()
            if not line:
                return
            yield line
        return
    try:
        lines = iter(response)
    except TypeError:
        while True:
            piece = response.read(1)
            if not piece:
                return
            yield piece
    else:
        yield from lines


def _has_answer_token(event: dict[str, Any]) -> bool:
    if event.get("parse_error") or event.get("event") == _MALFORMED_EVENT:
        return False
    if str(event.get("event") or "message") != "message":
        return False
    data = event.get("data")
    return isinstance(data, dict) and bool(str(data.get("token") or "").strip())


def _stream_chat(base_url: str, payload: dict[str, Any], timeout: float = 120.0) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/api/chat/stream"
    if not is_loopback_url(url):
        raise CompareRunsError(f"Refusing non-loopback URL: {url}")
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
    )
    request.add_header("Accept", "text/event-stream")
    request.add_header("Content-Type", "application/json")
    opener = _loopback_opener()
    started = time.perf_counter()
    ttft_s: float | None = None
    parser = _SSEParser()
    events: list[dict[str, Any]] = []

    def consume(new_events: Iterable[dict[str, Any]]) -> None:
        nonlocal ttft_s
        for event in new_events:
            events.append(event)
            if ttft_s is None and _has_answer_token(event):
                ttft_s = time.perf_counter() - started

    try:
        with opener.open(request, timeout=timeout) as response:
            for line in _response_lines(response):
                consume(parser.feed(line))
            consume(parser.finalize())
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise CompareRunsError(f"HTTP {error.code} from {url}: {detail}") from error
    except urllib.error.URLError as error:
        raise CompareRunsError(f"Could not reach {url}: {error.reason}") from error
    elapsed_s = time.perf_counter() - started
    assembled = assemble_stream(events)
    failure = _stream_failure(assembled, require_completed_status=True)
    if failure:
        assembled["error"] = failure
    assembled["elapsed_s"] = elapsed_s
    assembled["ttft_s"] = ttft_s
    assembled["tokens_per_second"] = tokens_per_second(
        assembled.get("completion_tokens"),
        elapsed_s,
        ttft_s,
    )
    if failure:
        return assembled
    generation_rate, prompt_rate = provider_rates(assembled.get("timings"))
    assembled["generation_tokens_per_second"] = generation_rate
    assembled["prompt_tokens_per_second"] = prompt_rate
    return assembled


def _adapter_scale(adapter: dict[str, Any]) -> float:
    if "scale" in adapter and adapter.get("scale") is not None:
        value = adapter.get("scale")
    elif "alpha" in adapter and adapter.get("alpha") is not None:
        value = adapter.get("alpha")
    else:
        raise CompareRunsError("Ambiguous adapter mapping: enabled adapter is missing a scale")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CompareRunsError(f"Ambiguous adapter mapping: invalid adapter scale {value!r}")
    try:
        scale = float(value)
    except OverflowError as exc:
        raise CompareRunsError("Invalid adapter scale") from exc
    if not math.isfinite(scale):
        raise CompareRunsError("Invalid adapter scale: expected a finite number")
    return scale


def _enabled_adapter_selections(status: dict[str, Any]) -> list[dict[str, Any]]:
    backend = str(status.get("backend") or "")
    raw_adapters = status.get("adapters") or []
    if not isinstance(raw_adapters, list):
        raise CompareRunsError("Ambiguous adapter mapping: status adapters must be a list")
    enabled: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_slots: set[int] = set()
    for adapter in raw_adapters:
        if not isinstance(adapter, dict):
            raise CompareRunsError("Ambiguous adapter mapping: adapter entries must be objects")
        if adapter.get("enabled", True) is False:
            continue
        adapter_id = adapter.get("id")
        if isinstance(adapter_id, bool) or not isinstance(adapter_id, (int, str)):
            raise CompareRunsError(
                "Ambiguous adapter mapping: enabled adapters need an int or string id"
            )
        key = str(adapter_id)
        if key in seen_ids:
            raise CompareRunsError(f"Ambiguous adapter mapping: duplicate adapter id {adapter_id!r}")
        seen_ids.add(key)
        selection: dict[str, Any] = {"id": adapter_id, "scale": _adapter_scale(adapter)}
        slot = adapter.get("slot")
        if slot is not None:
            if isinstance(slot, bool) or not isinstance(slot, int) or slot < 0:
                raise CompareRunsError(f"Ambiguous adapter mapping: invalid adapter slot {slot!r}")
            if slot in seen_slots:
                raise CompareRunsError(f"Ambiguous adapter mapping: duplicate adapter slot {slot}")
            seen_slots.add(slot)
            selection["slot"] = slot
        if "path" in adapter:
            path = adapter.get("path")
            if not isinstance(path, str) or not path.strip():
                raise CompareRunsError(
                    f"Ambiguous adapter mapping: invalid adapter path {path!r}"
                )
            selection["path"] = path
        enabled.append(selection)
    if enabled and backend == "vllm_http":
        raise CompareRunsError(
            "Unsupported adapter mapping: vllm_http cannot apply per-request LoRA scales"
        )
    if enabled and backend == "llama_cpp_inprocess":
        raise CompareRunsError(
            "Unsupported adapter mapping: llama_cpp_inprocess modifies shared adapter scales per request"
        )
    return enabled


def _chat_adapter_request(adapter: dict[str, Any]) -> dict[str, Any]:
    """Project a snapshot adapter onto ChatAdapterSelection's schema fields."""
    request: dict[str, Any] = {"id": adapter["id"], "scale": adapter["scale"]}
    if "slot" in adapter:
        request["slot"] = adapter["slot"]
    return request


def _status_snapshot(status: dict[str, Any]) -> dict[str, Any]:
    adapters = _enabled_adapter_selections(status)
    parameters = status.get("parameters") if isinstance(status.get("parameters"), dict) else {}
    sampling_keys = (
        "temperature",
        "top_p",
        "top_k",
        "repeat_penalty",
        "frequency_penalty",
        "presence_penalty",
        "mirostat",
        "mirostat_tau",
        "mirostat_eta",
    )
    return {
        "model": status.get("model_path"),
        "adapter_scales": adapters,
        "context": {"n_ctx": parameters.get("n_ctx")},
        "sampling": {key: parameters.get(key) for key in sampling_keys if key in parameters},
        "backend": status.get("backend"),
    }


def run_live(base_url: str, fixtures_dir: Path | str = DEFAULT_FIXTURES) -> dict[str, Any]:
    if not is_loopback_url(base_url):
        raise CompareRunsError(f"Live benchmarking is loopback-only, got {base_url}")
    status = ensure_loaded_loopback(base_url)
    snapshot = _status_snapshot(status)
    tasks = load_tasks(Path(fixtures_dir))

    def check_configuration() -> None:
        if _status_snapshot(ensure_loaded_loopback(base_url)) != snapshot:
            raise CompareRunsError("Inference configuration changed during benchmark")

    def execute(task: dict[str, Any], phase: str) -> dict[str, Any]:
        skip_reason = _live_skip_reason(task)
        if skip_reason:
            return {
                "task_id": task["id"],
                "phase": phase,
                "status": "skipped",
                "skip_reason": skip_reason,
                "ttft_s": None,
                "elapsed_s": None,
                "tokens_per_second": None,
                "timings": None,
                "generation_tokens_per_second": None,
                "prompt_tokens_per_second": None,
            }
        payload = {
            "message": task["prompt"],
            "parameters": snapshot["sampling"],
            "system_prompt": task.get("system_prompt") or "",
            "history": task.get("history") or [],
            "use_tools": False,
            "adapters": [
                _chat_adapter_request(adapter) for adapter in snapshot["adapter_scales"]
            ],
        }
        check_configuration()
        assembled = _stream_chat(base_url, payload)
        check_configuration()
        item = {
            "task_id": task["id"],
            "phase": phase,
            "output": assembled["text"],
            "error": assembled["error"],
            "ttft_s": assembled.get("ttft_s"),
            "elapsed_s": assembled.get("elapsed_s"),
            "prompt_tokens": assembled.get("prompt_tokens"),
            "completion_tokens": assembled.get("completion_tokens"),
            "tokens_per_second": assembled.get("tokens_per_second"),
            "timings": _safe_timings(assembled.get("timings")),
            "generation_tokens_per_second": assembled.get("generation_tokens_per_second"),
            "prompt_tokens_per_second": assembled.get("prompt_tokens_per_second"),
        }
        failure = _stream_failure(assembled, require_completed_status=True)
        if failure:
            item["status"] = "fail"
            item["failure"] = failure
            return _attach_chat_template_warnings(item, task, assembled["text"])
        scored = score_task(task, assembled["text"])
        item["status"] = "pass" if scored["passed"] else "fail"
        item["failure"] = scored["failure"]
        return _attach_chat_template_warnings(item, task, assembled["text"])

    warmup_task = {
        "id": "warmup",
        "kind": "constraints",
        "prompt": "Reply with the single word ready.",
        "must_include": ["ready"],
    }
    warmup = [execute(warmup_task, "warmup")]
    measured = [execute(task, "measured") for task in tasks]
    report_run = _summarize_run(
        {
            "name": "live",
            "model": snapshot["model"],
            "adapter_scales": snapshot["adapter_scales"],
            "context": snapshot["context"],
            "sampling": snapshot["sampling"],
        },
        warmup,
        measured,
    )
    return {
        "mode": "live",
        "base_url": base_url,
        "warmup_excluded": True,
        "task_ids": [task["id"] for task in tasks],
        "runs": [report_run],
        "limitations": [
            "Live mode never loads, unloads, or changes settings.",
            "File tools stay disabled and existing chats are unused.",
            "Retrieval and persistence tasks are skipped without isolated temporary state.",
            "Client tokens/sec is omitted unless the stream reports a reliable completion token count.",
            "Provider generation and prompt rates use validated provider timings and are reported separately from client tokens/sec.",
        ],
    }


def format_report(report: dict[str, Any]) -> str:
    lines = [
        f"mode: {report.get('mode')}",
        f"warmup_excluded: {report.get('warmup_excluded')}",
        "",
    ]
    for run in report.get("runs") or []:
        lines.append(f"run: {run.get('name')}")
        lines.append(f"  model: {run.get('model')}")
        lines.append(f"  adapter_scales: {json.dumps(run.get('adapter_scales'))}")
        lines.append(f"  context: {json.dumps(run.get('context'))}")
        lines.append(f"  sampling: {json.dumps(run.get('sampling'))}")
        lines.append(
            f"  pass={run.get('pass_count')} fail={run.get('fail_count')} skip={run.get('skip_count')}"
        )
        if run.get("tokens_per_second") is None:
            lines.append("  tokens_per_second: unavailable")
        else:
            lines.append(f"  tokens_per_second: {run['tokens_per_second']:.3f}")
        for item in run.get("measured") or []:
            detail = item.get("failure") or item.get("skip_reason") or ""
            timing = []
            if item.get("ttft_s") is not None:
                timing.append(f"ttft={item['ttft_s']:.3f}s")
            if item.get("elapsed_s") is not None:
                timing.append(f"elapsed={item['elapsed_s']:.3f}s")
            if item.get("generation_tokens_per_second") is not None:
                timing.append(
                    f"generation_tokens_per_second={item['generation_tokens_per_second']:.3f}"
                )
            if item.get("prompt_tokens_per_second") is not None:
                timing.append(
                    f"prompt_tokens_per_second={item['prompt_tokens_per_second']:.3f}"
                )
            suffix = f" ({', '.join(timing)})" if timing else ""
            extra = f" — {detail}" if detail else ""
            lines.append(f"  - {item.get('task_id')}: {item.get('status')}{suffix}{extra}")
            for warning in item.get("warnings") or []:
                lines.append(f"    warning: {warning}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fixtures",
        default=str(DEFAULT_FIXTURES),
        help="Directory with tasks.json and recorded runs/",
    )
    parser.add_argument("--json", action="store_true", help="Print the report as JSON")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Opt in to loopback benchmarking of an already loaded model",
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help="Loopback Model Freedom API base URL (live mode only)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.live:
            if not is_loopback_url(args.base_url):
                raise CompareRunsError(
                    f"Live benchmarking is loopback-only, got {args.base_url}"
                )
            report = run_live(args.base_url, args.fixtures)
        else:
            report = run_offline(args.fixtures)
    except CompareRunsError as error:
        print(str(error), file=sys.stderr)
        return 2
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        print(f"Compare failed: {error}", file=sys.stderr)
        return 2
    if args.json:
        json.dump(report, sys.stdout, indent=2, sort_keys=True)
        sys.stdout.write("\n")
    else:
        sys.stdout.write(format_report(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
