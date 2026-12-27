"""Bounded, inspectable tool execution for local agent chats."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

from app.agent_tools import TOOL_SCHEMAS, execute_tool
from app.hooks import combined_output, run_event


@dataclass
class AgentBudget:
    max_steps: int = 6
    max_tool_calls: int = 12
    max_same_signature: int = 2
    max_consecutive_errors: int = 2
    max_wall_seconds: float = 120.0


def _fallback(status: str, gathered: list[tuple[str, str]], error: str | None) -> str:
    if status == "completed":
        prefix = "Completed without textual content."
    else:
        prefix = f"Stopped before completing: {status}."
        if error:
            prefix += f" Error: {error}"
    excerpts = "; ".join(f"{name}: {result[:120]}" for name, result in gathered)
    return f"{prefix} Gathered: {excerpts or 'no tool results.'}"


def _close_pending_tool_calls(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Give every assistant tool_call a matching tool result.

    A round can stop after the assistant tool_call message was appended but
    before every requested call ran (budget, duplicate guard, cancellation).
    Chat templates expect each tool_call to be followed by its tool result, so
    fill the gaps with explicit skipped markers before any further model call.
    """
    normalized: list[dict[str, Any]] = []
    index = 0
    while index < len(messages):
        message = messages[index]
        normalized.append(message)
        tool_calls = message.get("tool_calls") if message.get("role") == "assistant" else None
        if not tool_calls:
            index += 1
            continue
        call_ids = [str(call.get("id") or f"call_{index}_{offset}") for offset, call in enumerate(tool_calls)]
        answered: set[str] = set()
        lookahead = index + 1
        while lookahead < len(messages) and messages[lookahead].get("role") == "tool":
            answered.add(str(messages[lookahead].get("tool_call_id")))
            normalized.append(messages[lookahead])
            lookahead += 1
        for call_id in call_ids:
            if call_id not in answered:
                normalized.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": "Skipped: not executed before the run stopped.",
                    }
                )
        index = lookahead
    return normalized


def run_tool_loop(
    *,
    messages: list[dict[str, Any]],
    complete: Callable[..., dict[str, Any]],
    roots: list[str],
    hooks: list[dict[str, Any]],
    chat_id: int | None,
    budget: AgentBudget | None = None,
    is_cancelled: Callable[[], bool] | None = None,
    execute_tool_fn: Callable[[str, Any, list[str]], str] | None = None,
) -> Iterator[dict[str, Any]]:
    """Run tool rounds, yield SSE events, and return a result via StopIteration."""
    budget = budget or AgentBudget()
    cancelled = is_cancelled or (lambda: False)
    working = list(messages)
    deadline = time.monotonic() + budget.max_wall_seconds
    signatures: dict[str, int] = {}
    gathered: list[tuple[str, str]] = []
    steps = 0
    tool_call_count = 0
    consecutive_errors = 0
    status = "completed"
    error: str | None = None
    final_text = ""
    timings: dict[str, Any] | None = None
    cancel_announced = False

    while steps < budget.max_steps:
        if time.monotonic() >= deadline:
            status = "partial"
            error = "Wall-clock budget reached"
            break
        if cancelled():
            status = "cancelled"
            error = "Cancelled by user"
            if not cancel_announced:
                cancel_announced = True
                yield {"activity": "Cancelled"}
            break
        try:
            response = complete(working, tools=TOOL_SCHEMAS, tool_choice="auto")
        except Exception as exc:
            status = "failed"
            error = str(exc)
            break
        steps += 1
        timings = response.get("timings") or timings
        message = response.get("message") or {}
        reasoning = message.get("reasoning_content") or message.get("reasoning")
        if reasoning:
            yield {"reasoning": str(reasoning)}
        if cancelled():
            status = "cancelled"
            error = "Cancelled by user"
            cancel_announced = True
            yield {"activity": "Cancelled"}
            break
        tool_calls = message.get("tool_calls") or []
        if not tool_calls:
            final_text = str(message.get("content") or "")
            status = "completed"
            break

        prepared_calls: list[dict[str, Any]] = []
        for offset, call in enumerate(tool_calls):
            prepared = dict(call)
            if not prepared.get("id"):
                prepared["id"] = f"call_{len(working)}_{offset}"
            prepared_calls.append(prepared)
        tool_calls = prepared_calls

        working.append(
            {
                "role": "assistant",
                "content": message.get("content") or "",
                "tool_calls": tool_calls,
            }
        )
        stop_round = False
        for call in tool_calls:
            if time.monotonic() >= deadline:
                status = "partial"
                error = "Wall-clock budget reached"
                stop_round = True
                break
            if cancelled():
                status = "cancelled"
                error = "Cancelled by user"
                if not cancel_announced:
                    cancel_announced = True
                    yield {"activity": "Cancelled"}
                stop_round = True
                break
            if tool_call_count >= budget.max_tool_calls:
                status = "partial"
                error = "Total tool-call budget reached"
                stop_round = True
                break

            function = call.get("function") or {}
            name = str(function.get("name") or "")
            raw_arguments = function.get("arguments")
            try:
                arguments = (
                    json.loads(raw_arguments)
                    if isinstance(raw_arguments, str) and raw_arguments.strip()
                    else (raw_arguments or {})
                )
            except json.JSONDecodeError:
                arguments = {}
            signature = name + json.dumps(arguments, sort_keys=True)
            if signatures.get(signature, 0) >= budget.max_same_signature:
                status = "partial"
                error = f"Repeated tool call limit reached: {name}"
                stop_round = True
                break

            tool_call_count += 1
            signatures[signature] = signatures.get(signature, 0) + 1
            call_id = str(call.get("id"))
            summary = ", ".join(
                f"{key}={str(value)[:60]}" for key, value in list(arguments.items())[:3]
            )
            yield {"activity": f"Tool: {name}({summary})"}
            yield {"tool_call": {"id": call_id, "name": name, "arguments": arguments}}

            # The consumer may cancel or expire the budget while handling the
            # events above; re-check immediately before any hook or tool runs.
            if time.monotonic() >= deadline:
                status = "partial"
                error = "Wall-clock budget reached"
                stop_round = True
                break
            if cancelled():
                status = "cancelled"
                error = "Cancelled by user"
                if not cancel_announced:
                    cancel_announced = True
                    yield {"activity": "Cancelled"}
                stop_round = True
                break

            try:
                before = run_event(
                    hooks,
                    "tool_before",
                    {"tool": name, "arguments": arguments, "chat_id": chat_id},
                )
                blocked = [item for item in before if item.get("exit_code") != 0]
                hook_blocked = bool(blocked)
                if blocked:
                    reason = (
                        blocked[0].get("stderr")
                        or blocked[0].get("stdout")
                        or "blocked by hook"
                    )
                    result = f"Tool call blocked by hook: {reason}"
                else:
                    result = (execute_tool_fn or execute_tool)(name, arguments, roots)
                    after = run_event(
                        hooks,
                        "tool_after",
                        {
                            "tool": name,
                            "arguments": arguments,
                            "result": result,
                            "chat_id": chat_id,
                        },
                    )
                    extra = combined_output(after)
                    if extra:
                        result = result + "\n" + extra
            except Exception as exc:
                status = "failed"
                error = str(exc)
                stop_round = True
                break

            working.append({"role": "tool", "tool_call_id": call_id, "content": result})
            gathered.append((name, result))
            yield {
                "tool_result": {
                    "id": call_id,
                    "name": name,
                    "content_preview": result[:400],
                    "content": result,
                }
            }

            if hook_blocked:
                status = "blocked"
                error = result
                stop_round = True
                break
            if result.startswith("Error:"):
                consecutive_errors += 1
                if consecutive_errors >= budget.max_consecutive_errors:
                    status = "blocked"
                    error = result
                    stop_round = True
                    break
            else:
                consecutive_errors = 0

        if stop_round:
            break
    else:
        status = "partial"
        error = "Tool step budget reached"

    if status != "completed" and status != "cancelled":
        if cancelled():
            status = "cancelled"
            error = "Cancelled by user"
            if not cancel_announced:
                cancel_announced = True
                yield {"activity": "Cancelled"}
        else:
            synthesis_messages = _close_pending_tool_calls(working) + [
                {
                    "role": "system",
                    "content": (
                        "Answer with what you have gathered so far. State what remains "
                        "unresolved. Do not call tools and do not emit <tool_call> tags or "
                        "JSON tool syntax — write plain prose only."
                    ),
                }
            ]
            try:
                response = complete(synthesis_messages, tools=None, tool_choice="none")
                timings = response.get("timings") or timings
                message = response.get("message") or {}
                reasoning = message.get("reasoning_content") or message.get("reasoning")
                if reasoning:
                    yield {"reasoning": str(reasoning)}
                final_text = str(message.get("content") or "")
            except Exception as exc:
                status = "failed"
                error = f"{error}; synthesis failed: {exc}" if error else str(exc)

    if "<tool_call" in final_text and status != "completed":
        # Models sometimes answer a blocked run with raw tool syntax; show the
        # deterministic stop explanation instead of leaking that markup.
        final_text = ""
    if not final_text.strip():
        final_text = _fallback(status, gathered, error)
    yield {"token": final_text}
    return {
        "status": status,
        "final_text": final_text,
        "steps": steps,
        "tool_calls": tool_call_count,
        "error": error,
        "timings": timings,
    }
