"""User-configurable lifecycle hooks around chat turns and tool calls.

Hook record: {id, name, event, command, enabled, timeout_s}
Events:
  pre_prompt   stdout is appended to the model's system context
  post_response stdout is appended to the assistant reply
  tool_before  non-zero exit blocks the tool call (output is the reason)
  tool_after   stdout is appended to the tool result
"""

from __future__ import annotations

import json
import subprocess
import uuid
from typing import Any

EVENTS = ("pre_prompt", "post_response", "tool_before", "tool_after")
DEFAULT_TIMEOUT = 10.0


def normalize_hook(payload: dict[str, Any], existing_id: str | None = None) -> dict[str, Any]:
    event = str(payload.get("event") or "pre_prompt")
    if event not in EVENTS:
        raise ValueError(f"Unsupported hook event: {event}")
    command = str(payload.get("command") or "").strip()
    if not command:
        raise ValueError("Hook command is required")
    timeout = payload.get("timeout_s", DEFAULT_TIMEOUT)
    try:
        timeout_value = max(1.0, min(120.0, float(timeout)))
    except (TypeError, ValueError):
        timeout_value = DEFAULT_TIMEOUT
    return {
        "id": existing_id or uuid.uuid4().hex[:10],
        "name": str(payload.get("name") or event),
        "event": event,
        "command": command,
        "enabled": bool(payload.get("enabled", True)),
        "timeout_s": timeout_value,
    }


def run_hook(hook: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    """Run one hook with JSON on stdin. Never raises."""
    timeout = float(hook.get("timeout_s") or DEFAULT_TIMEOUT)
    try:
        completed = subprocess.run(
            str(hook["command"]),
            shell=True,
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            timeout=timeout,
        )
        return {
            "hook_id": hook.get("id"),
            "name": hook.get("name"),
            "exit_code": completed.returncode,
            "stdout": completed.stdout.strip(),
            "stderr": completed.stderr.strip(),
        }
    except subprocess.TimeoutExpired:
        return {
            "hook_id": hook.get("id"),
            "name": hook.get("name"),
            "exit_code": 124,
            "stdout": "",
            "stderr": f"hook timed out after {timeout}s",
        }
    except OSError as error:
        return {
            "hook_id": hook.get("id"),
            "name": hook.get("name"),
            "exit_code": 127,
            "stdout": "",
            "stderr": str(error),
        }


def run_event(hooks: list[dict[str, Any]], event: str, payload: dict[str, Any]) -> list[dict[str, Any]]:
    results = []
    for hook in hooks:
        if not hook.get("enabled", True) or hook.get("event") != event:
            continue
        results.append(run_hook(hook, {"event": event, **payload}))
    return results


def combined_output(results: list[dict[str, Any]]) -> str:
    return "\n".join(item["stdout"] for item in results if item.get("exit_code") == 0 and item.get("stdout"))
