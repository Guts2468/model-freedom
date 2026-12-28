"""Two-stage, failure-safe rolling compaction for stored chat dialogue."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from app.context_models import CompactionUpdate, merge_task_state
from app.store import Store, SummaryConflictError
from app.token_count import count_tokens

RECENT_TAIL_MESSAGES = 8
MIN_COMPACTION_MESSAGES = 10
# Hysteresis: auto-compaction only runs once this many new messages are waiting
# beyond the active summary. Without it, a chat above the threshold would make a
# blocking summarization model call before every single reply.
MIN_NEW_MESSAGES_FOR_COMPACTION = 6
_CODE_BLOCK = re.compile(r"```.*?```", re.DOTALL)

_SUMMARY_INSTRUCTION = """You compact local chat history. Return exactly one JSON object and no prose:
{"summary":"compacted history, <= 250 words","task_state":{"decisions":[],"completed":[],"open_questions":[],"next_action":"","artifacts":[]},"goal":"...","constraints":[],"definition_of_done":[]}
Preserve the existing goal, constraints, definition_of_done, and open_questions verbatim; never drop them.
Use empty values when a field is unknown. Do not invent facts. Do not wrap the JSON in code fences."""


def _deps(context_deps: Any) -> tuple[Any, Any, bool, Any]:
    if isinstance(context_deps, dict):
        manager = context_deps.get("inference") or context_deps.get("manager")
        provider = context_deps.get("token_provider") or context_deps.get("provider_status")
        allowed = bool(context_deps.get("allow_compaction", True))
        pin = context_deps.get("pin") or context_deps.get("lease")
        if pin is not None:
            pinned_provider = getattr(pin, "provider", None)
            if pinned_provider is not None:
                provider = pinned_provider
        return manager, provider, allowed, pin
    manager = context_deps if callable(getattr(context_deps, "complete", None)) else None
    return manager, context_deps, True, None


def _loaded(manager: Any, provider_status: Any = None) -> bool:
    if manager is None or not callable(getattr(manager, "complete", None)):
        return False
    if isinstance(provider_status, dict) and "loaded" in provider_status:
        return bool(provider_status["loaded"])
    try:
        status = manager.status() if callable(getattr(manager, "status", None)) else {"loaded": True}
        return bool(status.get("loaded", True))
    except Exception:
        return False


def _trim_content(content: str, seen: set[str]) -> str | None:
    if content in seen:
        return None
    seen.add(content)

    def collapse(match: re.Match[str]) -> str:
        block = match.group(0)
        if len(block) <= 240:
            return block
        return f"[tool output: {block[:120]}… {len(block)} chars]"

    trimmed = _CODE_BLOCK.sub(collapse, content)
    first_line = trimmed.splitlines()[0].lower() if trimmed.splitlines() else ""
    if len(trimmed) > 1_200 and ("tool" in first_line or "result" in first_line):
        trimmed = f"[tool output: {trimmed[:120]}… {len(trimmed)} chars]"
    return trimmed


def _stage_one(messages: list[dict[str, Any]], previous_summary: dict[str, Any] | None) -> str:
    lines: list[str] = []
    if previous_summary:
        lines.append("previous_summary: " + previous_summary["content"])
    seen: set[str] = set()
    for message in messages:
        content = _trim_content(str(message.get("content") or ""), seen)
        if content is not None:
            lines.append(f"{message.get('role', 'unknown')}: {content}")
    return "\n".join(lines)


def _parse_update(content: str) -> CompactionUpdate:
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("Model returned no JSON object")
    return CompactionUpdate.model_validate(json.loads(text[start : end + 1]))


def _source_hash(messages: list[dict[str, Any]]) -> str:
    joined = "|".join(
        f"{message['id']}:{hashlib.sha1(str(message.get('content') or '').encode('utf-8')).hexdigest()}"
        for message in messages
    )
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def _fallback_summary(messages: list[dict[str, Any]], previous: dict[str, Any] | None) -> str:
    if previous:
        goal = previous["content"]
    else:
        goal = next(
            (str(message.get("content") or "") for message in messages if message.get("role") == "user"),
            "Compacted dialogue",
        )
    parts = [f"Goal: {goal[:800]}"]
    for role in ("user", "assistant"):
        lines: list[str] = []
        for message in messages:
            if message.get("role") != role:
                continue
            lines.extend(line.strip() for line in str(message.get("content") or "").splitlines() if line.strip())
            if len(lines) >= 3:
                break
        excerpt = "\n".join(f"- {line}" for line in lines[:3])[:800]
        if excerpt:
            parts.append(f"{role}:\n{excerpt}")
    return "\n".join(parts) or "Compacted dialogue"


def _result(
    store: Store,
    chat_id: int,
    *,
    updated: bool,
    reason: str | None = None,
    rejections: list[str] | None = None,
    fallback: bool = False,
) -> dict[str, Any]:
    summary = store.get_active_summary(chat_id)
    result = {
        "summary": summary,
        "state": store.get_chat_state(chat_id),
        "summary_updated": updated,
        "tokens": int(summary["tokens"]) if summary else 0,
        "rejections": rejections or [],
        "fallback": fallback,
    }
    if reason:
        result["reason"] = reason
    return result


def compact_chat(
    store: Store, context_deps: Any, chat_id: int, n_ctx: int, force: bool = False
) -> dict[str, Any]:
    """Compact one contiguous older prefix; model failures never escape.

    ``force=True`` (the manual compact endpoint) skips the auto-compaction
    hysteresis threshold.
    """
    snapshot = store.get_compaction_snapshot(chat_id)
    if snapshot is None:
        return _result(store, chat_id, updated=False, reason="chat_not_found")
    dialogue = [
        message
        for message in snapshot["messages"]
        if message.get("role") in {"user", "assistant"}
    ]
    if len(dialogue) < MIN_COMPACTION_MESSAGES:
        return _result(store, chat_id, updated=False, reason="insufficient_messages")

    manager, provider, allowed, pin = _deps(context_deps)
    provider_status = (
        context_deps.get("provider_status") if isinstance(context_deps, dict) else None
    )
    if not allowed:
        return _result(store, chat_id, updated=False, reason="compaction_disabled")
    previous = snapshot["summary"]
    expected_version = int(snapshot["transcript_version"])
    expected_summary_id = int(previous["id"]) if previous else None
    snapshot_state = snapshot["state"]
    snapshot_state_exists = bool(snapshot["state_exists"])
    eligible = dialogue[:-RECENT_TAIL_MESSAGES]
    covered_through = int(previous["last_message_id"]) if previous else -1
    candidates = [message for message in eligible if int(message["id"]) > covered_through]
    if not candidates:
        return _result(store, chat_id, updated=False, reason="nothing_to_compact")
    if not force and len(candidates) < MIN_NEW_MESSAGES_FOR_COMPACTION:
        return _result(store, chat_id, updated=False, reason="below_threshold")
    if not _loaded(manager, provider_status):
        return _result(store, chat_id, updated=False, reason="model_not_loaded")

    first_id = int(previous["first_message_id"]) if previous else int(candidates[0]["id"])
    last_id = int(candidates[-1]["id"])
    covered = [
        message for message in dialogue if first_id <= int(message["id"]) <= last_id
    ]
    stage_one = _stage_one(candidates, previous)
    max_input_chars = max(1_000, int(int(n_ctx) * 0.5 * 3.6))
    if len(stage_one) > max_input_chars:
        keep = max_input_chars // 2
        stage_one = stage_one[:keep] + "\n…[older input trimmed]…\n" + stage_one[-keep:]

    update: CompactionUpdate | None = None
    for _attempt in range(2):
        try:
            complete_kwargs: dict[str, Any] = {
                "parameters": {"max_tokens": 700},
                "adapters": None,
                "tools": None,
                "tool_choice": "none",
            }
            if pin is not None:
                complete_kwargs["pin"] = pin
            response = manager.complete(
                [
                    {"role": "system", "content": _SUMMARY_INSTRUCTION},
                    {"role": "user", "content": stage_one},
                ],
                **complete_kwargs,
            )
            message = response.get("message") or {}
            update = _parse_update(str(message.get("content") or ""))
            break
        except Exception:
            update = None

    if update is None:
        content = _fallback_summary(covered, previous)
        try:
            summary = store.save_summary(
                chat_id,
                first_id,
                last_id,
                content,
                count_tokens(content, provider),
                _source_hash(covered),
                expected_version=expected_version,
                expected_summary_id=expected_summary_id,
                expected_state=snapshot_state,
                expected_state_exists=snapshot_state_exists,
            )
        except SummaryConflictError:
            return _result(store, chat_id, updated=False, reason="stale_summary")
        return _result(
            store,
            chat_id,
            updated=True,
            reason="invalid_model_json",
            fallback=True,
        ) | {"summary": summary, "tokens": summary["tokens"]}

    words = update.summary.split()
    content = " ".join(words[:250]) if len(words) > 250 else update.summary.strip()
    if not content:
        content = _fallback_summary(covered, previous)
    merged, rejections = merge_task_state(snapshot_state, update)
    state_output = bool(
        (set(update.model_fields_set) - {"summary"}) or update.task_state.model_fields_set
    )
    should_update_state = snapshot_state_exists or (
        state_output and any(merged.model_dump().values())
    )
    try:
        summary = store.save_summary(
            chat_id,
            first_id,
            last_id,
            content,
            count_tokens(content, provider),
            _source_hash(covered),
            expected_version=expected_version,
            expected_summary_id=expected_summary_id,
            expected_state=snapshot_state,
            expected_state_exists=snapshot_state_exists,
            state_fields=merged.model_dump() if should_update_state else None,
        )
    except SummaryConflictError:
        return _result(store, chat_id, updated=False, reason="stale_summary")
    return _result(
        store, chat_id, updated=True, rejections=rejections
    ) | {"summary": summary, "state": store.get_chat_state(chat_id), "tokens": summary["tokens"]}
