"""Token-budgeted system prompt and dialogue compiler."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.agent_tools import build_tools_prompt
from app.attachments import build_context_block
from app.compaction import RECENT_TAIL_MESSAGES, compact_chat
from app.context_models import CompactionUpdate, TaskState, TaskStateUpdate, merge_task_state
from app.hooks import combined_output, run_event
from app.retrieval import CHUNK_OVERLAP, ensure_indexed, retrieve
from app.skill_router import route_skills
from app.skills import build_skills_prompt, list_skills
from app.store import Store
from app.token_count import count_messages_tokens, count_tokens

CompiledContext = dict[str, Any]


def _cap_tokens(text: str, maximum: int, provider: Any, marker: str = "…") -> str:
    if maximum <= 0:
        return ""
    if count_tokens(text, provider) <= maximum:
        return text
    low = 0
    high = len(text)
    best = ""
    while low <= high:
        middle = (low + high) // 2
        candidate = text[:middle].rstrip() + marker
        if count_tokens(candidate, provider) <= maximum:
            best = candidate
            low = middle + 1
        else:
            high = middle - 1
    return best


def render_task_state(state: TaskState | dict[str, Any], provider: Any = None, maximum: int = 800) -> str:
    current = state if isinstance(state, TaskState) else TaskState.model_validate(state)
    lines = ["# Task state"]
    if current.goal:
        lines.append(f"Goal: {current.goal}")
    for field, label in (
        ("constraints", "Constraints"),
        ("definition_of_done", "Definition of done"),
        ("decisions", "Decisions"),
        ("completed", "Completed"),
        ("open_questions", "Open questions"),
    ):
        values = getattr(current, field)
        if values:
            lines.append(f"{label}:")
            lines.extend(f"- {value}" for value in values)
    if current.next_action:
        lines.append(f"Next action: {current.next_action}")
    if current.artifacts:
        lines.append("Artifacts:")
        lines.extend(f"- {value}" for value in current.artifacts)
    return _cap_tokens("\n".join(lines), maximum, provider, "\n…")


def _skill_catalog(skills_dir: Path, provider: Any, exclude: set[str] | None = None) -> str:
    skills = list_skills(skills_dir)
    if exclude:
        skills = [skill for skill in skills if skill["id"] not in exclude]
    if not skills:
        return ""
    lines = ["# Available skills"]
    for index, skill in enumerate(skills):
        description = str(skill.get("description") or "")[:80]
        line = f"- {skill['id']}: {skill.get('name') or skill['id']}"
        if description:
            line += f" — {description}"
        candidate = "\n".join([*lines, line])
        if count_tokens(candidate, provider) > 600:
            remaining = len(skills) - index
            lines.append(f"…{remaining} more")
            return _cap_tokens("\n".join(lines), 600, provider)
        lines.append(line)
    return "\n".join(lines)


def _n_ctx(provider_status: dict[str, Any], loaded_n_ctx: Any, payload: Any) -> int:
    parameters = provider_status.get("parameters") or {}
    value = parameters.get("n_ctx") if isinstance(parameters, dict) else None
    if value is None:
        value = loaded_n_ctx
    payload_parameters = getattr(payload, "parameters", None)
    if value is None and payload_parameters is not None:
        if isinstance(payload_parameters, dict):
            value = payload_parameters.get("n_ctx")
        else:
            value = getattr(payload_parameters, "n_ctx", None)
    try:
        return int(value or 4096)
    except (TypeError, ValueError):
        return 4096


def _dialogue(
    store: Store,
    chat_id: int | None,
    user_message: str,
    history: list[dict[str, Any]],
    prefix_max_message_id: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None, int | None]:
    if chat_id is None:
        return [dict(message) for message in history], None, None
    chat = store.get_chat(chat_id)
    if chat is None:
        raise KeyError(f"Chat {chat_id} not found")
    stored = chat["messages"]
    excluded_id = None
    if prefix_max_message_id is not None:
        stored = [message for message in stored if int(message["id"]) < prefix_max_message_id]
        # The last stored message in a rerun prefix is the user prompt being
        # regenerated; supply it as the current message, never as history.
        if stored and stored[-1].get("role") == "user" and stored[-1].get("content") == user_message:
            excluded_id = int(stored[-1]["id"])
        dialogue = [
            dict(message)
            for message in stored
            if message.get("role") in {"user", "assistant"}
            and int(message["id"]) != excluded_id
        ]
        return dialogue, {**chat, "messages": stored}, excluded_id
    if not stored:
        return [dict(message) for message in history], chat, None
    excluded_id = None
    last = stored[-1]
    if last.get("role") == "user" and last.get("content") == user_message:
        excluded_id = int(last["id"])
    dialogue = [
        dict(message)
        for message in stored
        if message.get("role") in {"user", "assistant"} and int(message["id"]) != excluded_id
    ]
    return dialogue, chat, excluded_id


def _cached_attachment_texts(store: Store, chat_id: int) -> dict[str, str]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for chunk in store.list_attachment_chunks(chat_id):
        grouped.setdefault(chunk["path"], []).append(chunk)
    texts: dict[str, str] = {}
    for path, chunks in grouped.items():
        chunks.sort(key=lambda item: int(item["chunk_index"]))
        text = ""
        for chunk in chunks:
            content = str(chunk["content"])
            text += content[CHUNK_OVERLAP:] if int(chunk["chunk_index"]) > 0 else content
        texts[path] = text
    return texts


def _manifest(attachments: list[dict[str, Any]], texts: dict[str, str], provider: Any, budget: int) -> str:
    entries: list[str] = []
    for attachment in attachments:
        raw_path = str(attachment.get("path") or "")
        path = Path(raw_path).expanduser()
        name = str(attachment.get("name") or path.name)
        kind = str(attachment.get("kind") or ("folder" if path.is_dir() else "file"))
        entry = f"{name} ({kind}) — {raw_path}"
        if kind == "folder":
            children = [
                Path(candidate).name
                for candidate in texts
                if Path(candidate) == path or path in Path(candidate).parents
            ]
            if children:
                entry += " [" + ", ".join(children) + "]"
        entries.append(entry)
    if not entries:
        return ""
    line = "Attached context: " + "; ".join(entries)
    return _cap_tokens(line, min(300, max(32, budget // 8)), provider)


def _block(kind: str, item: dict[str, Any]) -> str:
    if kind == "chunks":
        return f"### {item['path']}:{item['start_line']}-{item['end_line']}\n{item['content']}"
    if kind == "messages":
        return f"{item.get('role', 'message')}: {item['content']}"
    return str(item["content"])


def _group_block(kind: str, items: list[dict[str, Any]]) -> str:
    if not items:
        return ""
    heading = {
        "chunks": "## Relevant excerpts from attached files",
        "messages": "## Earlier messages",
        "tool_results": "## Earlier tool results",
    }[kind]
    return heading + "\n" + "\n\n".join(_block(kind, item) for item in items)


def compile_context(
    store: Store,
    provider_status: dict[str, Any] | None,
    loaded_n_ctx: int | None,
    payload: Any,
    skills_dir: Path,
    hooks_for_chat: Any,
    user_message: str,
    history: list[dict[str, Any]],
    chat_id: int | None,
    *,
    inference: Any = None,
    allow_compaction: bool = True,
    tools_enabled: bool | None = None,
    prefix_max_message_id: int | None = None,
    max_tool_result_event_id: int | None = None,
    sync_fts: bool = True,
) -> CompiledContext:
    provider_status = provider_status or {}
    provider = inference or provider_status
    n_ctx = _n_ctx(provider_status, loaded_n_ctx, payload)
    budget = int(n_ctx * 0.75)
    dialogue, chat, excluded_message_id = _dialogue(
        store, chat_id, user_message, history, prefix_max_message_id
    )

    summary_updated = False
    if chat_id is not None and allow_compaction and prefix_max_message_id is None:
        compaction = compact_chat(
            store,
            {
                "inference": inference,
                "provider_status": provider_status,
                "token_provider": provider,
                "allow_compaction": True,
            },
            chat_id,
            n_ctx,
        )
        summary_updated = bool(compaction.get("summary_updated"))

    if chat_id is not None:
        ensure_indexed(store, chat_id, sync_fts=sync_fts)
    attachments = list((chat or {}).get("attachments") or [])
    summary = store.get_active_summary(chat_id) if chat_id is not None else None
    if summary is not None and prefix_max_message_id is not None:
        if int(summary["last_message_id"]) >= prefix_max_message_id:
            summary = None

    if tools_enabled is None:
        requested_tools = getattr(payload, "use_tools", None)
        if requested_tools is None:
            requested_tools = bool(store.get_setting("file_tools_enabled", False))
        supports_tools = bool(
            provider_status.get(
                "supports_tools", provider_status.get("backend") == "llama_server"
            )
        )
        tools_enabled = bool(requested_tools and store.list_scan_roots() and supports_tools)

    tail = [dict(message) for message in dialogue[-RECENT_TAIL_MESSAGES:]]
    tail_ids = [int(message["id"]) for message in tail if message.get("id") is not None]
    if excluded_message_id is not None:
        # The just-sent user message is supplied separately; never retrieve it
        # back as an "earlier message".
        tail_ids.append(excluded_message_id)
    retrieved: dict[str, list[dict[str, Any]]] = {"chunks": [], "messages": [], "tool_results": []}
    if chat_id is not None:
        found = retrieve(
            store,
            chat_id,
            user_message,
            {
                "messages": 6,
                "chunks": 4,
                "tool_results": 4,
                "exclude_message_ids": tail_ids,
                "max_message_id": prefix_max_message_id,
                "max_event_id": max_tool_result_event_id,
            },
        )
        retrieval_budget = min(int(budget * 0.15), 2500)
        remaining = retrieval_budget
        for kind in ("chunks", "messages", "tool_results"):
            for item in found[kind]:
                if kind == "messages":
                    stored_message = next(
                        (message for message in dialogue if int(message["id"]) == int(item["message_id"])),
                        None,
                    )
                    item = {**item, "role": (stored_message or {}).get("role", "message")}
                tokens = count_tokens(_block(kind, item), provider)
                if tokens <= remaining:
                    retrieved[kind].append(item)
                    remaining -= tokens

    attachment_texts = _cached_attachment_texts(store, chat_id) if chat_id is not None else {}
    attachment_chars = sum(len(text) for text in attachment_texts.values())
    full_attachments = bool(attachments) and attachment_chars <= 6_000
    manifest = _manifest(attachments, attachment_texts, provider, budget)

    def retrieved_content() -> str:
        parts = ["# Retrieved context"] if attachments or any(retrieved.values()) else []
        if manifest:
            parts.append(manifest)
        if attachments and full_attachments:
            block = build_context_block(attachments)
            if block:
                parts.append(block)
        elif attachments:
            note = "Full file content not included"
            if tools_enabled:
                note += "; use read_file tool for more."
            else:
                note += "."
            parts.append(note)
        parts.extend(
            _group_block(kind, retrieved[kind])
            for kind in ("chunks", "messages", "tool_results")
        )
        return "\n\n".join(part for part in parts if part)

    hook_context = ""
    if isinstance(hooks_for_chat, str):
        hook_context = hooks_for_chat
    elif hooks_for_chat:
        results = run_event(
            hooks_for_chat,
            "pre_prompt",
            {
                "chat_id": chat_id,
                "message": user_message,
                "skills": list(getattr(payload, "skills", []) or []),
            },
        )
        hook_context = combined_output(results)

    state = store.get_chat_state(chat_id) if chat_id is not None else None
    has_state = bool(
        chat_id is not None
        and store.chat_state_exists(chat_id)
        and state
        and any(state.values())
    )

    # Skill router: explicit selections always apply; additionally, the most
    # relevant installed skills for this message are injected automatically.
    explicit_skills = [str(item) for item in (getattr(payload, "skills", []) or [])]
    routed_skills: list[str] = []
    if bool(store.get_setting("skill_router_enabled", True)):
        available = [skill for skill in list_skills(skills_dir) if skill["id"] not in explicit_skills]
        routed_skills = route_skills(available, str(user_message))
    effective_skill_ids = [*explicit_skills, *routed_skills]
    selected_skills_prompt = build_skills_prompt(skills_dir, effective_skill_ids)
    if selected_skills_prompt and routed_skills:
        selected_skills_prompt += (
            "\n\n_Auto-routed skills for this request: "
            + ", ".join(routed_skills)
            + "_"
        )
    slots = [
        {"name": "system_prompt", "content": getattr(payload, "system_prompt", "")},
        {
            "name": "pinned_state",
            "content": render_task_state(
                state or {}, provider, min(800, max(32, budget // 2))
            ) if has_state else "",
        },
        {
            "name": "selected_skills",
            "content": selected_skills_prompt,
        },
        {"name": "skill_catalog", "content": _skill_catalog(skills_dir, provider, set(effective_skill_ids))},
        {
            "name": "rolling_summary",
            "content": f"# Compacted history\n{summary['content']}" if summary else "",
        },
        {"name": "retrieved_context", "content": retrieved_content()},
        {
            "name": "hook_context",
            "content": "## Hook context\n" + hook_context if hook_context else "",
        },
        {
            "name": "tools_prompt",
            "content": build_tools_prompt(store.list_scan_roots()) if tools_enabled else "",
        },
    ]

    def system_content() -> str:
        return "\n\n".join(slot["content"] for slot in slots if slot["content"])

    current = {"role": "user", "content": str(user_message)}

    def build_messages() -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        system = system_content()
        if system:
            messages.append({"role": "system", "content": system})
        for message in tail:
            messages.append({key: value for key, value in message.items() if key != "id"})
        messages.append(current)
        return messages

    def total_tokens() -> int:
        return count_messages_tokens(build_messages(), provider)

    truncated = False
    skills_truncated = False
    summary_truncated = False
    for _ in range(512):
        total = total_tokens()
        if total <= budget:
            break
        truncated = True
        if full_attachments:
            full_attachments = False
            slots[5]["content"] = retrieved_content()
            continue
        if any(retrieved.values()):
            for kind in ("tool_results", "messages", "chunks"):
                if retrieved[kind]:
                    retrieved[kind].pop()
                    break
            slots[5]["content"] = retrieved_content()
            continue
        if slots[3]["content"]:
            slots[3]["content"] = ""
            continue
        if len(tail) > 2:
            tail = tail[1:]
            continue
        if slots[2]["content"] and not skills_truncated:
            overflow = total - budget
            maximum = max(0, count_tokens(slots[2]["content"], provider) - overflow)
            slots[2]["content"] = _cap_tokens(
                slots[2]["content"], maximum, provider, "\n…[truncated]"
            )
            skills_truncated = True
            continue
        if slots[4]["content"] and not summary_truncated:
            overflow = total - budget
            maximum = max(0, count_tokens(slots[4]["content"], provider) - overflow)
            slots[4]["content"] = _cap_tokens(
                slots[4]["content"], maximum, provider, "\n…[truncated]"
            )
            summary_truncated = True
            continue
        mutable = [
            index
            for index in range(len(slots) - 1, -1, -1)
            if index not in {1, 5} and slots[index]["content"]
        ]
        if mutable:
            index = mutable[0]
            overflow = total - budget
            maximum = max(0, count_tokens(slots[index]["content"], provider) - overflow)
            slots[index]["content"] = _cap_tokens(
                slots[index]["content"], maximum, provider, "\n…[truncated]"
            )
            continue
        dialogue_messages = [*tail, current]
        reducible = [message for message in dialogue_messages if len(str(message.get("content") or "")) > 0]
        if not reducible:
            break
        message = max(reducible, key=lambda item: len(str(item.get("content") or "")))
        content = str(message.get("content") or "")
        overflow = total - budget
        maximum = max(0, count_tokens(content, provider) - overflow)
        shortened = _cap_tokens(content, maximum, provider, "…[truncated]")
        if shortened == content:
            shortened = content[:-1]
        message["content"] = shortened
    else:
        truncated = True

    messages = build_messages()
    total = count_messages_tokens(messages, provider)
    sections = [
        {"name": slot["name"], "tokens": count_tokens(slot["content"], provider)}
        for slot in slots
        if slot["content"]
    ]
    return {
        "messages": messages,
        "sections": sections,
        "budget_tokens": budget,
        "total_tokens": total,
        "prompt_tokens": total,
        "summary_updated": summary_updated,
        "routed_skills": routed_skills,
        "compacted": summary_updated,
        "truncated": truncated,
        "retrieved": {kind: len(items) for kind, items in retrieved.items()},
    }


__all__ = [
    "CompiledContext",
    "CompactionUpdate",
    "TaskState",
    "TaskStateUpdate",
    "compile_context",
    "merge_task_state",
    "render_task_state",
]
