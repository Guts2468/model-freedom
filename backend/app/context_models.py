"""Pinned task-state models and compaction merge rules."""

from __future__ import annotations
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class TaskState(BaseModel):
    goal: str = ""
    constraints: list[str] = Field(default_factory=list)
    definition_of_done: list[str] = Field(default_factory=list)
    decisions: list[str] = Field(default_factory=list)
    completed: list[str] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)
    next_action: str = ""
    artifacts: list[str] = Field(default_factory=list)


class TaskStateUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    goal: str | None = None
    constraints: list[str] | None = None
    definition_of_done: list[str] | None = None
    decisions: list[str] | None = None
    completed: list[str] | None = None
    open_questions: list[str] | None = None
    next_action: str | None = None
    artifacts: list[str] | None = None


class CompactionUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: str = Field(min_length=1)
    task_state: TaskStateUpdate = Field(default_factory=TaskStateUpdate)
    goal: str | None = None
    constraints: list[str] | None = None
    definition_of_done: list[str] | None = None


def _union(previous: list[str], reported: list[str] | None) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for value in [*previous, *(reported or [])]:
        item = str(value).strip()
        if item and item not in seen:
            merged.append(item)
            seen.add(item)
        if len(merged) >= 20:
            break
    return merged


def _reported_field(update: CompactionUpdate | TaskStateUpdate, field: str) -> tuple[bool, Any]:
    if isinstance(update, CompactionUpdate) and field in {"goal", "constraints", "definition_of_done"}:
        if field in update.model_fields_set:
            return True, getattr(update, field)
    task_update = update.task_state if isinstance(update, CompactionUpdate) else update
    if field in task_update.model_fields_set:
        return True, getattr(task_update, field)
    return False, None


def merge_task_state(
    previous: TaskState | dict[str, Any],
    update: CompactionUpdate | TaskStateUpdate,
) -> tuple[TaskState, list[str]]:
    """Merge model output without allowing it to erase pinned user state."""
    current = previous if isinstance(previous, TaskState) else TaskState.model_validate(previous)
    merged = current.model_copy(deep=True)
    rejections: list[str] = []

    present, goal = _reported_field(update, "goal")
    if present and goal is not None:
        reported_goal = str(goal).strip()
        if current.goal:
            if reported_goal != current.goal:
                rejections.append("goal_change_rejected")
        elif reported_goal:
            rejections.append("goal_creation_rejected")
        # A compaction model never creates or changes the pinned goal.

    for field in ("constraints", "definition_of_done"):
        present, reported = _reported_field(update, field)
        if not present or reported is None:
            continue
        previous_items = getattr(current, field)
        reported_items = [str(item).strip() for item in reported if str(item).strip()]
        if previous_items and any(item not in reported_items for item in previous_items):
            rejections.append(f"{field}_drop_rejected")
        setattr(merged, field, _union(previous_items, reported_items))

    for field in ("decisions", "completed", "artifacts"):
        present, reported = _reported_field(update, field)
        if present and reported is not None:
            setattr(merged, field, _union(getattr(current, field), reported))

    present, reported = _reported_field(update, "open_questions")
    if present and reported is not None:
        previous_items = current.open_questions
        reported_items = [str(item).strip() for item in reported if str(item).strip()]
        if previous_items and any(item not in reported_items for item in previous_items):
            rejections.append("open_questions_drop_rejected")
        merged.open_questions = _union(previous_items, reported_items)

    present, next_action = _reported_field(update, "next_action")
    if present and next_action is not None:
        merged.next_action = str(next_action).strip()
    return merged, rejections
