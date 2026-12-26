"""Keyword-based skill router.

Only a few skills should be injected into a prompt at a time. The router scores
each installed skill against the user's message using tokens from the skill's
name, description, and opening lines, and returns the best matches above a
small threshold. Explicitly selected skills are always included separately.
"""

from __future__ import annotations

import re
from typing import Any

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "could", "do",
    "does", "for", "from", "get", "have", "how", "i", "if", "in", "into", "is",
    "it", "its", "just", "me", "my", "need", "of", "on", "or", "please", "should",
    "so", "some", "that", "the", "their", "them", "then", "there", "these", "this",
    "to", "use", "using", "want", "was", "we", "were", "what", "when", "where",
    "which", "who", "why", "will", "with", "would", "you", "your",
}

WORD_RE = re.compile(r"[a-z0-9][a-z0-9+#.-]*", re.IGNORECASE)


def tokenize(text: str) -> set[str]:
    tokens: set[str] = set()
    for raw in WORD_RE.findall(text.lower()):
        token = raw.strip(".-")
        if len(token) < 3 or token in STOPWORDS:
            continue
        tokens.add(token)
        # Index simple singulars so "tests" matches "test".
        if token.endswith("s") and len(token) > 3:
            tokens.add(token[:-1])
    return tokens


def score_skill(skill: dict[str, Any], message: str, message_tokens: set[str] | None = None) -> float:
    tokens = message_tokens if message_tokens is not None else tokenize(message)
    if not tokens:
        return 0.0
    name = str(skill.get("name") or "")
    description = str(skill.get("description") or "")
    opening = "\n".join(str(skill.get("content") or "").splitlines()[:15])
    score = 0.0
    score += 3.0 * len(tokens & tokenize(name))
    score += 1.5 * len(tokens & tokenize(description))
    score += 0.5 * len(tokens & tokenize(opening))
    lowered_name = name.lower().strip()
    lowered_message = message.lower()
    if lowered_name and lowered_name in lowered_message:
        score += 4.0
    # Skill id words (e.g. "code-review") count like name tokens.
    skill_id = str(skill.get("id") or "")
    if skill_id:
        score += 2.0 * len(tokens & tokenize(skill_id))
    return score


def route_skills(
    skills: list[dict[str, Any]],
    message: str,
    *,
    limit: int = 3,
    min_score: float = 2.0,
) -> list[str]:
    """Return ids of the skills most relevant to `message` (best first)."""
    message_tokens = tokenize(message)
    if not message_tokens:
        return []
    scored: list[tuple[float, str]] = []
    for skill in skills:
        skill_id = str(skill.get("id") or "")
        if not skill_id:
            continue
        score = score_skill(skill, message, message_tokens)
        if score >= min_score:
            scored.append((score, skill_id))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [skill_id for _, skill_id in scored[: max(0, limit)]]
