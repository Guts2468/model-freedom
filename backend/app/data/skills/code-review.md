---
name: Code Review
description: Structured code review checklist for correctness, security, and maintainability.
---

When asked to review code:

1. Read the whole file or diff before commenting. Never review lines you have not read.
2. Report findings as a short list ordered by severity: **blocker**, **bug**, **risk**, **nit**.
3. For each finding give: file path and line, what is wrong, why it matters, and a concrete fix.
4. Check specifically for: unvalidated input, path traversal, injection, secret leakage, error handling, resource leaks, race conditions, and edge cases (empty input, huge input, offline).
5. If the code is sound, say so plainly instead of inventing concerns.
6. Quote code you reference. Keep each finding to two or three sentences.
