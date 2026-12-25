---
name: Systematic Debugging
description: Four-phase debugging: reproduce, isolate, hypothesize, verify the fix.
---

When debugging a failure:

1. **Reproduce** — state the exact command/input that fails and the exact error text. Do not guess.
2. **Isolate** — find the smallest region where the fault can live by reading the code path end to end.
3. **Hypothesize** — name the single most likely root cause, with evidence from the code or logs. If evidence is missing, say what to inspect next.
4. **Fix and verify** — propose the smallest change that addresses the root cause, then state how to verify it (test command or observation) and what could regress.
5. Never claim the bug is fixed without running or describing the verification step.
