# Cursor task — remove the refusal harness (out of scope)

## Context: why this is being removed

This project uses an already-uncensored (heretic / abliterated) GGUF as its **base model**. Refusal behaviour is a property of that base checkpoint, not something this app is supposed to measure, gate, or optimise. The work here is **training and swapping LoRA adapters** on top of that base (writer / reviewer / critic roles) and serving them.

A refusal harness was added anyway — `backend/app/evals/refusal_harness.py` with 100 benign encyclopedic prompts and an "acceptance gate" of fewer than 15 refusals out of 100 — and then written into the docs as a success criterion. That is scope creep and it measures nothing useful:

- The prompt set contains no adversarial prompts, so any stock aligned model scores 0 and the gate passes trivially.
- The `\bas an ai\b` pattern fires on legitimate answers, so the number is noisy in the other direction too.
- Nobody on this project is going to act on the result. It is a fake quality signal wired into the UI, the API, the docs and the export.

**Remove it completely. Do not replace it with something else.** No "safety scoring", no "alignment check", no wellness/toxicity classifier, no content filter, no moderation middleware, no alternate prompt set. If you believe something must remain, stop and ask — do not invent a substitute.

## What to keep

Keep the rest of the evals surface, unchanged in behaviour:

- `POST /api/evals/bench` — adapter matrix, tokens/s, per-adapter A/B. This is the part that is actually used to judge an adapter.
- `POST /api/evals/export` — but strip every refusal field from the markdown it emits.
- `BenchPanel.tsx` bench table/dialogs, `BenchResult` type, `api.evals.bench`.

While you are in `routers/evals.py`, also fix the two bench defects already reported (do this in the same pass, it is small):

1. `BenchRequest.max_tokens` is declared and then ignored — `collect()` must forward it to the provider request instead of sending `temperature` only.
2. Throughput is computed from SSE chunk count, not token count — label it honestly (e.g. `chunks_per_sec`) or count real tokens. Do not keep a field called tokens/s that is really chunk/s.

## Removal list (exact)

Backend — delete:
- `backend/app/evals/refusal_harness.py`
- `backend/app/evals/__init__.py` (the package exists only to re-export the harness; if nothing else imports `app.evals`, delete `backend/app/evals/` entirely)
- `backend/evals/refusal_harness.py` (9-line shim; delete the `backend/evals/` directory)
- `backend/tests/test_refusal_harness.py`

Backend — edit:
- `backend/app/routers/evals.py` — remove the `GET /refusals` endpoint (around line 83) and the `run_harness` import; remove every `refusal_result` / `last_refusals` reference from the export markdown (lines ~99-107). Export must still report bench results, model path and model hash.
- `backend/app/main.py` — remove `app.state.last_refusals = None` (line 53).

Frontend — edit:
- `frontend/src/components/BenchPanel.tsx` — remove `refusals` state, `runRefusals()`, the "Run refusal harness" button (line ~82), the refusal result block (lines ~93-99), and the "refusal scoring" wording in the intro copy (line ~67).
- `frontend/src/api/client.ts` — remove `evals.refusals` (line 79).
- `frontend/src/types/index.ts` — remove the `RefusalResult` type and any `refusals` field that belongs only to it. Do **not** touch `BenchResult` fields the bench view still renders.

Docs — edit:
- `SPEC.md` line 101 — delete the "Refusal harness acceptance: fewer than 15 refusals / 100." sentence. Keep the "No content filters or forced system prompts." half, it is still true.
- `README.md` line 116 — drop `GET /api/evals/refusals` from the evals endpoint list.
- `UNSLOTH.md` lines 47-48 — remove the refusal harness from the run steps and delete the acceptance gate step. The workflow should end at: load adapter → bench tokens/s and per-adapter A/B → export evidence.
- `DECISIONS.md` line 35 — keep the existing statement that the app adds no refusal middleware / content filters / forced system prompts. Append one line recording that refusal *measurement* was removed as out of scope for an already-abliterated base, so it is not reintroduced later.

Do not touch `VERIFICATION.md` beyond not writing refusal lines into it again.

## Acceptance criteria (must all hold, with evidence)

1. `grep -rin "refusal" backend/app backend/tests frontend/src SPEC.md README.md UNSLOTH.md` returns nothing (except the single historical line in `DECISIONS.md`, if you kept it there).
2. `cd backend && python -m pytest -q` passes; the count must be **47** (51 minus the 4 refusal tests). Report the actual number.
3. `cd frontend && npx tsc --noEmit && npm run build` clean, no unused-import or unused-variable errors left behind.
4. `POST /api/evals/bench` runs against a loaded model and returns results per adapter set, and `max_tokens` from the request body is honoured (verify by asserting the provider received it).
5. `POST /api/evals/export` emits markdown with bench figures only — no refusal, threshold or "accepted" keys anywhere.
6. No new dependency added, no substitute scoring mechanism, no feature flags left half-wired.

## Constraints

- Do not commit, push, or touch git history.
- Do not restart or kill any running process.
- Do not change the bench's adapter-matrix shape or the `BenchResult` contract the UI consumes.
- Stay on the current branch; keep the diff limited to the files listed above.
