# Repeatable local quality comparison

`scripts/compare_runs.py` scores fixed synthetic tasks for exact JSON, code answers, relevant-file retrieval, and retained constraints. It uses only the Python standard library.

Default mode is offline: recorded SSE fixtures under `backend/app/data/compare_runs`. Live mode is opt-in and talks only to a loopback Model Freedom API with a model that is already loaded.

## Safety

- Never loads, unloads, or changes settings.
- Does not attach to existing chats, send private data, or enable file tools. Live requests still create run and event records in the configured app store, even with `use_tools: false`.
- Configured `pre_prompt` and `post_response` hooks can run for live requests even with `use_tools: false`; disabling tools does not disable hooks or run persistence.
- Loopback openers bypass environment proxies and retain redirect refusal.
- Offline mode performs no network requests and creates no run records.
- Live retrieval is skipped because attaching files would write chats on the running app store.
- Persistence-only tasks are skipped unless isolated temporary state is available. Explicit recorded skips stay visible in the report and do not count as passes.
- `tokens_per_second` (legacy client throughput) is reported only when a reliable completion token count is present. Provider `timings` rates are reported separately as `generation_tokens_per_second` and `prompt_tokens_per_second`.

## Commands

Offline comparison of the recorded baseline and candidate runs:

```sh
python scripts/compare_runs.py
python scripts/compare_runs.py --json
```

Use a different fixture directory:

```sh
python scripts/compare_runs.py --fixtures backend/app/data/compare_runs --json
```

Opt-in loopback benchmark of an already loaded model (backend default `http://127.0.0.1:8765`):

```sh
python scripts/compare_runs.py --live --base-url http://127.0.0.1:8765 --json
```

Non-loopback URLs are rejected. Missing files, malformed JSON, and invalid task schemas exit with an actionable error and no traceback.

## Report fields

Each run records model, adapter scales, context, and sampling when the fixture or `/api/inference/status` provides them. Live mode reads enabled adapters from status and retains each enabled adapter's `id`, `scale`, `slot`, and `path` in the snapshot and drift check, including zero scales. Chat requests send only the `id`, `scale`, and `slot` fields accepted by `ChatStreamRequest`, on both warmup and measured `/api/chat/stream` requests so the published score matches provider adapter selection. Ambiguous mappings (missing or duplicate IDs, invalid slots, or invalid paths) and unsupported mappings such as `vllm_http` or `llama_cpp_inprocess` adapters are rejected instead of scored; `llama_cpp_inprocess` is refused because it mutates shared adapter scales per request. Sampling values from the loaded model are reused, and the benchmark aborts if model, adapters (including paths), context, or sampling change mid-run.

Measured tasks record time to the first nonblank answer token in a complete SSE event (reasoning and blank tokens are excluded), elapsed time, pass/fail/skip, and failures. Each measured row also reports provider `generation_tokens_per_second` (from `predicted_per_second`, or `predicted_n` and `predicted_ms`) and `prompt_tokens_per_second` (from `prompt_per_second`, or `prompt_n` and `prompt_ms`), matching the finite-positive and safe-integer validation in `frontend/src/lib/inferenceMetrics.ts`. Provider rates prefer the finite positive provider rate and otherwise derive tokens per second from a safe positive integer count and finite positive elapsed milliseconds; booleans, non-finite values, and unsafe counts are rejected. Only safe finite timing fields are carried on live and offline rows for scoring, and legacy client `tokens_per_second` remains separate. Warm-up results are listed separately and excluded from pass counts. Offline recorded runs must supply warmup and measured as JSON lists when present; explicit `false`, `0`, `null`, strings, or objects are rejected. They must include every measured task exactly once; missing, duplicate, or unknown task IDs are rejected before summarizing. Measured rows follow `tasks.json` order.

Task schemas validate required fields per kind so malformed tasks cannot pass vacuously: `exact_json` requires `expected`, `code` requires a nonempty `expected_contains` list of nonempty strings, `retrieval` requires a nonempty `relevant_file` and nonempty `must_include` list (with optional `must_exclude`), and `constraints` requires a nonempty `must_include` list, a nonempty `must_start_with` string, or both.

The packaged `code_answer` uses a bounded Python syntax tree to require a single undecorated `add(a, b)` function returning `a + b`. Fences, spacing and comments are allowed. Quoted snippets and additional statements fail. Generic code scoring collapses unquoted whitespace and discards Python comments entirely (including comments containing apostrophes) while preserving whitespace inside quoted string literals (including `#` characters inside string literals). Generated code is never executed. Each expected snippet and each constraint prefix or marker is checked independently.

A successful stream must reach `done: true` without an error or malformed event. Live streams must also report `run_status: "completed"`, matching `backend/app/routers/inference.py`; partial, cancelled, failed, missing-terminal, and malformed streams fail even when their answer text would otherwise score correctly. Offline fixtures may omit `run_status`, but may not omit `done`.

A passing constraint check can still warn if the answer continues into a new ChatML user turn. Failed responses are also checked for repeated leaked chat-template delimiters (for example repeated `[INST] ... [/INST]` turns). The check is conservative: it requires repeated known delimiter tokens outside quoted/code literals, and in code responses Mistral-style `[INST]`/`[/INST]` markers must both repeat to avoid flagging Python list expressions. Matches add an actionable `warnings` entry to the row in both offline and live JSON reports and print it in text reports. Warnings include only delimiter names and counts, never raw model output, and they do not change pass/fail scores, apply overrides, or alter model/chat-template settings.

## Tests

```sh
cd backend && .venv/bin/python -m pytest tests/test_compare_runs.py tests/test_compare_transport.py -q
```

The tests cover fragmented UTF-8 and CRLF SSE events, complete-event TTFT measurement, stream errors and terminal validity, proxy handling, missing metrics, skipped tasks, adapter request mapping and path drift, explicit phase validation, per-kind task schema validation, comment-aware quoted-literal code scoring, fixture scores (baseline 4/4, candidate 3/4), CLI error handling, and deterministic offline scoring. Router validation uses a fake local provider and temporary database; no test contacts a live model.

## Limitations

- Offline scores reflect the recorded fixtures, not a live model.
- Live mode cannot isolate chat persistence on the running app database, so retrieval stays skipped. Every live chat request creates run/event records and can trigger configured hooks even with `use_tools: false`; use an isolated app instance when those side effects are unacceptable.
- The chat stream reports `prompt_tokens` and optional provider `timings`; completion token counts are often absent, so live legacy `tokens_per_second` is usually unavailable even when provider generation and prompt rates are available from `timings`.
- The CLI does not start a backend or load a GGUF file.
