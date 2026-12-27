# Repeatable local quality comparison

`scripts/compare_runs.py` scores fixed synthetic tasks for exact JSON, code answers, relevant-file retrieval, and retained constraints. It uses only the Python standard library.

Default mode is offline: recorded SSE fixtures under `scripts/fixtures/compare_runs`. Live mode is opt-in and talks only to a loopback Model Freedom API with a model that is already loaded.

## Safety

- Never loads, unloads, or changes settings.
- Does not attach to existing chats, send private data, or enable file tools. Live requests still create run and event records in the configured app store, even with `use_tools: false`.
- Configured `pre_prompt` and `post_response` hooks can run for live requests even with `use_tools: false`; disabling tools does not disable hooks or run persistence.
- Loopback openers bypass environment proxies and retain redirect refusal.
- Offline mode performs no network requests and creates no run records.
- Live retrieval is skipped because attaching files would write chats on the running app store.
- Persistence-only tasks are skipped unless isolated temporary state is available. Explicit recorded skips stay visible in the report and do not count as passes.
- `tokens_per_second` is reported only when a reliable completion token count is present.

## Commands

Offline comparison of the recorded baseline and candidate runs:

```sh
python scripts/compare_runs.py
python scripts/compare_runs.py --json
```

Use a different fixture directory:

```sh
python scripts/compare_runs.py --fixtures scripts/fixtures/compare_runs --json
```

Opt-in loopback benchmark of an already loaded model (backend default `http://127.0.0.1:8765`):

```sh
python scripts/compare_runs.py --live --base-url http://127.0.0.1:8765 --json
```

Non-loopback URLs are rejected. Missing files, malformed JSON, and invalid task schemas exit with an actionable error and no traceback.

## Report fields

Each run records model, adapter scales, context, and sampling when the fixture or `/api/inference/status` provides them. Live mode reads enabled adapters from status and sends those exact IDs and scales, including zero scales, on both warmup and measured `/api/chat/stream` requests so the published score matches `ChatStreamRequest` and provider adapter selection. Ambiguous mappings (missing or duplicate IDs) and unsupported mappings such as `vllm_http` adapters are rejected instead of scored. Sampling values from the loaded model are reused, and the benchmark aborts if model, adapters, context, or sampling change mid-run.

Measured tasks record time to the first nonblank answer token in a complete SSE event (reasoning and blank tokens are excluded), elapsed time, pass/fail/skip, and failures. Warm-up results are listed separately and excluded from pass counts. Offline recorded runs must include every measured task exactly once; missing, duplicate, or unknown task IDs are rejected before summarizing. Measured rows follow `tasks.json` order.

Code scoring collapses unquoted whitespace only. Spaces inside quoted literals are preserved, and generated code is never executed. Each expected snippet and each constraint prefix or marker is checked independently.

A successful stream must reach `done: true` without an error or malformed event. Live streams must also report `run_status: "completed"`, matching `backend/app/routers/inference.py`; partial, cancelled, failed, missing-terminal, and malformed streams fail even when their answer text would otherwise score correctly. Offline fixtures may omit `run_status`, but may not omit `done`.

## Tests

```sh
cd backend && .venv/bin/python -m pytest tests/test_compare_runs.py tests/test_compare_transport.py -q
```

The tests cover fragmented UTF-8 and CRLF SSE events, complete-event TTFT measurement, stream errors and terminal validity, proxy handling, missing metrics, skipped tasks, adapter request mapping, recorded-run task validation, quoted-literal code scoring, CLI error handling, and deterministic offline scoring. Router validation uses a fake local provider and temporary database; no test contacts a live model.

## Limitations

- Offline scores reflect the recorded fixtures, not a live model.
- Live mode cannot isolate chat persistence on the running app database, so retrieval stays skipped. Every live chat request creates run/event records and can trigger configured hooks even with `use_tools: false`; use an isolated app instance when those side effects are unacceptable.
- The chat stream reports `prompt_tokens` and optional provider `timings`; completion token counts are often absent, so live `tokens_per_second` is usually unavailable.
- The CLI does not start a backend or load a GGUF file.
