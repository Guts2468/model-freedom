# Model Freedom — project review & LoRA-switch integration starting point

19 December 2026 · Review of the current codebase against the attached design docs
(`3. Single-Model LoRA Switch Design.txt` and `LoRA-integration-review.md`).

## 1. Project review (current state)

### What exists and works
- **Backend** (FastAPI + SQLite): model discovery with a spec-compliant GGUF header
  parser (hostile-array-count fixture tested), safetensors/PyTorch indexing, scan roots,
  profiles, chat persistence with export/import, confined file tools with an enable flag,
  and an honest status story — no fake generation anywhere.
- **Inference layer** (`backend/app/inference.py`): in-process `llama_cpp.Llama` with a
  lazy loader, merged defaults, SSE streaming via `create_chat_completion(stream=True)`,
  and two LoRA paths: legacy `lora_path`/`lora_scale` kwargs, and runtime
  `create_lora_adapter`/`set_lora_adapter` when available.
- **Verification is real**: 28 backend tests, `tsc --noEmit` + vite build, live API
  probes with honest 409s where the runtime is absent (`VERIFICATION.md`).
- **Security posture is above average for this kind of app**: path confinement on every
  load/file call, delete-does-not-unlink, HF opt-in gating, no telemetry, no forced
  system prompts.

### Gaps that matter for the LoRA-switch design
1. **No multi-role serving.** The current `stream()` has one model instance and one set
   of adapters applied globally. There is no per-request adapter/scale selection — which
   is the entire point of the design.
2. **In-process llama-cpp-python vs. the design's `llama-server`.** The revised review doc
   targets `llama-server` HTTP (`--lora … --lora-init-without-apply`, top-level
   `"lora":[{"id":0,"scale":…}]` per request, `/lora-adapters` GET, JSON-schema
   `response_format`). llama-cpp-python has no equivalent per-request adapter toggle in
   a single loaded model — you'd be fighting the library instead of the design.
3. **No structured-output enforcement or response validation.** Chat streaming accepts
   whatever the model emits; there is no json_schema `response_format`, no
   finish-reason/schema validation, no verdict allowlist.
4. **No action/permission layer.** The design's core pipeline (typed action → policy →
   deny/approval → optional review → execute once) has no counterpart. File tools are
   the closest primitive but are static enable/disable, not per-action binding.
5. **No replay/bench harness.** No JSONL fixture format, no offline scoring, no timing
   instrumentation for writer-resume cost.
6. Minor: quantization tag parsing is cosmetic (`general.quantization_version`), chat
   export/import controls are missing from the UI — irrelevant to this integration but
   noted for the backlog.

### Fit assessment
The design doc explicitly says: pilot offline, defer training and enforcement, use
llama-server, Qwen3-8B Q5_K_M, direct HTTP first. Model Freedom is the right home for
the **operator UI** around that pilot (profiles, benchmarks, adapter inventory), but the
pilot itself should live in `pilot/` and talk to `llama-server`, not to the app's
in-process backend. Do not convert the app to vLLM (rejected in the design: no measured
concurrency pressure, and VRAM on the 5060 Ti 16 GB is tight).

## 2. Where to start — ordered entry points

### Step 0 — Servable artifacts (prerequisite, no code)
- Download/verify `Qwen3-8B-GGUF` Q5_K_M (~5.45 GiB) into a scan root. Your discovery
  scan will index it — that gives you a free sanity check of the metadata path.
- Confirm the installed `llama-server` build matches the pinned revision the review doc
  cites (`ef5421c58`); your VERIFICATION notes say b13467/ef5421c58 is present.

### Step 1 — `pilot/bench/`: direct-HTTP replay client (Agent A scope)
This is the concrete first coding task, and it touches none of the app:
- JSONL fixtures: `{id, group, intent, action, expected_verdict, expected_reason_code}`.
- Non-streaming POST to `/v1/chat/completions` on `llama-server` with the review doc's
  `tool_review_v1` json_schema `response_format`, temperature 0, 64-token cap.
- Local validation: one choice, `finish_reason=stop`, exact enum pairs
  (allow/in_scope, deny/out_of_scope, deny/sensitive, ask_user/uncertain).
- Role-switch tests: `"lora":[{"id":0,"scale":1.0}]` vs `scale:0.0` vs omitted, plus a
  stripped-field negative test that must fail.
- Timing capture: p50/p95 queue, prefill, decode, **writer resume** — the design's main
  unknown.

### Step 2 — `pilot/eval/`: rules baseline + fixtures (Agent B scope)
Pure-Python deterministic policy scorer, grouped splits, safe/sensitive twins, injection
cases. This is where "rules alone vs rules+prompting" gets decided before any adapter is
trained.

### Step 3 — First integration into the app: adapter-aware profiles
Once the bench proves role isolation:
- Extend `LoraAdapter` / `InferenceManager` to represent **roles** (`writer` /
  `reviewer`) rather than a flat adapter list.
- Add a `serving` profile type: base GGUF + decision-adapter GGUF + llama-server launch
  flags, so Model Freedom can start/stop/health-check the server (a natural extension of
  your existing lazy-load lifecycle: `POST /api/inference/load` gains a backend kind of
  `llama-server` vs `in-process`).
- Surface the bench results (verdicts, timing) as a read-only panel — no new dashboard
  library per the design.

### Explicitly NOT first
- No LoRA training. No enforcement wiring into Hermes or the app's file tools. No
  approval-binding changes. Those come only after the replay gate passes (zero policy
  bypasses, zero executions on invalid authorization) and performance budgets are set.

## 3. Minimal first milestone
1. `llama-server` up on 127.0.0.1:18081 with the pinned launch profile.
2. `pilot/bench/` client passing schema-validation and role-switch tests on known
   discriminating fixtures.
3. `pilot/eval/` rules baseline scored on the frozen fixture split.
4. Written gate decision: keep rules / add prompting / consider training.
