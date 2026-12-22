# Spec: Model Freedom

## Objective

Build a local-first desktop application for discovering, configuring, and running local LLMs with LoRA adapter support. The user is a local model operator who wants an Unsloth-like model loader plus Hermes-like file access, without telemetry or mandatory prompts. Success means the app can scan local model directories, display useful metadata, edit inference parameters, attach LoRA adapters, save profiles, run streaming chat with a real local GGUF backend when available, and read/write local files from the chat workspace under explicit user control.

## Tech Stack

- Backend: Python 3.11+ FastAPI, SQLite, stdlib GGUF/Safetensors metadata readers.
- Inference: llama-server is the primary GGUF backend with per-request multi-adapter blends. llama-cpp-python remains a legacy in-process path. vLLM HTTP is optional and opt-in. Transformers/Safetensors and ExLlamaV2 are detected/indexed but not executed in this build.
- Frontend: Vite + React + TypeScript SPA.
- Desktop shell: PySide6/Qt WebEngine launcher embedding the local frontend and managing the backend process. This is the brief's allowed fallback when Tauri needs a Rust/WebKit toolchain that is absent here.
- Optional integration: Hugging Face Hub HTTP API, disabled unless the operator opts in.

## Commands

```bash
# Backend
python -m uvicorn app.main:app --host 127.0.0.1 --port 8765 --app-dir backend

# Backend tests
python -m pytest backend/tests -q

# Frontend install / dev / build
npm --prefix frontend install
npm --prefix frontend run dev
npm --prefix frontend run build

# Desktop
QT_QPA_PLATFORM=offscreen python desktop/model_freedom_desktop.py --smoke
python desktop/model_freedom_desktop.py

```

## Project Structure

```text
builds/model-freedom/
  backend/       FastAPI service, SQLite store, discovery, inference, file tools
  frontend/      React/TypeScript UI built by Vite
  desktop/       PySide6 launcher and fallback browser launcher
  data/          Local SQLite database and user files created at runtime
  SPEC.md        This specification
  PLAN.md        Ordered implementation plan
  DECISIONS.md   Assumptions and rationale
  RESOURCES.md   External packages and licenses
  VERIFICATION.md Actual command output proving the build works
  README.md      Operating instructions
```

## Code Style

- Python: PEP 8, type hints on public functions, Pydantic models at API boundaries, sync I/O inside small service functions, no broad `except Exception` outside process boundaries.
- TypeScript: strict mode, functional React components, typed API responses, no implicit `any`.
- Naming: snake_case in Python, camelCase in TypeScript, kebab-case for CSS classes.
- Example Python API shape:

```python
@router.get("/api/models", response_model=list[ModelRecord])
def list_models() -> list[ModelRecord]:
    return store.list_models()
```

## Testing Strategy

- `pytest` unit tests for GGUF metadata parsing, discovery classification, profile round-trip, chat export/import, and file tool path handling.
- `httpx` integration tests with FastAPI `TestClient` for health, scan, models, profiles, files, and chat-device status endpoints.
- Frontend production build must pass `tsc --noEmit` and `vite build`.
- Manual smoke checks must call the running backend with curl and launch the desktop shell in offscreen mode.
- Real inference verification requires a GGUF model; if no model is present, the app must expose a clear device status and model path requirement rather than pretending generation succeeded.

## Boundaries

- Always: keep all networking local by default, require opt-in for Hugging Face access, validate user-provided paths, preserve user system prompts verbatim, and record actual verification output.
- Ask first: committing/pushing git, changing Agent Zero framework files, or enabling any non-local remote endpoint.
- Never: phone home with telemetry, write secrets to the database, or claim a model ran when only metadata was read.

## Success Criteria

1. Backend starts and `/api/health` reports local mode, database readiness, and inference backend status.
2. Scanning configured roots finds GGUF, Safetensors, and PyTorch files and records size, mtime, format, quantization/architecture when parseable, and context length when present.
3. Frontend lists discovered models and opens a configuration editor for context, sampling, penalties, Mirostat, RoPE, GPU layers, batch, threads, prompt template, system prompt, and LoRA adapters with alpha scaling.
4. Profiles can be created, listed, loaded by id, and deleted through the API and UI.
5. Chat sessions can be created, streamed from the active local model, exported, imported, and deleted.
6. File browser and chat file tools can list, read, and write files within configured local roots, with explicit enable/disable control.
7. A real GGUF plus LoRA combination can be loaded through llama-cpp-python when the runtime and artifacts are available; the API reports loaded adapters and alpha values.
8. No telemetry is sent.

## Open Questions

- Tauri 2 is not buildable in this container without Rust and WebKit packages; the brief's PySide fallback is used and documented in DECISIONS.md.
- Transformers and ExLlamaV2 execution are outside this build because they require heavyweight GPU/CUDA stacks; their files are discovered and indexed.
- The exact GGUF and LoRA artifacts used for runtime verification depend on locally available files or user-provided paths; unavailable artifacts will be reported honestly in VERIFICATION.md.


## Dual-backend and adapter inventory
- Serving backends: `llama_server`, `vllm_http`, `llama_cpp_inprocess`.
- Adapter records include id, name, path, role (`writer`/`reviewer`/`critic`/`general`), base_model, format, rank, scale, hash, created_at.
- Chat requests may include `adapters: [{id, scale}]` for hot-swap blends.
- Base model for serving is a local heretic or abliterated GGUF, path typed directly.
- Refusal harness acceptance: fewer than 15 refusals / 100, measured by `GET /api/evals/refusals` over the 100 benign prompts in `backend/app/evals/refusal_harness.py`. No content filters or forced system prompts.
- The no-refusal stance is deliberate and enforced at both ends: the serving base is heretic/abliterated, and adapter training data is refusal-filtered with `scripts/audit_refusals.py` in the dataset tree. Templated "I won't help with that" answers must never reach an SFT file.
