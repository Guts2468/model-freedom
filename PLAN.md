# Implementation Plan: Model Freedom

## Overview

Build the local-first app in vertical slices: persistence and discovery first, then model configuration/profiles, chat/inference/file tools, frontend UI, and finally the desktop shell and packaging. Each slice leaves a runnable backend or buildable frontend so failures are isolated early.

## Architecture Decisions

- SQLite is the single local store for discovered models, scan roots, profiles, chat sessions, messages, settings, and checksum records.
- GGUF metadata is parsed directly from the file header so discovery works without loading a model.
- Safetensors metadata is parsed from its JSON header; PyTorch `.bin` files are indexed by filename/size because their metadata requires pickle-based loading.
- `llama_cpp.Llama` is instantiated lazily only when the user loads a model; LoRA adapters are applied through `Llama.create_lora_adapter` with per-adapter scaling.
- FastAPI streams chat through Server-Sent Events; no external network call occurs unless Hugging Face opt-in is enabled.
- File tools enforce configured roots and a runtime enable flag to prevent accidental writes outside allowed directories.
- The React UI is embedded by a PySide6 WebEngine launcher when available, with a browser fallback for systems without Qt WebEngine.

## Task List

### Phase 1: Foundation

**Task 1: Project metadata, schema, and tests**
- Description: Create Python package files, Pydantic models, SQLite schema/store, and tests for schema round-trips.
- Acceptance criteria: Store initializes in a temp path; model/profile/chat/settings records persist; JSON fields round-trip.
- Verification: `python -m pytest backend/tests/test_store.py -q`
- Dependencies: None
- Files: `backend/app/models.py`, `backend/app/store.py`, `backend/tests/test_store.py`, requirements/config files
- Scope: M

**Task 2: Local model discovery and metadata parsing**
- Description: Recursively scan configured roots and parse GGUF/Safetensors metadata, classify formats, and upsert model records.
- Acceptance criteria: Synthetic GGUF header and Safetensors header fixtures parse; scan skips inaccessible paths; duplicate scans do not duplicate rows.
- Verification: `python -m pytest backend/tests/test_discovery.py -q`
- Dependencies: Task 1
- Files: `backend/app/discovery.py`, `backend/tests/test_discovery.py`
- Scope: M

**Task 3: Core API and health endpoint**
- Description: Wire FastAPI app with health, settings, roots, scan, and model endpoints.
- Acceptance criteria: TestClient health returns local mode and database status; scan endpoint indexes fixture directory; model list returns metadata.
- Verification: `python -m pytest backend/tests/test_api_core.py -q`
- Dependencies: Tasks 1-2
- Files: `backend/app/main.py`, `backend/app/routers/core.py`, `backend/tests/test_api_core.py`
- Scope: M

### Checkpoint: Foundation

- [ ] Backend unit and API tests pass
- [ ] Database initializes in a temp path
- [ ] Synthetic model fixtures are discovered with metadata

### Phase 2: Core Features

**Task 4: Profiles and parameter validation**
- Description: CRUD endpoints for model+LoRA+parameter profiles with full parameter schema including Mirostat, RoPE, penalties, GPU layers, batch, threads, and prompts.
- Acceptance criteria: Profile create/list/load/delete works; invalid values rejected; system prompt stored verbatim with no injected text.
- Verification: `python -m pytest backend/tests/test_profiles.py -q`
- Dependencies: Task 3
- Files: `backend/app/routers/profiles.py`, `backend/tests/test_profiles.py`
- Scope: S

**Task 5: File access tools and chat persistence**
- Description: List/read/write files inside configured roots and persist/export/import chat sessions with explicit file-access enable control.
- Acceptance criteria: Paths outside roots rejected; writes require enabled flag; chat export/import round-trip preserves messages.
- Verification: `python -m pytest backend/tests/test_files_chat.py -q`
- Dependencies: Task 3
- Files: `backend/app/file_tools.py`, `backend/app/routers/files_chat.py`, `backend/tests/test_files_chat.py`
- Scope: M

**Task 6: Inference lifecycle and streaming**
- Description: Lazy GGUF loader with LoRA adapters, device status, load/unload endpoints, and SSE streaming chat that uses the real local model when present.
- Acceptance criteria: Device status reports llama-cpp availability; load requires existing GGUF; LoRA alpha values retained; no model yields explicit 409 instead of fake output; stream endpoint emits tokens from a loaded model.
- Verification: `python -m pytest backend/tests/test_inference.py -q` with mocked Llama plus optional real-model smoke
- Dependencies: Tasks 1-5
- Files: `backend/app/inference.py`, `backend/app/routers/inference.py`, `backend/tests/test_inference.py`
- Scope: M

### Checkpoint: Core Features

- [ ] All backend tests pass
- [ ] Real API endpoints exercised with curl
- [ ] No forced prompt injection found in source

### Phase 3: Frontend and Desktop

**Task 7: React app shell and API client**
- Description: Vite/React/TypeScript project with typed API client, health indicator, and responsive app layout.
- Acceptance criteria: TypeScript build passes; UI shows backend status and discovery roots.
- Verification: `npm --prefix frontend run build`
- Dependencies: Task 3
- Files: `frontend/package.json`, `frontend/src/*`, config files
- Scope: M

**Task 8: Model loader, configuration, profiles, chat, and file UI**
- Description: Complete UI for model discovery, metadata display, parameter editor, LoRA list, profiles, streaming chat, system prompt editor, file browser, export/import, and optional HF search/download panel.
- Acceptance criteria: Build passes; all required controls present; frontend calls real backend endpoints only.
- Verification: `npm --prefix frontend run build` and browser smoke if available
- Dependencies: Task 7, Tasks 4-6
- Files: `frontend/src/components/*`, `frontend/src/api.ts`, `frontend/src/styles.css`
- Scope: L; split into multiple patches during implementation

**Task 9: Desktop launcher and packaging**
- Description: PySide6 launcher that starts backend, serves built frontend, supports offscreen smoke, and falls back to browser when WebEngine is missing.
- Acceptance criteria: Smoke mode exits 0 and prints real status; launcher does not phone home; docs explain Linux/macOS/Windows setup.
- Verification: `QT_QPA_PLATFORM=offscreen python desktop/model_freedom_desktop.py --smoke`
- Dependencies: Tasks 3 and 7
- Files: `desktop/model_freedom_desktop.py`, `README.md`
- Scope: M

### Checkpoint: Complete

- [ ] Backend tests pass
- [ ] Frontend build passes
- [ ] Desktop smoke passes
- [ ] Real curl calls recorded in VERIFICATION.md
- [ ] Optional GGUF/LoRA runtime test recorded honestly

## Risks and Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| llama-cpp-python compilation unavailable | High | Treat inference as optional runtime dependency; API reports unavailable and all non-inference features still work. |
| No GGUF/LoRA artifacts present | High | Generate minimal synthetic GGUF header for discovery tests; document that real generation requires user-provided model files. |
| PySide6 native libraries missing | Medium | Use browser fallback launcher and offscreen smoke with WebEngine optional. |
| Malicious paths in scan/file endpoints | High | Resolve and confine paths to configured roots; reject traversal and symlink escapes. |
| Hugging Face network misuse | Medium | Opt-in toggle, explicit endpoints, no automatic downloads. |

## Open Questions

- None blocking. Product-level ambiguity is resolved by the brief and recorded decisions.
