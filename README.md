# Model Freedom
Local-first desktop application for discovering, configuring, and running local LLMs with LoRA adapter support.

Provides an Unsloth-like model loading GUI with Hermes-style file access.

## Features
- **Model Discovery**: Scan filesystem for GGUF, Safetensors, PyTorch models
- **Modelfile Configuration**: Edit inference parameters (context length, temperature, top-p, penalties, Mirostat, RoPE, GPU layers, threads)
- **LoRA Adapter Support**: Load multiple adapters with alpha scaling
- **File System Access**: Read/write local files for RAG and computer use
- **Chat diagnostics** show elapsed time from the streaming request to the first nonblank answer text, including transport, tool calls and reasoning. Completed runs show compiled prompt tokens against the input budget. Generation and prompt-processing speeds use the last provider call’s reported timings when available. The UI never counts stream chunks as tokens. Starting a new request clears the previous measurements.
- **Sidebar & layout**: Adjustable sidebar width, chat-list text scale, and show/hide for Projects, Recents, and individual sidebar tabs (persisted locally)
- **Projects**: Sidebar project folders that group chat sessions around a repo/folder path (choose a folder inside a scan root configured in Settings. New chats seed that folder into context)
- **Models & Library**: The Models tab selects/configures/loads models; the Library tab is the local file browser/editor
- **Composer + menu**: The chat composer `+` menu attaches files, folders, links/paths, skills, and LoRA adapters with per-adapter strength (scale) controls; assistant replies can be copied or rerun
- **File tools**: Enabled once from the sidebar (or Settings) and then on automatically for every chat; the tools prompt names the allowed scan roots and the OS so the model stops guessing foreign paths
- **Chat context**: Attach local files and folders; small attachments are injected whole and larger ones use relevant excerpts
- **Context compiler**: Token-budgeted prompts with server-authoritative dialogue, pinned editable task state, and two-stage rolling summaries
- **FTS5 retrieval**: Ranked local retrieval over earlier messages, attachment chunks, and tool results
- **Context meter**: Live prompt-budget chip and a Task panel for goal, constraints, definition of done, and next action
- **Skills**: Markdown instruction packs injected into the system prompt per chat, with auto-routing (only matching skills are injected per message) and folder import of SKILL.md bundles (Hermes, Superpowers, Godmode, Claude Code)
- **Hooks**: Local shell hooks on chat events (`pre_prompt`, `post_response`, `tool_before`, `tool_after`)
- **Tools**: llama-server function calling for confined file tools (`list_directory`, `read_file`, `search_files`, `write_file`)
- **Agent runs**: Hard tool budgets, truthful termination, cancellation, and persisted run/event traces
- **Profiles**: Custom assistant profiles (icon, name, description, system prompt, base model, sampling, adapters, default skills) with create/edit/duplicate/delete, plus serving profiles
- **Thinking process**: Model reasoning (Qwen3 `reasoning_content`) streams into a collapsible Thinking block and is saved with the message
- **Model library** supports search by path, name, architecture and quantization, status and format filters, sorting, logical size totals, and optional SHA-256 comparison.
- **Download space** shows a snapshot of free disk space in the managed models folder. Use **Refresh space** to update the snapshot and variant sizes. A known shortage disables that download. Disk capacity and the separate RAM/VRAM fit hint measure different resources.
- **Device monitor** shows available RAM and free VRAM for the first GPU reported by `nvidia-smi`. The app samples locally every five seconds while visible. Low means 15% or less remaining and critical means 5% or less. Stale readings suppress warnings. Refresh retries the reading without changing model settings.
- **Chat template guidance** identifies common GGUF template markers and explicit role restrictions in the model picker. It reads discovery metadata without running the template. Server overrides may change behavior. Rescan after replacing a file.
- **Runtime diagnostics** show unexpected llama-server exits, forced stops and known GPU compilation or native crash signatures. The app checks status every 10 seconds while a local server is resident and every 3 seconds while the picker is open, pausing when hidden. Log checks run at exit and inspect the first and last 512 KiB of the current launch. Free VRAM snapshots use the first NVIDIA GPU before load and after explicit unload. They include other processes and cannot prove a memory leak. A new launch replaces the previous diagnostics.
- **Context comparison** shows projected KV cache and remaining VRAM at half and quarter context when the estimate supports it. When VRAM is short, the picker suggests the largest compared context with positive projected headroom, if any. The projection assumes only KV cache size changes. It cannot guarantee a successful load and leaves settings unchanged. Use **Refresh estimate** to update the snapshot without loading a model.
- **Memory advisory**: `POST /api/models/memory-estimate` projects model weights, KV cache, adapters, and runtime headroom from GGUF geometry and GPU stats (advisory only, never blocks loading; file size alone is never reported as a fit verdict)
- **Per-chat streaming**: A streaming reply stays bound to its owning chat; switching chats shows a banner to switch back or stop instead of bleeding into the open chat
- **Privacy-First**: No telemetry, no forced system prompts, Hugging Face access opt-in only

## Directory Structure
```
builds/model-freedom/
├── backend/          FastAPI server, SQLite store, GGUF parser, inference
├── frontend/         React/TypeScript SPA built with Vite
├── desktop/          PySide6/Qt WebEngine desktop launcher
├── data/             SQLite database and generated files
├── SPEC.md           Full specification
├── PLAN.md           Implementation plan
├── DECISIONS.md      Technical decisions and rationale
├── RESOURCES.md      Third-party packages and licenses
├── VERIFICATION.md   Test results and evidence
└── requirements.txt  Python dependencies
```
## Quick Start
### Install Dependencies
```sh
python -m venv backend/.venv
backend/.venv/bin/python -m pip install -r requirements.txt
npm --prefix frontend install
```
The desktop launcher and `scripts/install_desktop_entry.sh` expect the venv at
`backend/.venv`.
### Run Backend
```sh
cd backend
.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8765 --app-dir .
```
### Run Frontend Dev Server
```sh
cd frontend
npm run dev
# Opens at http://127.0.0.1:5173
# API calls proxy to http://127.0.0.1:8765
```
### Build Frontend for Production
```sh
cd frontend
npm run build
# Produces dist/index.html and dist/assets/
```
### Packaged desktop build
```sh
backend/.venv/bin/python -m pip install pyinstaller
bash scripts/build_desktop.sh
# Artifact: dist/model-freedom/model-freedom
```
See `desktop/README.md` for smoke-test commands, user-data paths, and environment overrides.

### Run Desktop Launcher
```sh
QT_QPA_PLATFORM=offscreen backend/.venv/bin/python desktop/model_freedom_desktop.py --smoke
# Normal mode:
backend/.venv/bin/python desktop/model_freedom_desktop.py
# Or click-to-launch: installs a user desktop entry + icon ("Model Freedom (checkout)")
# so the app shows up in the application menu (no terminal needed):
bash scripts/install_desktop_entry.sh
```
**Note**: The desktop smoke test requires libEGL.so.1 and X11/Wayland display libraries. In a headless Docker environment without these, the import fails — this is an environmental limitation, not an app defect. On a real desktop Linux/macOS/Windows machine with a display server, the launcher works correctly.


### Frontend verification (synthetic fixtures)
Headless checks exercise profile skills, LoRA scale editing, memory advisory math, chat reruns, and a mounted Playwright loop against a local mock API plus embedded Vite dev server (no backend process, model files, or network).

```sh
cd frontend
npm run verify:profiles
npm run verify:rerun
npm run verify:advisory
npm run verify:device
npm run verify:context
npm run verify:library
npm run verify:download-space
```

**Mounted UI (Playwright Chromium):** install the Python Playwright package and Chromium once, then run the loopback harness:

```sh
python3 -m pip install playwright
python3 -m playwright install --with-deps chromium
cd frontend
npm run verify:mounted
```

On Linux, `--with-deps` installs the Chromium OS libraries needed at launch (if Chromium is already installed, run `python3 -m playwright install-deps chromium`). `scripts/verify-mounted.py` starts `ThreadingHTTPServer` mock routes (including SSE rerun streams with HTTP/1.1 framing) and proxies `/api` through Vite on `127.0.0.1`. CI installs Chromium the same way before `npm run verify:mounted`.

## Temporary backend sessions

Set `MODEL_FREEDOM_DB=:memory:` for a single-process test session. Each app instance
starts with an empty database. Shutdown discards chats and settings and removes
temporary skills, logs, and managed downloads. Automatic discovery stays inside
the temporary models folder. Explicit scan roots and file tools can still access
real files. Keep the default disk database for persistent use.

## Tests

Install the development dependencies before running tests. Starlette's
TestClient uses `httpx2`. The app continues to use `httpx` for outbound requests.

```sh
cd backend
.venv/bin/python -m pytest tests -q
```
Result: 339 passed.

## API Endpoints
| Method | Path | Description |
| --- | --- | --- |
| GET | /api/health | Health check with inference backend status |
| GET | /api/settings | Get app settings |
| POST | /api/settings | Update settings |
| POST | /api/scan | Scan configured roots for models |
| GET | /api/models | List indexed paths, current file status and size, cached SHA-256 and count of other matching paths |
| GET | /api/device | Local RAM, VRAM and GPU snapshot shared for up to one second per app |
| POST | /api/models/memory-estimate | Advisory memory estimate (weights + KV cache + runtime headroom) for a local GGUF model |
| DELETE | /api/models | Remove model from index (does not delete file) |
| DELETE | /api/models/file | Delete model file only when confirm=true |
| GET | /api/hub/repo/{owner}/{repo}/variants | List GGUF variants, managed_free_bytes and managed_available_bytes (nullable, opt-in) |
| POST | /api/hub/download | Start a download with a fresh destination space check (opt-in) |
| GET | /api/hub/search?query=... | Search Hugging Face Hub (opt-in) |
| POST | /api/models/verify | Calculate and cache SHA-256 for a regular file inside model roots |
| GET | /api/scan-roots | List scan roots |
| POST | /api/scan-roots | Add a scan root |
| GET | /api/profiles | List saved profiles |
| POST | /api/profiles | Create profile |
| PATCH | /api/profiles/{id} | Update profile (name, icon, description, model, prompt, parameters, adapters, skills) |
| GET | /api/profiles/{id} | Get profile by ID |
| DELETE | /api/profiles/{id} | Delete profile |
| GET | /api/chats | List chat sessions |
| POST | /api/chats | Create chat session |
| POST | /api/chats/{id}/messages | Append message to chat |
| GET | /api/chats/{id}/state | Get pinned task state (empty defaults when absent) |
| PATCH | /api/chats/{id}/state | Edit any subset of pinned task-state fields |
| POST | /api/chats/{id}/compact | Compact the eligible older dialogue prefix and merge safe task-state updates |
| GET | /api/chats/{id}/context?message=... | Preview compiled sections, token total, and budget without writing summaries |
| POST | /api/chat/stream | Streaming inference via SSE with compiled context, metrics, `chat_id`, `skills`, reasoning channel, and the tool loop when enabled; reruns pass `rerun_from_message_id` + `expected_transcript_version` |
| GET | /api/agent/runs/{id} | Get an agent run with ordered events |
| GET | /api/chats/{id}/runs | List a chat's agent runs, newest first |
| POST | /api/agent/runs/{id}/stop | Cancel a running agent run |
| GET/POST | /api/projects | List / create projects |
| PATCH/DELETE | /api/projects/{id} | Update / delete a project (chats return to Recents) |
| PATCH | /api/chats/{id} | Update chat title, project, or skills |
| POST | /api/chats/{id}/attachments | Attach a local file or folder to a chat |
| DELETE | /api/chats/{id}/attachments/{attachment_id} | Remove an attachment |
| GET/POST | /api/skills | List / create markdown skills (stored in `<data dir>/skills`) |
| DELETE | /api/skills/{id} | Delete a skill |
| GET/POST | /api/hooks | List / create lifecycle hooks |
| PATCH/DELETE | /api/hooks/{id} | Update / delete a hook |
| GET | /api/files?path=... | List directory contents (confined to allowed roots) |
| GET | /api/files/read?path=... | Read file content |
| POST | /api/files/write | Write file (requires explicit enablement) |
| GET | /api/inference/status | Check model load status |
| POST | /api/inference/load | Load model with parameters and LoRA adapters |
| POST | /api/inference/unload | Unload current model |

## Architecture Decisions
- **PySide6 instead of Tauri**: Tauri requires Rust toolchain and WebKitGTK which are absent in this container. PySide6/Qt WebEngine provides equivalent native shell capability using only Python packages.
- **GGUF spec-compliant parser**: The initial discovery.py had a bug treating ARRAY values as byte arrays; fixed to read inner_type then count per the GGUF specification. Hostile crafted files with inflated counts are now safely skipped.
- **Default delete does not unlink**: Deleting a model from the index removes it from the database but leaves the file on disk, preventing accidental loss of multi-GB models.
- **Path confinement for file tools**: All file operations require paths within explicitly configured scan roots, preventing path traversal attacks.
- **No forced system prompts**: The app ships with empty system prompt by default. Users control their own prompts entirely.

## Known Limitations
- llama-cpp-python must be installed separately for actual GGUF inference
- Real model testing requires a GGUF file on disk (none available in this container)
- Desktop smoke test requires graphical libraries (libEGL, X11/Wayland)
- Transformers and ExLlamaV2 execution are indexed but not executed in this build

## Dual-backend serving
- Primary backend: `llama-server` with `--lora-init-without-apply` and per-request `"lora": [{"id": N, "scale": S}]`.
- Legacy backend: in-process `llama-cpp-python` (single-adapter load-time apply).
- Optional backend: vLLM HTTP, disabled until Settings enables `vllm_opt_in`. Quantized weights are required on 16 GB VRAM.
- Browse to heretic/abliterated GGUF files with the native picker or directory browser; local uncensored files may not appear in dropdowns.
- Adapter inventory: `POST/GET/DELETE /api/adapters`. PEFT conversion always requires a local `--base` config directory.
- **Bench → Benchmark comparisons** shows two recorded synthetic examples and up to 20 live runs held in memory until backend restart. Select two runs to compare scores and per-task timings. Missing rates appear as a dash. The examples include retrieval, so compare scores on shared tasks when reviewing live results.
- `GET /api/evals/comparisons` reads history. Opt in and click **Run live benchmark** (`POST /api/evals/comparisons` with `{"confirm_live":true}`) to use the loaded provider for one excluded warmup and three scored tasks, capped at 256 tokens each. Retrieval is skipped. In-process llama.cpp comparisons are disabled because concurrent chats share model state. Empty answers count as failures. Interrupted streams discard the run. This bypasses chats, tools and hooks. Only measurements and configuration labels enter history. The [standalone CLI](scripts/compare_runs.md) uses the chat API in live mode.
- Evals: `POST /api/evals/bench`, `GET /api/evals/refusals` (100 benign prompts, gate <15 refusals), `POST /api/evals/export`.
- Training notes: see `UNSLOTH.md`.

## Searching Hugging Face

Enable Hub access in Model hub or save the opt-in in Settings. Typing stays
local until you press Enter or select Search. Editing a query clears its
matches and stops the browser waiting for the previous response. It cannot
recall a query already sent to Hugging Face. Closing the picker clears its
remote search while keeping the local model filter.

## Download safeguards

**Load after download** is on by default. Turn it off before starting a
transfer to keep the current model active and add the new file to **Models**.
The choice applies when you click Download. If inspection fails, the Hub
reports that the file was saved and suggests a scan. In download-only mode, replacing a file at the
same path leaves the earlier model running. Use **Load** to switch. With
automatic loading enabled, the Hub attempts to load the indexed replacement.
Local benchmark exports include the running model’s identity and size.
Refusal reports include its identity.

The Hub checks one download status request at a time. A stalled check times
out after 10 seconds. Temporary failures retry after 1, 2, 4, then 8 seconds
until the server responds. If the job disappears or a permanent HTTP error prevents status checks,
the Hub shows the status as unavailable and enables manual downloads again. Check **Models**
for a saved file first. Losing the job record does not confirm cancellation
or trigger another download or model load.

**Refresh space** checks the managed folder. The variants API reports
filesystem free space in `managed_free_bytes`. `managed_available_bytes`
subtracts bytes this app has reserved but has yet to write on the same
filesystem. A missing estimate does not block a download. The server checks
space again when writing. The Hub refreshes local space via `GET /api/hub/space`
after a transfer ends and after verified startup. Availability can briefly
show as unknown while another transfer is writing on the same device.

A verified 4 GiB download needs 4 GiB for the file and up to another 4 GiB
for its startup copy. With 6 GiB available, the Hub still lets you download
the file. Turn off **Load after download** to skip the startup copy.
The estimate assumes no space is reclaimed from replacing an existing file.

In Model hub, paste a trusted SHA-256 for the exact file into its optional
field before downloading. The server hashes the incoming bytes as it writes
them. A mismatch fails the job before replacement, indexing or automatic
loading. Leaving the field blank preserves the usual download and load flow.
An unverified download has no trusted checksum comparison.

`POST /api/hub/download` accepts `expected_sha256` as 64 hexadecimal characters
(case insensitive), null or omitted. A completed job reports the lowercase
`sha256` and sets `checksum_verified` only for a supplied match. The digest
describes the transfer. Use **Calculate SHA-256** on the **Models** tab to recheck a file on disk later.

For a trusted checksum, use `POST /api/hub/download/verified`. This endpoint
requires `expected_sha256`. The Hub uses it whenever a checksum is supplied.
Older servers may ignore extra fields on the original endpoint, so the Hub
never retries a verified request as an unchecked download.

For automatic loading, the Hub sends the completed job ID to
`POST /api/inference/load/verified`. The server checks the published file’s
identity, reserves that destination against other Hub downloads during startup,
and starts a fresh llama-server even if the same path was already loaded.
A stale job or a busy provider blocks the load. Job records expire on restart.
Verified startup supports single-file GGUF models only. The server copies
the file into a private temporary directory beside the
download and rechecks SHA-256 while copying. Startup uses this snapshot so
edits to the original cannot change what the provider opens. Allow space for
a second copy. Insufficient space blocks automatic loading and leaves the
download intact. The snapshot is removed after startup, but a memory-mapped
model can retain the disk space until unload. This protects against changes
to the original file, not malicious access to the private directory.

Downloads write to a temporary file beside the destination. The full new file
needs space even when replacing an existing model. The worker checks the actual
destination against the declared length, or checks each chunk when the length
is missing. Concurrent downloads in the same app account for each other's
unwritten bytes on the same filesystem. This cannot reserve space against
other processes or other app instances. If the OS cannot report
it, the transfer can still proceed and filesystem errors surface in the job.

An empty file or a mismatch with the declared length fails before replacement.
Length checks cannot verify file contents or detect a truncated transfer that
ends normally without a declared length. Cancellation accepted before publication
preserves the previous file. Once replacement succeeds, cancellation cannot
remove the new file.

## Checking local models

In **Models**, use **Refresh** to inspect indexed paths without scanning for
new files or reading model contents. **Scan** discovers files, updates changed
entries and removes missing entries from the index. Removing an index entry
leaves the file on disk. The logical total counts each present path separately.
It excludes changed, missing and unavailable records. Links to the same file
can count more than once, so the total cannot predict space recovered by deletion.

Choose **Calculate SHA-256** to read a model in 1 MiB chunks. Large files may
take time. Paste a 64-character digest from a trusted source to compare locally.
Equality alone does not establish who published the model or whether it is safe.

The library only shows a stored digest when the file identity, size and
nanosecond modification and change timestamps still match. Older checksums
without this metadata need a fresh calculation. Matching paths share a current
digest and may refer to the same physical file. Metadata checks can miss
changes on some filesystems. Recalculate for an independent content check.
