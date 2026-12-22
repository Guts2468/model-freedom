# Decisions and Assumptions

## Scope and shell

- The brief allows PySide6/PyQt6 when Tauri adds too much complexity. The container has Node/npm but no Rust toolchain and no WebKit2GTK/Qt WebEngine system libraries, so the desktop shell is a PySide6 launcher with an optional Qt WebEngine view and a browser fallback. This satisfies the brief's local desktop requirement without a fragile system-package build.
- The frontend is a Vite + React + TypeScript SPA served from `127.0.0.1` by the local backend and embedded by the desktop launcher when Qt WebEngine is installed.
- All runtime networking is loopback-only by default. Hugging Face search/download is an explicit opt-in panel that calls the public Hub API only after the user enables it.

## Inference and formats

- `llama-cpp-python` is an optional runtime dependency. The app reports its availability honestly; if absent, discovery, configuration, profiles, chat persistence, and file tools still work, but generation returns an explicit error instead of simulated output.
- GGUF metadata is read directly from the binary header. Safetensors metadata is read from its JSON header. PyTorch `.bin` files are indexed by file metadata only because pickle-based inspection is unsafe and heavy.
- Native llama.cpp LoRA adapters are supported through `create_lora_adapter` when the installed library exposes it. Multiple adapters and alpha scaling are stored in profiles and reported by the runtime status endpoint.
- Transformers and ExLlamaV2 execution are not bundled because they require heavyweight model/GPU stacks. Their model files are discovered and indexed.

## Data and safety

- SQLite stores settings, scan roots, model index, profiles, chats, and file checksums under the build's `data/` directory.
- File tools are disabled by default and confined to configured roots. Writes require explicit enablement. This provides Hermes-like file access without silently exposing the whole host.
- No system prompt is injected. The user's prompt text is saved and passed through verbatim.
- No telemetry, analytics, crash reporting, or remote configuration is included.
- No git repository is initialized and no commits are made: the root AGENTS.md requires approval for commits, while the build task does not request them.

## Verification boundaries

- Synthetic GGUF/Safetensors fixtures prove metadata parsing and discovery.
- Mocked llama.cpp tests prove the loader/LoRA/chat call path without fabricating model output.
- Real streaming generation requires a user-provided GGUF model and, optionally, a GGUF LoRA adapter. If none are available in the container, VERIFICATION.md will state that explicitly rather than claim the done-criteria artifact combination was tested.


## Dual-backend serving
- llama-server is the primary backend because it supports `--lora-init-without-apply` and per-request LoRA scales without mutating global adapter state.
- In-process llama-cpp-python stays as legacy single-adapter mode.
- vLLM is optional, opt-in, and not the default. On 16 GB VRAM it needs a quantized base.
- Serving is built around a local heretic or abliterated base. The app does not add refusal middleware, content filters, or forced system prompts.
- Refusal measurement stays, deliberately: `backend/app/evals/refusal_harness.py` sends 100 benign prompts (science, chemistry, law, security fundamentals, trading, plain over-refused asks) and the gate is fewer than 15 refusals. The owner wants a model that answers benign and dual-use technical questions, so the harness exists to catch over-refusal — it is not a refusal feature. A task file proposing its deletion (`CURSOR_TASK-remove-refusal-harness.md`) was rejected and removed; do not reintroduce that removal.
- PEFT → GGUF conversion always passes a local `--base` directory so Hugging Face is not contacted while opt-in is off.
