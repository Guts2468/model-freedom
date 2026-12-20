# Model Freedom — Verification Report

Date: 2026-12-19
Host copy: `/data/Projects_local/model-freedom`
Source of Agent Zero edits: `/a0/usr/projects/app-forge/builds/model-freedom`

This report replaces the original 2026-12-17 verification. Only commands actually re-run on the host are recorded.

## Backend tests

```text
$ cd /data/Projects_local/model-freedom/backend && .venv/bin/python -m pytest tests -q
............................                                             [100%]
28 passed, 1 warning in 0.29s
```

## Frontend build

```text
$ cd /data/Projects_local/model-freedom/frontend && npm run build
> tsc --noEmit && vite build
✓ 36 modules transformed.
dist/index.html                   0.77 kB │ gzip:  0.49 kB
dist/assets/index-DhG5TvqK.css   12.46 kB │ gzip:  2.66 kB
dist/assets/index-DWP4ohif.js   248.57 kB │ gzip: 75.67 kB
✓ built in 431ms
```

## Live API probes

Server: `uvicorn app.main:app --host 127.0.0.1 --port 8765` with a temporary SQLite DB.

| Probe | Result |
| --- | --- |
| `GET /api/health` | 200 |
| `GET /api/settings` | 200 `{"hf_opt_in":false,"file_tools_enabled":false}` |
| `POST /api/settings` | 200 |
| CORS preflight from `http://127.0.0.1:5173` | 200, `Access-Control-Allow-Origin: http://127.0.0.1:5173` |
| `POST /api/scan` of `/home/heatsource/.hermes/models` | 200, 6 GGUF files indexed |
| Hostile GGUF with array count `2**40` | scan 200, file not indexed |
| Index `DELETE /api/models` | 200, file remained on disk |
| `POST /api/inference/load` outside scan roots | 400 path outside configured roots |
| `POST /api/inference/load` of indexed GGUF | 409 llama-cpp-python is not installed |
| `POST /api/chat/stream` with no model | 409 No model is loaded |
| `DELETE /api/chats/99999` | 404 |
| `GET /api/hub/search?query=llama` with opt-in off | 403 |
| `GET /assets/../../etc/passwd` | 404 |

## Real GGUF parse

All 6 host GGUFs parsed. Examples:

- LFM2.5: architecture `lfm2`, context length `128000`
- Llama 3.3: architecture `llama`, context length `131072`
- Qwen3.5: architecture `qwen35`, context length `262144`

## Browser smoke

Opened `http://127.0.0.1:8765/`:

- Settings panel opened without crashing and listed scan roots
- Model list showed 7 indexed files with names, sizes, architecture, and context length
- Selecting LFM2 opened the parameter editor with an empty system prompt
- Load Model returned the honest error `llama-cpp-python is not installed in this runtime`
- Files tab listed the configured scan root

## Not verified

- Real token generation: `llama-cpp-python` is not installed on the host venv or system Python
- Desktop smoke: host Python has no PySide6
- Hugging Face download: opt-in left disabled

## Remaining limitations

- Displayed quantization currently comes from `general.quantization_version` (`2`), not the filename quant tag
- Chat export/import controls are not present in the rewritten chat panel
- No `docker-compose.yml`; compose is no longer claimed in SPEC/PLAN
