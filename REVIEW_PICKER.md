# Parallel model picker handoffs

Shared contract: POST /api/models/memory-estimate with JSON {"model_path":string,"n_ctx":integer,"n_gpu_layers":integer}. Response {"status":"unknown"|"insufficient_memory"|"advisory_within_reported_budget","reasons":string[],"components":{"estimated_total_bytes":integer|null,"kv_cache_bytes":integer|null},"free_vram_bytes":integer|null,"advisory_headroom_bytes":integer|null}. Extra response fields allowed. Single selected model, no adapters. Missing inputs remain unknown. No commits, pushes, live inference or real model scans. Preserve dirty work.

## Agent A — Read-only API

Own backend only. Implement shared contract using existing route patterns, discovered model records and authorized roots. Never read arbitrary user paths. Reuse estimate_from_gguf_metadata and current free VRAM source. Trace effective cache, offload, context, overhead and reserve settings. Never invent missing values. Return actionable reasons when unknown, including when runtime settings are unavailable. No changes to active configuration, model state or scan results. Keep large raw metadata out of responses. Test synthetic supported/unsupported cases, missing hardware, stale records, path rejection and exact contract. Run cd backend && .venv/bin/python -m pytest tests -q. Report which actual configurations can yield estimates.

## Agent B — Model picker

Own frontend only. Implement shared contract with existing API client and UI conventions. Show advisory breakdown for selected local GGUF when actual n_ctx and n_gpu_layers are known. Skip unsupported configurations including active adapters. Debounce, ignore stale responses, and handle missing endpoint, missing hardware and unknown estimates with clear reasons. Never represent file size alone as a fit verdict. Label advisory memory, free VRAM and projected headroom or shortage in binary units. Preserve explicit load controls and never load automatically. Verify with mocked states and npm run build in frontend. Report evidence and integration gaps.
