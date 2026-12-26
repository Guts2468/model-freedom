# Parallel advisory settings handoffs

Shared contract: existing GET and POST /api/settings. Add nullable memory_estimate_cache_type_k and memory_estimate_cache_type_v (initial UI choices f16, bf16, f32, q8_0, q4_0), memory_estimate_runtime_overhead_bytes and memory_estimate_reserve_bytes (nonnegative integer bytes up to Number.MAX_SAFE_INTEGER). Missing POST fields preserve values, explicit null clears, GET returns all four keys. No defaults. Advisory assumptions only, never change model launch settings. Preserve dirty work. No live models, commits or pushes.

## Agent A — Backend

Own backend only. Implement the shared contract in the existing settings routes and store. Validate the entire request before writes, reject booleans, fractions and invalid cache formats. Test unset, explicit zero, partial update, invalid update, persistence, clearing and unrelated settings preservation. Exercise public settings POST then memory-estimate with a synthetic discovered GGUF and mocked VRAM, including resident-model unknown headroom. Check existing /api/settings clients for compatibility. Run cd backend && .venv/bin/python -m pytest tests -q. Report evidence and limitations.

## Agent B — Frontend

Own frontend only. Wire the shared contract into Settings, API types and client. Offer unset cache choices and optional MiB fields with exact byte conversion, distinguish blank from zero, preserve untouched byte precision. Explain how assumptions differ from actual launch flags and why a resident model prevents a headroom verdict. Support save, clear, invalid inputs, and failed saves. Refresh advisory after settings changes and model load/unload even if path and config stay unchanged. Prevent stale numeric verdicts while refreshing. Ensure advisory targets the same path as Load. Test mocked public settings and estimate responses together, including changing a resident model to unloaded. Run npm run verify:advisory and npm run build in frontend. Return evidence and gaps.
