# Parallel review fixes

## Agent A — Live transport and measurement

In the repository root preserve the dirty tree. Own scripts/compare_runs.py outside the scoring helpers (_strip_fences through score_task inclusive), a new backend/tests/test_compare_transport.py and scripts/compare_runs.md. Do not reformat unrelated lines. No live model, commits or pushes.

Reproduce split UTF-8 failure in parse_sse_chunks. Parse SSE incrementally, preserving CRLF across chunks and partial multibyte characters. Replace response.read(256) and repeated reassembly with prompt line/event processing. Measure time to first nonblank answer token on a complete event, excluding reasoning. Use mocked timing and a simulated short first event followed by delayed output to test this. Validate live completion against backend/app/routers/inference.py. Never score partial, cancelled, failed or malformed streams as successful even with correct text. Preserve server error details. Disable environment proxies for loopback requests in both openers and retain redirect refusal. Document that live requests create run records and can trigger configured hooks even with use_tools false. Keep offline default. Test with local fixtures only. Run cd backend && .venv/bin/python -m pytest tests -q. Return diff, test results and limitations.

Agent B — Exact scoring

In the repository root preserve the dirty tree. Own ONLY the scoring section of scripts/compare_runs.py from _strip_fences through score_task inclusive and backend/tests/test_compare_runs.py. Another agent edits other sections, so patch only these lines and avoid whole-file formatting. No live model, commits or pushes.

Fix exact_json scoring for the fixture requesting only JSON. Reject surrounding prose, Markdown fences, duplicate keys, NaN/Infinity, extra keys and boolean/number substitutions including nested values. Allow JSON whitespace and object key reordering. Reproduce false positives first. Check recorded fixtures and existing assertions for conflicts and report any. Preserve other task kinds. Add regression tests and verify python scripts/compare_runs.py --json still reports baseline 4/4 and candidate 3/4 with warmup excluded. Run cd backend && .venv/bin/python -m pytest tests -q. Return diff, test results and limitations.
