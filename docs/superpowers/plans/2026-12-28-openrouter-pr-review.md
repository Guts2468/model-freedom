# OpenRouter PR Review Bot Implementation Plan

> Historical implementation plan. Red-phase expectations apply only to the pre-implementation baseline. Set MAIN_WORKTREE to your primary checkout. For current verification use docs/openrouter-review.md.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a change-scoped, advisory GitHub PR review bot using `mistralai/mistral-5-flash` through OpenRouter, with trusted-base execution, sanitized immutable evidence, Actions-aware CI gating, strict diff-anchored findings, and one cached trusted review comment.

**Architecture:** A standard-library Python CLI separates pure evidence sanitization/diff indexing, structured review validation, deterministic verdicts, Actions run/job selection, and comment-cache publishing from fixed-host HTTP adapters. Fake transports and clocks keep tests offline. Two privileged workflows execute only trusted immutable base/default-branch code; a third unprivileged workflow runs tests without secrets.

**Tech Stack:** GitHub Actions, Python 3.12+, stdlib `urllib`/`unittest`, OpenRouter Chat Completions with strict JSON Schema, GitHub REST APIs, PyYAML.

**Spec:** `docs/superpowers/specs/2026-12-28-openrouter-pr-review-design.md`

**Isolated workspace:** `the bot worktree root` on `feat/openrouter-review-bot`, based on `origin/main` at `07e5f344c1c9cb840a0b3d9711c9b0ba40035d61`.

**Deployment status:** BLOCKED until `main` is protected and all R1 environment/key controls are verified. The API reported `main.protected=false` on 2026-12-28. Offline implementation must fail closed on that state.

## Global Constraints

- Review only issues introduced or worsened by the PR; never audit the whole repository or report unrelated legacy issues.
- Preserve the advisory architecture: never approve, merge, close, modify PR code, or claim merge safety is proven.
- Use exact model ID `mistralai/mistral-5-flash`; live strict-schema compatibility remains a deployment check.
- Implementation occurs only in the isolated bot worktree. Do not modify PR #9, its branch, or its files.
- Eligible PRs are same-repository PRs targeting currently protected `main`; forks and unprotected bases fail closed before inference.
- Privileged review jobs must never check out or execute PR content/artifacts. Unprivileged offline CI checks out PR code to run tests. Checkout trusted immutable SHAs with `persist-credentials: false`.
- Pin actions to `actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1` and `actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0`.
- Pass event data through `REVIEW_EVENT_JSON` using `toJSON(github.event)`; never shell-source or interpolate event data into run scripts.
- Privileged permissions are only `contents: read`, `actions: read`, `checks: read`, and `pull-requests: write`.
- `OPENROUTER_API_KEY` belongs only to the dedicated `openrouter-review` environment, restricted to `main` and protected by required reviewers if branch authors are untrusted. Use a dedicated budgeted OpenRouter key at deployment.
- Do not configure secrets or perform live paid inference during offline verification. Use fake transports and fake credentials only; never use a real secret as a canary.
- Construct diffs from approved file records; sanitize every input channel before prompt assembly and never log raw prompts/responses.
- Limit context to 400,000 characters, 12 integration files, and 20,000 characters per integration file. Any omission, redaction, cap, stale SHA, missing patch, failed fetch, unsupported mode, or truncation prevents a clean verdict.
- CI clearance requires matching Actions workflow IDs, pull_request event, PR number, current head, latest attempt, and expected jobs. Check names alone are insufficient.
- Every finding needs a validated `{path, side, line}` location tied to parsed diff hunks and immutable source excerpts.
- Edit only exact-marker comments owned by `github-actions[bot]`; revalidate head/base/attempt immediately before writing.
- Reuse validated code findings for CI-only refreshes; do not spend on a second model call.
- Do not commit or push unless explicitly authorized. Preserve all unrelated work, especially PR #9's pre-existing `.gitignore` modification.

## Eight-Recommendation Traceability

| Review item | Plan implementation | Required verification |
|---|---|---|
| **R1: privileged trigger/trust/key boundary** | Tasks 4–5: protected-main/same-repo preflight, immutable trusted checkout, pinned actions, JSON event env, dedicated environment and budgeted key documentation | `test_workflow_uses_immutable_trusted_sha_pinned_actions_and_json_env`, `test_checkout_persists_no_credentials`, `test_unprotected_or_fork_pr_fails_closed`; deployment checks main/environment/key controls |
| **R2: filter every prompt channel** | Tasks 1 and 3: approved-record diffs, allowlisting/redaction across metadata, renames, deletions, patches, excerpts and CI; captured-request canary tests; no raw logs | `test_canaries_never_reach_outbound_request`, `test_binary_and_credential_redaction_mark_incomplete`, `test_raw_prompts_and_responses_are_not_logged` |
| **R3: match real Actions runs/jobs** | Task 3: resolve workflow IDs by path; match event/PR/head/attempt/jobs; latest pending supersedes old success; strict conclusion mapping | `test_green_push_and_failed_pull_request_fixture`, `test_newer_pending_attempt_supersedes_old_success`, `test_missing_skipped_neutral_or_cancelled_jobs_never_clear`, `test_ci_selection_rejects_wrong_identity_fields`, `test_comment_and_ci_pagination_are_exhaustive` |
| **R4: complete paginated immutable evidence** | Tasks 1 and 3: paginate files/comments/runs/jobs/checks, count files, fetch base/head by SHA, deterministic caller/test/contract selection and explicit requested/fetched/omitted/truncated coverage records | `test_pagination_and_changed_file_count_are_enforced`, `test_comment_and_ci_pagination_are_exhaustive`, `test_coverage_report_records_requested_fetched_omitted_and_truncated`, `test_missing_patch_stale_sha_mode_and_truncation_are_incomplete`, `test_immutable_base_and_head_content_and_deterministic_context_selection` |
| **R5: strict locations and plain text** | Task 2: structured `{path, side, line}`, diff/source validation, duplicate/extra/oversize rejection, active-content blocking | `test_finding_locations_must_match_diff_and_source`, `test_duplicate_keys_extra_properties_and_oversized_output_fail_closed`, `test_active_content_and_forged_markers_are_blocked` |
| **R6: trusted idempotent comments** | Task 4: exact bot/marker ownership, code/CI/overall fingerprints, pre-write freshness checks, conflict retry, stale-green invalidation | `test_only_trusted_bot_exact_marker_is_editable`, `test_head_base_and_attempt_are_revalidated_before_write`, `test_fingerprint_skip_and_concurrent_create_retry`, `test_provider_failure_makes_stale_green_obsolete` |
| **R7: CI rerun refresh without duplicate spend** | Tasks 4–5: script-owned structured cache and trusted `workflow_run` refresh with fresh API verification and no artifacts | `test_ci_only_refresh_reuses_code_review_without_inference`, `test_workflow_run_refresh_is_freshly_verified`, `test_refresh_workflow_has_no_artifacts_and_uses_trusted_sha` |
| **R8: unprivileged CI and deployment proof** | Task 5: separate no-secret test workflow with explicit PyYAML; offline suite now, separately authorized disposable-PR deployment test later | `test_unprivileged_workflow_installs_pyyaml_and_has_no_secrets`; post-deployment second commit/rerun/forgery/fake credential/provider-outage/usage checklist |

---

### Task 1: Sanitized immutable evidence and deterministic change context

**Files:**
- Create: `.github/scripts/openrouter_review.py`
- Create: `.github/tests/test_openrouter_review.py`

**Interfaces:**
- Consumes: validated PR metadata, paginated approved file records, immutable content/tree providers.
- Produces: `EvidenceBundle(prompt_text: str, complete: bool, limitations: list[str], coverage_report: CoverageReport, evidence_fingerprint: str, diff_index: DiffIndex, source_index: SourceIndex)`.
- `CoverageReport` records `requested`, `fetched`, `omitted`, and `truncated` inputs for every evidence channel.
- Declares shared `CiEvidence(status: str, prompt_text: str, fingerprint: str, complete: bool)` for Task 3 to populate.
- `DiffIndex` maps approved old/new paths and parsed hunks; `SourceIndex` maps immutable side/path/line to source text.

- [ ] **Step 1: Write failing sanitization and completeness tests**

Add `test_binary_and_credential_redaction_mark_incomplete`, `test_pagination_and_changed_file_count_are_enforced`, `test_coverage_report_records_requested_fetched_omitted_and_truncated`, `test_missing_patch_stale_sha_mode_and_truncation_are_incomplete`, and `test_immutable_base_and_head_content_and_deterministic_context_selection`. Use fake canaries in PR title/body/labels/metadata, both rename paths, deleted paths, patches, base/head excerpts, integration excerpts, and CI text. Assert actual file count equals `changed_files`, missing patches/caps/stale SHAs/unsupported modes/truncation set `complete=False`, every channel has requested/fetched/omitted/truncated coverage records, deleted/renamed content comes from immutable base/head SHAs, and caller/test/contract selection follows the deterministic rules and caps.

- [ ] **Step 2: Run the new tests and verify they fail**

Run: `backend/.venv/bin/python -m unittest discover -s .github/tests -v`\
Expected: FAIL because the script does not exist.

- [ ] **Step 3: Implement sanitization, diff/source indexes, and evidence construction**

Implement `sanitize_text(...) -> SanitizedText`, approved-record diff construction, credential/binary/mode filtering, immutable content verification, deterministic integration selection, per-channel `CoverageReport` records, explicit `limitations`, and canonical `evidence_fingerprint`. Build `DiffIndex` and `SourceIndex` during parsing; do not accept a helper's excerpt as proof of coverage. Implement `build_evidence(...) -> EvidenceBundle` and `build_prompt(evidence: EvidenceBundle, ci_prompt_text: str) -> list[dict[str, str]]` with untrusted-data boundaries and change-only instructions.

- [ ] **Step 4: Run Task 1 tests**

Run: `backend/.venv/bin/python -m unittest discover -s .github/tests -v`\
Expected: Task 1 tests PASS; no network or real credentials are used.

### Task 2: Strict structured findings, deterministic verdicts, and plain-text rendering

**Files:**
- Modify: `.github/scripts/openrouter_review.py`
- Modify: `.github/tests/test_openrouter_review.py`

**Interfaces:**
- Consumes: Task 1 `DiffIndex`, `SourceIndex`, `EvidenceBundle`, and `CiEvidence`.
- Produces: `FindingLocation(path: str, side: Literal["LEFT", "RIGHT"], line: int)`, `Finding`, `Review`, `validate_review(payload: Any, diff_index: DiffIndex, source_index: SourceIndex) -> Review`, `determine_verdict(review: Review | None, ci: CiEvidence, evidence_complete: bool) -> Verdict`, and `render_comment(...) -> str`.

- [ ] **Step 1: Write failing validation and verdict tests**

Add `test_finding_locations_must_match_diff_and_source`, `test_duplicate_keys_extra_properties_and_oversized_output_fail_closed`, `test_active_content_and_forged_markers_are_blocked`, `test_failed_ci_forces_not_ready`, `test_pending_ci_forces_human_review`, `test_incomplete_context_forces_human_review`, and `test_clean_success_can_report_no_blockers`. Include fabricated paths/lines/source mismatches, duplicate JSON keys, extra properties, invalid severity, oversized bodies/strings, mentions, links, remote images, hidden markers, slash commands, and active Markdown in filenames.

- [ ] **Step 2: Run the new tests and verify they fail**

Run: `backend/.venv/bin/python -m unittest discover -s .github/tests -v`\
Expected: FAIL because strict validation and verdict functions are missing.

- [ ] **Step 3: Implement schema and local validation**

Define versioned `REVIEW_SCHEMA` with required fields and `additionalProperties: false`. Use a duplicate-key-rejecting JSON object hook and recursive local validation for types, enums, unknown/missing fields, finding count, string/body limits, and plain-text safety. Validate every location against Task 1 hunks and immutable source lines; require evidence tying the finding to the PR change. Any failure raises a sanitized validation error and cannot yield a clean verdict.

- [ ] **Step 4: Implement deterministic verdicts and rendering**

Implement `determine_verdict(...)`: failed/cancelled required CI or validated high/critical findings → `NOT READY`; pending/missing/skipped/neutral/inconsistent CI, incomplete evidence, invalid output/cache, provider staleness, or model uncertainty → `NEEDS HUMAN REVIEW`; only complete evidence, matching successful jobs, valid findings, and model `no_blockers` → `NO BLOCKERS FOUND`. Implement `render_comment(...)` with escaped plain text, script-owned metadata only, CI/evidence limitations, and the human-approval warning.

- [ ] **Step 5: Run Tasks 1–2 tests**

Run: `backend/.venv/bin/python -m unittest discover -s .github/tests -v`\
Expected: all Task 1–2 tests PASS.

### Task 3: Paginated GitHub/OpenRouter adapters and Actions-aware CI selection

**Files:**
- Modify: `.github/scripts/openrouter_review.py`
- Modify: `.github/tests/test_openrouter_review.py`

**Interfaces:**
- Consumes: Task 1 prompt/evidence and Task 2 schema.
- Produces: `GitHubClient`, `OpenRouterClient`, `ModelResponse`, `select_ci_evidence(...) -> CiEvidence`, and `wait_for_ci(...) -> CiEvidence`.
- `GitHubClient` exposes paginated files, comments, workflow runs, jobs, and check runs plus immutable content/tree/branch/workflow lookup.
- HTTP transport and clock/sleep are injectable; tests perform no network calls.

- [ ] **Step 1: Write failing adapter and captured-request tests**

Add `test_openrouter_request_uses_mistral_5_flash_and_strict_schema`, `test_openrouter_http_error_is_sanitized`, `test_canaries_never_reach_outbound_request`, `test_raw_prompts_and_responses_are_not_logged`, and `test_comment_and_ci_pagination_are_exhaustive`. Capture the actual serialized fake-transport request and assert every fake canary is absent, redaction/limitations are present, the exact model/endpoint/schema/timeout are used, errors contain no credentials, and stdout/stderr contain neither raw prompts nor raw responses. Use multi-page fake responses to prove comments, workflow runs, jobs, and check runs are followed to exhaustion and that an incomplete page or failed fetch marks the affected evidence incomplete.

- [ ] **Step 2: Run adapter tests and verify they fail**

Run: `backend/.venv/bin/python -m unittest discover -s .github/tests -v`\
Expected: FAIL because HTTP adapters are missing.

- [ ] **Step 3: Implement fixed-host paginated adapters**

Implement TLS `urllib` requests with injectable transport, explicit timeouts, bounded sanitized errors, no credential-forwarding redirects, API version headers, and generic pagination for files/comments/runs/jobs/checks. Implement immutable content/tree/branch/workflow methods and `OpenRouterClient.review(...)`. Validate all response shapes and never log raw payloads.

- [ ] **Step 4: Write failing Actions CI fixtures**

Add `test_green_push_and_failed_pull_request_fixture`, `test_newer_pending_attempt_supersedes_old_success`, `test_missing_skipped_neutral_or_cancelled_jobs_never_clear`, and `test_ci_selection_rejects_wrong_identity_fields`. Model the observed duplicate check-name problem: green push `backend`/`frontend`, failed pull_request `backend`/`frontend`, correct workflow IDs/paths, PR number, current head, and attempts. Add missing/duplicate/skipped/neutral/cancelled job cases and independent wrong workflow ID, event, PR association, run head SHA, head branch, and job attempt cases; every wrong-identity case must fail closed.

- [ ] **Step 5: Run CI fixtures and verify they fail**

Run: `backend/.venv/bin/python -m unittest discover -s .github/tests -v`\
Expected: FAIL because Actions selection is missing.

- [ ] **Step 6: Implement CI selection and waiting**

Resolve active workflow IDs by exact path; filter runs by resolved ID, pull_request event, PR number, run head SHA/branch; select latest `(run_number, run_attempt, created_at, id)` per workflow. Fetch latest-attempt jobs and require exact expected names/head/attempt. Produce sanitized `CiEvidence` and its fingerprint. Implement 20-minute/15-second polling; timeout is incomplete. Only completed/success jobs clear CI; map other conclusions exactly as the spec requires.

- [ ] **Step 7: Run Tasks 1–3 tests**

Run: `backend/.venv/bin/python -m unittest discover -s .github/tests -v`\
Expected: all tests PASS offline.

### Task 4: Trusted comment cache, freshness, and review orchestration

**Files:**
- Modify: `.github/scripts/openrouter_review.py`
- Modify: `.github/tests/test_openrouter_review.py`

**Interfaces:**
- Consumes: all prior evidence/review/CI/client interfaces.
- Produces: `CommentCache`, `load_trusted_cache(comments: list[dict], bot_login: str) -> CommentCache | None`, `code_fingerprint(...) -> str`, `ci_fingerprint(...) -> str`, `overall_fingerprint(...) -> str`, `plan_publish(...) -> PublishAction`, and `main(argv: list[str] | None = None) -> int`.
- `PublishAction` explicitly represents `skip`, `infer`, `refresh_ci`, `create`, `update`, and `mark_stale` decisions.

- [ ] **Step 1: Write failing trust/fingerprint/freshness tests**

Add `test_only_trusted_bot_exact_marker_is_editable`, `test_head_base_and_attempt_are_revalidated_before_write`, `test_fingerprint_skip_and_concurrent_create_retry`, `test_provider_failure_makes_stale_green_obsolete`, `test_ci_only_refresh_reuses_code_review_without_inference`, `test_workflow_run_refresh_is_freshly_verified`, and `test_unprotected_or_fork_pr_fails_closed`. Include forged user/other-bot markers, cache corruption, base/head/attempt changes, simultaneous-create conflict, unchanged overall input, CI-only input, provider timeout, and impostor workflow-run metadata.

- [ ] **Step 2: Run orchestration tests and verify they fail**

Run: `backend/.venv/bin/python -m unittest discover -s .github/tests -v`\
Expected: FAIL because cache/publish orchestration is missing.

- [ ] **Step 3: Implement trusted cache and fingerprints**

Implement exact author/type/marker matching and a size-bounded script-owned encoded structured-review envelope. Validate cached reviews against current diff/source evidence before reuse. Compute code fingerprint from base/head/sanitized evidence/model/prompt/schema/reviewer versions; CI fingerprint from matched workflow/run/attempt/job/check evidence; overall fingerprint from both plus format version. Invalid cache data is discarded and never clean.

- [ ] **Step 4: Implement publish planning and CLI**

Implement protected-main/same-repo preflight, evidence/CI loading, overall-fingerprint skip before inference, CI-only cached refresh, and code-change inference. Serialize by head branch; re-list before writes and after conflicts/retries. Immediately before writing, re-fetch PR head/base, protected-main SHA, and run attempts; abort stale writes. On provider failure/timeout, mark only the same-input trusted green comment stale after revalidation; never overwrite a newer review. If GitHub is unavailable, report that stale visibility could not be written.

- [ ] **Step 5: Run the complete offline unit suite**

Run: `backend/.venv/bin/python -m unittest discover -s .github/tests -v`\
Expected: all tests PASS with fake transports/clocks and no secret or paid inference.

### Task 5: Trusted workflows, unprivileged CI, and operator documentation

**Files:**
- Create: `.github/workflows/openrouter-review.yml`
- Create: `.github/workflows/openrouter-review-refresh.yml`
- Create: `.github/workflows/openrouter-review-tests.yml`
- Create: `docs/openrouter-review.md`
- Modify: `.github/tests/test_openrouter_review.py`

**Interfaces:**
- Consumes: Task 4 CLI reading `REVIEW_EVENT_JSON`, `GITHUB_TOKEN`, and (only in privileged jobs) `OPENROUTER_API_KEY`.
- Produces: automatic initial reviews, trusted CI refreshes, and no-secret PR/push test runs.

- [ ] **Step 1: Write failing workflow contract tests**

Add `test_workflow_uses_immutable_trusted_sha_pinned_actions_and_json_env`, `test_checkout_persists_no_credentials`, `test_refresh_workflow_has_no_artifacts_and_uses_trusted_sha`, and `test_unprivileged_workflow_installs_pyyaml_and_has_no_secrets`. Parse with `yaml.BaseLoader` and assert exact triggers/conditions/permissions/action SHAs/environment/concurrency, immutable base/default SHAs, `persist-credentials: false`, JSON env, no PR checkout/artifact use, no event interpolation in shell, and no secrets/environment in the test workflow.

- [ ] **Step 2: Run workflow tests and verify they fail**

Run: `backend/.venv/bin/python -m unittest discover -s .github/tests -v`\
Expected: FAIL because workflow files do not exist.

- [ ] **Step 3: Implement the two privileged workflows**

Create the initial `pull_request_target` workflow for same-repo PRs targeting `main`, checking out `pull_request.base.sha`; create the `workflow_run` refresh for completed `CI`/`Security` runs, checking out trusted `github.sha` and freshly verifying all run/PR fields in the CLI. Both use the dedicated environment, exact least-privilege permissions, pinned actions, disabled persisted credentials, JSON event env, 30-minute timeout, and head-branch concurrency with `cancel-in-progress: false`. Neither executes PR content or artifacts.

- [ ] **Step 4: Implement unprivileged test CI**

Create `.github/workflows/openrouter-review-tests.yml` for `pull_request` and `push` with `contents: read` only, pinned checkout/setup-python, explicit `python -m pip install 'PyYAML>=6,<7'`, and `python -m unittest discover -s .github/tests -v`. Do not reference the privileged environment or any secret.

- [ ] **Step 5: Document deployment preconditions and recovery**

Create `docs/openrouter-review.md` covering the current protected-main blocker, dedicated environment/main branch policy/required-reviewer threat model, dedicated OpenRouter key credit limit/model guardrail, change-only behavior, evidence limits, CI matching, verdicts, cache/refresh behavior, the authorized manual trusted-workflow rerun fallback with the same no-duplicate-inference rules, privacy/cost/retention, and the separately authorized disposable-PR deployment checklist. Do not execute setup or record any actual key value.

- [ ] **Step 6: Prepare the isolated test environment**

From `the bot worktree root`, run once:

`python -m venv backend/.venv && backend/.venv/bin/python -m pip install -r requirements.txt 'PyYAML>=6,<7'`

Dependency installation is setup only; the test suite itself uses fake transports and makes no network calls. “Offline verification” does not mean air-gapped dependency installation. If PyPI is unreachable or the environment cannot be created, stop and report the setup blocker; do not substitute an unverified system interpreter or claim that tests ran.

- [ ] **Step 7: Run final offline verification**

Run from the bot worktree:
1. `backend/.venv/bin/python -m unittest discover -s .github/tests -v` — all tests PASS; no secrets, comments, network, or paid inference.
2. `backend/.venv/bin/python -m py_compile .github/scripts/openrouter_review.py .github/tests/test_openrouter_review.py` — exit 0.
3. `backend/.venv/bin/python -c "from pathlib import Path; import yaml; [yaml.load(p.read_text(), Loader=yaml.BaseLoader) for p in Path('.github/workflows').glob('*.yml')]; print('workflow YAML OK')"` — prints `workflow YAML OK`.
4. `cd backend && .venv/bin/python -m pytest tests -q` — existing backend suite remains green, or any failure is reproduced against pristine `HEAD` before attribution.
5. `git diff --check` — no whitespace errors.
6. `git status --short --branch` and `git -C "$MAIN_WORKTREE" status --short --branch` — bot files exist only in the bot worktree; PR #9 retains only its pre-existing `.gitignore` modification and no bot files.

## Post-Deployment Verification — Separate Explicit Authorization Required

- [ ] Protect `main` and verify the dedicated environment's `main`-only deployment policy, required reviewers if authors are untrusted, and dedicated OpenRouter key credit/model limits. Do not enable the secret before these pass.
- [ ] Use a disposable same-repository PR, never PR #9, to verify initial review and a second commit.
- [ ] Rerun a required check and verify the same trusted comment updates without a second OpenRouter inference.
- [ ] Add a forged marker as a non-bot user and verify it is ignored and never edited; confirm exactly one trusted bot review comment.
- [ ] Use a fake credential canary and verify it never reaches the captured/live request or logs; never use a real secret.
- [ ] Simulate provider unavailability and verify prior green results become visibly stale without overwriting newer reviews.
- [ ] Inspect actual OpenRouter usage/cost, strict-schema compatibility, provider retention policy, and key-limit enforcement. Report these as live results only after observing them.

## Self-Review

- All eight review recommendations have explicit design constraints, implementation tasks, and verification criteria in the traceability matrix.
- Task interfaces flow one way: evidence/diff/source indexes → strict review/verdicts → paginated clients/Actions CI → trusted cache/orchestration → workflows/docs.
- The original change-scoped advisory architecture is unchanged; the additions tighten trust, evidence, freshness, and verification rather than expanding review scope.
- Offline success will not be represented as live API, billing, retention, or deployment proof. PR #9 remains isolated and untouched.
