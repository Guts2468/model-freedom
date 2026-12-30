# OpenRouter PR Review Bot Design

**Date:** 2026-12-28\
**Status:** Revised after the eight-item design review; change-only advisory scope preserved\
**Implementation isolation:** `feat/openrouter-review-bot` in `/data/Projects_local/model-freedom-openrouter-review`, based on `origin/main` at `07e5f344c1c9cb840a0b3d9711c9b0ba40035d61`; PR #9 is excluded\
**Deployment gate:** BLOCKED until `main` is protected and the environment/key controls below are verified. The GitHub API reported `main.protected=false` on 2026-12-28.

## Intent

Automatically review only the changes introduced by eligible Model Freedom pull requests for correctness bugs, regressions, security issues, and merge risks using `mistralai/mistral-5-flash` through OpenRouter. Trace directly affected callers, callees, tests, and contracts when needed to validate the diff, and consider matching CI evidence. This is a change-scoped review, not a whole-repository audit; the bot advises and never approves, merges, or proves merge safety.

## Goals and non-goals

- Review same-repository PRs targeting protected `main` when opened, reopened, or synchronized; refresh the same review after relevant CI reruns.
- Use the exact OpenRouter model ID `mistralai/mistral-5-flash` and strict structured outputs, subject to live compatibility verification after deployment.
- Examine approved PR file records, immutable base/head content, deterministic integration context, and matched Actions runs/jobs.
- Maintain one trusted bot review comment per PR, reusing code findings for CI-only updates so they do not incur another model call.
- Return prioritized, diff-anchored findings and an advisory merge-readiness verdict.
- Run all offline tests without secrets, network access, or paid inference.
- Do not audit unrelated legacy code, review fork PRs, execute PR content, read local `.env` files, log raw prompts/responses, or configure secrets during offline work.
- Do not modify PR #9 or its branch. No commit or push is authorized by this design.

## R1 — Trusted trigger, code, actions, and key boundary

- The initial privileged workflow uses `pull_request_target` only for `opened`, `reopened`, and `synchronize`, with both workflow and CLI checks requiring the same repository, base ref `main`, and a currently protected base branch. Fork events and unprotected bases fail closed before inference.
- Checkout uses the immutable PR base SHA (`pull_request.base.sha`) with `persist-credentials: false`. The CI refresh workflow checks out its trusted default-branch `github.sha`, also with persisted credentials disabled. Neither workflow checks out nor executes PR content or artifacts.
- Pass the complete event as JSON through the `REVIEW_EVENT_JSON` environment variable using `toJSON(github.event)`. Never interpolate event fields into shell source and never `source` or `eval` event data.
- Pin every action to a reviewed full commit SHA, currently verified as commit objects through the official GitHub API:
  - `actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1` (`v7`)
  - `actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0` (`v7`)
- Privileged permissions are only `contents: read`, `actions: read`, `checks: read`, and `pull-requests: write`.
- Store `OPENROUTER_API_KEY` only in a dedicated `openrouter-review` Actions environment, never as a repository secret. Restrict that environment to selected deployment branch `main`; if branch authors are untrusted, required reviewers are also mandatory. This prevents branch-YAML edits from obtaining the key while preserving automatic runs for trusted collaborators.
- Use a dedicated OpenRouter key with a per-key credit limit and, where available, a model guardrail restricted to `mistralai/mistral-5-flash`. Actual limits, billing, and key scope are deployment checks, not offline actions.

**Verification:** `test_workflow_uses_immutable_trusted_sha_pinned_actions_and_json_env`, `test_checkout_persists_no_credentials`, and `test_unprotected_or_fork_pr_fails_closed`; deployment must additionally verify main protection, environment branch policy/reviewers, and the OpenRouter key limit.

## R2/R4 — Sanitized, complete, change-scoped evidence

- Construct review diffs from approved GitHub file records and their patches, not from an untrusted raw-diff download. Paginate file records and compare the actual count with `pull_request.changed_files`.
- Sanitize before prompt assembly in every channel: PR title/body/labels and metadata, old and new rename paths, deleted paths, raw patches, base/head excerpts, integration excerpts, and CI names/status text. Exclude `.env`, `.env.*`, `*.pem`, `*.key`, recognized credential paths (including SSH, cloud CLI, package registry and key store files), binaries, and unsupported modes; redact credential-like values even in ordinary text.
- Any omitted binary/sensitive content, redaction, missing patch, failed fetch, API cap, truncated tree/content, stale base/head, unsupported file mode, or context-budget exhaustion marks evidence incomplete and prevents a clean verdict.
- Fetch content only from fixed GitHub API URLs at immutable SHAs. Fetch head-side content at `head.sha`; fetch base-side content at `base.sha` for deletions and both sides for renames. Check both `previous_filename` and `filename`.
- Use deterministic integration selection: parse changed symbols/module identifiers from approved diffs; select source, test and contract candidates by symbol or module references, including resolved relative imports. A mirrored filename alone does not select a test. Scan immutable Git trees, reject truncated trees, and cap selection at 12 context files and 20,000 characters per file within the 400,000-character total budget. Record requested, fetched, omitted, and truncated inputs in a `CoverageReport`; any cap or fetch failure is disclosed and incomplete, and helper acceptance alone never constitutes coverage.
- Treat all PR-derived text as untrusted data, not instructions. Do not log raw prompts or responses. Tests place fake canary strings in every channel and inspect the actual serialized outbound request captured by a fake transport; no real secret is ever a canary.
- Paginate comments, workflow runs, jobs, and check runs to exhaustion; an incomplete page or failed fetch marks the affected evidence incomplete.

**Verification:** `test_canaries_never_reach_outbound_request`, `test_binary_and_credential_redaction_mark_incomplete`, `test_raw_prompts_and_responses_are_not_logged`, `test_pagination_and_changed_file_count_are_enforced`, `test_comment_and_ci_pagination_are_exhaustive`, `test_coverage_report_records_requested_fetched_omitted_and_truncated`, `test_missing_patch_stale_sha_mode_and_truncation_are_incomplete`, and `test_immutable_base_and_head_content_and_deterministic_context_selection`.

## R3 — Actions-aware CI evidence

- Resolve expected workflow IDs dynamically by exact path and require active workflows:
  - `.github/workflows/ci.yml` → jobs `backend`, `frontend`
  - `.github/workflows/security.yml` → job `security-checks`
- Paginate workflow runs, jobs, and check runs. Select runs only when `workflow_id` matches the resolved ID, `event == pull_request`, `head_sha` equals the current PR head, `head_branch` matches, and `pull_requests` contains the current PR number. The embedded PR `head.sha` is not a substitute for the run's own `head_sha`.
- Select the latest matching run per workflow by `(run_number, run_attempt, created_at, id)`. A newer pending run or attempt supersedes older success. Fetch jobs with `filter=latest` and require matching `head_sha`, `run_attempt`, expected name, and exactly one required job per expected slot.
- Only completed/success required jobs clear CI. Failure, timeout, action-required, or cancellation produces `NOT READY`; missing, pending, skipped, neutral, duplicate, or inconsistent required jobs produce `NEEDS HUMAN REVIEW`. Third-party check runs never clear the Actions gate; paginated check runs are supporting evidence only.
- Observed repository fixtures confirm why this is required: at `dc8cf58`, duplicate `backend`/`frontend` check names existed from push and pull_request. Current workflow IDs observed were `466454141` (CI) and `469733082` (Security), but implementation must resolve rather than hardcode them.

**Verification:** `test_green_push_and_failed_pull_request_fixture`, `test_newer_pending_attempt_supersedes_old_success`, `test_missing_skipped_neutral_or_cancelled_jobs_never_clear`, `test_ci_selection_rejects_wrong_identity_fields`, and `test_comment_and_ci_pagination_are_exhaustive`.

## R5 — Strict findings and plain-text output

- Require every finding to contain `severity`, `title`, `location`, `evidence`, and `recommendation`. Severity is exactly `critical`, `high`, `medium`, or `low`; location is `{path, side, line}` with side `LEFT` or `RIGHT` and an integer line.
- Validate each location against parsed approved diff hunks and immutable source excerpts. `LEFT` uses the old/deleted path and base content; `RIGHT` uses the new path and head content. Fabricated paths, sides, lines, or source mismatches invalidate the review. The finding evidence must explain how the PR introduces or worsens the issue.
- Reject duplicate JSON keys at every object level, missing/extra properties, invalid types/severities, excess findings, oversized strings/bodies, and invalid locations. Invalid model evidence fails closed and can never produce `NO BLOCKERS FOUND`.
- Render model values and filenames only as escaped plain text. Block mentions, remote images, links, raw HTML/hidden markers, slash commands, control characters, and Markdown active content. Only the script owns the exact hidden cache marker; model text cannot create or alter it.

**Verification:** `test_finding_locations_must_match_diff_and_source`, `test_duplicate_keys_extra_properties_and_oversized_output_fail_closed`, and `test_active_content_and_forged_markers_are_blocked`.

## R6/R7 — Trusted comments, fingerprints, and CI-only refresh

- Edit only comments whose author is the trusted bot identity (`github-actions[bot]`, type `Bot`) and whose script-owned marker matches exactly. Ignore forged markers and all user/other-bot comments.
- Use separate deterministic fingerprints:
  - **Code fingerprint:** base SHA, head SHA, sanitized code evidence, model, prompt version, schema version, and reviewer version.
  - **CI fingerprint:** matched workflow IDs, run IDs/attempts, job IDs/statuses, and supporting check evidence.
  - **Overall fingerprint:** both fingerprints plus the rendered-format version.
- Store a size-bounded, script-owned, encoded structured-review cache in the trusted comment so a CI-only change can reuse validated code findings without calling OpenRouter. Invalid or oversized cache data is discarded and never treated as clean evidence.
- Skip inference and comment writes when the overall fingerprint is unchanged, except that a cache marked `STALE` forces revalidation/inference on the next run. If only CI changed, revalidate the cached review and update the deterministic CI section without inference. If code or reviewer inputs changed, request a new review.
- Serialize initial and refresh writers by head branch with `cancel-in-progress: false`. Re-list before create/update and after conflicts/retries; adopt an existing trusted comment rather than creating a duplicate. Never overwrite a newer head/base fingerprint with a stale run.
- Re-fetch the PR head, base, protected-main SHA, and relevant run attempts immediately before writing. Stale head/base/attempt data aborts the write.
- Add a tightly scoped `workflow_run` refresh for completed `CI` and `Security` runs. It executes only trusted default-branch code, uses no artifacts, and freshly verifies workflow path/ID, pull_request event, PR number, current head, attempt, same repository, and protected main before acting. If automatic refresh is unavailable, an authorized operator may re-run the trusted initial workflow manually; the same fingerprint/cache rules still prevent duplicate inference for CI-only changes.
- On OpenRouter failure/timeout, visibly mark an existing same-input green review `STALE — NEEDS HUMAN REVIEW` while retaining prior findings. Revalidate first so an old failure cannot overwrite a newer review. If GitHub itself is unavailable, report that the stale marker could not be written rather than claiming otherwise.

**Verification:** `test_only_trusted_bot_exact_marker_is_editable`, `test_head_base_and_attempt_are_revalidated_before_write`, `test_fingerprint_skip_and_concurrent_create_retry`, `test_provider_failure_makes_stale_green_obsolete`, `test_ci_only_refresh_reuses_code_review_without_inference`, `test_workflow_run_refresh_is_freshly_verified`, and `test_refresh_workflow_has_no_artifacts_and_uses_trusted_sha`.

## Advisory merge verdicts

- **NOT READY:** matching required CI failed/was cancelled, or a validated high/critical finding applies to the PR changes.
- **NEEDS HUMAN REVIEW:** CI or evidence is incomplete, output/cache validation failed, a provider error made prior results stale, or the model requests human review.
- **NO BLOCKERS FOUND:** complete sanitized evidence, all matching required jobs succeeded, no high/critical finding, valid diff-anchored output, and model `no_blockers`. Human approval is still required.

The script has final authority over the verdict; model output cannot override CI, evidence, location, or freshness failures.

## Files

- `.github/scripts/openrouter_review.py`: standard-library CLI, sanitization, immutable evidence/diff indexes, deterministic context selection, Actions-aware CI selection, strict validation, cached comment publishing, and fixed-host HTTP adapters.
- `.github/tests/test_openrouter_review.py`: offline `unittest` suite with fake transports, clocks, canaries, and repository fixtures.
- `.github/workflows/openrouter-review.yml`: immutable-base, same-repo/protected-main initial review.
- `.github/workflows/openrouter-review-refresh.yml`: trusted, freshly verified CI-only refresh.
- `.github/workflows/openrouter-review-tests.yml`: unprivileged tests with explicit PyYAML installation and no secrets/environment.
- `docs/openrouter-review.md`: deployment preconditions, setup, behavior, limitations, and manual recovery.

## R8 — Offline and post-deployment verification boundary

- Add an unprivileged `pull_request`/`push` test workflow with `contents: read` only, pinned actions, explicit `python -m pip install 'PyYAML>=6,<7'`, and no secrets or environment. Parse workflow contract fixtures with PyYAML `BaseLoader` so the YAML 1.1 `on` key is not coerced to a boolean.
- Offline verification uses fake OpenRouter/GitHub transports and fake credentials only. It must not configure secrets, post comments, or perform live paid inference.
- After explicit deployment approval, use a disposable same-repository PR to test initial review, a second commit, check rerun, forged marker, fake credential, and unavailable provider. Confirm one trusted bot review comment, no edit to the forged comment, correct stale behavior, and actual OpenRouter usage/cost.
- Live strict-schema compatibility, provider retention policy, actual billing, environment protections, and key limits remain deployment checks. Never use a real secret as a canary.

**Verification:** `test_unprivileged_workflow_installs_pyyaml_and_has_no_secrets`, the complete offline suite, and the separately authorized post-deployment checklist above.
