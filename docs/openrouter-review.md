# OpenRouter PR review bot

## Status and scope

The bot reviews **only issues introduced or worsened by a pull request**. It examines the approved PR file records, immutable base/head content, and directly affected callers, tests, and contracts. It is not a whole-repository or legacy-code audit.

It uses `mistralai/mistral-5-flash` through OpenRouter and posts an **advisory** review. It never approves, merges, closes, or edits a PR, and a clean review does not prove merge safety.

**Paid reviews are off by default.** Protected `main` requires the PR checks `backend`, `frontend` and `security-checks`. Push builds use distinct names. The `openrouter-review` environment allows only the `main` branch.

After verifying the prerequisites below and installing a dedicated budget-capped environment key, set the GitHub **repository variable** `OPENROUTER_REVIEW_ENABLED` to `true` for the controlled smoke test. Remove the variable to skip future review jobs. Cancel active jobs separately. Offline tests run independently.

## Trust boundary

- The privileged reviewer runs after PR CI via `workflow_run` for same-repository PRs targeting `main`. Leave GitHub’s public-repository restriction on `pull_request_target` enabled.
- Workflow filters check repository and base ref before attaching the environment. The CLI then verifies the open PR, current branch protection and immutable base/head state. Fork PRs are rejected.
- Review jobs check out the trusted default-branch `github.sha`. Checkout credentials are not persisted.
- PR content and artifacts are never checked out or executed in a privileged job. Event data arrives as JSON in `REVIEW_EVENT_JSON`, never as shell source.
- Actions are pinned to full commit SHAs:
  - `actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1`
  - `actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0`
- Privileged permissions are limited to `contents: read`, `actions: read`, `checks: read`, and `pull-requests: write`.

## Required deployment preconditions

Complete these only with separate deployment authorization:

1. Protect `main`, including the required `backend`, `frontend`, and `security-checks` jobs and restrictions appropriate for the repository's threat model.
2. Create a dedicated GitHub Actions environment named `openrouter-review`.
   - Restrict deployments to the selected `main` branch.
   - Require reviewers as well when branch authors are not fully trusted. This prevents branch-YAML edits from obtaining the provider key.
   - Store `OPENROUTER_API_KEY` only in this environment, not as a repository-wide secret.
3. Use a dedicated OpenRouter key with an explicit credit/spending limit and, where supported, a model guardrail limited to `mistralai/mistral-5-flash`.
4. Review and integrate the bot branch into `main` through the normal protected-branch process. The privileged workflows do not become trusted until their definitions are on the protected base.
5. Verify the environment and key controls with fake values before using a real key.

No secret setup is part of offline implementation or verification.

## Evidence and privacy

Before prompt assembly, the bot:

- Paginates approved file records and compares the fetched count with `changed_files`.
- Builds diffs from those records rather than downloading an untrusted raw diff.
- Sanitizes PR metadata, labels, old/new rename paths, deleted paths, patches, base/head excerpts, integration excerpts, and CI text.
- Fetches source through fixed GitHub API URLs at immutable SHAs, including base-side deletion evidence and both sides of renames.
- Omits binaries, recognized credential paths (including SSH, cloud CLI, registry and key store files), and unsupported modes; redacts credential-like values in ordinary files.
- Excludes generated bundles matching `frontend/dist/assets/index-<hash>.js` and `.css` from all model inputs (patches, base/head content, and integration context), retaining only a sanitized path summary. Generated-bundle exclusions remain incomplete unless the PR also changes relevant frontend source or build inputs; unrelated README or backend edits do not make them reviewable. Renames are excluded only when both sides are generated bundles; renames crossing the generated/source boundary retain only the source-side diff and content so valid source-side line citations remain available without exposing generated patch/content, and evidence stays incomplete. Dist-only generated-bundle changes, unrelated edits accompanying bundle exclusions, and unverified exclusions are incomplete and cannot produce `NO BLOCKERS FOUND`.
- Selects integration context deterministically and records requested, fetched, omitted, and truncated inputs.

Any redaction, omission, missing patch, failed fetch, stale SHA, unsupported mode, truncated tree/content, or budget exhaustion makes the evidence incomplete and prevents `NO BLOCKERS FOUND`.

Limits are 400,000 prompt characters, 12 integration files, and 20,000 characters per integration file. Model output and cache envelopes are also size-bounded.

**Privacy:** accepted PR evidence is sent to OpenRouter and its upstream provider. Redaction is defense-in-depth, not a guarantee that all sensitive data is detected. Review the provider's current retention policy before deployment. Raw prompts and responses are not logged by the bot.

## CI selection

Check names alone are not authoritative because `push` and `pull_request` can produce duplicate names. The bot resolves active workflow IDs by exact path:

| Workflow | Required jobs |
|---|---|
| `.github/workflows/ci.yml` | `backend`, `frontend` |
| `.github/workflows/security.yml` | `security-checks` |

It matches the `pull_request` event, PR association, current run head SHA/branch, latest run attempt, and GitHub’s latest jobs for that run (including earlier passing jobs retained on partial reruns). A newer pending run supersedes older success. Third-party check runs are supporting evidence only.

Only completed/success jobs clear CI. Failure, timeout, action-required, or cancellation produces `NOT READY`; missing, pending, skipped, neutral, duplicate, or inconsistent jobs produce `NEEDS HUMAN REVIEW`.

## Findings and verdicts

Every finding must have a severity and a `{path, side, line}` location validated against parsed diff hunks and immutable source text. Duplicate JSON keys, extra properties, invalid severities, oversized output, fabricated locations, and unrelated legacy findings fail closed.

Model values and filenames are rendered as escaped plain text. Mentions, links, remote images, raw HTML, hidden markers, slash commands, and active Markdown are blocked.

- **NOT READY:** matching required CI failed/was cancelled, a validated high/critical finding applies to the PR, or the model returns `blocked` with complete evidence and successful CI.
- **NEEDS HUMAN REVIEW:** evidence or CI is incomplete, output validation failed, a provider error made results stale, or the model requests human assessment.
- **NO BLOCKERS FOUND:** complete sanitized evidence, matching successful CI, valid output, and no blocking findings. Human approval is still required.

The script, not the model, has final authority over the verdict.

## Provider routing and response validation

The reviewer uses [strict structured output routing](https://openrouter.ai/docs/guides/features/structured-outputs) with `provider.require_parameters=true`. A route must support the requested parameters, including the JSON schema. The request omits optional temperature control and uses `reasoning: {"effort": "low"}` because Mistral 5 Flash requires reasoning and supports low effort within the 8,000-token budget. If no provider qualifies, the reviewer reports an API failure without falling back to free-form output or another model.

A `length` finish reason means the response was truncated, even if the text parses as JSON. It triggers one specialized compact retry using the same evidence and unchanged strict validation, with a tighter compact JSON schema and prompt guidance: at most 2 findings, a summary under 240 characters, finding fields under 200 characters, and at most 2 remaining risks under 160 characters. Providers that do not accept an explicit schema override still receive the compact prompt guidance and normal schema. A normal `stop` response or a legacy response lacking the field must pass local validation. Explicit null, unknown finish reasons, filtered output and provider errors stop the request without a retry. The log categories `output_token_limit`, `empty_review`, `fenced_review` and `invalid_review_json` distinguish common failures without printing model text.

Each inference can make **up to two paid requests**. If local response validation fails, the reviewer retries once with static guidance and the same evidence, using the truncation-specific compact instructions for `output_token_limit` and general guidance for other validation failures. Both attempts use the same strict validation. The prompt budget reserves space for the larger retry guidance so the full 400,000-character prompt ceiling, including evidence, is preserved. No rejected output is echoed to the provider or logs. Logs show the attempt and a fixed error category. Transport failures do not trigger this retry. A second invalid or truncated response fails closed as an incomplete review with exit 5.

## Comments, caching, and CI refreshes

The bot edits only comments authored by `github-actions[bot]` with its exact script-owned marker. Forged user/other-bot markers are ignored. Writers are serialized by head branch, re-list after conflicts, and re-fetch PR head/base and CI attempts immediately before writing.

Invalid cache data triggers fresh inference while preserving the trusted comment identity. Exit 6 means GitHub prevented a stale warning from being posted.

The comment contains a size-bounded structured-review cache and separate code, CI, and overall fingerprints:

- Unchanged overall input: skip inference and writes, except that a `STALE` marker forces revalidation/inference on the next run rather than leaving the warning stuck.
- CI-only change: reuse validated code findings and update the deterministic CI verdict without another OpenRouter call.
- Code/model/prompt/schema/reviewer change: request a new review.
- Provider failure/timeout: mark a same-input previous green review `STALE — NEEDS HUMAN REVIEW` without overwriting newer state.

The first completed PR `CI` run triggers review and the reviewer checks both CI and Security results. The first Security completion refreshes an existing review for the same commit without starting inference. Push builds are skipped. Review jobs queue separately for each PR and head SHA. Rerunning either required workflow refreshes the verdict. It uses trusted default-branch code, no artifacts, and fresh API identity checks.

If automatic refresh is unavailable, an authorized operator can choose **Re-run jobs** on the trusted `OpenRouter Review Refresh` workflow. The same fingerprint and cache rules apply, so a CI-only manual rerun does not require another model call.

## Offline verification

From the isolated bot worktree:

```bash
backend/.venv/bin/python -m unittest discover -s .github/tests -v
backend/.venv/bin/python -m py_compile .github/scripts/openrouter_review.py .github/tests/test_openrouter_review.py
backend/.venv/bin/python -c "from pathlib import Path; import yaml; [yaml.load(p.read_text(), Loader=yaml.BaseLoader) for p in Path('.github/workflows').glob('*.yml')]; print('workflow YAML OK')"
```

Tests use fake transports, clocks, and credentials. They do not configure secrets, post comments, access the network, or perform paid inference. Dependency installation is setup only; if PyPI is unavailable, stop and report the blocker rather than claiming verification.

CLI return codes: `0` success/skip, `2` configuration/preflight failure, `3` stale write avoided, `4` provider failure, and `5` invalid structured output.

## Post-deployment verification — separate authorization required

Use a disposable same-repository PR, never an existing feature PR:

- Verify the initial review and a second commit.
- Rerun a required check; confirm the same trusted comment updates without a second inference.
- Add a forged marker as a non-bot user; confirm it is ignored and exactly one trusted bot review comment exists.
- Use a fake credential canary; never use a real secret.
- Simulate provider unavailability and verify stale-green handling.
- Inspect actual OpenRouter usage/cost, strict-schema compatibility, provider retention behavior, and key-limit enforcement.

Local mocks do not prove live API compatibility, billing, retention, or deployment safety.
