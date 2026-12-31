<!--
Copyright © 2026 FreeSilicon Contributors
SPDX-License-Identifier: MIT
Generated-by: LLM
-->
# FreePVR Wave Batching & Prerelease Admission Policy

This policy governs driver PR admission and experimental Android prerelease cadence on `freesilicon/mesa` (`feat/pvr-volcanic-dxt-48-1536`). It is enforced fail-closed by [`bin/freepvr-wave-gate.py`](../../bin/freepvr-wave-gate.py) and `.github/workflows/freepvr-android.yml`.

## 1. Driver Wave Batching (`admit-pr`)

Changes touching driver paths (`src/imagination/`, `src/vulkan/`, `src/compiler/`) must not land as unbundled micro-changes. Every driver PR must satisfy one of:

1. **Wave Manifest (`freesilicon.freepvr.wave-manifest.v1`):**
   - Referenced via a `Wave-Manifest: <repo-relative-path>` trailer in the PR body (no `..` traversal or absolute path), **or** committed under `docs/freepvr/waves/*.json` in the PR diff.
   - To bind a manifest cleanly without a commit-hash fixed-point cycle, record the tested driver commit SHA as `target_sha`, commit the manifest only under `docs/freepvr/waves/`, and dispatch the prerelease from the resulting `HEAD`.
   - Must pass [`docs/freepvr/wave-manifest.schema.json`](wave-manifest.schema.json) validation (`validate-manifest`):
     - `1 <= len(hypotheses) <= 10`, unique `id`s, per-change `attribution`, and `independent: true`.
     - Explicit `rollback_path` (`previous_tag` or `revert_commit`, plus non-empty `steps`).
     - For `wave_kind: "performance"`: full `frame_budget_evidence` including `limiting_frame_component`, `silicon_profile`, `matched_frame_time_ms` (`baseline_median`, `candidate_median`, `baseline_tail`, `candidate_tail`), matched `thermal_state`, `correctness` (`status: "pass"`, `regressions: 0`), and `lockups` (`candidate_count <= baseline_count`). Bandwidth-, code-size-, or submit-stall-only claims without `limiting_frame_component` and matched median + tail frame times are rejected fail-closed.
2. **Allowlisted Exception Label (with PR body proof):**
   - `independent-delivery` + non-empty `Independent-Delivery-Justification:` line.
   - `emergency-lockup-fix` + non-empty `Emergency-Approval:` line.
   - `harness-only` when all modified driver files are strictly test/harness paths (`tests/`, `*_test.*`, `test_*`).

Non-driver PRs (docs, workflows, feed metadata, or gate scripts only) pass with `non_driver_change`.

## 2. Prerelease Throughput & Queue Caps (`admit-prerelease`)

Experimental Android prereleases (`workflow_dispatch` with `publish_prerelease=true`) run under a single serialized concurrency group (`freepvr-prerelease-publish-serialized`, `cancel-in-progress: false`) and enforce:

- **Rolling 24-hour ordinary cap:** At most **2** ordinary prereleases in `(now - 24h, now]`, counted from published GitHub Releases (`<!-- freepvr-prerelease-meta: {...} -->` markers, with untagged legacy `freepvr-android-*` prereleases treated as `ordinary`). A 3rd ordinary candidate within 24h is rejected (`rolling_24h_cap_exceeded`) even when the workflow queue is empty.
- **Concurrent queue cap:** At most **1** active (`in_progress`) + **1** ready (`queued`) publish candidate. Newer ordinary candidates supersede older unstarted ready candidates so at most `1 active + 1 ready` remain.
- **Emergency lockup bypass:** Requires `--emergency-bypass`, non-empty `--human-approval-ref`, and a manifest with `wave_kind: "emergency_lockup_fix"`, `validated_lockup_fix` (`repro_confirmed: true`, `candidate_lockups: 0`), and `human_approval`. Emergency prereleases bypass the rolling 24h ordinary cap, supersede all queued ready candidates, are recorded in `emergency_releases` with `counted_toward_ordinary_24h_cap: false`, and never inflate the ordinary 24h count.
