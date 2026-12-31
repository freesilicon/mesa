#!/usr/bin/env python3
# Copyright © 2026 FreeSilicon Contributors
# SPDX-License-Identifier: MIT
# Generated-by: LLM
"""Unit and concurrency tests for bin/freepvr-wave-gate.py and CI contracts."""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any

try:
    import yaml  # type: ignore[import-untyped]
except ImportError:
    yaml = None

REPO_ROOT = Path(__file__).resolve().parents[1]
WAVE_GATE_PATH = REPO_ROOT / "bin" / "freepvr-wave-gate.py"
SPEC = importlib.util.spec_from_file_location("freepvr_wave_gate", WAVE_GATE_PATH)
assert SPEC is not None and SPEC.loader is not None
wg = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = wg
SPEC.loader.exec_module(wg)


def _valid_perf_manifest(wave_id: str = "wave-20261231-01") -> dict[str, Any]:
    return {
        "schema": "freesilicon.freepvr.wave-manifest.v1",
        "wave_id": wave_id,
        "target_sha": "c06aa88b4508177a98a4728c098da7bb7d7c2f3f",
        "wave_kind": "performance",
        "hypotheses": [
            {
                "id": "h1",
                "title": "Eliminate redundant pre-pass wait barrier",
                "change_ref": "src/imagination/vulkan/pvr_cmd_buffer.c",
                "attribution": "reduces sync_wait overhead on fragment queue",
                "independent": True,
            }
        ],
        "rollback_path": {
            "previous_tag": "freepvr-v0.3.0",
            "steps": [
                "Revert PR merge commit on feat/pvr-volcanic-dxt-48-1536",
                "Re-run android-arm64-llndk and verify freepvr-v0.3.0 baseline",
            ],
        },
        "frame_budget_evidence": {
            "limiting_frame_component": "fragment",
            "silicon_profile": "powervr-dxt-48-1536-android35",
            "matched_frame_time_ms": {
                "baseline_median": 18.4,
                "candidate_median": 16.2,
                "baseline_tail": 24.9,
                "candidate_tail": 20.1,
                "tail_metric": "p99",
            },
            "thermal_state": {
                "baseline": "steady-35c",
                "candidate": "steady-35c",
                "matched": True,
            },
            "correctness": {
                "status": "pass",
                "regressions": 0,
            },
            "lockups": {
                "baseline_count": 0,
                "candidate_count": 0,
            },
        },
    }


def _valid_emergency_manifest(wave_id: str = "wave-emergency-01") -> dict[str, Any]:
    return {
        "schema": "freesilicon.freepvr.wave-manifest.v1",
        "wave_id": wave_id,
        "target_sha": "c06aa88b4508177a98a4728c098da7bb7d7c2f3f",
        "wave_kind": "emergency_lockup_fix",
        "hypotheses": [
            {
                "id": "h1",
                "title": "Fix GPU page-fault lockup on descriptor reset",
                "change_ref": "src/imagination/vulkan/pvr_descriptor_set.c",
                "attribution": "prevents stale GPUVA dereference on queue submit",
                "independent": True,
            }
        ],
        "rollback_path": {
            "revert_commit": "8f61f3a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7",
            "steps": ["git revert <commit> and re-publish fallback artifact"],
        },
        "validated_lockup_fix": {
            "repro_confirmed": True,
            "candidate_lockups": 0,
            "summary": "Reproduced lockup in 12/12 runs on baseline; 0/30 lockups with fix.",
        },
        "human_approval": {
            "approver": "release-maintainer",
            "approved_at_utc": "2026-12-31T14:00:00Z",
            "reference": "ISSUE-421-EMERGENCY-ACK",
        },
    }


def _write_json(path: Path, data: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return path


class FreePvrWaveGateTests(unittest.TestCase):
    # (a) 3rd sequential ordinary prerelease rejected within rolling 24h even with empty queue,
    #     then admitted once oldest release ages past 24h.
    def test_a_sequential_rolling_24h_cap_and_expiry(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            manifest_path = _write_json(tmp / "wave.json", _valid_perf_manifest())
            history_path = _write_json(tmp / "history.json", {"releases": [], "emergency_releases": []})
            queue_path = _write_json(tmp / "queue.json", {"active": [], "ready": []})
            lock_path = tmp / "state.lock"

            r1 = wg.admit_prerelease(
                manifest_path=manifest_path,
                history_path=history_path,
                queue_path=queue_path,
                candidate_id="run-101",
                now_utc="2026-12-31T00:00:00Z",
                state_lock_path=lock_path,
                commit_history=True,
            )
            self.assertTrue(r1["ok"])
            self.assertEqual(r1["ordinary_count_24h"], 0)

            r2 = wg.admit_prerelease(
                manifest_path=manifest_path,
                history_path=history_path,
                queue_path=queue_path,
                candidate_id="run-102",
                now_utc="2026-12-31T12:00:00Z",
                state_lock_path=lock_path,
                commit_history=True,
            )
            self.assertTrue(r2["ok"])
            self.assertEqual(r2["ordinary_count_24h"], 1)

            # Empty queue (0 active, 0 ready), 3rd ordinary candidate within 24h must fail.
            r3 = wg.admit_prerelease(
                manifest_path=manifest_path,
                history_path=history_path,
                queue_path=queue_path,
                candidate_id="run-103",
                now_utc="2026-12-31T23:59:59Z",
                state_lock_path=lock_path,
                commit_history=True,
            )
            self.assertFalse(r3["ok"])
            self.assertEqual(r3["status"], "rejected")
            self.assertEqual(r3["reason"], "rolling_24h_cap_exceeded")
            self.assertEqual(r3["ordinary_count_24h"], 2)
            self.assertEqual(r3["queue_state"]["active_count"], 0)
            self.assertEqual(r3["queue_state"]["ready_count"], 0)

            # At exact 24h after run-101, run-101 is outside (now - 24h, now], so only 1 remains.
            r4 = wg.admit_prerelease(
                manifest_path=manifest_path,
                history_path=history_path,
                queue_path=queue_path,
                candidate_id="run-104",
                now_utc="2027-01-01T00:00:00Z",
                state_lock_path=lock_path,
                commit_history=True,
            )
            self.assertTrue(r4["ok"])
            self.assertEqual(r4["ordinary_count_24h"], 1)

    # (b) Two competing concurrent publish candidates with 1 ordinary release already in 24h ->
    #     EXACTLY 1 publishes and 1 is rejected (rolling_24h_cap_exceeded).
    def test_b_concurrent_publish_race_serialized_by_state_lock(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            manifest_path = _write_json(tmp / "wave.json", _valid_perf_manifest())
            history_path = _write_json(
                tmp / "history.json",
                {
                    "releases": [
                        {
                            "id": "run-existing",
                            "wave_id": "wave-prev",
                            "published_at_utc": "2026-12-31T08:00:00Z",
                            "kind": "ordinary",
                            "counted_toward_ordinary_24h_cap": True,
                        }
                    ],
                    "emergency_releases": [],
                },
            )
            queue_path = _write_json(tmp / "queue.json", {"active": [], "ready": []})
            lock_path = tmp / "prerelease.lock"

            barrier = threading.Barrier(2)
            results: list[tuple[int, dict[str, Any]]] = []
            results_lock = threading.Lock()

            def _worker(cand_id: str) -> None:
                barrier.wait(timeout=10)
                proc = subprocess.run(
                    [
                        sys.executable,
                        str(WAVE_GATE_PATH),
                        "admit-prerelease",
                        "--manifest",
                        str(manifest_path),
                        "--history-json",
                        str(history_path),
                        "--queue-json",
                        str(queue_path),
                        "--candidate-id",
                        cand_id,
                        "--now-utc",
                        "2026-12-31T15:00:00Z",
                        "--state-lock",
                        str(lock_path),
                        "--commit-history",
                        "--json",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                payload = json.loads(proc.stdout)
                with results_lock:
                    results.append((proc.returncode, payload))

            t1 = threading.Thread(target=_worker, args=("cand-alpha",))
            t2 = threading.Thread(target=_worker, args=("cand-beta",))
            t1.start()
            t2.start()
            t1.join(timeout=20)
            t2.join(timeout=20)

            self.assertEqual(len(results), 2)
            admitted = [p for rc, p in results if rc == 0]
            rejected = [p for rc, p in results if rc == 1]
            self.assertEqual(len(admitted), 1, f"expected exactly 1 admitted, got {results}")
            self.assertEqual(len(rejected), 1, f"expected exactly 1 rejected, got {results}")
            self.assertEqual(admitted[0]["status"], "admitted")
            self.assertEqual(rejected[0]["status"], "rejected")
            self.assertEqual(rejected[0]["reason"], "rolling_24h_cap_exceeded")

            final_history = json.loads(history_path.read_text(encoding="utf-8"))
            self.assertEqual(len(final_history["releases"]), 2)

    # (c) Emergency human-approved bypass beyond 24h cap & full queue + negative checks.
    def test_c_emergency_bypass_positive_and_negative(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            em_manifest = _write_json(tmp / "em.json", _valid_emergency_manifest())
            perf_manifest = _write_json(tmp / "perf.json", _valid_perf_manifest())
            history_path = _write_json(
                tmp / "history.json",
                {
                    "releases": [
                        {
                            "id": "ord-1",
                            "wave_id": "w1",
                            "published_at_utc": "2026-12-31T06:00:00Z",
                            "kind": "ordinary",
                            "counted_toward_ordinary_24h_cap": True,
                        },
                        {
                            "id": "ord-2",
                            "wave_id": "w2",
                            "published_at_utc": "2026-12-31T10:00:00Z",
                            "kind": "ordinary",
                            "counted_toward_ordinary_24h_cap": True,
                        },
                    ],
                    "emergency_releases": [],
                },
            )
            queue_path = _write_json(
                tmp / "queue.json",
                {
                    "active": [{"id": "run-active-1", "created_at": "2026-12-31T14:50:00Z"}],
                    "ready": [{"id": "run-ready-1", "created_at": "2026-12-31T14:55:00Z"}],
                },
            )

            # Negative: missing --human-approval-ref
            bad_no_ref = wg.admit_prerelease(
                manifest_path=em_manifest,
                history_path=history_path,
                queue_path=queue_path,
                candidate_id="em-bad-1",
                now_utc="2026-12-31T15:00:00Z",
                emergency_bypass=True,
                human_approval_ref="",
            )
            self.assertFalse(bad_no_ref["ok"])
            self.assertEqual(bad_no_ref["reason"], "invalid_emergency_bypass")

            # Negative: performance manifest cannot use emergency bypass
            bad_kind = wg.admit_prerelease(
                manifest_path=perf_manifest,
                history_path=history_path,
                queue_path=queue_path,
                candidate_id="em-bad-2",
                now_utc="2026-12-31T15:00:00Z",
                emergency_bypass=True,
                human_approval_ref="ISSUE-421-EMERGENCY-ACK",
            )
            self.assertFalse(bad_kind["ok"])
            self.assertEqual(bad_kind["reason"], "invalid_emergency_bypass")

            # Negative: mismatched --human-approval-ref vs manifest.human_approval.reference
            bad_ref_mismatch = wg.admit_prerelease(
                manifest_path=em_manifest,
                history_path=history_path,
                queue_path=queue_path,
                candidate_id="em-bad-ref",
                now_utc="2026-12-31T15:00:00Z",
                emergency_bypass=True,
                human_approval_ref="WRONG-REF-999",
            )
            self.assertFalse(bad_ref_mismatch["ok"])
            self.assertEqual(bad_ref_mismatch["reason"], "invalid_emergency_bypass")

            # Negative: mismatched --expected-target-sha
            bad_sha = wg.admit_prerelease(
                manifest_path=em_manifest,
                history_path=history_path,
                queue_path=queue_path,
                candidate_id="em-bad-sha",
                now_utc="2026-12-31T15:00:00Z",
                emergency_bypass=True,
                human_approval_ref="ISSUE-421-EMERGENCY-ACK",
                expected_target_sha="0" * 40,
            )
            self.assertFalse(bad_sha["ok"])
            self.assertEqual(bad_sha["reason"], "target_sha_mismatch")

            # Negative: symlink manifest rejected (both direct and --repo-root)
            sym_manifest = tmp / "sym-em.json"
            sym_manifest.symlink_to(em_manifest)
            bad_sym = wg.admit_prerelease(
                manifest_path=sym_manifest,
                history_path=history_path,
                queue_path=queue_path,
                candidate_id="em-bad-sym",
                now_utc="2026-12-31T15:00:00Z",
            )
            self.assertFalse(bad_sym["ok"])
            self.assertEqual(bad_sym["reason"], "invalid_manifest")
            bad_sym_repo = wg.admit_prerelease(
                manifest_path=Path("sym-em.json"),
                history_path=history_path,
                queue_path=queue_path,
                candidate_id="em-bad-sym-repo",
                now_utc="2026-12-31T15:00:00Z",
                repo_root=tmp,
            )
            self.assertFalse(bad_sym_repo["ok"])
            self.assertEqual(bad_sym_repo["reason"], "invalid_manifest")

            # Negative: emergency manifest missing validated_lockup_fix / human_approval
            broken_em = _valid_emergency_manifest()
            del broken_em["validated_lockup_fix"]
            broken_em_path = _write_json(tmp / "em_broken.json", broken_em)
            bad_manifest = wg.admit_prerelease(
                manifest_path=broken_em_path,
                history_path=history_path,
                queue_path=queue_path,
                candidate_id="em-bad-3",
                now_utc="2026-12-31T15:00:00Z",
                emergency_bypass=True,
                human_approval_ref="ISSUE-421-EMERGENCY-ACK",
            )
            self.assertFalse(bad_manifest["ok"])
            self.assertEqual(bad_manifest["reason"], "invalid_manifest")

            # Positive: emergency bypass succeeds beyond 24h cap & supersedes ready slot.
            ok_em = wg.admit_prerelease(
                manifest_path=em_manifest,
                history_path=history_path,
                queue_path=queue_path,
                candidate_id="em-good-1",
                now_utc="2026-12-31T15:00:00Z",
                emergency_bypass=True,
                human_approval_ref="ISSUE-421-EMERGENCY-ACK",
                expected_target_sha="c06aa88b4508177a98a4728c098da7bb7d7c2f3f",
                commit_history=True,
            )
            self.assertTrue(ok_em["ok"])
            self.assertEqual(ok_em["kind"], "emergency")
            self.assertFalse(ok_em["counted_toward_ordinary_24h_cap"])
            self.assertEqual(ok_em["superseded_run_ids"], ["run-ready-1"])

            hist_after = json.loads(history_path.read_text(encoding="utf-8"))
            self.assertEqual(len(hist_after["releases"]), 2)
            self.assertEqual(len(hist_after["emergency_releases"]), 1)
            self.assertFalse(hist_after["emergency_releases"][0]["counted_toward_ordinary_24h_cap"])

            # Verify emergency release did NOT inflate ordinary cap when oldest ages out.
            later = wg.admit_prerelease(
                manifest_path=perf_manifest,
                history_path=history_path,
                queue_path=_write_json(tmp / "q_empty.json", {"active": [], "ready": []}),
                candidate_id="ord-3",
                now_utc="2027-01-01T06:00:00Z",
            )
            self.assertTrue(later["ok"])
            self.assertEqual(later["ordinary_count_24h"], 1)

            # Ordinary candidate supersedes older unstarted ready candidate when queue has 1 active + 1 ready.
            ord_sup = wg.admit_prerelease(
                manifest_path=perf_manifest,
                history_path=history_path,
                queue_path=queue_path,
                candidate_id="ord-supersede",
                now_utc="2027-01-01T06:00:00Z",
            )
            self.assertTrue(ord_sup["ok"])
            self.assertEqual(ord_sup["superseded_run_ids"], ["run-ready-1"])

            # Ordinary candidate with 0 active + 2 ready keeps newest 1 ready and supersedes oldest.
            q_two_ready = _write_json(
                tmp / "q_two_ready.json",
                {
                    "active": [],
                    "ready": [
                        {"id": "ready-old", "created_at": "2027-01-01T05:40:00Z"},
                        {"id": "ready-new", "created_at": "2027-01-01T05:50:00Z"},
                    ],
                },
            )
            ord_two_ready = wg.admit_prerelease(
                manifest_path=perf_manifest,
                history_path=history_path,
                queue_path=q_two_ready,
                candidate_id="ord-two-ready",
                now_utc="2027-01-01T06:00:00Z",
            )
            self.assertTrue(ord_two_ready["ok"])
            self.assertEqual(ord_two_ready["superseded_run_ids"], ["ready-old"])

            # Negative: corrupted queue (> 1 active) fails closed.
            bad_q = _write_json(
                tmp / "q_bad.json",
                {"active": [{"id": "a1"}, {"id": "a2"}], "ready": []},
            )
            corrupt = wg.admit_prerelease(
                manifest_path=em_manifest,
                history_path=history_path,
                queue_path=bad_q,
                candidate_id="em-corrupt",
                now_utc="2026-12-31T15:00:00Z",
                emergency_bypass=True,
                human_approval_ref="ISSUE-421-EMERGENCY-ACK",
            )
            self.assertFalse(corrupt["ok"])
            self.assertEqual(corrupt["reason"], "active_queue_corrupted")

    # (d) PR wave admission + manifest schema negative/positive checks.
    def test_d_pr_admission_and_manifest_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            manifest_rel = "docs/freepvr/waves/wave-01.json"
            _write_json(repo / manifest_rel, _valid_perf_manifest())

            changed = repo / "changed.txt"
            body = repo / "body.txt"

            # 1. Unbundled standalone driver microchange rejected.
            changed.write_text("src/imagination/vulkan/foo.c\n", encoding="utf-8")
            body.write_text("Minor driver tweak.\n", encoding="utf-8")
            rej = wg.admit_pr(changed_files_path=changed, pr_body_path=body, labels_arg="[]", repo_root=repo)
            self.assertFalse(rej["ok"])
            self.assertEqual(rej["status"], "rejected")
            self.assertEqual(rej["reason"], "standalone_microchange_rejected")

            # 2. Valid Wave-Manifest trailer admits driver PR (via CLI too).
            body.write_text(f"Bundled optimization wave.\n\nWave-Manifest: {manifest_rel}\n", encoding="utf-8")
            adm_manifest = wg.admit_pr(changed_files_path=changed, pr_body_path=body, labels_arg="", repo_root=repo)
            self.assertTrue(adm_manifest["ok"])
            self.assertEqual(adm_manifest["reason"], "wave_manifest_admitted")

            val_cli = subprocess.run(
                [sys.executable, str(WAVE_GATE_PATH), "validate-manifest", "--manifest", str(repo / manifest_rel), "--json"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(val_cli.returncode, 0, val_cli.stderr)
            self.assertTrue(json.loads(val_cli.stdout)["ok"])

            pr_cli = subprocess.run(
                [
                    sys.executable,
                    str(WAVE_GATE_PATH),
                    "admit-pr",
                    "--changed-files",
                    str(changed),
                    "--pr-body-file",
                    str(body),
                    "--labels",
                    "[]",
                    "--repo-root",
                    str(repo),
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(pr_cli.returncode, 0, pr_cli.stderr)
            self.assertEqual(json.loads(pr_cli.stdout)["reason"], "wave_manifest_admitted")

            # 3. Path traversal in Wave-Manifest rejected.
            body.write_text("Wave-Manifest: ../outside.json\n", encoding="utf-8")
            rej_trav = wg.admit_pr(changed_files_path=changed, pr_body_path=body, labels_arg="", repo_root=repo)
            self.assertFalse(rej_trav["ok"])
            self.assertEqual(rej_trav["reason"], "standalone_microchange_rejected")

            # 4. Changed docs/freepvr/waves/*.json in PR diff admits driver PR.
            changed.write_text(f"src/compiler/nir/nir_opt.c\n{manifest_rel}\n", encoding="utf-8")
            body.write_text("Includes wave manifest in PR.\n", encoding="utf-8")
            adm_diff = wg.admit_pr(changed_files_path=changed, pr_body_path=body, labels_arg="[]", repo_root=repo)
            self.assertTrue(adm_diff["ok"])

            # 5. independent-delivery label requires Independent-Delivery-Justification.
            changed.write_text("src/vulkan/runtime/vk_sync.c\n", encoding="utf-8")
            body.write_text("No justification line.\n", encoding="utf-8")
            rej_ind = wg.admit_pr(
                changed_files_path=changed, pr_body_path=body, labels_arg="independent-delivery", repo_root=repo
            )
            self.assertFalse(rej_ind["ok"])
            body.write_text("Independent-Delivery-Justification: Isolated WSI bugfix.\n", encoding="utf-8")
            adm_ind = wg.admit_pr(
                changed_files_path=changed, pr_body_path=body, labels_arg="independent-delivery", repo_root=repo
            )
            self.assertTrue(adm_ind["ok"])
            self.assertEqual(adm_ind["reason"], "independent_delivery_admitted")

            # 6. harness-only rejects non-test driver file, accepts tests/.
            rej_harness = wg.admit_pr(
                changed_files_path=changed, pr_body_path=body, labels_arg="harness-only", repo_root=repo
            )
            self.assertFalse(rej_harness["ok"])
            changed.write_text("src/imagination/tests/pco_test.c\n", encoding="utf-8")
            adm_harness = wg.admit_pr(
                changed_files_path=changed, pr_body_path=body, labels_arg="harness-only", repo_root=repo
            )
            self.assertTrue(adm_harness["ok"])

            # 7. Non-driver PR exemption.
            changed.write_text("docs/freepvr/WAVE_POLICY.md\n.github/workflows/freepvr-android.yml\n", encoding="utf-8")
            body.write_text("Docs update.\n", encoding="utf-8")
            non_drv = wg.admit_pr(changed_files_path=changed, pr_body_path=body, labels_arg="[]", repo_root=repo)
            self.assertTrue(non_drv["ok"])
            self.assertEqual(non_drv["reason"], "non_driver_change")

            # 8. Manifest schema negative tests:
            # 8a. > 10 hypotheses
            too_many = _valid_perf_manifest()
            too_many["hypotheses"] = [
                {
                    "id": f"h{i}",
                    "title": f"Hyp {i}",
                    "change_ref": "src/imagination/pco/a.c",
                    "attribution": "attr",
                    "independent": True,
                }
                for i in range(11)
            ]
            with self.assertRaises(wg.WaveGateError):
                wg.validate_manifest_data(too_many)

            # 8b. Missing rollback path
            no_rb = _valid_perf_manifest()
            no_rb["rollback_path"] = {"steps": ["step 1"]}
            with self.assertRaises(wg.WaveGateError):
                wg.validate_manifest_data(no_rb)

            # 8c. Duplicate JSON keys
            dup_json = '{"schema":"freesilicon.freepvr.wave-manifest.v1","schema":"freesilicon.freepvr.wave-manifest.v1"}'
            with self.assertRaises(wg.WaveGateError):
                wg.strict_loads_object(dup_json)

            # 8d. NaN / Inf rejected
            for bad_const in ("NaN", "Infinity", "-Infinity"):
                bad_num = copy.deepcopy(_valid_perf_manifest())
                raw = json.dumps(bad_num).replace("18.4", bad_const)
                with self.assertRaises(wg.WaveGateError):
                    wg.strict_loads_object(raw)

            # 8e. Unknown top-level field rejected
            unknown_top = _valid_perf_manifest()
            unknown_top["unexpected_extra"] = 123
            with self.assertRaises(wg.WaveGateError):
                wg.validate_manifest_data(unknown_top)

            # 8f. Bandwidth/code-size-only evidence lacking limiting_frame_component or matched median/tail
            bw_only = _valid_perf_manifest()
            bw_only["frame_budget_evidence"] = {
                "bandwidth_gbps": 38.2,
                "code_size_bytes": 4096,
                "silicon_profile": "powervr-dxt-48-1536-android35",
                "thermal_state": {"baseline": "35c", "candidate": "35c", "matched": True},
                "correctness": {"status": "pass", "regressions": 0},
                "lockups": {"baseline_count": 0, "candidate_count": 0},
            }
            with self.assertRaises(wg.WaveGateError):
                wg.validate_manifest_data(bw_only)

            no_ft = _valid_perf_manifest()
            del no_ft["frame_budget_evidence"]["matched_frame_time_ms"]
            with self.assertRaises(wg.WaveGateError):
                wg.validate_manifest_data(no_ft)

            # 8g. Malformed optional emergency fields on non-emergency manifest rejected.
            bad_opt_vlf = _valid_perf_manifest()
            bad_opt_vlf["validated_lockup_fix"] = "GARBAGE"
            with self.assertRaises(wg.WaveGateError):
                wg.validate_manifest_data(bad_opt_vlf)

            bad_opt_ha = _valid_perf_manifest()
            bad_opt_ha["human_approval"] = {"approver": ""}
            with self.assertRaises(wg.WaveGateError):
                wg.validate_manifest_data(bad_opt_ha)

    # (e) parse-github-releases + format-release-footer roundtrip.
    def test_e_parse_github_releases_and_footer_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            em_admission = {
                "ok": True,
                "status": "admitted",
                "candidate_id": "999111",
                "wave_id": "wave-em-99",
                "kind": "emergency",
                "published_at_utc": "2026-12-31T14:30:00Z",
                "counted_toward_ordinary_24h_cap": False,
                "human_approval_ref": "ISSUE-421",
                "superseded_run_ids": [888111],
            }
            adm_path = _write_json(tmp / "adm.json", em_admission)
            footer_path = tmp / "footer.md"
            footer = wg.format_release_footer(adm_path, footer_path)
            self.assertIn("<!-- freepvr-prerelease-meta:", footer)

            releases_payload = [
                {
                    "tag_name": "freepvr-android-1111aaaa",
                    "prerelease": True,
                    "draft": False,
                    "published_at": "2026-12-31T10:00:00Z",
                    "body": "Legacy untagged experimental prerelease.",
                },
                {
                    "tag_name": "freepvr-android-2222bbbb",
                    "prerelease": True,
                    "draft": False,
                    "published_at": "2026-12-31T14:30:00Z",
                    "body": f"Emergency lockup fix.\n\n{footer}",
                },
                {
                    "tag_name": "freepvr-v0.3.0",
                    "prerelease": False,
                    "draft": False,
                    "published_at": "2026-12-31T09:00:00Z",
                    "body": "Verified stable tag.",
                },
            ]
            rel_json = _write_json(tmp / "releases.json", releases_payload)
            out_hist = tmp / "history.json"
            parsed = wg.parse_github_releases(rel_json, out_hist)

            self.assertEqual(len(parsed["releases"]), 1)
            self.assertEqual(parsed["releases"][0]["id"], "freepvr-android-1111aaaa")
            self.assertEqual(parsed["releases"][0]["kind"], "ordinary")

            self.assertEqual(len(parsed["emergency_releases"]), 1)
            self.assertEqual(parsed["emergency_releases"][0]["wave_id"], "wave-em-99")
            self.assertFalse(parsed["emergency_releases"][0]["counted_toward_ordinary_24h_cap"])
            self.assertEqual(parsed["emergency_releases"][0]["superseded_run_ids"], [888111])

            # Confirm emergency release from GitHub Releases does not count toward ordinary 24h cap.
            perf_manifest = _write_json(tmp / "perf.json", _valid_perf_manifest())
            q_empty = _write_json(tmp / "queue.json", {"active": [], "ready": []})
            ord2 = wg.admit_prerelease(
                manifest_path=perf_manifest,
                history_path=out_hist,
                queue_path=q_empty,
                candidate_id="ord-second",
                now_utc="2026-12-31T15:00:00Z",
            )
            self.assertTrue(ord2["ok"])
            self.assertEqual(ord2["ordinary_count_24h"], 1)

            # Clock-skew & spoofed release hardening:
            # 1) Non-prerelease with spoofed meta tag is ignored;
            # 2) Emergency meta without human_approval_ref counts as ordinary;
            # 3) Authoritative rel.published_at wins over edited meta.published_at_utc;
            # 4) Braces inside human_approval_ref still parse cleanly;
            # 5) Future-skew timestamp (now + 2s) counts toward 24h cap!
            skew_releases = [
                {
                    "tag_name": "freepvr-stable-spoof",
                    "prerelease": False,
                    "draft": False,
                    "published_at": "2026-12-31T14:00:00Z",
                    "body": f"Stable release.\n<!-- freepvr-prerelease-meta: {json.dumps({'kind': 'ordinary', 'published_at_utc': '2026-12-31T14:00:00Z'})} -->",
                },
                {
                    "tag_name": "freepvr-android-no-ref",
                    "prerelease": True,
                    "draft": False,
                    "published_at": "2026-12-31T12:00:00Z",
                    "body": f"Missing approval ref.\n<!-- freepvr-prerelease-meta: {json.dumps({'kind': 'emergency', 'human_approval_ref': '', 'published_at_utc': '2020-01-01T00:00:00Z'})} -->",
                },
                {
                    "tag_name": "freepvr-android-future-skew",
                    "prerelease": True,
                    "draft": False,
                    "published_at": "2026-12-31T15:00:02Z",
                    "body": f"Future skew ordinary.\n<!-- freepvr-prerelease-meta: {json.dumps({'kind': 'ordinary', 'published_at_utc': '2020-01-01T00:00:00Z'})} -->",
                },
                {
                    "tag_name": "freepvr-android-brace-ref",
                    "prerelease": True,
                    "draft": False,
                    "published_at": "2026-12-31T14:50:00Z",
                    "body": f"Brace ref.\n<!-- freepvr-prerelease-meta: {json.dumps({'kind': 'emergency', 'human_approval_ref': 'ACK-{421}'})} -->",
                },
            ]
            skew_json = _write_json(tmp / "skew_releases.json", skew_releases)
            skew_hist = tmp / "skew_history.json"
            skew_parsed = wg.parse_github_releases(skew_json, skew_hist)
            self.assertEqual(len(skew_parsed["releases"]), 2)
            self.assertEqual(skew_parsed["releases"][0]["published_at_utc"], "2026-12-31T12:00:00Z")
            self.assertEqual(skew_parsed["releases"][1]["published_at_utc"], "2026-12-31T15:00:02Z")
            self.assertEqual(len(skew_parsed["emergency_releases"]), 1)
            self.assertEqual(skew_parsed["emergency_releases"][0]["human_approval_ref"], "ACK-{421}")

            skew_rej = wg.admit_prerelease(
                manifest_path=perf_manifest,
                history_path=skew_hist,
                queue_path=q_empty,
                candidate_id="ord-skew-blocked",
                now_utc="2026-12-31T15:00:00Z",
            )
            self.assertFalse(skew_rej["ok"])
            self.assertEqual(skew_rej["reason"], "rolling_24h_cap_exceeded")
            self.assertEqual(skew_rej["ordinary_count_24h"], 2)

            # Queue classification: ignore non-publishing dispatch runs (skipped publish job)
            # and classify a concurrency-parked 2nd publish run (workflow in_progress, publish waiting) as ready!
            runs_payload = [
                {
                    "id": 1001,
                    "event": "workflow_dispatch",
                    "status": "in_progress",
                    "created_at": "2026-12-31T14:50:00Z",
                    "jobs": [
                        {"name": "Android ARM64 API 35 LL-NDK ICD Build, Gates & Packaging", "status": "completed", "conclusion": "success"},
                        {"name": "FreePVR Prerelease Admission & Publish", "status": "completed", "conclusion": "skipped"},
                    ],
                },
                {
                    "id": 1002,
                    "event": "workflow_dispatch",
                    "status": "in_progress",
                    "created_at": "2026-12-31T14:52:00Z",
                    "jobs": [
                        {"name": "FreePVR Prerelease Admission & Publish", "status": "in_progress", "conclusion": None},
                    ],
                },
                {
                    "id": 1003,
                    "event": "workflow_dispatch",
                    "status": "in_progress",
                    "created_at": "2026-12-31T14:55:00Z",
                    "jobs": [
                        {"name": "FreePVR Prerelease Admission & Publish", "status": "waiting", "conclusion": None},
                    ],
                },
            ]
            runs_path = _write_json(tmp / "runs.json", runs_payload)
            q_out = tmp / "classified_queue.json"
            q_cli = subprocess.run(
                [
                    sys.executable,
                    str(WAVE_GATE_PATH),
                    "build-queue",
                    "--runs-json",
                    str(runs_path),
                    "--candidate-id",
                    "1004",
                    "--out",
                    str(q_out),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(q_cli.returncode, 0, q_cli.stderr)
            classified = json.loads(q_out.read_text(encoding="utf-8"))
            self.assertEqual([r["id"] for r in classified["active"]], [1002])
            self.assertEqual([r["id"] for r in classified["ready"]], [1003])

    # (f) Static workflow contract checks.
    def test_f_workflow_static_contracts(self) -> None:
        android_wf_path = REPO_ROOT / ".github" / "workflows" / "freepvr-android.yml"
        prov_wf_path = REPO_ROOT / ".github" / "workflows" / "freepvr-provenance-and-linux.yml"

        android_text = android_wf_path.read_text(encoding="utf-8")
        prov_text = prov_wf_path.read_text(encoding="utf-8")

        self.assertIn("  prerelease-publish:", android_text)
        self.assertIn("group: freepvr-prerelease-publish-serialized", android_text)
        self.assertIn("cancel-in-progress: false", android_text)
        self.assertIn("  pr-wave-admission:", android_text)
        self.assertIn("if: github.event_name == 'pull_request'", android_text)
        self.assertIn("python3 bin/test_freepvr_wave_gate.py", android_text)
        self.assertIn("python3 bin/test_freepvr_wave_gate.py", prov_text)
        self.assertIn("build-queue", android_text)
        self.assertIn("status=waiting", android_text)
        self.assertIn("--expected-target-sha", android_text)
        self.assertIn("--repo-root .", android_text)
        self.assertIn("git rev-parse --verify HEAD^2", android_text)
        self.assertIn('-L "${WAVE_MANIFEST}"', android_text)

        for expected_path in (
            "bin/freepvr-wave-gate.py",
            "bin/test_freepvr_wave_gate.py",
            "docs/freepvr/WAVE_POLICY.md",
            "docs/freepvr/wave-manifest.schema.json",
            "docs/freepvr/waves/*",
        ):
            self.assertIn(expected_path, android_text)

        # Ensure untrusted PR body/labels are never interpolated inside run: blocks.
        in_run_block = False
        run_indent = 0
        for line in android_text.splitlines():
            stripped = line.lstrip(" ")
            indent = len(line) - len(stripped)
            if stripped.startswith("run:"):
                in_run_block = True
                run_indent = indent
                self.assertNotIn("github.event.pull_request.body", stripped)
                self.assertNotIn("github.event.pull_request.labels", stripped)
                continue
            if in_run_block:
                if stripped and indent <= run_indent:
                    in_run_block = False
                else:
                    self.assertNotIn("github.event.pull_request.body", line)
                    self.assertNotIn("github.event.pull_request.labels", line)

        if yaml is not None:
            android_wf = yaml.safe_load(android_text)
            prov_wf = yaml.safe_load(prov_text)

            jobs = android_wf["jobs"]
            self.assertIn("prerelease-publish", jobs)
            pub = jobs["prerelease-publish"]
            self.assertEqual(pub["concurrency"]["group"], "freepvr-prerelease-publish-serialized")
            self.assertIs(pub["concurrency"]["cancel-in-progress"], False)
            self.assertIn("workflow_dispatch", str(pub["if"]))
            self.assertIn("publish_prerelease", str(pub["if"]))
            pub_checkout = next(s for s in pub["steps"] if s.get("uses", "").startswith("actions/checkout@"))
            self.assertEqual(pub_checkout["with"]["fetch-depth"], 0)

            self.assertIn("pr-wave-admission", jobs)
            pr_job = jobs["pr-wave-admission"]
            self.assertEqual(pr_job["if"], "github.event_name == 'pull_request'")
            for step in pr_job["steps"]:
                run_script = step.get("run", "")
                self.assertNotIn("github.event.pull_request.body", run_script)
                self.assertNotIn("github.event.pull_request.labels", run_script)

            feed_tests_run = "\n".join(s.get("run", "") for s in jobs["freepvr-feed-tests"]["steps"])
            self.assertIn("bin/test_freepvr_wave_gate.py", feed_tests_run)

            changes_run = "\n".join(s.get("run", "") for s in jobs["changes"]["steps"])
            for expected_path in (
                "bin/freepvr-wave-gate.py",
                "bin/test_freepvr_wave_gate.py",
                "docs/freepvr/WAVE_POLICY.md",
                "docs/freepvr/wave-manifest.schema.json",
                "docs/freepvr/waves/*",
            ):
                self.assertIn(expected_path, changes_run)

            prov_jobs = prov_wf["jobs"]
            self.assertIn("provenance-firewall", prov_jobs)
            self.assertNotIn("if", prov_jobs["provenance-firewall"])
            prov_run = "\n".join(s.get("run", "") for s in prov_jobs["provenance-firewall"]["steps"])
            self.assertIn("bin/test_freepvr_wave_gate.py", prov_run)

    # (g) Committed wave manifest target_sha ancestry binding (avoids SHA-1 fixed-point).
    def test_g_git_target_sha_ancestry_binding(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            repo = tmp / "repo"
            repo.mkdir()

            def _git(*args: str) -> str:
                proc = subprocess.run(
                    ["git", "-C", str(repo), *args],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                return proc.stdout.strip()

            _git("init")
            _git("config", "user.name", "FreePVR CI Test")
            _git("config", "user.email", "ci-test@freesilicon.invalid")

            drv_file = repo / "src" / "imagination" / "vulkan" / "pvr_wave.c"
            drv_file.parent.mkdir(parents=True, exist_ok=True)
            drv_file.write_text("int wave_v1(void) { return 1; }\n", encoding="utf-8")
            _git("add", "src/imagination/vulkan/pvr_wave.c")
            _git("commit", "-m", "driver commit X")
            sha_x = _git("rev-parse", "HEAD")

            # Commit wave manifest referencing target_sha=X strictly under docs/freepvr/waves/.
            manifest_rel = Path("docs/freepvr/waves/w1.json")
            manifest = _valid_perf_manifest("wave-git-01")
            manifest["target_sha"] = sha_x
            _write_json(repo / manifest_rel, manifest)
            _git("add", str(manifest_rel))
            _git("commit", "-m", "add wave manifest for X")
            sha_y = _git("rev-parse", "HEAD")

            history_path = _write_json(tmp / "history.json", {"releases": [], "emergency_releases": []})
            queue_path = _write_json(tmp / "queue.json", {"active": [], "ready": []})

            # Positive: X -> Y (only docs/freepvr/waves/ changed) must be admitted.
            adm_ok = wg.admit_prerelease(
                manifest_path=manifest_rel,
                history_path=history_path,
                queue_path=queue_path,
                candidate_id="git-ok",
                now_utc="2026-12-31T15:00:00Z",
                expected_target_sha=sha_y,
                repo_root=repo,
            )
            self.assertTrue(adm_ok["ok"], adm_ok)

            # Negative: modifying driver file after X (commit Y') must be rejected.
            drv_file.write_text("int wave_v1(void) { return 2; }\n", encoding="utf-8")
            _git("add", "src/imagination/vulkan/pvr_wave.c")
            _git("commit", "-m", "unmeasured driver tweak Y'")
            sha_y_prime = _git("rev-parse", "HEAD")

            adm_drv_changed = wg.admit_prerelease(
                manifest_path=manifest_rel,
                history_path=history_path,
                queue_path=queue_path,
                candidate_id="git-bad-drv",
                now_utc="2026-12-31T15:00:00Z",
                expected_target_sha=sha_y_prime,
                repo_root=repo,
            )
            self.assertFalse(adm_drv_changed["ok"])
            self.assertEqual(adm_drv_changed["reason"], "target_sha_mismatch")

            # Negative: unrelated / non-ancestor commit Z must be rejected.
            _git("checkout", "--orphan", "unrelated")
            _git("rm", "-rf", ".")
            (repo / "README.md").write_text("unrelated branch\n", encoding="utf-8")
            _git("add", "README.md")
            _git("commit", "-m", "unrelated Z")
            sha_z = _git("rev-parse", "HEAD")
            _git("checkout", "-f", sha_y)

            adm_non_anc = wg.admit_prerelease(
                manifest_path=manifest_rel,
                history_path=history_path,
                queue_path=queue_path,
                candidate_id="git-bad-anc",
                now_utc="2026-12-31T15:00:00Z",
                expected_target_sha=sha_z,
                repo_root=repo,
            )
            self.assertFalse(adm_non_anc["ok"])
            self.assertEqual(adm_non_anc["reason"], "target_sha_mismatch")


if __name__ == "__main__":
    unittest.main(verbosity=2)
