#!/usr/bin/env python3
# Copyright © 2026 FreeSilicon Contributors
# SPDX-License-Identifier: MIT
# Generated-by: LLM
"""Fail-closed FreePVR wave batching, manifest validation, and prerelease admission gate."""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import fcntl
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any, Iterator

WAVE_MANIFEST_SCHEMA = "freesilicon.freepvr.wave-manifest.v1"
PRERELEASE_META_SCHEMA = "freesilicon.freepvr.prerelease-meta.v1"

WAVE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
PRERELEASE_META_RE = re.compile(r"<!--\s*freepvr-prerelease-meta:\s*(\{[^\r\n]*\})\s*-->")

WAVE_MANIFEST_TRAILER_RE = re.compile(r"(?im)^\s*Wave-Manifest:\s*(.+?)\s*$")
INDEP_JUSTIFICATION_RE = re.compile(r"(?im)^\s*Independent-Delivery-Justification:\s*(.+?)\s*$")
EMERGENCY_APPROVAL_RE = re.compile(r"(?im)^\s*Emergency-Approval:\s*(.+?)\s*$")

ALLOWED_WAVE_KINDS = frozenset({"performance", "correctness", "emergency_lockup_fix"})
ALLOWED_TAIL_METRICS = frozenset({"p95", "p99"})
ALLOWED_MANIFEST_TOP_LEVEL_FIELDS = frozenset({
    "schema",
    "wave_id",
    "target_sha",
    "wave_kind",
    "hypotheses",
    "rollback_path",
    "frame_budget_evidence",
    "validated_lockup_fix",
    "human_approval",
})

DRIVER_PATH_PREFIXES = (
    "src/imagination/",
    "src/vulkan/",
    "src/compiler/",
)
ALLOWLISTED_BYPASS_LABELS = frozenset({
    "independent-delivery",
    "emergency-lockup-fix",
    "harness-only",
})

ORDINARY_ROLLING_24H_LIMIT = 2
MAX_ACTIVE_RUNS = 1
MAX_READY_RUNS = 1


class WaveGateError(ValueError):
    """Raised when wave manifest, PR admission, or prerelease gate validation fails."""


def _reject_non_finite(constant: str) -> Any:
    raise WaveGateError(f"non-finite JSON constant is prohibited: {constant}")


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise WaveGateError(f"duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def strict_loads_object(text: str, *, context: str = "JSON") -> dict[str, Any]:
    try:
        data = json.loads(
            text,
            object_pairs_hook=_no_duplicate_keys,
            parse_constant=_reject_non_finite,
        )
    except WaveGateError:
        raise
    except json.JSONDecodeError as exc:
        raise WaveGateError(f"invalid {context}: {exc}") from exc
    if not isinstance(data, dict):
        raise WaveGateError(f"{context} must be a JSON object")
    return data


def strict_load_object(path: Path, *, context: str | None = None) -> dict[str, Any]:
    label = context or str(path)
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise WaveGateError(f"failed to read {label}: {exc}") from exc
    return strict_loads_object(raw, context=label)


def strict_loads_any(text: str, *, context: str = "JSON") -> Any:
    try:
        return json.loads(
            text,
            object_pairs_hook=_no_duplicate_keys,
            parse_constant=_reject_non_finite,
        )
    except WaveGateError:
        raise
    except json.JSONDecodeError as exc:
        raise WaveGateError(f"invalid {context}: {exc}") from exc


def strict_loads_json_stream(text: str, *, context: str = "JSON") -> list[Any]:
    decoder = json.JSONDecoder(
        object_pairs_hook=_no_duplicate_keys,
        parse_constant=_reject_non_finite,
    )
    items: list[Any] = []
    idx = 0
    length = len(text)
    while idx < length:
        while idx < length and text[idx].isspace():
            idx += 1
        if idx >= length:
            break
        try:
            obj, next_idx = decoder.raw_decode(text, idx)
        except json.JSONDecodeError as exc:
            raise WaveGateError(f"invalid {context}: {exc}") from exc
        items.append(obj)
        idx = next_idx
    if not items:
        raise WaveGateError(f"{context} is empty")
    return items


def _require_non_empty_str(val: Any, field: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise WaveGateError(f"{field} must be a non-empty string")
    return val.strip()


def _require_strict_bool(val: Any, field: str, *, expected: bool | None = None) -> bool:
    if type(val) is not bool:
        raise WaveGateError(f"{field} must be a strict boolean")
    if expected is not None and val is not expected:
        raise WaveGateError(f"{field} must be {str(expected).lower()}")
    return val


def _require_strict_int(val: Any, field: str, *, minimum: int | None = None, exact: int | None = None) -> int:
    if type(val) is not int:
        raise WaveGateError(f"{field} must be an integer (booleans rejected)")
    if exact is not None and val != exact:
        raise WaveGateError(f"{field} must be exactly {exact} (got {val})")
    if minimum is not None and val < minimum:
        raise WaveGateError(f"{field} must be >= {minimum} (got {val})")
    return val


def _require_positive_finite_number(val: Any, field: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise WaveGateError(f"{field} must be a positive finite number")
    fval = float(val)
    if not math.isfinite(fval) or fval <= 0.0:
        raise WaveGateError(f"{field} must be a positive finite number")
    return fval


def parse_utc(ts: Any, *, field: str = "timestamp", require_utc_offset: bool = False) -> dt.datetime:
    if not isinstance(ts, str) or not ts.strip():
        raise WaveGateError(f"{field} must be a non-empty ISO-8601 timestamp string")
    raw = ts.strip()
    if "T" not in raw and "t" not in raw and " " not in raw:
        raise WaveGateError(f"{field} must include date and time: {ts!r}")
    norm = raw[:-1] + "+00:00" if raw.endswith(("Z", "z")) else raw
    try:
        parsed = dt.datetime.fromisoformat(norm)
    except ValueError as exc:
        raise WaveGateError(f"{field} is not valid ISO-8601: {ts!r}") from exc
    if parsed.tzinfo is None:
        raise WaveGateError(f"{field} must include an explicit UTC/timezone offset: {ts!r}")
    if require_utc_offset and parsed.utcoffset() != dt.timedelta(0):
        raise WaveGateError(f"{field} must use UTC offset (Z or +00:00): {ts!r}")
    return parsed.astimezone(dt.timezone.utc)


def format_utc(ts: dt.datetime) -> str:
    return ts.astimezone(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _validate_frame_budget_evidence(evidence: Any) -> None:
    if not isinstance(evidence, dict):
        raise WaveGateError("frame_budget_evidence must be an object")

    if "limiting_frame_component" not in evidence:
        raise WaveGateError(
            "frame_budget_evidence.limiting_frame_component is required "
            "(bandwidth/code-size/submit-stall-only evidence without limiting component is rejected)"
        )
    _require_non_empty_str(
        evidence.get("limiting_frame_component"),
        "frame_budget_evidence.limiting_frame_component",
    )
    _require_non_empty_str(
        evidence.get("silicon_profile"),
        "frame_budget_evidence.silicon_profile",
    )

    ft = evidence.get("matched_frame_time_ms")
    if not isinstance(ft, dict):
        raise WaveGateError(
            "frame_budget_evidence.matched_frame_time_ms is required "
            "(matched baseline/candidate median and tail frame times are mandatory)"
        )
    for key in ("baseline_median", "candidate_median", "baseline_tail", "candidate_tail"):
        _require_positive_finite_number(ft.get(key), f"frame_budget_evidence.matched_frame_time_ms.{key}")
    if "tail_metric" in ft and ft["tail_metric"] is not None:
        tm = ft["tail_metric"]
        if tm not in ALLOWED_TAIL_METRICS:
            raise WaveGateError(
                f"frame_budget_evidence.matched_frame_time_ms.tail_metric must be one of {sorted(ALLOWED_TAIL_METRICS)}"
            )

    thermal = evidence.get("thermal_state")
    if not isinstance(thermal, dict):
        raise WaveGateError("frame_budget_evidence.thermal_state must be an object")
    _require_non_empty_str(thermal.get("baseline"), "frame_budget_evidence.thermal_state.baseline")
    _require_non_empty_str(thermal.get("candidate"), "frame_budget_evidence.thermal_state.candidate")
    _require_strict_bool(thermal.get("matched"), "frame_budget_evidence.thermal_state.matched", expected=True)

    correctness = evidence.get("correctness")
    if not isinstance(correctness, dict):
        raise WaveGateError("frame_budget_evidence.correctness must be an object")
    if correctness.get("status") != "pass":
        raise WaveGateError("frame_budget_evidence.correctness.status must be 'pass'")
    _require_strict_int(correctness.get("regressions"), "frame_budget_evidence.correctness.regressions", exact=0)

    lockups = evidence.get("lockups")
    if not isinstance(lockups, dict):
        raise WaveGateError("frame_budget_evidence.lockups must be an object")
    base_lockups = _require_strict_int(lockups.get("baseline_count"), "frame_budget_evidence.lockups.baseline_count", minimum=0)
    cand_lockups = _require_strict_int(lockups.get("candidate_count"), "frame_budget_evidence.lockups.candidate_count", minimum=0)
    if cand_lockups > base_lockups:
        raise WaveGateError(
            f"frame_budget_evidence.lockups.candidate_count ({cand_lockups}) exceeds baseline_count ({base_lockups})"
        )


def _validate_lockup_fix(vlf: Any) -> None:
    if not isinstance(vlf, dict):
        raise WaveGateError("validated_lockup_fix must be an object")
    _require_strict_bool(vlf.get("repro_confirmed"), "validated_lockup_fix.repro_confirmed", expected=True)
    _require_strict_int(vlf.get("candidate_lockups"), "validated_lockup_fix.candidate_lockups", exact=0)
    _require_non_empty_str(vlf.get("summary"), "validated_lockup_fix.summary")


def _validate_human_approval(ha: Any) -> None:
    if not isinstance(ha, dict):
        raise WaveGateError("human_approval must be an object")
    _require_non_empty_str(ha.get("approver"), "human_approval.approver")
    parse_utc(ha.get("approved_at_utc"), field="human_approval.approved_at_utc", require_utc_offset=True)
    _require_non_empty_str(ha.get("reference"), "human_approval.reference")


def _validate_emergency_fields(manifest: dict[str, Any]) -> None:
    if manifest.get("validated_lockup_fix") is None:
        raise WaveGateError("validated_lockup_fix object is required for emergency_lockup_fix")
    _validate_lockup_fix(manifest.get("validated_lockup_fix"))

    if manifest.get("human_approval") is None:
        raise WaveGateError("human_approval object is required for emergency_lockup_fix")
    _validate_human_approval(manifest.get("human_approval"))


def validate_manifest_data(manifest: Any) -> dict[str, Any]:
    if not isinstance(manifest, dict):
        raise WaveGateError("manifest must be a JSON object")

    unknown = set(manifest.keys()) - ALLOWED_MANIFEST_TOP_LEVEL_FIELDS
    if unknown:
        raise WaveGateError(f"unknown top-level manifest field(s): {', '.join(sorted(unknown))}")

    if manifest.get("schema") != WAVE_MANIFEST_SCHEMA:
        raise WaveGateError(f"schema must be {WAVE_MANIFEST_SCHEMA!r}")

    wave_id = manifest.get("wave_id")
    if not isinstance(wave_id, str) or not WAVE_ID_RE.fullmatch(wave_id):
        raise WaveGateError("wave_id must match ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

    target_sha = manifest.get("target_sha")
    if not isinstance(target_sha, str) or not SHA40_RE.fullmatch(target_sha):
        raise WaveGateError("target_sha must be a 40-character lowercase hex commit SHA")

    wave_kind = manifest.get("wave_kind")
    if wave_kind not in ALLOWED_WAVE_KINDS:
        raise WaveGateError(f"wave_kind must be one of {sorted(ALLOWED_WAVE_KINDS)}")

    hypotheses = manifest.get("hypotheses")
    if not isinstance(hypotheses, list) or not (1 <= len(hypotheses) <= 10):
        raise WaveGateError("hypotheses must be a list of 1 to 10 items")

    seen_ids: set[str] = set()
    for idx, hyp in enumerate(hypotheses):
        prefix = f"hypotheses[{idx}]"
        if not isinstance(hyp, dict):
            raise WaveGateError(f"{prefix} must be an object")
        hid = _require_non_empty_str(hyp.get("id"), f"{prefix}.id")
        if hid in seen_ids:
            raise WaveGateError(f"duplicate hypothesis id: {hid!r}")
        seen_ids.add(hid)
        _require_non_empty_str(hyp.get("title"), f"{prefix}.title")
        _require_non_empty_str(hyp.get("change_ref"), f"{prefix}.change_ref")
        _require_non_empty_str(hyp.get("attribution"), f"{prefix}.attribution")
        _require_strict_bool(hyp.get("independent"), f"{prefix}.independent", expected=True)

    rollback = manifest.get("rollback_path")
    if not isinstance(rollback, dict):
        raise WaveGateError("rollback_path must be an object")
    prev_tag = rollback.get("previous_tag")
    rev_commit = rollback.get("revert_commit")
    if prev_tag is not None and not isinstance(prev_tag, str):
        raise WaveGateError("rollback_path.previous_tag must be a string")
    if rev_commit is not None and not isinstance(rev_commit, str):
        raise WaveGateError("rollback_path.revert_commit must be a string")
    has_prev = isinstance(prev_tag, str) and bool(prev_tag.strip())
    has_rev = isinstance(rev_commit, str) and bool(rev_commit.strip())
    if not (has_prev or has_rev):
        raise WaveGateError("rollback_path requires non-empty previous_tag or revert_commit")

    steps = rollback.get("steps")
    if not isinstance(steps, list) or not steps:
        raise WaveGateError("rollback_path.steps must be a non-empty list of strings")
    for idx, step in enumerate(steps):
        _require_non_empty_str(step, f"rollback_path.steps[{idx}]")

    fbe = manifest.get("frame_budget_evidence")
    if wave_kind == "performance":
        if fbe is None:
            raise WaveGateError("frame_budget_evidence is required when wave_kind == 'performance'")
        _validate_frame_budget_evidence(fbe)
    elif fbe is not None:
        _validate_frame_budget_evidence(fbe)

    if wave_kind == "emergency_lockup_fix":
        _validate_emergency_fields(manifest)
    else:
        if manifest.get("validated_lockup_fix") is not None:
            _validate_lockup_fix(manifest.get("validated_lockup_fix"))
        if manifest.get("human_approval") is not None:
            _validate_human_approval(manifest.get("human_approval"))

    return {
        "ok": True,
        "status": "valid",
        "schema": WAVE_MANIFEST_SCHEMA,
        "wave_id": wave_id,
        "target_sha": target_sha,
        "wave_kind": wave_kind,
        "hypotheses_count": len(hypotheses),
    }


def validate_manifest_file(manifest_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    manifest = strict_load_object(manifest_path, context=f"manifest {manifest_path}")
    summary = validate_manifest_data(manifest)
    return manifest, summary


def _normalize_repo_rel_path(raw_path: str) -> str:
    cleaned = raw_path.strip()
    if cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned


def _resolve_safe_repo_path(repo_root: Path, rel_path: str) -> Path:
    if not rel_path or rel_path.startswith("/") or "\\" in rel_path:
        raise WaveGateError(f"manifest path must be a relative POSIX path inside repo: {rel_path!r}")
    posix = PurePosixPath(rel_path)
    if posix.is_absolute() or ".." in posix.parts or "." in posix.parts:
        raise WaveGateError(f"unsafe relative path in Wave-Manifest reference: {rel_path!r}")
    root_resolved = repo_root.resolve()
    cur = root_resolved
    for part in posix.parts:
        cur = cur / part
        if cur.is_symlink():
            raise WaveGateError(f"symlink manifest path is prohibited: {rel_path!r}")
    candidate = cur.resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise WaveGateError(f"manifest path escapes repo root: {rel_path!r}") from exc
    if not candidate.is_file():
        raise WaveGateError(f"referenced wave manifest not found: {rel_path!r}")
    return candidate


def _parse_labels_arg(labels_arg: str) -> list[str]:
    text = labels_arg
    cand = Path(labels_arg)
    if cand.is_file():
        try:
            text = cand.read_text(encoding="utf-8")
        except OSError as exc:
            raise WaveGateError(f"failed to read labels file {cand}: {exc}") from exc

    stripped = text.strip()
    if not stripped:
        return []
    if stripped.startswith("["):
        parsed = strict_loads_any(stripped, context="labels JSON")
        if not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed):
            raise WaveGateError("labels JSON must be an array of strings")
        return [item.strip().lower() for item in parsed if item.strip()]

    return [part.strip().lower() for part in re.split(r"[,\n]+", stripped) if part.strip()]


def _is_harness_driver_path(rel_path: str) -> bool:
    posix = PurePosixPath(rel_path)
    parts = posix.parts
    name = posix.name
    if "tests" in parts or "test" in parts:
        return True
    if name.startswith(("test_", "tests_")):
        return True
    if "_test." in name or "-test." in name or name.endswith("_test"):
        return True
    return False


def admit_pr(
    *,
    changed_files_path: Path,
    pr_body_path: Path,
    labels_arg: str,
    repo_root: Path,
) -> dict[str, Any]:
    try:
        changed_raw = changed_files_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise WaveGateError(f"failed to read changed-files {changed_files_path}: {exc}") from exc
    try:
        pr_body = pr_body_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise WaveGateError(f"failed to read pr-body-file {pr_body_path}: {exc}") from exc

    changed_files = [_normalize_repo_rel_path(ln) for ln in changed_raw.splitlines() if ln.strip()]
    if not changed_files:
        return {
            "ok": False,
            "status": "rejected",
            "reason": "empty_changed_files",
            "detail": "changed-files list is empty; failing closed",
            "driver_files": [],
        }

    driver_files = [p for p in changed_files if p.startswith(DRIVER_PATH_PREFIXES)]
    if not driver_files:
        return {
            "ok": True,
            "status": "admitted",
            "reason": "non_driver_change",
            "driver_files": [],
            "changed_count": len(changed_files),
        }

    labels = _parse_labels_arg(labels_arg)
    label_set = set(labels)

    # 1. Check wave manifest via trailer or changed docs/freepvr/waves/*.json
    trailer_refs = [m.group(1).strip() for m in WAVE_MANIFEST_TRAILER_RE.finditer(pr_body) if m.group(1).strip()]
    changed_wave_manifests = [
        p
        for p in changed_files
        if p.startswith("docs/freepvr/waves/") and p.endswith(".json") and len(PurePosixPath(p).parts) == 4
    ]

    candidate_manifests: list[str] = []
    for ref in trailer_refs + changed_wave_manifests:
        norm = _normalize_repo_rel_path(ref)
        if norm not in candidate_manifests:
            candidate_manifests.append(norm)

    if candidate_manifests:
        validated_waves: list[dict[str, Any]] = []
        manifest_errors: list[str] = []
        for rel in candidate_manifests:
            try:
                mpath = _resolve_safe_repo_path(repo_root, rel)
                _, summary = validate_manifest_file(mpath)
                validated_waves.append({"path": rel, "wave_id": summary["wave_id"], "wave_kind": summary["wave_kind"]})
            except WaveGateError as exc:
                manifest_errors.append(f"{rel}: {exc}")
        if manifest_errors:
            return {
                "ok": False,
                "status": "rejected",
                "reason": "standalone_microchange_rejected",
                "detail": "wave manifest validation failed: " + "; ".join(manifest_errors),
                "driver_files": driver_files,
            }
        return {
            "ok": True,
            "status": "admitted",
            "reason": "wave_manifest_admitted",
            "manifests": validated_waves,
            "driver_files": driver_files,
        }

    # 2. Check explicit allowlisted exception labels
    matched_bypass = sorted(label_set & ALLOWLISTED_BYPASS_LABELS)
    rejection_notes: list[str] = []

    if "independent-delivery" in label_set:
        m = INDEP_JUSTIFICATION_RE.search(pr_body)
        if m and m.group(1).strip():
            return {
                "ok": True,
                "status": "admitted",
                "reason": "independent_delivery_admitted",
                "label": "independent-delivery",
                "justification": m.group(1).strip(),
                "driver_files": driver_files,
            }
        rejection_notes.append("label 'independent-delivery' requires non-empty 'Independent-Delivery-Justification:' line")

    if "emergency-lockup-fix" in label_set:
        m = EMERGENCY_APPROVAL_RE.search(pr_body)
        if m and m.group(1).strip():
            return {
                "ok": True,
                "status": "admitted",
                "reason": "emergency_lockup_fix_admitted",
                "label": "emergency-lockup-fix",
                "approval": m.group(1).strip(),
                "driver_files": driver_files,
            }
        rejection_notes.append("label 'emergency-lockup-fix' requires non-empty 'Emergency-Approval:' line")

    if "harness-only" in label_set:
        non_harness = [p for p in driver_files if not _is_harness_driver_path(p)]
        if not non_harness:
            return {
                "ok": True,
                "status": "admitted",
                "reason": "harness_only_admitted",
                "label": "harness-only",
                "driver_files": driver_files,
            }
        rejection_notes.append(
            f"label 'harness-only' rejected because non-harness driver files changed: {', '.join(non_harness)}"
        )

    if not matched_bypass:
        rejection_notes.append(
            "driver change requires Wave-Manifest reference, docs/freepvr/waves/*.json manifest, "
            "or allowlisted label with required PR body trailer"
        )

    return {
        "ok": False,
        "status": "rejected",
        "reason": "standalone_microchange_rejected",
        "detail": "; ".join(rejection_notes),
        "driver_files": driver_files,
        "labels": labels,
    }


@contextlib.contextmanager
def _exclusive_state_lock(lock_path: Path | None) -> Iterator[None]:
    if lock_path is None:
        yield
        return
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def atomic_write_json(path: Path, data: Any) -> None:
    atomic_write_text(path, json.dumps(data, indent=2, sort_keys=True) + "\n")


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        with contextlib.suppress(OSError):
            tmp_path.unlink()
        raise


def _parse_queue_entries(entries: Any, field: str, *, exclude_id: str) -> list[dict[str, Any]]:
    if not isinstance(entries, list):
        raise WaveGateError(f"queue.{field} must be a list")
    parsed: list[dict[str, Any]] = []
    for idx, item in enumerate(entries):
        if not isinstance(item, dict):
            raise WaveGateError(f"queue.{field}[{idx}] must be an object")
        raw_id = item.get("id")
        if raw_id is None or (isinstance(raw_id, bool)) or not str(raw_id).strip():
            raise WaveGateError(f"queue.{field}[{idx}].id must be non-empty")
        item_id = str(raw_id).strip()
        if item_id == exclude_id:
            continue
        created_at = item.get("created_at")
        created_dt = (
            parse_utc(created_at, field=f"queue.{field}[{idx}].created_at")
            if created_at is not None
            else dt.datetime.min.replace(tzinfo=dt.timezone.utc)
        )
        parsed.append({"id": raw_id, "id_str": item_id, "created_dt": created_dt})
    return parsed


def _verify_target_sha_binding(
    manifest_target: str,
    expected_target_sha: str,
    repo_root: Path | None,
) -> str | None:
    if manifest_target == expected_target_sha:
        return None
    if repo_root is None:
        return (
            f"manifest target_sha ({manifest_target}) does not match "
            f"expected target SHA ({expected_target_sha})"
        )

    try:
        anc_proc = subprocess.run(
            [
                "git",
                "-C",
                str(repo_root),
                "merge-base",
                "--is-ancestor",
                manifest_target,
                expected_target_sha,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        return f"failed to verify git ancestry for target_sha: {exc}"
    if anc_proc.returncode != 0:
        return (
            f"manifest target_sha ({manifest_target}) is not an ancestor of "
            f"expected target SHA ({expected_target_sha})"
        )

    try:
        diff_proc = subprocess.run(
            [
                "git",
                "-C",
                str(repo_root),
                "diff",
                "--no-renames",
                "--name-only",
                f"{manifest_target}..{expected_target_sha}",
                "--",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        return f"failed to diff {manifest_target}..{expected_target_sha}: {exc}"
    if diff_proc.returncode != 0:
        return (
            f"failed to diff {manifest_target}..{expected_target_sha}: "
            f"{diff_proc.stderr.strip()}"
        )

    changed = [ln.strip() for ln in diff_proc.stdout.splitlines() if ln.strip()]
    non_wave = [p for p in changed if not p.startswith("docs/freepvr/waves/")]
    if non_wave:
        return (
            f"non-wave paths changed between manifest target_sha ({manifest_target}) "
            f"and {expected_target_sha}: {', '.join(non_wave)}"
        )
    return None


def admit_prerelease(
    *,
    manifest_path: Path,
    history_path: Path,
    queue_path: Path,
    candidate_id: str,
    now_utc: str | None = None,
    emergency_bypass: bool = False,
    human_approval_ref: str = "",
    state_lock_path: Path | None = None,
    commit_history: bool = False,
    expected_target_sha: str | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    cand_id = _require_non_empty_str(candidate_id, "candidate_id")
    now_dt = parse_utc(now_utc, field="now_utc") if now_utc else dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
    now_iso = format_utc(now_dt)

    if expected_target_sha is not None and not SHA40_RE.fullmatch(expected_target_sha):
        return {
            "ok": False,
            "status": "rejected",
            "reason": "target_sha_mismatch",
            "detail": f"expected_target_sha must be a 40-char lowercase hex SHA (got {expected_target_sha!r})",
            "candidate_id": cand_id,
            "published_at_utc": now_iso,
        }

    with _exclusive_state_lock(state_lock_path):
        try:
            if repo_root is not None:
                resolved_manifest = _resolve_safe_repo_path(repo_root, manifest_path.as_posix())
            else:
                if manifest_path.is_symlink():
                    raise WaveGateError(f"symlink manifest path is prohibited: {manifest_path}")
                resolved_manifest = manifest_path
            manifest, _ = validate_manifest_file(resolved_manifest)
        except WaveGateError as exc:
            return {
                "ok": False,
                "status": "rejected",
                "reason": "invalid_manifest",
                "detail": str(exc),
                "candidate_id": cand_id,
                "published_at_utc": now_iso,
            }

        if expected_target_sha is not None:
            sha_err = _verify_target_sha_binding(manifest["target_sha"], expected_target_sha, repo_root)
            if sha_err is not None:
                return {
                    "ok": False,
                    "status": "rejected",
                    "reason": "target_sha_mismatch",
                    "detail": sha_err,
                    "candidate_id": cand_id,
                    "wave_id": manifest["wave_id"],
                    "published_at_utc": now_iso,
                }

        history = strict_load_object(history_path, context=f"history {history_path}")
        raw_releases = history.get("releases")
        if not isinstance(raw_releases, list):
            raise WaveGateError("history.releases must be a list")
        raw_emergency = history.get("emergency_releases", [])
        if not isinstance(raw_emergency, list):
            raise WaveGateError("history.emergency_releases must be a list")

        window_start = now_dt - dt.timedelta(hours=24)
        ordinary_count_24h = 0
        for idx, entry in enumerate(raw_releases):
            if not isinstance(entry, dict):
                raise WaveGateError(f"history.releases[{idx}] must be an object")
            kind = entry.get("kind", "ordinary")
            if kind != "ordinary":
                continue
            pub_dt = parse_utc(entry.get("published_at_utc"), field=f"history.releases[{idx}].published_at_utc")
            # Count any timestamp newer than now - 24h (including small positive clock skew)
            # so runner clock skew cannot bypass the rolling 24h ordinary cap.
            if pub_dt > window_start:
                ordinary_count_24h += 1

        queue = strict_load_object(queue_path, context=f"queue {queue_path}")
        active = _parse_queue_entries(queue.get("active", []), "active", exclude_id=cand_id)
        ready = _parse_queue_entries(queue.get("ready", []), "ready", exclude_id=cand_id)
        ready_sorted = sorted(ready, key=lambda item: (item["created_dt"], item["id_str"]))

        queue_state = {
            "active_count": len(active),
            "ready_count": len(ready_sorted),
            "active_ids": [item["id"] for item in active],
            "ready_ids": [item["id"] for item in ready_sorted],
            "max_active": MAX_ACTIVE_RUNS,
            "max_ready": MAX_READY_RUNS,
        }

        if len(active) > MAX_ACTIVE_RUNS:
            return {
                "ok": False,
                "status": "rejected",
                "reason": "active_queue_corrupted",
                "detail": f"expected at most {MAX_ACTIVE_RUNS} active run, found {len(active)}",
                "candidate_id": cand_id,
                "wave_id": manifest["wave_id"],
                "ordinary_count_24h": ordinary_count_24h,
                "queue_state": queue_state,
                "published_at_utc": now_iso,
            }

        approval_ref = human_approval_ref.strip()
        if emergency_bypass:
            manifest_ref = (
                manifest["human_approval"]["reference"].strip()
                if isinstance(manifest.get("human_approval"), dict)
                and isinstance(manifest["human_approval"].get("reference"), str)
                else ""
            )
            if (
                not approval_ref
                or manifest.get("wave_kind") != "emergency_lockup_fix"
                or approval_ref != manifest_ref
            ):
                return {
                    "ok": False,
                    "status": "rejected",
                    "reason": "invalid_emergency_bypass",
                    "detail": (
                        "emergency bypass requires non-empty --human-approval-ref matching "
                        "manifest.human_approval.reference and wave_kind == 'emergency_lockup_fix'"
                    ),
                    "candidate_id": cand_id,
                    "wave_id": manifest["wave_id"],
                    "ordinary_count_24h": ordinary_count_24h,
                    "queue_state": queue_state,
                    "published_at_utc": now_iso,
                }
            superseded_run_ids = [item["id"] for item in ready_sorted]
            record = {
                "id": cand_id,
                "wave_id": manifest["wave_id"],
                "published_at_utc": now_iso,
                "kind": "emergency",
                "human_approval_ref": approval_ref,
                "counted_toward_ordinary_24h_cap": False,
                "superseded_run_ids": superseded_run_ids,
            }
            if commit_history:
                updated = {
                    "releases": list(raw_releases),
                    "emergency_releases": [*raw_emergency, record],
                }
                atomic_write_json(history_path, updated)
            return {
                "ok": True,
                "status": "admitted",
                "reason": "emergency_bypass_admitted",
                "candidate_id": cand_id,
                "wave_id": manifest["wave_id"],
                "kind": "emergency",
                "human_approval_ref": approval_ref,
                "counted_toward_ordinary_24h_cap": False,
                "ordinary_count_24h": ordinary_count_24h,
                "ordinary_limit_24h": ORDINARY_ROLLING_24H_LIMIT,
                "published_at_utc": now_iso,
                "superseded_run_ids": superseded_run_ids,
                "queue_state": queue_state,
            }

        if ordinary_count_24h >= ORDINARY_ROLLING_24H_LIMIT:
            return {
                "ok": False,
                "status": "rejected",
                "reason": "rolling_24h_cap_exceeded",
                "detail": (
                    f"rolling 24h ordinary prerelease count ({ordinary_count_24h}) "
                    f"reached cap ({ORDINARY_ROLLING_24H_LIMIT})"
                ),
                "candidate_id": cand_id,
                "wave_id": manifest["wave_id"],
                "kind": "ordinary",
                "ordinary_count_24h": ordinary_count_24h,
                "ordinary_limit_24h": ORDINARY_ROLLING_24H_LIMIT,
                "queue_state": queue_state,
                "published_at_utc": now_iso,
            }

        if len(active) == MAX_ACTIVE_RUNS and len(ready_sorted) >= MAX_READY_RUNS:
            superseded_run_ids = [item["id"] for item in ready_sorted]
        elif len(active) == 0 and len(ready_sorted) >= (MAX_READY_RUNS + 1):
            superseded_run_ids = [item["id"] for item in ready_sorted[:-MAX_READY_RUNS]]
        else:
            superseded_run_ids = []

        record = {
            "id": cand_id,
            "wave_id": manifest["wave_id"],
            "published_at_utc": now_iso,
            "kind": "ordinary",
            "counted_toward_ordinary_24h_cap": True,
        }
        if commit_history:
            updated = {
                "releases": [*raw_releases, record],
                "emergency_releases": list(raw_emergency),
            }
            atomic_write_json(history_path, updated)

        return {
            "ok": True,
            "status": "admitted",
            "reason": "ordinary_prerelease_admitted",
            "candidate_id": cand_id,
            "wave_id": manifest["wave_id"],
            "kind": "ordinary",
            "counted_toward_ordinary_24h_cap": True,
            "ordinary_count_24h": ordinary_count_24h,
            "ordinary_limit_24h": ORDINARY_ROLLING_24H_LIMIT,
            "published_at_utc": now_iso,
            "superseded_run_ids": superseded_run_ids,
            "queue_state": queue_state,
        }


def parse_github_releases(releases_json_path: Path, out_path: Path) -> dict[str, Any]:
    try:
        raw = releases_json_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise WaveGateError(f"failed to read releases JSON {releases_json_path}: {exc}") from exc

    chunks = strict_loads_json_stream(raw, context=f"releases JSON {releases_json_path}")
    release_items: list[dict[str, Any]] = []
    for chunk in chunks:
        if isinstance(chunk, list):
            for elem in chunk:
                if isinstance(elem, list):
                    release_items.extend(elem)
                else:
                    release_items.append(elem)
        else:
            raise WaveGateError("GitHub releases payload must be a JSON array")

    releases: list[dict[str, Any]] = []
    emergency_releases: list[dict[str, Any]] = []

    for idx, rel in enumerate(release_items):
        if not isinstance(rel, dict):
            raise WaveGateError(f"releases[{idx}] must be a JSON object")
        if rel.get("draft") is True or rel.get("prerelease") is not True:
            continue

        tag = str(rel.get("tag_name") or "").strip()
        body = rel.get("body") or ""
        if not isinstance(body, str):
            raise WaveGateError(f"releases[{idx}].body must be a string")

        meta_match = PRERELEASE_META_RE.search(body)
        if meta_match is not None:
            meta = strict_loads_object(meta_match.group(1), context=f"releases[{idx}] prerelease meta")
            kind = meta.get("kind")
            if kind not in {"ordinary", "emergency"}:
                raise WaveGateError(f"releases[{idx}] prerelease meta has invalid kind: {kind!r}")
            pub_raw = rel.get("published_at") or rel.get("created_at") or meta.get("published_at_utc")
            pub_iso = format_utc(parse_utc(pub_raw, field=f"releases[{idx}].published_at"))
            entry_id = str(meta.get("id") or tag or rel.get("id") or f"release-{idx}")
            wave_id = str(meta.get("wave_id") or tag or entry_id)
            approval_ref = meta.get("human_approval_ref")
            has_approval_ref = isinstance(approval_ref, str) and bool(approval_ref.strip())
            if kind == "emergency" and has_approval_ref:
                emergency_releases.append({
                    "id": entry_id,
                    "wave_id": wave_id,
                    "published_at_utc": pub_iso,
                    "kind": "emergency",
                    "human_approval_ref": approval_ref.strip(),
                    "counted_toward_ordinary_24h_cap": False,
                    "superseded_run_ids": meta.get("superseded_run_ids") or [],
                })
            else:
                releases.append({
                    "id": entry_id,
                    "wave_id": wave_id,
                    "published_at_utc": pub_iso,
                    "kind": "ordinary",
                    "counted_toward_ordinary_24h_cap": True,
                })
            continue

        if tag.startswith("freepvr-android-"):
            pub_raw = rel.get("published_at") or rel.get("created_at")
            pub_iso = format_utc(parse_utc(pub_raw, field=f"releases[{idx}].published_at"))
            releases.append({
                "id": tag,
                "wave_id": tag,
                "published_at_utc": pub_iso,
                "kind": "ordinary",
                "counted_toward_ordinary_24h_cap": True,
            })

    result = {
        "releases": releases,
        "emergency_releases": emergency_releases,
    }
    atomic_write_json(out_path, result)
    return result


def classify_workflow_runs(
    runs_with_jobs: list[dict[str, Any]],
    *,
    candidate_id: str,
    publish_job_name: str = "FreePVR Prerelease Admission & Publish",
) -> dict[str, list[dict[str, Any]]]:
    """Classify workflow_dispatch runs into active and ready prerelease candidates.

    Only runs with a non-skipped, non-completed publish job count as prerelease
    candidates. Runs whose publish job is waiting/queued (including concurrency-
    parked publish runs whose workflow status is in_progress) map to ``ready``.
    """
    cand_id = str(candidate_id).strip()
    active: list[dict[str, Any]] = []
    ready: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for run in runs_with_jobs:
        if not isinstance(run, dict):
            raise WaveGateError("workflow run entry must be an object")
        raw_id = run.get("id")
        if raw_id is None or isinstance(raw_id, bool):
            continue
        rid_str = str(raw_id).strip()
        if not rid_str or rid_str == cand_id or rid_str in seen_ids:
            continue
        if run.get("event") != "workflow_dispatch":
            continue

        jobs = run.get("jobs")
        if not isinstance(jobs, list):
            raise WaveGateError(f"workflow run {rid_str} jobs must be a list")

        pub_job = next(
            (j for j in jobs if isinstance(j, dict) and j.get("name") == publish_job_name),
            None,
        )
        if pub_job is None:
            continue

        jstatus = str(pub_job.get("status") or "").strip()
        jconcl = pub_job.get("conclusion")
        if jstatus == "completed" or jconcl == "skipped":
            continue

        entry = {"id": raw_id, "created_at": run.get("created_at")}
        if jstatus == "in_progress":
            active.append(entry)
            seen_ids.add(rid_str)
        elif jstatus in {"queued", "waiting", "pending", "requested"}:
            ready.append(entry)
            seen_ids.add(rid_str)

    return {"active": active, "ready": ready}


def format_release_footer(admission_json_path: Path, out_path: Path) -> str:
    admission = strict_load_object(admission_json_path, context=f"admission JSON {admission_json_path}")
    if admission.get("status") != "admitted":
        raise WaveGateError("cannot format release footer for non-admitted prerelease decision")

    kind = admission.get("kind")
    if kind not in {"ordinary", "emergency"}:
        raise WaveGateError(f"admission.kind must be 'ordinary' or 'emergency' (got {kind!r})")

    meta = {
        "schema": PRERELEASE_META_SCHEMA,
        "id": _require_non_empty_str(admission.get("candidate_id"), "admission.candidate_id"),
        "wave_id": _require_non_empty_str(admission.get("wave_id"), "admission.wave_id"),
        "kind": kind,
        "published_at_utc": format_utc(parse_utc(admission.get("published_at_utc"), field="admission.published_at_utc")),
        "counted_toward_ordinary_24h_cap": kind == "ordinary",
        "human_approval_ref": admission.get("human_approval_ref"),
        "superseded_run_ids": admission.get("superseded_run_ids") or [],
    }
    compact = json.dumps(meta, sort_keys=True, separators=(",", ":"))
    footer = f"<!-- freepvr-prerelease-meta: {compact} -->\n"
    atomic_write_text(out_path, footer)
    return footer


def _emit(payload: dict[str, Any], *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        status = payload.get("status", "ok" if payload.get("ok") else "error")
        reason = payload.get("reason") or payload.get("wave_id") or ""
        detail = payload.get("detail") or payload.get("error") or ""
        msg = f"{status}: {reason}".strip(": ")
        if detail:
            msg = f"{msg} ({detail})"
        stream = sys.stdout if payload.get("ok") else sys.stderr
        print(msg, file=stream)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="FreePVR wave batching and prerelease admission gate")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_val = sub.add_parser("validate-manifest", help="Validate a freesilicon.freepvr.wave-manifest.v1 JSON file")
    p_val.add_argument("--manifest", type=Path, required=True)
    p_val.add_argument("--json", action="store_true", dest="as_json")

    p_pr = sub.add_parser("admit-pr", help="Check whether a PR satisfies wave batching or exception gates")
    p_pr.add_argument("--changed-files", type=Path, required=True)
    p_pr.add_argument("--pr-body-file", type=Path, required=True)
    p_pr.add_argument("--labels", required=True)
    p_pr.add_argument("--repo-root", type=Path, default=Path("."))
    p_pr.add_argument("--json", action="store_true", dest="as_json")

    p_pre = sub.add_parser("admit-prerelease", help="Enforce rolling 24h cap, queue cap, and emergency bypass")
    p_pre.add_argument("--manifest", type=Path, required=True)
    p_pre.add_argument("--history-json", type=Path, required=True)
    p_pre.add_argument("--queue-json", type=Path, required=True)
    p_pre.add_argument("--candidate-id", required=True)
    p_pre.add_argument("--now-utc", default=None)
    p_pre.add_argument("--emergency-bypass", action="store_true")
    p_pre.add_argument("--human-approval-ref", default="")
    p_pre.add_argument("--state-lock", type=Path, default=None)
    p_pre.add_argument("--commit-history", action="store_true")
    p_pre.add_argument("--expected-target-sha", default=None)
    p_pre.add_argument("--repo-root", type=Path, default=None)
    p_pre.add_argument("--json", action="store_true", dest="as_json")

    p_parse = sub.add_parser("parse-github-releases", help="Convert GitHub Releases API JSON into wave gate history")
    p_parse.add_argument("--releases-json", type=Path, required=True)
    p_parse.add_argument("--out", type=Path, required=True)

    p_queue = sub.add_parser("build-queue", help="Classify workflow_dispatch runs with jobs into active/ready queue JSON")
    p_queue.add_argument("--runs-json", type=Path, required=True)
    p_queue.add_argument("--candidate-id", required=True)
    p_queue.add_argument("--out", type=Path, required=True)

    p_footer = sub.add_parser("format-release-footer", help="Emit HTML comment metadata footer from admission JSON")
    p_footer.add_argument("--admission-json", type=Path, required=True)
    p_footer.add_argument("--out", type=Path, required=True)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    as_json = bool(getattr(args, "as_json", False))

    try:
        if args.cmd == "validate-manifest":
            _, summary = validate_manifest_file(args.manifest)
            _emit(summary, as_json=as_json)
            return 0

        if args.cmd == "admit-pr":
            res = admit_pr(
                changed_files_path=args.changed_files,
                pr_body_path=args.pr_body_file,
                labels_arg=args.labels,
                repo_root=args.repo_root,
            )
            _emit(res, as_json=as_json)
            return 0 if res.get("ok") else 1

        if args.cmd == "admit-prerelease":
            res = admit_prerelease(
                manifest_path=args.manifest,
                history_path=args.history_json,
                queue_path=args.queue_json,
                candidate_id=args.candidate_id,
                now_utc=args.now_utc,
                emergency_bypass=args.emergency_bypass,
                human_approval_ref=args.human_approval_ref,
                state_lock_path=args.state_lock,
                commit_history=args.commit_history,
                expected_target_sha=args.expected_target_sha,
                repo_root=args.repo_root,
            )
            _emit(res, as_json=as_json)
            return 0 if res.get("ok") else 1

        if args.cmd == "build-queue":
            raw_runs = args.runs_json.read_text(encoding="utf-8")
            parsed_runs = strict_loads_any(raw_runs, context=f"runs JSON {args.runs_json}")
            if not isinstance(parsed_runs, list):
                raise WaveGateError("runs JSON must be a list of workflow run objects with jobs")
            queue = classify_workflow_runs(parsed_runs, candidate_id=args.candidate_id)
            atomic_write_json(args.out, queue)
            print(json.dumps({
                "ok": True,
                "active": len(queue["active"]),
                "ready": len(queue["ready"]),
                "out": str(args.out),
            }, sort_keys=True))
            return 0

        if args.cmd == "parse-github-releases":
            res = parse_github_releases(args.releases_json, args.out)
            print(json.dumps({
                "ok": True,
                "releases": len(res["releases"]),
                "emergency_releases": len(res["emergency_releases"]),
                "out": str(args.out),
            }, sort_keys=True))
            return 0

        if args.cmd == "format-release-footer":
            format_release_footer(args.admission_json, args.out)
            print(json.dumps({"ok": True, "out": str(args.out)}, sort_keys=True))
            return 0

    except WaveGateError as exc:
        err_payload = {"ok": False, "status": "rejected", "error": str(exc)}
        _emit(err_payload, as_json=as_json)
        return 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
