#!/usr/bin/env python3
"""Canonical FreePVR static driver feed, profile, and matrix verifier/tooling.

Generated-by: LLM
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import fnmatch
import hashlib
import json
import os
import posixpath
import stat
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

ALLOWED_CHANNELS = {"experimental", "stable"}
ALLOWED_MATRIX_STATUSES = {
    "d3d11_init_abort",
    "intro_rendered_not_playable",
    "playable_qualified",
    "compute_qualified",
    "failed",
}
ALLOWED_PROFILE_SETTINGS = {
    "bcnEmulation",
    "minImageCount",
    "presentMode",
    "preserveDeviceIdentity",
}
ALLOWED_PRESENT_MODES = {"fifo", "mailbox", "immediate"}
ED25519_PKCS8_PREFIX = bytes.fromhex("302e020100300506032b657004220420")
ED25519_SPKI_PREFIX = bytes.fromhex("302a300506032b6570032100")


class FeedError(ValueError):
    """Raised when feed, profile, matrix, archive, or signature validation fails."""


def canonical_json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def parse_utc(ts: str) -> dt.datetime:
    if not isinstance(ts, str) or not ts:
        raise FeedError("timestamp must be a non-empty ISO-8601 string")
    norm = ts[:-1] + "+00:00" if ts.endswith("Z") else ts
    try:
        parsed = dt.datetime.fromisoformat(norm)
    except ValueError as exc:
        raise FeedError(f"invalid ISO-8601 timestamp: {ts}") from exc
    if parsed.tzinfo is None:
        raise FeedError(f"timestamp missing timezone: {ts}")
    return parsed.astimezone(dt.timezone.utc)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FeedError(f"failed to read JSON {path}: {exc}") from exc


def _ed25519_backend():
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import (
            Ed25519PrivateKey,
            Ed25519PublicKey,
        )
        from cryptography.hazmat.primitives.serialization import (
            Encoding,
            NoEncryption,
            PrivateFormat,
            PublicFormat,
            load_pem_private_key,
        )

        return (
            "cryptography",
            (
                Ed25519PrivateKey,
                Ed25519PublicKey,
                Encoding,
                NoEncryption,
                PrivateFormat,
                PublicFormat,
                load_pem_private_key,
            ),
        )
    except ImportError:
        return ("openssl", None)


def _ed25519_sign_raw(pem_path: Path, message: bytes) -> bytes:
    mode, crypto = _ed25519_backend()
    if mode == "cryptography":
        _, _, _, _, _, _, load_pem_private_key = crypto
        priv = load_pem_private_key(pem_path.read_bytes(), password=None)
        return priv.sign(message)
    with tempfile.NamedTemporaryFile() as msg_f:
        msg_f.write(message)
        msg_f.flush()
        proc = subprocess.run(
            ["openssl", "pkeyutl", "-sign", "-inkey", str(pem_path), "-rawin", "-in", msg_f.name],
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0 or len(proc.stdout) != 64:
            raise FeedError(f"openssl Ed25519 sign failed: {proc.stderr.decode('utf-8', 'replace')}")
        return proc.stdout


def _ed25519_verify_raw(pub_bytes: bytes, signature: bytes, message: bytes) -> bool:
    if len(pub_bytes) != 32 or len(signature) != 64:
        return False
    mode, crypto = _ed25519_backend()
    if mode == "cryptography":
        _, Ed25519PublicKey, *_ = crypto
        try:
            Ed25519PublicKey.from_public_bytes(pub_bytes).verify(signature, message)
            return True
        except Exception:
            return False
    with tempfile.NamedTemporaryFile(suffix=".der") as pub_f, tempfile.NamedTemporaryFile() as sig_f, tempfile.NamedTemporaryFile() as msg_f:
        pub_f.write(ED25519_SPKI_PREFIX + pub_bytes)
        pub_f.flush()
        sig_f.write(signature)
        sig_f.flush()
        msg_f.write(message)
        msg_f.flush()
        proc = subprocess.run(
            [
                "openssl",
                "pkeyutl",
                "-verify",
                "-pubin",
                "-keyform",
                "DER",
                "-inkey",
                pub_f.name,
                "-sigfile",
                sig_f.name,
                "-rawin",
                "-in",
                msg_f.name,
            ],
            capture_output=True,
            check=False,
        )
        return proc.returncode == 0


def _pub_from_pem(pem_path: Path) -> bytes:
    mode, crypto = _ed25519_backend()
    if mode == "cryptography":
        _, _, Encoding, _, _, PublicFormat, load_pem_private_key = crypto
        priv = load_pem_private_key(pem_path.read_bytes(), password=None)
        return priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    proc = subprocess.run(
        ["openssl", "pkey", "-in", str(pem_path), "-pubout", "-outform", "DER"],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.startswith(ED25519_SPKI_PREFIX):
        raise FeedError(f"failed to derive Ed25519 public key: {proc.stderr.decode('utf-8', 'replace')}")
    pub = proc.stdout[len(ED25519_SPKI_PREFIX) :]
    if len(pub) != 32:
        raise FeedError("unexpected Ed25519 public key length")
    return pub


def write_minisign_pubkey(pem_path: Path, pub_out: Path, key_id: bytes | None = None) -> bytes:
    pub_raw = _pub_from_pem(pem_path)
    kid = key_id if key_id is not None else hashlib.blake2b(pub_raw, digest_size=8).digest()
    blob = base64.b64encode(b"Ed" + kid + pub_raw).decode("ascii")
    pub_out.write_text(f"untrusted comment: freepvr feed public key\n{blob}\n", encoding="utf-8")
    return kid


def parse_minisign_pubkey(pub_path: Path) -> tuple[bytes, bytes]:
    lines = pub_path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 2 or not lines[0].startswith("untrusted comment:"):
        raise FeedError(f"invalid minisign pubkey format: {pub_path}")
    try:
        raw = base64.b64decode(lines[1].strip(), validate=True)
    except Exception as exc:
        raise FeedError(f"invalid base64 in minisign pubkey: {exc}") from exc
    if len(raw) != 42 or raw[:2] != b"Ed":
        raise FeedError("minisign pubkey must be 42-byte Ed25519 key")
    return raw[2:10], raw[10:42]


def sign_minisign_file(pem_path: Path, target_path: Path, sig_out: Path, trusted_comment: str | None = None) -> None:
    resolved_key = pem_path.resolve()
    git_check = subprocess.run(
        ["git", "-C", str(resolved_key.parent), "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
        check=False,
    )
    if git_check.returncode == 0:
        raise FeedError(f"refusing to sign with secret key inside git repository: {resolved_key}")

    mode = stat.S_IMODE(resolved_key.stat().st_mode)
    if mode & 0o077:
        raise FeedError(f"secret key {resolved_key} must have permissions 0600 or 0400 (got {oct(mode)})")

    pub_raw = _pub_from_pem(resolved_key)
    key_id = hashlib.blake2b(pub_raw, digest_size=8).digest()
    digest = hashlib.blake2b(target_path.read_bytes(), digest_size=64).digest()
    sig = _ed25519_sign_raw(resolved_key, digest)
    if trusted_comment is None:
        ts = int(dt.datetime.now(dt.timezone.utc).timestamp())
        trusted_comment = f"timestamp:{ts}\tfile:{target_path.name}"
    global_sig = _ed25519_sign_raw(resolved_key, sig + trusted_comment.encode("utf-8"))

    lines = [
        "untrusted comment: freepvr offline feed signature",
        base64.b64encode(b"ED" + key_id + sig).decode("ascii"),
        f"trusted comment: {trusted_comment}",
        base64.b64encode(global_sig).decode("ascii"),
    ]
    sig_out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify_minisign_file(pub_path: Path, sig_path: Path, target_path: Path) -> None:
    pub_kid, pub_raw = parse_minisign_pubkey(pub_path)
    lines = sig_path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 4 or not lines[0].startswith("untrusted comment:") or not lines[2].startswith("trusted comment: "):
        raise FeedError(f"invalid minisig format: {sig_path}")
    try:
        sig_blob = base64.b64decode(lines[1].strip(), validate=True)
        global_sig = base64.b64decode(lines[3].strip(), validate=True)
    except Exception as exc:
        raise FeedError(f"invalid base64 in minisig: {exc}") from exc

    if len(sig_blob) != 74 or sig_blob[:2] != b"ED":
        raise FeedError("minisig must use prehashed Ed25519 ('ED') 74-byte payload")
    sig_kid = sig_blob[2:10]
    sig = sig_blob[10:74]
    if sig_kid != pub_kid:
        raise FeedError("minisig key ID does not match pinned public key")

    digest = hashlib.blake2b(target_path.read_bytes(), digest_size=64).digest()
    if not _ed25519_verify_raw(pub_raw, sig, digest):
        raise FeedError("minisig payload signature verification failed")

    trusted_body = lines[2][len("trusted comment: ") :].encode("utf-8")
    if not _ed25519_verify_raw(pub_raw, global_sig, sig + trusted_body):
        raise FeedError("minisig trusted comment global signature verification failed")


def validate_selector(selector: Any, context: str) -> None:
    if not isinstance(selector, dict):
        raise FeedError(f"{context}: selector must be an object")
    for key in selector:
        if "devicename" in key.lower():
            raise FeedError(f"{context}: forbidden selector key '{key}' (deviceName matching is prohibited)")

    if selector.get("abi") != "arm64-v8a":
        raise FeedError(f"{context}: abi must be 'arm64-v8a'")
    min_api = selector.get("minApi")
    if not isinstance(min_api, int) or isinstance(min_api, bool) or min_api < 35:
        raise FeedError(f"{context}: minApi must be integer >= 35")
    if selector.get("pageSizeBytes") != 16384:
        raise FeedError(f"{context}: pageSizeBytes must be 16384")
    for req_list in ("socModels", "buildFingerprintPatterns", "stockDdkVersions"):
        val = selector.get(req_list)
        if not isinstance(val, list) or not val or not all(isinstance(x, str) and x for x in val):
            raise FeedError(f"{context}: {req_list} must be a non-empty list of strings")


def validate_stable_qualification(rel: dict[str, Any], matrix_by_id: dict[str, dict[str, Any]]) -> None:
    qual = rel.get("stableQualification")
    rid = rel.get("releaseId", "<unknown>")
    if not isinstance(qual, dict):
        raise FeedError(f"{rid}: stable channel requires stableQualification object")
    if qual.get("swapchainRecreations", 0) < 100 or qual.get("swapchainFailures", 1) != 0:
        raise FeedError(f"{rid}: stable requires >= 100 zero-failure swapchain recreations")
    if qual.get("coldStarts", 0) < 3 or qual.get("playableMinutes", 0) < 30 or qual.get("gameplayFailures", 1) != 0:
        raise FeedError(f"{rid}: stable requires >= 3 cold starts of >= 30 playable minutes with 0 failures")
    if not qual.get("deqpSubset") or qual.get("deqpCrashes", 1) != 0 or qual.get("deqpPassed", 0) < 1:
        raise FeedError(f"{rid}: stable requires pinned dEQP subset with >= 1 pass and 0 crashes")
    if qual.get("bcnVerified") is not True or qual.get("rollbackVerified") is not True or qual.get("revocationDrillPassed") is not True:
        raise FeedError(f"{rid}: stable requires bcnVerified, rollbackVerified, and revocationDrillPassed")

    refs = rel.get("verifiedCompatibilityRefs") or []
    if not any(matrix_by_id.get(ref, {}).get("status") == "playable_qualified" for ref in refs):
        raise FeedError(f"{rid}: stable requires at least one playable_qualified matrix reference")


def validate_matrix(matrix: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(matrix, dict) or matrix.get("schemaVersion") != 1:
        raise FeedError("matrix.json schemaVersion must be 1")
    entries = matrix.get("entries")
    if not isinstance(entries, list) or not entries:
        raise FeedError("matrix.json entries must be a non-empty list")
    by_id: dict[str, dict[str, Any]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise FeedError("matrix entry must be an object")
        eid = entry.get("entryId")
        if not isinstance(eid, str) or not eid or eid in by_id:
            raise FeedError(f"invalid or duplicate matrix entryId: {eid!r}")
        if entry.get("status") not in ALLOWED_MATRIX_STATUSES:
            raise FeedError(f"{eid}: invalid matrix status {entry.get('status')!r}")
        by_id[eid] = entry
    return by_id


def validate_profiles(profiles_doc: Any, release_ids: set[str]) -> dict[str, dict[str, Any]]:
    if not isinstance(profiles_doc, dict) or profiles_doc.get("schemaVersion") != 1:
        raise FeedError("profiles.json schemaVersion must be 1")
    profiles = profiles_doc.get("profiles")
    if not isinstance(profiles, list):
        raise FeedError("profiles.json profiles must be a list")
    by_id: dict[str, dict[str, Any]] = {}
    for prof in profiles:
        if not isinstance(prof, dict):
            raise FeedError("profile entry must be an object")
        pid = prof.get("profileId")
        if not isinstance(pid, str) or not pid or pid in by_id:
            raise FeedError(f"invalid or duplicate profileId: {pid!r}")
        if prof.get("restoreOnExit") is not True:
            raise FeedError(f"{pid}: restoreOnExit must be true")
        if prof.get("status") not in ALLOWED_CHANNELS:
            raise FeedError(f"{pid}: invalid profile status {prof.get('status')!r}")
        rid = prof.get("driverReleaseId")
        if not isinstance(rid, str) or rid not in release_ids:
            raise FeedError(f"{pid}: driverReleaseId {rid!r} missing from index.json")
        if not isinstance(prof.get("appPackage"), str) or not prof["appPackage"]:
            raise FeedError(f"{pid}: appPackage must be a non-empty string")
        if not isinstance(prof.get("wrapperVersion"), str) or not prof["wrapperVersion"]:
            raise FeedError(f"{pid}: wrapperVersion must be a non-empty string")
        validate_selector(prof.get("selector"), f"profile:{pid}")

        settings = prof.get("settings")
        if not isinstance(settings, dict) or not settings:
            raise FeedError(f"{pid}: settings must be a non-empty object")
        unknown = set(settings.keys()) - ALLOWED_PROFILE_SETTINGS
        if unknown:
            raise FeedError(f"{pid}: forbidden profile settings keys: {sorted(unknown)}")
        if "bcnEmulation" in settings and settings["bcnEmulation"] not in {"off", "on"}:
            raise FeedError(f"{pid}: bcnEmulation must be 'off' or 'on'")
        if "minImageCount" in settings:
            mic = settings["minImageCount"]
            if not isinstance(mic, int) or isinstance(mic, bool) or not (1 <= mic <= 8):
                raise FeedError(f"{pid}: minImageCount must be int in 1..8")
        if "presentMode" in settings and settings["presentMode"] not in ALLOWED_PRESENT_MODES:
            raise FeedError(f"{pid}: invalid presentMode")
        if "preserveDeviceIdentity" in settings and not isinstance(settings["preserveDeviceIdentity"], bool):
            raise FeedError(f"{pid}: preserveDeviceIdentity must be boolean")
        by_id[pid] = prof
    return by_id


def check_adpkg_archive(adpkg_path: Path, expected_sha256: str | None = None, expected_size: int | None = None, expected_inner_sha: str | None = None) -> dict[str, Any]:
    if not adpkg_path.is_file():
        raise FeedError(f"adpkg file not found: {adpkg_path}")
    actual_size = adpkg_path.stat().st_size
    if expected_size is not None and actual_size != expected_size:
        raise FeedError(f"adpkg size mismatch: expected {expected_size}, got {actual_size}")
    actual_sha = sha256_file(adpkg_path)
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise FeedError(f"adpkg sha256 mismatch: expected {expected_sha256}, got {actual_sha}")

    with zipfile.ZipFile(adpkg_path, "r") as zf:
        names = set()
        for info in zf.infolist():
            name = info.filename
            if "\\" in name or name.startswith("/") or posixpath.normpath(name).startswith(".."):
                raise FeedError(f"unsafe path in adpkg archive: {name!r}")
            mode_type = (info.external_attr >> 16) & 0o170000
            if mode_type == stat.S_IFLNK:
                raise FeedError(f"symlink entry prohibited in adpkg archive: {name!r}")
            names.add(name)

        if "meta.json" not in names:
            raise FeedError("adpkg archive missing meta.json")
        meta = json.loads(zf.read("meta.json").decode("utf-8"))
        if meta.get("schemaVersion") != 1:
            raise FeedError(f"adpkg meta.json schemaVersion must be 1 (got {meta.get('schemaVersion')!r})")
        lib_name = meta.get("libraryName")
        if lib_name != "libvulkan_powervr_mesa.so" or lib_name not in names:
            raise FeedError(f"adpkg missing expected libraryName libvulkan_powervr_mesa.so (got {lib_name!r})")
        min_api = meta.get("minApi")
        if not isinstance(min_api, int) or isinstance(min_api, bool) or min_api < 35:
            raise FeedError(f"adpkg meta.json minApi must be >= 35 (got {min_api!r})")
        inner_sha = hashlib.sha256(zf.read(lib_name)).hexdigest()
        if expected_inner_sha is not None and inner_sha != expected_inner_sha:
            raise FeedError(f"inner ICD sha256 mismatch: expected {expected_inner_sha}, got {inner_sha}")
        return {"adpkgSha256": actual_sha, "innerIcdSha256": inner_sha, "meta": meta}


def verify_all(
    index_path: Path,
    profiles_path: Path,
    matrix_path: Path,
    *,
    previous_index_path: Path | None = None,
    now_iso: str | None = None,
    pubkey_path: Path | None = None,
    sig_path: Path | None = None,
    allow_unsigned_draft: bool = False,
    check_adpkg_path: Path | None = None,
) -> dict[str, Any]:
    index = _load_json(index_path)
    profiles_doc = _load_json(profiles_path)
    matrix = _load_json(matrix_path)

    if not isinstance(index, dict) or index.get("schemaVersion") != 1:
        raise FeedError("index.json schemaVersion must be 1")
    channel = index.get("channel")
    if channel not in ALLOWED_CHANNELS:
        raise FeedError(f"invalid index channel: {channel!r}")
    seq = index.get("sequence")
    if not isinstance(seq, int) or isinstance(seq, bool) or seq < 1:
        raise FeedError(f"index sequence must be int >= 1 (got {seq!r})")

    pub_at = parse_utc(index.get("publishedAt"))
    exp_at = parse_utc(index.get("expiresAt"))
    if exp_at <= pub_at:
        raise FeedError("index expiresAt must be strictly after publishedAt")
    now_dt = parse_utc(now_iso) if now_iso else dt.datetime.now(dt.timezone.utc)
    if now_dt > exp_at:
        raise FeedError(f"index expired at {index['expiresAt']} (now={now_dt.isoformat()})")

    if previous_index_path is not None:
        prev = _load_json(previous_index_path)
        prev_seq = prev.get("sequence", 0)
        if not isinstance(prev_seq, int) or seq <= prev_seq:
            raise FeedError(f"anti-replay violation: sequence {seq} <= previous {prev_seq}")

    sig_status = index.get("signatureStatus")
    if sig_status == "signed":
        if allow_unsigned_draft:
            raise FeedError("index with signatureStatus='signed' requires cryptographic verification")
        if pubkey_path is None or sig_path is None:
            raise FeedError("--pubkey and --signature are required when signatureStatus='signed'")
        verify_minisign_file(pubkey_path, sig_path, index_path)
    elif sig_status == "unsigned-draft":
        if channel == "stable":
            raise FeedError("stable index cannot carry signatureStatus='unsigned-draft'")
        if not allow_unsigned_draft:
            if pubkey_path is None or sig_path is None:
                raise FeedError("signature required (pass --pubkey and --signature, or --allow-unsigned-draft for local CI)")
            verify_minisign_file(pubkey_path, sig_path, index_path)
    else:
        raise FeedError(f"invalid signatureStatus: {sig_status!r}")

    matrix_by_id = validate_matrix(matrix)
    revocations = set(index.get("revocations") or [])
    releases = index.get("releases")
    if not isinstance(releases, list) or not releases:
        raise FeedError("index.json releases must be a non-empty list")

    release_ids: set[str] = set()
    first_adpkg: dict[str, Any] | None = None
    for rel in releases:
        if not isinstance(rel, dict):
            raise FeedError("release entry must be an object")
        rid = rel.get("releaseId")
        if not isinstance(rid, str) or not rid or rid in release_ids:
            raise FeedError(f"invalid or duplicate releaseId: {rid!r}")
        if rid in revocations:
            raise FeedError(f"active release {rid} is listed in revocations")
        rchan = rel.get("channel")
        if rchan not in ALLOWED_CHANNELS:
            raise FeedError(f"{rid}: invalid release channel {rchan!r}")
        if channel == "experimental" and rchan == "stable":
            raise FeedError(f"{rid}: experimental index cannot publish stable release")

        validate_selector(rel.get("packageEligibility"), f"release:{rid}")
        adpkg = (rel.get("artifacts") or {}).get("adpkg") or {}
        adpkg_sha = adpkg.get("sha256", "")
        if adpkg_sha in revocations:
            raise FeedError(f"{rid}: artifact sha256 {adpkg_sha} is revoked")
        if not adpkg.get("filename") or len(adpkg_sha) != 64:
            raise FeedError(f"{rid}: malformed adpkg artifact metadata")
        first_adpkg = first_adpkg or adpkg

        for ref in rel.get("verifiedCompatibilityRefs") or []:
            if ref not in matrix_by_id:
                raise FeedError(f"{rid}: unknown verifiedCompatibilityRef {ref!r}")
        if rchan == "stable" or channel == "stable":
            validate_stable_qualification(rel, matrix_by_id)
        release_ids.add(rid)

    validate_profiles(profiles_doc, release_ids)
    adpkg_info = None
    if check_adpkg_path is not None:
        assert first_adpkg is not None
        adpkg_info = check_adpkg_archive(
            check_adpkg_path,
            expected_sha256=first_adpkg.get("sha256"),
            expected_size=first_adpkg.get("sizeBytes"),
            expected_inner_sha=first_adpkg.get("innerIcdSha256"),
        )

    return {
        "ok": True,
        "channel": channel,
        "sequence": seq,
        "releases": len(releases),
        "profiles": len(profiles_doc["profiles"]),
        "matrixEntries": len(matrix_by_id),
        "adpkg": adpkg_info,
    }


def render_matrix_markdown(matrix_path: Path) -> str:
    matrix = _load_json(matrix_path)
    validate_matrix(matrix)
    intake = matrix.get("pilotIntakeUrl", "https://github.com/freesilicon/.github#contact")
    lines = [
        "# FreePVR Android & Emulator Compatibility Matrix",
        "",
        f"> Generated deterministically from `feed/matrix.json` via `bin/freepvr-feed.py`. **{matrix.get('disclaimer', 'No SLA on public feeds.')}**",
        f"> Need dedicated device/OS qualification or reproducible workload enablement? See [Commercial Diagnostics & Pilots]({intake}).",
        "",
        "| Entry ID | Device / SoC | Driver | App / Wrapper | Workload | Status | Verified | Notes |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for e in matrix["entries"]:
        drv = f"`{e['driverVersion']}` ({e['driverKind']})"
        if e.get("driverReleaseId"):
            drv = f"`{e['driverReleaseId']}`"
        app = f"`{e['appPackage']}` (`{e['wrapperVersion']}`)"
        lines.append(
            f"| `{e['entryId']}` | {e['device']} / {e['socModel']} | {drv} | {app} | {e['workload']} | `{e['status']}` | {e['verifiedAt']} | {e['notes']} |"
        )
    return "\n".join(lines) + "\n"


def build_draft_index(
    dist_dir: Path,
    commit: str,
    release_tag: str,
    sequence: int = 1,
    published_at: str | None = None,
    ttl_days: int = 30,
) -> dict[str, Any]:
    adpkg_files = sorted(dist_dir.glob("*.adpkg.zip"))
    if len(adpkg_files) != 1:
        raise FeedError(f"expected exactly 1 .adpkg.zip in {dist_dir}, found {len(adpkg_files)}")
    adpkg_path = adpkg_files[0]
    adpkg_check = check_adpkg_archive(adpkg_path)

    termux_files = sorted(dist_dir.glob("*.tar.gz"))
    termux_entry: dict[str, Any] | None = None
    if termux_files:
        tf = termux_files[0]
        termux_entry = {
            "filename": tf.name,
            "sha256": sha256_file(tf),
            "sizeBytes": tf.stat().st_size,
            "url": f"https://github.com/freesilicon/mesa/releases/download/{release_tag}/{tf.name}",
        }

    pub_dt = parse_utc(published_at) if published_at else dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
    exp_dt = pub_dt + dt.timedelta(days=ttl_days)
    artifacts: dict[str, Any] = {
        "adpkg": {
            "filename": adpkg_path.name,
            "innerIcdSha256": adpkg_check["innerIcdSha256"],
            "innerIcdSizeBytes": zipfile.ZipFile(adpkg_path).getinfo("libvulkan_powervr_mesa.so").file_size,
            "sha256": adpkg_check["adpkgSha256"],
            "sizeBytes": adpkg_path.stat().st_size,
            "url": f"https://github.com/freesilicon/mesa/releases/download/{release_tag}/{adpkg_path.name}",
        },
        "checksums": {
            "filename": "SHA256SUMS.txt",
            "url": f"https://github.com/freesilicon/mesa/releases/download/{release_tag}/SHA256SUMS.txt",
        },
    }
    if termux_entry is not None:
        artifacts["termux"] = termux_entry

    return {
        "channel": "experimental",
        "disclaimer": "No SLA on public feeds. Untested hardware/OS combinations fail closed.",
        "expiresAt": exp_dt.isoformat().replace("+00:00", "Z"),
        "pilotIntakeUrl": "https://github.com/freesilicon/.github#contact",
        "publishedAt": pub_dt.isoformat().replace("+00:00", "Z"),
        "releases": [
            {
                "artifacts": artifacts,
                "channel": "experimental",
                "commit": commit,
                "knownIssues": ["Automated CI unsigned experimental draft; unverified until hardware qualification."],
                "packageEligibility": {
                    "abi": "arm64-v8a",
                    "buildFingerprintPatterns": ["google/yogi/*"],
                    "gpuVendorId": "0x1010",
                    "minApi": adpkg_check["meta"]["minApi"],
                    "pageSizeBytes": 16384,
                    "socModels": ["Tensor G6"],
                    "stockDdkVersions": ["25.3@6908880", "26.1@6967606"],
                },
                "releaseId": release_tag,
                "releaseUrl": f"https://github.com/freesilicon/mesa/releases/tag/{release_tag}",
                "verifiedCompatibilityRefs": [],
            }
        ],
        "revocations": [],
        "schemaVersion": 1,
        "sequence": sequence,
        "signatureStatus": "unsigned-draft",
    }


def _selector_matches(sel: dict[str, Any], *, soc: str, api: int, page_size: int, fingerprint: str, stock_ddk: str) -> bool:
    if sel.get("abi") != "arm64-v8a":
        return False
    if api < sel.get("minApi", 999) or page_size != sel.get("pageSizeBytes"):
        return False
    if soc not in sel.get("socModels", []):
        return False
    if stock_ddk not in sel.get("stockDdkVersions", []):
        return False
    return any(fnmatch.fnmatchcase(fingerprint, pat) for pat in sel.get("buildFingerprintPatterns", []))


def resolve_tuple(
    index_path: Path,
    profiles_path: Path,
    *,
    soc: str,
    api: int,
    page_size: int,
    fingerprint: str,
    stock_ddk: str,
    app_package: str,
    wrapper_version: str,
    now_iso: str | None = None,
) -> dict[str, Any]:
    index = _load_json(index_path)
    profiles_doc = _load_json(profiles_path)
    now_dt = parse_utc(now_iso) if now_iso else dt.datetime.now(dt.timezone.utc)
    if now_dt > parse_utc(index["expiresAt"]):
        return {"matched": False, "reason": "index_expired"}

    revocations = set(index.get("revocations") or [])
    matched_releases = [
        rel
        for rel in index.get("releases", [])
        if rel.get("releaseId") not in revocations
        and ((rel.get("artifacts") or {}).get("adpkg") or {}).get("sha256") not in revocations
        and _selector_matches(
            rel.get("packageEligibility", {}),
            soc=soc,
            api=api,
            page_size=page_size,
            fingerprint=fingerprint,
            stock_ddk=stock_ddk,
        )
    ]
    if len(matched_releases) != 1:
        reason = "no_eligible_release" if not matched_releases else "ambiguous_release_match"
        return {"matched": False, "reason": reason}

    rel = matched_releases[0]
    matched_profiles = [
        p
        for p in profiles_doc.get("profiles", [])
        if p.get("driverReleaseId") == rel["releaseId"]
        and p.get("appPackage") == app_package
        and fnmatch.fnmatchcase(wrapper_version, p.get("wrapperVersion", ""))
        and _selector_matches(
            p.get("selector", {}),
            soc=soc,
            api=api,
            page_size=page_size,
            fingerprint=fingerprint,
            stock_ddk=stock_ddk,
        )
    ]
    if len(matched_profiles) > 1:
        return {"matched": False, "reason": "ambiguous_profile_match"}

    profile = matched_profiles[0] if matched_profiles else None
    return {
        "matched": True,
        "releaseId": rel["releaseId"],
        "channel": rel["channel"],
        "adpkg": rel["artifacts"]["adpkg"],
        "profileId": profile["profileId"] if profile else None,
        "settings": profile["settings"] if profile else {},
        "restoreOnExit": profile["restoreOnExit"] if profile else True,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="FreePVR feed, profile, and matrix CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_verify = sub.add_parser("verify", help="Verify feed/profiles/matrix and optional signature/adpkg")
    p_verify.add_argument("--index", type=Path, required=True)
    p_verify.add_argument("--profiles", type=Path, required=True)
    p_verify.add_argument("--matrix", type=Path, required=True)
    p_verify.add_argument("--previous-index", type=Path)
    p_verify.add_argument("--now")
    p_verify.add_argument("--pubkey", type=Path)
    p_verify.add_argument("--signature", type=Path)
    p_verify.add_argument("--allow-unsigned-draft", action="store_true")
    p_verify.add_argument("--check-adpkg", type=Path)

    p_sign = sub.add_parser("sign", help="Offline Minisign signature helper (refuses in-repo keys)")
    p_sign.add_argument("--secret-key", type=Path, required=True)
    p_sign.add_argument("--index", type=Path, required=True)
    p_sign.add_argument("--out", type=Path, required=True)
    p_sign.add_argument("--pubkey-out", type=Path)

    p_render = sub.add_parser("render-matrix", help="Render or verify COMPATIBILITY.md from matrix.json")
    p_render.add_argument("--matrix", type=Path, required=True)
    p_render.add_argument("--out", type=Path, required=True)
    p_render.add_argument("--check", action="store_true")

    p_draft = sub.add_parser("build-draft", help="Generate deterministic experimental index.json from dist/")
    p_draft.add_argument("--dist-dir", type=Path, required=True)
    p_draft.add_argument("--commit", required=True)
    p_draft.add_argument("--release-tag", required=True)
    p_draft.add_argument("--sequence", type=int, default=1)
    p_draft.add_argument("--published-at")
    p_draft.add_argument("--out", type=Path, required=True)

    p_resolve = sub.add_parser("resolve", help="Pre-load resolver for hardware/OS/app tuple (fail-closed)")
    p_resolve.add_argument("--index", type=Path, required=True)
    p_resolve.add_argument("--profiles", type=Path, required=True)
    p_resolve.add_argument("--soc", required=True)
    p_resolve.add_argument("--api", type=int, required=True)
    p_resolve.add_argument("--page-size", type=int, required=True)
    p_resolve.add_argument("--fingerprint", required=True)
    p_resolve.add_argument("--stock-ddk", required=True)
    p_resolve.add_argument("--app-package", required=True)
    p_resolve.add_argument("--wrapper-version", required=True)
    p_resolve.add_argument("--now")

    args = parser.parse_args(argv)
    try:
        if args.cmd == "verify":
            res = verify_all(
                args.index,
                args.profiles,
                args.matrix,
                previous_index_path=args.previous_index,
                now_iso=args.now,
                pubkey_path=args.pubkey,
                sig_path=args.signature,
                allow_unsigned_draft=args.allow_unsigned_draft,
                check_adpkg_path=args.check_adpkg,
            )
            print(json.dumps(res, sort_keys=True))
        elif args.cmd == "sign":
            if args.pubkey_out:
                write_minisign_pubkey(args.secret_key, args.pubkey_out)
            sign_minisign_file(args.secret_key, args.index, args.out)
            print(json.dumps({"signed": str(args.out)}, sort_keys=True))
        elif args.cmd == "render-matrix":
            md = render_matrix_markdown(args.matrix)
            if args.check:
                current = args.out.read_text(encoding="utf-8") if args.out.is_file() else ""
                if current != md:
                    raise FeedError(f"{args.out} is out of date with {args.matrix}; re-run render-matrix")
                print(json.dumps({"inSync": True, "path": str(args.out)}, sort_keys=True))
            else:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(md, encoding="utf-8")
                print(json.dumps({"rendered": str(args.out)}, sort_keys=True))
        elif args.cmd == "build-draft":
            doc = build_draft_index(
                args.dist_dir,
                commit=args.commit,
                release_tag=args.release_tag,
                sequence=args.sequence,
                published_at=args.published_at,
            )
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_bytes(canonical_json_bytes(doc))
            print(json.dumps({"wrote": str(args.out)}, sort_keys=True))
        elif args.cmd == "resolve":
            res = resolve_tuple(
                args.index,
                args.profiles,
                soc=args.soc,
                api=args.api,
                page_size=args.page_size,
                fingerprint=args.fingerprint,
                stock_ddk=args.stock_ddk,
                app_package=args.app_package,
                wrapper_version=args.wrapper_version,
                now_iso=args.now,
            )
            print(json.dumps(res, sort_keys=True))
            return 0 if res.get("matched") else 2
    except FeedError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
