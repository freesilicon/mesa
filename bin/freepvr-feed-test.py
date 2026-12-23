#!/usr/bin/env python3
"""Unit tests for bin/freepvr-feed.py fail-closed contracts.

Generated-by: LLM
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("freepvr_feed", REPO_ROOT / "bin" / "freepvr-feed.py")
assert SPEC is not None and SPEC.loader is not None
ff = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ff)


def _write_json(path: Path, obj: object) -> Path:
    path.write_bytes(ff.canonical_json_bytes(obj))
    return path


def _make_ed25519_key_pem(path: Path, mode: int = 0o600) -> Path:
    proc = subprocess.run(
        ["openssl", "genpkey", "-algorithm", "Ed25519", "-out", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"openssl genpkey failed: {proc.stderr}")
    os.chmod(path, mode)
    return path


def _make_adpkg(path: Path, bad_member: str | None = None, bad_meta: dict | None = None) -> tuple[str, int, str]:
    so_bytes = b"\x7fELFdummy-freepvr-icd-payload"
    meta = bad_meta if bad_meta is not None else {
        "schemaVersion": 1,
        "name": "FreePVR",
        "driverVersion": "test-1",
        "minApi": 35,
        "libraryName": "libvulkan_powervr_mesa.so",
    }
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("meta.json", json.dumps(meta))
        zf.writestr("libvulkan_powervr_mesa.so", so_bytes)
        if bad_member is not None:
            zf.writestr(bad_member, b"evil")
    return ff.sha256_file(path), path.stat().st_size, hashlib.sha256(so_bytes).hexdigest()


class FreePvrFeedTests(unittest.TestCase):
    def test_repo_feed_valid_and_matrix_in_sync(self) -> None:
        idx_path = REPO_ROOT / "feed" / "index.json"
        profs_path = REPO_ROOT / "feed" / "profiles.json"
        matrix_path = REPO_ROOT / "feed" / "matrix.json"
        pub_path = REPO_ROOT / "feed" / "freepvr-feed.pub"
        sig_path = REPO_ROOT / "feed" / "index.json.minisig"

        res = ff.verify_all(
            idx_path,
            profs_path,
            matrix_path,
            now_iso="2026-12-17T02:00:00Z",
            pubkey_path=pub_path,
            sig_path=sig_path,
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["channel"], "experimental")
        with self.assertRaises(ff.FeedError):
            ff.verify_all(
                idx_path,
                profs_path,
                matrix_path,
                now_iso="2026-12-17T02:00:00Z",
                allow_unsigned_draft=True,
            )
        expected_md = ff.render_matrix_markdown(matrix_path)
        actual_md = (REPO_ROOT / "docs" / "freepvr" / "COMPATIBILITY.md").read_text(encoding="utf-8")
        self.assertEqual(actual_md, expected_md)

    def test_minisign_roundtrip_and_tamper_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            pem = _make_ed25519_key_pem(tmp / "feed.key")
            pub = tmp / "feed.pub"
            ff.write_minisign_pubkey(pem, pub)

            idx_data = json.loads((REPO_ROOT / "feed" / "index.json").read_text(encoding="utf-8"))
            idx_data["signatureStatus"] = "signed"
            idx_path = _write_json(tmp / "index.json", idx_data)
            sig_path = tmp / "index.json.minisig"
            ff.sign_minisign_file(pem, idx_path, sig_path, trusted_comment="timestamp:1797471000\tfile:index.json")

            res = ff.verify_all(
                idx_path,
                REPO_ROOT / "feed" / "profiles.json",
                REPO_ROOT / "feed" / "matrix.json",
                now_iso="2026-12-17T02:00:00Z",
                pubkey_path=pub,
                sig_path=sig_path,
            )
            self.assertTrue(res["ok"])

            # Unsigned draft bypass must fail when signatureStatus == "signed"
            with self.assertRaises(ff.FeedError):
                ff.verify_all(
                    idx_path,
                    REPO_ROOT / "feed" / "profiles.json",
                    REPO_ROOT / "feed" / "matrix.json",
                    now_iso="2026-12-17T02:00:00Z",
                    allow_unsigned_draft=True,
                )

            # Tamper payload -> fail
            tampered_data = copy.deepcopy(idx_data)
            tampered_data["sequence"] = 99
            _write_json(idx_path, tampered_data)
            with self.assertRaises(ff.FeedError):
                ff.verify_minisign_file(pub, sig_path, idx_path)

            # Restore payload, tamper trusted comment -> fail
            _write_json(idx_path, idx_data)
            lines = sig_path.read_text(encoding="utf-8").splitlines()
            lines[2] = "trusted comment: timestamp:1797471001\tfile:index.json"
            sig_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.assertRaises(ff.FeedError):
                ff.verify_minisign_file(pub, sig_path, idx_path)

            # Wrong public key -> fail
            ff.sign_minisign_file(pem, idx_path, sig_path)
            other_pem = _make_ed25519_key_pem(tmp / "other.key")
            other_pub = tmp / "other.pub"
            ff.write_minisign_pubkey(other_pem, other_pub)
            with self.assertRaises(ff.FeedError):
                ff.verify_minisign_file(other_pub, sig_path, idx_path)

    def test_sign_refuses_in_repo_key_and_loose_permissions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            loose = _make_ed25519_key_pem(tmp / "loose.key", mode=0o644)
            with self.assertRaises(ff.FeedError):
                ff.sign_minisign_file(loose, REPO_ROOT / "feed" / "index.json", tmp / "out.minisig")

        with tempfile.TemporaryDirectory(dir=REPO_ROOT) as repo_td:
            in_repo_key = _make_ed25519_key_pem(Path(repo_td) / "inside.key", mode=0o600)
            with self.assertRaises(ff.FeedError):
                ff.sign_minisign_file(in_repo_key, REPO_ROOT / "feed" / "index.json", Path(repo_td) / "out.minisig")

    def test_expiry_replay_and_revocation_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            idx = json.loads((REPO_ROOT / "feed" / "index.json").read_text(encoding="utf-8"))
            idx["signatureStatus"] = "unsigned-draft"
            idx_path = _write_json(tmp / "index.json", idx)
            prev_path = _write_json(tmp / "prev.json", idx)

            # Expired
            with self.assertRaises(ff.FeedError):
                ff.verify_all(
                    idx_path,
                    REPO_ROOT / "feed" / "profiles.json",
                    REPO_ROOT / "feed" / "matrix.json",
                    now_iso="2027-02-01T00:00:00Z",
                    allow_unsigned_draft=True,
                )

            # Replay (sequence == prev.sequence)
            with self.assertRaises(ff.FeedError):
                ff.verify_all(
                    idx_path,
                    REPO_ROOT / "feed" / "profiles.json",
                    REPO_ROOT / "feed" / "matrix.json",
                    previous_index_path=prev_path,
                    now_iso="2026-12-17T02:00:00Z",
                    allow_unsigned_draft=True,
                )

            # Revoked releaseId
            revoked = copy.deepcopy(idx)
            revoked["sequence"] = idx["sequence"] + 1
            revoked["revocations"] = ["freepvr-android-9ab761c7"]
            rev_path = _write_json(tmp / "revoked.json", revoked)
            with self.assertRaises(ff.FeedError):
                ff.verify_all(
                    rev_path,
                    REPO_ROOT / "feed" / "profiles.json",
                    REPO_ROOT / "feed" / "matrix.json",
                    previous_index_path=prev_path,
                    now_iso="2026-12-17T02:00:00Z",
                    allow_unsigned_draft=True,
                )

    def test_stable_gate_and_forbidden_selectors_and_settings(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            idx = json.loads((REPO_ROOT / "feed" / "index.json").read_text(encoding="utf-8"))
            profs = json.loads((REPO_ROOT / "feed" / "profiles.json").read_text(encoding="utf-8"))
            matrix = json.loads((REPO_ROOT / "feed" / "matrix.json").read_text(encoding="utf-8"))

            pem = _make_ed25519_key_pem(tmp / "k.key")
            pub = tmp / "k.pub"
            ff.write_minisign_pubkey(pem, pub)

            # Stable missing stableQualification -> fail
            stable_idx = copy.deepcopy(idx)
            stable_idx["channel"] = "stable"
            stable_idx["signatureStatus"] = "signed"
            stable_idx["releases"][0]["channel"] = "stable"
            p_idx = _write_json(tmp / "stable_idx.json", stable_idx)
            p_sig = tmp / "stable_idx.json.minisig"
            ff.sign_minisign_file(pem, p_idx, p_sig)
            with self.assertRaises(ff.FeedError):
                ff.verify_all(
                    p_idx,
                    REPO_ROOT / "feed" / "profiles.json",
                    REPO_ROOT / "feed" / "matrix.json",
                    now_iso="2026-12-17T02:00:00Z",
                    pubkey_path=pub,
                    sig_path=p_sig,
                )

            # Valid Stage 1 stable qualification -> pass
            matrix["entries"].append(
                {
                    "appPackage": "com.winlator.cmod",
                    "buildFingerprintPattern": "google/yogi/*",
                    "device": "Pixel 11 Pro Fold (yogi, unrooted)",
                    "driverKind": "freepvr",
                    "driverReleaseId": "freepvr-android-9ab761c7",
                    "driverVersion": "9ab761c7",
                    "entryId": "yogi-freepvr-9ab761c7-witcher3-stable",
                    "notes": "Qualified 3x30m gameplay",
                    "profileId": "winlator-cmod-yogi-freepvr-9ab761c7",
                    "socModel": "Tensor G6",
                    "status": "playable_qualified",
                    "verifiedAt": "2026-12-18",
                    "workload": "The Witcher 3 GOG",
                    "wrapperVersion": "cmod",
                }
            )
            p_mat = _write_json(tmp / "matrix.json", matrix)
            stable_idx["releases"][0]["verifiedCompatibilityRefs"].append("yogi-freepvr-9ab761c7-witcher3-stable")
            stable_idx["releases"][0]["stableQualification"] = {
                "bcnVerified": True,
                "coldStarts": 3,
                "deqpCrashes": 0,
                "deqpPassed": 420,
                "deqpSubset": "dEQP-VK.api.*",
                "gameplayFailures": 0,
                "playableMinutes": 30,
                "revocationDrillPassed": True,
                "rollbackVerified": True,
                "swapchainFailures": 0,
                "swapchainRecreations": 100,
            }
            _write_json(p_idx, stable_idx)
            ff.sign_minisign_file(pem, p_idx, p_sig)
            res = ff.verify_all(p_idx, REPO_ROOT / "feed" / "profiles.json", p_mat, now_iso="2026-12-17T02:00:00Z", pubkey_path=pub, sig_path=p_sig)
            self.assertEqual(res["channel"], "stable")

            # Forbidden deviceName selector -> fail
            bad_prof = copy.deepcopy(profs)
            bad_prof["profiles"][0]["selector"]["deviceName"] = "Wrapper()"
            p_prof = _write_json(tmp / "bad_prof.json", bad_prof)
            with self.assertRaises(ff.FeedError):
                ff.verify_all(
                    REPO_ROOT / "feed" / "index.json",
                    p_prof,
                    REPO_ROOT / "feed" / "matrix.json",
                    now_iso="2026-12-17T02:00:00Z",
                    pubkey_path=REPO_ROOT / "feed" / "freepvr-feed.pub",
                    sig_path=REPO_ROOT / "feed" / "index.json.minisig",
                )

            # Non-allowlisted profile setting -> fail
            bad_prof2 = copy.deepcopy(profs)
            bad_prof2["profiles"][0]["settings"]["arbitraryShellEnv"] = "rm -rf /"
            p_prof2 = _write_json(tmp / "bad_prof2.json", bad_prof2)
            with self.assertRaises(ff.FeedError):
                ff.verify_all(
                    REPO_ROOT / "feed" / "index.json",
                    p_prof2,
                    REPO_ROOT / "feed" / "matrix.json",
                    now_iso="2026-12-17T02:00:00Z",
                    pubkey_path=REPO_ROOT / "feed" / "freepvr-feed.pub",
                    sig_path=REPO_ROOT / "feed" / "index.json.minisig",
                )

    def test_adpkg_zip_slip_meta_and_build_draft_determinism(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            dist = tmp / "dist"
            dist.mkdir()
            adpkg = dist / "freepvr-volcanic-android-arm64-deadbeef.adpkg.zip"
            sha, size, inner_sha = _make_adpkg(adpkg)

            d1 = ff.build_draft_index(dist, commit="deadbeef", release_tag="freepvr-android-deadbeef", sequence=3, published_at="2026-12-17T01:30:00Z")
            d2 = ff.build_draft_index(dist, commit="deadbeef", release_tag="freepvr-android-deadbeef", sequence=3, published_at="2026-12-17T01:30:00Z")
            self.assertEqual(ff.canonical_json_bytes(d1), ff.canonical_json_bytes(d2))
            self.assertEqual(d1["releases"][0]["artifacts"]["adpkg"]["sha256"], sha)
            self.assertEqual(d1["releases"][0]["artifacts"]["adpkg"]["sizeBytes"], size)
            self.assertEqual(d1["releases"][0]["artifacts"]["adpkg"]["innerIcdSha256"], inner_sha)

            # Zip-slip path rejection
            slip = tmp / "slip.adpkg.zip"
            _make_adpkg(slip, bad_member="../evil.so")
            with self.assertRaises(ff.FeedError):
                ff.check_adpkg_archive(slip)

            # Wrong sha256 rejection
            with self.assertRaises(ff.FeedError):
                ff.check_adpkg_archive(adpkg, expected_sha256="0" * 64)

            # Bad meta.json rejection
            bad_meta_zip = tmp / "badmeta.adpkg.zip"
            _make_adpkg(bad_meta_zip, bad_meta={"schemaVersion": 2, "minApi": 35, "libraryName": "libvulkan_powervr_mesa.so"})
            with self.assertRaises(ff.FeedError):
                ff.check_adpkg_archive(bad_meta_zip)

    def test_resolve_yogi_and_fail_closed(self) -> None:
        idx = REPO_ROOT / "feed" / "index.json"
        profs = REPO_ROOT / "feed" / "profiles.json"

        ok = ff.resolve_tuple(
            idx,
            profs,
            soc="Tensor G6",
            api=37,
            page_size=16384,
            fingerprint="google/yogi/yogi:17/BP4A.261205/123:user/release-keys",
            stock_ddk="25.3@6908880",
            app_package="app.gamenative",
            wrapper_version="1.4.2",
            now_iso="2026-12-17T02:00:00Z",
        )
        self.assertTrue(ok["matched"])
        self.assertEqual(ok["settings"]["bcnEmulation"], "off")
        self.assertEqual(ok["settings"]["minImageCount"], 2)
        self.assertEqual(ok["settings"]["presentMode"], "fifo")

        # Unknown SoC -> fail closed
        miss_soc = ff.resolve_tuple(
            idx, profs, soc="Tensor G5", api=35, page_size=16384, fingerprint="google/mustang/1", stock_ddk="25.3@6908880", app_package="app.gamenative", wrapper_version="1.4.2", now_iso="2026-12-17T02:00:00Z"
        )
        self.assertFalse(miss_soc["matched"])
        self.assertEqual(miss_soc["reason"], "no_eligible_release")

        # Unknown OTA / stock DDK -> fail closed
        miss_ota = ff.resolve_tuple(
            idx, profs, soc="Tensor G6", api=37, page_size=16384, fingerprint="google/yogi/yogi:18/OTA", stock_ddk="26.1@9999999", app_package="app.gamenative", wrapper_version="1.4.2", now_iso="2026-12-17T02:00:00Z"
        )
        self.assertFalse(miss_ota["matched"])

    def test_draft_stock_ddk_and_api_eligibility(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            dist = tmp / "dist"
            dist.mkdir()
            _make_adpkg(dist / "freepvr-volcanic-android-arm64-deadbeef.adpkg.zip")
            draft = ff.build_draft_index(dist, commit="deadbeef", release_tag="freepvr-android-deadbeef", published_at="2026-12-17T01:30:00Z")
            idx = _write_json(tmp / "index.json", draft)
            eligibility = draft["releases"][0]["packageEligibility"]
            ff.validate_selector(eligibility, "draft")
            fingerprint = eligibility["buildFingerprintPatterns"][0].replace("*", "device:17/BUILD/1:user/release-keys")

            def resolve(stock_ddk: str, api: int) -> dict:
                return ff.resolve_tuple(
                    idx,
                    REPO_ROOT / "feed" / "profiles.json",
                    soc=eligibility["socModels"][0],
                    api=api,
                    page_size=16384,
                    fingerprint=fingerprint,
                    stock_ddk=stock_ddk,
                    app_package="app.gamenative",
                    wrapper_version="1.4.2",
                    now_iso="2026-12-17T02:00:00Z",
                )

            for ddk in ("25.3@6908880", "26.1@6967606"):
                # There is no upper limit, so Android 16 and 17 match, too.
                for api in (35, 36, 37):
                    with self.subTest(ddk=ddk, api=api):
                        res = resolve(ddk, api)
                        self.assertTrue(res["matched"])
                        self.assertEqual(res["releaseId"], "freepvr-android-deadbeef")
                with self.subTest(ddk=ddk, api=34):
                    self.assertEqual(resolve(ddk, 34), {"matched": False, "reason": "no_eligible_release"})

            # Unknown versions, and known ones with another build number -> fail closed
            for ddk in ("26.2@7000000", "26.1@9999999", "26.1@6908880", "25.3@6967606", "26.1", ""):
                with self.subTest(ddk=ddk):
                    self.assertEqual(resolve(ddk, 37), {"matched": False, "reason": "no_eligible_release"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
