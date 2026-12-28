#!/usr/bin/env python3
# Copyright © 2026 FreeSilicon Contributors
# SPDX-License-Identifier: MIT
#
# Unit tests for bin/freepvr-provenance-firewall.py.

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
FIREWALL_PATH = REPO_ROOT / "bin" / "freepvr-provenance-firewall.py"
SPEC = importlib.util.spec_from_file_location("freepvr_provenance_firewall", FIREWALL_PATH)
assert SPEC is not None and SPEC.loader is not None
fw = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = fw
SPEC.loader.exec_module(fw)


def _write(root: Path, rel: str, content: str | bytes) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8")
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_allowlist(root: Path, entries: list[dict]) -> Path:
    return _write(
        root,
        "bin/freepvr-provenance-allowlist.json",
        json.dumps({"schemaVersion": 1, "entries": entries}, indent=2) + "\n",
    )


class ProvenanceFirewallTests(unittest.TestCase):
    def test_passing_clean_provenance_and_ordinary_identifiers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write(
                root,
                "src/imagination/pco/pco_sample.c",
                "\n".join([
                    "/* Clean provenance: [V-PROBE] [V-HW] */",
                    "static uint16_t u16_roundtrip(uint16_t v) { return v; }",
                    "static void test_volcanic_isa_roundtrip_vectors(void) {}",
                    "/* dev_bin and rev_roundtrip and aspectMask-00019 and task-wide */",
                ])
                + "\n",
            )
            _write(
                root,
                "src/imagination/tests/spv_test.c",
                "static const uint32_t shader[] = { 0x07230203u, 0x00010500u };\n",
            )
            _write(
                root,
                "bin/freepvr-helper.sh",
                '#!/usr/bin/env bash\nadb -s "$SERIAL" shell getprop ro.soc.model\n',
            )
            findings, count = fw.run_firewall(root, denylist_regex="")
            self.assertEqual(findings, [])
            self.assertEqual(count, 3)

    def test_passing_allowlisted_header_with_matching_shas(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_comp = _write(
                root,
                "src/imagination/vulkan/volcanic/demo.comp",
                "#version 450\nvoid main() {}\n",
            )
            hdr = _write(
                root,
                "src/imagination/vulkan/volcanic/demo_spv.h",
                "static const uint32_t demo_spv[] = { 0x07230203u, 0x00010500u };\n",
            )
            al = _make_allowlist(
                root,
                [
                    {
                        "path": "src/imagination/vulkan/volcanic/demo_spv.h",
                        "sha256": _sha256(hdr),
                        "sources": [
                            {
                                "path": "src/imagination/vulkan/volcanic/demo.comp",
                                "sha256": _sha256(src_comp),
                            }
                        ],
                    }
                ],
            )
            findings, _ = fw.run_firewall(root, allowlist_path=al, denylist_regex="")
            self.assertEqual(findings, [])

    def test_rule1_rejects_prohibited_provenance_markers(self) -> None:
        bad_lines = [
            "/* [V-BIN] */",
            "/* [V-ROUNDTRIP] */",
            "/* [V-BIN] [V-PROBE] */",
            "/* V_BIN */",
            "/* V_ROUNDTRIP */",
            "/* V BIN */",
            "/* v roundtrip */",
        ]
        for line in bad_lines:
            with self.subTest(line=line):
                with tempfile.TemporaryDirectory() as td:
                    root = Path(td)
                    _write(root, "src/imagination/pco/bad.c", line + "\n")
                    findings, _ = fw.run_firewall(root, denylist_regex="")
                    self.assertEqual(len(findings), 1)
                    self.assertEqual(findings[0].path, "src/imagination/pco/bad.c")
                    self.assertEqual(findings[0].line, 1)
                    self.assertEqual(findings[0].rule, "rule1-provenance-marker")

    def test_rule2_rejects_forbidden_binary_extensions(self) -> None:
        for ext in (".spv", ".bin", ".blob", ".so", ".a", ".o", ".fw", ".dgc0", ".dmg0", ".dat"):
            with self.subTest(ext=ext):
                with tempfile.TemporaryDirectory() as td:
                    root = Path(td)
                    _write(root, f"src/imagination/vulkan/artifact{ext}", b"\x00\x01\x02\x03")
                    findings, _ = fw.run_firewall(root, denylist_regex="")
                    rules = [f.rule for f in findings]
                    self.assertIn("rule2-opaque-binary", rules)

    def test_rule2_rejects_unallowlisted_spirv_header(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write(
                root,
                "src/imagination/vulkan/volcanic/rogue_spv.h",
                "static const uint32_t bad[] = { 0x07230203u };\n",
            )
            findings, _ = fw.run_firewall(root, denylist_regex="")
            self.assertEqual(len(findings), 1)
            self.assertEqual(findings[0].rule, "rule2-spirv-magic")
            self.assertEqual(findings[0].line, 1)

    def test_rule2_rejects_allowlisted_header_with_drifted_sha(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_comp = _write(
                root,
                "src/imagination/vulkan/volcanic/demo.comp",
                "#version 450\nvoid main() {}\n",
            )
            _write(
                root,
                "src/imagination/vulkan/volcanic/demo_spv.h",
                "static const uint32_t demo_spv[] = { 0x07230203u, 0x00010500u };\n",
            )
            al = _make_allowlist(
                root,
                [
                    {
                        "path": "src/imagination/vulkan/volcanic/demo_spv.h",
                        "sha256": "0" * 64,
                        "sources": [
                            {
                                "path": "src/imagination/vulkan/volcanic/demo.comp",
                                "sha256": _sha256(src_comp),
                            }
                        ],
                    }
                ],
            )
            findings, _ = fw.run_firewall(root, allowlist_path=al, denylist_regex="")
            self.assertEqual(len(findings), 1)
            self.assertEqual(findings[0].rule, "rule2-spirv-allowlist")
            self.assertIn("SHA-256 mismatch", findings[0].detail)

    def test_rule2_rejects_allowlisted_source_with_drifted_sha(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write(
                root,
                "src/imagination/vulkan/volcanic/demo.comp",
                "#version 450\nvoid main() { /* drifted */ }\n",
            )
            hdr = _write(
                root,
                "src/imagination/vulkan/volcanic/demo_spv.h",
                "static const uint32_t demo_spv[] = { 0x07230203u, 0x00010500u };\n",
            )
            al = _make_allowlist(
                root,
                [
                    {
                        "path": "src/imagination/vulkan/volcanic/demo_spv.h",
                        "sha256": _sha256(hdr),
                        "sources": [
                            {
                                "path": "src/imagination/vulkan/volcanic/demo.comp",
                                "sha256": "f" * 64,
                            }
                        ],
                    }
                ],
            )
            findings, _ = fw.run_firewall(root, allowlist_path=al, denylist_regex="")
            self.assertEqual(len(findings), 1)
            self.assertEqual(findings[0].path, "src/imagination/vulkan/volcanic/demo.comp")
            self.assertEqual(findings[0].rule, "rule2-spirv-allowlist")
            self.assertIn("source SHA-256 mismatch", findings[0].detail)

    def test_rule3_rejects_host_paths_secrets_serials_and_env_denylist(self) -> None:
        cases = [
            ("/* /Users/alice/dev/mesa */", "rule3-host-path"),
            ("/* /home/bob/work/mesa */", "rule3-host-path"),
            ("/* /data/local/tmp/shader.bin */", "rule3-android-tmp"),
            ("-----BEGIN RSA PRIVATE KEY-----", "rule3-private-key"),
            ("token = ghp_1234567890abcdef123456", "rule3-github-token"),
            ("token = github_pat_11ABCDEF0123456789", "rule3-github-token"),
            ("aws = AKIAIOSFODNN7EXAMPLE", "rule3-aws-key"),
            ("openai = sk-proj-abcdefghijklmnopqrstuvwxyz123456", "rule3-api-secret"),
            ("adb -s 42141FDKD00123 shell id", "rule3-adb-serial"),
            ("ANDROID_SERIAL=42141FDKD00123 adb shell id", "rule3-android-serial"),
        ]
        for content, expected_rule in cases:
            with self.subTest(expected_rule=expected_rule, content=content):
                with tempfile.TemporaryDirectory() as td:
                    root = Path(td)
                    _write(root, "src/imagination/pco/leak.c", content + "\n")
                    findings, _ = fw.run_firewall(root, denylist_regex="")
                    self.assertTrue(
                        any(f.rule == expected_rule for f in findings),
                        f"expected {expected_rule} in {findings}",
                    )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write(root, "src/imagination/pco/codename.c", "/* secret_codename_xyz */\n")
            findings, _ = fw.run_firewall(root, denylist_regex=r"secret_codename_\w+")
            self.assertEqual(len(findings), 1)
            self.assertEqual(findings[0].rule, "rule3-denylist")

    def test_base_ref_diff_and_commit_message_scanning(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            git = lambda *args: subprocess.run(
                ["git", "-C", str(root), *args],
                check=True,
                capture_output=True,
                text=True,
            )
            git("init")
            git("config", "user.email", "ci@freesilicon.org")
            git("config", "user.name", "FreeSilicon CI")

            _write(root, "src/imagination/pco/file.c", "/* [V-BIN] old line */\n")
            git("add", ".")
            git("commit", "-m", "base commit")
            base_sha = git("rev-parse", "HEAD").stdout.strip()

            # Cleaning a prohibited line must NOT trip on the removed '-' line.
            _write(root, "src/imagination/pco/file.c", "/* [V-PROBE] [V-HW] clean line */\n")
            git("add", ".")
            git("commit", "-m", "clean provenance marker")
            findings, _ = fw.run_firewall(root, base_ref=base_sha, denylist_regex="")
            self.assertEqual(findings, [])

            # A prohibited marker in a commit message MUST be rejected.
            _write(root, "README.md", "docs update\n")
            git("add", ".")
            git("commit", "-m", "leak [V-BIN] in commit message")
            findings, _ = fw.run_firewall(root, base_ref=base_sha, denylist_regex="")
            self.assertEqual(len(findings), 1)
            self.assertTrue(findings[0].path.startswith("commit:"))
            self.assertEqual(findings[0].rule, "rule1-provenance-marker")

    def test_cli_json_and_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write(root, "src/imagination/pco/ok.c", "/* [V-PROBE] */\n")
            env = dict(os.environ)
            env.pop("FIREWALL_DENYLIST_REGEX", None)
            ok_proc = subprocess.run(
                [sys.executable, str(FIREWALL_PATH), "--repo-root", str(root), "--json"],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            self.assertEqual(ok_proc.returncode, 0)
            ok_data = json.loads(ok_proc.stdout)
            self.assertTrue(ok_data["ok"])
            self.assertEqual(ok_data["findings"], [])

            _write(root, "src/imagination/pco/bad.c", "/* [V-BIN] */\n")
            bad_proc = subprocess.run(
                [sys.executable, str(FIREWALL_PATH), "--repo-root", str(root)],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            self.assertEqual(bad_proc.returncode, 1)
            self.assertIn("src/imagination/pco/bad.c:1: rule1-provenance-marker:", bad_proc.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
