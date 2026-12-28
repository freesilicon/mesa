#!/usr/bin/env python3
# Copyright © 2026 FreeSilicon Contributors
# SPDX-License-Identifier: MIT
#
# Clean-room provenance, binary/SPIR-V allowlist, and Public Roads firewall
# for FreeSilicon Mesa (FreePVR).

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


FORBIDDEN_BINARY_EXTENSIONS = frozenset({
    ".spv",
    ".bin",
    ".blob",
    ".so",
    ".a",
    ".o",
    ".fw",
    ".dgc0",
    ".dmg0",
    ".dat",
})

# Rule 1: Prohibited provenance markers (word-bounded so ordinary identifiers
# like u16_roundtrip or test_volcanic_isa_roundtrip_vectors do not match).
PROHIBITED_PROVENANCE_RE = re.compile(r"\bV[-_ ]?(?:BIN|ROUNDTRIP)\b", re.IGNORECASE)

# Rule 2: SPIR-V magic word (textual hex and raw LE/BE 32-bit word).
SPIRV_MAGIC_TEXT_RE = re.compile(r"0x07230203", re.IGNORECASE)
SPIRV_MAGIC_RAW_LE = b"\x03\x02\x23\x07"
SPIRV_MAGIC_RAW_BE = b"\x07\x23\x02\x03"

# Rule 3: Public Roads / secrets / local host paths / raw device serials.
RULE3_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("rule3-host-path", re.compile(r"/(?:Users|home)/[^/\s]+/")),
    ("rule3-android-tmp", re.compile(r"/data/local/tmp/")),
    ("rule3-private-key", re.compile(r"BEGIN [A-Z0-9 ]*PRIVATE KEY")),
    ("rule3-github-token", re.compile(r"\b(?:ghp_[A-Za-z0-9_]{8,}|github_pat_[A-Za-z0-9_]{8,})\b")),
    ("rule3-aws-key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("rule3-api-secret", re.compile(r"\bsk-(?:proj-|live-|test-|ant-)?[A-Za-z0-9_-]{20,}\b")),
    ("rule3-adb-serial", re.compile(r"\badb\s+-s\s+[\"']?(?!\$|<)[A-Za-z0-9._:-]+")),
    ("rule3-android-serial", re.compile(r"\bANDROID_SERIAL=(?!\s*[\"']?\$)")),
)

# Files that legitimately contain firewall regexes or negative test fixtures.
FIREWALL_SELF_FILE = "bin/freepvr-provenance-firewall.py"
FIREWALL_TEST_FILE = "bin/test_freepvr_provenance_firewall.py"
FIREWALL_ALLOWLIST_FILE = "bin/freepvr-provenance-allowlist.json"
RULE2_SPIRV_EXEMPT_FILES = frozenset({FIREWALL_SELF_FILE, FIREWALL_TEST_FILE, FIREWALL_ALLOWLIST_FILE})
RULE3_EXEMPT_FILES = frozenset({FIREWALL_SELF_FILE, FIREWALL_TEST_FILE})
RULE1_EXEMPT_FILES = frozenset({FIREWALL_TEST_FILE})

HUNK_NEW_LINE_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")


@dataclass(frozen=True, order=True)
class Finding:
    path: str
    line: int
    rule: str
    detail: str

    def format_line(self) -> str:
        return f"{self.path}:{self.line}: {self.rule}: {self.detail}"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _rel_posix(path: Path, repo_root: Path) -> str:
    return path.relative_to(repo_root).as_posix()


def load_allowlist(allowlist_path: Path, *, required: bool) -> tuple[dict[str, dict[str, Any]], list[Finding]]:
    findings: list[Finding] = []
    if not allowlist_path.is_file():
        if required:
            findings.append(
                Finding(
                    path=str(allowlist_path),
                    line=1,
                    rule="rule2-allowlist-error",
                    detail="allowlist file not found",
                )
            )
        return {}, findings

    try:
        doc = json.loads(allowlist_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        findings.append(
            Finding(
                path=str(allowlist_path),
                line=1,
                rule="rule2-allowlist-error",
                detail=f"invalid allowlist JSON: {exc}",
            )
        )
        return {}, findings

    entries = doc.get("entries") if isinstance(doc, dict) else None
    if not isinstance(entries, list):
        findings.append(
            Finding(
                path=str(allowlist_path),
                line=1,
                rule="rule2-allowlist-error",
                detail="allowlist JSON must contain an 'entries' list",
            )
        )
        return {}, findings

    by_path: dict[str, dict[str, Any]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            findings.append(
                Finding(
                    path=str(allowlist_path),
                    line=1,
                    rule="rule2-allowlist-error",
                    detail="allowlist entry must be a JSON object",
                )
            )
            continue
        epath = entry.get("path")
        esha = entry.get("sha256")
        sources = entry.get("sources")
        if (
            not isinstance(epath, str)
            or not epath
            or not isinstance(esha, str)
            or len(esha) != 64
            or not isinstance(sources, list)
        ):
            findings.append(
                Finding(
                    path=str(allowlist_path),
                    line=1,
                    rule="rule2-allowlist-error",
                    detail=f"malformed allowlist entry: {epath!r}",
                )
            )
            continue
        by_path[epath] = entry

    return by_path, findings


def collect_scan_files(repo_root: Path) -> list[Path]:
    seen: set[Path] = set()
    files: list[Path] = []

    def _add(p: Path) -> None:
        if p.is_file() and not p.is_symlink():
            if p not in seen:
                seen.add(p)
                files.append(p)

    img_dir = repo_root / "src" / "imagination"
    if img_dir.is_dir():
        for root, dirs, filenames in os.walk(img_dir):
            dirs[:] = sorted(d for d in dirs if d != ".git")
            for fname in sorted(filenames):
                _add(Path(root) / fname)

    bin_dir = repo_root / "bin"
    if bin_dir.is_dir():
        for p in sorted(bin_dir.glob("freepvr*")):
            _add(p)

    wf_dir = repo_root / ".github" / "workflows"
    if wf_dir.is_dir():
        for p in sorted(wf_dir.glob("freepvr*")):
            _add(p)

    files.sort(key=lambda p: _rel_posix(p, repo_root))
    return files


def _compile_denylist_regex(env_regex: str | None) -> tuple[re.Pattern[str] | None, Finding | None]:
    raw = (env_regex or "").strip()
    if not raw:
        return None, None
    try:
        return re.compile(raw, re.IGNORECASE), None
    except re.error as exc:
        return None, Finding(
            path="<env:FIREWALL_DENYLIST_REGEX>",
            line=1,
            rule="rule3-denylist-error",
            detail=f"invalid FIREWALL_DENYLIST_REGEX: {exc}",
        )


def _scan_text_line(
    rel_path: str,
    line_no: int,
    line_text: str,
    denylist_re: re.Pattern[str] | None,
    *,
    check_rule1: bool = True,
    check_rule3: bool = True,
) -> list[Finding]:
    findings: list[Finding] = []
    if check_rule1 and rel_path not in RULE1_EXEMPT_FILES:
        m = PROHIBITED_PROVENANCE_RE.search(line_text)
        if m:
            findings.append(
                Finding(
                    path=rel_path,
                    line=line_no,
                    rule="rule1-provenance-marker",
                    detail=f"prohibited provenance marker '{m.group(0)}'",
                )
            )

    if check_rule3 and rel_path not in RULE3_EXEMPT_FILES:
        for rule_name, pattern in RULE3_PATTERNS:
            m = pattern.search(line_text)
            if m:
                findings.append(
                    Finding(
                        path=rel_path,
                        line=line_no,
                        rule=rule_name,
                        detail=f"prohibited public-roads/secret match '{m.group(0)}'",
                    )
                )
        if denylist_re is not None:
            m = denylist_re.search(line_text)
            if m:
                findings.append(
                    Finding(
                        path=rel_path,
                        line=line_no,
                        rule="rule3-denylist",
                        detail="matched FIREWALL_DENYLIST_REGEX",
                    )
                )
    return findings


def _verify_spirv_allowlist(
    rel_path: str,
    abs_path: Path,
    repo_root: Path,
    allowlist: dict[str, dict[str, Any]],
    magic_lines: list[int],
) -> list[Finding]:
    entry = allowlist.get(rel_path)
    if entry is None:
        return [
            Finding(
                path=rel_path,
                line=ln,
                rule="rule2-spirv-magic",
                detail="unallowlisted SPIR-V magic 0x07230203 outside src/imagination/tests/",
            )
            for ln in magic_lines
        ]

    findings: list[Finding] = []
    actual_sha = sha256_file(abs_path)
    expected_sha = entry["sha256"].lower()
    if actual_sha != expected_sha:
        findings.append(
            Finding(
                path=rel_path,
                line=magic_lines[0],
                rule="rule2-spirv-allowlist",
                detail=f"allowlisted SHA-256 mismatch (expected {expected_sha}, got {actual_sha})",
            )
        )

    for src in entry["sources"]:
        if not isinstance(src, dict) or not isinstance(src.get("path"), str) or not isinstance(src.get("sha256"), str):
            findings.append(
                Finding(
                    path=rel_path,
                    line=1,
                    rule="rule2-spirv-allowlist",
                    detail="malformed source entry in allowlist",
                )
            )
            continue
        src_rel = src["path"]
        src_expected = src["sha256"].lower()
        src_abs = repo_root / src_rel
        if not src_abs.is_file():
            findings.append(
                Finding(
                    path=rel_path,
                    line=1,
                    rule="rule2-spirv-allowlist",
                    detail=f"allowlisted source missing on disk: {src_rel}",
                )
            )
            continue
        src_actual = sha256_file(src_abs)
        if src_actual != src_expected:
            findings.append(
                Finding(
                    path=src_rel,
                    line=1,
                    rule="rule2-spirv-allowlist",
                    detail=(
                        f"allowlisted source SHA-256 mismatch for {rel_path} "
                        f"(expected {src_expected}, got {src_actual})"
                    ),
                )
            )
    return findings


def scan_file(
    abs_path: Path,
    repo_root: Path,
    allowlist: dict[str, dict[str, Any]],
    denylist_re: re.Pattern[str] | None,
) -> list[Finding]:
    rel_path = _rel_posix(abs_path, repo_root)
    findings: list[Finding] = []

    is_under_img = rel_path.startswith("src/imagination/")
    is_under_img_tests = rel_path.startswith("src/imagination/tests/")

    # Rule 2a: Forbidden binary extensions under src/imagination/
    ext = abs_path.suffix.lower()
    if is_under_img and ext in FORBIDDEN_BINARY_EXTENSIONS:
        findings.append(
            Finding(
                path=rel_path,
                line=1,
                rule="rule2-opaque-binary",
                detail=f"forbidden binary extension '{ext}' under src/imagination/",
            )
        )

    try:
        raw = abs_path.read_bytes()
    except OSError as exc:
        findings.append(
            Finding(
                path=rel_path,
                line=1,
                rule="io-error",
                detail=f"failed to read file: {exc}",
            )
        )
        return findings

    # Detect binary vs text content.
    is_binary = b"\x00" in raw[:8192]
    if is_binary:
        if (
            not is_under_img_tests
            and rel_path not in RULE2_SPIRV_EXEMPT_FILES
            and (SPIRV_MAGIC_RAW_LE in raw or SPIRV_MAGIC_RAW_BE in raw)
        ):
            findings.extend(_verify_spirv_allowlist(rel_path, abs_path, repo_root, allowlist, [1]))
        return findings

    text = raw.decode("utf-8", errors="replace")
    magic_lines: list[int] = []
    check_spirv = (not is_under_img_tests) and (rel_path not in RULE2_SPIRV_EXEMPT_FILES)

    for line_no, line_text in enumerate(text.splitlines(), start=1):
        findings.extend(_scan_text_line(rel_path, line_no, line_text, denylist_re))
        if check_spirv and SPIRV_MAGIC_TEXT_RE.search(line_text):
            magic_lines.append(line_no)

    if magic_lines:
        findings.extend(_verify_spirv_allowlist(rel_path, abs_path, repo_root, allowlist, magic_lines))

    return findings


def scan_git_base_ref(
    repo_root: Path,
    base_ref: str,
    denylist_re: re.Pattern[str] | None,
) -> list[Finding]:
    findings: list[Finding] = []

    verify = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "--verify", f"{base_ref}^{{commit}}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if verify.returncode != 0:
        findings.append(
            Finding(
                path="<git>",
                line=1,
                rule="git-base-ref-error",
                detail=f"failed to resolve --base-ref '{base_ref}': {verify.stderr.strip()}",
            )
        )
        return findings

    # Scan added lines in PR diff (prefer three-dot merge-base diff, fallback to two-dot).
    diff_proc = subprocess.run(
        ["git", "-C", str(repo_root), "diff", "--unified=0", "--no-color", f"{base_ref}...HEAD"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if diff_proc.returncode != 0:
        diff_proc = subprocess.run(
            ["git", "-C", str(repo_root), "diff", "--unified=0", "--no-color", f"{base_ref}..HEAD"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    if diff_proc.returncode != 0:
        findings.append(
            Finding(
                path="<git>",
                line=1,
                rule="git-diff-error",
                detail=f"git diff against '{base_ref}' failed: {diff_proc.stderr.strip()}",
            )
        )
    else:
        cur_path: str | None = None
        cur_line = 0
        for raw_line in diff_proc.stdout.splitlines():
            if raw_line.startswith("+++ b/"):
                cur_path = raw_line[6:]
                cur_line = 0
            elif raw_line.startswith("+++ /dev/null"):
                cur_path = None
                cur_line = 0
            elif raw_line.startswith("@@ "):
                m = HUNK_NEW_LINE_RE.match(raw_line)
                if m:
                    cur_line = int(m.group(1))
            elif raw_line.startswith("+") and not raw_line.startswith("+++"):
                if cur_path is not None:
                    added_text = raw_line[1:]
                    findings.extend(
                        _scan_text_line(cur_path, max(cur_line, 1), added_text, denylist_re)
                    )
                    cur_line += 1

    # Scan commit messages in base_ref..HEAD.
    log_proc = subprocess.run(
        ["git", "-C", str(repo_root), "log", "--format=%H%x1f%B%x1e", f"{base_ref}..HEAD"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if log_proc.returncode != 0:
        findings.append(
            Finding(
                path="<git>",
                line=1,
                rule="git-log-error",
                detail=f"git log against '{base_ref}' failed: {log_proc.stderr.strip()}",
            )
        )
    else:
        for record in log_proc.stdout.split("\x1e"):
            record = record.strip("\n")
            if not record or "\x1f" not in record:
                continue
            sha, msg = record.split("\x1f", 1)
            short_sha = sha.strip()[:12]
            for line_no, msg_line in enumerate(msg.splitlines(), start=1):
                findings.extend(
                    _scan_text_line(f"commit:{short_sha}", line_no, msg_line, denylist_re)
                )

    return findings


def run_firewall(
    repo_root: Path,
    allowlist_path: Path | None = None,
    base_ref: str | None = None,
    denylist_regex: str | None = None,
) -> tuple[list[Finding], int]:
    root = repo_root.resolve()
    explicit_allowlist = allowlist_path is not None
    al_path = allowlist_path.resolve() if allowlist_path is not None else (root / "bin" / "freepvr-provenance-allowlist.json")

    findings: list[Finding] = []
    allowlist, al_findings = load_allowlist(al_path, required=explicit_allowlist)
    findings.extend(al_findings)

    env_val = os.environ.get("FIREWALL_DENYLIST_REGEX") if denylist_regex is None else denylist_regex
    denylist_re, deny_finding = _compile_denylist_regex(env_val)
    if deny_finding is not None:
        findings.append(deny_finding)

    scan_files = collect_scan_files(root)
    for abs_path in scan_files:
        findings.extend(scan_file(abs_path, root, allowlist, denylist_re))

    if base_ref:
        findings.extend(scan_git_base_ref(root, base_ref, denylist_re))

    unique_findings = sorted(set(findings))
    return unique_findings, len(scan_files)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="FreePVR clean-room provenance, binary allowlist, and Public Roads firewall"
    )
    parser.add_argument("--repo-root", type=Path, default=Path("."), help="Repository root directory")
    parser.add_argument("--allowlist", type=Path, default=None, help="Path to SPIR-V allowlist JSON")
    parser.add_argument("--base-ref", default=None, help="Optional git base ref to scan PR diff and commit messages")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")
    args = parser.parse_args(argv)

    findings, scanned_count = run_firewall(
        repo_root=args.repo_root,
        allowlist_path=args.allowlist,
        base_ref=args.base_ref,
    )

    if args.as_json:
        payload = {
            "ok": len(findings) == 0,
            "scanned_files": scanned_count,
            "findings": [asdict(f) for f in findings],
        }
        print(json.dumps(payload, indent=2))
    else:
        if findings:
            for f in findings:
                print(f.format_line())
        else:
            print(f"OK: 0 provenance firewall findings ({scanned_count} files scanned)")

    return 0 if not findings else 1


if __name__ == "__main__":
    raise SystemExit(main())
