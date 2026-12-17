#!/usr/bin/env bash
# Zero-UI non-PII Stage 0 proof-bundle exporter for unrooted Android devices.
# Generated-by: LLM

set -euo pipefail

SERIAL=""
ADPKG_PATH=""
OUT_PATH=""
DRY_RUN=0
APP_PACKAGE=""
WRAPPER_VERSION=""
NOTES=""

usage() {
   cat <<'EOF'
Usage:
  freepvr-proof-bundle.sh --dry-run --out <path.json>
  freepvr-proof-bundle.sh --serial <adb-serial> [--adpkg <file.adpkg.zip>] [--app-package <pkg>] [--wrapper-version <ver>] --out <path.json>

Captures ONLY non-PII hardware/OS/driver telemetry selectors (device codename,
SoC model, API level, page size, build fingerprint, artifact SHA-256, and
Vulkan capability summary when available). Never reads accounts, tokens, or PII.
EOF
}

while [[ $# -gt 0 ]]; do
   case "$1" in
      --serial) SERIAL="${2:-}"; shift 2 ;;
      --adpkg) ADPKG_PATH="${2:-}"; shift 2 ;;
      --out) OUT_PATH="${2:-}"; shift 2 ;;
      --app-package) APP_PACKAGE="${2:-}"; shift 2 ;;
      --wrapper-version) WRAPPER_VERSION="${2:-}"; shift 2 ;;
      --notes) NOTES="${2:-}"; shift 2 ;;
      --dry-run) DRY_RUN=1; shift ;;
      -h|--help) usage; exit 0 ;;
      *) echo "ERROR: unknown argument: $1" >&2; exit 1 ;;
   esac
done

if [[ -z "$OUT_PATH" ]]; then
   echo "ERROR: --out <path.json> is required" >&2
   exit 1
fi

ADPKG_SHA=""
if [[ -n "$ADPKG_PATH" ]]; then
   if [[ ! -f "$ADPKG_PATH" ]]; then
      echo "ERROR: --adpkg not found: $ADPKG_PATH" >&2
      exit 1
   fi
   ADPKG_SHA="$(python3 -c 'import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())' "$ADPKG_PATH")"
fi

if (( DRY_RUN )); then
   DEVICE_PROP="dry-run-device"
   SOC_MODEL="Tensor G6"
   API_LEVEL="37"
   PAGE_SIZE="16384"
   FINGERPRINT="google/dryrun/dryrun:17/DRYRUN/0:user/release-keys"
   VULKAN_SUMMARY="dry-run: no device queried"
else
   if [[ -z "$SERIAL" ]]; then
      echo "ERROR: --serial <adb-serial> is required unless --dry-run is set" >&2
      exit 1
   fi
   command -v adb >/dev/null 2>&1 || { echo "ERROR: adb not found on PATH" >&2; exit 1; }
   adb_prop() {
      adb -s "$SERIAL" shell getprop "$1" 2>/dev/null | tr -d '\r\n'
   }
   DEVICE_PROP="$(adb_prop ro.product.device)"
   SOC_MODEL="$(adb_prop ro.soc.model)"
   API_LEVEL="$(adb_prop ro.build.version.sdk)"
   PAGE_SIZE="$(adb -s "$SERIAL" shell getconf PAGESIZE 2>/dev/null | tr -d '\r\n')"
   FINGERPRINT="$(adb_prop ro.build.fingerprint)"
   VULKAN_SUMMARY="$(adb -s "$SERIAL" shell 'dumpsys gpu 2>/dev/null | head -n 40' 2>/dev/null | tr -d '\r' || true)"
fi

mkdir -p "$(dirname "$OUT_PATH")"
python3 - "$OUT_PATH" "$DRY_RUN" "$DEVICE_PROP" "$SOC_MODEL" "$API_LEVEL" "$PAGE_SIZE" "$FINGERPRINT" "$ADPKG_SHA" "$APP_PACKAGE" "$WRAPPER_VERSION" "$NOTES" "$VULKAN_SUMMARY" <<'PY'
import datetime as dt
import json
import sys
from pathlib import Path

(
    out_path,
    dry_run,
    device_prop,
    soc_model,
    api_level,
    page_size,
    fingerprint,
    adpkg_sha,
    app_package,
    wrapper_version,
    notes,
    vulkan_summary,
) = sys.argv[1:13]

bundle = {
    "schemaVersion": 1,
    "dryRun": bool(int(dry_run)),
    "capturedAt": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
    "selector": {
        "abi": "arm64-v8a",
        "deviceCodename": device_prop,
        "socModel": soc_model,
        "apiLevel": int(api_level) if api_level.isdigit() else api_level,
        "pageSizeBytes": int(page_size) if page_size.isdigit() else page_size,
        "buildFingerprint": fingerprint,
    },
    "artifact": {
        "adpkgSha256": adpkg_sha or None,
    },
    "application": {
        "appPackage": app_package or None,
        "wrapperVersion": wrapper_version or None,
    },
    "vulkanSummary": vulkan_summary,
    "notes": notes or None,
}
Path(out_path).write_text(json.dumps(bundle, sort_keys=True, indent=2) + "\n", encoding="utf-8")
print(out_path)
PY
