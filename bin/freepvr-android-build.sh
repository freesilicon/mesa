#!/usr/bin/env bash
# Copyright © 2026 FreeSilicon.org
# SPDX-License-Identifier: MIT
#
# Clean-room Android ARM64 API 35 LL-NDK build, verification, and packaging
# script for the Mesa PowerVR (FreePVR) Volcanic Vulkan ICD.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

API_LEVEL=35
BUILD_DIR="$REPO_ROOT/build-freepvr-android-arm64"
OUT_DIR=""
ADPKG_OUT=""
TERMUX_OUT=""
NDK_ROOT="${ANDROID_NDK_ROOT:-${ANDROID_NDK_HOME:-${ANDROID_NDK_LATEST_HOME:-}}}"
SDK_ROOT="${ANDROID_SDK_ROOT:-${ANDROID_HOME:-}}"
ZIPALIGN_BIN="${ZIPALIGN:-}"
MESON_BIN="${MESON:-}"
PRECOMP_DIR=""
BUILD_PRECOMP=0
USE_CCACHE=0
RECONFIGURE=0
WIPE=0
JOBS=""
DRIVER_NAME="FreePVR — FreeSilicon.org"
DRIVER_VERSION=""
TERMUX_ICD_LIB_PATH="."
VERIFY_ONLY=""
PACKAGE_ONLY=""
_CLEANUP_TMP_DIR=""

cleanup_tmp() {
   if [[ -n "${_CLEANUP_TMP_DIR:-}" && -d "$_CLEANUP_TMP_DIR" ]]; then
      rm -rf "$_CLEANUP_TMP_DIR"
   fi
}
trap cleanup_tmp EXIT

usage() {
   cat <<'EOF'
Usage:
  freepvr-android-build.sh [options]
  freepvr-android-build.sh --verify-only <path/to/libvulkan_powervr_mesa.so> [options]
  freepvr-android-build.sh --package-only <path/to/libvulkan_powervr_mesa.so> [options]

Builds, verifies, and packages libvulkan_powervr_mesa.so for Android ARM64
(NDK API 35, 16 KiB pages, AArch64 BTI/PAC, strict public LL-NDK DT_NEEDED).

Options:
  --build-dir <dir>           Meson build directory (default: <repo>/build-freepvr-android-arm64)
  --out-dir <dir>             Output directory for packaged artifacts (default: <build-dir>/dist)
  --adpkg-out <path>          Explicit output path for the 16 KiB-aligned .adpkg.zip
  --termux-out <path>         Explicit output path for the Termux .tar.gz archive
  --ndk-root <dir>            Android NDK root (default: $ANDROID_NDK_ROOT / auto-detected)
  --sdk-root <dir>            Android SDK root (default: $ANDROID_SDK_ROOT / auto-detected)
  --zipalign <path>           Path to zipalign from Android SDK build-tools >= 35
  --meson <path>              Path to meson (>= 1.7.0)
  --precomp-dir <dir>         Directory containing host mesa_clc, vtn_bindgen2, pco_clc,
                              and pdsc_precomp (either flat bin dir or Mesa host build dir)
  --build-precomp             Build host precomp compilers automatically into <build-dir>-precomp
  --api-level <N>             Android API level (default: 35; must be >= 35)
  --driver-name <name>        ADPKG meta.json name (default: "FreePVR — FreeSilicon.org")
  --driver-version <ver>      ADPKG meta.json driverVersion (default: <VERSION>-<short-sha>)
  --termux-icd-lib-path <dir> library_path directory prefix in freepvr_icd.aarch64.json (default: ".")
  --ccache                    Wrap NDK clang/clang++ with ccache when available
  --reconfigure               Pass --reconfigure to an existing build directory
  --wipe                      Pass --wipe to an existing build directory
  -j, --jobs <N>              Parallel compile jobs
  --verify-only <so>          Only run strict ELF/16 KiB/BTI+PAC/symbols/clean-room gates on <so>
  --package-only <so>         Run strict gates and package an already-built <so>
  -h, --help                  Show this help text
EOF
}

die() {
   echo "ERROR: $*" >&2
   exit 1
}

require_arg() {
   local opt="$1"
   local val="${2:-}"
   if [[ -z "$val" ]]; then
      die "Missing value for $opt"
   fi
}

while [[ $# -gt 0 ]]; do
   case "$1" in
      --build-dir)
         require_arg "$1" "${2:-}"
         BUILD_DIR="$2"
         shift 2
         ;;
      --out-dir)
         require_arg "$1" "${2:-}"
         OUT_DIR="$2"
         shift 2
         ;;
      --adpkg-out)
         require_arg "$1" "${2:-}"
         ADPKG_OUT="$2"
         shift 2
         ;;
      --termux-out)
         require_arg "$1" "${2:-}"
         TERMUX_OUT="$2"
         shift 2
         ;;
      --ndk-root)
         require_arg "$1" "${2:-}"
         NDK_ROOT="$2"
         shift 2
         ;;
      --sdk-root)
         require_arg "$1" "${2:-}"
         SDK_ROOT="$2"
         shift 2
         ;;
      --zipalign)
         require_arg "$1" "${2:-}"
         ZIPALIGN_BIN="$2"
         shift 2
         ;;
      --meson)
         require_arg "$1" "${2:-}"
         MESON_BIN="$2"
         shift 2
         ;;
      --precomp-dir)
         require_arg "$1" "${2:-}"
         PRECOMP_DIR="$2"
         shift 2
         ;;
      --build-precomp)
         BUILD_PRECOMP=1
         shift
         ;;
      --api-level)
         require_arg "$1" "${2:-}"
         API_LEVEL="$2"
         shift 2
         ;;
      --driver-name)
         require_arg "$1" "${2:-}"
         DRIVER_NAME="$2"
         shift 2
         ;;
      --driver-version)
         require_arg "$1" "${2:-}"
         DRIVER_VERSION="$2"
         shift 2
         ;;
      --termux-icd-lib-path)
         require_arg "$1" "${2:-}"
         TERMUX_ICD_LIB_PATH="$2"
         shift 2
         ;;
      --ccache)
         USE_CCACHE=1
         shift
         ;;
      --reconfigure)
         RECONFIGURE=1
         shift
         ;;
      --wipe)
         WIPE=1
         shift
         ;;
      -j|--jobs)
         require_arg "$1" "${2:-}"
         JOBS="$2"
         shift 2
         ;;
      --verify-only)
         require_arg "$1" "${2:-}"
         VERIFY_ONLY="$2"
         shift 2
         ;;
      --package-only)
         require_arg "$1" "${2:-}"
         PACKAGE_ONLY="$2"
         shift 2
         ;;
      -h|--help)
         usage
         exit 0
         ;;
      *)
         die "Unknown argument: $1 (use --help)"
         ;;
   esac
done

if [[ -n "$VERIFY_ONLY" && -n "$PACKAGE_ONLY" ]]; then
   die "--verify-only and --package-only are mutually exclusive"
fi

if ! [[ "$API_LEVEL" =~ ^[0-9]+$ ]] || (( API_LEVEL < 35 )); then
   die "--api-level must be an integer >= 35 (got: $API_LEVEL)"
fi

if [[ -n "$JOBS" ]] && ! [[ "$JOBS" =~ ^[1-9][0-9]*$ ]]; then
   die "--jobs must be a positive integer (got: $JOBS)"
fi

to_abs_path() {
   local p="$1"
   if [[ -z "$p" || "$p" == /* ]]; then
      printf '%s\n' "$p"
   else
      printf '%s/%s\n' "$PWD" "$p"
   fi
}

BUILD_DIR="$(to_abs_path "$BUILD_DIR")"
OUT_DIR="$(to_abs_path "$OUT_DIR")"
ADPKG_OUT="$(to_abs_path "$ADPKG_OUT")"
TERMUX_OUT="$(to_abs_path "$TERMUX_OUT")"
PRECOMP_DIR="$(to_abs_path "$PRECOMP_DIR")"
VERIFY_ONLY="$(to_abs_path "$VERIFY_ONLY")"
PACKAGE_ONLY="$(to_abs_path "$PACKAGE_ONLY")"

detect_host_prebuilt() {
   case "$(uname -s)" in
      Linux)  echo "linux-x86_64" ;;
      Darwin) echo "darwin-x86_64" ;;
      *)      die "Unsupported host OS: $(uname -s)" ;;
   esac
}

HOST_PREBUILT="$(detect_host_prebuilt)"

detect_sdk_root() {
   if [[ -n "$SDK_ROOT" && -d "$SDK_ROOT" ]]; then
      echo "$SDK_ROOT"
      return 0
   fi
   local cand
   for cand in \
      "$HOME/Library/Android/sdk" \
      "$HOME/Android/Sdk" \
      "/usr/local/lib/android/sdk"; do
      if [[ -d "$cand" ]]; then
         echo "$cand"
         return 0
      fi
   done
   return 1
}

SDK_ROOT="$(detect_sdk_root || true)"

detect_ndk_root() {
   local cand
   if [[ -n "$NDK_ROOT" ]]; then
      if [[ -x "$NDK_ROOT/toolchains/llvm/prebuilt/$HOST_PREBUILT/bin/aarch64-linux-android${API_LEVEL}-clang" ]]; then
         echo "$NDK_ROOT"
         return 0
      fi
      die "Android NDK at '$NDK_ROOT' lacks aarch64-linux-android${API_LEVEL}-clang for $HOST_PREBUILT"
   fi

   if [[ -n "$SDK_ROOT" && -d "$SDK_ROOT/ndk" ]]; then
      # Prefer newest NDK version directory containing the requested API level clang.
      while IFS= read -r cand; do
         if [[ -x "$cand/toolchains/llvm/prebuilt/$HOST_PREBUILT/bin/aarch64-linux-android${API_LEVEL}-clang" ]]; then
            echo "$cand"
            return 0
         fi
      done < <(find "$SDK_ROOT/ndk" -mindepth 1 -maxdepth 1 -type d | sort -Vr)
   fi

   die "Android NDK with API $API_LEVEL not found. Set ANDROID_NDK_ROOT or pass --ndk-root."
}

detect_zipalign() {
   if [[ -n "$ZIPALIGN_BIN" ]]; then
      [[ -x "$ZIPALIGN_BIN" ]] || die "zipalign not executable: $ZIPALIGN_BIN"
      echo "$ZIPALIGN_BIN"
      return 0
   fi
   if command -v zipalign >/dev/null 2>&1; then
      command -v zipalign
      return 0
   fi
   if [[ -n "$SDK_ROOT" && -d "$SDK_ROOT/build-tools" ]]; then
      local bt ver major
      while IFS= read -r bt; do
         ver="$(basename "$bt")"
         major="${ver%%.*}"
         if [[ "$major" =~ ^[0-9]+$ ]] && (( major >= 35 )) && [[ -x "$bt/zipalign" ]]; then
            echo "$bt/zipalign"
            return 0
         fi
      done < <(find "$SDK_ROOT/build-tools" -mindepth 1 -maxdepth 1 -type d | sort -Vr)
   fi
   die "zipalign from Android SDK build-tools >= 35 (required for -P 16) not found. Set ZIPALIGN or pass --zipalign."
}

detect_meson() {
   if [[ -n "$MESON_BIN" ]]; then
      [[ -x "$MESON_BIN" ]] || die "meson not executable: $MESON_BIN"
      echo "$MESON_BIN"
      return 0
   fi
   if command -v meson >/dev/null 2>&1; then
      command -v meson
      return 0
   fi
   die "meson (>= 1.7.0) not found in PATH. Set MESON or pass --meson."
}

resolve_precomp_tool() {
   local name="$1"
   local rel_build_path="$2"
   local dir="$3"
   if [[ -n "$dir" ]]; then
      if [[ -x "$dir/$name" ]]; then
         echo "$dir/$name"
         return 0
      fi
      if [[ -x "$dir/$rel_build_path" ]]; then
         echo "$dir/$rel_build_path"
         return 0
      fi
      return 1
   fi
   if command -v "$name" >/dev/null 2>&1; then
      command -v "$name"
      return 0
   fi
   return 1
}

build_host_precomp() {
   local meson_exe="$1"
   local precomp_build_dir="${BUILD_DIR}-precomp"
   echo "=== Building host precomp compilers in $precomp_build_dir ==="
   local setup_args=(
      "$precomp_build_dir"
      "$REPO_ROOT"
      -Dbuildtype=release
      -Dplatforms=
      -Dgallium-drivers=
      -Dvulkan-drivers=imagination
      -Dimagination-srv=true
      -Dxmlconfig=disabled
      -Dexpat=disabled
      -Dmesa-clc=enabled
      -Dmesa-clc-bundle-headers=enabled
      -Dprecomp-compiler=enabled
      -Dallow-fallback-for=libdrm
   )
   if [[ -f "$precomp_build_dir/build.ninja" ]]; then
      "$meson_exe" setup --reconfigure "${setup_args[@]}"
   else
      "$meson_exe" setup "${setup_args[@]}"
   fi

   local compile_args=(-C "$precomp_build_dir")
   if [[ -n "$JOBS" ]]; then
      compile_args+=(-j "$JOBS")
   fi
   "$meson_exe" compile "${compile_args[@]}" \
      src/compiler/clc/mesa_clc \
      src/compiler/spirv/vtn_bindgen2 \
      src/imagination/pco/uscgen/pco_clc \
      src/imagination/pdsc/pdsc_precomp

   PRECOMP_DIR="$precomp_build_dir"
}

verify_icd_so() {
   local so_path="$1"
   local readelf_bin="$2"
   local nm_bin="$3"

   [[ -f "$so_path" ]] || die "ICD library not found: $so_path"
   echo "=== Verifying Android ARM64 LL-NDK ELF gates: $so_path ==="

   local hdr phdrs notes dyn dynsyms
   hdr="$("$readelf_bin" -h "$so_path")"
   phdrs="$("$readelf_bin" -lW "$so_path")"
   notes="$("$readelf_bin" -n "$so_path")"
   dyn="$("$readelf_bin" -d "$so_path")"
   dynsyms="$("$nm_bin" -DgP "$so_path")"

   python3 - "$so_path" "$hdr" "$phdrs" "$notes" "$dyn" "$dynsyms" <<'PY'
import re
import sys

so_path, hdr, phdrs, notes, dyn, dynsyms = sys.argv[1:7]

# 1. ELF64 little-endian AArch64 shared object check.
if "ELF64" not in hdr or "little endian" not in hdr.lower() or "DYN" not in hdr or "AArch64" not in hdr:
    sys.exit(f"FAIL: expected ELF64 little-endian AArch64 DYN shared object: {so_path}\n{hdr}")
print("PASS [ELF header] ELF64 little-endian AArch64 shared object")

# 2. Strict DT_NEEDED allowlist (public Android LL-NDK / NDK API 35 only).
allowed_needed = {
    "liblog.so",
    "libnativewindow.so",
    "libsync.so",
    "libz.so",
    "libm.so",
    "libdl.so",
    "libc.so",
}
needed = re.findall(r"\(NEEDED\)\s+Shared library:\s+\[([^\]]+)\]", dyn)
if not needed:
    sys.exit(f"FAIL: no DT_NEEDED entries found in {so_path}")
disallowed = [lib for lib in needed if lib not in allowed_needed]
if disallowed:
    sys.exit(
        f"FAIL: disallowed DT_NEEDED in {so_path}: {disallowed} "
        f"(allowed subset: {sorted(allowed_needed)})"
    )
print(f"PASS [DT_NEEDED] strictly public LL-NDK subset: {needed}")

# 3. Forbid DT_RPATH / DT_RUNPATH host or build-tree path leaks.
if re.search(r"\((RPATH|RUNPATH)\)", dyn):
    sys.exit(
        f"FAIL: unexpected DT_RPATH/DT_RUNPATH in {so_path} "
        "(stage with meson install to strip build-tree RUNPATH)"
    )
print("PASS [DT_RPATH/DT_RUNPATH] absent")

# 4. All PT_LOAD segments aligned to 16 KiB (0x4000) with congruent offset/vaddr.
loads = []
for line in phdrs.splitlines():
    parts = line.split()
    if parts and parts[0] == "LOAD":
        offset = int(parts[1], 0)
        vaddr = int(parts[2], 0)
        align = int(parts[-1], 0)
        loads.append((offset, vaddr, align))
if not loads:
    sys.exit(f"FAIL: no PT_LOAD segments found in {so_path}")
for offset, vaddr, align in loads:
    if align < 0x4000 or (align % 0x4000) != 0:
        sys.exit(
            f"FAIL: PT_LOAD alignment not 16 KiB-compatible in {so_path}: "
            f"{[hex(a) for _, _, a in loads]}"
        )
    if (vaddr - offset) % 0x4000 != 0:
        sys.exit(
            f"FAIL: PT_LOAD vaddr/offset not 16 KiB congruent in {so_path}: "
            f"offset={hex(offset)} vaddr={hex(vaddr)}"
        )
print(f"PASS [PT_LOAD] all {len(loads)} segments 16 KiB aligned ({[hex(a) for _, _, a in loads]})")

# 5. AArch64 BTI and PAC GNU property notes present.
prop_match = re.search(r"aarch64 feature:\s*(.+)", notes, re.IGNORECASE)
if not prop_match:
    sys.exit(f"FAIL: missing GNU property note with AArch64 features in {so_path}\n{notes}")
features = {tok.strip().upper() for tok in prop_match.group(1).split(",")}
if not {"BTI", "PAC"}.issubset(features):
    sys.exit(f"FAIL: missing BTI and/or PAC in AArch64 GNU properties: {sorted(features)}")
print(f"PASS [GNU properties] AArch64 features present: {sorted(features)}")

# 6. Exported dynamic symbols must match the exact Android HAL + Vulkan ICD surface.
expected_exports = {
    "HMI",
    "vk_icdGetInstanceProcAddr",
    "vk_icdNegotiateLoaderICDInterfaceVersion",
    "vk_icdGetPhysicalDeviceProcAddr",
}
exported = set()
for line in dynsyms.splitlines():
    parts = line.split()
    if len(parts) >= 2 and parts[1] != "U":
        exported.add(parts[0].split("@")[0])
missing = sorted(expected_exports - exported)
extra = sorted(exported - expected_exports)
if missing or extra:
    sys.exit(
        f"FAIL: exported dynamic symbol mismatch in {so_path}: "
        f"missing={missing}, extra={extra}"
    )
print(f"PASS [dynsyms] exact exported surface: {sorted(exported)}")

# 7. Clean-room binary hygiene: ensure no proprietary user-mode PowerVR DDK library strings.
with open(so_path, "rb") as f:
    data = f.read()
forbidden_ddk_refs = [
    b"libsrv_um.so",
    b"libIMGegl.so",
    b"libusc.so",
    b"libpvr_dri_support.so",
    b"libvulkan_powervr_img.so",
]
found_refs = [ref.decode("ascii") for ref in forbidden_ddk_refs if ref in data]
if found_refs:
    sys.exit(f"FAIL: proprietary user-mode library references found in {so_path}: {found_refs}")
print("PASS [clean-room binary] zero proprietary user-mode DDK library references")
PY

   # 8. Upstream Mesa symbols-check.py gate against Android ICD symbol list.
   python3 "$REPO_ROOT/bin/symbols-check.py" \
      --lib "$so_path" \
      --symbols-file "$REPO_ROOT/src/imagination/vulkan/pvr-icd-android-symbols.txt" \
      --nm "$nm_bin"
   echo "PASS [symbols-check.py] pvr-icd-android-symbols.txt verified"
}

package_artifacts() {
   local so_path="$1"
   local zipalign_exe="$2"

   local mesa_version git_sha artifact_tag
   mesa_version="$(tr -d '[:space:]' < "$REPO_ROOT/VERSION")"
   git_sha="$(git -C "$REPO_ROOT" rev-parse --short=8 HEAD 2>/dev/null || echo "unknown")"
   if [[ -z "$DRIVER_VERSION" ]]; then
      DRIVER_VERSION="${mesa_version}-${git_sha}"
   fi
   artifact_tag="$git_sha"

   if [[ -z "$OUT_DIR" ]]; then
      OUT_DIR="$BUILD_DIR/dist"
   fi
   mkdir -p "$OUT_DIR"

   if [[ -z "$ADPKG_OUT" ]]; then
      ADPKG_OUT="$OUT_DIR/freepvr-volcanic-android-arm64-${artifact_tag}.adpkg.zip"
   fi
   if [[ -z "$TERMUX_OUT" ]]; then
      TERMUX_OUT="$OUT_DIR/freepvr-volcanic-termux-aarch64-${artifact_tag}.tar.gz"
   fi

   _CLEANUP_TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/freepvr-pkg.XXXXXX")"
   local tmp_dir="$_CLEANUP_TMP_DIR"

   local lib_name="libvulkan_powervr_mesa.so"
   local icd_json="$tmp_dir/freepvr_icd.aarch64.json"
   local unaligned_zip="$tmp_dir/unaligned.adpkg.zip"

   # Generate Termux Vulkan ICD JSON using Mesa's official vk_icd_gen.py.
   python3 "$REPO_ROOT/src/vulkan/util/vk_icd_gen.py" \
      --api-version 1.4 \
      --xml "$REPO_ROOT/src/vulkan/registry/vk.xml" \
      --sizeof-pointer 8 \
      --icd-lib-path "$TERMUX_ICD_LIB_PATH" \
      --icd-filename "$lib_name" \
      --out "$icd_json"

   # L-02: Require canonical license/exception texts before packaging.
   # Flatten all texts into root-level NOTICE.txt + THIRD_PARTY_LICENSES.txt
   # so archives contain zero subdirectories/slashes for Android custom-driver
   # importers (e.g. ZipInputStream / adrenotools).
   local -a lic_rel_paths=(
      "MIT"
      "Apache-2.0"
      "exceptions/LLVM-exception"
      "BSL-1.0"
      "GPL-2.0-only"
      "exceptions/Linux-Syscall-Note"
   )
   local lic
   for lic in "${lic_rel_paths[@]}"; do
      [[ -f "$REPO_ROOT/licenses/$lic" ]] || die "Missing license file: $REPO_ROOT/licenses/$lic"
   done
   local notice_file="$tmp_dir/NOTICE.txt"
   local third_party_file="$tmp_dir/THIRD_PARTY_LICENSES.txt"
   cat > "$notice_file" <<EOF
FreePVR (Mesa PowerVR Volcanic Vulkan ICD) - Third-Party Notices
Source ref: ${DRIVER_VERSION}

Bundled components and applicable licenses:
- Core Mesa (src/imagination/, src/vulkan/, src/compiler/, src/util/, src/android_stub/):
  MIT (THIRD_PARTY_LICENSES.txt: MIT)
- libdrm 2.4.133 (subprojects/libdrm.wrap, statically linked, vendor drivers disabled):
  MIT (THIRD_PARTY_LICENSES.txt: MIT)
- Vulkan headers and registry (include/vulkan/*.h, src/vulkan/registry/vk.xml):
  Apache-2.0 OR MIT (THIRD_PARTY_LICENSES.txt: Apache-2.0, MIT)
- Android NDK libc++ (-static-libstdc++):
  Apache-2.0 WITH LLVM-exception (THIRD_PARTY_LICENSES.txt: Apache-2.0, exceptions/LLVM-exception)
- C11 <time.h> and <threads.h> support (src/c11/impl/time.c, src/c11/threads.h):
  BSL-1.0 (THIRD_PARTY_LICENSES.txt: BSL-1.0). On Android API >= 30, thrd_create is provided by
  Bionic so src/c11/impl/threads_posix.c is not compiled.
- Linux DRM/UAPI headers (include/drm-uapi/drm.h, drm_fourcc.h, pvr_drm.h, dma-buf.h):
  GPL-2.0-only WITH Linux-syscall-note / MIT
  (THIRD_PARTY_LICENSES.txt: GPL-2.0-only, exceptions/Linux-Syscall-Note, MIT)
  Note: include/drm-uapi/sync_file.h (GPL-1.0-or-later WITH Linux-syscall-note)
  is used only by host tests and is not included in the Android ICD.
- BLAKE3 1.8.2 (src/util/blake3/):
  CC0-1.0 OR Apache-2.0 OR Apache-2.0 WITH LLVM-exception
  (THIRD_PARTY_LICENSES.txt: Apache-2.0, exceptions/LLVM-exception)
- xxHash (src/util/xxhash.h): BSD-2-Clause (notice below)
- Berkeley SoftFloat Release 3e (src/util/softfloat.c): BSD-3-Clause (notice below)

Dynamic platform dependencies (not bundled; linked from Android via DT_NEEDED):
- liblog.so, libnativewindow.so, libsync.so, libz.so, libm.so, libdl.so, libc.so

Excluded optional dependencies (disabled at Android ICD configure time):
- expat, llvm, zstd, glx (SGI-B-2.0), xmlconfig, android-libbacktrace

------------------------------------------------------------------------------
xxHash - Extremely Fast Hash algorithm (src/util/xxhash.h)
Copyright (C) 2012-2023 Yann Collet

BSD 2-Clause License (https://www.opensource.org/licenses/bsd-license.php)

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

  * Redistributions of source code must retain the above copyright notice,
    this list of conditions and the following disclaimer.
  * Redistributions in binary form must reproduce the above copyright notice,
    this list of conditions and the following disclaimer in the documentation
    and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

------------------------------------------------------------------------------
Berkeley SoftFloat Release 3e (src/util/softfloat.c)
John R. Hauser, 2018 January 20

Copyright 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018 The Regents of the
University of California. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

  1. Redistributions of source code must retain the above copyright notice,
     this list of conditions, and the following disclaimer.
  2. Redistributions in binary form must reproduce the above copyright
     notice, this list of conditions, and the following disclaimer in the
     documentation and/or other materials provided with the distribution.
  3. Neither the name of the University nor the names of its contributors
     may be used to endorse or promote products derived from this software
     without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE REGENTS AND CONTRIBUTORS "AS IS" AND ANY
EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE, ARE
DISCLAIMED. IN NO EVENT SHALL THE REGENTS OR CONTRIBUTORS BE LIABLE FOR ANY
DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF
THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
EOF

   # Bundle all canonical license/exception texts into a single flat root-level file.
   python3 - "$DRIVER_VERSION" "$REPO_ROOT" "$third_party_file" "${lic_rel_paths[@]}" <<'PY' || die "THIRD_PARTY_LICENSES.txt generation failed"
import pathlib
import sys

driver_version, repo_root, out_path = sys.argv[1:4]
lic_rel_paths = sys.argv[4:]
sep = "=" * 78

parts = [
    f"FreePVR (Mesa PowerVR Volcanic Vulkan ICD) - Third-Party Licenses\n"
    f"Source ref: {driver_version}\n"
    f"\n"
    f"Verbatim canonical license and exception texts referenced by NOTICE.txt,\n"
    f"flattened into a single root-level file for compatibility with Android\n"
    f"custom-driver importers (e.g. ZipInputStream / adrenotools).\n"
]
for rel in lic_rel_paths:
    text = (pathlib.Path(repo_root) / "licenses" / rel).read_text(encoding="utf-8")
    body = text if text.endswith("\n") else text + "\n"
    parts.append(f"\n{sep}\n{rel}\n{sep}\n\n{body}")

pathlib.Path(out_path).write_text("".join(parts), encoding="utf-8")
PY

   # Pack unaligned .adpkg.zip with libvulkan_powervr_mesa.so ZIP_STORED for 16 KiB zipalign.
   python3 - "$DRIVER_NAME" "$DRIVER_VERSION" "$API_LEVEL" "$so_path" "$lib_name" "$unaligned_zip" "$notice_file" "$third_party_file" <<'PY' || die "ZIP packaging failed"
import json
import sys
import zipfile

driver_name, driver_version, api_level, so_path, lib_name, out_zip, notice_file, third_party_file = sys.argv[1:9]
lic_entries = [
    (notice_file, "NOTICE.txt"),
    (third_party_file, "THIRD_PARTY_LICENSES.txt"),
]
meta = {
    "schemaVersion": 1,
    "name": driver_name,
    "description": f"Clean-room Mesa PowerVR Volcanic Vulkan ICD for Android (API {api_level}, 16 KiB)",
    "author": "FreeSilicon.org",
    "packageVersion": "1",
    "vendor": "Mesa",
    "driverVersion": driver_version,
    "minApi": int(api_level),
    "libraryName": lib_name,
}
meta_bytes = (json.dumps(meta, indent=2, ensure_ascii=False) + "\n").encode("utf-8")

with zipfile.ZipFile(out_zip, "w") as zf:
    mi = zipfile.ZipInfo("meta.json", date_time=(2026, 1, 1, 0, 0, 0))
    mi.compress_type = zipfile.ZIP_DEFLATED
    mi.external_attr = 0o644 << 16
    zf.writestr(mi, meta_bytes)

    si = zipfile.ZipInfo(lib_name, date_time=(2026, 1, 1, 0, 0, 0))
    si.compress_type = zipfile.ZIP_STORED
    si.external_attr = 0o755 << 16
    with open(so_path, "rb") as f:
        zf.writestr(si, f.read())
    for src_path, arc_name in lic_entries:
        li = zipfile.ZipInfo(arc_name, date_time=(2026, 1, 1, 0, 0, 0))
        li.compress_type = zipfile.ZIP_DEFLATED
        li.external_attr = 0o644 << 16
        with open(src_path, "rb") as lf:
            zf.writestr(li, lf.read())
PY

   mkdir -p "$(dirname "$ADPKG_OUT")" "$(dirname "$TERMUX_OUT")"
   "$zipalign_exe" -f -P 16 4 "$unaligned_zip" "$ADPKG_OUT"
   "$zipalign_exe" -c -P 16 4 "$ADPKG_OUT"
   echo "PASS [zipalign -P 16 4] $ADPKG_OUT"

   # Build deterministic Termux tarball (flat root-only layout).
   python3 - "$so_path" "$icd_json" "$lib_name" "$TERMUX_OUT" "$notice_file" "$third_party_file" <<'PY' || die "Termux tar packaging failed"
import gzip
import io
import sys
import tarfile

so_path, icd_json, lib_name, out_tar, notice_file, third_party_file = sys.argv[1:7]
lic_entries = [
    (notice_file, "NOTICE.txt"),
    (third_party_file, "THIRD_PARTY_LICENSES.txt"),
]

def add_bytes(tf, arcname, data, mode):
    ti = tarfile.TarInfo(name=arcname)
    ti.size = len(data)
    ti.mode = mode
    ti.uid = 0
    ti.gid = 0
    ti.uname = ""
    ti.gname = ""
    ti.mtime = 0
    tf.addfile(ti, io.BytesIO(data))

with open(so_path, "rb") as f:
    so_bytes = f.read()
with open(icd_json, "rb") as f:
    json_bytes = f.read()
if not json_bytes.endswith(b"\n"):
    json_bytes += b"\n"

with open(out_tar, "wb") as raw_out, gzip.GzipFile(filename="", fileobj=raw_out, mode="wb", mtime=0) as gz:
    with tarfile.open(fileobj=gz, mode="w", format=tarfile.GNU_FORMAT) as tf:
        add_bytes(tf, lib_name, so_bytes, 0o755)
        add_bytes(tf, "freepvr_icd.aarch64.json", json_bytes, 0o644)
        for src_path, arc_name in lic_entries:
            with open(src_path, "rb") as lf:
                add_bytes(tf, arc_name, lf.read(), 0o644)
PY

   # Stage verified .so into OUT_DIR if not already there.
   local staged_so="$OUT_DIR/$lib_name"
   if [[ "$(cd "$(dirname "$so_path")" && pwd)/$(basename "$so_path")" != "$(cd "$OUT_DIR" && pwd)/$lib_name" ]]; then
      cp -f "$so_path" "$staged_so"
   fi

   # Verify packaged archives + emit and self-verify SHA256SUMS.txt.
   python3 - "$so_path" "$ADPKG_OUT" "$TERMUX_OUT" "$staged_so" "$OUT_DIR/SHA256SUMS.txt" "$DRIVER_NAME" "$API_LEVEL" "$REPO_ROOT" "${lic_rel_paths[@]}" <<'PY'
import hashlib
import json
import pathlib
import sys
import tarfile
import zipfile

so_path, adpkg_path, termux_path, staged_so, sums_path, expected_name, api_level, repo_root = sys.argv[1:9]
lic_rel_paths = sys.argv[9:]
expected_zip_entries = ["NOTICE.txt", "THIRD_PARTY_LICENSES.txt", "libvulkan_powervr_mesa.so", "meta.json"]
expected_tar_entries = ["NOTICE.txt", "THIRD_PARTY_LICENSES.txt", "freepvr_icd.aarch64.json", "libvulkan_powervr_mesa.so"]
exp_so_sha = hashlib.sha256(pathlib.Path(so_path).read_bytes()).hexdigest()

# Verify .adpkg.zip flat root-only layout, compression modes, metadata, verbatim licenses, and zero host path leaks.
with zipfile.ZipFile(adpkg_path, "r") as zf:
    raw_names = zf.namelist()
    slash_entries = [n for n in raw_names if "/" in n or "\\" in n]
    assert not slash_entries, f"ADPKG entries must be flat (no '/' or '\\\\'): {slash_entries}"
    names = sorted(raw_names)
    assert names == expected_zip_entries, f"Unexpected ADPKG entries: {names} != {expected_zip_entries}"
    so_info = zf.getinfo("libvulkan_powervr_mesa.so")
    assert so_info.compress_type == zipfile.ZIP_STORED, "libvulkan_powervr_mesa.so must be ZIP_STORED"
    for deflated_name in ("NOTICE.txt", "THIRD_PARTY_LICENSES.txt", "meta.json"):
        di = zf.getinfo(deflated_name)
        assert di.compress_type == zipfile.ZIP_DEFLATED, f"{deflated_name} must be ZIP_DEFLATED"
    adpkg_so_sha = hashlib.sha256(zf.read("libvulkan_powervr_mesa.so")).hexdigest()
    assert adpkg_so_sha == exp_so_sha, "ADPKG .so SHA-256 mismatch"
    meta_raw = zf.read("meta.json").decode("utf-8")
    assert "/Users/" not in meta_raw and "/home/" not in meta_raw, "Host path leak in meta.json"
    notice_raw = zf.read("NOTICE.txt").decode("utf-8")
    assert "/Users/" not in notice_raw and "/home/" not in notice_raw, "Host path leak in NOTICE.txt"
    third_party_raw = zf.read("THIRD_PARTY_LICENSES.txt").decode("utf-8")
    assert "/Users/" not in third_party_raw and "/home/" not in third_party_raw, (
        "Host path leak in THIRD_PARTY_LICENSES.txt"
    )
    for rel in lic_rel_paths:
        canonical = (pathlib.Path(repo_root) / "licenses" / rel).read_text(encoding="utf-8")
        assert canonical in third_party_raw, (
            f"Missing verbatim license/exception text for {rel} in THIRD_PARTY_LICENSES.txt"
        )
    meta = json.loads(meta_raw)
    assert meta["schemaVersion"] == 1, f"Unexpected schemaVersion: {meta}"
    assert meta["name"] == expected_name, f"Unexpected meta.json name: {meta}"
    assert meta["libraryName"] == "libvulkan_powervr_mesa.so", f"Unexpected libraryName: {meta}"
    assert meta["minApi"] == int(api_level), f"Unexpected minApi: {meta}"
print(
    f"PASS [ADPKG] {adpkg_path} (flat entries={names}, ZIP_STORED sha256={adpkg_so_sha[:16]}..., "
    f"{len(lic_rel_paths)} verbatim licenses in THIRD_PARTY_LICENSES.txt)"
)

# Verify Termux tarball flat root-only layout, ICD JSON, .so digest, notices, and zero host path leaks.
with tarfile.open(termux_path, "r:gz") as tf:
    raw_names = tf.getnames()
    slash_entries = [n for n in raw_names if "/" in n or "\\" in n]
    assert not slash_entries, f"Termux tarball entries must be flat (no '/' or '\\\\'): {slash_entries}"
    names = sorted(raw_names)
    assert names == expected_tar_entries, (
        f"Unexpected Termux tarball entries: {names} != {expected_tar_entries}"
    )
    tar_so_sha = hashlib.sha256(tf.extractfile("libvulkan_powervr_mesa.so").read()).hexdigest()
    assert tar_so_sha == exp_so_sha, "Termux tarball .so SHA-256 mismatch"
    icd_raw = tf.extractfile("freepvr_icd.aarch64.json").read().decode("utf-8")
    assert "/Users/" not in icd_raw and "/home/" not in icd_raw, "Host path leak in ICD JSON"
    tar_notice_raw = tf.extractfile("NOTICE.txt").read().decode("utf-8")
    assert "/Users/" not in tar_notice_raw and "/home/" not in tar_notice_raw, "Host path leak in tar NOTICE.txt"
    assert tar_notice_raw == notice_raw, "Termux tar NOTICE.txt mismatch vs ADPKG"
    tar_third_party_raw = tf.extractfile("THIRD_PARTY_LICENSES.txt").read().decode("utf-8")
    assert "/Users/" not in tar_third_party_raw and "/home/" not in tar_third_party_raw, (
        "Host path leak in tar THIRD_PARTY_LICENSES.txt"
    )
    assert tar_third_party_raw == third_party_raw, "Termux tar THIRD_PARTY_LICENSES.txt mismatch vs ADPKG"
    icd = json.loads(icd_raw)
    assert icd["file_format_version"] == "1.0.1", f"Unexpected ICD version: {icd}"
    assert icd["ICD"]["library_arch"] == "64", f"Unexpected ICD library_arch: {icd}"
    assert icd["ICD"]["library_path"].endswith("libvulkan_powervr_mesa.so"), f"Unexpected library_path: {icd}"
print(
    f"PASS [Termux tarball] {termux_path} (flat entries={names}, "
    f"{len(lic_rel_paths)} verbatim licenses in THIRD_PARTY_LICENSES.txt)"
)

# Write SHA256SUMS.txt for all packaged outputs inside OUT_DIR and verify.
out_dir = pathlib.Path(sums_path).parent.resolve()
targets = []
for p in (staged_so, adpkg_path, termux_path):
    rp = pathlib.Path(p).resolve()
    try:
        rel = rp.relative_to(out_dir).as_posix()
    except ValueError:
        rel = rp.name
    targets.append((rel, rp))
targets.sort(key=lambda item: item[0])

lines = []
for rel, rp in targets:
    digest = hashlib.sha256(rp.read_bytes()).hexdigest()
    lines.append(f"{digest}  {rel}\n")

pathlib.Path(sums_path).write_text("".join(lines), encoding="utf-8")

# Self-verify SHA256SUMS.txt.
for line in pathlib.Path(sums_path).read_text(encoding="utf-8").splitlines():
    expected_digest, rel = line.split("  ", 1)
    candidate = out_dir / rel
    if not candidate.exists():
        # Handle explicit --adpkg-out / --termux-out outside OUT_DIR.
        matches = [rp for r, rp in targets if r == rel]
        assert matches, f"Missing target for {rel}"
        candidate = matches[0]
    actual_digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
    assert actual_digest == expected_digest, f"SHA256 mismatch for {rel}"
print(f"PASS [SHA256SUMS.txt] {sums_path}")
for line in lines:
    print("  " + line.strip())
PY
}

NDK_ROOT="$(detect_ndk_root)"
NDK_TOOLCHAIN_BIN="$NDK_ROOT/toolchains/llvm/prebuilt/$HOST_PREBUILT/bin"
READELF_BIN="$NDK_TOOLCHAIN_BIN/llvm-readelf"
NM_BIN="$NDK_TOOLCHAIN_BIN/llvm-nm"

[[ -x "$READELF_BIN" ]] || die "llvm-readelf not found at $READELF_BIN"
[[ -x "$NM_BIN" ]] || die "llvm-nm not found at $NM_BIN"

if [[ -n "$VERIFY_ONLY" ]]; then
   verify_icd_so "$VERIFY_ONLY" "$READELF_BIN" "$NM_BIN"
   exit 0
fi

ZIPALIGN_BIN="$(detect_zipalign)"

if [[ -n "$PACKAGE_ONLY" ]]; then
   verify_icd_so "$PACKAGE_ONLY" "$READELF_BIN" "$NM_BIN"
   package_artifacts "$PACKAGE_ONLY" "$ZIPALIGN_BIN"
   exit 0
fi

MESON_BIN="$(detect_meson)"
MESON_DIR="$(cd "$(dirname "$MESON_BIN")" && pwd)"
if [[ -x "$MESON_DIR/python3" ]]; then
   export PATH="$MESON_DIR:$PATH"
fi

if (( BUILD_PRECOMP )); then
   build_host_precomp "$MESON_BIN"
fi

MESA_CLC_BIN="$(resolve_precomp_tool mesa_clc src/compiler/clc/mesa_clc "$PRECOMP_DIR" || true)"
VTN_BINDGEN2_BIN="$(resolve_precomp_tool vtn_bindgen2 src/compiler/spirv/vtn_bindgen2 "$PRECOMP_DIR" || true)"
PCO_CLC_BIN="$(resolve_precomp_tool pco_clc src/imagination/pco/uscgen/pco_clc "$PRECOMP_DIR" || true)"
PDSC_PRECOMP_BIN="$(resolve_precomp_tool pdsc_precomp src/imagination/pdsc/pdsc_precomp "$PRECOMP_DIR" || true)"

if [[ -z "$MESA_CLC_BIN" || -z "$VTN_BINDGEN2_BIN" || -z "$PCO_CLC_BIN" || -z "$PDSC_PRECOMP_BIN" ]]; then
   die "Host precomp tools (mesa_clc, vtn_bindgen2, pco_clc, pdsc_precomp) not found. Pass --precomp-dir <dir> or --build-precomp."
fi

mkdir -p "$BUILD_DIR"
CROSS_FILE="$BUILD_DIR/aarch64-android${API_LEVEL}.ini"
NATIVE_FILE="$BUILD_DIR/native-precomp.ini"

CC_PREFIX=""
if (( USE_CCACHE )) && command -v ccache >/dev/null 2>&1; then
   CC_PREFIX="'ccache', "
fi

cat > "$CROSS_FILE" <<EOF
[constants]
ndk_bin = '$NDK_TOOLCHAIN_BIN'

[binaries]
c = [${CC_PREFIX}ndk_bin / 'aarch64-linux-android${API_LEVEL}-clang', '-mbranch-protection=standard']
cpp = [${CC_PREFIX}ndk_bin / 'aarch64-linux-android${API_LEVEL}-clang++', '-mbranch-protection=standard', '-fno-exceptions', '-fno-unwind-tables', '-fno-asynchronous-unwind-tables', '--start-no-unused-arguments', '-static-libstdc++', '--end-no-unused-arguments']
ar = ndk_bin / 'llvm-ar'
nm = ndk_bin / 'llvm-nm'
strip = ndk_bin / 'llvm-strip'
c_ld = 'lld'
cpp_ld = 'lld'
pkg-config = 'false'

[built-in options]
c_link_args = ['-Wl,-z,max-page-size=16384', '-Wl,--as-needed', '-static-libstdc++']
cpp_link_args = ['-Wl,-z,max-page-size=16384', '-Wl,--as-needed', '-static-libstdc++']

[host_machine]
system = 'android'
cpu_family = 'aarch64'
cpu = 'armv8'
endian = 'little'
EOF

cat > "$NATIVE_FILE" <<EOF
[binaries]
mesa_clc = '$MESA_CLC_BIN'
vtn_bindgen2 = '$VTN_BINDGEN2_BIN'
pco_clc = '$PCO_CLC_BIN'
pdsc_precomp = '$PDSC_PRECOMP_BIN'
EOF

echo "=== Configuring Mesa Android ARM64 API $API_LEVEL LL-NDK ICD ==="
MESON_SETUP_ARGS=(
   "$BUILD_DIR"
   "$REPO_ROOT"
   --cross-file="$CROSS_FILE"
   --native-file="$NATIVE_FILE"
   -Dprefix=/usr
   -Dlibdir=lib
   -Dbuildtype=release
   -Dplatforms=android
   -Dplatform-sdk-version="$API_LEVEL"
   -Dandroid-stub=true
   -Dandroid-libbacktrace=disabled
   -Degl=disabled
   -Dglx=disabled
   -Dgbm=disabled
   -Dgallium-drivers=
   -Dvulkan-drivers=imagination
   -Dimagination-srv=true
   -Dfreepvr-diag-telemetry=true
   -Dshader-cache=enabled
   -Dxmlconfig=disabled
   -Dexpat=disabled
   -Dllvm=disabled
   -Dzstd=disabled
   -Dmesa-clc=system
   -Dprecomp-compiler=system
   -Dallow-fallback-for=libdrm
   -Dlibdrm:default_library=static
   -Dlibdrm:intel=disabled
   -Dlibdrm:radeon=disabled
   -Dlibdrm:amdgpu=disabled
   -Dlibdrm:nouveau=disabled
   -Dlibdrm:vmwgfx=disabled
   -Dlibdrm:omap=disabled
   -Dlibdrm:exynos=disabled
   -Dlibdrm:freedreno=disabled
   -Dlibdrm:tegra=disabled
   -Dlibdrm:vc4=disabled
   -Dlibdrm:etnaviv=disabled
   -Dlibdrm:cairo-tests=disabled
   -Dlibdrm:man-pages=disabled
   -Dlibdrm:valgrind=disabled
   -Dlibdrm:tests=false
   -Dlibdrm:udev=false
)

if [[ -f "$BUILD_DIR/build.ninja" ]]; then
   if (( WIPE )); then
      "$MESON_BIN" setup --wipe "${MESON_SETUP_ARGS[@]}"
   elif (( RECONFIGURE )); then
      "$MESON_BIN" setup --reconfigure "${MESON_SETUP_ARGS[@]}"
   else
      echo "Reusing existing Meson configuration in $BUILD_DIR (pass --reconfigure or --wipe to regenerate)"
   fi
else
   "$MESON_BIN" setup "${MESON_SETUP_ARGS[@]}"
fi

echo "=== Compiling libvulkan_powervr_mesa.so ==="
COMPILE_ARGS=(-C "$BUILD_DIR")
if [[ -n "$JOBS" ]]; then
   COMPILE_ARGS+=(-j "$JOBS")
fi
"$MESON_BIN" compile "${COMPILE_ARGS[@]}"

STAGE_DIR="$BUILD_DIR/stage"
rm -rf "$STAGE_DIR"
echo "=== Staging libvulkan_powervr_mesa.so (stripping build-tree RUNPATH) ==="
"$MESON_BIN" install -C "$BUILD_DIR" --destdir "$STAGE_DIR" --no-rebuild --skip-subprojects

ICD_SO="$STAGE_DIR/usr/lib/libvulkan_powervr_mesa.so"
verify_icd_so "$ICD_SO" "$READELF_BIN" "$NM_BIN"
package_artifacts "$ICD_SO" "$ZIPALIGN_BIN"

echo "=== FreePVR Android ARM64 LL-NDK build, gates, and packaging PASSED ==="
