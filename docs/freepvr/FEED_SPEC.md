# FreePVR Static Driver Feed, Profiles, and Compatibility Matrix Specification (v1)

- **Status:** Stage 0 (`experimental` channel only — **No SLA on public feeds**)
- **License:** Clean-room Public Roads specification (`freesilicon/mesa`)
- **Commercial Diagnostics / Pilots:** Public matrix proof rows link to [FreeSilicon Pilots & Contact](https://github.com/freesilicon/.github#contact) (`ryan@smokyproduct.co`). Public feed channels carry zero SLA; dedicated device/OS qualification and SLA support are offered separately as commercial enablement engagements.

---

## 1. Design Principles

1. **Data-Only Distribution (Zero Third-Party Discovery SDK):** Downstream emulators and apps consume static HTTPS JSON manifests alongside standard `libadrenotools` `.adpkg.zip` (`schemaVersion: 1` `meta.json`) archives. No external runtime library dependency is required.
2. **Pre-Load Hardware & OS Selectors (Never `deviceName`):**
   - Vulkan `deviceName` strings can be rewritten by emulator wrappers (for example `"Wrapper()"`). Selectors MUST NEVER match on `deviceName`.
   - Selectors use silicon-agnostic pre-load keys: `socModels`, `abi`, `minApi`, `pageSizeBytes`, `buildFingerprintPatterns`, `stockDdkVersions`, `gpuVendorId`, plus optional `gpuDeviceId` / `bvnc`.
   - Ambiguous or untested tuples (including new Android OS OTA fingerprints) **fail closed** (no automatic recommendation or profile mutation).
3. **`packageEligibility` vs. `verifiedCompatibility`:**
   - `packageEligibility` describes binary ABI/page-size/hardware compatibility (`arm64-v8a`, `API >= 35`, `16384`-byte page alignment).
   - `verifiedCompatibilityRefs` explicitly links only to empirically proven tuples in `feed/matrix.json`. Untested hardware (including unverified SoCs) MUST have zero matrix claims.
4. **Trust & Supply-Chain Contract:**
   - `feed/index.json` canonical UTF-8 sorted-key bytes are detached-signed offline using **Minisign (Ed25519)** (`index.json.minisig`).
   - The verification public key is pinned independently of the feed (`feed/freepvr-feed.pub`, once the offline ceremony completes).
   - Signing keys live exclusively offline / outside source repositories and ordinary CI jobs.
   - Anti-replay & anti-freeze: monotonic `sequence`, `publishedAt`, `expiresAt`, explicit `revocations`, and `rollbackTo` targets.
   - Manual `.adpkg.zip` user import (`NON_ROOT_INSTALL_AND_ROLLBACK.md`) remains first-class.
   - **No silent auto-updates, no root requirement, no Play Store dynamic native code downloading.** Google Play builds must remain probe-only without external `.so` downloading.
5. **Allowlisted Declarative Profiles (`feed/profiles.json`):**
   - Profiles match on `(appPackage, wrapperVersion, driverReleaseId, hardware/OS selector)`.
   - Only strictly allowlisted typed keys are permitted (`bcnEmulation`, `minImageCount`, `presentMode`, `preserveDeviceIdentity`) with explicit `restoreOnExit: true` semantics. Arbitrary commands or unrestricted environment injection are rejected fail-closed.

---

## 2. File Layout

| Path | Role |
| --- | --- |
| `feed/index.json` | Canonical release index (`experimental` in Stage 0; `stable` gated on Stage 1) |
| `feed/profiles.json` | App/wrapper allowlisted quirk profiles decoupled from driver release cadence |
| `feed/matrix.json` | Verified hardware/workload proof rows (`d3d11_init_abort`, `intro_rendered_not_playable`, `playable_qualified`, etc.) |
| `docs/freepvr/COMPATIBILITY.md` | Deterministically generated Markdown table from `feed/matrix.json` |
| `bin/freepvr-feed.py` | Verifier, offline Minisign signer, deterministic matrix renderer, and pre-load resolver |
| `bin/freepvr-proof-bundle.sh` | Zero-UI Stage 0 non-PII diagnostic proof-bundle exporter |

---

## 3. Channel Promotion Gate (`experimental` -> `stable`)

A release MUST NOT enter `channel: "stable"` or carry `status: "playable_qualified"` unless `stableQualification` in `feed/index.json` certifies ALL of the following on the exact named device/OS tuple:

1. **Zero-crash WSI swapchain stress:** `>= 100` swapchain recreations (including rotation/fold transitions) with zero failures.
2. **Sustained DRM-free flagship gameplay:** `>= 3` consecutive cold starts of `>= 30` minutes interactive gameplay beyond menus (`playableMinutes >= 30`, `coldStarts >= 3`) on a title that fails on the stock DDK, with zero crashes/device-lost/persistent flicker using only declared profile settings.
3. **Pinned Vulkan CTS / compute subset:** Pinned `dEQP-VK` subset executed with zero crashes (`deqpCrashes == 0`), published pass counts/exclusions, and verified BCn output (zero Khronos conformance claim implied).
4. **Trust & recovery drills:** Verified clean manual install, documented rollback, and tamper/expiry/replay/revocation rejection tests passed.

---

## 4. Upstream Engagement Policy (Stage 2)

- Engage one downstream project at a time, **issue-first** with a minimal reproducible trace bundle (`bin/freepvr-proof-bundle.sh`), before submitting a dependency-free generic capability PR after maintainer signal.
- Order: capability-based BCn/WSI fixes in GameNative first, then Winlator Cmod. Do not pitch external feeds or mass PRs ahead of Stage 1 stability proof.
