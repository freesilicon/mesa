# FreeSilicon Mesa (`PowerVR Volcanic`)

Clean-room downstream fork of [Mesa](https://mesa3d.org) implementing open-source **PowerVR Volcanic** Vulkan compute and graphics support in `src/imagination/{vulkan,pco,csbgen}`, targeting **Google Pixel 10 (`DXT-48-1536`, Tensor G5)** and **Google Pixel 11 (`CXTP-48-1536`, Tensor G6)**.

Upstream Mesa documentation remains untouched in [`README.rst`](README.rst) so rebases against `mesa/main` stay clean.

---

## Branch & Release Policy

| Ref | Audience | Policy |
| --- | --- | --- |
| **`main`** & **`freepvr-v*` tags** | Packagers (`omamobile`), users, benchmarks | **Verified release track.** Fast-forwarded only to exact commits that pass CI, provenance firewall, and hardware promotion gates. Pin releases to immutable `freepvr-v*` tags (first verified tag: **`freepvr-v0.3.0`**). |
| **`feat/pvr-volcanic-dxt-48-1536`** | Contributors & PRs | **Active development branch.** Target all PRs here. Protected by fail-closed path filter, provenance firewall, Linux X11/Wayland + unit tests (`45/45`), and Android ARM64 LL-NDK ICD CI. |
| **`upstream-base` tag** | Rebases & diffs | Immutable marker of the upstream Mesa fork point (`cff2896e3297f2d21d4d846d5c42a59e7d46506b`). |

Machine-readable release metadata and compatibility claims live in [`docs/freepvr/release-manifest.json`](docs/freepvr/release-manifest.json).

---

## Weekly `main` Promotion Gate

Before advancing `main` and cutting a new `freepvr-v*` tag, the exact candidate SHA must satisfy:

1. **Clean-Room & Public Roads Firewall (`0` findings):** `python3 bin/freepvr-provenance-firewall.py --repo-root .` (zero binary-derived or round-trip provenance markers, allowlisted generated SPIR-V SHA-256 verified, zero secrets or host paths).
2. **Linux PowerVR Vulkan CI (`X11 + Wayland`):** release build (`-D vulkan-drivers=imagination -D imagination-srv=false -D platforms=x11,wayland`) staging `libvulkan_powervr_mesa.so` + `powervr_mesa_icd.json` and passing `45/45` `meson test --suite imagination`.
3. **Android ARM64 API 35 LL-NDK ICD CI:** green build, symbol/packaging gates, and feed verification.
4. **Live Hardware Vulkan Smoke:** verified `vkCreateDevice` + live compute dispatch (`0` mismatches, `0` GPU faults) on retail PowerVR Volcanic silicon (`DXT-48-1536` / `CXTP-48-1536`).
5. **`llama.cpp` Vulkan Compute Regression Check:** weekly `llama-bench` Vulkan compute check (prefill & decode throughput + zero-fault validation) alongside graphics traces to guard against compute regressions from graphics-focused compiler changes.

---

## Verified Milestones

| Milestone | Scope | Verified Result |
| --- | --- | --- |
| **`freepvr-v0.3.0` Verified Release** | `DXT-48-1536` (Pixel 10) + Linux `drm/imagination` | Vulkan `1.4.368` (`textureCompressionBC=1`, `geometryShader=1`, `shaderInt16=1`, `shaderFloat16=1`, `bufferDeviceAddress=1`), live Pixel 10 compute FMA `1024/1024` exact (`0` faults), `45/45` Linux `imagination` tests, `0` provenance firewall findings across `440` files. |
| **Zero-Env `llama.cpp` Vulkan Compute Beats Stock Android** | Pixel 10 (`DXT-48-1536`), [`#2`](https://github.com/freesilicon/mesa/pull/2) | `151.22 ± 0.09 t/s` prefill / `15.12 ± 0.03 t/s` decode (`SmolLM2-135M Q8_0`, `0/0` faults) via native FP16 compute, paired `F16X2` MMA, and matvec lowering — beating stock Android 17 `DDX 25.3` (`14.89 ± 0.59 t/s`). |
| **GPU-Accelerated Wayland / `Hyprland` Sign-Off** | Pixel 10 Linux `drm/imagination` | 25s GPU-accelerated `Hyprland` + `Aquamarine` + `waybar` + `foot` over `zink Vulkan 1.2 (PowerVR DXT-48-1536)` at `1344x2992@60` (`HWR=0`, `MMU=0`, `30.4°C`). |

---

## Related FreeSilicon Stack

- **[freesilicon/freepvr](https://github.com/freesilicon/freepvr)** — Clean-room Volcanic `FreeUSC` shader ISA, `FreeCS` packet specs, offline `freepvr-twin` validators, and black-box SPIR-V probes (`DXT` + `CXTP`).
- **[freesilicon/linux-omamobile](https://github.com/freesilicon/linux-omamobile)** — Mainline Linux kernel with `pvr_laguna`, Laguna 3-bus memory-fabric OPP, and `iif` DMA-fence bridge (`omamobile/linux-omamobile#487`).
- **[freesilicon/freesched](https://github.com/freesilicon/freesched)** — Cross-vendor zero-copy `DMA-BUF`/`AHardwareBuffer` runtime & `ggml` scheduler.
- **[freesilicon/freetpu](https://github.com/freesilicon/freetpu)** — Clean-room bare-metal EdgeTPU (`/dev/edgetpu-soc`) & Cloud TPU C11/C++17 runtime.

---

## Clean-Room & License

All FreeSilicon additions under `src/imagination/` are strictly clean-room (zero vendor binaries, zero proprietary headers, zero binary-derived or round-trip provenance markers) and follow Mesa's MIT license (see [`docs/license.rst`](docs/license.rst)).
