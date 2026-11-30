# FreeSilicon Mesa (`PowerVR Volcanic`)

Clean-room downstream fork of [Mesa](https://mesa3d.org) implementing open-source **PowerVR Volcanic** Vulkan compute and graphics bring-up in `src/imagination/{vulkan,pco,csbgen}`, starting with **Google Pixel 10 (`DXT-48-1536`, Tensor G5)** and extending to **Pixel 11 (`CXTP-48-1536`, Tensor G6)**.

Upstream Mesa documentation remains untouched in [`README.rst`](README.rst) so rebases against `mesa/main` stay clean.

---

## Verified Pixel 10 (`DXT-48-1536`) Shipped Milestones

| Milestone | PR / Commit | Verified Hardware Result |
| --- | --- | --- |
| **Zero-Env `llama.cpp` Vulkan Compute Beats Stock Android** | [`#2`](https://github.com/freesilicon/mesa/pull/2) (`7e6af14b`) | **Zero-env `151.22 ± 0.09 t/s` prefill / `15.12 ± 0.03 t/s` decode** (`SmolLM2-135M Q8_0`, `0/0` faults, `28–29°C`) via native FP16 compute, paired packed `F16X2` MMA, wait-fence scoreboard, and matvec optimization — **beating Google stock Android 17 `DDX 25.3` (`14.89 ± 0.59 t/s`)** out of the box. |
| **Initial Volcanic Compute & Unsigned `DOT8` Bring-Up** | [`#1`](https://github.com/freesilicon/mesa/pull/1) | Clean-room Volcanic `llama.cpp` `ggml-vulkan` compute bring-up, `2.30x` decode hillclimb, and unsigned hardware `DOT8` lowering in `pco`. |
| **GPU-Accelerated Wayland / `Hyprland` Sign-Off** | Active 3D bring-up | Verified 25s GPU-accelerated `Hyprland` + `Aquamarine` + `waybar` + `foot` over `zink Vulkan 1.2 (PowerVR DXT-48-1536)` at `1344x2992@60` (`HWR=0`, `MMU=0`, `30.4°C`). |

---

## Related FreeSilicon Stack

- **[freesilicon/freepvr](https://github.com/freesilicon/freepvr)** — Clean-room Volcanic `FreeUSC` shader ISA, `FreeCS` packet specs, offline `freepvr-twin` validators, and 33-shader differential SPIR-V probes (`DXT` + `CXTP`).
- **[freesilicon/linux-omamobile](https://github.com/freesilicon/linux-omamobile)** — Mainline Linux `v7.3` kernel with `pvr_laguna`, Laguna 3-bus memory-fabric OPP (`3.66x` decode lift), and `iif` DMA-fence bridge.
- **[freesilicon/freesched](https://github.com/freesilicon/freesched)** — Cross-vendor zero-copy `DMA-BUF`/`AHardwareBuffer` runtime & `ggml` scheduler (Google Tensor + Qualcomm Snapdragon).
- **[freesilicon/freetpu](https://github.com/freesilicon/freetpu)** — Clean-room bare-metal EdgeTPU (`/dev/edgetpu-soc`) & Cloud TPU C11/C++17 runtime (`zero` vendor `.so`).

---

## Clean-Room & License

All FreeSilicon additions under `src/imagination/` are strictly clean-room (zero vendor binaries, zero proprietary headers) and follow Mesa's MIT license (see [`docs/license.rst`](docs/license.rst)).
