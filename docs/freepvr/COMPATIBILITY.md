# FreePVR Android & Emulator Compatibility Matrix

> Generated deterministically from `feed/matrix.json` via `bin/freepvr-feed.py`. **Strictly verified on unrooted hardware only. Rows expire to unverified across wrapper or OS updates. No SLA on public feeds.**
> Need dedicated device/OS qualification or reproducible workload enablement? See [Commercial Diagnostics & Pilots](https://github.com/freesilicon/.github#contact).

| Entry ID | Device / SoC | Driver | App / Wrapper | Workload | Status | Verified | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `yogi-stock-ddk-winlator-witcher3` | Pixel 11 Pro Fold (yogi, unrooted) / Tensor G6 | `25.3@6908880` (stock_ddk) | `com.winlator.cmod` (`cmod`) | The Witcher 3 (D3D11 baseline) | `d3d11_init_abort` | 2026-12-16 | Stock PowerVR DDK reports textureCompressionBC=0 and lacks VK_KHR_present_wait; aborts before D3D11 init at ../dlls/winevulkan/loader.c:257. |
| `yogi-freepvr-9ab761c7-gamenative-doom2016` | Pixel 11 Pro Fold (yogi, unrooted) / Tensor G6 | `freepvr-android-9ab761c7` | `app.gamenative` (`1.4.2`) | DOOM (2016) Vulkan | `intro_rendered_not_playable` | 2026-12-17 | Exposes textureCompressionBC=1, geometryShader=1, VK_EXT_graphics_pipeline_library, VK_EXT_descriptor_indexing, and bufferDeviceAddress; rendered 2,180 intro cube frames. Intro rendering demonstrated, NOT playable-qualified. |
