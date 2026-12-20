/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 *
 * Standalone ARM64 PowerVR Volcanic Vulkan 3D Smoke Binary (Stage G4-A).
 *
 * Exercises two offscreen R8G8B8A8_UNORM VK_IMAGE_TILING_LINEAR passes with
 * direct host-visible CPU readback (no transfer/TDM dependency):
 *   1. clear:    0-draw LOAD_OP_CLEAR with non-symmetric color (0.0, 0.25, 1.0, 1.0)
 *                -> expected RGBA8 bytes [0x00, 0x40, 0xff, 0xff]
 *   2. triangle: LOAD_OP_CLEAR + centered CCW upright red triangle via gl_VertexIndex
 *                -> expected RGBA8 bytes [0xff, 0x00, 0x00, 0xff] inside,
 *                   clear color [0x00, 0x40, 0xff, 0xff] at all four corners
 *
 * Each pass pre-fills the mapped linear image with a 0xdeadbeef canary so a
 * skipped/no-op writeback cannot pass as black.
 *
 * Runs both offline under libpowervr_noop_drm_shim.so and directly on live
 * PowerVR Volcanic silicon (/dev/dri/renderD128) via libvulkan.so.1 or --icd.
 */

#include <dlfcn.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "pvr_volcanic_xfb_shader.h"
#include "pvr_volcanic_load_shaders.h"
#include "vk_volcanic_3d_msaa4x_spv.h"

/*
 * spirv-val (--target-env vulkan1.2) verified GLSL 450 vertex shader:
 *   #version 450
 *   void main() {
 *       vec2 p = (gl_VertexIndex == 0) ? vec2(0.0, -0.5)
 *              : ((gl_VertexIndex == 1) ? vec2(-0.5, 0.5) : vec2(0.5, 0.5));
 *       gl_Position = vec4(p, 0.0, 1.0);
 *   }
 *
 * Upright CCW triangle in Vulkan clip space (top apex at (W/2, H/4),
 * flat base along y = 3H/4 from x = W/4 to 3W/4), zero scratch memory.
 */
static const uint32_t volcanic_vert_tri_spv[305] = {
   0x07230203u, 0x00010500u, 0x0008000bu, 0x0000002eu, 0x00000000u, 0x00020011u,
   0x00000001u, 0x0006000bu, 0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu,
   0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0007000fu, 0x00000000u,
   0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000cu, 0x00000026u, 0x00030003u,
   0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u,
   0x00030005u, 0x00000009u, 0x00000070u, 0x00060005u, 0x0000000cu, 0x565f6c67u,
   0x65747265u, 0x646e4978u, 0x00007865u, 0x00060005u, 0x00000024u, 0x505f6c67u,
   0x65567265u, 0x78657472u, 0x00000000u, 0x00060006u, 0x00000024u, 0x00000000u,
   0x505f6c67u, 0x7469736fu, 0x006e6f69u, 0x00070006u, 0x00000024u, 0x00000001u,
   0x505f6c67u, 0x746e696fu, 0x657a6953u, 0x00000000u, 0x00070006u, 0x00000024u,
   0x00000002u, 0x435f6c67u, 0x4470696cu, 0x61747369u, 0x0065636eu, 0x00070006u,
   0x00000024u, 0x00000003u, 0x435f6c67u, 0x446c6c75u, 0x61747369u, 0x0065636eu,
   0x00030005u, 0x00000026u, 0x00000000u, 0x00040047u, 0x0000000cu, 0x0000000bu,
   0x0000002au, 0x00030047u, 0x00000024u, 0x00000002u, 0x00050048u, 0x00000024u,
   0x00000000u, 0x0000000bu, 0x00000000u, 0x00050048u, 0x00000024u, 0x00000001u,
   0x0000000bu, 0x00000001u, 0x00050048u, 0x00000024u, 0x00000002u, 0x0000000bu,
   0x00000003u, 0x00050048u, 0x00000024u, 0x00000003u, 0x0000000bu, 0x00000004u,
   0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u,
   0x00000006u, 0x00000020u, 0x00040017u, 0x00000007u, 0x00000006u, 0x00000002u,
   0x00040020u, 0x00000008u, 0x00000007u, 0x00000007u, 0x00040015u, 0x0000000au,
   0x00000020u, 0x00000001u, 0x00040020u, 0x0000000bu, 0x00000001u, 0x0000000au,
   0x0004003bu, 0x0000000bu, 0x0000000cu, 0x00000001u, 0x0004002bu, 0x0000000au,
   0x0000000eu, 0x00000000u, 0x00020014u, 0x0000000fu, 0x0004002bu, 0x00000006u,
   0x00000014u, 0x00000000u, 0x0004002bu, 0x00000006u, 0x00000015u, 0xbf000000u,
   0x0005002cu, 0x00000007u, 0x00000016u, 0x00000014u, 0x00000015u, 0x0004002bu,
   0x0000000au, 0x00000019u, 0x00000001u, 0x0004002bu, 0x00000006u, 0x0000001bu,
   0x3f000000u, 0x0005002cu, 0x00000007u, 0x0000001cu, 0x00000015u, 0x0000001bu,
   0x0005002cu, 0x00000007u, 0x0000001du, 0x0000001bu, 0x0000001bu, 0x00040017u,
   0x00000020u, 0x00000006u, 0x00000004u, 0x00040015u, 0x00000021u, 0x00000020u,
   0x00000000u, 0x0004002bu, 0x00000021u, 0x00000022u, 0x00000001u, 0x0004001cu,
   0x00000023u, 0x00000006u, 0x00000022u, 0x0006001eu, 0x00000024u, 0x00000020u,
   0x00000006u, 0x00000023u, 0x00000023u, 0x00040020u, 0x00000025u, 0x00000003u,
   0x00000024u, 0x0004003bu, 0x00000025u, 0x00000026u, 0x00000003u, 0x0004002bu,
   0x00000006u, 0x00000028u, 0x3f800000u, 0x00040020u, 0x0000002cu, 0x00000003u,
   0x00000020u, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u,
   0x000200f8u, 0x00000005u, 0x0004003bu, 0x00000008u, 0x00000009u, 0x00000007u,
   0x0004003bu, 0x00000008u, 0x00000011u, 0x00000007u, 0x0004003du, 0x0000000au,
   0x0000000du, 0x0000000cu, 0x000500aau, 0x0000000fu, 0x00000010u, 0x0000000du,
   0x0000000eu, 0x000300f7u, 0x00000013u, 0x00000000u, 0x000400fau, 0x00000010u,
   0x00000012u, 0x00000017u, 0x000200f8u, 0x00000012u, 0x0003003eu, 0x00000011u,
   0x00000016u, 0x000200f9u, 0x00000013u, 0x000200f8u, 0x00000017u, 0x0004003du,
   0x0000000au, 0x00000018u, 0x0000000cu, 0x000500aau, 0x0000000fu, 0x0000001au,
   0x00000018u, 0x00000019u, 0x000600a9u, 0x00000007u, 0x0000001eu, 0x0000001au,
   0x0000001cu, 0x0000001du, 0x0003003eu, 0x00000011u, 0x0000001eu, 0x000200f9u,
   0x00000013u, 0x000200f8u, 0x00000013u, 0x0004003du, 0x00000007u, 0x0000001fu,
   0x00000011u, 0x0003003eu, 0x00000009u, 0x0000001fu, 0x0004003du, 0x00000007u,
   0x00000027u, 0x00000009u, 0x00050051u, 0x00000006u, 0x00000029u, 0x00000027u,
   0x00000000u, 0x00050051u, 0x00000006u, 0x0000002au, 0x00000027u, 0x00000001u,
   0x00070050u, 0x00000020u, 0x0000002bu, 0x00000029u, 0x0000002au, 0x00000014u,
   0x00000028u, 0x00050041u, 0x0000002cu, 0x0000002du, 0x00000026u, 0x0000000eu,
   0x0003003eu, 0x0000002du, 0x0000002bu, 0x000100fdu, 0x00010038u,
};

/*
 * spirv-val (--target-env vulkan1.2) verified GLSL 450 fragment shader:
 *   #version 450
 *   layout(location = 0) out vec4 outColor;
 *   void main() { outColor = vec4(1.0, 0.0, 0.0, 1.0); }
 */
static const uint32_t volcanic_frag_red_spv[88] = {
   0x07230203u, 0x00010500u, 0x0008000bu, 0x0000000du, 0x00000000u, 0x00020011u,
   0x00000001u, 0x0006000bu, 0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu,
   0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0006000fu, 0x00000004u,
   0x00000004u, 0x6e69616du, 0x00000000u, 0x00000009u, 0x00030010u, 0x00000004u,
   0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u,
   0x6e69616du, 0x00000000u, 0x00050005u, 0x00000009u, 0x4374756fu, 0x726f6c6fu,
   0x00000000u, 0x00040047u, 0x00000009u, 0x0000001eu, 0x00000000u, 0x00020013u,
   0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u,
   0x00000020u, 0x00040017u, 0x00000007u, 0x00000006u, 0x00000004u, 0x00040020u,
   0x00000008u, 0x00000003u, 0x00000007u, 0x0004003bu, 0x00000008u, 0x00000009u,
   0x00000003u, 0x0004002bu, 0x00000006u, 0x0000000au, 0x3f800000u, 0x0004002bu,
   0x00000006u, 0x0000000bu, 0x00000000u, 0x0007002cu, 0x00000007u, 0x0000000cu,
   0x0000000au, 0x0000000bu, 0x0000000bu, 0x0000000au, 0x00050036u, 0x00000002u,
   0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0003003eu,
   0x00000009u, 0x0000000cu, 0x000100fdu, 0x00010038u,
};

/*
 * spirv-val (--target-env vulkan1.2) verified GLSL 450 vertex shader:
 *   #version 450
 *   layout(location = 0) in vec4 position;
 *   layout(location = 1) in vec4 color;
 *   layout(location = 0) noperspective out vec4 vColor;
 *   void main() { gl_Position = position; vColor = color; }
 * Noperspective keeps total CF at 12 dwords (w=1 makes perspective==linear
 * for this quad) so PSTBL/PPP/DOUTI stay Packet 47 exact.
 */
static const uint32_t volcanic_vert_vbo_spv[213] = {
   0x07230203u, 0x00010500u, 0x0008000bu, 0x00000018u, 0x00000000u, 0x00020011u,
   0x00000001u, 0x0006000bu, 0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu,
   0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0009000fu, 0x00000000u,
   0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000du, 0x00000011u, 0x00000015u,
   0x00000016u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u,
   0x6e69616du, 0x00000000u, 0x00060005u, 0x0000000bu, 0x505f6c67u, 0x65567265u,
   0x78657472u, 0x00000000u, 0x00060006u, 0x0000000bu, 0x00000000u, 0x505f6c67u,
   0x7469736fu, 0x006e6f69u, 0x00070006u, 0x0000000bu, 0x00000001u, 0x505f6c67u,
   0x746e696fu, 0x657a6953u, 0x00000000u, 0x00070006u, 0x0000000bu, 0x00000002u,
   0x435f6c67u, 0x4470696cu, 0x61747369u, 0x0065636eu, 0x00070006u, 0x0000000bu,
   0x00000003u, 0x435f6c67u, 0x446c6c75u, 0x61747369u, 0x0065636eu, 0x00030005u,
   0x0000000du, 0x00000000u, 0x00050005u, 0x00000011u, 0x69736f70u, 0x6e6f6974u,
   0x00000000u, 0x00040005u, 0x00000015u, 0x6c6f4376u, 0x0000726fu, 0x00040005u,
   0x00000016u, 0x6f6c6f63u, 0x00000072u, 0x00030047u, 0x0000000bu, 0x00000002u,
   0x00050048u, 0x0000000bu, 0x00000000u, 0x0000000bu, 0x00000000u, 0x00050048u,
   0x0000000bu, 0x00000001u, 0x0000000bu, 0x00000001u, 0x00050048u, 0x0000000bu,
   0x00000002u, 0x0000000bu, 0x00000003u, 0x00050048u, 0x0000000bu, 0x00000003u,
   0x0000000bu, 0x00000004u, 0x00040047u, 0x00000011u, 0x0000001eu, 0x00000000u,
   0x00030047u, 0x00000015u, 0x0000000du, 0x00040047u, 0x00000015u, 0x0000001eu,
   0x00000000u, 0x00040047u, 0x00000016u, 0x0000001eu, 0x00000001u, 0x00020013u,
   0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u,
   0x00000020u, 0x00040017u, 0x00000007u, 0x00000006u, 0x00000004u, 0x00040015u,
   0x00000008u, 0x00000020u, 0x00000000u, 0x0004002bu, 0x00000008u, 0x00000009u,
   0x00000001u, 0x0004001cu, 0x0000000au, 0x00000006u, 0x00000009u, 0x0006001eu,
   0x0000000bu, 0x00000007u, 0x00000006u, 0x0000000au, 0x0000000au, 0x00040020u,
   0x0000000cu, 0x00000003u, 0x0000000bu, 0x0004003bu, 0x0000000cu, 0x0000000du,
   0x00000003u, 0x00040015u, 0x0000000eu, 0x00000020u, 0x00000001u, 0x0004002bu,
   0x0000000eu, 0x0000000fu, 0x00000000u, 0x00040020u, 0x00000010u, 0x00000001u,
   0x00000007u, 0x0004003bu, 0x00000010u, 0x00000011u, 0x00000001u, 0x00040020u,
   0x00000013u, 0x00000003u, 0x00000007u, 0x0004003bu, 0x00000013u, 0x00000015u,
   0x00000003u, 0x0004003bu, 0x00000010u, 0x00000016u, 0x00000001u, 0x00050036u,
   0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u,
   0x0004003du, 0x00000007u, 0x00000012u, 0x00000011u, 0x00050041u, 0x00000013u,
   0x00000014u, 0x0000000du, 0x0000000fu, 0x0003003eu, 0x00000014u, 0x00000012u,
   0x0004003du, 0x00000007u, 0x00000017u, 0x00000016u, 0x0003003eu, 0x00000015u,
   0x00000017u, 0x000100fdu, 0x00010038u,
};

/*
 * spirv-val (--target-env vulkan1.2) verified GLSL 450 fragment shader:
 *   #version 450
 *   layout(location = 0) noperspective in vec4 vColor;
 *   layout(location = 0) out vec4 outColor;
 *   void main() { outColor = vColor; }
 */
static const uint32_t volcanic_frag_varying_spv[97] = {
   0x07230203u, 0x00010500u, 0x0008000bu, 0x0000000du, 0x00000000u, 0x00020011u,
   0x00000001u, 0x0006000bu, 0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu,
   0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0007000fu, 0x00000004u,
   0x00000004u, 0x6e69616du, 0x00000000u, 0x00000009u, 0x0000000bu, 0x00030010u,
   0x00000004u, 0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u,
   0x00000004u, 0x6e69616du, 0x00000000u, 0x00050005u, 0x00000009u, 0x4374756fu,
   0x726f6c6fu, 0x00000000u, 0x00040005u, 0x0000000bu, 0x6c6f4376u, 0x0000726fu,
   0x00040047u, 0x00000009u, 0x0000001eu, 0x00000000u, 0x00030047u, 0x0000000bu,
   0x0000000du, 0x00040047u, 0x0000000bu, 0x0000001eu, 0x00000000u, 0x00020013u,
   0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u,
   0x00000020u, 0x00040017u, 0x00000007u, 0x00000006u, 0x00000004u, 0x00040020u,
   0x00000008u, 0x00000003u, 0x00000007u, 0x0004003bu, 0x00000008u, 0x00000009u,
   0x00000003u, 0x00040020u, 0x0000000au, 0x00000001u, 0x00000007u, 0x0004003bu,
   0x0000000au, 0x0000000bu, 0x00000001u, 0x00050036u, 0x00000002u, 0x00000004u,
   0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003du, 0x00000007u,
   0x0000000cu, 0x0000000bu, 0x0003003eu, 0x00000009u, 0x0000000cu, 0x000100fdu,
   0x00010038u,
};

/*
 * spirv-val (--target-env vulkan1.2) verified GLSL 450 vertex shader:
 *   #version 450
 *   layout(location = 0) in vec4 position;
 *   layout(location = 1) in vec4 color;
 *   layout(location = 2) in vec2 uv;
 *   layout(location = 0) noperspective out vec4 vColor;
 *   layout(location = 1) noperspective out vec2 vUv;
 *   void main() { gl_Position = position; vColor = color; vUv = uv; }
 * Noperspective keeps total CF at 18 dwords (color cf0..cf3 + uv cf4..cf5)
 * so PSTBL/PPP/DOUTI stay Packet 47 exact.
 */
static const uint32_t volcanic_vert_quad_spv[259] = {
   0x07230203u, 0x00010500u, 0x0008000bu, 0x0000001eu, 0x00000000u, 0x00020011u,
   0x00000001u, 0x0006000bu, 0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu,
   0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x000b000fu, 0x00000000u,
   0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000du, 0x00000011u, 0x00000015u,
   0x00000016u, 0x0000001au, 0x0000001cu, 0x00030003u, 0x00000002u, 0x000001c2u,
   0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00060005u, 0x0000000bu,
   0x505f6c67u, 0x65567265u, 0x78657472u, 0x00000000u, 0x00060006u, 0x0000000bu,
   0x00000000u, 0x505f6c67u, 0x7469736fu, 0x006e6f69u, 0x00070006u, 0x0000000bu,
   0x00000001u, 0x505f6c67u, 0x746e696fu, 0x657a6953u, 0x00000000u, 0x00070006u,
   0x0000000bu, 0x00000002u, 0x435f6c67u, 0x4470696cu, 0x61747369u, 0x0065636eu,
   0x00070006u, 0x0000000bu, 0x00000003u, 0x435f6c67u, 0x446c6c75u, 0x61747369u,
   0x0065636eu, 0x00030005u, 0x0000000du, 0x00000000u, 0x00050005u, 0x00000011u,
   0x69736f70u, 0x6e6f6974u, 0x00000000u, 0x00040005u, 0x00000015u, 0x6c6f4376u,
   0x0000726fu, 0x00040005u, 0x00000016u, 0x6f6c6f63u, 0x00000072u, 0x00030005u,
   0x0000001au, 0x00765576u, 0x00030005u, 0x0000001cu, 0x00007675u, 0x00030047u,
   0x0000000bu, 0x00000002u, 0x00050048u, 0x0000000bu, 0x00000000u, 0x0000000bu,
   0x00000000u, 0x00050048u, 0x0000000bu, 0x00000001u, 0x0000000bu, 0x00000001u,
   0x00050048u, 0x0000000bu, 0x00000002u, 0x0000000bu, 0x00000003u, 0x00050048u,
   0x0000000bu, 0x00000003u, 0x0000000bu, 0x00000004u, 0x00040047u, 0x00000011u,
   0x0000001eu, 0x00000000u, 0x00030047u, 0x00000015u, 0x0000000du, 0x00040047u,
   0x00000015u, 0x0000001eu, 0x00000000u, 0x00040047u, 0x00000016u, 0x0000001eu,
   0x00000001u, 0x00030047u, 0x0000001au, 0x0000000du, 0x00040047u, 0x0000001au,
   0x0000001eu, 0x00000001u, 0x00040047u, 0x0000001cu, 0x0000001eu, 0x00000002u,
   0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u,
   0x00000006u, 0x00000020u, 0x00040017u, 0x00000007u, 0x00000006u, 0x00000004u,
   0x00040015u, 0x00000008u, 0x00000020u, 0x00000000u, 0x0004002bu, 0x00000008u,
   0x00000009u, 0x00000001u, 0x0004001cu, 0x0000000au, 0x00000006u, 0x00000009u,
   0x0006001eu, 0x0000000bu, 0x00000007u, 0x00000006u, 0x0000000au, 0x0000000au,
   0x00040020u, 0x0000000cu, 0x00000003u, 0x0000000bu, 0x0004003bu, 0x0000000cu,
   0x0000000du, 0x00000003u, 0x00040015u, 0x0000000eu, 0x00000020u, 0x00000001u,
   0x0004002bu, 0x0000000eu, 0x0000000fu, 0x00000000u, 0x00040020u, 0x00000010u,
   0x00000001u, 0x00000007u, 0x0004003bu, 0x00000010u, 0x00000011u, 0x00000001u,
   0x00040020u, 0x00000013u, 0x00000003u, 0x00000007u, 0x0004003bu, 0x00000013u,
   0x00000015u, 0x00000003u, 0x0004003bu, 0x00000010u, 0x00000016u, 0x00000001u,
   0x00040017u, 0x00000018u, 0x00000006u, 0x00000002u, 0x00040020u, 0x00000019u,
   0x00000003u, 0x00000018u, 0x0004003bu, 0x00000019u, 0x0000001au, 0x00000003u,
   0x00040020u, 0x0000001bu, 0x00000001u, 0x00000018u, 0x0004003bu, 0x0000001bu,
   0x0000001cu, 0x00000001u, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u,
   0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003du, 0x00000007u, 0x00000012u,
   0x00000011u, 0x00050041u, 0x00000013u, 0x00000014u, 0x0000000du, 0x0000000fu,
   0x0003003eu, 0x00000014u, 0x00000012u, 0x0004003du, 0x00000007u, 0x00000017u,
   0x00000016u, 0x0003003eu, 0x00000015u, 0x00000017u, 0x0004003du, 0x00000018u,
   0x0000001du, 0x0000001cu, 0x0003003eu, 0x0000001au, 0x0000001du, 0x000100fdu,
   0x00010038u,
};

/*
 * spirv-val (--target-env vulkan1.2) verified GLSL 450 fragment shader:
 *   #version 450
 *   layout(set = 0, binding = 0) uniform sampler2D tex;
 *   layout(location = 0) noperspective in vec4 vColor;
 *   layout(location = 1) noperspective in vec2 vUv;
 *   layout(location = 0) out vec4 outColor;
 *   void main() { outColor = texture(tex, vUv) * vColor; }
 */
static const uint32_t volcanic_frag_quad_spv[170] = {
   0x07230203u, 0x00010500u, 0x0008000bu, 0x00000018u, 0x00000000u, 0x00020011u,
   0x00000001u, 0x0006000bu, 0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu,
   0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0009000fu, 0x00000004u,
   0x00000004u, 0x6e69616du, 0x00000000u, 0x00000009u, 0x0000000du, 0x00000011u,
   0x00000015u, 0x00030010u, 0x00000004u, 0x00000007u, 0x00030003u, 0x00000002u,
   0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00050005u,
   0x00000009u, 0x4374756fu, 0x726f6c6fu, 0x00000000u, 0x00030005u, 0x0000000du,
   0x00786574u, 0x00030005u, 0x00000011u, 0x00765576u, 0x00040005u, 0x00000015u,
   0x6c6f4376u, 0x0000726fu, 0x00040047u, 0x00000009u, 0x0000001eu, 0x00000000u,
   0x00040047u, 0x0000000du, 0x00000021u, 0x00000000u, 0x00040047u, 0x0000000du,
   0x00000022u, 0x00000000u, 0x00030047u, 0x00000011u, 0x0000000du, 0x00040047u,
   0x00000011u, 0x0000001eu, 0x00000001u, 0x00030047u, 0x00000015u, 0x0000000du,
   0x00040047u, 0x00000015u, 0x0000001eu, 0x00000000u, 0x00020013u, 0x00000002u,
   0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u,
   0x00040017u, 0x00000007u, 0x00000006u, 0x00000004u, 0x00040020u, 0x00000008u,
   0x00000003u, 0x00000007u, 0x0004003bu, 0x00000008u, 0x00000009u, 0x00000003u,
   0x00090019u, 0x0000000au, 0x00000006u, 0x00000001u, 0x00000000u, 0x00000000u,
   0x00000000u, 0x00000001u, 0x00000000u, 0x0003001bu, 0x0000000bu, 0x0000000au,
   0x00040020u, 0x0000000cu, 0x00000000u, 0x0000000bu, 0x0004003bu, 0x0000000cu,
   0x0000000du, 0x00000000u, 0x00040017u, 0x0000000fu, 0x00000006u, 0x00000002u,
   0x00040020u, 0x00000010u, 0x00000001u, 0x0000000fu, 0x0004003bu, 0x00000010u,
   0x00000011u, 0x00000001u, 0x00040020u, 0x00000014u, 0x00000001u, 0x00000007u,
   0x0004003bu, 0x00000014u, 0x00000015u, 0x00000001u, 0x00050036u, 0x00000002u,
   0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003du,
   0x0000000bu, 0x0000000eu, 0x0000000du, 0x0004003du, 0x0000000fu, 0x00000012u,
   0x00000011u, 0x00050057u, 0x00000007u, 0x00000013u, 0x0000000eu, 0x00000012u,
   0x0004003du, 0x00000007u, 0x00000016u, 0x00000015u, 0x00050085u, 0x00000007u,
   0x00000017u, 0x00000013u, 0x00000016u, 0x0003003eu, 0x00000009u, 0x00000017u,
   0x000100fdu, 0x00010038u,
};

/*
 * spirv-val (--target-env vulkan1.2) verified GLSL 450 fragment shader:
 *   #version 450
 *   layout(location = 0) noperspective in vec4 vColor;
 *   layout(location = 1) noperspective in vec2 vUv;
 *   layout(location = 0) out vec4 outColor;
 *   void main() { outColor = vec4(vUv.x, vUv.y, vColor.b, 1.0); }
 * Quad-vbo40/quad-texpds FS: no texture()/ISA_SMP, outputs UV.x/UV.y/Color.b/1.0.
 */

static const uint32_t volcanic_frag_quad_vbo40_spv[174] = {
   0x07230203u, 0x00010000u, 0x0008000bu, 0x0000001cu, 0x00000000u, 0x00020011u,
   0x00000001u, 0x0006000bu, 0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu,
   0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0008000fu, 0x00000004u,
   0x00000004u, 0x6e69616du, 0x00000000u, 0x00000009u, 0x0000000cu, 0x00000016u,
   0x00030010u, 0x00000004u, 0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u,
   0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00050005u, 0x00000009u,
   0x4374756fu, 0x726f6c6fu, 0x00000000u, 0x00030005u, 0x0000000cu, 0x00765576u,
   0x00040005u, 0x00000016u, 0x6c6f4376u, 0x0000726fu, 0x00040047u, 0x00000009u,
   0x0000001eu, 0x00000000u, 0x00030047u, 0x0000000cu, 0x0000000du, 0x00040047u,
   0x0000000cu, 0x0000001eu, 0x00000001u, 0x00030047u, 0x00000016u, 0x0000000du,
   0x00040047u, 0x00000016u, 0x0000001eu, 0x00000000u, 0x00020013u, 0x00000002u,
   0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u,
   0x00040017u, 0x00000007u, 0x00000006u, 0x00000004u, 0x00040020u, 0x00000008u,
   0x00000003u, 0x00000007u, 0x0004003bu, 0x00000008u, 0x00000009u, 0x00000003u,
   0x00040017u, 0x0000000au, 0x00000006u, 0x00000002u, 0x00040020u, 0x0000000bu,
   0x00000001u, 0x0000000au, 0x0004003bu, 0x0000000bu, 0x0000000cu, 0x00000001u,
   0x00040015u, 0x0000000du, 0x00000020u, 0x00000000u, 0x0004002bu, 0x0000000du,
   0x0000000eu, 0x00000000u, 0x00040020u, 0x0000000fu, 0x00000001u, 0x00000006u,
   0x0004002bu, 0x0000000du, 0x00000012u, 0x00000001u, 0x00040020u, 0x00000015u,
   0x00000001u, 0x00000007u, 0x0004003bu, 0x00000015u, 0x00000016u, 0x00000001u,
   0x0004002bu, 0x0000000du, 0x00000017u, 0x00000002u, 0x0004002bu, 0x00000006u,
   0x0000001au, 0x3f800000u, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u,
   0x00000003u, 0x000200f8u, 0x00000005u, 0x00050041u, 0x0000000fu, 0x00000010u,
   0x0000000cu, 0x0000000eu, 0x0004003du, 0x00000006u, 0x00000011u, 0x00000010u,
   0x00050041u, 0x0000000fu, 0x00000013u, 0x0000000cu, 0x00000012u, 0x0004003du,
   0x00000006u, 0x00000014u, 0x00000013u, 0x00050041u, 0x0000000fu, 0x00000018u,
   0x00000016u, 0x00000017u, 0x0004003du, 0x00000006u, 0x00000019u, 0x00000018u,
   0x00070050u, 0x00000007u, 0x0000001bu, 0x00000011u, 0x00000014u, 0x00000019u,
   0x0000001au, 0x0003003eu, 0x00000009u, 0x0000001bu, 0x000100fdu, 0x00010038u,
};
/*
 * spirv-val (--target-env vulkan1.2) verified GLSL 450 fragment shader:
 *   #version 450
 *   layout(set = 0, binding = 0) uniform sampler2D tex;
 *   layout(location = 1) noperspective in vec2 vUv;
 *   layout(location = 0) out vec4 outColor;
 *   void main() { outColor = texture(tex, vUv); }
 * Quad-smp FS: reads ONLY vUv (loc 1), no vColor/FMUL.
 */

static const uint32_t volcanic_frag_quad_smp_spv[140] = {
   0x07230203u, 0x00010000u, 0x0008000bu, 0x00000014u, 0x00000000u, 0x00020011u,
   0x00000001u, 0x0006000bu, 0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu,
   0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0007000fu, 0x00000004u,
   0x00000004u, 0x6e69616du, 0x00000000u, 0x00000009u, 0x00000011u, 0x00030010u,
   0x00000004u, 0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u,
   0x00000004u, 0x6e69616du, 0x00000000u, 0x00050005u, 0x00000009u, 0x4374756fu,
   0x726f6c6fu, 0x00000000u, 0x00030005u, 0x0000000du, 0x00786574u, 0x00030005u,
   0x00000011u, 0x00765576u, 0x00040047u, 0x00000009u, 0x0000001eu, 0x00000000u,
   0x00040047u, 0x0000000du, 0x00000021u, 0x00000000u, 0x00040047u, 0x0000000du,
   0x00000022u, 0x00000000u, 0x00030047u, 0x00000011u, 0x0000000du, 0x00040047u,
   0x00000011u, 0x0000001eu, 0x00000001u, 0x00020013u, 0x00000002u, 0x00030021u,
   0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u, 0x00040017u,
   0x00000007u, 0x00000006u, 0x00000004u, 0x00040020u, 0x00000008u, 0x00000003u,
   0x00000007u, 0x0004003bu, 0x00000008u, 0x00000009u, 0x00000003u, 0x00090019u,
   0x0000000au, 0x00000006u, 0x00000001u, 0x00000000u, 0x00000000u, 0x00000000u,
   0x00000001u, 0x00000000u, 0x0003001bu, 0x0000000bu, 0x0000000au, 0x00040020u,
   0x0000000cu, 0x00000000u, 0x0000000bu, 0x0004003bu, 0x0000000cu, 0x0000000du,
   0x00000000u, 0x00040017u, 0x0000000fu, 0x00000006u, 0x00000002u, 0x00040020u,
   0x00000010u, 0x00000001u, 0x0000000fu, 0x0004003bu, 0x00000010u, 0x00000011u,
   0x00000001u, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u,
   0x000200f8u, 0x00000005u, 0x0004003du, 0x0000000bu, 0x0000000eu, 0x0000000du,
   0x0004003du, 0x0000000fu, 0x00000012u, 0x00000011u, 0x00050057u, 0x00000007u,
   0x00000013u, 0x0000000eu, 0x00000012u, 0x0003003eu, 0x00000009u, 0x00000013u,
   0x000100fdu, 0x00010038u,
};

#define CANARY_U32 0xdeadbeefU

#define CHECK_VK(call)                                                      \
   do {                                                                     \
      VkResult _r = (call);                                                 \
      if (_r != VK_SUCCESS) {                                               \
         fprintf(stderr, "FAIL: %s returned VkResult=%d\n", #call, (int)_r);\
         return 1;                                                          \
      }                                                                     \
   } while (0)

#define LOAD_INST(fn)                                                    \
   PFN_##fn p_##fn = (PFN_##fn)p_gipa(instance, #fn);                    \
   if (!p_##fn) {                                                        \
      fprintf(stderr, "FAIL: missing instance proc %s\n", #fn);          \
      return 1;                                                          \
   }

#define LOAD_DEV(fn)                                                     \
   PFN_##fn p_##fn = (PFN_##fn)p_vkGetDeviceProcAddr(device, #fn);       \
   if (!p_##fn) {                                                        \
      fprintf(stderr, "FAIL: missing device proc %s\n", #fn);            \
      return 1;                                                          \
   }

/* Minimal self-contained FIPS 180-4 SHA-256 for deterministic RGBA checksums. */
struct smoke_sha256 {
   uint32_t h[8];
   uint8_t buf[64];
   uint64_t total_len;
   size_t buf_len;
};

static inline uint32_t rotr32(uint32_t x, unsigned n)
{
   return (x >> n) | (x << (32U - n));
}

static void sha256_transform(uint32_t state[8], const uint8_t block[64])
{
   static const uint32_t k[64] = {
      0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
      0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
      0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
      0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
      0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
      0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
      0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
      0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
      0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
      0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
      0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
      0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
      0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
      0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
      0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
      0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
   };
   uint32_t w[64];
   for (int i = 0; i < 16; i++) {
      w[i] = ((uint32_t)block[i * 4 + 0] << 24) |
             ((uint32_t)block[i * 4 + 1] << 16) |
             ((uint32_t)block[i * 4 + 2] << 8) |
             ((uint32_t)block[i * 4 + 3]);
   }
   for (int i = 16; i < 64; i++) {
      uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
      uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
   }

   uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
   uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
   for (int i = 0; i < 64; i++) {
      uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
      uint32_t ch = (e & f) ^ ((~e) & g);
      uint32_t t1 = h + s1 + ch + k[i] + w[i];
      uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
      uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      uint32_t t2 = s0 + maj;
      h = g;
      g = f;
      f = e;
      e = d + t1;
      d = c;
      c = b;
      b = a;
      a = t1 + t2;
   }
   state[0] += a;
   state[1] += b;
   state[2] += c;
   state[3] += d;
   state[4] += e;
   state[5] += f;
   state[6] += g;
   state[7] += h;
}

static void sha256_init(struct smoke_sha256 *ctx)
{
   ctx->h[0] = 0x6a09e667u;
   ctx->h[1] = 0xbb67ae85u;
   ctx->h[2] = 0x3c6ef372u;
   ctx->h[3] = 0xa54ff53au;
   ctx->h[4] = 0x510e527fu;
   ctx->h[5] = 0x9b05688cu;
   ctx->h[6] = 0x1f83d9abu;
   ctx->h[7] = 0x5be0cd19u;
   ctx->total_len = 0U;
   ctx->buf_len = 0U;
}

static void sha256_update(struct smoke_sha256 *ctx,
                          const uint8_t *data,
                          size_t len)
{
   ctx->total_len += len;
   while (len > 0U) {
      size_t take = 64U - ctx->buf_len;
      if (take > len)
         take = len;
      memcpy(ctx->buf + ctx->buf_len, data, take);
      ctx->buf_len += take;
      data += take;
      len -= take;
      if (ctx->buf_len == 64U) {
         sha256_transform(ctx->h, ctx->buf);
         ctx->buf_len = 0U;
      }
   }
}

static void sha256_final_hex(struct smoke_sha256 *ctx, char out_hex[65])
{
   uint64_t total_bits = ctx->total_len * 8U;
   uint8_t pad = 0x80u;
   sha256_update(ctx, &pad, 1U);
   uint8_t zero = 0x00u;
   while (ctx->buf_len != 56U)
      sha256_update(ctx, &zero, 1U);
   uint8_t len_be[8];
   for (int i = 0; i < 8; i++)
      len_be[i] = (uint8_t)((total_bits >> (56 - i * 8)) & 0xffU);
   sha256_update(ctx, len_be, 8U);

   for (int i = 0; i < 8; i++)
      snprintf(out_hex + i * 8, 9U, "%08x", ctx->h[i]);
   out_hex[64] = '\0';
}

static inline bool pixel_is_clear(const uint8_t px[4])
{
   /* Expected clear RGBA (0.0, 0.25, 1.0, 1.0) -> [0x00, 0x40+/-1, 0xff, 0xff] */
   return px[0] == 0x00u && px[1] >= 0x3fu && px[1] <= 0x41u &&
          px[2] == 0xffu && px[3] == 0xffu;
}

static inline bool pixel_is_red(const uint8_t px[4])
{
   return px[0] == 0xffu && px[1] == 0x00u && px[2] == 0x00u && px[3] == 0xffu;
}

static inline bool pixel_near(const uint8_t px[4], const uint8_t exp[4], int tol)
{
   for (int c = 0; c < 4; c++) {
      int d = (int)px[c] - (int)exp[c];
      if (d < 0)
         d = -d;
      if (d > tol)
         return false;
   }
   return true;
}

/* Exact TRIANGLE_STRIP barycentric color for the vbo-color quad.
 * Vertex colors in clip space: TL=(-1,-1) Red, TR=(+1,-1) Green,
 * BL=(-1,+1) Blue, BR=(+1,+1) Yellow. Sample at pixel center
 * ((x+0.5)/W, (y+0.5)/H) = (u, v). Triangle 0 (u+v <= 1, TL/TR/BL):
 * (1-u-v)*Red + u*Green + v*Blue. Triangle 1 (u+v > 1, TR/BL/BR):
 * (1-v)*Green + (1-u)*Blue + (u+v-1)*Yellow.
 */
static void vbo_color_expected(uint32_t width, uint32_t height,
                               uint32_t x, uint32_t y, uint8_t exp[4])
{
   float u = ((float)x + 0.5f) / (float)width;
   float v = ((float)y + 0.5f) / (float)height;
   float w_r = 0.0f, w_g = 0.0f, w_b = 0.0f, w_y = 0.0f;
   if (u + v <= 1.0f) {
      w_r = 1.0f - u - v;
      w_g = u;
      w_b = v;
   } else {
      w_g = 1.0f - v;
      w_b = 1.0f - u;
      w_y = u + v - 1.0f;
   }
   float r = w_r + w_y;
   float g = w_g + w_y;
   float b = w_b;
   exp[0] = (uint8_t)(r * 255.0f + 0.5f);
   exp[1] = (uint8_t)(g * 255.0f + 0.5f);
   exp[2] = (uint8_t)(b * 255.0f + 0.5f);
   exp[3] = 0xffU;
}

static bool vbo_pixel_matches(const uint8_t px[4], uint32_t width,
                              uint32_t height, uint32_t x, uint32_t y, int tol)
{
   uint8_t exp[4];
   vbo_color_expected(width, height, x, y, exp);
   return pixel_near(px, exp, tol);
}

static inline bool pixel_is_canary(const uint8_t px[4])
{
   uint32_t v = 0U;
   memcpy(&v, px, sizeof(v));
   return v == CANARY_U32;
}

static void fill_canary(uint8_t *base,
                        uint32_t width,
                        uint32_t height,
                        VkDeviceSize row_pitch)
{
   for (uint32_t y = 0; y < height; y++) {
      uint32_t *row = (uint32_t *)(base + (VkDeviceSize)y * row_pitch);
      for (uint32_t x = 0; x < width; x++)
         row[x] = CANARY_U32;
   }
}

static void compute_rgba_sha256(const uint8_t *base,
                                uint32_t width,
                                uint32_t height,
                                VkDeviceSize row_pitch,
                                char out_hex[65])
{
   struct smoke_sha256 sha;
   sha256_init(&sha);
   for (uint32_t y = 0; y < height; y++)
      sha256_update(&sha, base + (VkDeviceSize)y * row_pitch, (size_t)width * 4U);
   sha256_final_hex(&sha, out_hex);
}

static int write_ppm_p6(const char *path,
                        const uint8_t *base,
                        uint32_t width,
                        uint32_t height,
                        VkDeviceSize row_pitch)
{
   FILE *fp = fopen(path, "wb");
   if (!fp) {
      fprintf(stderr, "FAIL: fopen(%s) for PPM dump failed\n", path);
      return 1;
   }
   fprintf(fp, "P6\n%u %u\n255\n", width, height);
   for (uint32_t y = 0; y < height; y++) {
      const uint8_t *row = base + (VkDeviceSize)y * row_pitch;
      for (uint32_t x = 0; x < width; x++) {
         const uint8_t rgb[3] = { row[x * 4 + 0], row[x * 4 + 1], row[x * 4 + 2] };
         if (fwrite(rgb, 1, 3, fp) != 3U) {
            fprintf(stderr, "FAIL: short write to %s\n", path);
            fclose(fp);
            return 1;
         }
      }
   }
   fclose(fp);
   printf("Wrote PPM proof image: %s (%ux%u P6)\n", path, width, height);
   return 0;
}

/*
 * #version 450
 * void main() {
 *    float x = gl_VertexIndex == 1 ? 3.0 : -1.0;
 *    float y = gl_VertexIndex == 2 ? 3.0 : -1.0;
 *    gl_Position = vec4(x, y, 0, 1);
 * }
 */
static const uint32_t cover_spv[] = {
   0x07230203, 0x00010300, 0x0008000b, 0x00000027, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
   0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
   0x0007000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000b, 0x0000001e, 0x00040047,
   0x0000000b, 0x0000000b, 0x0000002a, 0x00030047, 0x0000001c, 0x00000002, 0x00050048, 0x0000001c,
   0x00000000, 0x0000000b, 0x00000000, 0x00050048, 0x0000001c, 0x00000001, 0x0000000b, 0x00000001,
   0x00050048, 0x0000001c, 0x00000002, 0x0000000b, 0x00000003, 0x00050048, 0x0000001c, 0x00000003,
   0x0000000b, 0x00000004, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016,
   0x00000006, 0x00000020, 0x00040020, 0x00000007, 0x00000007, 0x00000006, 0x00040015, 0x00000009,
   0x00000020, 0x00000001, 0x00040020, 0x0000000a, 0x00000001, 0x00000009, 0x0004003b, 0x0000000a,
   0x0000000b, 0x00000001, 0x0004002b, 0x00000009, 0x0000000d, 0x00000001, 0x00020014, 0x0000000e,
   0x0004002b, 0x00000006, 0x00000010, 0x40400000, 0x0004002b, 0x00000006, 0x00000011, 0xbf800000,
   0x0004002b, 0x00000009, 0x00000015, 0x00000002, 0x00040017, 0x00000018, 0x00000006, 0x00000004,
   0x00040015, 0x00000019, 0x00000020, 0x00000000, 0x0004002b, 0x00000019, 0x0000001a, 0x00000001,
   0x0004001c, 0x0000001b, 0x00000006, 0x0000001a, 0x0006001e, 0x0000001c, 0x00000018, 0x00000006,
   0x0000001b, 0x0000001b, 0x00040020, 0x0000001d, 0x00000003, 0x0000001c, 0x0004003b, 0x0000001d,
   0x0000001e, 0x00000003, 0x0004002b, 0x00000009, 0x0000001f, 0x00000000, 0x0004002b, 0x00000006,
   0x00000022, 0x00000000, 0x0004002b, 0x00000006, 0x00000023, 0x3f800000, 0x00040020, 0x00000025,
   0x00000003, 0x00000018, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8,
   0x00000005, 0x0004003b, 0x00000007, 0x00000008, 0x00000007, 0x0004003b, 0x00000007, 0x00000013,
   0x00000007, 0x0004003d, 0x00000009, 0x0000000c, 0x0000000b, 0x000500aa, 0x0000000e, 0x0000000f,
   0x0000000c, 0x0000000d, 0x000600a9, 0x00000006, 0x00000012, 0x0000000f, 0x00000010, 0x00000011,
   0x0003003e, 0x00000008, 0x00000012, 0x0004003d, 0x00000009, 0x00000014, 0x0000000b, 0x000500aa,
   0x0000000e, 0x00000016, 0x00000014, 0x00000015, 0x000600a9, 0x00000006, 0x00000017, 0x00000016,
   0x00000010, 0x00000011, 0x0003003e, 0x00000013, 0x00000017, 0x0004003d, 0x00000006, 0x00000020,
   0x00000008, 0x0004003d, 0x00000006, 0x00000021, 0x00000013, 0x00070050, 0x00000018, 0x00000024,
   0x00000020, 0x00000021, 0x00000022, 0x00000023, 0x00050041, 0x00000025, 0x00000026, 0x0000001e,
   0x0000001f, 0x0003003e, 0x00000026, 0x00000024, 0x000100fd, 0x00010038,
};

/*
 * #version 450
 * layout(location=0) out vec4 color;
 * void main() { color = vec4(floor(gl_FragCoord.xy) / 255.0, 1, 1); }
 */
static const uint32_t coords_spv[] = {
   0x07230203, 0x00010300, 0x0008000b, 0x00000017, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
   0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
   0x0007000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x00000009, 0x0000000b, 0x00030010,
   0x00000004, 0x00000007, 0x00040047, 0x00000009, 0x0000001e, 0x00000000, 0x00040047, 0x0000000b,
   0x0000000b, 0x0000000f, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016,
   0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000004, 0x00040020, 0x00000008,
   0x00000003, 0x00000007, 0x0004003b, 0x00000008, 0x00000009, 0x00000003, 0x00040020, 0x0000000a,
   0x00000001, 0x00000007, 0x0004003b, 0x0000000a, 0x0000000b, 0x00000001, 0x00040017, 0x0000000c,
   0x00000006, 0x00000002, 0x0004002b, 0x00000006, 0x00000010, 0x437f0000, 0x0004002b, 0x00000006,
   0x00000013, 0x3f800000, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8,
   0x00000005, 0x0004003d, 0x00000007, 0x0000000d, 0x0000000b, 0x0007004f, 0x0000000c, 0x0000000e,
   0x0000000d, 0x0000000d, 0x00000000, 0x00000001, 0x0006000c, 0x0000000c, 0x0000000f, 0x00000001,
   0x00000008, 0x0000000e, 0x00050050, 0x0000000c, 0x00000011, 0x00000010, 0x00000010, 0x00050088,
   0x0000000c, 0x00000012, 0x0000000f, 0x00000011, 0x00050051, 0x00000006, 0x00000014, 0x00000012,
   0x00000000, 0x00050051, 0x00000006, 0x00000015, 0x00000012, 0x00000001, 0x00070050, 0x00000007,
   0x00000016, 0x00000014, 0x00000015, 0x00000013, 0x00000013, 0x0003003e, 0x00000009, 0x00000016,
   0x000100fd, 0x00010038,
};

/*
 * #version 450
 * layout(local_size_x = 1) in;
 * layout(set=0, binding=0, std430) buffer Results { uint a, b, sum, indexed; uint slots[64]; } r;
 * void main() {
 *    uint scratch[64];
 *    for (uint i = 0; i < 64; ++i)
 *       scratch[i] = i + r.b;
 *    uint index = r.a + r.b;
 *    r.sum = index;
 *    r.indexed = scratch[r.a & 63u] + scratch[r.b & 63u];
 *    r.slots[index & 63u] = r.indexed;
 * }
 */
static const uint32_t iadd_spv[] = {
   0x07230203, 0x00010300, 0x0008000b, 0x00000046, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
   0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
   0x0005000f, 0x00000005, 0x00000004, 0x6e69616d, 0x00000000, 0x00060010, 0x00000004, 0x00000011,
   0x00000001, 0x00000001, 0x00000001, 0x00040047, 0x00000018, 0x00000006, 0x00000004, 0x00030047,
   0x00000019, 0x00000002, 0x00050048, 0x00000019, 0x00000000, 0x00000023, 0x00000000, 0x00050048,
   0x00000019, 0x00000001, 0x00000023, 0x00000004, 0x00050048, 0x00000019, 0x00000002, 0x00000023,
   0x00000008, 0x00050048, 0x00000019, 0x00000003, 0x00000023, 0x0000000c, 0x00050048, 0x00000019,
   0x00000004, 0x00000023, 0x00000010, 0x00040047, 0x0000001b, 0x00000021, 0x00000000, 0x00040047,
   0x0000001b, 0x00000022, 0x00000000, 0x00040047, 0x00000045, 0x0000000b, 0x00000019, 0x00020013,
   0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00040015, 0x00000006, 0x00000020, 0x00000000,
   0x00040020, 0x00000007, 0x00000007, 0x00000006, 0x0004002b, 0x00000006, 0x00000009, 0x00000000,
   0x0004002b, 0x00000006, 0x00000010, 0x00000040, 0x00020014, 0x00000011, 0x0004001c, 0x00000013,
   0x00000006, 0x00000010, 0x00040020, 0x00000014, 0x00000007, 0x00000013, 0x0004001c, 0x00000018,
   0x00000006, 0x00000010, 0x0007001e, 0x00000019, 0x00000006, 0x00000006, 0x00000006, 0x00000006,
   0x00000018, 0x00040020, 0x0000001a, 0x0000000c, 0x00000019, 0x0004003b, 0x0000001a, 0x0000001b,
   0x0000000c, 0x00040015, 0x0000001c, 0x00000020, 0x00000001, 0x0004002b, 0x0000001c, 0x0000001d,
   0x00000001, 0x00040020, 0x0000001e, 0x0000000c, 0x00000006, 0x0004002b, 0x0000001c, 0x00000026,
   0x00000000, 0x0004002b, 0x0000001c, 0x0000002c, 0x00000002, 0x0004002b, 0x0000001c, 0x0000002f,
   0x00000003, 0x0004002b, 0x00000006, 0x00000032, 0x0000003f, 0x0004002b, 0x0000001c, 0x0000003d,
   0x00000004, 0x00040017, 0x00000043, 0x00000006, 0x00000003, 0x0004002b, 0x00000006, 0x00000044,
   0x00000001, 0x0006002c, 0x00000043, 0x00000045, 0x00000044, 0x00000044, 0x00000044, 0x00050036,
   0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003b, 0x00000007,
   0x00000008, 0x00000007, 0x0004003b, 0x00000014, 0x00000015, 0x00000007, 0x0004003b, 0x00000007,
   0x00000025, 0x00000007, 0x0003003e, 0x00000008, 0x00000009, 0x000200f9, 0x0000000a, 0x000200f8,
   0x0000000a, 0x000400f6, 0x0000000c, 0x0000000d, 0x00000000, 0x000200f9, 0x0000000e, 0x000200f8,
   0x0000000e, 0x0004003d, 0x00000006, 0x0000000f, 0x00000008, 0x000500b0, 0x00000011, 0x00000012,
   0x0000000f, 0x00000010, 0x000400fa, 0x00000012, 0x0000000b, 0x0000000c, 0x000200f8, 0x0000000b,
   0x0004003d, 0x00000006, 0x00000016, 0x00000008, 0x0004003d, 0x00000006, 0x00000017, 0x00000008,
   0x00050041, 0x0000001e, 0x0000001f, 0x0000001b, 0x0000001d, 0x0004003d, 0x00000006, 0x00000020,
   0x0000001f, 0x00050080, 0x00000006, 0x00000021, 0x00000017, 0x00000020, 0x00050041, 0x00000007,
   0x00000022, 0x00000015, 0x00000016, 0x0003003e, 0x00000022, 0x00000021, 0x000200f9, 0x0000000d,
   0x000200f8, 0x0000000d, 0x0004003d, 0x00000006, 0x00000023, 0x00000008, 0x00050080, 0x00000006,
   0x00000024, 0x00000023, 0x0000001d, 0x0003003e, 0x00000008, 0x00000024, 0x000200f9, 0x0000000a,
   0x000200f8, 0x0000000c, 0x00050041, 0x0000001e, 0x00000027, 0x0000001b, 0x00000026, 0x0004003d,
   0x00000006, 0x00000028, 0x00000027, 0x00050041, 0x0000001e, 0x00000029, 0x0000001b, 0x0000001d,
   0x0004003d, 0x00000006, 0x0000002a, 0x00000029, 0x00050080, 0x00000006, 0x0000002b, 0x00000028,
   0x0000002a, 0x0003003e, 0x00000025, 0x0000002b, 0x0004003d, 0x00000006, 0x0000002d, 0x00000025,
   0x00050041, 0x0000001e, 0x0000002e, 0x0000001b, 0x0000002c, 0x0003003e, 0x0000002e, 0x0000002d,
   0x00050041, 0x0000001e, 0x00000030, 0x0000001b, 0x00000026, 0x0004003d, 0x00000006, 0x00000031,
   0x00000030, 0x000500c7, 0x00000006, 0x00000033, 0x00000031, 0x00000032, 0x00050041, 0x00000007,
   0x00000034, 0x00000015, 0x00000033, 0x0004003d, 0x00000006, 0x00000035, 0x00000034, 0x00050041,
   0x0000001e, 0x00000036, 0x0000001b, 0x0000001d, 0x0004003d, 0x00000006, 0x00000037, 0x00000036,
   0x000500c7, 0x00000006, 0x00000038, 0x00000037, 0x00000032, 0x00050041, 0x00000007, 0x00000039,
   0x00000015, 0x00000038, 0x0004003d, 0x00000006, 0x0000003a, 0x00000039, 0x00050080, 0x00000006,
   0x0000003b, 0x00000035, 0x0000003a, 0x00050041, 0x0000001e, 0x0000003c, 0x0000001b, 0x0000002f,
   0x0003003e, 0x0000003c, 0x0000003b, 0x0004003d, 0x00000006, 0x0000003e, 0x00000025, 0x000500c7,
   0x00000006, 0x0000003f, 0x0000003e, 0x00000032, 0x00050041, 0x0000001e, 0x00000040, 0x0000001b,
   0x0000002f, 0x0004003d, 0x00000006, 0x00000041, 0x00000040, 0x00060041, 0x0000001e, 0x00000042,
   0x0000001b, 0x0000003d, 0x0000003f, 0x0003003e, 0x00000042, 0x00000041, 0x000100fd, 0x00010038,
};

static uint32_t coherent_memory_type(const VkPhysicalDeviceMemoryProperties *props,
                                     VkMemoryRequirements req)
{
   VkMemoryPropertyFlags flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   for (uint32_t i = 0; i < props->memoryTypeCount; i++) {
      if ((req.memoryTypeBits & (1u << i)) &&
          (props->memoryTypes[i].propertyFlags & flags) == flags)
         return i;
   }
   return UINT32_MAX;
}

static int probe_submit(PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr, VkDevice device,
                        VkCommandBuffer cmd, VkQueue queue)
{
   LOAD_DEV(vkCmdPipelineBarrier);
   LOAD_DEV(vkEndCommandBuffer);
   LOAD_DEV(vkQueueSubmit);
   LOAD_DEV(vkQueueWaitIdle);
   VkMemoryBarrier barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
   };
   p_vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                          0, 1, &barrier, 0, NULL, 0, NULL);
   CHECK_VK(p_vkEndCommandBuffer(cmd));
   VkSubmitInfo submit = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                           .commandBufferCount = 1, .pCommandBuffers = &cmd };
   CHECK_VK(p_vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE));
   CHECK_VK(p_vkQueueWaitIdle(queue));
   return 0;
}

static int check_probe_binary(PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr,
                              VkDevice device, VkPipeline pipeline, unsigned stages,
                              size_t *total_bytes)
{
   LOAD_DEV(vkGetPipelineExecutablePropertiesKHR);
   LOAD_DEV(vkGetPipelineExecutableInternalRepresentationsKHR);
   VkPipelineInfoKHR info = { .sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR, .pipeline = pipeline };
   uint32_t count = 0;
   CHECK_VK(p_vkGetPipelineExecutablePropertiesKHR(device, &info, &count, NULL));
   if (count != stages)
      return 1;
   for (unsigned i = 0; i < count; ++i) {
      VkPipelineExecutableInfoKHR exec = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR,
         .pipeline = pipeline, .executableIndex = i,
      };
      VkPipelineExecutableInternalRepresentationKHR ir[2] = {
         { .sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR },
         { .sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR },
      };
      uint32_t n = 2;
      CHECK_VK(p_vkGetPipelineExecutableInternalRepresentationsKHR(device, &exec, &n, ir));
      size_t bytes = 0;
      for (unsigned j = 0; j < n; ++j)
         if (!ir[j].isText)
            bytes += ir[j].dataSize;
      if (!bytes) {
         fprintf(stderr, "FAIL: missing shader binary for executable %u\n", i);
         return 1;
      }
      *total_bytes += bytes;
   }
   return 0;
}

enum {
   XFB_INDEX_OFFSET = 16,
   XFB_RANGE_OFFSET = 32,
   XFB_INITIAL_COUNT = 24,
   XFB_BUFFER_SIZE = 160,
};

static const uint16_t xfb_indices[] = { 2, 0, 1 };

static int record_xfb_probe(PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr, VkDevice device,
                            VkCommandBuffer cmd, VkPipeline pipeline,
                            const VkRenderPassBeginInfo *pass, VkBuffer buffer)
{
   LOAD_DEV(vkCmdBindTransformFeedbackBuffersEXT);
   LOAD_DEV(vkCmdBeginTransformFeedbackEXT);
   LOAD_DEV(vkCmdEndTransformFeedbackEXT);
   LOAD_DEV(vkCmdDrawIndirectByteCountEXT);
   LOAD_DEV(vkCmdBindIndexBuffer);
   LOAD_DEV(vkCmdDrawIndexed);
   LOAD_DEV(vkCmdDraw);
   LOAD_DEV(vkCmdEndRenderPass);
   LOAD_DEV(vkCmdBeginRenderPass);
   LOAD_DEV(vkCmdBindPipeline);
   LOAD_DEV(vkCmdPipelineBarrier);
   VkDeviceSize base = XFB_RANGE_OFFSET, initial = 0, captured = 4, resumed = 8;
   p_vkCmdBindTransformFeedbackBuffersEXT(cmd, 0, 1, &buffer, &base, NULL);
   p_vkCmdBeginTransformFeedbackEXT(cmd, 0, 1, &buffer, &initial);
   p_vkCmdBindIndexBuffer(cmd, buffer, XFB_INDEX_OFFSET, VK_INDEX_TYPE_UINT16);
   p_vkCmdDrawIndexed(cmd, 3, 1, 0, 3, 0);
   p_vkCmdEndTransformFeedbackEXT(cmd, 0, 1, &buffer, &captured);
   p_vkCmdEndRenderPass(cmd);

   VkMemoryBarrier barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT |
                       VK_ACCESS_TRANSFORM_FEEDBACK_WRITE_BIT_EXT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_TRANSFORM_FEEDBACK_COUNTER_READ_BIT_EXT |
                       VK_ACCESS_TRANSFORM_FEEDBACK_WRITE_BIT_EXT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
   };
   p_vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT,
                          VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                          0, 1, &barrier, 0, NULL, 0, NULL);
   p_vkCmdBeginRenderPass(cmd, pass, VK_SUBPASS_CONTENTS_INLINE);
   p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
   p_vkCmdBeginTransformFeedbackEXT(cmd, 0, 1, &buffer, &captured);
   p_vkCmdDrawIndirectByteCountEXT(cmd, 2, 5, buffer, captured, XFB_INITIAL_COUNT, 8);
   p_vkCmdEndTransformFeedbackEXT(cmd, 0, 1, &buffer, &resumed);
   /* Capture is disabled for this off-screen draw. */
   p_vkCmdDraw(cmd, 3, 1, 7, 0);
   return 0;
}

static unsigned check_xfb_probe(const uint32_t *actual)
{
   uint32_t expected[XFB_BUFFER_SIZE / 4];
   memset(expected, 0xcc, sizeof(expected));
   expected[0] = XFB_INITIAL_COUNT;
   expected[1] = 48;
   expected[2] = 96;
   memcpy((char *)expected + XFB_INDEX_OFFSET, xfb_indices, sizeof(xfb_indices));
   const uint32_t captured[] = { 5, 3, 4, 80, 81, 82, 96, 97, 98 };
   for (unsigned i = 0; i < sizeof(captured) / sizeof(captured[0]); ++i)
      expected[(XFB_RANGE_OFFSET + XFB_INITIAL_COUNT + 4 + i * 8) / 4] = captured[i];
   unsigned mismatches = 0;
   for (unsigned i = 0; i < sizeof(expected) / sizeof(expected[0]); ++i)
      if (actual[i] != expected[i] && mismatches++ == 0)
         printf("xfb byte %u got %#x expected %#x\n", 4 * i, actual[i], expected[i]);
   printf("xfb counters=%u,%u capture mismatches=%u\n", actual[1], actual[2], mismatches);
   return mismatches;
}

struct probe_buffer {
   VkBuffer buffer;
   VkDeviceMemory memory;
   void *map;
};

static int probe_buffer_create(PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr,
                               VkDevice device, const VkPhysicalDeviceMemoryProperties *props,
                               VkDeviceSize bytes, VkBufferUsageFlags usage, struct probe_buffer *buf)
{
   LOAD_DEV(vkCreateBuffer);
   LOAD_DEV(vkGetBufferMemoryRequirements);
   LOAD_DEV(vkAllocateMemory);
   LOAD_DEV(vkBindBufferMemory);
   LOAD_DEV(vkMapMemory);
   VkBufferCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = bytes, .usage = usage,
   };
   CHECK_VK(p_vkCreateBuffer(device, &info, NULL, &buf->buffer));
   VkMemoryRequirements req;
   p_vkGetBufferMemoryRequirements(device, buf->buffer, &req);
   VkMemoryAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size, .memoryTypeIndex = coherent_memory_type(props, req),
   };
   if (alloc.memoryTypeIndex == UINT32_MAX)
      return 1;
   CHECK_VK(p_vkAllocateMemory(device, &alloc, NULL, &buf->memory));
   CHECK_VK(p_vkBindBufferMemory(device, buf->buffer, buf->memory, 0));
   CHECK_VK(p_vkMapMemory(device, buf->memory, 0, bytes, 0, &buf->map));
   return 0;
}

struct texel_probe {
   struct probe_buffer buf;
   VkBufferView view;
   VkDescriptorSetLayout layout;
   VkDescriptorPool pool;
   VkDescriptorSet set;
};

static const uint32_t probe_indices[] = { 0, 8191, 8192, 8193, 16499 };
static const uint8_t probe_colors[][4] = {
   { 255, 0, 0, 255 }, { 0, 255, 0, 255 }, { 0, 0, 255, 255 },
   { 255, 255, 0, 255 }, { 0, 255, 255, 255 },
};

static int create_texel_probe(PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr,
                              VkDevice device, const VkPhysicalDeviceMemoryProperties *props,
                              struct texel_probe *tex)
{
   LOAD_DEV(vkCreateBufferView);
   LOAD_DEV(vkCreateDescriptorSetLayout);
   LOAD_DEV(vkCreateDescriptorPool);
   LOAD_DEV(vkAllocateDescriptorSets);
   LOAD_DEV(vkUpdateDescriptorSets);
   const unsigned bytes = 16500 * 4;
   if (probe_buffer_create(p_vkGetDeviceProcAddr, device, props, bytes,
                           VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT, &tex->buf))
      return 1;
   memset(tex->buf.map, 0, bytes);
   for (unsigned i = 0; i < sizeof(probe_indices) / sizeof(probe_indices[0]); ++i)
      memcpy((uint8_t *)tex->buf.map + 4 * probe_indices[i], probe_colors[i], 4);
   VkBufferViewCreateInfo view = { .sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
      .buffer = tex->buf.buffer, .format = VK_FORMAT_R8G8B8A8_UNORM, .range = bytes };
   CHECK_VK(p_vkCreateBufferView(device, &view, NULL, &tex->view));
   VkDescriptorSetLayoutBinding binding = { .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT };
   VkDescriptorSetLayoutCreateInfo layout = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1, .pBindings = &binding };
   CHECK_VK(p_vkCreateDescriptorSetLayout(device, &layout, NULL, &tex->layout));
   VkDescriptorPoolSize size = { binding.descriptorType, 1 };
   VkDescriptorPoolCreateInfo pool = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .poolSizeCount = 1, .pPoolSizes = &size, .maxSets = 1 };
   CHECK_VK(p_vkCreateDescriptorPool(device, &pool, NULL, &tex->pool));
   VkDescriptorSetAllocateInfo alloc = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = tex->pool, .descriptorSetCount = 1, .pSetLayouts = &tex->layout };
   CHECK_VK(p_vkAllocateDescriptorSets(device, &alloc, &tex->set));
   VkWriteDescriptorSet write = { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = tex->set, .descriptorCount = 1, .descriptorType = binding.descriptorType,
      .pTexelBufferView = &tex->view };
   p_vkUpdateDescriptorSets(device, 1, &write, 0, NULL);
   return 0;
}

enum render_probe {
   PROBE_R8_SUBRESOURCE,
   PROBE_PARTIAL_CLEAR,
   PROBE_TILE_COORDS,
   PROBE_XFB,
   PROBE_LOAD_RGBA32F,
   PROBE_LOAD_RGBA32UI,
   PROBE_LOAD_R32UI_SPLIT,
   PROBE_LOAD_RG16F_SPLIT,
   PROBE_LARGE_TEXEL,
};

static int probe_render(PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr, VkDevice device,
                     VkQueue queue, VkCommandBuffer cmd,
                     const VkPhysicalDeviceMemoryProperties *props, enum render_probe test, bool verify, size_t *binary_bytes)
{
   LOAD_DEV(vkCreateImage);
   LOAD_DEV(vkGetImageMemoryRequirements);
   LOAD_DEV(vkAllocateMemory);
   LOAD_DEV(vkBindImageMemory);
   LOAD_DEV(vkMapMemory);
   LOAD_DEV(vkCmdPipelineBarrier);
   LOAD_DEV(vkGetImageSubresourceLayout);
   LOAD_DEV(vkCreateImageView);
   LOAD_DEV(vkCreateRenderPass);
   LOAD_DEV(vkCreateFramebuffer);
   LOAD_DEV(vkCreateShaderModule);
   LOAD_DEV(vkCreatePipelineLayout);
   LOAD_DEV(vkCreateGraphicsPipelines);
   LOAD_DEV(vkBeginCommandBuffer);
   LOAD_DEV(vkCmdBeginRenderPass);
   LOAD_DEV(vkCmdBindPipeline);
   LOAD_DEV(vkCmdDraw);
   LOAD_DEV(vkCmdEndRenderPass);
   LOAD_DEV(vkDestroyPipeline);
   LOAD_DEV(vkDestroyShaderModule);
   LOAD_DEV(vkDestroyPipelineLayout);
   LOAD_DEV(vkDestroyFramebuffer);
   LOAD_DEV(vkDestroyRenderPass);
   LOAD_DEV(vkDestroyImageView);
   LOAD_DEV(vkDestroyImage);
   LOAD_DEV(vkUnmapMemory);
   LOAD_DEV(vkFreeMemory);

   const bool layered = test == PROBE_R8_SUBRESOURCE;
   const bool partial = test == PROBE_PARTIAL_CLEAR;
   const bool tiled = test == PROBE_TILE_COORDS;
   const bool xfb = test == PROBE_XFB;
   const bool load = test >= PROBE_LOAD_RGBA32F && test <= PROBE_LOAD_RG16F_SPLIT;
   const bool split = test == PROBE_LOAD_R32UI_SPLIT || test == PROBE_LOAD_RG16F_SPLIT;
   const bool rg16f = test == PROBE_LOAD_RG16F_SPLIT;
   const bool texel = test == PROBE_LARGE_TEXEL;
   const VkFormat format = layered ? VK_FORMAT_R8_UNORM :
                           test == PROBE_LOAD_RGBA32F ? VK_FORMAT_R32G32B32A32_SFLOAT :
                           test == PROBE_LOAD_RGBA32UI ? VK_FORMAT_R32G32B32A32_UINT :
                           rg16f ? VK_FORMAT_R16G16_SFLOAT :
                           split ? VK_FORMAT_R32_UINT : VK_FORMAT_R8G8B8A8_UNORM;
   VkClearColorValue initial = { .uint32 = { 0xdeadbeef, 0x10203040, 0x98765432, 0xfedcba98 } };
   VkClearColorValue drawn = { .uint32 = { 0x12345678, 0x80000001, 0x13579bdf, 0xabcdef01 } };
   if (test == PROBE_LOAD_RGBA32F || rg16f) {
      initial = (VkClearColorValue){ .float32 = { 0.5f, -17.25f, 1024.0f, 7.75f } };
      drawn = (VkClearColorValue){ .float32 = { -2.0f, 3.5f, 256.0f, 0.125f } };
   }
   const uint32_t size = tiled ? 256 : 64, layers = layered ? 2 : 1;
   VkRect2D area = (partial || load) ? (VkRect2D){ { 7, 11 }, { 43, 37 } } :
                             (VkRect2D){ { 0, 0 }, { size, size } };
   VkRect2D scissor = { { 0, 0 }, { (partial || load) ? 29 : size, size } };
   VkImageCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
      .format = format, .extent = { layered ? 2 * size : size, layered ? 2 * size : size, 1 }, .mipLevels = layered ? 2 : 1, .arrayLayers = layers,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = layered ? VK_IMAGE_TILING_OPTIMAL : VK_IMAGE_TILING_LINEAR,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
               (layered ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0) |
               (layered || load ? VK_IMAGE_USAGE_TRANSFER_DST_BIT : 0),
      .initialLayout = layered || load ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_PREINITIALIZED,
   };
   VkImage image;
   CHECK_VK(p_vkCreateImage(device, &ici, NULL, &image));
   VkMemoryRequirements req;
   p_vkGetImageMemoryRequirements(device, image, &req);
   VkMemoryAllocateInfo alloc = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                                  .allocationSize = req.size,
                                  .memoryTypeIndex = layered ? (uint32_t)__builtin_ctz(req.memoryTypeBits)
                                                             : coherent_memory_type(props, req) };
   if (alloc.memoryTypeIndex == UINT32_MAX)
      return 1;
   VkDeviceMemory mem;
   CHECK_VK(p_vkAllocateMemory(device, &alloc, NULL, &mem));
   CHECK_VK(p_vkBindImageMemory(device, image, mem, 0));
   void *mapped;
   VkBuffer staging = VK_NULL_HANDLE;
   VkDeviceMemory staging_mem = VK_NULL_HANDLE;
   VkBufferImageCopy readback[2] = { 0 };
   VkDeviceSize readback_size = 0;
   if (layered) {
      LOAD_DEV(vkCreateBuffer);
      LOAD_DEV(vkGetBufferMemoryRequirements);
      LOAD_DEV(vkBindBufferMemory);
      for (unsigned mip = 0; mip < ici.mipLevels; ++mip) {
         uint32_t side = ici.extent.width >> mip;
         readback[mip] = (VkBufferImageCopy){
            .bufferOffset = readback_size,
            .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, mip, 0, layers },
            .imageExtent = { side, side, 1 },
         };
         readback_size += (VkDeviceSize)side * side * layers;
      }
      VkBufferCreateInfo info = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
         .size = readback_size, .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT };
      CHECK_VK(p_vkCreateBuffer(device, &info, NULL, &staging));
      VkMemoryRequirements staging_req;
      p_vkGetBufferMemoryRequirements(device, staging, &staging_req);
      alloc.memoryTypeIndex = coherent_memory_type(props, staging_req);
      alloc.allocationSize = staging_req.size;
      if (alloc.memoryTypeIndex == UINT32_MAX)
         return 1;
      CHECK_VK(p_vkAllocateMemory(device, &alloc, NULL, &staging_mem));
      CHECK_VK(p_vkBindBufferMemory(device, staging, staging_mem, 0));
      CHECK_VK(p_vkMapMemory(device, staging_mem, 0, VK_WHOLE_SIZE, 0, &mapped));
   } else {
      CHECK_VK(p_vkMapMemory(device, mem, 0, VK_WHOLE_SIZE, 0, &mapped));
      memset(mapped, 0x55, req.size);
   }
   VkImageView views[2];
   VkImageViewCreateInfo vci = { .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = image, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = format,
      .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 } };
   CHECK_VK(p_vkCreateImageView(device, &vci, NULL, &views[0]));
   if (layered) {
      vci.subresourceRange.baseMipLevel = 1;
      vci.subresourceRange.baseArrayLayer = 1;
      CHECK_VK(p_vkCreateImageView(device, &vci, NULL, &views[1]));
   }
   VkAttachmentDescription att = {
      .format = format, .samples = VK_SAMPLE_COUNT_1_BIT,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
      .initialLayout = layered || load ? VK_IMAGE_LAYOUT_GENERAL : xfb ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_PREINITIALIZED, .finalLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   VkAttachmentDescription attachments[] = { att, att };
   if (layered || load)
      attachments[0].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
   VkAttachmentReference colors[] = {
      { 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL }, { 1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL },
   };
   const uint32_t preserve = 0;
   VkSubpassDescription subpasses[] = {
      { .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS, .colorAttachmentCount = 1, .pColorAttachments = &colors[0] },
      { .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS, .colorAttachmentCount = 1, .pColorAttachments = &colors[1],
        .preserveAttachmentCount = 1, .pPreserveAttachments = &preserve },
   };
   VkSubpassDependency dep = {
      .srcSubpass = VK_SUBPASS_EXTERNAL, .dstSubpass = 0,
      .srcStageMask = layered || load ? VK_PIPELINE_STAGE_TRANSFER_BIT : VK_PIPELINE_STAGE_HOST_BIT,
      .srcAccessMask = layered || load ? VK_ACCESS_TRANSFER_WRITE_BIT : VK_ACCESS_HOST_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT,
   };
   VkSubpassDependency dependencies[] = { dep, dep };
   dependencies[1].dstSubpass = 1;
   VkRenderPassCreateInfo rci = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .attachmentCount = layered ? 2 : 1, .pAttachments = attachments,
      .subpassCount = layered ? 2 : 1, .pSubpasses = subpasses,
      .dependencyCount = layered ? 2 : 1, .pDependencies = dependencies };
   VkRenderPass pass;
   CHECK_VK(p_vkCreateRenderPass(device, &rci, NULL, &pass));
   VkFramebufferCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
      .renderPass = pass, .attachmentCount = layered ? 2 : 1, .pAttachments = views,
      .width = size, .height = size, .layers = 1 };
   VkFramebuffer fb;
   CHECK_VK(p_vkCreateFramebuffer(device, &fci, NULL, &fb));
   VkPipelineLayoutCreateInfo lci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
   struct texel_probe tex = { 0 };
   if (texel) {
      if (create_texel_probe(p_vkGetDeviceProcAddr, device, props, &tex))
         return 1;
      lci.setLayoutCount = 1;
      lci.pSetLayouts = &tex.layout;
   }
   VkPipelineLayout layout;
   CHECK_VK(p_vkCreatePipelineLayout(device, &lci, NULL, &layout));
   VkPipelineShaderStageCreateInfo stages[2];
   VkShaderModuleCreateInfo modules[] = {
      { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .pCode = xfb ? xfb_vert_spv : cover_spv,
        .codeSize = xfb ? sizeof(xfb_vert_spv) : sizeof(cover_spv) },
      { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .pCode = volcanic_frag_red_spv, .codeSize = sizeof(volcanic_frag_red_spv) },
   };
   if (tiled) {
      modules[1].pCode = coords_spv;
      modules[1].codeSize = sizeof(coords_spv);
   } else if (texel) {
      modules[1].pCode = large_texel_spv;
      modules[1].codeSize = sizeof(large_texel_spv);
   } else if (load) {
      const bool float_load = test == PROBE_LOAD_RGBA32F || rg16f;
      modules[1].pCode = float_load ? load_float_spv : load_uint_spv;
      modules[1].codeSize = float_load ? sizeof(load_float_spv) : sizeof(load_uint_spv);
   }
   for (unsigned i = 0; i < 2; i++) {
      stages[i] = (VkPipelineShaderStageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .pName = "main",
         .stage = i ? VK_SHADER_STAGE_FRAGMENT_BIT : VK_SHADER_STAGE_VERTEX_BIT };
      CHECK_VK(p_vkCreateShaderModule(device, &modules[i], NULL, &stages[i].module));
   }
   VkViewport vp = { 0, 0, size, size, 0, 1 };
   VkPipelineViewportStateCreateInfo viewport = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1, .pViewports = &vp, .scissorCount = 1, .pScissors = &scissor };
   VkPipelineRasterizationStateCreateInfo rs = { .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL, .lineWidth = 1 };
   VkPipelineMultisampleStateCreateInfo ms = { .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT };
   VkPipelineColorBlendAttachmentState blend = { .colorWriteMask = 15 };
   VkPipelineColorBlendStateCreateInfo cb = { .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1, .pAttachments = &blend };
   VkPipelineVertexInputStateCreateInfo vi = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
   VkPipelineInputAssemblyStateCreateInfo ia = { .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST };
   VkGraphicsPipelineCreateInfo pci = { .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .flags = binary_bytes ? VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR : 0,
      .stageCount = 2, .pStages = stages, .layout = layout, .renderPass = pass, .subpass = layered ? 1 : 0,
      .pInputAssemblyState = &ia, .pVertexInputState = &vi, .pViewportState = &viewport,
      .pRasterizationState = &rs, .pMultisampleState = &ms, .pColorBlendState = &cb };
   const VkDynamicState scissor_state = VK_DYNAMIC_STATE_SCISSOR;
   VkPipelineDynamicStateCreateInfo dynamic = { .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = 1, .pDynamicStates = &scissor_state };
   if (split)
      pci.pDynamicState = &dynamic;
   VkPipeline pipe;
   CHECK_VK(p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &pci, NULL, &pipe));
   if (binary_bytes && check_probe_binary(p_vkGetDeviceProcAddr, device, pipe, 2, binary_bytes))
      return 1;
   VkBuffer capture_buffer = VK_NULL_HANDLE;
   VkDeviceMemory capture_memory = VK_NULL_HANDLE;
   void *capture_map = NULL;
   if (xfb) {
      LOAD_DEV(vkCreateBuffer);
      LOAD_DEV(vkGetBufferMemoryRequirements);
      LOAD_DEV(vkBindBufferMemory);
      VkBufferCreateInfo info = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
         .size = XFB_BUFFER_SIZE, .usage = VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT |
            VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_COUNTER_BUFFER_BIT_EXT |
            VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT };
      CHECK_VK(p_vkCreateBuffer(device, &info, NULL, &capture_buffer));
      VkMemoryRequirements capture_req;
      p_vkGetBufferMemoryRequirements(device, capture_buffer, &capture_req);
      alloc.memoryTypeIndex = coherent_memory_type(props, capture_req);
      alloc.allocationSize = capture_req.size;
      if (alloc.memoryTypeIndex == UINT32_MAX)
         return 1;
      CHECK_VK(p_vkAllocateMemory(device, &alloc, NULL, &capture_memory));
      CHECK_VK(p_vkBindBufferMemory(device, capture_buffer, capture_memory, 0));
      CHECK_VK(p_vkMapMemory(device, capture_memory, 0, VK_WHOLE_SIZE, 0, &capture_map));
      memset(capture_map, 0xcc, XFB_BUFFER_SIZE);
      *(uint32_t *)capture_map = XFB_INITIAL_COUNT;
      memcpy((char *)capture_map + XFB_INDEX_OFFSET, xfb_indices, sizeof(xfb_indices));
   }
   VkCommandBufferBeginInfo begin = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
   CHECK_VK(p_vkBeginCommandBuffer(cmd, &begin));
   VkImageMemoryBarrier image_barrier = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
      .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = image, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, ici.mipLevels, 0, layers },
   };
   if (layered || load) {
      LOAD_DEV(vkCmdClearColorImage);
      p_vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, NULL, 0, NULL, 1, &image_barrier);
      const VkClearColorValue sentinel = { .float32 = { 0x55 / 255.0f } };
      p_vkCmdClearColorImage(cmd, image, VK_IMAGE_LAYOUT_GENERAL, load ? &initial : &sentinel,
                             1, &image_barrier.subresourceRange);
   }
   VkClearValue clear[2] = { { .color.float32 = { 0, 1, 0, 1 } },
                             { .color.float32 = { 0, 1, 0, 1 } } };
   VkRenderPassBeginInfo rp = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
      .renderPass = pass, .framebuffer = fb, .renderArea = area, .clearValueCount = layered ? 2 : 1, .pClearValues = clear };
   VkEvent event = VK_NULL_HANDLE;
   VkMemoryBarrier2 event_barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT,
   };
   VkDependencyInfo wait = { .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1, .pMemoryBarriers = &event_barrier };
   if (split) {
      LOAD_DEV(vkCreateEvent);
      LOAD_DEV(vkCmdSetEvent2KHR);
      VkEventCreateInfo info = { .sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO };
      CHECK_VK(p_vkCreateEvent(device, &info, NULL, &event));
      p_vkCmdSetEvent2KHR(cmd, event, &wait);
   }
   p_vkCmdBeginRenderPass(cmd, &rp, VK_SUBPASS_CONTENTS_INLINE);
   if (layered) {
      LOAD_DEV(vkCmdNextSubpass);
      p_vkCmdNextSubpass(cmd, VK_SUBPASS_CONTENTS_INLINE);
   }
   p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
   if (texel) {
      LOAD_DEV(vkCmdBindDescriptorSets);
      p_vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &tex.set, 0, NULL);
   }
   if (split) {
      LOAD_DEV(vkCmdSetScissor);
      LOAD_DEV(vkCmdWaitEvents2KHR);
      p_vkCmdSetScissor(cmd, 0, 1, &scissor);
      p_vkCmdDraw(cmd, 3, 1, 0, 0);
      p_vkCmdWaitEvents2KHR(cmd, 1, &event, &wait);
      VkRect2D right = { { 40, 0 }, { size - 40, size } };
      p_vkCmdSetScissor(cmd, 0, 1, &right);
   }
   if (xfb) {
      if (record_xfb_probe(p_vkGetDeviceProcAddr, device, cmd, pipe, &rp, capture_buffer))
         return 1;
   } else {
      p_vkCmdDraw(cmd, 3, 1, 0, 0);
   }
   p_vkCmdEndRenderPass(cmd);
   if (layered) {
      LOAD_DEV(vkCmdCopyImageToBuffer);
      image_barrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
      image_barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
      image_barrier.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
      image_barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
      p_vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &image_barrier);
      p_vkCmdCopyImageToBuffer(cmd, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, staging,
                               ici.mipLevels, readback);
   }
   if (probe_submit(p_vkGetDeviceProcAddr, device, cmd, queue))
      return 1;

   bool counters_ok = true;
   unsigned mismatches = 0;
   unsigned pixels = 0;
   const bool check_pixels = verify || (!load && !texel);
   for (unsigned mip = 0; check_pixels && mip < ici.mipLevels; ++mip) {
      uint32_t side = ici.extent.width >> mip;
      for (uint32_t l = 0; l < layers; l++) {
         VkImageSubresource resource = { VK_IMAGE_ASPECT_COLOR_BIT, mip, l };
         VkSubresourceLayout storage;
         if (layered) {
            storage.offset = readback[mip].bufferOffset + (VkDeviceSize)l * side * side;
            storage.rowPitch = side;
         } else {
            p_vkGetImageSubresourceLayout(device, image, &resource, &storage);
         }
         VkDeviceSize mapped_size = layered ? readback_size : req.size;
         unsigned cpp = layered ? 1 : load && !split ? 16 : 4;
         VkDeviceSize row_bytes = (VkDeviceSize)side * cpp;
         if (storage.offset > mapped_size || row_bytes > mapped_size - storage.offset ||
             storage.rowPitch < row_bytes ||
             (side - 1) > (mapped_size - storage.offset - row_bytes) / storage.rowPitch) {
            fprintf(stderr, "FAIL: invalid image layout at mip %u layer %u\n", mip, l);
            return 1;
         }
         for (uint32_t y = 0; y < side; y++) {
            for (uint32_t x = 0; x < side; x++) {
               const uint8_t *px = (uint8_t *)mapped + storage.offset + y * storage.rowPitch + x * cpp;
               uint8_t expected[16] = { 0x55, 0x55, 0x55, 0x55 };
               pixels++;
               bool in_area = x >= (uint32_t)area.offset.x && y >= (uint32_t)area.offset.y &&
                              x < area.offset.x + area.extent.width && y < area.offset.y + area.extent.height;
               if (load) {
                  bool covered = in_area && (x < scissor.extent.width || (split && x >= 40));
                  if (rg16f) {
                     /* IEEE-754 binary16: (0.5, -17.25) vs (-2.0, 3.5). */
                     const uint16_t init_f16[2] = { 0x3800, 0xcc50 };
                     const uint16_t drawn_f16[2] = { 0xc000, 0x4300 };
                     memcpy(expected, covered ? drawn_f16 : init_f16, cpp);
                  } else {
                     memcpy(expected, covered ? &drawn : &initial, cpp);
                  }
               } else if (texel) {
                  memcpy(expected, probe_colors[x < 4 ? x : 4], cpp);
               } else if (mip == ici.mipLevels - 1 && l == layers - 1 && in_area) {
                  expected[0] = tiled ? x : x < scissor.extent.width ? 255 : 0;
                  expected[1] = tiled ? y : x < scissor.extent.width ? 0 : 255;
                  expected[2] = tiled ? 255 : 0;
                  expected[3] = 255;
               }
               if (memcmp(px, expected, cpp) != 0 && mismatches++ == 0) {
                  unsigned byte = 0;
                  while (px[byte] == expected[byte])
                     byte++;
                  printf("first mismatch layer=%u x=%u y=%u byte=%u actual=%02x expected=%02x\n",
                         l, x, y, byte, px[byte], expected[byte]);
               }
            }
         }
      }
   }
   if ((load || texel) && verify)
      printf("load-texel-etc2 %s pixels=%u mismatches=%u\n",
             texel ? "16500 texels" : rg16f ? "R16G16_SFLOAT split" :
             split ? "R32_UINT split" :
             test == PROBE_LOAD_RGBA32F ? "RGBA32F" : "RGBA32UI", pixels, mismatches);
   else if (!load && !texel)
      printf("%s %s pixels=%u mismatches=%u\n", xfb ? "xfb" : "pvr05-pbe",
          xfb ? "byte-count draw" : layered ? "R8 layer 1 mip 1 attachment 1" : partial ? "partial clear and draw" : "256x256 EOT",
          pixels, mismatches);
   if (xfb) {
      LOAD_DEV(vkDestroyBuffer);
      const uint32_t *counters = capture_map;
      counters_ok = counters[1] == 48 && counters[2] == 96;
      mismatches += check_xfb_probe(capture_map);
      p_vkUnmapMemory(device, capture_memory);
      p_vkDestroyBuffer(device, capture_buffer, NULL);
      p_vkFreeMemory(device, capture_memory, NULL);
   }
   p_vkDestroyPipeline(device, pipe, NULL);
   for (unsigned i = 0; i < 2; i++)
      p_vkDestroyShaderModule(device, stages[i].module, NULL);
   p_vkDestroyPipelineLayout(device, layout, NULL);
   if (split) {
      LOAD_DEV(vkDestroyEvent);
      p_vkDestroyEvent(device, event, NULL);
   }
   if (texel) {
      LOAD_DEV(vkDestroyDescriptorPool);
      LOAD_DEV(vkDestroyDescriptorSetLayout);
      LOAD_DEV(vkDestroyBufferView);
      LOAD_DEV(vkDestroyBuffer);
      p_vkDestroyDescriptorPool(device, tex.pool, NULL);
      p_vkDestroyDescriptorSetLayout(device, tex.layout, NULL);
      p_vkDestroyBufferView(device, tex.view, NULL);
      p_vkUnmapMemory(device, tex.buf.memory);
      p_vkDestroyBuffer(device, tex.buf.buffer, NULL);
      p_vkFreeMemory(device, tex.buf.memory, NULL);
   }
   p_vkDestroyFramebuffer(device, fb, NULL);
   p_vkDestroyRenderPass(device, pass, NULL);
   for (unsigned i = 0; i < fci.attachmentCount; i++)
      p_vkDestroyImageView(device, views[i], NULL);
   p_vkDestroyImage(device, image, NULL);
   if (layered) {
      LOAD_DEV(vkDestroyBuffer);
      p_vkUnmapMemory(device, staging_mem);
      p_vkDestroyBuffer(device, staging, NULL);
      p_vkFreeMemory(device, staging_mem, NULL);
   } else {
      p_vkUnmapMemory(device, mem);
   }
   p_vkFreeMemory(device, mem, NULL);
   return !counters_ok || (verify && mismatches != 0);
}

static int probe_etc2(PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr, VkDevice device,
                      VkQueue queue, VkCommandBuffer cmd,
                      const VkPhysicalDeviceMemoryProperties *props)
{
   LOAD_DEV(vkCreateImage);
   LOAD_DEV(vkGetImageMemoryRequirements);
   LOAD_DEV(vkAllocateMemory);
   LOAD_DEV(vkBindImageMemory);
   LOAD_DEV(vkBeginCommandBuffer);
   LOAD_DEV(vkCmdPipelineBarrier);
   LOAD_DEV(vkCmdCopyBufferToImage);
   LOAD_DEV(vkCmdBlitImage);
   LOAD_DEV(vkCmdCopyImageToBuffer);
   LOAD_DEV(vkDestroyImage);
   LOAD_DEV(vkDestroyBuffer);
   LOAD_DEV(vkUnmapMemory);
   LOAD_DEV(vkFreeMemory);

   /* Individual mode, vertical subblocks, table 0, selector 0:
    * base colors 0 and 136, plus the ETC intensity modifier of 2.
    */
   const uint8_t block[8] = { 0x08, 0x08, 0x08, 0, 0, 0, 0, 0 };
   enum { width = 8, height = 4, image_bytes = width * height * 4 };
   struct probe_buffer staging;
   if (probe_buffer_create(p_vkGetDeviceProcAddr, device, props,
                           sizeof(block) + 2 * image_bytes,
                           VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                           &staging))
      return 1;
   memcpy(staging.map, block, sizeof(block));
   memset((uint8_t *)staging.map + sizeof(block), 0xcc, 2 * image_bytes);
   VkImage images[2];
   VkDeviceMemory memory[2];
   VkImageMemoryBarrier barriers[2];
   for (unsigned i = 0; i < 2; i++) {
      VkImageCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
         .format = i ? VK_FORMAT_R8G8B8A8_UNORM : VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK,
         .extent = { i ? width : 4, height, 1 }, .mipLevels = 1, .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
      };
      CHECK_VK(p_vkCreateImage(device, &info, NULL, &images[i]));
      VkMemoryRequirements req;
      p_vkGetImageMemoryRequirements(device, images[i], &req);
      const char *cpu_xfer = getenv("PVR_VOLCANIC_CPU_TRANSFER");
      uint32_t img_mem_type = (cpu_xfer && strcmp(cpu_xfer, "1") == 0)
                                 ? coherent_memory_type(props, req)
                                 : (uint32_t)__builtin_ctz(req.memoryTypeBits);
      VkMemoryAllocateInfo alloc = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = req.size, .memoryTypeIndex = img_mem_type };
      CHECK_VK(p_vkAllocateMemory(device, &alloc, NULL, &memory[i]));
      CHECK_VK(p_vkBindImageMemory(device, images[i], memory[i], 0));
      barriers[i] = (VkImageMemoryBarrier){
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
         .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = images[i], .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
      };
   }
   VkCommandBufferBeginInfo begin = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
   CHECK_VK(p_vkBeginCommandBuffer(cmd, &begin));
   p_vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                          0, 0, NULL, 0, NULL, 2, barriers);
   VkBufferImageCopy copy = { .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                              .imageExtent = { 4, 4, 1 } };
   p_vkCmdCopyBufferToImage(cmd, staging.buffer, images[0], VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
   VkMemoryBarrier transfer = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT,
      .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT,
   };
   VkImageBlit blit = {
      .srcSubresource = copy.imageSubresource, .dstSubresource = copy.imageSubresource,
      .srcOffsets = { { 0, 0, 0 }, { 4, 4, 1 } }, .dstOffsets = { { 0, 0, 0 }, { width, height, 1 } },
   };
   for (unsigned i = 0; i < 2; ++i) {
      p_vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &transfer, 0, NULL, 0, NULL);
      p_vkCmdBlitImage(cmd, images[0], VK_IMAGE_LAYOUT_GENERAL, images[1], VK_IMAGE_LAYOUT_GENERAL,
                       1, &blit, i ? VK_FILTER_LINEAR : VK_FILTER_NEAREST);
      p_vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &transfer, 0, NULL, 0, NULL);
      copy.bufferOffset = sizeof(block) + i * image_bytes;
      copy.imageExtent.width = width;
      p_vkCmdCopyImageToBuffer(cmd, images[1], VK_IMAGE_LAYOUT_GENERAL, staging.buffer, 1, &copy);
   }
   if (probe_submit(p_vkGetDeviceProcAddr, device, cmd, queue))
      return 1;
   unsigned mismatches = 0;
   const uint8_t linear[width] = { 2, 2, 2, 36, 104, 138, 138, 138 };
   for (unsigned i = 0; i < 2; i++) {
      const uint8_t *pixels = (const uint8_t *)staging.map + sizeof(block) + i * image_bytes;
      for (unsigned j = 0; j < width * height; j++) {
         unsigned x = j % width;
         uint8_t gray = i ? linear[x] : x < 4 ? 2 : 138;
         const uint8_t expected[] = { gray, gray, gray, 255 };
         mismatches += memcmp(pixels + j * 4, expected, 4) != 0;
      }
      p_vkDestroyImage(device, images[i], NULL);
      p_vkFreeMemory(device, memory[i], NULL);
   }
   p_vkUnmapMemory(device, staging.memory);
   p_vkDestroyBuffer(device, staging.buffer, NULL);
   p_vkFreeMemory(device, staging.memory, NULL);
   printf("ETC2 nearest and linear pixels=%u mismatches=%u\n", 2 * width * height, mismatches);
   return mismatches != 0;
}

static int probe_iadd(PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr, VkDevice device,
                      VkQueue queue, VkCommandBuffer cmd,
                      const VkPhysicalDeviceMemoryProperties *props, bool verify, size_t *binary_bytes)
{
   LOAD_DEV(vkCreateBuffer);
   LOAD_DEV(vkGetBufferMemoryRequirements);
   LOAD_DEV(vkAllocateMemory);
   LOAD_DEV(vkBindBufferMemory);
   LOAD_DEV(vkMapMemory);
   LOAD_DEV(vkCreateDescriptorSetLayout);
   LOAD_DEV(vkCreateDescriptorPool);
   LOAD_DEV(vkAllocateDescriptorSets);
   LOAD_DEV(vkUpdateDescriptorSets);
   LOAD_DEV(vkCreateShaderModule);
   LOAD_DEV(vkCreatePipelineLayout);
   LOAD_DEV(vkCreateComputePipelines);
   LOAD_DEV(vkBeginCommandBuffer);
   LOAD_DEV(vkCmdBindPipeline);
   LOAD_DEV(vkCmdBindDescriptorSets);
   LOAD_DEV(vkCmdDispatch);
   LOAD_DEV(vkDestroyPipeline);
   LOAD_DEV(vkDestroyShaderModule);
   LOAD_DEV(vkDestroyPipelineLayout);
   LOAD_DEV(vkDestroyDescriptorPool);
   LOAD_DEV(vkDestroyDescriptorSetLayout);
   LOAD_DEV(vkDestroyBuffer);
   LOAD_DEV(vkUnmapMemory);
   LOAD_DEV(vkFreeMemory);
   struct results { uint32_t a, b, sum, indexed, slots[64]; } *r;
   VkBufferCreateInfo bci = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                              .size = sizeof(*r), .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT };
   VkBuffer buf;
   CHECK_VK(p_vkCreateBuffer(device, &bci, NULL, &buf));
   VkMemoryRequirements req;
   p_vkGetBufferMemoryRequirements(device, buf, &req);
   VkMemoryAllocateInfo ai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                               .allocationSize = req.size, .memoryTypeIndex = coherent_memory_type(props, req) };
   if (ai.memoryTypeIndex == UINT32_MAX)
      return 1;
   VkDeviceMemory mem;
   CHECK_VK(p_vkAllocateMemory(device, &ai, NULL, &mem));
   CHECK_VK(p_vkBindBufferMemory(device, buf, mem, 0));
   void *map;
   CHECK_VK(p_vkMapMemory(device, mem, 0, VK_WHOLE_SIZE, 0, &map));
   r = map;
   memset(r, 0xff, sizeof(*r));
   r->a = 17;
   r->b = 42;
   VkDescriptorSetLayoutBinding binding = { .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT };
   VkDescriptorSetLayoutCreateInfo dl = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1, .pBindings = &binding };
   VkDescriptorSetLayout dsl;
   CHECK_VK(p_vkCreateDescriptorSetLayout(device, &dl, NULL, &dsl));
   VkDescriptorPoolSize size = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1 };
   VkDescriptorPoolCreateInfo dp = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &size };
   VkDescriptorPool pool;
   CHECK_VK(p_vkCreateDescriptorPool(device, &dp, NULL, &pool));
   VkDescriptorSetAllocateInfo da = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = pool, .descriptorSetCount = 1, .pSetLayouts = &dsl };
   VkDescriptorSet set;
   CHECK_VK(p_vkAllocateDescriptorSets(device, &da, &set));
   VkDescriptorBufferInfo bi = { buf, 0, sizeof(*r) };
   VkWriteDescriptorSet write = { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set,
      .descriptorType = size.type, .descriptorCount = 1, .pBufferInfo = &bi };
   p_vkUpdateDescriptorSets(device, 1, &write, 0, NULL);
   VkPipelineLayoutCreateInfo pl = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1, .pSetLayouts = &dsl };
   VkPipelineLayout layout;
   CHECK_VK(p_vkCreatePipelineLayout(device, &pl, NULL, &layout));
   VkShaderModuleCreateInfo sm = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .pCode = iadd_spv, .codeSize = sizeof(iadd_spv) };
   VkShaderModule module;
   CHECK_VK(p_vkCreateShaderModule(device, &sm, NULL, &module));
   VkComputePipelineCreateInfo cp = { .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .flags = binary_bytes ? VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR : 0,
      .layout = layout, .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = module, .pName = "main" } };
   VkPipeline pipe;
   CHECK_VK(p_vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cp, NULL, &pipe));
   if (binary_bytes && check_probe_binary(p_vkGetDeviceProcAddr, device, pipe, 1, binary_bytes))
      return 1;
   VkCommandBufferBeginInfo begin = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
   CHECK_VK(p_vkBeginCommandBuffer(cmd, &begin));
   p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
   p_vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, NULL);
   p_vkCmdDispatch(cmd, 1, 1, 1);
   if (probe_submit(p_vkGetDeviceProcAddr, device, cmd, queue))
      return 1;
   bool ok = r->a == 17 && r->b == 42 && r->sum == 59 && r->indexed == 143;
   for (unsigned i = 0; i < 64; i++)
      ok &= r->slots[i] == (i == 59 ? 143 : UINT32_MAX);
   printf("pvr02-iadd a=%u b=%u sum=%u scratch sum=%u slots[59]=%u\n",
          r->a, r->b, r->sum, r->indexed, r->slots[59]);
   p_vkDestroyPipeline(device, pipe, NULL);
   p_vkDestroyShaderModule(device, module, NULL);
   p_vkDestroyPipelineLayout(device, layout, NULL);
   p_vkDestroyDescriptorPool(device, pool, NULL);
   p_vkDestroyDescriptorSetLayout(device, dsl, NULL);
   p_vkDestroyBuffer(device, buf, NULL);
   p_vkUnmapMemory(device, mem);
   p_vkFreeMemory(device, mem, NULL);
   return verify && !ok;
}

static int probe_msaa4x(PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr, VkDevice device,
                        VkQueue queue, VkCommandBuffer cmd,
                        const VkPhysicalDeviceMemoryProperties *props,
                        bool verify, size_t *binary_bytes)
{
   LOAD_DEV(vkCreateImage);
   LOAD_DEV(vkGetImageMemoryRequirements);
   LOAD_DEV(vkAllocateMemory);
   LOAD_DEV(vkBindImageMemory);
   LOAD_DEV(vkGetImageSubresourceLayout);
   LOAD_DEV(vkMapMemory);
   LOAD_DEV(vkUnmapMemory);
   LOAD_DEV(vkFreeMemory);
   LOAD_DEV(vkCreateImageView);
   LOAD_DEV(vkCreateRenderPass);
   LOAD_DEV(vkCreateFramebuffer);
   LOAD_DEV(vkCreateShaderModule);
   LOAD_DEV(vkCreateDescriptorSetLayout);
   LOAD_DEV(vkCreateDescriptorPool);
   LOAD_DEV(vkAllocateDescriptorSets);
   LOAD_DEV(vkUpdateDescriptorSets);
   LOAD_DEV(vkCreatePipelineLayout);
   LOAD_DEV(vkCreateGraphicsPipelines);
   LOAD_DEV(vkBeginCommandBuffer);
   LOAD_DEV(vkCmdBeginRenderPass);
   LOAD_DEV(vkCmdBindPipeline);
   LOAD_DEV(vkCmdBindDescriptorSets);
   LOAD_DEV(vkCmdSetViewport);
   LOAD_DEV(vkCmdSetScissor);
   LOAD_DEV(vkCmdDraw);
   LOAD_DEV(vkCmdEndRenderPass);
   LOAD_DEV(vkDestroyPipeline);
   LOAD_DEV(vkDestroyPipelineLayout);
   LOAD_DEV(vkDestroyDescriptorPool);
   LOAD_DEV(vkDestroyDescriptorSetLayout);
   LOAD_DEV(vkDestroyShaderModule);
   LOAD_DEV(vkDestroyFramebuffer);
   LOAD_DEV(vkDestroyRenderPass);
   LOAD_DEV(vkDestroyImageView);
   LOAD_DEV(vkDestroyImage);

   const uint32_t w = 64U, h = 64U;
   VkImage ms_col = VK_NULL_HANDLE, ms_dep = VK_NULL_HANDLE, res_img = VK_NULL_HANDLE;
   VkImageCreateInfo ms_ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = { w, h, 1U },
      .mipLevels = 1U,
      .arrayLayers = 1U,
      .samples = VK_SAMPLE_COUNT_4_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
   };
   CHECK_VK(p_vkCreateImage(device, &ms_ci, NULL, &ms_col));
   ms_ci.format = VK_FORMAT_D32_SFLOAT;
   ms_ci.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
   CHECK_VK(p_vkCreateImage(device, &ms_ci, NULL, &ms_dep));
   VkImageCreateInfo res_ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = { w, h, 1U },
      .mipLevels = 1U,
      .arrayLayers = 1U,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_LINEAR,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
   };
   CHECK_VK(p_vkCreateImage(device, &res_ci, NULL, &res_img));

   VkImage imgs[3] = { ms_col, ms_dep, res_img };
   VkDeviceMemory mems[3] = { VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE };
   for (unsigned i = 0; i < 3U; ++i) {
      VkMemoryRequirements req;
      p_vkGetImageMemoryRequirements(device, imgs[i], &req);
      uint32_t mti = (i == 2U) ? coherent_memory_type(props, req)
                               : (uint32_t)__builtin_ctz(req.memoryTypeBits);
      if (mti == UINT32_MAX)
         return 1;
      VkMemoryAllocateInfo ai = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = req.size,
         .memoryTypeIndex = mti,
      };
      CHECK_VK(p_vkAllocateMemory(device, &ai, NULL, &mems[i]));
      CHECK_VK(p_vkBindImageMemory(device, imgs[i], mems[i], 0));
   }

   VkImageView views[3] = { VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE };
   const VkFormat fmts[3] = { VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_D32_SFLOAT, VK_FORMAT_R8G8B8A8_UNORM };
   const VkImageAspectFlags asps[3] = { VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_ASPECT_COLOR_BIT };
   for (unsigned i = 0; i < 3U; ++i) {
      VkImageViewCreateInfo ivci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = imgs[i],
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = fmts[i],
         .subresourceRange = { .aspectMask = asps[i], .levelCount = 1U, .layerCount = 1U },
      };
      CHECK_VK(p_vkCreateImageView(device, &ivci, NULL, &views[i]));
   }

   const VkAttachmentDescription ms_atts[2] = {
      {
         .format = VK_FORMAT_R8G8B8A8_UNORM,
         .samples = VK_SAMPLE_COUNT_4_BIT,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
         .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
         .finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      },
      {
         .format = VK_FORMAT_D32_SFLOAT,
         .samples = VK_SAMPLE_COUNT_4_BIT,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
         .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
         .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
         .finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      },
   };
   const VkAttachmentReference ms_cref = { 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
   const VkAttachmentReference ms_dref = { 1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
   const VkSubpassDescription ms_sub = {
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .colorAttachmentCount = 1U,
      .pColorAttachments = &ms_cref,
      .pDepthStencilAttachment = &ms_dref,
   };
   const VkSubpassDependency ms_dep_sync = {
      .srcSubpass = 0U,
      .dstSubpass = VK_SUBPASS_EXTERNAL,
      .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
   };
   const VkRenderPassCreateInfo rp_ms_ci = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .attachmentCount = 2U,
      .pAttachments = ms_atts,
      .subpassCount = 1U,
      .pSubpasses = &ms_sub,
      .dependencyCount = 1U,
      .pDependencies = &ms_dep_sync,
   };
   VkRenderPass rp_ms = VK_NULL_HANDLE;
   CHECK_VK(p_vkCreateRenderPass(device, &rp_ms_ci, NULL, &rp_ms));

   const VkAttachmentDescription res_att = {
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
      .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
      .finalLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   const VkAttachmentReference res_cref = { 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
   const VkSubpassDescription res_sub = {
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .colorAttachmentCount = 1U,
      .pColorAttachments = &res_cref,
   };
   const VkRenderPassCreateInfo rp_res_ci = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .attachmentCount = 1U,
      .pAttachments = &res_att,
      .subpassCount = 1U,
      .pSubpasses = &res_sub,
      .dependencyCount = 1U,
      .pDependencies = &(VkSubpassDependency){
         .srcSubpass = 0U,
         .dstSubpass = VK_SUBPASS_EXTERNAL,
         .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_HOST_BIT,
         .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
         .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
      },
   };
   VkRenderPass rp_res = VK_NULL_HANDLE;
   CHECK_VK(p_vkCreateRenderPass(device, &rp_res_ci, NULL, &rp_res));

   const VkFramebufferCreateInfo fb_ms_ci = {
      .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
      .renderPass = rp_ms,
      .attachmentCount = 2U,
      .pAttachments = views,
      .width = w,
      .height = h,
      .layers = 1U,
   };
   VkFramebuffer fb_ms = VK_NULL_HANDLE;
   CHECK_VK(p_vkCreateFramebuffer(device, &fb_ms_ci, NULL, &fb_ms));

   const VkFramebufferCreateInfo fb_res_ci = {
      .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
      .renderPass = rp_res,
      .attachmentCount = 1U,
      .pAttachments = &views[2],
      .width = w,
      .height = h,
      .layers = 1U,
   };
   VkFramebuffer fb_res = VK_NULL_HANDLE;
   CHECK_VK(p_vkCreateFramebuffer(device, &fb_res_ci, NULL, &fb_res));

   VkShaderModule vs_mod = VK_NULL_HANDLE, ms_fs_mod = VK_NULL_HANDLE, res_fs_mod = VK_NULL_HANDLE;
   CHECK_VK(p_vkCreateShaderModule(device, &(VkShaderModuleCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(volcanic_msaa4x_quad_vert_spv),
      .pCode = volcanic_msaa4x_quad_vert_spv }, NULL, &vs_mod));
   CHECK_VK(p_vkCreateShaderModule(device, &(VkShaderModuleCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(volcanic_msaa4x_write_frag_spv),
      .pCode = volcanic_msaa4x_write_frag_spv }, NULL, &ms_fs_mod));
   CHECK_VK(p_vkCreateShaderModule(device, &(VkShaderModuleCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(volcanic_msaa4x_read_frag_spv),
      .pCode = volcanic_msaa4x_read_frag_spv }, NULL, &res_fs_mod));

   const VkDescriptorSetLayoutBinding dsl_b = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
   };
   VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
   CHECK_VK(p_vkCreateDescriptorSetLayout(device, &(VkDescriptorSetLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1, .pBindings = &dsl_b }, NULL, &dsl));
   const VkDescriptorPoolSize dp_s = { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1 };
   VkDescriptorPool dpool = VK_NULL_HANDLE;
   CHECK_VK(p_vkCreateDescriptorPool(device, &(VkDescriptorPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &dp_s }, NULL, &dpool));
   VkDescriptorSet dset = VK_NULL_HANDLE;
   CHECK_VK(p_vkAllocateDescriptorSets(device, &(VkDescriptorSetAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = dpool, .descriptorSetCount = 1, .pSetLayouts = &dsl }, &dset));
   const VkDescriptorImageInfo dii = {
      .imageView = views[0],
      .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
   };
   p_vkUpdateDescriptorSets(device, 1, &(VkWriteDescriptorSet){
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = dset, .dstBinding = 0, .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = &dii }, 0, NULL);

   VkPipelineLayout pl_empty = VK_NULL_HANDLE, pl_tex = VK_NULL_HANDLE;
   CHECK_VK(p_vkCreatePipelineLayout(device, &(VkPipelineLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO }, NULL, &pl_empty));
   CHECK_VK(p_vkCreatePipelineLayout(device, &(VkPipelineLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1, .pSetLayouts = &dsl }, NULL, &pl_tex));

   const VkPipelineVertexInputStateCreateInfo vi = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
   const VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   const VkPipelineViewportStateCreateInfo vp = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1, .scissorCount = 1,
   };
   const VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL,
      .cullMode = VK_CULL_MODE_NONE,
      .lineWidth = 1.0f,
   };
   const VkDynamicState dyns[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
   const VkPipelineDynamicStateCreateInfo dyn = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = 2, .pDynamicStates = dyns,
   };
   const VkPipelineColorBlendAttachmentState cba = { .colorWriteMask = 0xf };
   const VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1, .pAttachments = &cba,
   };
   const VkPipelineMultisampleStateCreateInfo ms4 = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_4_BIT,
      .sampleShadingEnable = VK_TRUE,
      .minSampleShading = 1.0f,
   };
   const VkPipelineMultisampleStateCreateInfo ms1 = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   const VkPipelineDepthStencilStateCreateInfo ds_on = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
      .depthTestEnable = VK_TRUE,
      .depthWriteEnable = VK_TRUE,
      .depthCompareOp = VK_COMPARE_OP_ALWAYS,
   };
   const VkPipelineShaderStageCreateInfo ms_stages[2] = {
      { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs_mod, .pName = "main" },
      { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = ms_fs_mod, .pName = "main" },
   };
   const VkPipelineShaderStageCreateInfo res_stages[2] = {
      { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs_mod, .pName = "main" },
      { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = res_fs_mod, .pName = "main" },
   };
   const VkPipelineCreateFlags pipe_flags =
      binary_bytes ? VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR : 0U;
   VkPipeline ms_pipe = VK_NULL_HANDLE, res_pipe = VK_NULL_HANDLE;
   CHECK_VK(p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &(VkGraphicsPipelineCreateInfo){
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .flags = pipe_flags,
      .stageCount = 2, .pStages = ms_stages, .pVertexInputState = &vi, .pInputAssemblyState = &ia,
      .pViewportState = &vp, .pRasterizationState = &rs, .pMultisampleState = &ms4,
      .pDepthStencilState = &ds_on, .pColorBlendState = &cb, .pDynamicState = &dyn,
      .layout = pl_empty, .renderPass = rp_ms,
   }, NULL, &ms_pipe));
   CHECK_VK(p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &(VkGraphicsPipelineCreateInfo){
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .flags = pipe_flags,
      .stageCount = 2, .pStages = res_stages, .pVertexInputState = &vi, .pInputAssemblyState = &ia,
      .pViewportState = &vp, .pRasterizationState = &rs, .pMultisampleState = &ms1,
      .pColorBlendState = &cb, .pDynamicState = &dyn,
      .layout = pl_tex, .renderPass = rp_res,
   }, NULL, &res_pipe));
   if (binary_bytes &&
       (check_probe_binary(p_vkGetDeviceProcAddr, device, ms_pipe, 2, binary_bytes) ||
        check_probe_binary(p_vkGetDeviceProcAddr, device, res_pipe, 2, binary_bytes)))
      return 1;

   CHECK_VK(p_vkBeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO }));
   const VkViewport viewport = { 0.0f, 0.0f, (float)w, (float)h, 0.0f, 1.0f };
   const VkRect2D scissor = { { 0, 0 }, { w, h } };
   const VkClearValue ms_clears[2] = {
      { .color = { .float32 = { 0.0f, 0.0f, 0.0f, 0.0f } } },
      { .depthStencil = { 1.0f, 0U } },
   };
   p_vkCmdBeginRenderPass(cmd, &(VkRenderPassBeginInfo){
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, .renderPass = rp_ms,
      .framebuffer = fb_ms, .renderArea = scissor, .clearValueCount = 2, .pClearValues = ms_clears
   }, VK_SUBPASS_CONTENTS_INLINE);
   p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ms_pipe);
   p_vkCmdSetViewport(cmd, 0, 1, &viewport);
   p_vkCmdSetScissor(cmd, 0, 1, &scissor);
   p_vkCmdDraw(cmd, 3, 1, 0, 0);
   p_vkCmdEndRenderPass(cmd);

   const VkClearValue res_clear = { .color = { .float32 = { 0.1f, 0.2f, 0.3f, 1.0f } } };
   p_vkCmdBeginRenderPass(cmd, &(VkRenderPassBeginInfo){
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, .renderPass = rp_res,
      .framebuffer = fb_res, .renderArea = scissor, .clearValueCount = 1, .pClearValues = &res_clear
   }, VK_SUBPASS_CONTENTS_INLINE);
   p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, res_pipe);
   p_vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl_tex, 0, 1, &dset, 0, NULL);
   p_vkCmdSetViewport(cmd, 0, 1, &viewport);
   p_vkCmdSetScissor(cmd, 0, 1, &scissor);
   p_vkCmdDraw(cmd, 3, 1, 0, 0);
   p_vkCmdEndRenderPass(cmd);
   if (probe_submit(p_vkGetDeviceProcAddr, device, cmd, queue))
      return 1;

   VkImageSubresource sub = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0 };
   VkSubresourceLayout lay = { 0 };
   p_vkGetImageSubresourceLayout(device, res_img, &sub, &lay);
   void *mapped = NULL;
   CHECK_VK(p_vkMapMemory(device, mems[2], 0, VK_WHOLE_SIZE, 0, &mapped));
   const uint8_t *base = (const uint8_t *)mapped + lay.offset;
   static const struct { uint32_t x, y; uint8_t rgba[4]; } expect[4] = {
      { 16U, 16U, { 255U, 0U, 0U, 255U } },
      { 48U, 16U, { 0U, 255U, 0U, 255U } },
      { 16U, 48U, { 0U, 0U, 255U, 255U } },
      { 48U, 48U, { 255U, 255U, 0U, 255U } },
   };
   bool ok = true;
   for (unsigned q = 0; q < 4U; ++q) {
      const uint8_t *px = base + expect[q].y * lay.rowPitch + expect[q].x * 4U;
      printf("msaa4x sample[%u] (%u,%u)=[%02x,%02x,%02x,%02x]\n",
             q, expect[q].x, expect[q].y, px[0], px[1], px[2], px[3]);
   }
   /* The fetch shader selects one sample per quadrant. Check every tile,
    * not just the four representative pixels printed above.
    */
   for (uint32_t y = 0; y < h && ok; y++) {
      for (uint32_t x = 0; x < w; x++) {
         const unsigned q = (x >= w / 2) + 2 * (y >= h / 2);
         const uint8_t *px = base + y * lay.rowPitch + x * 4U;
         if (memcmp(px, expect[q].rgba, 4) != 0) {
            if (verify)
               fprintf(stderr, "FAIL: sample %u mismatch at (%u,%u)\n", q, x, y);
            ok = false;
            break;
         }
      }
   }
   p_vkUnmapMemory(device, mems[2]);

   p_vkDestroyPipeline(device, res_pipe, NULL);
   p_vkDestroyPipeline(device, ms_pipe, NULL);
   p_vkDestroyPipelineLayout(device, pl_tex, NULL);
   p_vkDestroyPipelineLayout(device, pl_empty, NULL);
   p_vkDestroyDescriptorPool(device, dpool, NULL);
   p_vkDestroyDescriptorSetLayout(device, dsl, NULL);
   p_vkDestroyShaderModule(device, res_fs_mod, NULL);
   p_vkDestroyShaderModule(device, ms_fs_mod, NULL);
   p_vkDestroyShaderModule(device, vs_mod, NULL);
   p_vkDestroyFramebuffer(device, fb_res, NULL);
   p_vkDestroyFramebuffer(device, fb_ms, NULL);
   p_vkDestroyRenderPass(device, rp_res, NULL);
   p_vkDestroyRenderPass(device, rp_ms, NULL);
   for (unsigned i = 0; i < 3U; ++i) {
      p_vkDestroyImageView(device, views[i], NULL);
      p_vkDestroyImage(device, imgs[i], NULL);
      p_vkFreeMemory(device, mems[i], NULL);
   }
   return (verify && !ok) ? 1 : 0;
}

int main(int argc, char **argv)
{
   const char *icd_path = getenv("PVR_SMOKE_ICD_LIB");
   const char *mode = "both";
   const char *ppm_path = NULL;
   uint32_t width = 256U;
   uint32_t height = 256U;
   bool width_set = false;
   bool height_set = false;
   bool require_binary = false;
   bool verify_pixels = false;
   bool dump_cs = false;

   for (int i = 1; i < argc; i++) {
      if (strcmp(argv[i], "--icd") == 0 && i + 1 < argc) {
         icd_path = argv[++i];
      } else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
         mode = argv[++i];
      } else if (strcmp(argv[i], "--width") == 0 && i + 1 < argc) {
         width = (uint32_t)strtoul(argv[++i], NULL, 0);
         width_set = true;
      } else if (strcmp(argv[i], "--height") == 0 && i + 1 < argc) {
         height = (uint32_t)strtoul(argv[++i], NULL, 0);
         height_set = true;
      } else if (strcmp(argv[i], "--require-binary") == 0) {
         require_binary = true;
      } else if (strcmp(argv[i], "--verify-pixels") == 0) {
         verify_pixels = true;
      } else if (strcmp(argv[i], "--dump-ppm") == 0 && i + 1 < argc) {
         ppm_path = argv[++i];
      } else if (strcmp(argv[i], "--dump-cs") == 0) {
         dump_cs = true;
      } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
         printf("Usage: %s [--icd <libvulkan_powervr_mesa.so>] "
                "[--mode clear|triangle|both|vbo-color|quad|quad-vbo40|quad-texpds|quad-smp|pvr05-pbe|pvr02-iadd|xfb|load-texel-etc2|msaa4x] "
                "[--width N] [--height N] "
                "[--require-binary] [--verify-pixels] [--dump-ppm <path>] "
                "[--dump-cs]\n",
                argv[0]);
         return 0;
      } else {
         fprintf(stderr, "FAIL: unknown argument '%s'\n", argv[i]);
         return 1;
      }
   }

   const bool run_clear = (strcmp(mode, "clear") == 0 || strcmp(mode, "both") == 0);
   const bool run_tri = (strcmp(mode, "triangle") == 0 || strcmp(mode, "both") == 0);
   const bool run_vbo = (strcmp(mode, "vbo-color") == 0);
   const bool run_quad = (strcmp(mode, "quad") == 0);
   const bool run_vbo40 = (strcmp(mode, "quad-vbo40") == 0);
   const bool run_texpds = (strcmp(mode, "quad-texpds") == 0);
   const bool run_smp = (strcmp(mode, "quad-smp") == 0);
   const bool run_variant = (run_vbo40 || run_texpds || run_smp);
   const bool run_pbe = strcmp(mode, "pvr05-pbe") == 0;
   const bool run_iadd = strcmp(mode, "pvr02-iadd") == 0;
   const bool run_xfb = strcmp(mode, "xfb") == 0;
   const bool run_load = strcmp(mode, "load-texel-etc2") == 0;
   const bool run_msaa4x = strcmp(mode, "msaa4x") == 0;
   if (!run_clear && !run_tri && !run_vbo && !run_quad && !run_variant &&
       !run_pbe && !run_iadd && !run_xfb && !run_load && !run_msaa4x) {
      fprintf(stderr,
              "FAIL: invalid --mode '%s' "
              "(expected clear|triangle|both|vbo-color|quad|quad-vbo40|quad-texpds|quad-smp|pvr05-pbe|pvr02-iadd|xfb|load-texel-etc2|msaa4x)\n",
              mode);
      return 1;
   }
   if (run_vbo || run_quad || run_variant) {
      if (!width_set)
         width = 64U;
      if (!height_set)
         height = 64U;
   }
   if (width < 32U || height < 32U) {
      fprintf(stderr, "FAIL: --width and --height must be >= 32 (got %ux%u)\n",
              width,
              height);
      return 1;
   }

   if (dump_cs)
      setenv("PVR_DEBUG", "cs", 1);

   void *vk_lib = NULL;
   PFN_vkGetInstanceProcAddr p_gipa = NULL;

   if (icd_path) {
      vk_lib = dlopen(icd_path, RTLD_NOW | RTLD_LOCAL);
      if (!vk_lib) {
         fprintf(stderr, "FAIL: dlopen(%s): %s\n", icd_path, dlerror());
         return 1;
      }
      p_gipa = (PFN_vkGetInstanceProcAddr)dlsym(vk_lib,
                                                "vk_icdGetInstanceProcAddr");
      printf("Loaded direct ICD: %s\n", icd_path);
   } else {
      vk_lib = dlopen("libvulkan.so.1", RTLD_LAZY);
      if (vk_lib) {
         p_gipa = (PFN_vkGetInstanceProcAddr)dlsym(vk_lib,
                                                   "vkGetInstanceProcAddr");
         printf("Loaded Vulkan loader: libvulkan.so.1\n");
      } else {
         vk_lib = dlopen("./libvulkan_powervr_mesa.so", RTLD_NOW | RTLD_LOCAL);
         if (!vk_lib) {
            fprintf(stderr,
                    "FAIL: neither libvulkan.so.1 nor ./libvulkan_powervr_mesa.so found (%s)\n",
                    dlerror());
            return 1;
         }
         p_gipa = (PFN_vkGetInstanceProcAddr)dlsym(vk_lib,
                                                   "vk_icdGetInstanceProcAddr");
         printf("Loaded fallback direct ICD: ./libvulkan_powervr_mesa.so\n");
      }
   }

   if (!p_gipa) {
      fprintf(stderr, "FAIL: missing vkGetInstanceProcAddr\n");
      return 1;
   }

   PFN_vkCreateInstance p_vkCreateInstance =
      (PFN_vkCreateInstance)p_gipa(VK_NULL_HANDLE, "vkCreateInstance");
   if (!p_vkCreateInstance) {
      fprintf(stderr, "FAIL: missing vkCreateInstance\n");
      return 1;
   }

   const VkApplicationInfo app_info = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "vk_volcanic_3d_smoke",
      .apiVersion = VK_API_VERSION_1_2,
   };
   const VkInstanceCreateInfo inst_ci = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app_info,
   };

   VkInstance instance = VK_NULL_HANDLE;
   CHECK_VK(p_vkCreateInstance(&inst_ci, NULL, &instance));
   printf("vkCreateInstance: VK_SUCCESS (mode=%s, %ux%u)\n", mode, width, height);

   LOAD_INST(vkDestroyInstance);
   LOAD_INST(vkEnumeratePhysicalDevices);
   LOAD_INST(vkGetPhysicalDeviceProperties2);
   LOAD_INST(vkGetPhysicalDeviceMemoryProperties);
   LOAD_INST(vkCreateDevice);
   LOAD_INST(vkGetDeviceProcAddr);

   uint32_t pd_count = 0U;
   CHECK_VK(p_vkEnumeratePhysicalDevices(instance, &pd_count, NULL));
   if (pd_count == 0U) {
      fprintf(stderr, "FAIL: no Vulkan physical devices found\n");
      return 1;
   }

   VkPhysicalDevice pdevs[8] = { 0 };
   if (pd_count > 8U)
      pd_count = 8U;
   CHECK_VK(p_vkEnumeratePhysicalDevices(instance, &pd_count, pdevs));

   VkPhysicalDevice pdev = VK_NULL_HANDLE;
   for (uint32_t i = 0; i < pd_count; i++) {
      VkPhysicalDeviceProperties2 props2 = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
      };
      p_vkGetPhysicalDeviceProperties2(pdevs[i], &props2);
      printf("Device[%u]: %s (vendor=0x%04x, maxFB=%ux%u)\n",
             i,
             props2.properties.deviceName,
             props2.properties.vendorID,
             props2.properties.limits.maxFramebufferWidth,
             props2.properties.limits.maxFramebufferHeight);

      if (run_load && !strstr(props2.properties.deviceName, "DXT-48-1536"))
         continue;
      if (props2.properties.vendorID == 0x1010U ||
          strstr(props2.properties.deviceName, "PowerVR") != NULL) {
         pdev = pdevs[i];
         break;
      }
   }
   if (pdev == VK_NULL_HANDLE) {
      fprintf(stderr, "FAIL: no PowerVR Volcanic physical device enumerated\n");
      return 1;
   }

   VkPhysicalDeviceMemoryProperties mem_props = { 0 };
   p_vkGetPhysicalDeviceMemoryProperties(pdev, &mem_props);

   const char *dev_exts[] = {
      VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME,
      run_load ? VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME : VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME,
   };
   VkPhysicalDeviceTransformFeedbackFeaturesEXT xfb_feature = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT,
      .transformFeedback = VK_TRUE,
      .geometryStreams = VK_TRUE,
   };
   VkPhysicalDeviceSynchronization2Features sync2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES,
      .synchronization2 = VK_TRUE,
   };
   VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pep_feat = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR,
      .pNext = run_xfb ? (void *)&xfb_feature : run_load ? (void *)&sync2 : NULL,
      .pipelineExecutableInfo = VK_TRUE,
   };
   const float queue_prio = 1.0f;
   const VkDeviceQueueCreateInfo queue_ci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = 0,
      .queueCount = 1,
      .pQueuePriorities = &queue_prio,
   };
   const VkDeviceCreateInfo dev_ci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &pep_feat,
      .pEnabledFeatures = &(VkPhysicalDeviceFeatures){
         .sampleRateShading = run_msaa4x,
      },
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue_ci,
      .enabledExtensionCount = run_xfb || run_load ? 2 : 1,
      .ppEnabledExtensionNames = dev_exts,
   };

   VkDevice device = VK_NULL_HANDLE;
   CHECK_VK(p_vkCreateDevice(pdev, &dev_ci, NULL, &device));
   printf("vkCreateDevice: VK_SUCCESS\n");

   LOAD_DEV(vkDestroyDevice);
   LOAD_DEV(vkGetDeviceQueue);
   LOAD_DEV(vkCreateImage);
   LOAD_DEV(vkDestroyImage);
   LOAD_DEV(vkGetImageMemoryRequirements);
   LOAD_DEV(vkGetImageSubresourceLayout);
   LOAD_DEV(vkBindImageMemory);
   LOAD_DEV(vkCreateImageView);
   LOAD_DEV(vkDestroyImageView);
   LOAD_DEV(vkAllocateMemory);
   LOAD_DEV(vkFreeMemory);
   LOAD_DEV(vkMapMemory);
   LOAD_DEV(vkUnmapMemory);
   LOAD_DEV(vkCreateSampler);
   LOAD_DEV(vkDestroySampler);
   LOAD_DEV(vkCreateDescriptorSetLayout);
   LOAD_DEV(vkDestroyDescriptorSetLayout);
   LOAD_DEV(vkCreateDescriptorPool);
   LOAD_DEV(vkDestroyDescriptorPool);
   LOAD_DEV(vkAllocateDescriptorSets);
   LOAD_DEV(vkUpdateDescriptorSets);
   LOAD_DEV(vkCmdBindDescriptorSets);
   LOAD_DEV(vkCreateRenderPass);
   LOAD_DEV(vkDestroyRenderPass);
   LOAD_DEV(vkCreateFramebuffer);
   LOAD_DEV(vkDestroyFramebuffer);
   LOAD_DEV(vkCreatePipelineLayout);
   LOAD_DEV(vkDestroyPipelineLayout);
   LOAD_DEV(vkCreateShaderModule);
   LOAD_DEV(vkDestroyShaderModule);
   LOAD_DEV(vkCreateGraphicsPipelines);
   LOAD_DEV(vkDestroyPipeline);
   LOAD_DEV(vkCreateCommandPool);
   LOAD_DEV(vkDestroyCommandPool);
   LOAD_DEV(vkAllocateCommandBuffers);
   LOAD_DEV(vkResetCommandBuffer);
   LOAD_DEV(vkBeginCommandBuffer);
   LOAD_DEV(vkEndCommandBuffer);
   LOAD_DEV(vkCmdBeginRenderPass);
   LOAD_DEV(vkCmdEndRenderPass);
   LOAD_DEV(vkCmdBindPipeline);
   LOAD_DEV(vkCmdDraw);
   LOAD_DEV(vkCreateBuffer);
   LOAD_DEV(vkDestroyBuffer);
   LOAD_DEV(vkGetBufferMemoryRequirements);
   LOAD_DEV(vkBindBufferMemory);
   LOAD_DEV(vkCreateFence);
   LOAD_DEV(vkDestroyFence);
   LOAD_DEV(vkResetFences);
   LOAD_DEV(vkQueueSubmit);
   LOAD_DEV(vkWaitForFences);
   LOAD_DEV(vkQueueWaitIdle);

   PFN_vkGetPipelineExecutablePropertiesKHR p_vkGetPipelineExecutablePropertiesKHR =
      (PFN_vkGetPipelineExecutablePropertiesKHR)p_vkGetDeviceProcAddr(
         device, "vkGetPipelineExecutablePropertiesKHR");
   PFN_vkGetPipelineExecutableStatisticsKHR p_vkGetPipelineExecutableStatisticsKHR =
      (PFN_vkGetPipelineExecutableStatisticsKHR)p_vkGetDeviceProcAddr(
         device, "vkGetPipelineExecutableStatisticsKHR");
   PFN_vkGetPipelineExecutableInternalRepresentationsKHR
      p_vkGetPipelineExecutableInternalRepresentationsKHR =
         (PFN_vkGetPipelineExecutableInternalRepresentationsKHR)
            p_vkGetDeviceProcAddr(
               device, "vkGetPipelineExecutableInternalRepresentationsKHR");

   VkQueue queue = VK_NULL_HANDLE;
   p_vkGetDeviceQueue(device, 0, 0, &queue);

   const VkCommandPoolCreateInfo cpool_ci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      .queueFamilyIndex = 0,
   };
   VkCommandPool cpool = VK_NULL_HANDLE;
   CHECK_VK(p_vkCreateCommandPool(device, &cpool_ci, NULL, &cpool));

   const VkCommandBufferAllocateInfo cb_alloc = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = cpool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cmd = VK_NULL_HANDLE;
   CHECK_VK(p_vkAllocateCommandBuffers(device, &cb_alloc, &cmd));

   size_t total_usc_bytes = 0;
   if (run_iadd || run_pbe || run_xfb || run_load || run_msaa4x) {
      size_t *binary_bytes = require_binary ? &total_usc_bytes : NULL;
      int status = 0;
      if (run_iadd) {
         status = probe_iadd(p_vkGetDeviceProcAddr, device, queue, cmd, &mem_props,
                             verify_pixels, binary_bytes);
      } else if (run_msaa4x) {
         status = probe_msaa4x(p_vkGetDeviceProcAddr, device, queue, cmd, &mem_props,
                               verify_pixels, binary_bytes);
      } else if (run_xfb) {
         status = probe_render(p_vkGetDeviceProcAddr, device, queue, cmd, &mem_props,
                               PROBE_XFB, verify_pixels, binary_bytes);
      } else if (run_load) {
         for (enum render_probe test = PROBE_LOAD_RGBA32F; test <= PROBE_LARGE_TEXEL && !status; ++test) {
            CHECK_VK(p_vkResetCommandBuffer(cmd, 0));
            status = probe_render(p_vkGetDeviceProcAddr, device, queue, cmd, &mem_props,
                                  test, verify_pixels, binary_bytes);
         }
         LOAD_INST(vkGetPhysicalDeviceFormatProperties);
         VkFormatProperties format_props;
         p_vkGetPhysicalDeviceFormatProperties(pdev, VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK, &format_props);
         if (!status && (format_props.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT)) {
            CHECK_VK(p_vkResetCommandBuffer(cmd, 0));
            status = probe_etc2(p_vkGetDeviceProcAddr, device, queue, cmd, &mem_props);
         } else if (!status) {
            printf("ETC2 optimal BLIT_SRC disabled\n");
         }
      } else {
         for (enum render_probe test = PROBE_R8_SUBRESOURCE;
              test <= PROBE_TILE_COORDS && !status; ++test) {
            CHECK_VK(p_vkResetCommandBuffer(cmd, 0));
            status = probe_render(p_vkGetDeviceProcAddr, device, queue, cmd, &mem_props,
                                  test, verify_pixels, binary_bytes);
         }
      }
      p_vkDestroyCommandPool(device, cpool, NULL);
      p_vkDestroyDevice(device, NULL);
      p_vkDestroyInstance(instance, NULL);
      dlclose(vk_lib);
      if (!status)
         printf("PASS: %s (total_usc_bytes=%zu, verify_pixels=%u)\n",
                mode, total_usc_bytes, (unsigned)verify_pixels);
      return status;
   }

   /* 1. Offscreen linear host-visible R8G8B8A8_UNORM color target (zero TDM). */
   const VkImageCreateInfo img_ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = { width, height, 1U },
      .mipLevels = 1U,
      .arrayLayers = 1U,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_LINEAR,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   };
   VkImage image = VK_NULL_HANDLE;
   CHECK_VK(p_vkCreateImage(device, &img_ci, NULL, &image));

   VkMemoryRequirements img_req = { 0 };
   p_vkGetImageMemoryRequirements(device, image, &img_req);

   uint32_t mem_type_idx = UINT32_MAX;
   for (uint32_t i = 0; i < mem_props.memoryTypeCount; i++) {
      const VkMemoryPropertyFlags flags = mem_props.memoryTypes[i].propertyFlags;
      if ((img_req.memoryTypeBits & (1U << i)) &&
          (flags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
             (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
              VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
         mem_type_idx = i;
         break;
      }
   }
   if (mem_type_idx == UINT32_MAX) {
      fprintf(stderr,
              "FAIL: no HOST_VISIBLE|HOST_COHERENT memory type (bits=0x%x)\n",
              img_req.memoryTypeBits);
      return 1;
   }

   const VkMemoryAllocateInfo img_alloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = img_req.size,
      .memoryTypeIndex = mem_type_idx,
   };
   VkDeviceMemory img_mem = VK_NULL_HANDLE;
   CHECK_VK(p_vkAllocateMemory(device, &img_alloc, NULL, &img_mem));
   CHECK_VK(p_vkBindImageMemory(device, image, img_mem, 0));

   const VkImageSubresource subres = {
      .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
      .mipLevel = 0U,
      .arrayLayer = 0U,
   };
   VkSubresourceLayout layout = { 0 };
   p_vkGetImageSubresourceLayout(device, image, &subres, &layout);
   printf("Linear R8G8B8A8_UNORM target: %ux%u size=%" PRIu64 " offset=%" PRIu64
          " rowPitch=%" PRIu64 " memType=%u\n",
          width,
          height,
          (uint64_t)img_req.size,
          (uint64_t)layout.offset,
          (uint64_t)layout.rowPitch,
          mem_type_idx);

   if (layout.rowPitch < (VkDeviceSize)width * 4U ||
       layout.offset + layout.rowPitch * height > img_req.size) {
      fprintf(stderr,
              "FAIL: invalid linear subresource layout (offset=%" PRIu64
              " rowPitch=%" PRIu64 " alloc=%" PRIu64 ")\n",
              (uint64_t)layout.offset,
              (uint64_t)layout.rowPitch,
              (uint64_t)img_req.size);
      return 1;
   }

   const VkImageViewCreateInfo iv_ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .subresourceRange = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .baseMipLevel = 0U,
         .levelCount = 1U,
         .baseArrayLayer = 0U,
         .layerCount = 1U,
      },
   };
   VkImageView iview = VK_NULL_HANDLE;
   CHECK_VK(p_vkCreateImageView(device, &iv_ci, NULL, &iview));

   /* 2. RenderPass (LOAD_OP_CLEAR -> STORE_OP_STORE) + Framebuffer. */
   const VkAttachmentDescription att_desc = {
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
      .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .finalLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   const VkAttachmentReference color_ref = {
      .attachment = 0U,
      .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
   };
   const VkSubpassDescription subpass_desc = {
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .colorAttachmentCount = 1U,
      .pColorAttachments = &color_ref,
   };
   const VkRenderPassCreateInfo rp_ci = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .attachmentCount = 1U,
      .pAttachments = &att_desc,
      .subpassCount = 1U,
      .pSubpasses = &subpass_desc,
   };
   VkRenderPass rpass = VK_NULL_HANDLE;
   CHECK_VK(p_vkCreateRenderPass(device, &rp_ci, NULL, &rpass));

   const VkFramebufferCreateInfo fb_ci = {
      .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
      .renderPass = rpass,
      .attachmentCount = 1U,
      .pAttachments = &iview,
      .width = width,
      .height = height,
      .layers = 1U,
   };
   VkFramebuffer fb = VK_NULL_HANDLE;
   CHECK_VK(p_vkCreateFramebuffer(device, &fb_ci, NULL, &fb));

   const VkFenceCreateInfo fence_ci = {
      .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
   };
   VkFence fence = VK_NULL_HANDLE;
   CHECK_VK(p_vkCreateFence(device, &fence_ci, NULL, &fence));

   /* Non-symmetric clear color: RGBA8 [0x00, 0x40, 0xff, 0xff]. */
   const VkClearValue clear_val = {
      .color = { .float32 = { 0.0f, 0.25f, 1.0f, 1.0f } },
   };

   /* 3. Stage G4-A1: 0-draw CLEAR pass. */
   if (run_clear) {
      printf("\n--- Pass: clear (0 draws, clear=[0.0, 0.25, 1.0, 1.0]) ---\n");

      void *mapped = NULL;
      CHECK_VK(p_vkMapMemory(device, img_mem, 0, img_req.size, 0, &mapped));
      fill_canary((uint8_t *)mapped + layout.offset, width, height, layout.rowPitch);
      p_vkUnmapMemory(device, img_mem);

      CHECK_VK(p_vkResetCommandBuffer(cmd, 0));
      const VkCommandBufferBeginInfo begin_info = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
         .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
      };
      CHECK_VK(p_vkBeginCommandBuffer(cmd, &begin_info));
      const VkRenderPassBeginInfo rp_begin = {
         .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
         .renderPass = rpass,
         .framebuffer = fb,
         .renderArea = { { 0, 0 }, { width, height } },
         .clearValueCount = 1U,
         .pClearValues = &clear_val,
      };
      p_vkCmdBeginRenderPass(cmd, &rp_begin, VK_SUBPASS_CONTENTS_INLINE);
      p_vkCmdEndRenderPass(cmd);
      CHECK_VK(p_vkEndCommandBuffer(cmd));

      CHECK_VK(p_vkResetFences(device, 1, &fence));
      const VkSubmitInfo submit_info = {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 1U,
         .pCommandBuffers = &cmd,
      };
      CHECK_VK(p_vkQueueSubmit(queue, 1, &submit_info, fence));
      CHECK_VK(p_vkWaitForFences(device, 1, &fence, VK_TRUE, 10000000000ULL));

      CHECK_VK(p_vkMapMemory(device, img_mem, 0, img_req.size, 0, &mapped));
      const uint8_t *base = (const uint8_t *)mapped + layout.offset;

      uint64_t clear_ok = 0U, canary_rem = 0U, mismatch = 0U;
      for (uint32_t y = 0; y < height; y++) {
         const uint8_t *row = base + (VkDeviceSize)y * layout.rowPitch;
         for (uint32_t x = 0; x < width; x++) {
            const uint8_t *px = row + x * 4U;
            if (pixel_is_clear(px))
               clear_ok++;
            else if (pixel_is_canary(px))
               canary_rem++;
            else
               mismatch++;
         }
      }

      char sha_hex[65];
      compute_rgba_sha256(base, width, height, layout.rowPitch, sha_hex);
      printf("clear readback: clear_ok=%" PRIu64 "/%u canary=%" PRIu64
             " mismatch=%" PRIu64 " first_px=[%02x,%02x,%02x,%02x] sha256=%s\n",
             clear_ok,
             width * height,
             canary_rem,
             mismatch,
             base[0],
             base[1],
             base[2],
             base[3],
             sha_hex);

      if (ppm_path && !run_tri) {
         if (write_ppm_p6(ppm_path, base, width, height, layout.rowPitch) != 0) {
            p_vkUnmapMemory(device, img_mem);
            return 1;
         }
      }
      p_vkUnmapMemory(device, img_mem);

      if (verify_pixels &&
          (clear_ok != (uint64_t)width * height || canary_rem != 0U)) {
         fprintf(stderr,
                 "FAIL: clear pixel verification failed (clear_ok=%" PRIu64
                 "/%u canary=%" PRIu64 " mismatch=%" PRIu64 ")\n",
                 clear_ok,
                 width * height,
                 canary_rem,
                 mismatch);
         return 1;
      }
   }

   /* 4. Stage G4-A2: Solid-color CCW upright red triangle pass. */
   if (run_tri) {
      printf("\n--- Pass: triangle (CCW red triangle on clear background) ---\n");

      const VkPipelineLayoutCreateInfo pl_ci = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      };
      VkPipelineLayout playout = VK_NULL_HANDLE;
      CHECK_VK(p_vkCreatePipelineLayout(device, &pl_ci, NULL, &playout));

      VkShaderModule vs_mod = VK_NULL_HANDLE;
      const VkShaderModuleCreateInfo vs_sm_ci = {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = sizeof(volcanic_vert_tri_spv),
         .pCode = volcanic_vert_tri_spv,
      };
      CHECK_VK(p_vkCreateShaderModule(device, &vs_sm_ci, NULL, &vs_mod));

      VkShaderModule fs_mod = VK_NULL_HANDLE;
      const VkShaderModuleCreateInfo fs_sm_ci = {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = sizeof(volcanic_frag_red_spv),
         .pCode = volcanic_frag_red_spv,
      };
      CHECK_VK(p_vkCreateShaderModule(device, &fs_sm_ci, NULL, &fs_mod));

      const VkPipelineShaderStageCreateInfo stages[2] = {
         {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_VERTEX_BIT,
            .module = vs_mod,
            .pName = "main",
         },
         {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
            .module = fs_mod,
            .pName = "main",
         },
      };
      const VkPipelineVertexInputStateCreateInfo vi_state = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
      };
      const VkPipelineInputAssemblyStateCreateInfo ia_state = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
         .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
      };
      const VkViewport vp = {
         .x = 0.0f,
         .y = 0.0f,
         .width = (float)width,
         .height = (float)height,
         .minDepth = 0.0f,
         .maxDepth = 1.0f,
      };
      const VkRect2D sc = {
         .offset = { 0, 0 },
         .extent = { width, height },
      };
      const VkPipelineViewportStateCreateInfo vp_state = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
         .viewportCount = 1U,
         .pViewports = &vp,
         .scissorCount = 1U,
         .pScissors = &sc,
      };
      const VkPipelineRasterizationStateCreateInfo rs_state = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
         .polygonMode = VK_POLYGON_MODE_FILL,
         .cullMode = VK_CULL_MODE_NONE,
         .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
         .lineWidth = 1.0f,
      };
      const VkPipelineMultisampleStateCreateInfo ms_state = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
         .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
      };
      const VkPipelineColorBlendAttachmentState cb_att = {
         .blendEnable = VK_FALSE,
         .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                           VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
      };
      const VkPipelineColorBlendStateCreateInfo cb_state = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
         .attachmentCount = 1U,
         .pAttachments = &cb_att,
      };
      const VkGraphicsPipelineCreateInfo gp_ci = {
         .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
         .flags = VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR |
                  VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR,
         .stageCount = 2U,
         .pStages = stages,
         .pVertexInputState = &vi_state,
         .pInputAssemblyState = &ia_state,
         .pViewportState = &vp_state,
         .pRasterizationState = &rs_state,
         .pMultisampleState = &ms_state,
         .pColorBlendState = &cb_state,
         .layout = playout,
         .renderPass = rpass,
         .subpass = 0U,
      };
      VkPipeline gfx_pipe = VK_NULL_HANDLE;
      CHECK_VK(p_vkCreateGraphicsPipelines(
         device, VK_NULL_HANDLE, 1, &gp_ci, NULL, &gfx_pipe));
      printf("vkCreateGraphicsPipelines: VK_SUCCESS\n");

      uint32_t encoded_stages = 0U;
      if (p_vkGetPipelineExecutablePropertiesKHR &&
          p_vkGetPipelineExecutableStatisticsKHR &&
          p_vkGetPipelineExecutableInternalRepresentationsKHR) {
         const VkPipelineInfoKHR pinfo = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR,
            .pipeline = gfx_pipe,
         };
         uint32_t exe_count = 0U;
         CHECK_VK(p_vkGetPipelineExecutablePropertiesKHR(
            device, &pinfo, &exe_count, NULL));
         VkPipelineExecutablePropertiesKHR exe_props[4] = { 0 };
         if (exe_count > 4U)
            exe_count = 4U;
         for (uint32_t e = 0; e < exe_count; e++) {
            exe_props[e].sType =
               VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR;
         }
         if (exe_count > 0U) {
            CHECK_VK(p_vkGetPipelineExecutablePropertiesKHR(
               device, &pinfo, &exe_count, exe_props));
         }

         for (uint32_t e = 0; e < exe_count; e++) {
            printf("Executable[%u]: name=%s stages=0x%x subgroupSize=%u\n",
                   e,
                   exe_props[e].name,
                   exe_props[e].stages,
                   exe_props[e].subgroupSize);
            const VkPipelineExecutableInfoKHR einfo = {
               .sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR,
               .pipeline = gfx_pipe,
               .executableIndex = e,
            };
            uint32_t ir_count = 0U;
            CHECK_VK(p_vkGetPipelineExecutableInternalRepresentationsKHR(
               device, &einfo, &ir_count, NULL));
            VkPipelineExecutableInternalRepresentationKHR irs[8] = { 0 };
            if (ir_count > 8U)
               ir_count = 8U;
            for (uint32_t r = 0; r < ir_count; r++) {
               irs[r].sType =
                  VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR;
            }
            if (ir_count > 0U) {
               CHECK_VK(p_vkGetPipelineExecutableInternalRepresentationsKHR(
                  device, &einfo, &ir_count, irs));
            }
            for (uint32_t r = 0; r < ir_count; r++) {
               printf("  IR[%u]: %s (isText=%u, size=%zu)\n",
                      r,
                      irs[r].name,
                      (unsigned)irs[r].isText,
                      irs[r].dataSize);
               if (!irs[r].isText && irs[r].dataSize > 0U) {
                  total_usc_bytes += irs[r].dataSize;
                  encoded_stages++;
               }
            }
            if ((require_binary || dump_cs) && ir_count > 0U) {
               uint8_t bin_buf[4096];
               for (uint32_t r = 0; r < ir_count; r++) {
                  if (!irs[r].isText && irs[r].dataSize > 0U &&
                      irs[r].dataSize <= sizeof(bin_buf)) {
                     irs[r].pData = bin_buf;
                  } else {
                     irs[r].pData = NULL;
                  }
               }
               p_vkGetPipelineExecutableInternalRepresentationsKHR(
                  device, &einfo, &ir_count, irs);
               for (uint32_t r = 0; r < ir_count; r++) {
                  if (!irs[r].isText && irs[r].pData &&
                      (irs[r].dataSize % 4U) == 0U) {
                     const uint32_t *dw = (const uint32_t *)irs[r].pData;
                     const size_t ndw = irs[r].dataSize / 4U;
                     printf("  USC hex (%s, %zu dw):", exe_props[e].name, ndw);
                     for (size_t d = 0; d < ndw; d++)
                        printf(" %08x", dw[d]);
                     printf("\n");
                  }
               }
            }
         }
      }

      if (require_binary && (encoded_stages < 2U || total_usc_bytes == 0U)) {
         fprintf(stderr,
                 "FAIL: --require-binary requested but graphics USC binaries "
                 "missing (encoded_stages=%u, total_usc_bytes=%zu)\n",
                 encoded_stages,
                 total_usc_bytes);
         return 1;
      }

      void *mapped = NULL;
      CHECK_VK(p_vkMapMemory(device, img_mem, 0, img_req.size, 0, &mapped));
      fill_canary((uint8_t *)mapped + layout.offset, width, height, layout.rowPitch);
      p_vkUnmapMemory(device, img_mem);

      CHECK_VK(p_vkResetCommandBuffer(cmd, 0));
      const VkCommandBufferBeginInfo begin_info = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
         .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
      };
      CHECK_VK(p_vkBeginCommandBuffer(cmd, &begin_info));
      const VkRenderPassBeginInfo rp_begin = {
         .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
         .renderPass = rpass,
         .framebuffer = fb,
         .renderArea = { { 0, 0 }, { width, height } },
         .clearValueCount = 1U,
         .pClearValues = &clear_val,
      };
      p_vkCmdBeginRenderPass(cmd, &rp_begin, VK_SUBPASS_CONTENTS_INLINE);
      p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gfx_pipe);
      p_vkCmdDraw(cmd, 3U, 1U, 0U, 0U);
      p_vkCmdEndRenderPass(cmd);
      CHECK_VK(p_vkEndCommandBuffer(cmd));

      CHECK_VK(p_vkResetFences(device, 1, &fence));
      const VkSubmitInfo submit_info = {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 1U,
         .pCommandBuffers = &cmd,
      };
      CHECK_VK(p_vkQueueSubmit(queue, 1, &submit_info, fence));
      CHECK_VK(p_vkWaitForFences(device, 1, &fence, VK_TRUE, 10000000000ULL));

      CHECK_VK(p_vkMapMemory(device, img_mem, 0, img_req.size, 0, &mapped));
      const uint8_t *base = (const uint8_t *)mapped + layout.offset;

      uint64_t clear_ok = 0U, tri_ok = 0U, canary_rem = 0U, other_px = 0U;
      uint32_t min_rx = width, max_rx = 0U, min_ry = height, max_ry = 0U;
      uint32_t upper_red = 0U, lower_red = 0U;
      for (uint32_t y = 0; y < height; y++) {
         const uint8_t *row = base + (VkDeviceSize)y * layout.rowPitch;
         for (uint32_t x = 0; x < width; x++) {
            const uint8_t *px = row + x * 4U;
            if (pixel_is_red(px)) {
               tri_ok++;
               if (x < min_rx)
                  min_rx = x;
               if (x > max_rx)
                  max_rx = x;
               if (y < min_ry)
                  min_ry = y;
               if (y > max_ry)
                  max_ry = y;
               if (y < height / 2U)
                  upper_red++;
               else
                  lower_red++;
            } else if (pixel_is_clear(px)) {
               clear_ok++;
            } else if (pixel_is_canary(px)) {
               canary_rem++;
            } else {
               other_px++;
            }
         }
      }

      char sha_hex[65];
      compute_rgba_sha256(base, width, height, layout.rowPitch, sha_hex);
      printf("triangle readback: clear_ok=%" PRIu64 " tri_ok=%" PRIu64
             " canary=%" PRIu64 " other=%" PRIu64 " red_bbox=[%u..%u,%u..%u]"
             " upper_red=%u lower_red=%u sha256=%s\n",
             clear_ok,
             tri_ok,
             canary_rem,
             other_px,
             tri_ok ? min_rx : 0U,
             tri_ok ? max_rx : 0U,
             tri_ok ? min_ry : 0U,
             tri_ok ? max_ry : 0U,
             upper_red,
             lower_red,
             sha_hex);

      if (ppm_path) {
         if (write_ppm_p6(ppm_path, base, width, height, layout.rowPitch) != 0) {
            p_vkUnmapMemory(device, img_mem);
            return 1;
         }
      }

      bool pixel_pass = true;
      if (verify_pixels) {
         if (canary_rem != 0U) {
            fprintf(stderr, "FAIL: %" PRIu64 " canary pixels untouched\n", canary_rem);
            pixel_pass = false;
         }

         /* Check 4 corner 8x8 background boxes (must be 100% clear color). */
         const uint32_t box = 8U;
         const uint32_t cx[4] = { 0U, width - box, 0U, width - box };
         const uint32_t cy[4] = { 0U, 0U, height - box, height - box };
         for (int c = 0; c < 4; c++) {
            for (uint32_t y = cy[c]; y < cy[c] + box; y++) {
               const uint8_t *row = base + (VkDeviceSize)y * layout.rowPitch;
               for (uint32_t x = cx[c]; x < cx[c] + box; x++) {
                  if (!pixel_is_clear(row + x * 4U)) {
                     fprintf(stderr,
                             "FAIL: corner[%d] (%u,%u) expected clear, got [%02x,%02x,%02x,%02x]\n",
                             c,
                             x,
                             y,
                             row[x * 4 + 0],
                             row[x * 4 + 1],
                             row[x * 4 + 2],
                             row[x * 4 + 3]);
                     pixel_pass = false;
                     goto verify_done;
                  }
               }
            }
         }

         /* Check interior box centered around (W/2, H/2) (must be 100% red). */
         const uint32_t half_w = width / 16U;
         const uint32_t half_h = height / 16U;
         const uint32_t ix0 = width / 2U - half_w;
         const uint32_t ix1 = width / 2U + half_w;
         const uint32_t iy0 = height / 2U - half_h;
         const uint32_t iy1 = height / 2U + half_h;
         for (uint32_t y = iy0; y < iy1; y++) {
            const uint8_t *row = base + (VkDeviceSize)y * layout.rowPitch;
            for (uint32_t x = ix0; x < ix1; x++) {
               if (!pixel_is_red(row + x * 4U)) {
                  fprintf(stderr,
                          "FAIL: interior (%u,%u) expected red, got [%02x,%02x,%02x,%02x]\n",
                          x,
                          y,
                          row[x * 4 + 0],
                          row[x * 4 + 1],
                          row[x * 4 + 2],
                          row[x * 4 + 3]);
                  pixel_pass = false;
                  goto verify_done;
               }
            }
         }

         /* Upright CCW triangle has 3x more area in lower half than upper half. */
         if (lower_red <= upper_red) {
            fprintf(stderr,
                    "FAIL: upright orientation check failed (upper_red=%u lower_red=%u; Y-flip?)\n",
                    upper_red,
                    lower_red);
            pixel_pass = false;
         }
      }

   verify_done:
      p_vkUnmapMemory(device, img_mem);

      p_vkDestroyPipeline(device, gfx_pipe, NULL);
      p_vkDestroyShaderModule(device, fs_mod, NULL);
      p_vkDestroyShaderModule(device, vs_mod, NULL);
      p_vkDestroyPipelineLayout(device, playout, NULL);

      if (!pixel_pass)
         return 1;
   }

   if (run_vbo) {
      printf("\n--- Pass: vbo-color (VBO gradient quad, TRIANGLE_STRIP) ---\n");

      const VkPipelineLayoutCreateInfo vbo_pl_ci = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      };
      VkPipelineLayout vbo_playout = VK_NULL_HANDLE;
      CHECK_VK(p_vkCreatePipelineLayout(device, &vbo_pl_ci, NULL, &vbo_playout));

      VkShaderModule vbo_vs_mod = VK_NULL_HANDLE;
      const VkShaderModuleCreateInfo vbo_vs_sm_ci = {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = sizeof(volcanic_vert_vbo_spv),
         .pCode = volcanic_vert_vbo_spv,
      };
      CHECK_VK(p_vkCreateShaderModule(device, &vbo_vs_sm_ci, NULL, &vbo_vs_mod));

      VkShaderModule vbo_fs_mod = VK_NULL_HANDLE;
      const VkShaderModuleCreateInfo vbo_fs_sm_ci = {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = sizeof(volcanic_frag_varying_spv),
         .pCode = volcanic_frag_varying_spv,
      };
      CHECK_VK(p_vkCreateShaderModule(device, &vbo_fs_sm_ci, NULL, &vbo_fs_mod));

      const VkPipelineShaderStageCreateInfo vbo_stages[2] = {
         {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_VERTEX_BIT,
            .module = vbo_vs_mod,
            .pName = "main",
         },
         {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
            .module = vbo_fs_mod,
            .pName = "main",
         },
      };
      const VkVertexInputBindingDescription vbo_bind = {
         .binding = 0U,
         .stride = 32U,
         .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
      };
      const VkVertexInputAttributeDescription vbo_attrs[2] = {
         { .location = 0U, .binding = 0U, .format = VK_FORMAT_R32G32B32A32_SFLOAT, .offset = 0U },
         { .location = 1U, .binding = 0U, .format = VK_FORMAT_R32G32B32A32_SFLOAT, .offset = 16U },
      };
      const VkPipelineVertexInputStateCreateInfo vbo_vi_state = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
         .vertexBindingDescriptionCount = 1U,
         .pVertexBindingDescriptions = &vbo_bind,
         .vertexAttributeDescriptionCount = 2U,
         .pVertexAttributeDescriptions = vbo_attrs,
      };
      const VkPipelineInputAssemblyStateCreateInfo vbo_ia_state = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
         .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP,
      };
      const VkViewport vbo_vp = {
         .x = 0.0f,
         .y = 0.0f,
         .width = (float)width,
         .height = (float)height,
         .minDepth = 0.0f,
         .maxDepth = 1.0f,
      };
      const VkRect2D vbo_sc = {
         .offset = { 0, 0 },
         .extent = { width, height },
      };
      const VkPipelineViewportStateCreateInfo vbo_vp_state = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
         .viewportCount = 1U,
         .pViewports = &vbo_vp,
         .scissorCount = 1U,
         .pScissors = &vbo_sc,
      };
      const VkPipelineRasterizationStateCreateInfo vbo_rs_state = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
         .polygonMode = VK_POLYGON_MODE_FILL,
         .cullMode = VK_CULL_MODE_NONE,
         .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
         .lineWidth = 1.0f,
      };
      const VkPipelineMultisampleStateCreateInfo vbo_ms_state = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
         .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
      };
      const VkPipelineColorBlendAttachmentState vbo_cb_att = {
         .blendEnable = VK_FALSE,
         .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                           VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
      };
      const VkPipelineColorBlendStateCreateInfo vbo_cb_state = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
         .attachmentCount = 1U,
         .pAttachments = &vbo_cb_att,
      };
      const VkGraphicsPipelineCreateInfo vbo_gp_ci = {
         .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
         .flags = VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR |
                  VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR,
         .stageCount = 2U,
         .pStages = vbo_stages,
         .pVertexInputState = &vbo_vi_state,
         .pInputAssemblyState = &vbo_ia_state,
         .pViewportState = &vbo_vp_state,
         .pRasterizationState = &vbo_rs_state,
         .pMultisampleState = &vbo_ms_state,
         .pColorBlendState = &vbo_cb_state,
         .layout = vbo_playout,
         .renderPass = rpass,
         .subpass = 0U,
      };
      VkPipeline vbo_pipe = VK_NULL_HANDLE;
      CHECK_VK(p_vkCreateGraphicsPipelines(
         device, VK_NULL_HANDLE, 1, &vbo_gp_ci, NULL, &vbo_pipe));
      printf("vkCreateGraphicsPipelines (vbo-color): VK_SUCCESS\n");

      uint32_t vbo_encoded_stages = 0U;
      size_t vbo_usc_bytes = 0U;
      if (p_vkGetPipelineExecutablePropertiesKHR &&
          p_vkGetPipelineExecutableStatisticsKHR &&
          p_vkGetPipelineExecutableInternalRepresentationsKHR) {
         const VkPipelineInfoKHR vbo_pinfo = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR,
            .pipeline = vbo_pipe,
         };
         uint32_t vbo_exe_count = 0U;
         CHECK_VK(p_vkGetPipelineExecutablePropertiesKHR(
            device, &vbo_pinfo, &vbo_exe_count, NULL));
         VkPipelineExecutablePropertiesKHR vbo_exe_props[4] = { 0 };
         if (vbo_exe_count > 4U)
            vbo_exe_count = 4U;
         for (uint32_t e = 0; e < vbo_exe_count; e++)
            vbo_exe_props[e].sType =
               VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR;
         if (vbo_exe_count > 0U)
            CHECK_VK(p_vkGetPipelineExecutablePropertiesKHR(
               device, &vbo_pinfo, &vbo_exe_count, vbo_exe_props));
         for (uint32_t e = 0; e < vbo_exe_count; e++) {
            printf("Executable[%u]: name=%s stages=0x%x subgroupSize=%u\n",
                   e,
                   vbo_exe_props[e].name,
                   vbo_exe_props[e].stages,
                   vbo_exe_props[e].subgroupSize);
            const VkPipelineExecutableInfoKHR vbo_einfo = {
               .sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR,
               .pipeline = vbo_pipe,
               .executableIndex = e,
            };
            uint32_t vbo_ir_count = 0U;
            CHECK_VK(p_vkGetPipelineExecutableInternalRepresentationsKHR(
               device, &vbo_einfo, &vbo_ir_count, NULL));
            VkPipelineExecutableInternalRepresentationKHR vbo_irs[8] = { 0 };
            if (vbo_ir_count > 8U)
               vbo_ir_count = 8U;
            for (uint32_t r = 0; r < vbo_ir_count; r++)
               vbo_irs[r].sType =
                  VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR;
            if (vbo_ir_count > 0U)
               CHECK_VK(p_vkGetPipelineExecutableInternalRepresentationsKHR(
                  device, &vbo_einfo, &vbo_ir_count, vbo_irs));
            for (uint32_t r = 0; r < vbo_ir_count; r++) {
               printf("  IR[%u]: %s (isText=%u, size=%zu)\n",
                      r,
                      vbo_irs[r].name,
                      (unsigned)vbo_irs[r].isText,
                      vbo_irs[r].dataSize);
               if (!vbo_irs[r].isText && vbo_irs[r].dataSize > 0U) {
                  vbo_usc_bytes += vbo_irs[r].dataSize;
                  vbo_encoded_stages++;
               }
            }
            if ((require_binary || dump_cs) && vbo_ir_count > 0U) {
               uint8_t vbo_bin_buf[4096];
               for (uint32_t r = 0; r < vbo_ir_count; r++) {
                  if (!vbo_irs[r].isText && vbo_irs[r].dataSize > 0U &&
                      vbo_irs[r].dataSize <= sizeof(vbo_bin_buf))
                     vbo_irs[r].pData = vbo_bin_buf;
                  else
                     vbo_irs[r].pData = NULL;
               }
               p_vkGetPipelineExecutableInternalRepresentationsKHR(
                  device, &vbo_einfo, &vbo_ir_count, vbo_irs);
               for (uint32_t r = 0; r < vbo_ir_count; r++) {
                  if (!vbo_irs[r].isText && vbo_irs[r].pData &&
                      (vbo_irs[r].dataSize % 4U) == 0U) {
                     const uint32_t *vbo_dw = (const uint32_t *)vbo_irs[r].pData;
                     const size_t vbo_ndw = vbo_irs[r].dataSize / 4U;
                     printf("  USC hex (%s, %zu dw):", vbo_exe_props[e].name, vbo_ndw);
                     for (size_t d = 0; d < vbo_ndw; d++)
                        printf(" %08x", vbo_dw[d]);
                     printf("\n");
                  }
               }
            }
         }
      }
      if (require_binary && (vbo_encoded_stages < 2U || vbo_usc_bytes == 0U)) {
         fprintf(stderr,
                 "FAIL: --require-binary requested but vbo-color USC binaries missing "
                 "(encoded_stages=%u, usc_bytes=%zu)\n",
                 vbo_encoded_stages,
                 vbo_usc_bytes);
         return 1;
      }
      const VkBufferCreateInfo vbo_buf_ci = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
         .size = 4U * 32U,
         .usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
         .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
      };
      VkBuffer vbo_buf = VK_NULL_HANDLE;
      CHECK_VK(p_vkCreateBuffer(device, &vbo_buf_ci, NULL, &vbo_buf));
      VkMemoryRequirements vbo_buf_req = { 0 };
      p_vkGetBufferMemoryRequirements(device, vbo_buf, &vbo_buf_req);
      uint32_t vbo_mem_type = UINT32_MAX;
      for (uint32_t i = 0; i < mem_props.memoryTypeCount; i++) {
         const VkMemoryPropertyFlags f = mem_props.memoryTypes[i].propertyFlags;
         if ((vbo_buf_req.memoryTypeBits & (1U << i)) &&
             (f & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                   VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
                (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
            vbo_mem_type = i;
            break;
         }
      }
      if (vbo_mem_type == UINT32_MAX) {
         fprintf(stderr, "FAIL: no HOST_VISIBLE|COHERENT for VBO\n");
         return 1;
      }
      const VkMemoryAllocateInfo vbo_alloc = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = vbo_buf_req.size,
         .memoryTypeIndex = vbo_mem_type,
      };
      VkDeviceMemory vbo_mem = VK_NULL_HANDLE;
      CHECK_VK(p_vkAllocateMemory(device, &vbo_alloc, NULL, &vbo_mem));
      CHECK_VK(p_vkBindBufferMemory(device, vbo_buf, vbo_mem, 0));

      static const float vbo_verts[4][8] = {
         /* v0 TL (-1,-1) Red */
         { -1.0f, -1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f },
         /* v1 BL (-1,+1) Blue */
         { -1.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f },
         /* v2 TR (+1,-1) Green */
         { 1.0f, -1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f },
         /* v3 BR (+1,+1) Yellow */
         { 1.0f, 1.0f, 0.0f, 1.0f, 1.0f, 1.0f, 0.0f, 1.0f },
      };
      void *vbo_mapped = NULL;
      CHECK_VK(p_vkMapMemory(device, vbo_mem, 0, vbo_buf_req.size, 0, &vbo_mapped));
      memcpy(vbo_mapped, vbo_verts, sizeof(vbo_verts));
      p_vkUnmapMemory(device, vbo_mem);

      void *vbo_img_mapped = NULL;
      CHECK_VK(p_vkMapMemory(device, img_mem, 0, img_req.size, 0, &vbo_img_mapped));
      fill_canary((uint8_t *)vbo_img_mapped + layout.offset, width, height, layout.rowPitch);
      p_vkUnmapMemory(device, img_mem);

      CHECK_VK(p_vkResetCommandBuffer(cmd, 0));
      const VkCommandBufferBeginInfo vbo_begin_info = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
         .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
      };
      CHECK_VK(p_vkBeginCommandBuffer(cmd, &vbo_begin_info));
      const VkRenderPassBeginInfo vbo_rp_begin = {
         .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
         .renderPass = rpass,
         .framebuffer = fb,
         .renderArea = { { 0, 0 }, { width, height } },
         .clearValueCount = 1U,
         .pClearValues = &clear_val,
      };
      p_vkCmdBeginRenderPass(cmd, &vbo_rp_begin, VK_SUBPASS_CONTENTS_INLINE);
      p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, vbo_pipe);
      {
         PFN_vkCmdBindVertexBuffers2 p_bind2 =
            (PFN_vkCmdBindVertexBuffers2)p_vkGetDeviceProcAddr(
               device, "vkCmdBindVertexBuffers2");
         PFN_vkCmdBindVertexBuffers2EXT p_bind2ext =
            (PFN_vkCmdBindVertexBuffers2EXT)p_vkGetDeviceProcAddr(
               device, "vkCmdBindVertexBuffers2EXT");
         if (p_bind2 || p_bind2ext) {
            const VkDeviceSize bind_offsets[1] = { 0U };
            const VkDeviceSize bind_sizes[1] = { VK_WHOLE_SIZE };
            const VkDeviceSize bind_strides[1] = { 32U };
            if (p_bind2)
               p_bind2(cmd, 0U, 1U, &vbo_buf, bind_offsets, bind_sizes, bind_strides);
            else
               p_bind2ext(cmd, 0U, 1U, &vbo_buf, bind_offsets, bind_sizes, bind_strides);
         } else {
            PFN_vkCmdBindVertexBuffers p_bind1 =
               (PFN_vkCmdBindVertexBuffers)p_vkGetDeviceProcAddr(
                  device, "vkCmdBindVertexBuffers");
            if (!p_bind1) {
               fprintf(stderr, "FAIL: missing vkCmdBindVertexBuffers[2]\n");
               return 1;
            }
            const VkDeviceSize bind_offsets1[1] = { 0U };
            p_bind1(cmd, 0U, 1U, &vbo_buf, bind_offsets1);
         }
      }
      p_vkCmdDraw(cmd, 4U, 1U, 0U, 0U);
      p_vkCmdEndRenderPass(cmd);
      CHECK_VK(p_vkEndCommandBuffer(cmd));

      CHECK_VK(p_vkResetFences(device, 1, &fence));
      const VkSubmitInfo vbo_submit_info = {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 1U,
         .pCommandBuffers = &cmd,
      };
      CHECK_VK(p_vkQueueSubmit(queue, 1, &vbo_submit_info, fence));
      CHECK_VK(p_vkWaitForFences(device, 1, &fence, VK_TRUE, 10000000000ULL));

      CHECK_VK(p_vkMapMemory(device, img_mem, 0, img_req.size, 0, &vbo_img_mapped));
      const uint8_t *vbo_base = (const uint8_t *)vbo_img_mapped + layout.offset;
      uint64_t vbo_canary = 0U;
      for (uint32_t y = 0; y < height; y++) {
         const uint8_t *row = vbo_base + (VkDeviceSize)y * layout.rowPitch;
         for (uint32_t x = 0; x < width; x++) {
            if (pixel_is_canary(row + x * 4U))
               vbo_canary++;
         }
      }
      const uint8_t *px_tl = vbo_base + 2U * layout.rowPitch + 2U * 4U;
      const uint8_t *px_tr = vbo_base + 2U * layout.rowPitch + (width - 3U) * 4U;
      const uint8_t *px_bl = vbo_base + (height - 3U) * layout.rowPitch + 2U * 4U;
      const uint8_t *px_br =
         vbo_base + (height - 3U) * layout.rowPitch + (width - 3U) * 4U;
      const uint8_t *px_center =
         vbo_base + (height / 2U) * layout.rowPitch + (width / 2U) * 4U;
      char vbo_sha[65];
      compute_rgba_sha256(vbo_base, width, height, layout.rowPitch, vbo_sha);
      printf("vbo-color readback: canary=%" PRIu64
             " TL=[%02x,%02x,%02x,%02x] TR=[%02x,%02x,%02x,%02x]"
             " BL=[%02x,%02x,%02x,%02x] BR=[%02x,%02x,%02x,%02x]"
             " center=[%02x,%02x,%02x,%02x] sha256=%s\n",
             vbo_canary,
             px_tl[0], px_tl[1], px_tl[2], px_tl[3],
             px_tr[0], px_tr[1], px_tr[2], px_tr[3],
             px_bl[0], px_bl[1], px_bl[2], px_bl[3],
             px_br[0], px_br[1], px_br[2], px_br[3],
             px_center[0], px_center[1], px_center[2], px_center[3],
             vbo_sha);
      if (ppm_path) {
         if (write_ppm_p6(ppm_path, vbo_base, width, height, layout.rowPitch) != 0) {
            p_vkUnmapMemory(device, img_mem);
            return 1;
         }
      }
      bool vbo_pixel_pass = true;
      if (verify_pixels) {
         if (vbo_canary != 0U) {
            fprintf(stderr, "FAIL: %" PRIu64 " canary pixels remain\n", vbo_canary);
            vbo_pixel_pass = false;
         }
         /* Exact barycentric check (<=4 LSBs) at TL/TR/BL/BR/center. */
         const struct {
            const uint8_t *px;
            uint32_t x, y;
            const char *name;
         } vbo_checks[5] = {
            { px_tl, 2U, 2U, "TL" },
            { px_tr, width - 3U, 2U, "TR" },
            { px_bl, 2U, height - 3U, "BL" },
            { px_br, width - 3U, height - 3U, "BR" },
            { px_center, width / 2U, height / 2U, "center" },
         };
         for (int c = 0; c < 5; c++) {
            if (!vbo_pixel_matches(vbo_checks[c].px, width, height,
                                   vbo_checks[c].x, vbo_checks[c].y, 4)) {
               uint8_t exp[4];
               vbo_color_expected(width, height, vbo_checks[c].x,
                                  vbo_checks[c].y, exp);
               fprintf(stderr,
                       "FAIL: vbo-color %s (%u,%u) barycentric expected "
                       "[%02x,%02x,%02x,%02x] got [%02x,%02x,%02x,%02x]\n",
                       vbo_checks[c].name, vbo_checks[c].x, vbo_checks[c].y,
                       exp[0], exp[1], exp[2], exp[3],
                       vbo_checks[c].px[0], vbo_checks[c].px[1],
                       vbo_checks[c].px[2], vbo_checks[c].px[3]);
               vbo_pixel_pass = false;
            }
         }
      }
      p_vkUnmapMemory(device, img_mem);
      p_vkDestroyPipeline(device, vbo_pipe, NULL);
      p_vkDestroyShaderModule(device, vbo_fs_mod, NULL);
      p_vkDestroyShaderModule(device, vbo_vs_mod, NULL);
      p_vkDestroyPipelineLayout(device, vbo_playout, NULL);
      p_vkDestroyBuffer(device, vbo_buf, NULL);
      p_vkFreeMemory(device, vbo_mem, NULL);
      total_usc_bytes += vbo_usc_bytes;
      if (!vbo_pixel_pass)
         return 1;
   }

   if (run_quad) {
      printf("\n--- Pass: quad (textured gradient quad, TRIANGLE_STRIP) ---\n");

      const VkDescriptorSetLayoutBinding quad_desc_bind = {
         .binding = 0U,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .descriptorCount = 1U,
         .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
      };
      const VkDescriptorSetLayoutCreateInfo quad_dsl_ci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 1U,
         .pBindings = &quad_desc_bind,
      };
      VkDescriptorSetLayout quad_dsl = VK_NULL_HANDLE;
      CHECK_VK(p_vkCreateDescriptorSetLayout(
         device, &quad_dsl_ci, NULL, &quad_dsl));

      const VkPipelineLayoutCreateInfo quad_pl_ci = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1U,
         .pSetLayouts = &quad_dsl,
      };
      VkPipelineLayout quad_playout = VK_NULL_HANDLE;
      CHECK_VK(p_vkCreatePipelineLayout(device, &quad_pl_ci, NULL, &quad_playout));

      VkShaderModule quad_vs_mod = VK_NULL_HANDLE;
      const VkShaderModuleCreateInfo quad_vs_sm_ci = {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = sizeof(volcanic_vert_quad_spv),
         .pCode = volcanic_vert_quad_spv,
      };
      CHECK_VK(p_vkCreateShaderModule(device, &quad_vs_sm_ci, NULL, &quad_vs_mod));

      VkShaderModule quad_fs_mod = VK_NULL_HANDLE;
      const VkShaderModuleCreateInfo quad_fs_sm_ci = {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = sizeof(volcanic_frag_quad_spv),
         .pCode = volcanic_frag_quad_spv,
      };
      CHECK_VK(p_vkCreateShaderModule(device, &quad_fs_sm_ci, NULL, &quad_fs_mod));

      const VkPipelineShaderStageCreateInfo quad_stages[2] = {
         {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_VERTEX_BIT,
            .module = quad_vs_mod,
            .pName = "main",
         },
         {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
            .module = quad_fs_mod,
            .pName = "main",
         },
      };
      const VkVertexInputBindingDescription quad_bind = {
         .binding = 0U,
         .stride = 40U,
         .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
      };
      const VkVertexInputAttributeDescription quad_attrs[3] = {
         { .location = 0U, .binding = 0U, .format = VK_FORMAT_R32G32B32A32_SFLOAT, .offset = 0U },
         { .location = 1U, .binding = 0U, .format = VK_FORMAT_R32G32B32A32_SFLOAT, .offset = 16U },
         { .location = 2U, .binding = 0U, .format = VK_FORMAT_R32G32B32_SFLOAT, .offset = 32U },
      };
      const VkPipelineVertexInputStateCreateInfo quad_vi_state = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
         .vertexBindingDescriptionCount = 1U,
         .pVertexBindingDescriptions = &quad_bind,
         .vertexAttributeDescriptionCount = 3U,
         .pVertexAttributeDescriptions = quad_attrs,
      };
      const VkPipelineInputAssemblyStateCreateInfo quad_ia_state = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
         .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP,
      };
      const VkViewport quad_vp = {
         .x = 0.0f,
         .y = 0.0f,
         .width = (float)width,
         .height = (float)height,
         .minDepth = 0.0f,
         .maxDepth = 1.0f,
      };
      const VkRect2D quad_sc = {
         .offset = { 0, 0 },
         .extent = { width, height },
      };
      const VkPipelineViewportStateCreateInfo quad_vp_state = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
         .viewportCount = 1U,
         .pViewports = &quad_vp,
         .scissorCount = 1U,
         .pScissors = &quad_sc,
      };
      const VkPipelineRasterizationStateCreateInfo quad_rs_state = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
         .polygonMode = VK_POLYGON_MODE_FILL,
         .cullMode = VK_CULL_MODE_NONE,
         .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
         .lineWidth = 1.0f,
      };
      const VkPipelineMultisampleStateCreateInfo quad_ms_state = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
         .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
      };
      const VkPipelineColorBlendAttachmentState quad_cb_att = {
         .blendEnable = VK_FALSE,
         .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                           VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
      };
      const VkPipelineColorBlendStateCreateInfo quad_cb_state = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
         .attachmentCount = 1U,
         .pAttachments = &quad_cb_att,
      };
      const VkGraphicsPipelineCreateInfo quad_gp_ci = {
         .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
         .flags = VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR |
                  VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR,
         .stageCount = 2U,
         .pStages = quad_stages,
         .pVertexInputState = &quad_vi_state,
         .pInputAssemblyState = &quad_ia_state,
         .pViewportState = &quad_vp_state,
         .pRasterizationState = &quad_rs_state,
         .pMultisampleState = &quad_ms_state,
         .pColorBlendState = &quad_cb_state,
         .layout = quad_playout,
         .renderPass = rpass,
         .subpass = 0U,
      };
      VkPipeline quad_pipe = VK_NULL_HANDLE;
      CHECK_VK(p_vkCreateGraphicsPipelines(
         device, VK_NULL_HANDLE, 1, &quad_gp_ci, NULL, &quad_pipe));
      printf("vkCreateGraphicsPipelines (quad): VK_SUCCESS\n");

      uint32_t quad_encoded_stages = 0U;
      size_t quad_usc_bytes = 0U;
      if (p_vkGetPipelineExecutablePropertiesKHR &&
          p_vkGetPipelineExecutableStatisticsKHR &&
          p_vkGetPipelineExecutableInternalRepresentationsKHR) {
         const VkPipelineInfoKHR quad_pinfo = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR,
            .pipeline = quad_pipe,
         };
         uint32_t quad_exe_count = 0U;
         CHECK_VK(p_vkGetPipelineExecutablePropertiesKHR(
            device, &quad_pinfo, &quad_exe_count, NULL));
         VkPipelineExecutablePropertiesKHR quad_exe_props[4] = { 0 };
         if (quad_exe_count > 4U)
            quad_exe_count = 4U;
         for (uint32_t e = 0; e < quad_exe_count; e++)
            quad_exe_props[e].sType =
               VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR;
         if (quad_exe_count > 0U)
            CHECK_VK(p_vkGetPipelineExecutablePropertiesKHR(
               device, &quad_pinfo, &quad_exe_count, quad_exe_props));
         for (uint32_t e = 0; e < quad_exe_count; e++) {
            printf("Executable[%u]: name=%s stages=0x%x subgroupSize=%u\n",
                   e,
                   quad_exe_props[e].name,
                   quad_exe_props[e].stages,
                   quad_exe_props[e].subgroupSize);
            const VkPipelineExecutableInfoKHR quad_einfo = {
               .sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR,
               .pipeline = quad_pipe,
               .executableIndex = e,
            };
            uint32_t quad_ir_count = 0U;
            CHECK_VK(p_vkGetPipelineExecutableInternalRepresentationsKHR(
               device, &quad_einfo, &quad_ir_count, NULL));
            VkPipelineExecutableInternalRepresentationKHR quad_irs[8] = { 0 };
            if (quad_ir_count > 8U)
               quad_ir_count = 8U;
            for (uint32_t r = 0; r < quad_ir_count; r++)
               quad_irs[r].sType =
                  VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR;
            if (quad_ir_count > 0U)
               CHECK_VK(p_vkGetPipelineExecutableInternalRepresentationsKHR(
                  device, &quad_einfo, &quad_ir_count, quad_irs));
            for (uint32_t r = 0; r < quad_ir_count; r++) {
               printf("  IR[%u]: %s (isText=%u, size=%zu)\n",
                      r,
                      quad_irs[r].name,
                      (unsigned)quad_irs[r].isText,
                      quad_irs[r].dataSize);
               if (!quad_irs[r].isText && quad_irs[r].dataSize > 0U) {
                  quad_usc_bytes += quad_irs[r].dataSize;
                  quad_encoded_stages++;
               }
            }
            if ((require_binary || dump_cs) && quad_ir_count > 0U) {
               uint8_t quad_bin_buf[4096];
               for (uint32_t r = 0; r < quad_ir_count; r++) {
                  if (!quad_irs[r].isText && quad_irs[r].dataSize > 0U &&
                      quad_irs[r].dataSize <= sizeof(quad_bin_buf))
                     quad_irs[r].pData = quad_bin_buf;
                  else
                     quad_irs[r].pData = NULL;
               }
               p_vkGetPipelineExecutableInternalRepresentationsKHR(
                  device, &quad_einfo, &quad_ir_count, quad_irs);
               for (uint32_t r = 0; r < quad_ir_count; r++) {
                  if (!quad_irs[r].isText && quad_irs[r].pData &&
                      (quad_irs[r].dataSize % 4U) == 0U) {
                     const uint32_t *quad_dw = (const uint32_t *)quad_irs[r].pData;
                     const size_t quad_ndw = quad_irs[r].dataSize / 4U;
                     printf("  USC hex (%s, %zu dw):", quad_exe_props[e].name, quad_ndw);
                     for (size_t d = 0; d < quad_ndw; d++)
                        printf(" %08x", quad_dw[d]);
                     printf("\n");
                  }
               }
            }
         }
      }
      if (require_binary && (quad_encoded_stages < 2U || quad_usc_bytes == 0U)) {
         fprintf(stderr,
                 "FAIL: --require-binary requested but quad USC binaries missing "
                 "(encoded_stages=%u, usc_bytes=%zu)\n",
                 quad_encoded_stages,
                 quad_usc_bytes);
         return 1;
      }
      const VkBufferCreateInfo quad_buf_ci = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
         .size = 4U * 40U,
         .usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
         .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
      };
      VkBuffer quad_buf = VK_NULL_HANDLE;
      CHECK_VK(p_vkCreateBuffer(device, &quad_buf_ci, NULL, &quad_buf));
      VkMemoryRequirements quad_buf_req = { 0 };
      p_vkGetBufferMemoryRequirements(device, quad_buf, &quad_buf_req);
      uint32_t quad_mem_type = UINT32_MAX;
      for (uint32_t i = 0; i < mem_props.memoryTypeCount; i++) {
         const VkMemoryPropertyFlags f = mem_props.memoryTypes[i].propertyFlags;
         if ((quad_buf_req.memoryTypeBits & (1U << i)) &&
             (f & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                   VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
                (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
            quad_mem_type = i;
            break;
         }
      }
      if (quad_mem_type == UINT32_MAX) {
         fprintf(stderr, "FAIL: no HOST_VISIBLE|COHERENT for quad VBO\n");
         return 1;
      }
      const VkMemoryAllocateInfo quad_alloc = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = quad_buf_req.size,
         .memoryTypeIndex = quad_mem_type,
      };
      VkDeviceMemory quad_mem = VK_NULL_HANDLE;
      CHECK_VK(p_vkAllocateMemory(device, &quad_alloc, NULL, &quad_mem));
      CHECK_VK(p_vkBindBufferMemory(device, quad_buf, quad_mem, 0));

      static const float quad_verts[4][10] = {
         /* v0 TL (-1,-1) Red uv(0,0) */
         { -1.0f, -1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f },
         /* v1 BL (-1,+1) Blue uv(0,1) */
         { -1.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f },
         /* v2 TR (+1,-1) Green uv(1,0) */
         { 1.0f, -1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f },
         /* v3 BR (+1,+1) Yellow uv(1,1) */
         { 1.0f, 1.0f, 0.0f, 1.0f, 1.0f, 1.0f, 0.0f, 1.0f, 1.0f, 1.0f },
      };
      void *quad_mapped = NULL;
      CHECK_VK(p_vkMapMemory(device, quad_mem, 0, quad_buf_req.size, 0, &quad_mapped));
      memcpy(quad_mapped, quad_verts, sizeof(quad_verts));
      p_vkUnmapMemory(device, quad_mem);

      /* CPU-written 64x64 linear checkerboard texture (dark = 0x404040). */
      const VkImageCreateInfo tex_ci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_R8G8B8A8_UNORM,
         .extent = { 64U, 64U, 1U },
         .mipLevels = 1U,
         .arrayLayers = 1U,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_LINEAR,
         .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
         .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
         .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      };
      VkImage tex_image = VK_NULL_HANDLE;
      CHECK_VK(p_vkCreateImage(device, &tex_ci, NULL, &tex_image));
      VkMemoryRequirements tex_req = { 0 };
      p_vkGetImageMemoryRequirements(device, tex_image, &tex_req);
      uint32_t tex_mem_type = UINT32_MAX;
      for (uint32_t i = 0; i < mem_props.memoryTypeCount; i++) {
         const VkMemoryPropertyFlags f = mem_props.memoryTypes[i].propertyFlags;
         if ((tex_req.memoryTypeBits & (1U << i)) &&
             (f & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                   VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
                (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
            tex_mem_type = i;
            break;
         }
      }
      if (tex_mem_type == UINT32_MAX) {
         fprintf(stderr, "FAIL: no HOST_VISIBLE|COHERENT for quad texture\n");
         return 1;
      }
      const VkMemoryAllocateInfo tex_alloc = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = tex_req.size,
         .memoryTypeIndex = tex_mem_type,
      };
      VkDeviceMemory tex_mem = VK_NULL_HANDLE;
      CHECK_VK(p_vkAllocateMemory(device, &tex_alloc, NULL, &tex_mem));
      CHECK_VK(p_vkBindImageMemory(device, tex_image, tex_mem, 0));
      VkSubresourceLayout tex_layout = { 0 };
      p_vkGetImageSubresourceLayout(device, tex_image, &subres, &tex_layout);
      void *tex_mapped = NULL;
      CHECK_VK(p_vkMapMemory(device, tex_mem, 0, tex_req.size, 0, &tex_mapped));
      {
         uint8_t *base = (uint8_t *)tex_mapped + tex_layout.offset;
         for (uint32_t y = 0; y < 64U; y++) {
            for (uint32_t x = 0; x < 64U; x++) {
               uint32_t px = (((x / 8U) + (y / 8U)) & 1U) ? 0xffffffffU : 0xff404040U;
               memcpy(base + (VkDeviceSize)y * tex_layout.rowPitch + x * 4U, &px, 4U);
            }
         }
      }
      p_vkUnmapMemory(device, tex_mem);
      printf("quad texture 64x64 checkerboard: %u texels, pitch=%" PRIu64 "\n",
             64U * 64U, tex_layout.rowPitch);

      const VkImageViewCreateInfo tex_view_ci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = tex_image,
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = VK_FORMAT_R8G8B8A8_UNORM,
         .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = 0U,
            .levelCount = 1U,
            .baseArrayLayer = 0U,
            .layerCount = 1U,
         },
      };
      VkImageView tex_view = VK_NULL_HANDLE;
      CHECK_VK(p_vkCreateImageView(device, &tex_view_ci, NULL, &tex_view));

      const VkSamplerCreateInfo quad_smp_ci = {
         .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
         .magFilter = VK_FILTER_NEAREST,
         .minFilter = VK_FILTER_NEAREST,
         .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
         .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
         .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
         .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
         .maxAnisotropy = 1.0f,
      };
      VkSampler quad_sampler = VK_NULL_HANDLE;
      CHECK_VK(p_vkCreateSampler(device, &quad_smp_ci, NULL, &quad_sampler));

      const VkDescriptorPoolSize quad_pool_size = {
         .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .descriptorCount = 1U,
      };
      const VkDescriptorPoolCreateInfo quad_pool_ci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 1U,
         .poolSizeCount = 1U,
         .pPoolSizes = &quad_pool_size,
      };
      VkDescriptorPool quad_pool = VK_NULL_HANDLE;
      CHECK_VK(p_vkCreateDescriptorPool(device, &quad_pool_ci, NULL, &quad_pool));

      const VkDescriptorSetAllocateInfo quad_ds_alloc = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = quad_pool,
         .descriptorSetCount = 1U,
         .pSetLayouts = &quad_dsl,
      };
      VkDescriptorSet quad_dset = VK_NULL_HANDLE;
      CHECK_VK(p_vkAllocateDescriptorSets(device, &quad_ds_alloc, &quad_dset));

      const VkDescriptorImageInfo quad_img_info = {
         .imageView = tex_view,
         .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .sampler = quad_sampler,
      };
      const VkWriteDescriptorSet quad_write = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = quad_dset,
         .dstBinding = 0U,
         .descriptorCount = 1U,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .pImageInfo = &quad_img_info,
      };
      p_vkUpdateDescriptorSets(device, 1U, &quad_write, 0U, NULL);

      void *quad_img_mapped = NULL;
      CHECK_VK(p_vkMapMemory(device, img_mem, 0, img_req.size, 0, &quad_img_mapped));
      fill_canary((uint8_t *)quad_img_mapped + layout.offset, width, height, layout.rowPitch);
      p_vkUnmapMemory(device, img_mem);

      CHECK_VK(p_vkResetCommandBuffer(cmd, 0));
      const VkCommandBufferBeginInfo quad_begin_info = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
         .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
      };
      CHECK_VK(p_vkBeginCommandBuffer(cmd, &quad_begin_info));
      const VkRenderPassBeginInfo quad_rp_begin = {
         .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
         .renderPass = rpass,
         .framebuffer = fb,
         .renderArea = { { 0, 0 }, { width, height } },
         .clearValueCount = 1U,
         .pClearValues = &clear_val,
      };
      p_vkCmdBeginRenderPass(cmd, &quad_rp_begin, VK_SUBPASS_CONTENTS_INLINE);
      p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, quad_pipe);
      {
         PFN_vkCmdBindVertexBuffers2 p_bind2 =
            (PFN_vkCmdBindVertexBuffers2)p_vkGetDeviceProcAddr(
               device, "vkCmdBindVertexBuffers2");
         PFN_vkCmdBindVertexBuffers2EXT p_bind2ext =
            (PFN_vkCmdBindVertexBuffers2EXT)p_vkGetDeviceProcAddr(
               device, "vkCmdBindVertexBuffers2EXT");
         if (p_bind2 || p_bind2ext) {
            const VkDeviceSize bind_offsets[1] = { 0U };
            const VkDeviceSize bind_sizes[1] = { VK_WHOLE_SIZE };
            const VkDeviceSize bind_strides[1] = { 40U };
            if (p_bind2)
               p_bind2(cmd, 0U, 1U, &quad_buf, bind_offsets, bind_sizes, bind_strides);
            else
               p_bind2ext(cmd, 0U, 1U, &quad_buf, bind_offsets, bind_sizes, bind_strides);
         } else {
            PFN_vkCmdBindVertexBuffers p_bind1 =
               (PFN_vkCmdBindVertexBuffers)p_vkGetDeviceProcAddr(
                  device, "vkCmdBindVertexBuffers");
            if (!p_bind1) {
               fprintf(stderr, "FAIL: missing vkCmdBindVertexBuffers[2]\n");
               return 1;
            }
            const VkDeviceSize bind_offsets1[1] = { 0U };
            p_bind1(cmd, 0U, 1U, &quad_buf, bind_offsets1);
         }
      }
      {
         const uint32_t quad_ds = 1U;
         p_vkCmdBindDescriptorSets(cmd,
                                   VK_PIPELINE_BIND_POINT_GRAPHICS,
                                   quad_playout,
                                   0U,
                                   quad_ds,
                                   &quad_dset,
                                   0U,
                                   NULL);
      }
      p_vkCmdDraw(cmd, 4U, 1U, 0U, 0U);
      p_vkCmdEndRenderPass(cmd);
      CHECK_VK(p_vkEndCommandBuffer(cmd));

      CHECK_VK(p_vkResetFences(device, 1, &fence));
      const VkSubmitInfo quad_submit_info = {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 1U,
         .pCommandBuffers = &cmd,
      };
      CHECK_VK(p_vkQueueSubmit(queue, 1, &quad_submit_info, fence));
      CHECK_VK(p_vkWaitForFences(device, 1, &fence, VK_TRUE, 10000000000ULL));

      CHECK_VK(p_vkMapMemory(device, img_mem, 0, img_req.size, 0, &quad_img_mapped));
      const uint8_t *quad_base = (const uint8_t *)quad_img_mapped + layout.offset;
      uint64_t quad_canary = 0U;
      for (uint32_t y = 0; y < height; y++) {
         const uint8_t *row = quad_base + (VkDeviceSize)y * layout.rowPitch;
         for (uint32_t x = 0; x < width; x++) {
            if (pixel_is_canary(row + x * 4U))
               quad_canary++;
         }
      }
      const uint8_t *quad_px_tl = quad_base + 2U * layout.rowPitch + 2U * 4U;
      const uint8_t *quad_px_tr = quad_base + 2U * layout.rowPitch + (width - 3U) * 4U;
      const uint8_t *quad_px_bl = quad_base + (height - 3U) * layout.rowPitch + 2U * 4U;
      const uint8_t *quad_px_br =
         quad_base + (height - 3U) * layout.rowPitch + (width - 3U) * 4U;
      const uint8_t *quad_px_c =
         quad_base + (height / 2U) * layout.rowPitch + (width / 2U) * 4U;
      char quad_sha[65];
      compute_rgba_sha256(quad_base, width, height, layout.rowPitch, quad_sha);
      printf("quad readback: canary=%" PRIu64
             " TL=[%02x,%02x,%02x,%02x] TR=[%02x,%02x,%02x,%02x]"
             " BL=[%02x,%02x,%02x,%02x] BR=[%02x,%02x,%02x,%02x]"
             " center=[%02x,%02x,%02x,%02x] sha256=%s\n",
             quad_canary,
             quad_px_tl[0], quad_px_tl[1], quad_px_tl[2], quad_px_tl[3],
             quad_px_tr[0], quad_px_tr[1], quad_px_tr[2], quad_px_tr[3],
             quad_px_bl[0], quad_px_bl[1], quad_px_bl[2], quad_px_bl[3],
             quad_px_br[0], quad_px_br[1], quad_px_br[2], quad_px_br[3],
             quad_px_c[0], quad_px_c[1], quad_px_c[2], quad_px_c[3],
             quad_sha);
      if (ppm_path) {
         if (write_ppm_p6(ppm_path, quad_base, width, height, layout.rowPitch) != 0) {
            p_vkUnmapMemory(device, img_mem);
            return 1;
         }
      }
      bool quad_pixel_pass = true;
      if (verify_pixels) {
         if (quad_canary != 0U) {
            fprintf(stderr, "FAIL: %" PRIu64 " canary pixels remain\n", quad_canary);
            quad_pixel_pass = false;
         }
         /* Corners: red * dark(0.25), green * bright(1.0), blue * bright,
          * yellow * dark (checker parity at each corner texel). */
         if (!pixel_near(quad_px_tl, (const uint8_t[]){ 0x40, 0x00, 0x00, 0xff }, 24)) {
            fprintf(stderr, "FAIL: quad TL expected red*0.25 ~400000ff got [%02x,%02x,%02x,%02x]\n",
                    quad_px_tl[0], quad_px_tl[1], quad_px_tl[2], quad_px_tl[3]);
            quad_pixel_pass = false;
         }
         if (!pixel_near(quad_px_tr, (const uint8_t[]){ 0x00, 0xff, 0x00, 0xff }, 24)) {
            fprintf(stderr, "FAIL: quad TR expected green*1.0 got [%02x,%02x,%02x,%02x]\n",
                    quad_px_tr[0], quad_px_tr[1], quad_px_tr[2], quad_px_tr[3]);
            quad_pixel_pass = false;
         }
         if (!pixel_near(quad_px_bl, (const uint8_t[]){ 0x00, 0x00, 0xff, 0xff }, 24)) {
            fprintf(stderr, "FAIL: quad BL expected blue*1.0 got [%02x,%02x,%02x,%02x]\n",
                    quad_px_bl[0], quad_px_bl[1], quad_px_bl[2], quad_px_bl[3]);
            quad_pixel_pass = false;
         }
         if (!pixel_near(quad_px_br, (const uint8_t[]){ 0x40, 0x40, 0x00, 0xff }, 24)) {
            fprintf(stderr, "FAIL: quad BR expected yellow*0.25 ~404000ff got [%02x,%02x,%02x,%02x]\n",
                    quad_px_br[0], quad_px_br[1], quad_px_br[2], quad_px_br[3]);
            quad_pixel_pass = false;
         }
         /* Center: ~mid gray * checker texel, alpha = 1. */
         if (quad_px_c[3] != 0xffu ||
             quad_px_c[0] > 0xd0 || quad_px_c[1] > 0xd0 || quad_px_c[2] > 0xd0) {
            fprintf(stderr, "FAIL: quad center out of range got [%02x,%02x,%02x,%02x]\n",
                    quad_px_c[0], quad_px_c[1], quad_px_c[2], quad_px_c[3]);
            quad_pixel_pass = false;
         }
      }
      p_vkUnmapMemory(device, img_mem);
      p_vkDestroyPipeline(device, quad_pipe, NULL);
      p_vkDestroyShaderModule(device, quad_fs_mod, NULL);
      p_vkDestroyShaderModule(device, quad_vs_mod, NULL);
      p_vkDestroyPipelineLayout(device, quad_playout, NULL);
      p_vkDestroyBuffer(device, quad_buf, NULL);
      p_vkFreeMemory(device, quad_mem, NULL);
      p_vkDestroySampler(device, quad_sampler, NULL);
      p_vkDestroyImageView(device, tex_view, NULL);
      p_vkDestroyImage(device, tex_image, NULL);
      p_vkFreeMemory(device, tex_mem, NULL);
      p_vkDestroyDescriptorPool(device, quad_pool, NULL);
      p_vkDestroyDescriptorSetLayout(device, quad_dsl, NULL);
      total_usc_bytes += quad_usc_bytes;
      if (!quad_pixel_pass)
         return 1;
   }

   if (run_variant) {
      /* Clean quad bisect sub-modes: quad-vbo40 (no dset, fs_tex_pds=0),
       * quad-texpds (dset bound, FS still vec4(vUv.x, vUv.y, vColor.b, 1.0)),
       * quad-smp (dset bound, FS reads ONLY vUv + texture()). All use
       * quad's exact 40 B VBO + volcanic_vert_quad_spv + 6-F32 DOUTI. */
      const char *variant_name = run_vbo40 ? "quad-vbo40"
                               : run_texpds ? "quad-texpds"
                                            : "quad-smp";
      const bool variant_bind_dset = (run_texpds || run_smp);
      const bool variant_use_tex_fs = run_smp;
      printf("\n--- Pass: %s (quad bisect: 40 B VBO + quad VS + DOUTI) ---\n",
             variant_name);

      VkDescriptorSetLayout var_dsl = VK_NULL_HANDLE;
      if (variant_bind_dset) {
         const VkDescriptorSetLayoutBinding var_desc_bind = {
            .binding = 0U,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .descriptorCount = 1U,
            .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
         };
         const VkDescriptorSetLayoutCreateInfo var_dsl_ci = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = 1U,
            .pBindings = &var_desc_bind,
         };
         CHECK_VK(p_vkCreateDescriptorSetLayout(
            device, &var_dsl_ci, NULL, &var_dsl));
      }

      const VkPipelineLayoutCreateInfo var_pl_ci = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = variant_bind_dset ? 1U : 0U,
         .pSetLayouts = variant_bind_dset ? &var_dsl : NULL,
      };
      VkPipelineLayout var_playout = VK_NULL_HANDLE;
      CHECK_VK(p_vkCreatePipelineLayout(device, &var_pl_ci, NULL, &var_playout));

      VkShaderModule var_vs_mod = VK_NULL_HANDLE;
      const VkShaderModuleCreateInfo var_vs_sm_ci = {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = sizeof(volcanic_vert_quad_spv),
         .pCode = volcanic_vert_quad_spv,
      };
      CHECK_VK(p_vkCreateShaderModule(device, &var_vs_sm_ci, NULL, &var_vs_mod));

      VkShaderModule var_fs_mod = VK_NULL_HANDLE;
      const VkShaderModuleCreateInfo var_fs_sm_ci = {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = variant_use_tex_fs ? sizeof(volcanic_frag_quad_smp_spv)
                                        : sizeof(volcanic_frag_quad_vbo40_spv),
         .pCode = variant_use_tex_fs
                     ? (const void *)volcanic_frag_quad_smp_spv
                     : (const void *)volcanic_frag_quad_vbo40_spv,
      };
      CHECK_VK(p_vkCreateShaderModule(device, &var_fs_sm_ci, NULL, &var_fs_mod));

      const VkPipelineShaderStageCreateInfo var_stages[2] = {
         {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_VERTEX_BIT,
            .module = var_vs_mod,
            .pName = "main",
         },
         {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
            .module = var_fs_mod,
            .pName = "main",
         },
      };
      const VkVertexInputBindingDescription var_bind = {
         .binding = 0U,
         .stride = 40U,
         .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
      };
      const VkVertexInputAttributeDescription var_attrs[3] = {
         { .location = 0U, .binding = 0U, .format = VK_FORMAT_R32G32B32A32_SFLOAT, .offset = 0U },
         { .location = 1U, .binding = 0U, .format = VK_FORMAT_R32G32B32A32_SFLOAT, .offset = 16U },
         { .location = 2U, .binding = 0U, .format = VK_FORMAT_R32G32B32_SFLOAT, .offset = 32U },
      };
      const VkPipelineVertexInputStateCreateInfo var_vi_state = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
         .vertexBindingDescriptionCount = 1U,
         .pVertexBindingDescriptions = &var_bind,
         .vertexAttributeDescriptionCount = 3U,
         .pVertexAttributeDescriptions = var_attrs,
      };
      const VkPipelineInputAssemblyStateCreateInfo var_ia_state = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
         .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP,
      };
      const VkViewport var_vp = {
         .x = 0.0f,
         .y = 0.0f,
         .width = (float)width,
         .height = (float)height,
         .minDepth = 0.0f,
         .maxDepth = 1.0f,
      };
      const VkRect2D var_sc = {
         .offset = { 0, 0 },
         .extent = { width, height },
      };
      const VkPipelineViewportStateCreateInfo var_vp_state = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
         .viewportCount = 1U,
         .pViewports = &var_vp,
         .scissorCount = 1U,
         .pScissors = &var_sc,
      };
      const VkPipelineRasterizationStateCreateInfo var_rs_state = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
         .polygonMode = VK_POLYGON_MODE_FILL,
         .cullMode = VK_CULL_MODE_NONE,
         .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
         .lineWidth = 1.0f,
      };
      const VkPipelineMultisampleStateCreateInfo var_ms_state = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
         .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
      };
      const VkPipelineColorBlendAttachmentState var_cb_att = {
         .blendEnable = VK_FALSE,
         .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                           VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
      };
      const VkPipelineColorBlendStateCreateInfo var_cb_state = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
         .attachmentCount = 1U,
         .pAttachments = &var_cb_att,
      };
      const VkGraphicsPipelineCreateInfo var_gp_ci = {
         .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
         .flags = VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR |
                  VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR,
         .stageCount = 2U,
         .pStages = var_stages,
         .pVertexInputState = &var_vi_state,
         .pInputAssemblyState = &var_ia_state,
         .pViewportState = &var_vp_state,
         .pRasterizationState = &var_rs_state,
         .pMultisampleState = &var_ms_state,
         .pColorBlendState = &var_cb_state,
         .layout = var_playout,
         .renderPass = rpass,
         .subpass = 0U,
      };
      VkPipeline var_pipe = VK_NULL_HANDLE;
      CHECK_VK(p_vkCreateGraphicsPipelines(
         device, VK_NULL_HANDLE, 1, &var_gp_ci, NULL, &var_pipe));
      printf("vkCreateGraphicsPipelines (%s): VK_SUCCESS\n", variant_name);

      uint32_t var_encoded_stages = 0U;
      size_t var_usc_bytes = 0U;
      if (p_vkGetPipelineExecutablePropertiesKHR &&
          p_vkGetPipelineExecutableStatisticsKHR &&
          p_vkGetPipelineExecutableInternalRepresentationsKHR) {
         const VkPipelineInfoKHR var_pinfo = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR,
            .pipeline = var_pipe,
         };
         uint32_t var_exe_count = 0U;
         CHECK_VK(p_vkGetPipelineExecutablePropertiesKHR(
            device, &var_pinfo, &var_exe_count, NULL));
         VkPipelineExecutablePropertiesKHR var_exe_props[4] = { 0 };
         if (var_exe_count > 4U)
            var_exe_count = 4U;
         for (uint32_t e = 0; e < var_exe_count; e++)
            var_exe_props[e].sType =
               VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR;
         if (var_exe_count > 0U)
            CHECK_VK(p_vkGetPipelineExecutablePropertiesKHR(
               device, &var_pinfo, &var_exe_count, var_exe_props));
         for (uint32_t e = 0; e < var_exe_count; e++) {
            printf("Executable[%u]: name=%s stages=0x%x subgroupSize=%u\n",
                   e,
                   var_exe_props[e].name,
                   var_exe_props[e].stages,
                   var_exe_props[e].subgroupSize);
            const VkPipelineExecutableInfoKHR var_einfo = {
               .sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR,
               .pipeline = var_pipe,
               .executableIndex = e,
            };
            uint32_t var_ir_count = 0U;
            CHECK_VK(p_vkGetPipelineExecutableInternalRepresentationsKHR(
               device, &var_einfo, &var_ir_count, NULL));
            VkPipelineExecutableInternalRepresentationKHR var_irs[8] = { 0 };
            if (var_ir_count > 8U)
               var_ir_count = 8U;
            for (uint32_t r = 0; r < var_ir_count; r++)
               var_irs[r].sType =
                  VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR;
            if (var_ir_count > 0U)
               CHECK_VK(p_vkGetPipelineExecutableInternalRepresentationsKHR(
                  device, &var_einfo, &var_ir_count, var_irs));
            for (uint32_t r = 0; r < var_ir_count; r++) {
               printf("  IR[%u]: %s (isText=%u, size=%zu)\n",
                      r,
                      var_irs[r].name,
                      (unsigned)var_irs[r].isText,
                      var_irs[r].dataSize);
               if (!var_irs[r].isText && var_irs[r].dataSize > 0U) {
                  var_usc_bytes += var_irs[r].dataSize;
                  var_encoded_stages++;
               }
            }
            if ((require_binary || dump_cs) && var_ir_count > 0U) {
               uint8_t var_bin_buf[4096];
               for (uint32_t r = 0; r < var_ir_count; r++) {
                  if (!var_irs[r].isText && var_irs[r].dataSize > 0U &&
                      var_irs[r].dataSize <= sizeof(var_bin_buf))
                     var_irs[r].pData = var_bin_buf;
                  else
                     var_irs[r].pData = NULL;
               }
               p_vkGetPipelineExecutableInternalRepresentationsKHR(
                  device, &var_einfo, &var_ir_count, var_irs);
               for (uint32_t r = 0; r < var_ir_count; r++) {
                  if (!var_irs[r].isText && var_irs[r].pData &&
                      (var_irs[r].dataSize % 4U) == 0U) {
                     const uint32_t *var_dw = (const uint32_t *)var_irs[r].pData;
                     const size_t var_ndw = var_irs[r].dataSize / 4U;
                     printf("  USC hex (%s, %zu dw):", var_exe_props[e].name, var_ndw);
                     for (size_t d = 0; d < var_ndw; d++)
                        printf(" %08x", var_dw[d]);
                     printf("\n");
                  }
               }
            }
         }
      }
      if (require_binary && (var_encoded_stages < 2U || var_usc_bytes == 0U)) {
         fprintf(stderr,
                 "FAIL: --require-binary requested but %s USC binaries missing "
                 "(encoded_stages=%u, usc_bytes=%zu)\n",
                 variant_name,
                 var_encoded_stages,
                 var_usc_bytes);
         return 1;
      }

      const VkBufferCreateInfo var_buf_ci = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
         .size = 4U * 40U,
         .usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
         .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
      };
      VkBuffer var_buf = VK_NULL_HANDLE;
      CHECK_VK(p_vkCreateBuffer(device, &var_buf_ci, NULL, &var_buf));
      VkMemoryRequirements var_buf_req = { 0 };
      p_vkGetBufferMemoryRequirements(device, var_buf, &var_buf_req);
      uint32_t var_mem_type = UINT32_MAX;
      for (uint32_t i = 0; i < mem_props.memoryTypeCount; i++) {
         const VkMemoryPropertyFlags f = mem_props.memoryTypes[i].propertyFlags;
         if ((var_buf_req.memoryTypeBits & (1U << i)) &&
             (f & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                   VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
                (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
            var_mem_type = i;
            break;
         }
      }
      if (var_mem_type == UINT32_MAX) {
         fprintf(stderr, "FAIL: no HOST_VISIBLE|COHERENT for %s VBO\n", variant_name);
         return 1;
      }
      const VkMemoryAllocateInfo var_alloc = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = var_buf_req.size,
         .memoryTypeIndex = var_mem_type,
      };
      VkDeviceMemory var_mem = VK_NULL_HANDLE;
      CHECK_VK(p_vkAllocateMemory(device, &var_alloc, NULL, &var_mem));
      CHECK_VK(p_vkBindBufferMemory(device, var_buf, var_mem, 0));

      static const float var_verts[4][10] = {
         /* v0 TL (-1,-1) Red uv(0,0) */
         { -1.0f, -1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f },
         /* v1 BL (-1,+1) Blue uv(0,1) */
         { -1.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f },
         /* v2 TR (+1,-1) Green uv(1,0) */
         { 1.0f, -1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f },
         /* v3 BR (+1,+1) Yellow uv(1,1) */
         { 1.0f, 1.0f, 0.0f, 1.0f, 1.0f, 1.0f, 0.0f, 1.0f, 1.0f, 1.0f },
      };
      void *var_mapped = NULL;
      CHECK_VK(p_vkMapMemory(device, var_mem, 0, var_buf_req.size, 0, &var_mapped));
      memcpy(var_mapped, var_verts, sizeof(var_verts));
      p_vkUnmapMemory(device, var_mem);

      VkImage var_tex_image = VK_NULL_HANDLE;
      VkDeviceMemory var_tex_mem = VK_NULL_HANDLE;
      VkImageView var_tex_view = VK_NULL_HANDLE;
      VkSampler var_sampler = VK_NULL_HANDLE;
      VkDescriptorPool var_pool = VK_NULL_HANDLE;
      VkDescriptorSet var_dset = VK_NULL_HANDLE;
      if (variant_bind_dset) {
         const VkImageCreateInfo var_tex_ci = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = VK_FORMAT_R8G8B8A8_UNORM,
            .extent = { 64U, 64U, 1U },
            .mipLevels = 1U,
            .arrayLayers = 1U,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_LINEAR,
            .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
         };
         CHECK_VK(p_vkCreateImage(device, &var_tex_ci, NULL, &var_tex_image));
         VkMemoryRequirements var_tex_req = { 0 };
         p_vkGetImageMemoryRequirements(device, var_tex_image, &var_tex_req);
         uint32_t var_tex_mem_type = UINT32_MAX;
         for (uint32_t i = 0; i < mem_props.memoryTypeCount; i++) {
            const VkMemoryPropertyFlags f = mem_props.memoryTypes[i].propertyFlags;
            if ((var_tex_req.memoryTypeBits & (1U << i)) &&
                (f & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
                   (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
               var_tex_mem_type = i;
               break;
            }
         }
         if (var_tex_mem_type == UINT32_MAX) {
            fprintf(stderr, "FAIL: no HOST_VISIBLE|COHERENT for %s texture\n", variant_name);
            return 1;
         }
         const VkMemoryAllocateInfo var_tex_alloc = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = var_tex_req.size,
            .memoryTypeIndex = var_tex_mem_type,
         };
         CHECK_VK(p_vkAllocateMemory(device, &var_tex_alloc, NULL, &var_tex_mem));
         CHECK_VK(p_vkBindImageMemory(device, var_tex_image, var_tex_mem, 0));
         VkSubresourceLayout var_tex_layout = { 0 };
         p_vkGetImageSubresourceLayout(device, var_tex_image, &subres, &var_tex_layout);
         void *var_tex_mapped = NULL;
         CHECK_VK(p_vkMapMemory(device, var_tex_mem, 0, var_tex_req.size, 0, &var_tex_mapped));
         {
            uint8_t *base = (uint8_t *)var_tex_mapped + var_tex_layout.offset;
            for (uint32_t y = 0; y < 64U; y++) {
               for (uint32_t x = 0; x < 64U; x++) {
                  uint32_t px = (((x / 8U) + (y / 8U)) & 1U) ? 0xffffffffU : 0xff404040U;
                  memcpy(base + (VkDeviceSize)y * var_tex_layout.rowPitch + x * 4U, &px, 4U);
               }
            }
         }
         p_vkUnmapMemory(device, var_tex_mem);
         printf("%s texture 64x64 checkerboard: %u texels, pitch=%" PRIu64 "\n",
                variant_name, 64U * 64U, var_tex_layout.rowPitch);

         const VkImageViewCreateInfo var_tex_view_ci = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = var_tex_image,
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = VK_FORMAT_R8G8B8A8_UNORM,
            .subresourceRange = {
               .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
               .baseMipLevel = 0U,
               .levelCount = 1U,
               .baseArrayLayer = 0U,
               .layerCount = 1U,
            },
         };
         CHECK_VK(p_vkCreateImageView(device, &var_tex_view_ci, NULL, &var_tex_view));

         const VkSamplerCreateInfo var_smp_ci = {
            .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            .magFilter = VK_FILTER_NEAREST,
            .minFilter = VK_FILTER_NEAREST,
            .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
            .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .maxAnisotropy = 1.0f,
         };
         CHECK_VK(p_vkCreateSampler(device, &var_smp_ci, NULL, &var_sampler));

         const VkDescriptorPoolSize var_pool_size = {
            .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .descriptorCount = 1U,
         };
         const VkDescriptorPoolCreateInfo var_pool_ci = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            .maxSets = 1U,
            .poolSizeCount = 1U,
            .pPoolSizes = &var_pool_size,
         };
         CHECK_VK(p_vkCreateDescriptorPool(device, &var_pool_ci, NULL, &var_pool));

         const VkDescriptorSetAllocateInfo var_ds_alloc = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = var_pool,
            .descriptorSetCount = 1U,
            .pSetLayouts = &var_dsl,
         };
         CHECK_VK(p_vkAllocateDescriptorSets(device, &var_ds_alloc, &var_dset));

         const VkDescriptorImageInfo var_img_info = {
            .imageView = var_tex_view,
            .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .sampler = var_sampler,
         };
         const VkWriteDescriptorSet var_write = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = var_dset,
            .dstBinding = 0U,
            .descriptorCount = 1U,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .pImageInfo = &var_img_info,
         };
         p_vkUpdateDescriptorSets(device, 1U, &var_write, 0U, NULL);
      }

      void *var_img_mapped = NULL;
      CHECK_VK(p_vkMapMemory(device, img_mem, 0, img_req.size, 0, &var_img_mapped));
      fill_canary((uint8_t *)var_img_mapped + layout.offset, width, height, layout.rowPitch);
      p_vkUnmapMemory(device, img_mem);

      CHECK_VK(p_vkResetCommandBuffer(cmd, 0));
      const VkCommandBufferBeginInfo var_begin_info = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
         .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
      };
      CHECK_VK(p_vkBeginCommandBuffer(cmd, &var_begin_info));
      const VkRenderPassBeginInfo var_rp_begin = {
         .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
         .renderPass = rpass,
         .framebuffer = fb,
         .renderArea = { { 0, 0 }, { width, height } },
         .clearValueCount = 1U,
         .pClearValues = &clear_val,
      };
      p_vkCmdBeginRenderPass(cmd, &var_rp_begin, VK_SUBPASS_CONTENTS_INLINE);
      p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, var_pipe);
      {
         PFN_vkCmdBindVertexBuffers2 p_bind2 =
            (PFN_vkCmdBindVertexBuffers2)p_vkGetDeviceProcAddr(
               device, "vkCmdBindVertexBuffers2");
         PFN_vkCmdBindVertexBuffers2EXT p_bind2ext =
            (PFN_vkCmdBindVertexBuffers2EXT)p_vkGetDeviceProcAddr(
               device, "vkCmdBindVertexBuffers2EXT");
         if (p_bind2 || p_bind2ext) {
            const VkDeviceSize var_bind_offsets[1] = { 0U };
            const VkDeviceSize var_bind_sizes[1] = { VK_WHOLE_SIZE };
            const VkDeviceSize var_bind_strides[1] = { 40U };
            if (p_bind2)
               p_bind2(cmd, 0U, 1U, &var_buf, var_bind_offsets, var_bind_sizes, var_bind_strides);
            else
               p_bind2ext(cmd, 0U, 1U, &var_buf, var_bind_offsets, var_bind_sizes, var_bind_strides);
         } else {
            PFN_vkCmdBindVertexBuffers p_bind1 =
               (PFN_vkCmdBindVertexBuffers)p_vkGetDeviceProcAddr(
                  device, "vkCmdBindVertexBuffers");
            if (!p_bind1) {
               fprintf(stderr, "FAIL: missing vkCmdBindVertexBuffers[2]\n");
               return 1;
            }
            const VkDeviceSize var_bind_offsets1[1] = { 0U };
            p_bind1(cmd, 0U, 1U, &var_buf, var_bind_offsets1);
         }
      }
      if (variant_bind_dset) {
         const uint32_t var_ds = 1U;
         p_vkCmdBindDescriptorSets(cmd,
                                   VK_PIPELINE_BIND_POINT_GRAPHICS,
                                   var_playout,
                                   0U,
                                   var_ds,
                                   &var_dset,
                                   0U,
                                   NULL);
      }
      p_vkCmdDraw(cmd, 4U, 1U, 0U, 0U);
      p_vkCmdEndRenderPass(cmd);
      CHECK_VK(p_vkEndCommandBuffer(cmd));

      CHECK_VK(p_vkResetFences(device, 1, &fence));
      const VkSubmitInfo var_submit_info = {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 1U,
         .pCommandBuffers = &cmd,
      };
      CHECK_VK(p_vkQueueSubmit(queue, 1, &var_submit_info, fence));
      CHECK_VK(p_vkWaitForFences(device, 1, &fence, VK_TRUE, 10000000000ULL));

      CHECK_VK(p_vkMapMemory(device, img_mem, 0, img_req.size, 0, &var_img_mapped));
      const uint8_t *var_base = (const uint8_t *)var_img_mapped + layout.offset;
      uint64_t var_canary = 0U;
      for (uint32_t y = 0; y < height; y++) {
         const uint8_t *row = var_base + (VkDeviceSize)y * layout.rowPitch;
         for (uint32_t x = 0; x < width; x++) {
            if (pixel_is_canary(row + x * 4U))
               var_canary++;
         }
      }
      const uint8_t *var_px_tl = var_base + 2U * layout.rowPitch + 2U * 4U;
      const uint8_t *var_px_tr = var_base + 2U * layout.rowPitch + (width - 3U) * 4U;
      const uint8_t *var_px_bl = var_base + (height - 3U) * layout.rowPitch + 2U * 4U;
      const uint8_t *var_px_br =
         var_base + (height - 3U) * layout.rowPitch + (width - 3U) * 4U;
      const uint8_t *var_px_c =
         var_base + (height / 2U) * layout.rowPitch + (width / 2U) * 4U;
      char var_sha[65];
      compute_rgba_sha256(var_base, width, height, layout.rowPitch, var_sha);
      printf("%s readback: canary=%" PRIu64
             " TL=[%02x,%02x,%02x,%02x] TR=[%02x,%02x,%02x,%02x]"
             " BL=[%02x,%02x,%02x,%02x] BR=[%02x,%02x,%02x,%02x]"
             " center=[%02x,%02x,%02x,%02x] sha256=%s\n",
             variant_name,
             var_canary,
             var_px_tl[0], var_px_tl[1], var_px_tl[2], var_px_tl[3],
             var_px_tr[0], var_px_tr[1], var_px_tr[2], var_px_tr[3],
             var_px_bl[0], var_px_bl[1], var_px_bl[2], var_px_bl[3],
             var_px_br[0], var_px_br[1], var_px_br[2], var_px_br[3],
             var_px_c[0], var_px_c[1], var_px_c[2], var_px_c[3],
             var_sha);
      if (ppm_path) {
         if (write_ppm_p6(ppm_path, var_base, width, height, layout.rowPitch) != 0) {
            p_vkUnmapMemory(device, img_mem);
            return 1;
         }
      }
      bool var_pixel_pass = true;
      if (verify_pixels) {
         if (var_canary != 0U) {
            fprintf(stderr, "FAIL: %" PRIu64 " canary pixels remain\n", var_canary);
            var_pixel_pass = false;
         }
      }
      p_vkUnmapMemory(device, img_mem);
      p_vkDestroyPipeline(device, var_pipe, NULL);
      p_vkDestroyShaderModule(device, var_fs_mod, NULL);
      p_vkDestroyShaderModule(device, var_vs_mod, NULL);
      p_vkDestroyPipelineLayout(device, var_playout, NULL);
      p_vkDestroyBuffer(device, var_buf, NULL);
      p_vkFreeMemory(device, var_mem, NULL);
      if (variant_bind_dset) {
         p_vkDestroySampler(device, var_sampler, NULL);
         p_vkDestroyImageView(device, var_tex_view, NULL);
         p_vkDestroyImage(device, var_tex_image, NULL);
         p_vkFreeMemory(device, var_tex_mem, NULL);
         p_vkDestroyDescriptorPool(device, var_pool, NULL);
         p_vkDestroyDescriptorSetLayout(device, var_dsl, NULL);
      }
      total_usc_bytes += var_usc_bytes;
      if (!var_pixel_pass)
         return 1;
   }

   CHECK_VK(p_vkQueueWaitIdle(queue));

   p_vkDestroyFence(device, fence, NULL);
   p_vkDestroyCommandPool(device, cpool, NULL);
   p_vkDestroyFramebuffer(device, fb, NULL);
   p_vkDestroyRenderPass(device, rpass, NULL);
   p_vkDestroyImageView(device, iview, NULL);
   p_vkDestroyImage(device, image, NULL);
   p_vkFreeMemory(device, img_mem, NULL);
   p_vkDestroyDevice(device, NULL);
   p_vkDestroyInstance(instance, NULL);
   dlclose(vk_lib);

   printf("\nPASS: vk_volcanic_3d_smoke (mode=%s, %ux%u, total_usc_bytes=%zu, "
          "verify_pixels=%u)\n",
          mode,
          width,
          height,
          total_usc_bytes,
          (unsigned)verify_pixels);
   return 0;
}
