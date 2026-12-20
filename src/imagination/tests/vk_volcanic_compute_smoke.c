/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 *
 * Standalone ARM64 PowerVR Volcanic Vulkan Compute Smoke Binary.
 *
 * Exercises two spirv-val verified 128-wide Volcanic compute shaders:
 *   1. iadd_sg: buf.data[i] = (i + 1u) + gl_SubgroupID   (iadd32 + subgroup_id + SSBO store)
 *   2. fma32:   buf.data[i] = fma(x, 2.0, x + 1.0)       (SSBO load + fadd32 + fma32 + SSBO store)
 *
 * Runs both offline under libpowervr_noop_drm_shim.so and directly on live
 * PowerVR Volcanic silicon (/dev/dri/renderD128) via either libvulkan.so.1
 * (VK_DRIVER_FILES / VK_ICD_FILENAMES) or direct ICD (--icd <libvulkan_pvr.so>).
 */

#include <dlfcn.h>
#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

/*
 * spirv-val (--target-env vulkan1.2) verified GLSL 450 compute shader:
 *   #extension GL_KHR_shader_subgroup_basic : require
 *   layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
 *   layout(set = 0, binding = 0) buffer Buf { uint data[]; } buf;
 *   void main() { uint i = gl_GlobalInvocationID.x; buf.data[i] = (i + 1u) + gl_SubgroupID; }
 */
static const uint32_t volcanic_comp_iadd_sg_spv[241] = {
   0x07230203u, 0x00010500u, 0x0008000bu, 0x00000021u, 0x00000000u, 0x00020011u,
   0x00000001u, 0x00020011u, 0x0000003du, 0x0006000bu, 0x00000001u, 0x4c534c47u,
   0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
   0x0008000fu, 0x00000005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000bu,
   0x00000013u, 0x0000001au, 0x00060010u, 0x00000004u, 0x00000011u, 0x00000080u,
   0x00000001u, 0x00000001u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00090004u,
   0x4b5f4c47u, 0x735f5248u, 0x65646168u, 0x75735f72u, 0x6f726762u, 0x625f7075u,
   0x63697361u, 0x00000000u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u,
   0x00030005u, 0x00000008u, 0x00000069u, 0x00080005u, 0x0000000bu, 0x475f6c67u,
   0x61626f6cu, 0x766e496cu, 0x7461636fu, 0x496e6f69u, 0x00000044u, 0x00030005u,
   0x00000011u, 0x00667542u, 0x00050006u, 0x00000011u, 0x00000000u, 0x61746164u,
   0x00000000u, 0x00030005u, 0x00000013u, 0x00667562u, 0x00060005u, 0x0000001au,
   0x535f6c67u, 0x72676275u, 0x4970756fu, 0x00000044u, 0x00040047u, 0x0000000bu,
   0x0000000bu, 0x0000001cu, 0x00040047u, 0x00000010u, 0x00000006u, 0x00000004u,
   0x00030047u, 0x00000011u, 0x00000002u, 0x00050048u, 0x00000011u, 0x00000000u,
   0x00000023u, 0x00000000u, 0x00040047u, 0x00000013u, 0x00000021u, 0x00000000u,
   0x00040047u, 0x00000013u, 0x00000022u, 0x00000000u, 0x00040047u, 0x0000001au,
   0x0000000bu, 0x00000028u, 0x00040047u, 0x00000020u, 0x0000000bu, 0x00000019u,
   0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00040015u,
   0x00000006u, 0x00000020u, 0x00000000u, 0x00040020u, 0x00000007u, 0x00000007u,
   0x00000006u, 0x00040017u, 0x00000009u, 0x00000006u, 0x00000003u, 0x00040020u,
   0x0000000au, 0x00000001u, 0x00000009u, 0x0004003bu, 0x0000000au, 0x0000000bu,
   0x00000001u, 0x0004002bu, 0x00000006u, 0x0000000cu, 0x00000000u, 0x00040020u,
   0x0000000du, 0x00000001u, 0x00000006u, 0x0003001du, 0x00000010u, 0x00000006u,
   0x0003001eu, 0x00000011u, 0x00000010u, 0x00040020u, 0x00000012u, 0x0000000cu,
   0x00000011u, 0x0004003bu, 0x00000012u, 0x00000013u, 0x0000000cu, 0x00040015u,
   0x00000014u, 0x00000020u, 0x00000001u, 0x0004002bu, 0x00000014u, 0x00000015u,
   0x00000000u, 0x0004002bu, 0x00000006u, 0x00000018u, 0x00000001u, 0x0004003bu,
   0x0000000du, 0x0000001au, 0x00000001u, 0x00040020u, 0x0000001du, 0x0000000cu,
   0x00000006u, 0x0004002bu, 0x00000006u, 0x0000001fu, 0x00000080u, 0x0006002cu,
   0x00000009u, 0x00000020u, 0x0000001fu, 0x00000018u, 0x00000018u, 0x00050036u,
   0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u,
   0x0004003bu, 0x00000007u, 0x00000008u, 0x00000007u, 0x00050041u, 0x0000000du,
   0x0000000eu, 0x0000000bu, 0x0000000cu, 0x0004003du, 0x00000006u, 0x0000000fu,
   0x0000000eu, 0x0003003eu, 0x00000008u, 0x0000000fu, 0x0004003du, 0x00000006u,
   0x00000016u, 0x00000008u, 0x0004003du, 0x00000006u, 0x00000017u, 0x00000008u,
   0x00050080u, 0x00000006u, 0x00000019u, 0x00000017u, 0x00000018u, 0x0004003du,
   0x00000006u, 0x0000001bu, 0x0000001au, 0x00050080u, 0x00000006u, 0x0000001cu,
   0x00000019u, 0x0000001bu, 0x00060041u, 0x0000001du, 0x0000001eu, 0x00000013u,
   0x00000015u, 0x00000016u, 0x0003003eu, 0x0000001eu, 0x0000001cu, 0x000100fdu,
   0x00010038u,
};

/*
 * spirv-val (--target-env vulkan1.2) verified GLSL 450 compute shader:
 *   layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
 *   layout(set = 0, binding = 0) buffer Buf { float data[]; } buf;
 *   void main() { uint i = gl_GlobalInvocationID.x; float x = buf.data[i]; buf.data[i] = fma(x, 2.0, x + 1.0); }
 */
static const uint32_t volcanic_comp_fma32_spv[257] = {
   0x07230203u, 0x00010500u, 0x0008000bu, 0x00000028u, 0x00000000u, 0x00020011u,
   0x00000001u, 0x0006000bu, 0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu,
   0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0007000fu, 0x00000005u,
   0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000bu, 0x00000016u, 0x00060010u,
   0x00000004u, 0x00000011u, 0x00000080u, 0x00000001u, 0x00000001u, 0x00030003u,
   0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u,
   0x00030005u, 0x00000008u, 0x00000069u, 0x00080005u, 0x0000000bu, 0x475f6c67u,
   0x61626f6cu, 0x766e496cu, 0x7461636fu, 0x496e6f69u, 0x00000044u, 0x00030005u,
   0x00000012u, 0x00000078u, 0x00030005u, 0x00000014u, 0x00667542u, 0x00050006u,
   0x00000014u, 0x00000000u, 0x61746164u, 0x00000000u, 0x00030005u, 0x00000016u,
   0x00667562u, 0x00040047u, 0x0000000bu, 0x0000000bu, 0x0000001cu, 0x00040047u,
   0x00000013u, 0x00000006u, 0x00000004u, 0x00030047u, 0x00000014u, 0x00000002u,
   0x00050048u, 0x00000014u, 0x00000000u, 0x00000023u, 0x00000000u, 0x00040047u,
   0x00000016u, 0x00000021u, 0x00000000u, 0x00040047u, 0x00000016u, 0x00000022u,
   0x00000000u, 0x00040047u, 0x00000027u, 0x0000000bu, 0x00000019u, 0x00020013u,
   0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00040015u, 0x00000006u,
   0x00000020u, 0x00000000u, 0x00040020u, 0x00000007u, 0x00000007u, 0x00000006u,
   0x00040017u, 0x00000009u, 0x00000006u, 0x00000003u, 0x00040020u, 0x0000000au,
   0x00000001u, 0x00000009u, 0x0004003bu, 0x0000000au, 0x0000000bu, 0x00000001u,
   0x0004002bu, 0x00000006u, 0x0000000cu, 0x00000000u, 0x00040020u, 0x0000000du,
   0x00000001u, 0x00000006u, 0x00030016u, 0x00000010u, 0x00000020u, 0x00040020u,
   0x00000011u, 0x00000007u, 0x00000010u, 0x0003001du, 0x00000013u, 0x00000010u,
   0x0003001eu, 0x00000014u, 0x00000013u, 0x00040020u, 0x00000015u, 0x0000000cu,
   0x00000014u, 0x0004003bu, 0x00000015u, 0x00000016u, 0x0000000cu, 0x00040015u,
   0x00000017u, 0x00000020u, 0x00000001u, 0x0004002bu, 0x00000017u, 0x00000018u,
   0x00000000u, 0x00040020u, 0x0000001au, 0x0000000cu, 0x00000010u, 0x0004002bu,
   0x00000010u, 0x0000001fu, 0x40000000u, 0x0004002bu, 0x00000010u, 0x00000021u,
   0x3f800000u, 0x0004002bu, 0x00000006u, 0x00000025u, 0x00000080u, 0x0004002bu,
   0x00000006u, 0x00000026u, 0x00000001u, 0x0006002cu, 0x00000009u, 0x00000027u,
   0x00000025u, 0x00000026u, 0x00000026u, 0x00050036u, 0x00000002u, 0x00000004u,
   0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003bu, 0x00000007u,
   0x00000008u, 0x00000007u, 0x0004003bu, 0x00000011u, 0x00000012u, 0x00000007u,
   0x00050041u, 0x0000000du, 0x0000000eu, 0x0000000bu, 0x0000000cu, 0x0004003du,
   0x00000006u, 0x0000000fu, 0x0000000eu, 0x0003003eu, 0x00000008u, 0x0000000fu,
   0x0004003du, 0x00000006u, 0x00000019u, 0x00000008u, 0x00060041u, 0x0000001au,
   0x0000001bu, 0x00000016u, 0x00000018u, 0x00000019u, 0x0004003du, 0x00000010u,
   0x0000001cu, 0x0000001bu, 0x0003003eu, 0x00000012u, 0x0000001cu, 0x0004003du,
   0x00000006u, 0x0000001du, 0x00000008u, 0x0004003du, 0x00000010u, 0x0000001eu,
   0x00000012u, 0x0004003du, 0x00000010u, 0x00000020u, 0x00000012u, 0x00050081u,
   0x00000010u, 0x00000022u, 0x00000020u, 0x00000021u, 0x0008000cu, 0x00000010u,
   0x00000023u, 0x00000001u, 0x00000032u, 0x0000001eu, 0x0000001fu, 0x00000022u,
   0x00060041u, 0x0000001au, 0x00000024u, 0x00000016u, 0x00000018u, 0x0000001du,
   0x0003003eu, 0x00000024u, 0x00000023u, 0x000100fdu, 0x00010038u,
};

#include "vk_volcanic_compute_spill_spv.h"
#include "vk_volcanic_compute_tiled_spv.h"
#include "vk_volcanic_compute_tickets_spv.h"

static const uint32_t volcanic_comp_cs_shmem_4k_spv[452] = {
   0x07230203u, 0x00010500u, 0x0008000bu, 0x0000004au, 0x00000000u, 0x00020011u,
   0x00000001u, 0x0006000bu, 0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu,
   0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x000a000fu, 0x00000005u,
   0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000au, 0x0000000fu, 0x00000016u,
   0x00000037u, 0x0000003au, 0x00060010u, 0x00000004u, 0x00000011u, 0x00000080u,
   0x00000001u, 0x00000001u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u,
   0x00000004u, 0x6e69616du, 0x00000000u, 0x00030005u, 0x00000008u, 0x0000006cu,
   0x00080005u, 0x0000000au, 0x4c5f6c67u, 0x6c61636fu, 0x6f766e49u, 0x69746163u,
   0x6e496e6fu, 0x00786564u, 0x00030005u, 0x0000000cu, 0x00000077u, 0x00060005u,
   0x0000000fu, 0x575f6c67u, 0x476b726fu, 0x70756f72u, 0x00004449u, 0x00040005u,
   0x00000016u, 0x656c6974u, 0x00000000u, 0x00040005u, 0x0000002fu, 0x72656570u,
   0x00000000u, 0x00030005u, 0x00000035u, 0x00667542u, 0x00050006u, 0x00000035u,
   0x00000000u, 0x61746164u, 0x00000000u, 0x00030005u, 0x00000037u, 0x00667562u,
   0x00080005u, 0x0000003au, 0x475f6c67u, 0x61626f6cu, 0x766e496cu, 0x7461636fu,
   0x496e6f69u, 0x00000044u, 0x00040047u, 0x0000000au, 0x0000000bu, 0x0000001du,
   0x00040047u, 0x0000000fu, 0x0000000bu, 0x0000001au, 0x00040047u, 0x00000034u,
   0x00000006u, 0x00000004u, 0x00030047u, 0x00000035u, 0x00000002u, 0x00050048u,
   0x00000035u, 0x00000000u, 0x00000023u, 0x00000000u, 0x00040047u, 0x00000037u,
   0x00000021u, 0x00000000u, 0x00040047u, 0x00000037u, 0x00000022u, 0x00000000u,
   0x00040047u, 0x0000003au, 0x0000000bu, 0x0000001cu, 0x00040047u, 0x00000049u,
   0x0000000bu, 0x00000019u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u,
   0x00000002u, 0x00040015u, 0x00000006u, 0x00000020u, 0x00000000u, 0x00040020u,
   0x00000007u, 0x00000007u, 0x00000006u, 0x00040020u, 0x00000009u, 0x00000001u,
   0x00000006u, 0x0004003bu, 0x00000009u, 0x0000000au, 0x00000001u, 0x00040017u,
   0x0000000du, 0x00000006u, 0x00000003u, 0x00040020u, 0x0000000eu, 0x00000001u,
   0x0000000du, 0x0004003bu, 0x0000000eu, 0x0000000fu, 0x00000001u, 0x0004002bu,
   0x00000006u, 0x00000010u, 0x00000000u, 0x0004002bu, 0x00000006u, 0x00000013u,
   0x00000400u, 0x0004001cu, 0x00000014u, 0x00000006u, 0x00000013u, 0x00040020u,
   0x00000015u, 0x00000004u, 0x00000014u, 0x0004003bu, 0x00000015u, 0x00000016u,
   0x00000004u, 0x0004002bu, 0x00000006u, 0x00000018u, 0x00000008u, 0x0004002bu,
   0x00000006u, 0x0000001bu, 0x000003e8u, 0x0004002bu, 0x00000006u, 0x0000001eu,
   0x00000001u, 0x00040020u, 0x00000022u, 0x00000004u, 0x00000006u, 0x0004002bu,
   0x00000006u, 0x00000026u, 0x00000007u, 0x0004002bu, 0x00000006u, 0x00000029u,
   0x00000003u, 0x0004002bu, 0x00000006u, 0x0000002du, 0x00000002u, 0x0004002bu,
   0x00000006u, 0x0000002eu, 0x00000108u, 0x0004002bu, 0x00000006u, 0x00000031u,
   0x00000005u, 0x0003001du, 0x00000034u, 0x00000006u, 0x0003001eu, 0x00000035u,
   0x00000034u, 0x00040020u, 0x00000036u, 0x0000000cu, 0x00000035u, 0x0004003bu,
   0x00000036u, 0x00000037u, 0x0000000cu, 0x00040015u, 0x00000038u, 0x00000020u,
   0x00000001u, 0x0004002bu, 0x00000038u, 0x00000039u, 0x00000000u, 0x0004003bu,
   0x0000000eu, 0x0000003au, 0x00000001u, 0x00040020u, 0x00000046u, 0x0000000cu,
   0x00000006u, 0x0004002bu, 0x00000006u, 0x00000048u, 0x00000080u, 0x0006002cu,
   0x0000000du, 0x00000049u, 0x00000048u, 0x0000001eu, 0x0000001eu, 0x00050036u,
   0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u,
   0x0004003bu, 0x00000007u, 0x00000008u, 0x00000007u, 0x0004003bu, 0x00000007u,
   0x0000000cu, 0x00000007u, 0x0004003bu, 0x00000007u, 0x0000002fu, 0x00000007u,
   0x0004003du, 0x00000006u, 0x0000000bu, 0x0000000au, 0x0003003eu, 0x00000008u,
   0x0000000bu, 0x00050041u, 0x00000009u, 0x00000011u, 0x0000000fu, 0x00000010u,
   0x0004003du, 0x00000006u, 0x00000012u, 0x00000011u, 0x0003003eu, 0x0000000cu,
   0x00000012u, 0x0004003du, 0x00000006u, 0x00000017u, 0x00000008u, 0x00050084u,
   0x00000006u, 0x00000019u, 0x00000017u, 0x00000018u, 0x0004003du, 0x00000006u,
   0x0000001au, 0x0000000cu, 0x00050084u, 0x00000006u, 0x0000001cu, 0x0000001au,
   0x0000001bu, 0x0004003du, 0x00000006u, 0x0000001du, 0x00000008u, 0x000500c6u,
   0x00000006u, 0x0000001fu, 0x0000001du, 0x0000001eu, 0x00050080u, 0x00000006u,
   0x00000020u, 0x0000001cu, 0x0000001fu, 0x00050080u, 0x00000006u, 0x00000021u,
   0x00000020u, 0x0000001eu, 0x00050041u, 0x00000022u, 0x00000023u, 0x00000016u,
   0x00000019u, 0x0003003eu, 0x00000023u, 0x00000021u, 0x0004003du, 0x00000006u,
   0x00000024u, 0x00000008u, 0x00050084u, 0x00000006u, 0x00000025u, 0x00000024u,
   0x00000018u, 0x00050080u, 0x00000006u, 0x00000027u, 0x00000025u, 0x00000026u,
   0x0004003du, 0x00000006u, 0x00000028u, 0x00000008u, 0x000500c6u, 0x00000006u,
   0x0000002au, 0x00000028u, 0x00000029u, 0x00050080u, 0x00000006u, 0x0000002bu,
   0x0000002au, 0x00000026u, 0x00050041u, 0x00000022u, 0x0000002cu, 0x00000016u,
   0x00000027u, 0x0003003eu, 0x0000002cu, 0x0000002bu, 0x000400e0u, 0x0000002du,
   0x0000002du, 0x0000002eu, 0x0004003du, 0x00000006u, 0x00000030u, 0x00000008u,
   0x000500c6u, 0x00000006u, 0x00000032u, 0x00000030u, 0x00000031u, 0x00050084u,
   0x00000006u, 0x00000033u, 0x00000032u, 0x00000018u, 0x0003003eu, 0x0000002fu,
   0x00000033u, 0x00050041u, 0x00000009u, 0x0000003bu, 0x0000003au, 0x00000010u,
   0x0004003du, 0x00000006u, 0x0000003cu, 0x0000003bu, 0x0004003du, 0x00000006u,
   0x0000003du, 0x0000002fu, 0x00050041u, 0x00000022u, 0x0000003eu, 0x00000016u,
   0x0000003du, 0x0004003du, 0x00000006u, 0x0000003fu, 0x0000003eu, 0x0004003du,
   0x00000006u, 0x00000040u, 0x00000008u, 0x00050084u, 0x00000006u, 0x00000041u,
   0x00000040u, 0x00000018u, 0x00050080u, 0x00000006u, 0x00000042u, 0x00000041u,
   0x00000026u, 0x00050041u, 0x00000022u, 0x00000043u, 0x00000016u, 0x00000042u,
   0x0004003du, 0x00000006u, 0x00000044u, 0x00000043u, 0x00050080u, 0x00000006u,
   0x00000045u, 0x0000003fu, 0x00000044u, 0x00060041u, 0x00000046u, 0x00000047u,
   0x00000037u, 0x00000039u, 0x0000003cu, 0x0003003eu, 0x00000047u, 0x00000045u,
   0x000100fdu, 0x00010038u,
};

static const uint32_t volcanic_comp_global_shmem_6k_spv[455] = {
   0x07230203u, 0x00010500u, 0x0008000bu, 0x0000004bu, 0x00000000u, 0x00020011u,
   0x00000001u, 0x0006000bu, 0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu,
   0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x000a000fu, 0x00000005u,
   0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000au, 0x0000000fu, 0x00000016u,
   0x00000037u, 0x0000003au, 0x00060010u, 0x00000004u, 0x00000011u, 0x00000080u,
   0x00000001u, 0x00000001u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u,
   0x00000004u, 0x6e69616du, 0x00000000u, 0x00030005u, 0x00000008u, 0x0000006cu,
   0x00080005u, 0x0000000au, 0x4c5f6c67u, 0x6c61636fu, 0x6f766e49u, 0x69746163u,
   0x6e496e6fu, 0x00786564u, 0x00030005u, 0x0000000cu, 0x00000077u, 0x00060005u,
   0x0000000fu, 0x575f6c67u, 0x476b726fu, 0x70756f72u, 0x00004449u, 0x00030005u,
   0x00000016u, 0x00676962u, 0x00040005u, 0x0000002fu, 0x72656570u, 0x00000000u,
   0x00030005u, 0x00000035u, 0x00667542u, 0x00050006u, 0x00000035u, 0x00000000u,
   0x61746164u, 0x00000000u, 0x00030005u, 0x00000037u, 0x00667562u, 0x00080005u,
   0x0000003au, 0x475f6c67u, 0x61626f6cu, 0x766e496cu, 0x7461636fu, 0x496e6f69u,
   0x00000044u, 0x00040047u, 0x0000000au, 0x0000000bu, 0x0000001du, 0x00040047u,
   0x0000000fu, 0x0000000bu, 0x0000001au, 0x00040047u, 0x00000034u, 0x00000006u,
   0x00000004u, 0x00030047u, 0x00000035u, 0x00000002u, 0x00050048u, 0x00000035u,
   0x00000000u, 0x00000023u, 0x00000000u, 0x00040047u, 0x00000037u, 0x00000021u,
   0x00000000u, 0x00040047u, 0x00000037u, 0x00000022u, 0x00000000u, 0x00040047u,
   0x0000003au, 0x0000000bu, 0x0000001cu, 0x00040047u, 0x0000004au, 0x0000000bu,
   0x00000019u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u,
   0x00040015u, 0x00000006u, 0x00000020u, 0x00000000u, 0x00040020u, 0x00000007u,
   0x00000007u, 0x00000006u, 0x00040020u, 0x00000009u, 0x00000001u, 0x00000006u,
   0x0004003bu, 0x00000009u, 0x0000000au, 0x00000001u, 0x00040017u, 0x0000000du,
   0x00000006u, 0x00000003u, 0x00040020u, 0x0000000eu, 0x00000001u, 0x0000000du,
   0x0004003bu, 0x0000000eu, 0x0000000fu, 0x00000001u, 0x0004002bu, 0x00000006u,
   0x00000010u, 0x00000000u, 0x0004002bu, 0x00000006u, 0x00000013u, 0x00000600u,
   0x0004001cu, 0x00000014u, 0x00000006u, 0x00000013u, 0x00040020u, 0x00000015u,
   0x00000004u, 0x00000014u, 0x0004003bu, 0x00000015u, 0x00000016u, 0x00000004u,
   0x0004002bu, 0x00000006u, 0x00000018u, 0x0000000cu, 0x0004002bu, 0x00000006u,
   0x0000001bu, 0x000003e8u, 0x0004002bu, 0x00000006u, 0x0000001eu, 0x00000002u,
   0x0004002bu, 0x00000006u, 0x00000021u, 0x00000003u, 0x00040020u, 0x00000023u,
   0x00000004u, 0x00000006u, 0x0004002bu, 0x00000006u, 0x00000027u, 0x0000000bu,
   0x0004002bu, 0x00000006u, 0x0000002au, 0x00000006u, 0x0004002bu, 0x00000006u,
   0x0000002eu, 0x00000108u, 0x0004002bu, 0x00000006u, 0x00000031u, 0x00000004u,
   0x0003001du, 0x00000034u, 0x00000006u, 0x0003001eu, 0x00000035u, 0x00000034u,
   0x00040020u, 0x00000036u, 0x0000000cu, 0x00000035u, 0x0004003bu, 0x00000036u,
   0x00000037u, 0x0000000cu, 0x00040015u, 0x00000038u, 0x00000020u, 0x00000001u,
   0x0004002bu, 0x00000038u, 0x00000039u, 0x00000000u, 0x0004003bu, 0x0000000eu,
   0x0000003au, 0x00000001u, 0x00040020u, 0x00000046u, 0x0000000cu, 0x00000006u,
   0x0004002bu, 0x00000006u, 0x00000048u, 0x00000080u, 0x0004002bu, 0x00000006u,
   0x00000049u, 0x00000001u, 0x0006002cu, 0x0000000du, 0x0000004au, 0x00000048u,
   0x00000049u, 0x00000049u, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u,
   0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003bu, 0x00000007u, 0x00000008u,
   0x00000007u, 0x0004003bu, 0x00000007u, 0x0000000cu, 0x00000007u, 0x0004003bu,
   0x00000007u, 0x0000002fu, 0x00000007u, 0x0004003du, 0x00000006u, 0x0000000bu,
   0x0000000au, 0x0003003eu, 0x00000008u, 0x0000000bu, 0x00050041u, 0x00000009u,
   0x00000011u, 0x0000000fu, 0x00000010u, 0x0004003du, 0x00000006u, 0x00000012u,
   0x00000011u, 0x0003003eu, 0x0000000cu, 0x00000012u, 0x0004003du, 0x00000006u,
   0x00000017u, 0x00000008u, 0x00050084u, 0x00000006u, 0x00000019u, 0x00000017u,
   0x00000018u, 0x0004003du, 0x00000006u, 0x0000001au, 0x0000000cu, 0x00050084u,
   0x00000006u, 0x0000001cu, 0x0000001au, 0x0000001bu, 0x0004003du, 0x00000006u,
   0x0000001du, 0x00000008u, 0x000500c6u, 0x00000006u, 0x0000001fu, 0x0000001du,
   0x0000001eu, 0x00050080u, 0x00000006u, 0x00000020u, 0x0000001cu, 0x0000001fu,
   0x00050080u, 0x00000006u, 0x00000022u, 0x00000020u, 0x00000021u, 0x00050041u,
   0x00000023u, 0x00000024u, 0x00000016u, 0x00000019u, 0x0003003eu, 0x00000024u,
   0x00000022u, 0x0004003du, 0x00000006u, 0x00000025u, 0x00000008u, 0x00050084u,
   0x00000006u, 0x00000026u, 0x00000025u, 0x00000018u, 0x00050080u, 0x00000006u,
   0x00000028u, 0x00000026u, 0x00000027u, 0x0004003du, 0x00000006u, 0x00000029u,
   0x00000008u, 0x000500c6u, 0x00000006u, 0x0000002bu, 0x00000029u, 0x0000002au,
   0x00050080u, 0x00000006u, 0x0000002cu, 0x0000002bu, 0x00000027u, 0x00050041u,
   0x00000023u, 0x0000002du, 0x00000016u, 0x00000028u, 0x0003003eu, 0x0000002du,
   0x0000002cu, 0x000400e0u, 0x0000001eu, 0x0000001eu, 0x0000002eu, 0x0004003du,
   0x00000006u, 0x00000030u, 0x00000008u, 0x000500c6u, 0x00000006u, 0x00000032u,
   0x00000030u, 0x00000031u, 0x00050084u, 0x00000006u, 0x00000033u, 0x00000032u,
   0x00000018u, 0x0003003eu, 0x0000002fu, 0x00000033u, 0x00050041u, 0x00000009u,
   0x0000003bu, 0x0000003au, 0x00000010u, 0x0004003du, 0x00000006u, 0x0000003cu,
   0x0000003bu, 0x0004003du, 0x00000006u, 0x0000003du, 0x0000002fu, 0x00050041u,
   0x00000023u, 0x0000003eu, 0x00000016u, 0x0000003du, 0x0004003du, 0x00000006u,
   0x0000003fu, 0x0000003eu, 0x0004003du, 0x00000006u, 0x00000040u, 0x00000008u,
   0x00050084u, 0x00000006u, 0x00000041u, 0x00000040u, 0x00000018u, 0x00050080u,
   0x00000006u, 0x00000042u, 0x00000041u, 0x00000027u, 0x00050041u, 0x00000023u,
   0x00000043u, 0x00000016u, 0x00000042u, 0x0004003du, 0x00000006u, 0x00000044u,
   0x00000043u, 0x00050080u, 0x00000006u, 0x00000045u, 0x0000003fu, 0x00000044u,
   0x00060041u, 0x00000046u, 0x00000047u, 0x00000037u, 0x00000039u, 0x0000003cu,
   0x0003003eu, 0x00000047u, 0x00000045u, 0x000100fdu, 0x00010038u,
};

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

enum smoke_kernel_kind {
   SMOKE_KERNEL_IADD_SG = 0,
   SMOKE_KERNEL_FMA32,
   SMOKE_KERNEL_SPILL,
   SMOKE_KERNEL_TILED,
   SMOKE_KERNEL_TICKETS,
   SMOKE_KERNEL_UBO_PARTIAL_SPANS,
   SMOKE_KERNEL_CS_SHMEM_4K,
   SMOKE_KERNEL_GLOBAL_SHMEM_6K,
};

struct smoke_kernel {
   const char *name;
   const uint32_t *spv;
   size_t spv_bytes;
   enum smoke_kernel_kind kind;
   bool multi_ubo;
};

static uint32_t compute_spill_expected(uint32_t gid)
{
   uint32_t x = gid + 1U;
   uint32_t a = x;
   uint32_t b = x ^ 0x9e3779b9U;
   uint32_t c = x + 0x7f4a7c15U;
   uint32_t d = (x << 5U) ^ (x >> 3U);
   uint32_t v[76][4];
   for (unsigned i = 0; i < 76U; i++) {
      a = a * 1664525U + 1013904223U;
      b = b * 22695477U + 1U;
      c = c * 69069U + 5U;
      d = d * 1103515245U + 12345U;
      v[i][0] = a;
      v[i][1] = b;
      v[i][2] = c;
      v[i][3] = d;
   }
   uint32_t acc[4];
   if ((x & 1U) != 0U) {
      acc[0] = a + 7U;
      acc[1] = b ^ 0x55U;
      acc[2] = c + 11U;
      acc[3] = d ^ 0x33U;
   } else {
      acc[0] = a ^ 0x99U;
      acc[1] = b + 13U;
      acc[2] = c ^ 0x77U;
      acc[3] = d + 19U;
   }
   for (unsigned i = 76U; i-- > 0U;) {
      acc[0] += v[i][3];
      acc[1] += v[i][2];
      acc[2] += v[i][1];
      acc[3] += v[i][0];
   }
   uint32_t packed = (acc[0] & 0xffU) |
                     ((acc[1] & 0xffU) << 8U) |
                     ((acc[2] & 0xffU) << 16U) |
                     (((acc[3] >> 8U) & 0xffU) << 24U);
   return acc[0] ^ acc[1] ^ acc[2] ^ acc[3] ^ packed;
}

static uint32_t compute_tiled_expected(uint32_t gidx)
{
   uint32_t lid = gidx & 255U;
   uint32_t wg = gidx >> 8U;
   uint32_t sum = 32896U + wg * 768U;
   uint32_t minv = 1U + wg * 3U;
   uint32_t maxv = 256U + wg * 3U;
   float acc = (float)(((lid ^ 15U) & 255U) + 1U + wg * 3U) * 2.0f;
   for (int i = 0; i < 8; i++)
      acc = fmaf(acc, 0.5f, 1.0f + (float)i * 0.25f);
   float x = acc * 128.0f;
   float f = floorf(x);
   float diff = x - f;
   uint32_t fi = (uint32_t)f;
   uint32_t q = (diff > 0.5f || (diff == 0.5f && (fi & 1U))) ? fi + 1U : fi;
   return sum ^ (minv << 8U) ^ (maxv << 12U) ^ q;
}

static uint32_t compute_cs_shmem_4k_expected(uint32_t gidx)
{
   uint32_t l = gidx & 127U;
   uint32_t wg = gidx >> 7U;
   return (wg * 1000U + ((l ^ 5U) ^ 1U) + 1U) + ((l ^ 3U) + 7U);
}

static uint32_t compute_global_shmem_6k_expected(uint32_t gidx)
{
   uint32_t l = gidx & 127U;
   uint32_t wg = gidx >> 7U;
   return (wg * 1000U + ((l ^ 4U) ^ 2U) + 3U) + ((l ^ 6U) + 11U);
}

int main(int argc, char **argv)
{
   const char *icd_path = getenv("PVR_SMOKE_ICD_LIB");
   const char *shader_sel = "all";
   bool require_binary = false;
   bool verify_output = false;
   uint32_t workgroups = 1U;

   for (int i = 1; i < argc; i++) {
      if (strcmp(argv[i], "--icd") == 0 && i + 1 < argc) {
         icd_path = argv[++i];
      } else if (strcmp(argv[i], "--shader") == 0 && i + 1 < argc) {
         shader_sel = argv[++i];
      } else if (strcmp(argv[i], "--require-binary") == 0) {
         require_binary = true;
      } else if (strcmp(argv[i], "--verify-output") == 0) {
         verify_output = true;
      } else if (strcmp(argv[i], "--workgroups") == 0 && i + 1 < argc) {
         workgroups = (uint32_t)strtoul(argv[++i], NULL, 0);
         if (workgroups == 0U)
            workgroups = 1U;
      } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
         printf("Usage: %s [--icd <libvulkan_powervr_mesa.so>] "
                "[--shader all|iadd|fma|spill|tiled|tickets|ubo_spans|cs_shmem_4k|global_shmem_6k] "
                "[--workgroups N] [--require-binary] [--verify-output]\n",
                argv[0]);
         return 0;
      }
   }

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
      .pApplicationName = "vk_volcanic_compute_smoke",
      .apiVersion = VK_API_VERSION_1_2,
   };
   const VkInstanceCreateInfo inst_ci = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app_info,
   };

   VkInstance instance = VK_NULL_HANDLE;
   CHECK_VK(p_vkCreateInstance(&inst_ci, NULL, &instance));
   printf("vkCreateInstance: VK_SUCCESS\n");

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
   uint32_t subgroup_size = 0U;
   for (uint32_t i = 0; i < pd_count; i++) {
      VkPhysicalDeviceSubgroupProperties sg = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
      };
      VkPhysicalDeviceProperties2 props2 = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
         .pNext = &sg,
      };
      p_vkGetPhysicalDeviceProperties2(pdevs[i], &props2);
      printf("Device[%u]: %s (vendor=0x%04x, subgroupSize=%u, maxInvoc=%u)\n",
             i,
             props2.properties.deviceName,
             props2.properties.vendorID,
             sg.subgroupSize,
             props2.properties.limits.maxComputeWorkGroupInvocations);

      if (props2.properties.vendorID == 0x1010U ||
          strstr(props2.properties.deviceName, "PowerVR") != NULL) {
         pdev = pdevs[i];
         subgroup_size = sg.subgroupSize;
         break;
      }
   }
   if (pdev == VK_NULL_HANDLE) {
      fprintf(stderr, "FAIL: no PowerVR Volcanic physical device enumerated\n");
      return 1;
   }

   VkPhysicalDeviceMemoryProperties mem_props = { 0 };
   p_vkGetPhysicalDeviceMemoryProperties(pdev, &mem_props);
   uint32_t mem_type_idx = 0U;
   for (uint32_t i = 0; i < mem_props.memoryTypeCount; i++) {
      VkMemoryPropertyFlags flags = mem_props.memoryTypes[i].propertyFlags;
      if ((flags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
          (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
         mem_type_idx = i;
         break;
      }
   }

   const char *dev_exts[] = {
      VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME,
   };
   VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pep_feat = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR,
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
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue_ci,
      .enabledExtensionCount = 1,
      .ppEnabledExtensionNames = dev_exts,
   };

   VkDevice device = VK_NULL_HANDLE;
   CHECK_VK(p_vkCreateDevice(pdev, &dev_ci, NULL, &device));
   printf("vkCreateDevice: VK_SUCCESS (subgroupSize=%u, memType=%u)\n",
          subgroup_size,
          mem_type_idx);

   LOAD_DEV(vkDestroyDevice);
   LOAD_DEV(vkGetDeviceQueue);
   LOAD_DEV(vkCreateBuffer);
   LOAD_DEV(vkDestroyBuffer);
   LOAD_DEV(vkGetBufferMemoryRequirements);
   LOAD_DEV(vkAllocateMemory);
   LOAD_DEV(vkFreeMemory);
   LOAD_DEV(vkMapMemory);
   LOAD_DEV(vkUnmapMemory);
   LOAD_DEV(vkBindBufferMemory);
   LOAD_DEV(vkCreateDescriptorSetLayout);
   LOAD_DEV(vkDestroyDescriptorSetLayout);
   LOAD_DEV(vkCreateDescriptorPool);
   LOAD_DEV(vkDestroyDescriptorPool);
   LOAD_DEV(vkAllocateDescriptorSets);
   LOAD_DEV(vkUpdateDescriptorSets);
   LOAD_DEV(vkCreatePipelineLayout);
   LOAD_DEV(vkDestroyPipelineLayout);
   LOAD_DEV(vkCreateShaderModule);
   LOAD_DEV(vkDestroyShaderModule);
   LOAD_DEV(vkCreateComputePipelines);
   LOAD_DEV(vkDestroyPipeline);
   LOAD_DEV(vkCreateCommandPool);
   LOAD_DEV(vkDestroyCommandPool);
   LOAD_DEV(vkAllocateCommandBuffers);
   LOAD_DEV(vkBeginCommandBuffer);
   LOAD_DEV(vkEndCommandBuffer);
   LOAD_DEV(vkCmdBindPipeline);
   LOAD_DEV(vkCmdBindDescriptorSets);
   LOAD_DEV(vkCmdDispatch);
   LOAD_DEV(vkCmdPipelineBarrier);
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

   const uint32_t elem_count = workgroups * 128U;
   const VkDeviceSize buf_size =
      (VkDeviceSize)(workgroups * 256U) * sizeof(uint32_t) > 4096U
         ? (VkDeviceSize)(workgroups * 256U) * sizeof(uint32_t)
         : 4096U;

   VkBuffer buf = VK_NULL_HANDLE;
   const VkBufferCreateInfo buf_ci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = buf_size,
      .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
   };
   CHECK_VK(p_vkCreateBuffer(device, &buf_ci, NULL, &buf));

   VkMemoryRequirements buf_req = { 0 };
   p_vkGetBufferMemoryRequirements(device, buf, &buf_req);

   VkDeviceMemory buf_mem = VK_NULL_HANDLE;
   const VkMemoryAllocateInfo buf_alloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = buf_req.size,
      .memoryTypeIndex = mem_type_idx,
   };
   CHECK_VK(p_vkAllocateMemory(device, &buf_alloc, NULL, &buf_mem));
   CHECK_VK(p_vkBindBufferMemory(device, buf, buf_mem, 0));

   VkBuffer ubo_buf = VK_NULL_HANDLE;
   const VkBufferCreateInfo ubo_ci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 256U,
      .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
   };
   CHECK_VK(p_vkCreateBuffer(device, &ubo_ci, NULL, &ubo_buf));
   VkMemoryRequirements ubo_req = { 0 };
   p_vkGetBufferMemoryRequirements(device, ubo_buf, &ubo_req);
   VkDeviceMemory ubo_mem = VK_NULL_HANDLE;
   const VkMemoryAllocateInfo ubo_alloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = ubo_req.size,
      .memoryTypeIndex = mem_type_idx,
   };
   CHECK_VK(p_vkAllocateMemory(device, &ubo_alloc, NULL, &ubo_mem));
   CHECK_VK(p_vkBindBufferMemory(device, ubo_buf, ubo_mem, 0));
   {
      void *ubo_mapped = NULL;
      CHECK_VK(p_vkMapMemory(device, ubo_mem, 0, 256U, 0, &ubo_mapped));
      float params_init[8] = { 2.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
      memcpy(ubo_mapped, params_init, sizeof(params_init));
      p_vkUnmapMemory(device, ubo_mem);
   }

   const VkDescriptorSetLayoutBinding dsl_bindings[2] = {
      {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
      {
         .binding = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
   };
   const VkDescriptorSetLayoutCreateInfo dsl_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 2,
      .pBindings = dsl_bindings,
   };
   VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
   CHECK_VK(p_vkCreateDescriptorSetLayout(device, &dsl_ci, NULL, &dsl));

   const VkDescriptorPoolSize pool_sizes[2] = {
      { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1 },
      { .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1 },
   };
   const VkDescriptorPoolCreateInfo dpool_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1,
      .poolSizeCount = 2,
      .pPoolSizes = pool_sizes,
   };
   VkDescriptorPool dpool = VK_NULL_HANDLE;
   CHECK_VK(p_vkCreateDescriptorPool(device, &dpool_ci, NULL, &dpool));

   const VkDescriptorSetAllocateInfo ds_alloc = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = dpool,
      .descriptorSetCount = 1,
      .pSetLayouts = &dsl,
   };
   VkDescriptorSet dset = VK_NULL_HANDLE;
   CHECK_VK(p_vkAllocateDescriptorSets(device, &ds_alloc, &dset));

   const VkDescriptorBufferInfo dbi = {
      .buffer = buf,
      .offset = 0,
      .range = buf_size,
   };
   const VkDescriptorBufferInfo ubo_dbi = {
      .buffer = ubo_buf,
      .offset = 0,
      .range = 32U,
   };
   const VkWriteDescriptorSet wds[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = dset,
         .dstBinding = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .pBufferInfo = &dbi,
      },
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = dset,
         .dstBinding = 1,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .pBufferInfo = &ubo_dbi,
      },
   };
   p_vkUpdateDescriptorSets(device, 2, wds, 0, NULL);

   const VkPipelineLayoutCreateInfo pl_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &dsl,
   };
   VkPipelineLayout playout = VK_NULL_HANDLE;
   CHECK_VK(p_vkCreatePipelineLayout(device, &pl_ci, NULL, &playout));

   VkDescriptorSetLayoutBinding multi_dsl_bindings[19] = { 0 };
   multi_dsl_bindings[0] = (VkDescriptorSetLayoutBinding){
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   for (uint32_t b = 1U; b <= 18U; b++) {
      multi_dsl_bindings[b] = (VkDescriptorSetLayoutBinding){
         .binding = b,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      };
   }
   const VkDescriptorSetLayoutCreateInfo multi_dsl_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 19,
      .pBindings = multi_dsl_bindings,
   };
   VkDescriptorSetLayout multi_dsl = VK_NULL_HANDLE;
   CHECK_VK(p_vkCreateDescriptorSetLayout(device, &multi_dsl_ci, NULL, &multi_dsl));

   const VkDescriptorPoolSize multi_pool_sizes[2] = {
      { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1 },
      { .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 18 },
   };
   const VkDescriptorPoolCreateInfo multi_dpool_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1,
      .poolSizeCount = 2,
      .pPoolSizes = multi_pool_sizes,
   };
   VkDescriptorPool multi_dpool = VK_NULL_HANDLE;
   CHECK_VK(p_vkCreateDescriptorPool(device, &multi_dpool_ci, NULL, &multi_dpool));

   const VkDescriptorSetAllocateInfo multi_ds_alloc = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = multi_dpool,
      .descriptorSetCount = 1,
      .pSetLayouts = &multi_dsl,
   };
   VkDescriptorSet multi_dset = VK_NULL_HANDLE;
   CHECK_VK(p_vkAllocateDescriptorSets(device, &multi_ds_alloc, &multi_dset));

   const VkDescriptorBufferInfo partial_ubo_dbi = {
      .buffer = ubo_buf,
      .offset = 0,
      .range = 8U,
   };
   VkWriteDescriptorSet multi_wds[19] = { 0 };
   multi_wds[0] = (VkWriteDescriptorSet){
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = multi_dset,
      .dstBinding = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .pBufferInfo = &dbi,
   };
   for (uint32_t b = 1U; b <= 18U; b++) {
      multi_wds[b] = (VkWriteDescriptorSet){
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = multi_dset,
         .dstBinding = b,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .pBufferInfo = &partial_ubo_dbi,
      };
   }
   p_vkUpdateDescriptorSets(device, 19, multi_wds, 0, NULL);

   const VkPipelineLayoutCreateInfo multi_pl_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &multi_dsl,
   };
   VkPipelineLayout multi_playout = VK_NULL_HANDLE;
   CHECK_VK(p_vkCreatePipelineLayout(device, &multi_pl_ci, NULL, &multi_playout));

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

   const VkFenceCreateInfo fence_ci = {
      .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
   };
   VkFence fence = VK_NULL_HANDLE;
   CHECK_VK(p_vkCreateFence(device, &fence_ci, NULL, &fence));

   const struct smoke_kernel kernels[] = {
      {
         .name = "iadd_sg",
         .spv = volcanic_comp_iadd_sg_spv,
         .spv_bytes = sizeof(volcanic_comp_iadd_sg_spv),
         .kind = SMOKE_KERNEL_IADD_SG,
      },
      {
         .name = "fma32",
         .spv = volcanic_comp_fma32_spv,
         .spv_bytes = sizeof(volcanic_comp_fma32_spv),
         .kind = SMOKE_KERNEL_FMA32,
      },
      {
         .name = "spill_vec4_phi",
         .spv = volcanic_comp_spill_spv,
         .spv_bytes = sizeof(volcanic_comp_spill_spv),
         .kind = SMOKE_KERNEL_SPILL,
      },
      {
         .name = "tiled_fma_shmem",
         .spv = volcanic_comp_tiled_spv,
         .spv_bytes = sizeof(volcanic_comp_tiled_spv),
         .kind = SMOKE_KERNEL_TILED,
      },
      {
         .name = "tickets",
         .spv = volcanic_comp_tickets_spv,
         .spv_bytes = sizeof(volcanic_comp_tickets_spv),
         .kind = SMOKE_KERNEL_TICKETS,
      },
      {
         .name = "ubo_partial_spans",
         .spv = volcanic_comp_ubo_partial_spans_spv,
         .spv_bytes = sizeof(volcanic_comp_ubo_partial_spans_spv),
         .kind = SMOKE_KERNEL_UBO_PARTIAL_SPANS,
         .multi_ubo = true,
      },
      {
         .name = "cs_shmem_4k",
         .spv = volcanic_comp_cs_shmem_4k_spv,
         .spv_bytes = sizeof(volcanic_comp_cs_shmem_4k_spv),
         .kind = SMOKE_KERNEL_CS_SHMEM_4K,
      },
      {
         .name = "global_shmem_6k",
         .spv = volcanic_comp_global_shmem_6k_spv,
         .spv_bytes = sizeof(volcanic_comp_global_shmem_6k_spv),
         .kind = SMOKE_KERNEL_GLOBAL_SHMEM_6K,
      },
   };

   size_t total_usc_bytes = 0U;
   uint32_t kernels_run = 0U;

   for (size_t k = 0; k < sizeof(kernels) / sizeof(kernels[0]); k++) {
      if (strcmp(shader_sel, "all") != 0 &&
          ((strcmp(shader_sel, "iadd") == 0 && kernels[k].kind != SMOKE_KERNEL_IADD_SG) ||
           (strcmp(shader_sel, "fma") == 0 && kernels[k].kind != SMOKE_KERNEL_FMA32) ||
           (strcmp(shader_sel, "spill") == 0 && kernels[k].kind != SMOKE_KERNEL_SPILL) ||
           (strcmp(shader_sel, "tiled") == 0 && kernels[k].kind != SMOKE_KERNEL_TILED) ||
           (strcmp(shader_sel, "tickets") == 0 && kernels[k].kind != SMOKE_KERNEL_TICKETS) ||
           (strcmp(shader_sel, "ubo_spans") == 0 &&
            kernels[k].kind != SMOKE_KERNEL_UBO_PARTIAL_SPANS) ||
           (strcmp(shader_sel, "cs_shmem_4k") == 0 &&
            kernels[k].kind != SMOKE_KERNEL_CS_SHMEM_4K) ||
           (strcmp(shader_sel, "global_shmem_6k") == 0 &&
            kernels[k].kind != SMOKE_KERNEL_GLOBAL_SHMEM_6K))) {
         continue;
      }

      printf("\n--- Kernel[%zu]: %s ---\n", k, kernels[k].name);

      const uint32_t buf_elems = (uint32_t)(buf_size / sizeof(uint32_t));
      void *mapped = NULL;
      CHECK_VK(p_vkMapMemory(device, buf_mem, 0, buf_size, 0, &mapped));
      if (kernels[k].kind == SMOKE_KERNEL_FMA32) {
         float *f_buf = (float *)mapped;
         for (uint32_t i = 0; i < buf_elems; i++)
            f_buf[i] = (float)i;
      } else if (kernels[k].kind == SMOKE_KERNEL_SPILL) {
         uint32_t *u_buf = (uint32_t *)mapped;
         for (uint32_t i = 0; i < buf_elems; i++)
            u_buf[i] = i + 1U;
      } else {
         uint32_t *u_buf = (uint32_t *)mapped;
         for (uint32_t i = 0; i < buf_elems; i++)
            u_buf[i] = 0xdeadbeefU;
      }
      p_vkUnmapMemory(device, buf_mem);

      VkShaderModule comp_mod = VK_NULL_HANDLE;
      const VkShaderModuleCreateInfo comp_sm_ci = {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = kernels[k].spv_bytes,
         .pCode = kernels[k].spv,
      };
      CHECK_VK(p_vkCreateShaderModule(device, &comp_sm_ci, NULL, &comp_mod));

      const VkComputePipelineCreateInfo cp_ci = {
         .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
         .flags = VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR |
                  VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR,
         .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = comp_mod,
            .pName = "main",
         },
         .layout = kernels[k].multi_ubo ? multi_playout : playout,
      };
      VkPipeline comp_pipe = VK_NULL_HANDLE;
      CHECK_VK(p_vkCreateComputePipelines(
         device, VK_NULL_HANDLE, 1, &cp_ci, NULL, &comp_pipe));
      printf("vkCreateComputePipelines(%s): VK_SUCCESS\n", kernels[k].name);

      size_t usc_binary_bytes = 0U;
      if (p_vkGetPipelineExecutablePropertiesKHR &&
          p_vkGetPipelineExecutableStatisticsKHR &&
          p_vkGetPipelineExecutableInternalRepresentationsKHR) {
         const VkPipelineInfoKHR pinfo = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR,
            .pipeline = comp_pipe,
         };
         uint32_t exe_count = 0U;
         CHECK_VK(p_vkGetPipelineExecutablePropertiesKHR(
            device, &pinfo, &exe_count, NULL));
         VkPipelineExecutablePropertiesKHR exe_props[4] = { 0 };
         if (exe_count > 4U)
            exe_count = 4U;
         for (uint32_t i = 0; i < exe_count; i++) {
            exe_props[i].sType =
               VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR;
         }
         CHECK_VK(p_vkGetPipelineExecutablePropertiesKHR(
            device, &pinfo, &exe_count, exe_props));
         for (uint32_t i = 0; i < exe_count; i++) {
            printf("Executable[%u]: name=%s subgroupSize=%u\n",
                   i,
                   exe_props[i].name,
                   exe_props[i].subgroupSize);
         }

         const VkPipelineExecutableInfoKHR einfo = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR,
            .pipeline = comp_pipe,
            .executableIndex = 0U,
         };
         uint32_t stat_count = 0U;
         CHECK_VK(p_vkGetPipelineExecutableStatisticsKHR(
            device, &einfo, &stat_count, NULL));
         VkPipelineExecutableStatisticKHR stats[16] = { 0 };
         if (stat_count > 16U)
            stat_count = 16U;
         for (uint32_t i = 0; i < stat_count; i++) {
            stats[i].sType =
               VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR;
         }
         CHECK_VK(p_vkGetPipelineExecutableStatisticsKHR(
            device, &einfo, &stat_count, stats));
         for (uint32_t i = 0; i < stat_count; i++) {
            printf("  Stat: %s = %" PRIu64 "\n",
                   stats[i].name,
                   stats[i].value.u64);
         }

         uint32_t ir_count = 0U;
         CHECK_VK(p_vkGetPipelineExecutableInternalRepresentationsKHR(
            device, &einfo, &ir_count, NULL));
         VkPipelineExecutableInternalRepresentationKHR irs[8] = { 0 };
         if (ir_count > 8U)
            ir_count = 8U;
         for (uint32_t i = 0; i < ir_count; i++) {
            irs[i].sType =
               VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR;
         }
         CHECK_VK(p_vkGetPipelineExecutableInternalRepresentationsKHR(
            device, &einfo, &ir_count, irs));
         for (uint32_t i = 0; i < ir_count; i++) {
            if (strcmp(irs[i].name, "Volcanic USC Binary") == 0 &&
                irs[i].dataSize > 0U) {
               uint8_t *bin = calloc(1U, irs[i].dataSize);
               irs[i].pData = bin;
               CHECK_VK(p_vkGetPipelineExecutableInternalRepresentationsKHR(
                  device, &einfo, &ir_count, irs));
               usc_binary_bytes = irs[i].dataSize;
               total_usc_bytes += usc_binary_bytes;
               printf("Volcanic USC Binary (%s): %zu bytes (%zu dwords)\n",
                      kernels[k].name,
                      usc_binary_bytes,
                      usc_binary_bytes / 4U);
               const uint32_t *dw = (const uint32_t *)bin;
               size_t dump_words = usc_binary_bytes / 4U;
               if (dump_words > 256U)
                  dump_words = 64U;
               for (size_t w = 0; w < dump_words; w++) {
                  if ((w % 8U) == 0U)
                     printf("  [%04zx]:", w * 4U);
                  printf(" %08x", dw[w]);
                  if (((w + 1U) % 8U) == 0U || w + 1U == dump_words)
                     printf("\n");
               }
               if (usc_binary_bytes / 4U > 256U) {
                  printf("  ... (%zu more dwords omitted)\n",
                         usc_binary_bytes / 4U - dump_words);
               }
               free(bin);
            }
         }
      }

      if (require_binary && usc_binary_bytes == 0U) {
         fprintf(stderr,
                 "FAIL: --require-binary set but %s Volcanic USC binary is 0 bytes\n",
                 kernels[k].name);
         return 1;
      }

      const VkCommandBufferBeginInfo begin_info = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
         .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
      };
      CHECK_VK(p_vkBeginCommandBuffer(cmd, &begin_info));
      p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
      p_vkCmdBindDescriptorSets(cmd,
                                VK_PIPELINE_BIND_POINT_COMPUTE,
                                kernels[k].multi_ubo ? multi_playout : playout,
                                0,
                                1,
                                kernels[k].multi_ubo ? &multi_dset : &dset,
                                0,
                                NULL);
      p_vkCmdDispatch(cmd, workgroups, 1U, 1U);
      if (kernels[k].kind == SMOKE_KERNEL_TICKETS) {
         /* Each dispatch accumulates into the same output words. */
         const VkMemoryBarrier barrier = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
         };
         p_vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                0, 1, &barrier, 0, NULL, 0, NULL);
         p_vkCmdDispatch(cmd, workgroups, 1U, 1U);
      }
      CHECK_VK(p_vkEndCommandBuffer(cmd));

      CHECK_VK(p_vkResetFences(device, 1, &fence));
      const VkSubmitInfo submit_info = {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 1,
         .pCommandBuffers = &cmd,
      };
      CHECK_VK(p_vkQueueSubmit(queue, 1, &submit_info, fence));
      CHECK_VK(p_vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX));
      CHECK_VK(p_vkQueueWaitIdle(queue));
      printf("vkQueueSubmit(%s, CDM wg=%ux1x1): VK_SUCCESS\n",
             kernels[k].name, workgroups);

      CHECK_VK(p_vkMapMemory(device, buf_mem, 0, buf_size, 0, &mapped));
      if (kernels[k].kind == SMOKE_KERNEL_FMA32) {
         const float *f_buf = (const float *)mapped;
         printf("Output SSBO[0..7] (float):");
         for (uint32_t i = 0; i < 8U && i < elem_count; i++)
            printf(" %.2f", f_buf[i]);
         printf("\n");

         if (verify_output) {
            uint32_t mismatches = 0U;
            for (uint32_t i = 0; i < elem_count; i++) {
               float x = (float)i;
               float expected = x * 2.0f + (x + 1.0f);
               if (fabsf(f_buf[i] - expected) > 1e-4f) {
                  if (mismatches < 8U) {
                     fprintf(stderr,
                             "MISMATCH[%u]: got=%f expected=%f\n",
                             i,
                             f_buf[i],
                             expected);
                  }
                  mismatches++;
               }
            }
            if (mismatches > 0U) {
               uint32_t first_mod = buf_elems;
               for (uint32_t i = 0; i < buf_elems; i++) {
                  if (fabsf(f_buf[i] - (float)i) > 1e-4f) {
                     first_mod = i;
                     break;
                  }
               }
               if (first_mod < buf_elems) {
                  fprintf(stderr,
                          "First non-sentinel in %zuB SSBO: idx=%u val=%f\n",
                          (size_t)buf_size,
                          first_mod,
                          f_buf[first_mod]);
               } else {
                  fprintf(stderr,
                          "First non-sentinel in %zuB SSBO: none in %u elements\n",
                          (size_t)buf_size,
                          buf_elems);
               }
               fprintf(stderr, "FAIL: %s %u/%u elements mismatched\n",
                       kernels[k].name,
                       mismatches,
                       elem_count);
               p_vkUnmapMemory(device, buf_mem);
               return 1;
            }
            printf("Output verification (%s): %u/%u elements MATCH\n",
                   kernels[k].name,
                   elem_count,
                   elem_count);
         }
      } else {
         const uint32_t *u_buf = (const uint32_t *)mapped;
         printf("Output SSBO[0..7] (uint):");
         for (uint32_t i = 0; i < 8U && i < elem_count; i++)
            printf(" 0x%08x", u_buf[i]);
         printf("\n");
         printf("Output SSBO[8..15] (uint):");
         for (uint32_t i = 8U; i < 16U && i < buf_elems; i++)
            printf(" 0x%08x", u_buf[i]);
         printf("\n");

         if (verify_output) {
            uint32_t check_elems = elem_count;
            if (kernels[k].kind == SMOKE_KERNEL_TILED ||
                kernels[k].kind == SMOKE_KERNEL_TICKETS)
               check_elems = workgroups * 256U;
            else if (kernels[k].kind == SMOKE_KERNEL_UBO_PARTIAL_SPANS)
               check_elems = workgroups * 16U;
            uint32_t mismatches = 0U;
            for (uint32_t i = 0; i < check_elems; i++) {
               uint32_t expected = i + 1U;
               if (kernels[k].kind == SMOKE_KERNEL_SPILL)
                  expected = compute_spill_expected(i);
               else if (kernels[k].kind == SMOKE_KERNEL_TILED)
                  expected = compute_tiled_expected(i);
               else if (kernels[k].kind == SMOKE_KERNEL_TICKETS)
                  expected = 0xdeadbeefU + 2U * (((i & 255U) ^ 128U) + 1U);
               else if (kernels[k].kind == SMOKE_KERNEL_UBO_PARTIAL_SPANS)
                  expected = 0x80000000U + i;
               else if (kernels[k].kind == SMOKE_KERNEL_CS_SHMEM_4K)
                  expected = compute_cs_shmem_4k_expected(i);
               else if (kernels[k].kind == SMOKE_KERNEL_GLOBAL_SHMEM_6K)
                  expected = compute_global_shmem_6k_expected(i);
               if (u_buf[i] != expected) {
                  if (mismatches < 8U) {
                     fprintf(stderr,
                             "MISMATCH[%u]: got=0x%08x expected=0x%08x\n",
                             i,
                             u_buf[i],
                             expected);
                  }
                  mismatches++;
               }
            }
            if (mismatches > 0U) {
               uint32_t first_mod = buf_elems;
               for (uint32_t i = 0; i < buf_elems; i++) {
                  uint32_t init = kernels[k].kind == SMOKE_KERNEL_SPILL ? (i + 1U) : 0xdeadbeefU;
                  if (u_buf[i] != init) {
                     first_mod = i;
                     break;
                  }
               }
               if (first_mod < buf_elems) {
                  fprintf(stderr,
                          "First non-sentinel in %zuB SSBO: idx=%u val=0x%08x\n",
                          (size_t)buf_size,
                          first_mod,
                          u_buf[first_mod]);
               } else {
                  fprintf(stderr,
                          "First non-sentinel in %zuB SSBO: none in %u elements\n",
                          (size_t)buf_size,
                          buf_elems);
               }
               fprintf(stderr, "FAIL: %s %u/%u elements mismatched\n",
                       kernels[k].name,
                       mismatches,
                       check_elems);
               p_vkUnmapMemory(device, buf_mem);
               return 1;
            }
            printf("Output verification (%s): %u/%u elements MATCH\n",
                   kernels[k].name,
                   check_elems,
                   check_elems);
         }
      }
      p_vkUnmapMemory(device, buf_mem);

      p_vkDestroyPipeline(device, comp_pipe, NULL);
      p_vkDestroyShaderModule(device, comp_mod, NULL);
      kernels_run++;
   }

   /* Clean teardown. */
   p_vkDestroyFence(device, fence, NULL);
   p_vkDestroyCommandPool(device, cpool, NULL);
   p_vkDestroyPipelineLayout(device, multi_playout, NULL);
   p_vkDestroyDescriptorPool(device, multi_dpool, NULL);
   p_vkDestroyDescriptorSetLayout(device, multi_dsl, NULL);
   p_vkDestroyPipelineLayout(device, playout, NULL);
   p_vkDestroyDescriptorPool(device, dpool, NULL);
   p_vkDestroyDescriptorSetLayout(device, dsl, NULL);
   p_vkDestroyBuffer(device, ubo_buf, NULL);
   p_vkFreeMemory(device, ubo_mem, NULL);
   p_vkDestroyBuffer(device, buf, NULL);
   p_vkFreeMemory(device, buf_mem, NULL);
   p_vkDestroyDevice(device, NULL);
   p_vkDestroyInstance(instance, NULL);
   dlclose(vk_lib);

   printf("\nPASS: vk_volcanic_compute_smoke (kernels=%u, total_usc_bytes=%zu, workgroups=%u)\n",
          kernels_run,
          total_usc_bytes,
          workgroups);
   return 0;
}
